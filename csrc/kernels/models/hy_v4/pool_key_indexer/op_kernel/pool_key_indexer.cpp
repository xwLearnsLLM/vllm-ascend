// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// FP8 NZ loads and mode-4 handoff derived from ops-transformer QLIV2 Fast arch35.
#include "kernel_operator.h"
#include "pool_key_indexer_tiling.h"
#include "pool_key_indexer_storage.h"
namespace storage = pki_storage;
#include "../../common/pool_key_indexer_plan.h"
namespace wire = pki_plan;
#if __CCE_AICORE__ != 310
#error "PoolKeyIndexer requires A5"
#endif

namespace {
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
template <HardEvent E>
__aicore__ inline void Fence()
{
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
constexpr FixpipeConfig handoff{CO2Layout::ROW_MAJOR, true};

__aicore__ inline void AckHandoff(bool single = false)
{
    constexpr uint16_t drained = storage::Buffers;
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<4, PIPE_FIX>(drained);
        if (!single) CrossCoreSetFlag<4, PIPE_FIX>(drained + 16);
    } else {
        PipeBarrier<PIPE_ALL>();
        CrossCoreWaitFlag<4, PIPE_V>(drained);
    }
}

// At most one rendezvous per launch, with exactly two AIV arrivals per group.
// The release drains all shard writes before the synchronous atomic arrival.
// A non-last lane polls only after arriving, so zero must be the last lane's
// reset, never the runtime's initial zero. Acquire before reading peer lists.
template <class T>
__aicore__ inline void SyncSelection(const T& t, __gm__ int32_t* status, uint32_t core)
{
    PipeBarrier<PIPE_ALL>();
    if (!t.softSync) {
        SyncAll<true>();
        return;
    }
    const uint32_t lanes = wire::VectorLanesPerCore * t.cores;
    auto counter =
        reinterpret_cast<__gm__ uint32_t*>(status - core * wire::StatusWordsPerCore) + wire::ShardCounterWord;
    DataSyncBarrier<MemDsbT::DDR>();
    if (AtomicAdd(counter, 1U) == lanes - 1) {
        AtomicExch(counter, 0U);
    } else {
        while (AtomicAdd(counter, 0U) != 0) PipeBarrier<PIPE_ALL>();
    }
    DataSyncBarrier<MemDsbT::DDR>();
}

// Narrow decode needs only the producers of this request. The counter stays
// >= arrivals until the last consumer drains its output, then returns to zero.
__aicore__ inline __gm__ uint32_t* SelectionCounter(__gm__ int32_t* status, uint32_t core, uint32_t request)
{
    return reinterpret_cast<__gm__ uint32_t*>(status + (wire::BalancedCoreGroups - core) * wire::StatusWordsPerCore) +
           request * wire::LocalCounterStride;
}

__aicore__ inline void PublishSelection(__gm__ uint32_t* counter)
{
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
    AtomicAdd(counter, 1U);
}

__aicore__ inline void WaitSelection(__gm__ uint32_t* counter, uint32_t arrivals)
{
    while (AtomicAdd(counter, 0U) < arrivals) PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
}

__aicore__ inline void RetireSelection(__gm__ uint32_t* counter, uint32_t participants)
{
    if (AtomicAdd(counter, 1U) == participants - 1) AtomicExch(counter, 0U);
}

// Page IDs were range checked before the first cross-core handshake.
// Stage one tile in scalar registers and combine consecutive physical runs.
struct PageTile {
    uint32_t id[8];
    __aicore__ inline void Fetch(__gm__ int32_t* pages, uint32_t col, uint32_t end, uint32_t page, uint32_t origin)
    {
        // K and its scale share virtual 16-pool addresses. A shard may start
        // inside a physical page. Do not read a page past the shard's last tile.
        col += origin;
        end += origin;
        if (page != wire::PagePools && page != wire::LargePage) {
            const uint32_t units = page / wire::PagePools;
            uint32_t logical = col / page, offset = (col % page) / wire::PagePools;
            uint32_t physical = uint32_t(pages[logical]) * units;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                if (offset == units && col + i * wire::PagePools < end) {
                    physical = uint32_t(pages[++logical]) * units;
                    offset = 0;
                }
                id[i] = physical + offset++;
            }
            return;
        }
        // A 128-pool block covers exactly one tile. Present eight virtual
        // 16-pool pages to the existing contiguous DMA and tail paths.
        if (page == wire::LargePage) {
            uint32_t base = uint32_t(pages[col / wire::LargePage]) * 8;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) id[i] = base + i;
            return;
        }
        if (col + 128 <= end) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) id[i] = pages[col / 16 + i];
            return;
        }
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) id[i] = col + 16 * i < end ? pages[col / 16 + i] : 0;
    }
    __aicore__ inline bool Continuous()
    {
        uint32_t diff = 0;
#pragma unroll
        for (uint32_t i = 1; i < 8; ++i) diff |= id[i] ^ (id[0] + i);
        return diff == 0;
    }
};

// Dual destination splits contiguous halves of M between the two AIVs.
template <uint32_t Rows, bool Single = false, bool Pair = false, bool Bounded = false, bool Paged = false>
__aicore__ inline void Cube(GlobalTensor<F8> q, GlobalTensor<F8> k, __gm__ int32_t* pages, uint32_t end,
                            uint32_t heads = 0, uint32_t page = 0, uint32_t origin = 0)
{
    using Layout = storage::CubeLayout<Rows, Single>;
    constexpr uint32_t M = Layout::m, keyTile = Layout::key;
    static_assert(!Bounded || (2 * Rows == wire::LaunchRows && !Single && !Pair), "bounded query block");
    LocalTensor<F8> qa(TPosition::A1, 0, Layout::query),
        ka(TPosition::A1, Layout::query * sizeof(F8), storage::Buffers * keyTile);
    LocalTensor<F8> a(TPosition::A2, 0, Layout::query), b(TPosition::B2, 0, storage::Buffers * keyTile);
    constexpr uint32_t depth = storage::Buffers;
    LocalTensor<float> c(TPosition::CO1, 0, Layout::accum * depth);
    Nd2NzParams nd{1, M, 128, 0, 128, M, 1, 0};
    if constexpr (Single || Pair || Bounded) nd.nValue = heads;
    if constexpr (Bounded) {
        // heads counts live Q heads in the whole block; keep M and the two
        // FIX destinations unchanged even when one AIV owns no live rows.
        if (heads < M) {
            InitConstValue(qa.ReinterpretCast<uint16_t>(),
                           InitConstValueParams<uint16_t>{1, Layout::query / storage::Block, 0, 0});
            PipeBarrier<PIPE_MTE2>();
        }
    }
    DataCopy(qa, q, nd);
    if constexpr (Pair) DataCopy(qa[32 * 32], q[heads * 128], nd);
    Fence<HardEvent::MTE2_MTE1>();
    LoadData2DParamsV2 load{};
    load.mStep = M / 16;
    load.kStep = 4;
    load.srcStride = M / 16;
    load.dstStride = M / 16;
    LoadData(a, qa, load);
    nd.dstNzC0Stride = 128;
    load.mStep = 8;
    load.srcStride = 8;
    load.dstStride = 8;
    PageTile tile;
    if constexpr (!Single && !Pair && (Rows < 4 || Paged)) {
        if (end && page != storage::Tile) tile.Fetch(pages, 0, end, page, origin);
    }
    for (uint32_t g = 0; g < end; g += 128) {
        uint16_t slot = (g / 128) & 1;
        if (g >= 256) WaitFlag<HardEvent::MTE1_MTE2>(slot);
        if constexpr (Bounded) {
            if (end - g < storage::Tile) {
                InitConstValue(ka[slot * keyTile].ReinterpretCast<uint16_t>(),
                               InitConstValueParams<uint16_t>{1, keyTile / storage::Block, 0, 0});
                PipeBarrier<PIPE_MTE2>();
            }
        }
        if constexpr (Single || Pair) {
            for (uint32_t j = 0; j < 128 && g + j < end; j += nd.nValue) {
                uint32_t x = origin + g + j;
                uint64_t pos = x;
                nd.nValue = end - g - j < 128 - j ? end - g - j : 128 - j;
                if (pages) {
                    uint32_t off = x % page;
                    pos = uint64_t(pages[x / page]) * page + off;
                    if (nd.nValue > page - off) nd.nValue = page - off;
                }
                DataCopy(ka[slot * keyTile + j * 32], k[pos * storage::Dimension], nd);
            }
        } else if constexpr (Rows >= 4 && !Paged) {
            nd.nValue = end - g < 128 ? end - g : 128;
            if constexpr (Bounded)
                DataCopy(ka[slot * keyTile], k[uint64_t(g) * storage::Dimension], nd);
            else
                DataCopy(ka[slot * keyTile], k[g * storage::Dimension], nd);
        } else {
            // Shard starts are tile aligned. A tile-sized page needs just one
            // physical address, even for the final partial tile.
            if (page == storage::Tile) {
                const uint64_t physical = pages[(origin + g) / storage::Tile];
                nd.nValue = end - g < storage::Tile ? end - g : storage::Tile;
                DataCopy(ka[slot * keyTile], k[physical * keyTile], nd);
            } else if (g + 128 <= end) {
                if (tile.Continuous()) {
                    nd.nValue = 128;
                    DataCopy(ka[slot * keyTile], k[uint64_t(tile.id[0]) * wire::PagePools * storage::Dimension], nd);
                } else {
                    nd.nValue = 16;
#pragma unroll
                    for (uint32_t j = 0; j < 8; ++j)
                        DataCopy(ka[slot * keyTile + j * wire::PagePools * 32],
                                 k[uint64_t(tile.id[j]) * wire::PagePools * storage::Dimension], nd);
                }
            } else {
#pragma unroll
                for (uint32_t j = 0; j < 128; j += 16) {
                    if (g + j >= end) continue;
                    nd.nValue = end - g - j < 16 ? end - g - j : 16;
                    DataCopy(ka[slot * keyTile + j * 32],
                             k[uint64_t(tile.id[j / wire::PagePools]) * wire::PagePools * storage::Dimension], nd);
                }
            }
            if (page != storage::Tile && g + 128 < end) tile.Fetch(pages, g + 128, end, page, origin);
        }
        Fence<HardEvent::MTE2_MTE1>();
        if (g >= 256) WaitFlag<HardEvent::M_MTE1>(slot);
        LoadData(b[slot * keyTile], ka[slot * keyTile], load);
        if (g + 256 < end) SetFlag<HardEvent::MTE1_MTE2>(slot);
        Fence<HardEvent::MTE1_M>();
        MmadParams mm{};
        mm.m = M;
        mm.n = 128;
        mm.k = 128;
        mm.disableGemv = true;
        mm.cmatrixInitVal = true;
        uint16_t dstSlot = slot % depth;
        if (g >= 128 * depth) WaitFlag<HardEvent::FIX_M>(dstSlot);
        Mmad(c[dstSlot * Layout::accum], a, b[slot * keyTile], mm);
        if (g + 256 < end) SetFlag<HardEvent::M_MTE1>(slot);
        // Each consumer releases its own ping-pong slot before FIX overwrites it.
        slot = dstSlot;
        Fence<HardEvent::M_FIX>();
        CrossCoreWaitFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreWaitFlag<4, PIPE_FIX>(slot + 16);
        constexpr uint32_t elements = Layout::dots;
        LocalTensor<float> ub(TPosition::VECCALC, slot * sizeof(float) * elements, elements);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix{};
        fix.nSize = 128;
        fix.mSize = M;
        fix.srcStride = M;
        fix.dstStride = 128;
        fix.dualDstCtl = Single ? 0 : 1;
        Fixpipe<float, float, handoff>(ub, c[slot * Layout::accum], fix);
        CrossCoreSetFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreSetFlag<4, PIPE_FIX>(slot + 16);
        if (g + 128 * depth < end) SetFlag<HardEvent::FIX_M>(slot);
    }
    for (uint16_t slot = 0; slot < depth; ++slot) {
        CrossCoreWaitFlag<4, PIPE_FIX>(slot);
        if constexpr (!Single) CrossCoreWaitFlag<4, PIPE_FIX>(slot + 16);
    }
    PipeBarrier<PIPE_ALL>();
}

// Fold the two FP32 factors once per query, retaining the head FMA order.
template <uint16_t Rows>
__simd_vf__ inline void PrepareWeights(__ubuf__ float* params)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> x, y;
    for (uint16_t j = 0; j < Rows * 32; j += 64) {
        Reg::LoadAlign(x, params + j);
        Reg::LoadAlign(y, params + j + 16);
        Reg::Mul(x, x, y, mask);
        Reg::StoreAlign(params + j, x, mask);
    }
}
template <uint16_t Rows, uint32_t Window, uint16_t Heads = 16, bool Bounded = false>
__simd_vf__ inline void Score128(__ubuf__ uint16_t* out, __ubuf__ float* dots, __ubuf__ float* params,
                                 __ubuf__ float* keys, uint16_t liveRows = Rows)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> k[2];
    static constexpr Reg::CastTrait narrow{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_ROUND};
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> sign, ones;
    Reg::Duplicate(sign, uint16_t(32768));
    Reg::Duplicate(ones, uint16_t(65535));
    Reg::LoadAlign(k[0], keys);
    Reg::LoadAlign(k[1], keys + 64);
    const uint16_t rowCount = Bounded ? liveRows : Rows;
    for (uint16_t row = 0; row < rowCount; ++row) {
        Reg::RegTensor<float> sum[2];
        Reg::Duplicate(sum[0], 0.0f, mask);
        Reg::Duplicate(sum[1], 0.0f, mask);
#pragma unroll
        for (uint16_t h = 0; h < Heads; ++h) {
            Reg::RegTensor<float> w;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, params + h);
#pragma unroll
            for (uint16_t p = 0; p < 2; ++p) {
                Reg::RegTensor<float> v;
                Reg::LoadAlign(v, dots + h * 128 + p * 64);
                Reg::Relu(v, v, mask);
                Reg::MulAddDst(sum[p], v, w, mask);
            }
        }
        Reg::RegTensor<bfloat16_t> key[2];
#pragma unroll
        for (uint16_t p = 0; p < 2; ++p) {
            Reg::Mul(sum[p], sum[p], k[p], mask);
            Reg::Cast<bfloat16_t, float, narrow>(key[p], sum[p], mask);
        }
        // ZERO layout puts BF16 in even lanes. Strict > maps both zeros to 0x8000.
        Reg::RegTensor<uint16_t> x, unused, neg, pos;
        Reg::DeInterleave(x, unused, reinterpret_cast<Reg::RegTensor<uint16_t>&>(key[0]),
                          reinterpret_cast<Reg::RegTensor<uint16_t>&>(key[1]));
        Reg::MaskReg below;
        Reg::Compare<uint16_t, CMPMODE::GT>(below, x, sign, all);
        Reg::Sub(neg, ones, x, all);
        Reg::Or(pos, x, sign, all);
        Reg::Select(x, neg, pos, below);
        Reg::StoreAlign(out, x, all);
        out += Window;
        dots += wire::FastHeads * storage::Tile;
        params += 32;
    }
}

template <bool Low>
__simd_vf__ inline void Quantile(__ubuf__ uint16_t* keys, __ubuf__ uint32_t* state, uint16_t n, uint16_t budget = 511)
{
    Reg::RegTensor<uint16_t> a, b, one, rank, pa, pb;
    Reg::RegTensor<uint8_t> lo, hi, target;
    Reg::Duplicate(a, uint16_t(0));
    Reg::Duplicate(b, uint16_t(0));
    auto bytes = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto word = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    if constexpr (Low) {
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_BRC_B8>(target, reinterpret_cast<__ubuf__ uint8_t*>(state));
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(
            rank, reinterpret_cast<__ubuf__ uint16_t*>(state + storage::RankWord));
    } else
        Reg::Duplicate(rank, uint16_t(n + 1 - budget));
    for (uint16_t j = 0; j < n; j += storage::ScanKeys) {
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_DINTLV_B8>(lo, hi, reinterpret_cast<__ubuf__ uint8_t*>(keys + j));
        Reg::MaskReg active = bytes;
        if constexpr (Low)
            Reg::Compare<uint8_t, CMPMODE::EQ>(active, hi, target, bytes);
        else
            lo = hi;
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(a, lo,
                                                                                                          active);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(b, lo,
                                                                                                          active);
    }
    Reg::MaskReg ma, mb;
    Reg::Compare<uint16_t, CMPMODE::LT>(ma, a, rank, m);
    Reg::Compare<uint16_t, CMPMODE::LT>(mb, b, rank, m);
    Reg::RegTensor<uint32_t> ca, cb;
    Reg::Duplicate(one, uint16_t(1));
    Reg::Reduce<Reg::ReduceType::SUM>(ca, one, ma);
    Reg::Reduce<Reg::ReduceType::SUM>(cb, one, mb);
    Reg::Add(ca, ca, cb, word);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + (Low ? storage::LowWord : 0), ca, word);
    if constexpr (!Low) {
        Reg::Reduce<Reg::ReduceType::MAX>(pa, a, ma);
        Reg::Reduce<Reg::ReduceType::MAX>(pb, b, mb);
        Reg::Max(pa, pa, pb, m);
        Reg::Sub(rank, rank, pa, m);
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(state + storage::RankWord), rank, m);
    }
}

// Stable within each stream. Truncating the concatenation only drops ties.
__simd_vf__ inline void SelectStable(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* stream, uint16_t n,
                                     __ubuf__ uint32_t* state)
{
    Reg::RegTensor<uint16_t> key, packed;
    Reg::RegTensor<int16_t> index;
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> threshold, low;
    Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(threshold, reinterpret_cast<__ubuf__ uint16_t*>(state));
    Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BRC_B16>(
        low, reinterpret_cast<__ubuf__ uint16_t*>(state + storage::LowWord));
    Reg::ShiftLefts(threshold, threshold, int16_t(8), m);
    Reg::Or(threshold, threshold, low, m);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore cache;
    for (uint16_t pass = 0; pass < 2; ++pass) {
        for (uint16_t j = 0; j < n; j += 128) {
            Reg::MaskReg keep;
            Reg::LoadAlign(key, keys + j);
            Reg::Arange(index, int16_t(j));
            if (pass == 0)
                Reg::Compare<uint16_t, CMPMODE::GT>(keep, key, threshold, m);
            else
                Reg::Compare<uint16_t, CMPMODE::EQ>(keep, key, threshold, m);
            Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(
                packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(index), keep);
            Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(stream, packed, cache);
        }
    }
    Reg::StoreUnAlignPost(stream, cache);
}

__simd_vf__ inline void Widen511(__ubuf__ uint16_t* stream, __ubuf__ uint32_t* out, uint16_t count = 512)
{
    auto m = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    for (uint16_t j = 0; j < count; j += 128) {
        Reg::LoadAlign(idx, stream + j);
        Reg::Interleave(a, b, idx, zero);
        Reg::StoreAlign(out + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), m);
        Reg::StoreAlign(out + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), m);
    }
}

// The last window needs IDs only. Resolve prefix hits in the previous
// list and widen directly, without writing and reloading a new carry.
__simd_vf__ inline void FinalIds(__ubuf__ uint16_t* selected, __ubuf__ uint16_t* priorIds, __ubuf__ uint32_t* result,
                                 uint16_t origin)
{
    Reg::RegTensor<uint16_t> idx, id, old, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto words = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t left = wire::Slots - 1;
    for (uint16_t j = 0; j < wire::Slots; j += storage::KeyLanes) {
        Reg::MaskReg prefix;
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, selected + j);
        Reg::Adds(id, idx, origin, all);
        Reg::Compares<uint16_t, CMPMODE::LT>(prefix, idx, uint16_t(wire::Slots), active);
        Reg::Gather(old, priorIds, idx, prefix);
        Reg::Select(id, old, id, prefix);
        Reg::Interleave(a, b, id, zero);
        Reg::StoreAlign(result + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), words);
        Reg::StoreAlign(result + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), words);
    }
}

// Previous winners precede the new window. Within any one score the
// strict/equal concatenation preserves increasing logical pool number.
template <bool First>
__simd_vf__ inline void Carry511(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* selected, __ubuf__ uint16_t* saved,
                                 __ubuf__ uint16_t* next, uint16_t base)
{
    auto m = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, old, id, value, zero;
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t left = 511;
    for (uint16_t j = 0; j < 512; j += 128) {
        Reg::MaskReg prefix;
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, selected + j);
        Reg::Adds(id, idx, base, m);
        if constexpr (!First) {
            Reg::Compares<uint16_t, CMPMODE::LT>(prefix, idx, uint16_t(512), active);
            Reg::Gather(old, saved + 512, idx, prefix);
            Reg::Select(id, old, id, prefix);
        }
        Reg::Gather(value, keys, idx, active);
        Reg::Select(value, value, zero, active);
        Reg::StoreAlign(next + j, value, m);
        Reg::StoreAlign(next + 512 + j, id, m);
    }
}

// The previous keys are already in the scan prefix. Resolve only the selected
// positions: prefix hits gather old IDs, new hits start at logical pool base.
__simd_vf__ inline void CarryWide(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* selected, __ubuf__ uint16_t* nextKeys,
                                  __ubuf__ uint32_t* priorIds, __ubuf__ uint32_t* nextIds, uint32_t base,
                                  uint32_t prefix, uint16_t budget)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto words = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, value, zero, halves[2];
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t left = budget;
    for (uint16_t j = 0; j < budget; j += 128) {
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, selected + j);
        Reg::Gather(value, keys, idx, active);
        Reg::Select(value, value, zero, active);
        Reg::StoreAlign(nextKeys + j, value, all);
        Reg::Select(idx, idx, zero, active);
        Reg::Interleave(halves[0], halves[1], idx, zero);
#pragma unroll
        for (uint16_t h = 0; h < 2; ++h) {
            Reg::MaskReg old;
            Reg::RegTensor<uint32_t> id, prev;
            auto& pos = reinterpret_cast<Reg::RegTensor<uint32_t>&>(halves[h]);
            Reg::Compares<uint32_t, CMPMODE::LT>(old, pos, prefix, words);
            Reg::Gather(prev, priorIds, pos, old);
            Reg::Adds(id, pos, base - prefix, words);
            Reg::Select(id, prev, id, old);
            Reg::StoreAlign(nextIds + j + h * 64, id, words);
        }
    }
}

// Zero history has no valid source for a gather, even if its result is masked.
__simd_vf__ inline void CurrentPrefix(__ubuf__ int32_t* dst, int32_t visible)
{
    constexpr uint16_t lanes = storage::Register / sizeof(int32_t);
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, pad, first;
    Reg::MaskReg active;
    Reg::Arange(lane, int32_t(0));
    Reg::Duplicate(pad, int32_t(-1), all);
    Reg::Compares<int32_t, CMPMODE::LT>(active, lane, visible, all);
    Reg::Select(first, lane, pad, active);
    Reg::StoreAlign(dst, first, all);
    for (uint16_t j = lanes; j < wire::FastTokens; j += lanes) Reg::StoreAlign(dst + j, pad, all);
}

// For a full historical list only the last vector contains current/padding
// lanes. Avoid comparing masks and advancing lane IDs for the other 31.
__simd_vf__ inline void Expand511(__ubuf__ int32_t* dst, __ubuf__ int32_t* ids, int32_t history, int32_t tail)
{
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, offset, delta, token, last, pad;
    Reg::Arange(lane, int32_t(0));
    Reg::ShiftRights(offset, lane, int16_t(2), all);
    Reg::ShiftLefts(delta, offset, int16_t(2), all);
    Reg::Sub(delta, lane, delta, all);
    auto& gather = reinterpret_cast<Reg::RegTensor<uint32_t>&>(offset);
    for (uint16_t j = 0; j < 31; ++j) {
        Reg::Gather(token, ids + 16 * j, gather, all);
        Reg::ShiftLefts(token, token, int16_t(2), all);
        Reg::Add(token, token, delta, all);
        Reg::StoreAlign(dst + j * 64, token, all);
    }
    Reg::MaskReg past, visible;
    Reg::Compares<int32_t, CMPMODE::LT>(past, lane, 60, all);
    Reg::Compares<int32_t, CMPMODE::LT>(visible, lane, tail - 1984, all);
    Reg::Gather(token, ids + 496, gather, past);
    Reg::ShiftLefts(token, token, int16_t(2), all);
    Reg::Add(token, token, delta, all);
    Reg::Adds(last, lane, history - 60, all);
    Reg::Duplicate(pad, int32_t(-1), all);
    Reg::Select(token, token, last, past);
    Reg::Select(token, token, pad, visible);
    Reg::StoreAlign(dst + 1984, token, all);
}

// Each selected logical pool ID produces four consecutive token indices.
__simd_vf__ inline void Expand(__ubuf__ int32_t* dst, __ubuf__ int32_t* ids, int32_t count, int32_t history,
                               int32_t tail)
{
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, group, offset, token, last, pad;
    Reg::MaskReg before, active;
    Reg::RegTensor<int32_t> limit, end;
    Reg::Duplicate(limit, count, all);
    Reg::Duplicate(end, tail, all);
    Reg::Duplicate(pad, int32_t(-1), all);
    Reg::Arange(lane, int32_t(0));
    Reg::ShiftRights(group, lane, int16_t(2), all);
    offset = group;
    Reg::ShiftLefts(group, group, int16_t(2), all);
    Reg::Sub(group, lane, group, all);
    for (uint16_t j = 0; j < 32; ++j) {
        Reg::Gather(token, ids + 16 * j, (Reg::RegTensor<uint32_t>&)offset, all);
        Reg::ShiftLefts(token, token, int16_t(2), all);
        Reg::Add(token, token, group, all);
        Reg::Adds(last, lane, history - count, all);
        Reg::Compare<int32_t, CMPMODE::LT>(before, lane, limit, all);
        Reg::Compare<int32_t, CMPMODE::LT>(active, lane, end, all);
        Reg::Select(token, token, last, before);
        Reg::Select(token, token, pad, active);
        Reg::StoreAlign(dst + j * 64, token, all);
        Reg::Adds(lane, lane, int32_t(64), all);
    }
}

// Clear at most two vectors. No V->S->V round trip for ragged histories.
__simd_vf__ inline void PadScan(__ubuf__ uint16_t* keys, uint16_t valid)
{
    Reg::RegTensor<uint16_t> x, zero;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t left = valid;
    for (uint16_t j = 0; j < 256; j += 128) {
        auto m = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(x, keys + j);
        Reg::Select(x, x, zero, m);
        Reg::StoreAlign(keys + j, x, all);
    }
}

template <uint32_t Rows, bool Long = false>
__aicore__ inline void Vector(__gm__ float* w, __gm__ float* qs, GlobalTensor<float> ks, __gm__ int32_t* pages,
                              uint32_t end, uint32_t t, GlobalTensor<int32_t> out, __gm__ uint16_t* partial = nullptr,
                              uint32_t origin = 0, __gm__ uint16_t* raw = nullptr, uint32_t page = wire::PagePools,
                              uint32_t listPitch = storage::RowWords, bool relative = false)
{
    // Long reserves a prefix before every row. Only prefill uses contiguous
    // scale prefetch; direct and split decode share the PA prefetch.
    using Layout = storage::VectorLayout<Rows, Long>;
    constexpr uint32_t Window = Layout::window;
    // Long four-way jobs keep absolute PA addresses but publish shard-relative winners.
    const uint32_t idOrigin = relative ? 0 : origin;
    constexpr bool fullDecode = Long && Rows == 3, longPrefill = Long && Rows == 4;
    LocalTensor<uint16_t> allKeys(TPosition::VECCALC, Layout::Keys::offset, Layout::Keys::count);
    LocalTensor<float> keyScale(TPosition::VECCALC, Layout::Scales::offset, Window);
    LocalTensor<uint32_t> ids(TPosition::VECCALC, Layout::Ids::offset, Layout::Ids::count);
    LocalTensor<float> pairs(TPosition::VECCALC, Layout::Pairs::offset, Layout::Pairs::count);
    LocalTensor<float> tmp(TPosition::VECCALC, Layout::Temp::offset, Layout::Temp::count);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, Layout::Output::count);
    LocalTensor<float> params(TPosition::VECCALC, Layout::Params::offset, Layout::Params::count);
    GlobalTensor<float> weights, scales;
    weights.SetGlobalBuffer(w);
    scales.SetGlobalBuffer(qs);
    DataCopyParams interleaved{Rows, 2, 0, 2};
    // The last 64-float register block and shifted load cover one extra pair
    // and its lookahead; only live rows are scored.
    DataCopy(params, weights, interleaved);
    DataCopy(params[16], scales, interleaved);
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    Fence<HardEvent::MTE2_V>();
    PrepareWeights<Rows>(reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < end; g += 128) {
        uint16_t slot = (g / 128) & 1;
        LocalTensor<float> dots(TPosition::VECCALC, slot * sizeof(float) * Layout::dots, Layout::dots);
        // PA: issue the next page set before waiting for this one. Drain on
        // the window boundary before V_MTE2 allows reuse of the scale buffer.
        if constexpr (Rows < 4) {
            for (uint32_t col = g + (g % Window ? 128 : 0); col <= g + 128 && col < end; col += 128) {
                if (col != g && col % Window == 0) break;
                if (page == storage::Tile) {
                    const uint64_t physical = pages[(origin + col) / storage::Tile];
                    DataCopy(keyScale[col % Window], ks[physical * storage::Tile], storage::Tile);
                    SetFlag<HardEvent::MTE2_V>((col / storage::Tile) & 1);
                    continue;
                }
                PageTile tile;
                tile.Fetch(pages, col, end, page, origin);
                if (col + 128 <= end) {
                    if (tile.Continuous())
                        DataCopy(keyScale[col % Window], ks[uint64_t(tile.id[0]) * 16], 128);
                    else {
#pragma unroll
                        for (uint32_t j = 0; j < 8; ++j)
                            DataCopy(keyScale[col % Window + j * 16], ks[uint64_t(tile.id[j]) * 16], 16);
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0; j < 128; j += 16) {
                        if (col + j >= end) continue;
                        uint64_t pos = uint64_t(tile.id[j / 16]) * 16;
                        uint32_t len = end - col - j < 16 ? end - col - j : 16;
                        DataCopyExtParams copy{1, len * 4, 0, 0, 0};
                        DataCopyPadExtParams<float> pad{};
                        DataCopyPad(keyScale[col % Window + j], ks[pos], copy, pad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>((col / 128) & 1);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
        } else if (g % Window == 0 && (!Long || g == 0)) {
            uint32_t len = end - g < Window ? end - g : Window;
            DataCopyExtParams copy{1, len * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{};
            DataCopyPad(keyScale, ks[g], copy, pad);
            Fence<HardEvent::MTE2_V>();
        }
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        constexpr uint32_t keyPitch = Window + (Long ? wire::Slots : 0);
        Score128<Rows, keyPitch>(
            reinterpret_cast<__ubuf__ uint16_t*>(allKeys[g % Window + (Long ? wire::Slots : 0)].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(dots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(keyScale[g % Window].GetPhyAddr()));
        CrossCoreSetFlag<4, PIPE_V>(slot);
        if (g % Window != Window - 128 && g + 128 < end) continue;
        // Scales are dead once Score128 consumes the last tile. Overlap the
        // next bounded DMA with selection, which only reads the ordered keys.
        if constexpr (longPrefill) {
            if (g + storage::Tile < end) {
                const uint32_t next = g + storage::Tile;
                const uint32_t count = end - next < Window ? end - next : Window;
                Fence<HardEvent::V_MTE2>();
                DataCopyExtParams copy{1, count * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pad{};
                DataCopyPad(keyScale, ks[next], copy, pad);
                SetFlag<HardEvent::MTE2_V>(2);
            }
        }
        if constexpr (Rows == 3 && !fullDecode) {
            if (raw) {
                GlobalTensor<uint16_t> shard;
                shard.SetGlobalBuffer(raw);
                constexpr uint32_t poolsPerBlock = storage::Block / sizeof(uint16_t);
                uint16_t blocks = (end + poolsPerBlock - 1) / poolsPerBlock;
                Fence<HardEvent::V_MTE3>();
                DataCopy(shard, allKeys,
                         DataCopyParams{Rows, blocks, uint16_t(Window / poolsPerBlock - blocks),
                                        uint16_t(wire::RawPoolsPerRow / poolsPerBlock - blocks)});
                return;
            }
            // Short shards need no carry. Keep the three CDF states separate
            // so independent rows share pipeline barriers and one output DMA.
            if (partial && end <= Window && end > 2048) {
                LocalTensor<uint16_t> winners(TPosition::VECCALC, Layout::carryBase, Rows * storage::ShardWords);
                auto buf = reinterpret_cast<__ubuf__ uint16_t*>(allKeys.GetPhyAddr());
                auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                auto stream = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
                uint32_t scan = (end + 255) & ~255U;
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < 3; ++r) {
                    uint32_t n = (t + r) / 4;
                    n = n < end ? n : end;
                    // End is the last visible history or a complete shard.
                    if (n < scan) {
                        if (n < scan - 256) PadScan(buf + r * Window + scan - 512, n + 512 - scan);
                        PadScan(buf + r * Window + scan - 256, n < scan - 256 ? 0 : n + 256 - scan);
                    }
                }
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < Rows; ++r)
                    Quantile<false>(buf + r * Window, state + r * storage::StatePitch, scan);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < Rows; ++r)
                    Quantile<true>(buf + r * Window, state + r * storage::StatePitch, scan);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < 3; ++r) {
                    SelectStable(buf + r * Window, stream, scan, state + r * storage::StatePitch);
                    PipeBarrier<PIPE_V>();
                    Carry511<true>(buf + r * Window, stream, nullptr,
                                   reinterpret_cast<__ubuf__ uint16_t*>(winners.GetPhyAddr()) + r * 1024, idOrigin);
                    PipeBarrier<PIPE_V>();
                }
                GlobalTensor<uint16_t> shard;
                shard.SetGlobalBuffer(partial);
                Fence<HardEvent::V_MTE3>();
                DataCopy(shard, winners, DataCopyParams{3, 64, 0, uint16_t((listPitch - storage::ShardWords) / 16)});
                return;
            }
        }
        uint32_t base = g / Window * Window;
        for (uint32_t i = 0; i < Rows; ++i) {
            uint32_t history = (t + i) / 4;
            if (partial && history > end) history = end;
            if (history <= base) continue;
            uint32_t valid = history - base > Window ? Window : history - base;
            auto keys =
                reinterpret_cast<__ubuf__ uint16_t*>(allKeys[keyPitch * i + (Long ? wire::Slots : 0)].GetPhyAddr());
            // Wide single-window selection must not widen in place over the
            // unread u16 stream. Its carry arena is idle until a second window.
            auto selected = reinterpret_cast<__ubuf__ uint32_t*>(pairs.GetPhyAddr());
            if constexpr (Long) {
                LocalTensor<uint16_t> selection(TPosition::VECCALC, Layout::carryBase, Window);
                selected = reinterpret_cast<__ubuf__ uint32_t*>(selection.GetPhyAddr());
            }
            PipeBarrier<PIPE_V>();
            // arch35/vf/vf_fast_topk.h RepairPadding / FindThresholdMxVF:
            // pad below all finite ordered keys before the two CDF passes.
            if constexpr (Rows < 4 || Long) {
                if (partial || base || g + storage::Tile < end) {
                    LocalTensor<uint16_t> work(
                        TPosition::VECCALC,
                        Long ? Layout::Keys::offset + i * keyPitch * sizeof(uint16_t) : Layout::Pairs::offset,
                        Window + wire::Slots);
                    LocalTensor<uint16_t> carry(TPosition::VECCALC,
                                                Layout::carryBase + sizeof(uint16_t) * Layout::carryPitch * i,
                                                Layout::carryPitch);
                    constexpr uint32_t slotWords = Layout::carryPitch / storage::Buffers;
                    auto prev = carry[(base / Window % 2) * slotWords];
                    auto next = carry[(1 - base / Window % 2) * slotWords];
                    uint32_t prefix = base ? wire::Slots : 0;
                    // Long prefill and direct decode reserve a prefix before each row's scores.
                    // Stage it at the end of selection, outside the next scan.
                    if (base && !Long)
                        Adds(work.ReinterpretCast<int16_t>(), prev.ReinterpretCast<int16_t>(), int16_t(0), 512);
                    if (base && !Long)
                        Adds(work[prefix].ReinterpretCast<int16_t>(), allKeys[Window * i].ReinterpretCast<int16_t>(),
                             int16_t(0), Window);
                    PipeBarrier<PIPE_V>();
                    auto buf = base ? reinterpret_cast<__ubuf__ uint16_t*>(work.GetPhyAddr()) : keys;
                    uint32_t live = prefix + valid, scan = (live + 255) & ~255U;
                    if (live < scan) {
                        PadScan(buf + scan - 256, live % 256);
                        PipeBarrier<PIPE_V>();
                    }
                    auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                    Quantile<false>(buf, state, scan);
                    PipeBarrier<PIPE_V>();
                    Quantile<true>(buf, state, scan);
                    PipeBarrier<PIPE_V>();
                    auto stream = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
                    SelectStable(buf, stream, scan, state);
                    PipeBarrier<PIPE_V>();
                    auto prior = reinterpret_cast<__ubuf__ uint16_t*>(prev.GetPhyAddr());
                    auto winners = reinterpret_cast<__ubuf__ uint16_t*>(next.GetPhyAddr());
                    auto result = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
                    const bool finalIds = longPrefill && !partial && base && history <= base + Window;
                    if constexpr (fullDecode) {
                        auto previous = reinterpret_cast<__ubuf__ uint32_t*>(prior + wire::Slots);
                        result = reinterpret_cast<__ubuf__ uint32_t*>(winners + wire::Slots);
                        CarryWide(buf, stream, winners, previous, result, base, prefix, wire::Slots - 1);
                    } else if (finalIds) {
                        result = reinterpret_cast<__ubuf__ uint32_t*>(winners);
                        FinalIds(stream, prior + wire::Slots, result, base - prefix);
                    } else if (!base)
                        Carry511<true>(buf, stream, prior, winners, idOrigin);
                    else
                        Carry511<false>(buf, stream, prior, winners, idOrigin + base - prefix);
                    PipeBarrier<PIPE_V>();
                    if constexpr (Long) {
                        if (history > base + Window)
                            Adds(work.ReinterpretCast<int16_t>(), next.ReinterpretCast<int16_t>(), int16_t(0),
                                 wire::Slots);
                    }
                    if (history <= base + Window) {
                        if (partial) {
                            GlobalTensor<uint16_t> shard;
                            shard.SetGlobalBuffer(partial + (longPrefill ? wire::WaveListWords : listPitch) * i);
                            Fence<HardEvent::V_MTE3>();
                            DataCopy(shard, next, fullDecode ? wire::WideListWords : wire::WaveListWords);
                            // Each row has its own carry; the caller drains MTE3
                            // before the shard barrier and UB reuse.
                            continue;
                        }
                        if (!fullDecode && !finalIds) {
                            Widen511(winners + wire::Slots, result);
                            PipeBarrier<PIPE_V>();
                        }
                        Expand511(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(result), 4 * history, 2045 + (t + i) % 4);
                        Fence<HardEvent::V_MTE3>();
                        DataCopy(out[i * 2048], dst, 2048);
                        Fence<HardEvent::MTE3_V>();
                    }
                    continue;
                }
            }
            if (valid < wire::Slots) {
                ArithProgression<int32_t>(ids.ReinterpretCast<int32_t>(), 0, 1, 512);
            } else {
                uint32_t scan = (valid + 255) & ~255U;
                if (scan != valid) {
                    PadScan(keys + scan - 256, valid % 256);
                    PipeBarrier<PIPE_V>();
                }
                auto state = reinterpret_cast<__ubuf__ uint32_t*>(tmp.GetPhyAddr());
                Quantile<false>(keys, state, scan);
                PipeBarrier<PIPE_V>();
                Quantile<true>(keys, state, scan);
                PipeBarrier<PIPE_V>();
                auto stream = reinterpret_cast<__ubuf__ uint16_t*>(selected);
                SelectStable(keys, stream, scan, state);
                PipeBarrier<PIPE_V>();
                Widen511(stream, reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()));
            }
            PipeBarrier<PIPE_V>();
            uint32_t n = history < wire::Slots ? history : wire::Slots - 1;
            auto output = reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr());
            auto result = reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr());
            const uint32_t tail = 4 * n + 1 + (t + i) % 4;
            if (n == wire::Slots - 1) {
                Expand511(output, result, 4 * history, tail);
            } else {
                Expand(output, result, 4 * n, 4 * history, tail);
            }
            Fence<HardEvent::V_MTE3>();
            DataCopy(out[i * wire::FastTokens], dst, wire::FastTokens);
            Fence<HardEvent::MTE3_V>();
        }
        if constexpr (longPrefill) {
            if (g + storage::Tile < end) WaitFlag<HardEvent::MTE2_V>(2);
        } else {
            Fence<HardEvent::V_MTE2>();
        }
    }
    // Empty histories are skipped in the selection loop, including end == 0.
    for (uint32_t i = 0; i < Rows && t + i < wire::PoolTokens; ++i) {
        CurrentPrefix(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()), t + i + 1);
        Fence<HardEvent::V_MTE3>();
        DataCopy(out[i * wire::FastTokens], dst, wire::FastTokens);
        Fence<HardEvent::MTE3_V>();
    }
}
}  // namespace

template <bool Relative>
__simd_vf__ inline void GatherMerge(__ubuf__ uint16_t* values, __ubuf__ uint16_t* list, __ubuf__ uint32_t* result,
                                    uint32_t stride)
{
    Reg::RegTensor<uint16_t> index, id, zero, a, b;
    Reg::Duplicate(zero, uint16_t(0));
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t left = 511;
    for (uint16_t j = 0; j < 512; j += 128) {
        auto live = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(index, list + j);
        Reg::Gather(id, values, index, live);
        Reg::Interleave(a, b, id, zero);
        if constexpr (Relative) {
            // SelectStable returns source positions, not ranks. Each shard
            // contributed exactly 512 entries, including the zero-key pad.
            Reg::RegTensor<uint16_t> lo, hi;
            Reg::ShiftRights(index, index, int16_t(9), live);
            Reg::Interleave(lo, hi, index, zero);
            auto& x = reinterpret_cast<Reg::RegTensor<uint32_t>&>(lo);
            auto& y = reinterpret_cast<Reg::RegTensor<uint32_t>&>(hi);
            auto& first = reinterpret_cast<Reg::RegTensor<uint32_t>&>(a);
            auto& second = reinterpret_cast<Reg::RegTensor<uint32_t>&>(b);
            Reg::Muls(x, x, stride, all);
            Reg::Muls(y, y, stride, all);
            Reg::Add(first, first, x, all);
            Reg::Add(second, second, y, all);
        }
        Reg::StoreAlign(result + j, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), all);
        Reg::StoreAlign(result + j + 64, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), all);
    }
}

__aicore__ inline bool MergeShards(__gm__ uint16_t* partial, GlobalTensor<int32_t> out, uint32_t t, uint32_t parts,
                                   uint32_t relativeStride, uint32_t shardPitch = wire::WaveListWords)
{
    GlobalTensor<uint16_t> src;
    src.SetGlobalBuffer(partial);
    using Layout = storage::MergeLayout<false>;
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::pools),
        ids(TPosition::VECCALC, Layout::Ids::offset, Layout::pools);
    LocalTensor<uint16_t> stream(TPosition::VECCALC, Layout::List::offset, Layout::pools);
    LocalTensor<uint32_t> state(TPosition::VECCALC, Layout::State::offset, storage::StateWords),
        wide(TPosition::VECCALC, Layout::Wide::offset, wire::Slots);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    DataCopyParams shards{uint16_t(parts), 32, uint16_t(shardPitch * sizeof(uint16_t) / storage::Block - 32), 0};
    DataCopy(keys, src, shards);
    DataCopy(ids, src[512], shards);
    Fence<HardEvent::MTE2_S>();
    // Carry511 clears key[511], also the out-of-band bad-page marker.
    uint16_t error = 0;
    for (uint32_t i = 1; i <= parts; ++i) error |= keys.GetValue(i * wire::Slots - 1);
    if (error) return false;
    Fence<HardEvent::MTE2_V>();
    // Each merge reads and overwrites only its own output row.
    auto k = reinterpret_cast<__ubuf__ uint16_t*>(keys.GetPhyAddr());
    auto s = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
    auto list = reinterpret_cast<__ubuf__ uint16_t*>(stream.GetPhyAddr());
    auto values = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
    Quantile<false>(k, s, 512 * parts);
    PipeBarrier<PIPE_V>();
    Quantile<true>(k, s, 512 * parts);
    PipeBarrier<PIPE_V>();
    SelectStable(k, list, 512 * parts, s);
    PipeBarrier<PIPE_V>();
    auto result = reinterpret_cast<__ubuf__ uint32_t*>(wide.GetPhyAddr());
    if (relativeStride)
        GatherMerge<true>(values, list, result, relativeStride);
    else
        GatherMerge<false>(values, list, result, 0);
    PipeBarrier<PIPE_V>();
    Expand511(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ int32_t*>(wide.GetPhyAddr()), t / 4 * 4, 2045 + t % 4);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, dst, 2048);
    Fence<HardEvent::MTE3_V>();
    return true;
}

__simd_vf__ inline void GatherWideMerge(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* list, __ubuf__ uint32_t* result)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, zero, a, b;
    Reg::RegTensor<uint32_t> x, y;
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t remaining = wire::Slots - 1;
    for (uint16_t j = 0; j < wire::Slots; j += storage::KeyLanes) {
        Reg::LoadAlign(idx, list + j);
        auto live = Reg::UpdateMask<uint16_t>(remaining);
        Reg::Select(idx, idx, zero, live);
        Reg::Interleave(a, b, idx, zero);
        Reg::Gather(x, ids, reinterpret_cast<Reg::RegTensor<uint32_t>&>(a), all);
        Reg::Gather(y, ids, reinterpret_cast<Reg::RegTensor<uint32_t>&>(b), all);
        Reg::StoreAlign(result + j, x, all);
        Reg::StoreAlign(result + j + 64, y, all);
    }
}

__aicore__ inline bool MergeWideShards(__gm__ uint16_t* partial, GlobalTensor<int32_t> out, uint32_t pos,
                                       uint32_t parts, uint32_t stride)
{
    using Layout = storage::WideMergeLayout;
    GlobalTensor<uint16_t> src;
    GlobalTensor<uint32_t> srcIds;
    src.SetGlobalBuffer(partial);
    srcIds.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(partial + wire::Slots));
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::pools),
        list(TPosition::VECCALC, Layout::List::offset, Layout::pools);
    LocalTensor<uint32_t> ids(TPosition::VECCALC, Layout::Ids::offset, Layout::pools),
        state(TPosition::VECCALC, Layout::State::offset, storage::StateWords),
        wide(TPosition::VECCALC, Layout::Wide::offset, wire::Slots);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    // Source stride is the gap, in DMA blocks, after each copied plane.
    DataCopy(keys, src, DataCopyParams{uint16_t(parts), 32, 64, 0});
    DataCopy(ids, srcIds, DataCopyParams{uint16_t(parts), 64, 32, 0});
    Fence<HardEvent::MTE2_S>();
    uint16_t error = 0;
    for (uint32_t s = 1; s <= parts; ++s) error |= keys.GetValue(s * wire::Slots - 1);
    if (error) return false;
    Fence<HardEvent::MTE2_V>();
    for (uint32_t s = 1; s < parts; ++s)
        Adds(ids[s * wire::Slots].ReinterpretCast<int32_t>(), ids[s * wire::Slots].ReinterpretCast<int32_t>(),
             int32_t(s * stride), wire::Slots);
    auto k = reinterpret_cast<__ubuf__ uint16_t*>(keys.GetPhyAddr());
    auto s = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
    auto positions = reinterpret_cast<__ubuf__ uint16_t*>(list.GetPhyAddr());
    Quantile<false>(k, s, parts * wire::Slots);
    PipeBarrier<PIPE_V>();
    Quantile<true>(k, s, parts * wire::Slots);
    PipeBarrier<PIPE_V>();
    SelectStable(k, positions, parts * wire::Slots, s);
    PipeBarrier<PIPE_V>();
    GatherWideMerge(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()), positions,
                    reinterpret_cast<__ubuf__ uint32_t*>(wide.GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    Expand511(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ int32_t*>(wide.GetPhyAddr()), pos / 4 * 4, 2045 + pos % 4);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, dst, wire::FastTokens);
    Fence<HardEvent::MTE3_V>();
    return true;
}

#include "pool_key_indexer_general.h"
// No local CDF or ID gather for short PA. Positions in the contiguous
// stream already are logical IDs; key zero is reserved for a failed shard.
__aicore__ inline bool MergeRaw(__gm__ uint16_t* raw, GlobalTensor<int32_t> out, uint32_t pos, uint32_t stride,
                                uint32_t parts)
{
    GlobalTensor<uint16_t> src;
    src.SetGlobalBuffer(raw);
    using Layout = storage::MergeLayout<true>;
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::pools),
        list(TPosition::VECCALC, Layout::List::offset, Layout::pools);
    LocalTensor<uint32_t> state(TPosition::VECCALC, Layout::State::offset, storage::StateWords),
        wide(TPosition::VECCALC, Layout::Wide::offset, wire::Slots);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    uint32_t n = pos / 4, scan = (n + 255) & ~255U;
    DataCopy(keys, src, scan);
    Fence<HardEvent::MTE2_S>();
    for (uint32_t i = 0; i < parts; ++i) {
        if (keys.GetValue(i * stride) == 0) return false;
    }
    Fence<HardEvent::MTE2_V>();
    using pki_general::Ptr;
    if (n < scan) {
        PadScan(Ptr(keys) + scan - 256, n % 256);
        PipeBarrier<PIPE_V>();
    }
    Quantile<false>(Ptr(keys), Ptr(state), scan);
    PipeBarrier<PIPE_V>();
    Quantile<true>(Ptr(keys), Ptr(state), scan);
    PipeBarrier<PIPE_V>();
    SelectStable(Ptr(keys), Ptr(list), scan, Ptr(state));
    PipeBarrier<PIPE_V>();
    Widen511(Ptr(list), Ptr(wide));
    PipeBarrier<PIPE_V>();
    Expand511(Ptr(dst), reinterpret_cast<__ubuf__ int32_t*>(Ptr(wide)), n * 4, 2045 + pos % 4);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, dst, 2048);
    Fence<HardEvent::MTE3_V>();
    return true;
}

// Raw scores keep natural order; list merges keep it across aligned shards.
struct DecodeLists {
    __gm__ uint16_t* base;
    uint32_t parts, stride, pitch, listWords, relativeStride;
    bool raw;

    __aicore__ inline __gm__ uint16_t* Shard(uint32_t row, uint32_t shard) const
    {
        return base + row * pitch + shard * (raw ? stride : listWords);
    }

    __aicore__ inline bool Merge(GlobalTensor<int32_t> out, uint32_t row, uint32_t pos) const
    {
        auto ptr = Shard(row, 0);
        if (raw) return MergeRaw(ptr, out, pos, stride, parts);
        if (listWords == wire::WideListWords) return MergeWideShards(ptr, out, pos, parts, stride);
        return MergeShards(ptr, out, pos, parts, relativeStride);
    }
};

#include "pool_key_indexer_blocks.h"

__aicore__ inline void PageError(__gm__ int32_t* status, GM_ADDR indices, uint64_t row, uint32_t count,
                                 int32_t code = -3)
{
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) status[0] = code;
        auto dst = reinterpret_cast<__gm__ int32_t*>(indices);
        for (uint32_t i = GetSubBlockIdx(); i < count; i += 2) {
            auto line = dst + (row + i) * wire::FastTokens;
            for (uint32_t j = 0; j < wire::FastTokens; ++j) line[j] = -1;
        }
    }
}

__aicore__ inline bool DecodeRecord(__gm__ uint32_t* batch, uint32_t b)
{
    const uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart], tokens = pools * wire::PoolTokens;
    return pools <= wire::MaxPools && start <= tokens && start + wire::DecodeRows - tokens < wire::PoolTokens &&
           batch[wire::FastRows] == wire::DecodeRows && batch[wire::QueryLow] == b * wire::DecodeRows &&
           !batch[wire::QueryHigh] && !batch[wire::PoolLow] && !batch[wire::PoolHigh];
}

template <class T>
__aicore__ inline bool ValidDecodeJob(const T& t, __gm__ uint32_t* batches, __gm__ uint32_t* job, uint32_t capacity,
                                      bool inRowOnly)
{
    const uint32_t b = job[wire::Request], parts = job[wire::Shards], shard = job[wire::ShardId];
    const uint32_t raw = job[wire::RawKeys];
    if (b >= t.batches || shard >= parts || parts > wire::MaxWaveParts || raw > 1 ||
        (inRowOnly && (parts > wire::LocalShards || raw)))
        return false;
    if (inRowOnly && parts != wire::LocalShards && parts != 1) return false;
    const auto record = batches + b * wire::BatchWords;
    const uint32_t pools = record[wire::FastPools], start = record[wire::FastStart];
    const uint32_t lo = job[wire::ShardBegin], hi = job[wire::ShardEnd], stride = job[wire::PoolStride];
    const uint32_t merge = shard * wire::DecodeTile;
    return DecodeRecord(record, b) && (!capacity || pools < capacity) && parts == record[wire::Splits] && hi <= pools &&
           hi == (shard + 1 == parts ? (start + wire::DecodeRows - 1) / wire::PoolTokens : lo + stride) &&
           stride <= wire::LegacyMaxPools && stride % wire::ShardAlignment == 0 && lo == shard * stride && hi >= lo &&
           (parts == 1 || (hi - lo >= wire::Slots - 1 && hi - lo <= wire::LegacyMaxPools &&
                           start / wire::PoolTokens >= lo + wire::Slots - 1)) &&
           (!raw || (parts > 1 && hi - lo <= 4096 && stride <= 4096 && pools <= wire::RawPoolsPerRow)) &&
           job[wire::MergeRow] == (parts > 1 && merge < wire::DecodeRows ? merge : UINT32_MAX);
}

template <class T>
__aicore__ inline void DecodeBalanced(const T& t, uint32_t core, __gm__ uint32_t* plan, GlobalTensor<F8> q,
                                      GlobalTensor<F8> k, __gm__ float* weights, __gm__ float* qs,
                                      GlobalTensor<float> ks, __gm__ int32_t* table, GlobalTensor<int32_t> out,
                                      GM_ADDR indices, __gm__ int32_t* status, GM_ADDR workspace)
{
    using namespace pki_plan;
    const auto records = plan + HeaderWords;
    const uint32_t capacity = plan[FullCapacity];
    uint32_t used = 0, b = 0, shard = 0, parts = 0;
    // All lanes must agree on ownership before any request-local wait.
    for (uint32_t i = 0; i < t.batches; ++i) {
        const auto req = records + i * BatchWords;
        const uint32_t n = req[Splits], g = req[FastPools];
        if (!DecodeRecord(req, i) || !n || n > MaxWaveParts || (capacity && g >= capacity) ||
            !SafeDecodeSplit(g, req[FastStart], n)) {
            pki_general::Reject(t, indices, status, core, -2);
            return;
        }
        if (core >= used && core < used + n) {
            b = i;
            shard = core - used;
            parts = n;
        }
        used += n;
    }
    if (used > t.cores || used != plan[Tasks]) {
        pki_general::Reject(t, indices, status, core, -2);
        return;
    }
    if (!parts) return;

    const auto req = records + b * BatchWords;
    const uint32_t pools = req[FastPools], start = req[FastStart], stride = DecodeStride(pools, parts);
    const uint32_t lo = shard * stride;
    const bool last = shard + 1 == parts;
    const uint32_t hi = last ? (start + DecodeRows - 1) / PoolTokens : lo + stride;
    const auto pages = table + uint64_t(b) * t.width;
    const uint64_t row = uint64_t(b) * t.rows;
    bool bad = pools > t.capacity;
    const uint32_t first = lo / t.block, end = bad ? first : ((last ? pools : hi) + t.block - 1) / t.block;
#pragma unroll 8
    for (uint32_t j = first; j < end; ++j) bad |= uint32_t(pages[j]) >= t.pages;
    if ASCEND_IS_AIC {
        if (!bad && (parts > 1 || hi > Slots - 1))
            Cube<3>(q[row * FastHeads * storage::Dimension], k, pages, hi - lo, 0, t.block, lo);
    } else {
        constexpr uint32_t rows = DecodeRows / VectorLanesPerCore;
        const uint32_t lane = GetSubBlockIdx(), sub = rows * lane;
        const uint64_t param = (row + sub) * FastHeads;
        const auto line = out[(row + sub) * FastTokens];
        if (parts == 1) {
            if (bad) {
                if (!lane) status[0] = -3;
                pki_blocks::Fill(line, 0, rows, 1);
            } else if (hi <= Slots - 1) {
                pki_blocks::WriteShort(line, start + sub, rows);
            } else if (pools > LegacyMaxPools) {
                Vector<rows, true>(weights + param, qs + param, ks, pages, hi, start + sub, line, nullptr, 0, nullptr,
                                   t.block);
            } else {
                Vector<rows>(weights + param, qs + param, ks, pages, hi, start + sub, line, nullptr, 0, nullptr,
                             t.block);
            }
            return;
        }
        const bool raw = stride <= 4096 && pools <= RawPoolsPerRow;
        const bool wide = stride > LegacyMaxPools;
        const uint32_t listWords = wide ? WideListWords : WaveListWords;
        auto base = reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace)) + b * DecodeRows * RawPoolsPerRow;
        const DecodeLists lists{base, parts, stride, RawPoolsPerRow, listWords, pools > LegacyMaxPools ? stride : 0,
                                raw};
        const auto dst = lists.Shard(sub, shard);
        if (bad) {
            if (!lane) status[0] = -3;
            pki_blocks::MarkBadShard(dst, rows, RawPoolsPerRow, raw ? hi - lo : 0);
        } else if (wide) {
            Vector<rows, true>(weights + param, qs + param, ks, pages, hi - lo, start + sub - PoolTokens * lo, line,
                               dst, lo, nullptr, t.block, RawPoolsPerRow, true);
        } else {
            Vector<rows>(weights + param, qs + param, ks, pages, hi - lo, start + sub - PoolTokens * lo, line,
                         raw ? nullptr : dst, lo, raw ? dst : nullptr, t.block, RawPoolsPerRow, pools > LegacyMaxPools);
        }
        auto counter = SelectionCounter(status, core, b);
        PublishSelection(counter);
        const uint32_t lanes = VectorLanesPerCore * parts, firstRow = VectorLanesPerCore * shard + lane;
        if (firstRow >= DecodeRows) return;
        WaitSelection(counter, lanes);
        for (uint32_t r = firstRow; r < DecodeRows; r += lanes) {
            const auto rowOut = out[(row + r) * FastTokens];
            // Relative u16 IDs are needed above 64K even when each shard fits.
            if (!lists.Merge(rowOut, r, start + r)) pki_blocks::Fill(rowOut, 0, 1, 1);
            if (r + lanes < DecodeRows) PipeBarrier<PIPE_ALL>();
        }
        RetireSelection(counter, lanes + MinGroups(lanes, DecodeRows));
    }
}

struct PrefillRange {
    uint32_t begin, stride, launches;
};

template <class T>
__aicore__ inline bool ValidPrefillWave(const T& t, __gm__ uint32_t* plan, __gm__ uint32_t* fields, uint32_t rows,
                                        uint32_t start)
{
    const uint32_t parts = fields[wire::DenseWaveParts], waveRows = fields[wire::DenseWaveRows];
    const uint32_t groups = rows / wire::LaunchRows, spare = groups % t.cores;
    if (parts != wire::UsedWaveParts(groups, t.cores, spare, start)) return false;
    if (!parts) return !waveRows;
    if (!t.canMerge || waveRows != spare * wire::LaunchRows) return false;
    // A corrupt wave must be rejected uniformly before any lane can wait
    // or merge a list that its peer will not publish.
    auto wave = reinterpret_cast<__gm__ wire::WaveJob*>(plan + wire::WaveBase);
    uint32_t c = 0;
    for (uint32_t row = 0; row < waveRows; row += wire::LaunchRows) {
        const uint32_t end = (start + row + wire::LaunchRows - 1) / wire::PoolTokens;
        const uint32_t stride = end / (parts * wire::ShardAlignment) * wire::ShardAlignment;
        for (uint32_t p = 0; p < parts; ++p, ++c) {
            if (wave[c].row != row || wave[c].begin != p * stride ||
                wave[c].count != (p + 1 == parts ? end - p * stride : stride) ||
                wave[c].mergeRow != wire::VectorLanesPerCore * c)
                return false;
        }
    }
    for (; c < t.cores; ++c) {
        if (wave[c].count || wave[c].mergeRow != wire::VectorLanesPerCore * c) return false;
    }
    return true;
}

template <class T>
__aicore__ inline bool PreparePrefillRange(const T& t, __gm__ uint32_t* plan, uint32_t core, uint32_t rows,
                                           uint32_t waveRows, uint32_t pools, uint32_t pack, PrefillRange& range)
{
    const uint32_t launches = rows / wire::LaunchRows - waveRows / wire::LaunchRows;
    const uint32_t full = launches / t.cores, extra = launches % t.cores;
    const uint32_t small = wire::PrefillTaskCount(full, pack), big = wire::PrefillTaskCount(full + 1, pack);
    const bool skew = wire::SkewPrefill(extra, t.cores, pools, rows);
    const bool more = core < extra;
    const uint32_t early = more ? core : extra;
    const uint32_t first = early * big + (core - early) * small, count = more ? big : small;
    range = {waveRows + (core + (skew && !more ? extra * full : 0)) * wire::LaunchRows,
             (skew ? (more ? extra : t.cores - extra) : t.cores) * wire::LaunchRows, full + more};
    auto prefixes = plan + wire::PrefixBase;
    return prefixes[core] == first && prefixes[core + 1] == first + count &&
           plan[wire::Tasks] == extra * big + (t.cores - extra) * small;
}

// Each group owns a disjoint sequence of whole requests. Validate only the
// used page prefix on both sides of the FIX handoff, before publishing flags.
template <class T>
__aicore__ inline void DecodeRequests(const T& t, uint32_t core, __gm__ uint32_t* batches, GlobalTensor<F8> q,
                                      GlobalTensor<F8> k, __gm__ float* weights, __gm__ float* qs,
                                      GlobalTensor<float> ks, __gm__ int32_t* table, GlobalTensor<int32_t> out,
                                      GM_ADDR indices, __gm__ int32_t* status, uint32_t capacity)
{
    for (uint32_t b = core; b < t.batches; b += t.cores) {
        const auto batch = batches + b * wire::BatchWords;
        const uint64_t row = uint64_t(b) * t.rows;
        const uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
        if (!DecodeRecord(batch, b) || batch[wire::Splits] != 1 || (capacity && pools >= capacity)) {
            PageError(status, indices, row, wire::DecodeRows, -2);
            continue;
        }
        auto pages = table + uint64_t(b) * t.width;
        uint32_t bad = pools > t.capacity;
        const uint32_t limit = bad ? 0 : (pools + t.block - 1) / t.block;
#pragma unroll 8
        for (uint32_t j = 0; j < limit; ++j) bad |= uint32_t(pages[j]) >= t.pages;
        if (bad) {
            PageError(status, indices, row, wire::DecodeRows);
            continue;
        }
        const uint32_t end = (start + wire::DecodeRows - 1) / wire::PoolTokens;
        if ASCEND_IS_AIC {
            Cube<3>(q[row * wire::FastHeads * storage::Dimension], k, pages, end, 0, t.block);
        } else {
            const uint32_t sub = 3 * GetSubBlockIdx();
            const uint64_t a = (row + sub) * wire::FastHeads;
            Vector<3, true>(weights + a, qs + a, ks, pages, end, start + sub, out[(row + sub) * wire::FastTokens],
                            nullptr, 0, nullptr, t.block);
        }
        if (b + t.cores < t.batches) {
            // Cube has consumed both releases from both AIVs. Acknowledge
            // locally before either consumer reissues its initial slot flags.
            AckHandoff();
        }
    }
}

extern "C" __global__ __aicore__ void fi_pool_key_indexer(GM_ADDR query, GM_ADDR pool_key, GM_ADDR weights,
                                                          GM_ADDR q_descale, GM_ADDR k_descale, GM_ADDR block_table,
                                                          GM_ADDR metadata, GM_ADDR indices, GM_ADDR status,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PkiTiling);
    GET_TILING_DATA(t, tiling);
    auto header = reinterpret_cast<__gm__ uint32_t*>(metadata);
    const uint32_t core = GetBlockIdx() / GetTaskRation();
    if (core >= t.cores || t.cores > wire::MaxCoreGroups) return;
    auto slot = reinterpret_cast<__gm__ int32_t*>(status) + wire::StatusWordsPerCore * core;
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx() && !t.softSync) {
            constexpr uint32_t slotQwords = wire::StatusWordsPerCore * sizeof(int32_t) / sizeof(uint64_t);
#pragma unroll
            for (uint32_t i = 0; i < slotQwords; ++i) reinterpret_cast<__gm__ uint64_t*>(slot)[i] = 0;
            if (!core) {
                auto tail = reinterpret_cast<__gm__ uint64_t*>(status) + slotQwords * t.cores;
                for (uint32_t i = 0; i < slotQwords * (wire::MaxCoreGroups - t.cores); ++i) tail[i] = 0;
            }
        }
    }
    const uint32_t version = header[wire::Version];
    const int32_t error = pki_general::PlanError(t, header, version);
    if (error) {
        pki_general::Reject(t, indices, slot, core, error);
        return;
    }
    // CANN AOT discovers keys from explicit key tests. Key 0 also needs the
    // general path for dense graph replays with no full query block.
    const bool general = wire::IsGeneralVersion(version);
    if (TILING_KEY_IS(1) && !general) {
        pki_general::Reject(t, indices, slot, core, -2);
        return;
    }
    if (general) {
        pki_general::Run(t, query, pool_key, weights, q_descale, k_descale, block_table, header, indices, slot, core,
                         version);
        return;
    }
    if (!TILING_KEY_IS(0)) {
        pki_general::Reject(t, indices, slot, core, -2);
        return;
    }
    if (version == wire::BlockVersion) {
        pki_blocks::Run(t, query, pool_key, weights, q_descale, k_descale, block_table, header, indices, slot,
                        workspace);
        return;
    }
    const bool pa = t.mode & wire::ModePaged, direct = pa && header[wire::DirectDecode] == 1;
    const bool balanced =
        pa && wire::CanBalanceDecode(t.batches, t.cores) && header[wire::DirectDecode] == wire::BalancedDecode;
    const bool largeBatch = t.batches == wire::LargeBatch;
    const uint32_t tile = header[wire::RowTile], taskCount = header[wire::Tasks];
    const bool split = pa && !header[wire::DirectDecode] && tile == wire::DecodeRows &&
                       taskCount == wire::LegacyCoreGroups &&
                       (wire::CanUseFourWay(t.batches, t.cores) || (largeBatch && t.cores >= wire::LegacyCoreGroups));
    const bool compact = pa && !header[wire::DirectDecode] && t.batches == wire::DecodeBatch &&
                         tile == wire::DecodeTile && taskCount == wire::DecodeCores;
    const bool decode = balanced ? tile == wire::DecodeRows && t.softSync
                        : direct ? tile == wire::DecodeRows && taskCount == t.batches
                                 : split || compact;
    const uint32_t launchesPerTask = tile / wire::LaunchRows;
    auto dense = pa ? nullptr : header + wire::DenseBase(version);
    if (!taskCount || taskCount > wire::MaxTasks || header[wire::TaskLimit] != wire::MaxTasks || header[wire::Merges] ||
        header[wire::MergeLimit] || header[wire::PartialLow] || header[wire::PartialHigh] || header[wire::RowsHigh] ||
        header[wire::PoolTile] != wire::TilePools ||
        (pa ? (!decode || (split && !t.canMerge) || header[wire::RowsLow] != wire::DecodeRows * t.batches)
            : (dense[wire::DenseTag] != wire::DynamicTag || header[wire::NeedsMerge] || !launchesPerTask ||
               tile % wire::LaunchRows || launchesPerTask > wire::MaxLaunchesPerTask ||
               (launchesPerTask & (launchesPerTask - 1)) || header[wire::RowsLow] < wire::LaunchRows))) {
        pki_general::Reject(t, indices, slot, core, -2);
        return;
    }
    if (pki_general::FastStale(t, header, pa, version)) {
        pki_general::Reject(t, indices, slot, core, -4);
        return;
    }
    if (split && core >= wire::LegacyCoreGroups) {
        // Extra groups have no v6 PA slot; their two AIVs still arrive.
        if ASCEND_IS_AIV {
            SyncSelection(t, slot, core);
        }
        return;
    }
    GlobalTensor<F8> q, k;
    GlobalTensor<float> ks;
    GlobalTensor<int32_t> out;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(query));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(pool_key));
    ks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_descale));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    auto batches = header + wire::HeaderWords;
    auto plan = header;
    auto tasks = plan + (largeBatch ? wire::LargeTasks : wire::TaskBase);
    auto prefixes = plan + wire::PrefixBase;
    const uint32_t activeRows = pa ? wire::DecodeRows : plan[wire::RowsLow];
    PrefillRange prefill{};
    bool validPrefillRange = false;
    if (!pa) {
        const uint32_t pools = batches[wire::FastPools], start = batches[wire::FastStart];
        const uint32_t tokens = pools * wire::PoolTokens, capacity = dense[wire::DenseCapacity];
        if (pools > wire::MaxLongPools || (capacity && pools >= capacity) || start > tokens + wire::PoolTokens - 1 ||
            start + activeRows - tokens >= wire::PoolTokens || batches[wire::FastRows] != activeRows ||
            batches[wire::Splits] != 1 || batches[wire::QueryLow] || batches[wire::QueryHigh] ||
            batches[wire::PoolLow] || batches[wire::PoolHigh] || !ValidPrefillWave(t, plan, dense, activeRows, start)) {
            pki_general::Reject(t, indices, slot, core, -2);
            return;
        }
        validPrefillRange =
            PreparePrefillRange(t, plan, core, activeRows, dense[wire::DenseWaveRows], pools, launchesPerTask, prefill);
    }
    // The plan uses logical rows. BSND strides and output padding come from Q.
    if (pa && t.rows > wire::DecodeRows) {
        if ASCEND_IS_AIV {
            LocalTensor<int32_t> padding(TPosition::VECCALC, 0, wire::FastTokens);
            Duplicate(padding, int32_t(-1), wire::FastTokens);
            Fence<HardEvent::V_MTE3>();
            const uint32_t unused = t.rows - wire::DecodeRows;
            const uint32_t groups = split && t.cores > wire::LegacyCoreGroups ? wire::LegacyCoreGroups : t.cores;
            for (uint32_t i = 2 * core + GetSubBlockIdx(); i < unused * t.batches; i += 2 * groups) {
                const uint64_t row = uint64_t(i / unused) * t.rows + wire::DecodeRows + i % unused;
                DataCopy(out[row * wire::FastTokens], padding, wire::FastTokens);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    // Direct records overlay all task/prefix/partner fields, including B16.
    if (direct) {
        const uint32_t capacity = plan[wire::FullCapacity];
        DecodeRequests(t, core, batches, q, k, reinterpret_cast<__gm__ float*>(weights),
                       reinterpret_cast<__gm__ float*>(q_descale), ks, reinterpret_cast<__gm__ int32_t*>(block_table),
                       out, indices, slot, capacity);
        return;
    }
    if (balanced) {
        DecodeBalanced(t, core, plan, q, k, reinterpret_cast<__gm__ float*>(weights),
                       reinterpret_cast<__gm__ float*>(q_descale), ks, reinterpret_cast<__gm__ int32_t*>(block_table),
                       out, indices, slot, workspace);
        return;
    }
    if (pa && split) {
        const uint32_t capacity = plan[largeBatch ? wire::LargeCapacity : wire::DecodeCapacity];
        auto job = tasks + core * wire::TaskWords;
        const uint32_t parts = job[wire::Shards];
        const uint32_t batchId = job[wire::Request], shard = job[wire::ShardId], rawKeys = job[wire::RawKeys];
        const bool inRowOnly = t.batches < wire::DecodeBatch || t.cores < wire::LegacyCoreGroups;
        const bool local = t.cores == wire::BalancedCoreGroups;
        const bool badJob = parts && (!ValidDecodeJob(t, batches, job, capacity, inRowOnly) ||
                                      (inRowOnly && core != wire::LocalShards * batchId + shard));
        bool invalidRequest = false;
        const uint32_t owner = core / wire::LocalShards;
        if (inRowOnly && owner < t.batches) {
            const uint32_t n = batches[owner * wire::BatchWords + wire::Splits];
            invalidRequest = n != 1 && n != wire::LocalShards;
            const uint32_t first = owner * wire::LocalShards;
            const uint32_t expectedStride = tasks[first * wire::TaskWords + wire::PoolStride];
            for (uint32_t s = 0; !invalidRequest && s < wire::LocalShards; ++s) {
                const auto peer = tasks + (first + s) * wire::TaskWords;
                invalidRequest = s < n ? (peer[wire::Request] != owner || peer[wire::ShardId] != s ||
                                          peer[wire::PoolStride] != expectedStride ||
                                          !ValidDecodeJob(t, batches, peer, capacity, true))
                                       : peer[wire::Shards] != 0;
            }
        }
        if (!parts || badJob || invalidRequest) {
            // Short requests leave empty slots. Both AIVs must still join.
            if ASCEND_IS_AIV {
                if (!local) SyncSelection(t, slot, core);
                if (invalidRequest && core % wire::LocalShards == 0)
                    PageError(slot, indices, uint64_t(owner) * t.rows, wire::DecodeRows, -2);
                else if ((badJob || invalidRequest) && !GetSubBlockIdx())
                    slot[0] = -2;
            }
            return;
        }
        const uint32_t stride = job[wire::PoolStride], lo = job[wire::ShardBegin], hi = job[wire::ShardEnd];
        auto batch = batches + wire::BatchWords * batchId;
        const uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
        const bool relative = pools > wire::LegacyMaxPools;
        auto pages = reinterpret_cast<__gm__ int32_t*>(block_table) + uint64_t(batchId) * t.width;
        const uint64_t row = uint64_t(t.rows) * batchId;
        bool partnerFailed = false;
        uint64_t partnerRow = 0;
        if (largeBatch && parts == 1) {
            const uint32_t partner = plan[wire::LargeCapacity + 1 + batchId];
            if (partner && partner <= t.batches) {
                const uint32_t other = partner - 1;
                const uint64_t firstRow = uint64_t(other) * t.rows;
                auto record = batches + wire::BatchWords * other;
                auto map = reinterpret_cast<__gm__ int32_t*>(block_table) + uint64_t(other) * t.width;
                const uint32_t length = record[wire::FastPools], pos = record[wire::FastStart];
                const uint32_t end = (pos + wire::DecodeRows - 1) / wire::PoolTokens;
                bool valid = DecodeRecord(record, other) && length <= t.capacity && (!capacity || length < capacity);
                for (uint32_t j = 0; valid && j < (length + t.block - 1) / t.block; ++j)
                    valid = uint32_t(map[j]) < t.pages;
                partnerFailed = !valid;
                partnerRow = firstRow;
                if (valid) {
                    if ASCEND_IS_AIC {
                        Cube<3>(q[firstRow * 2048], k, map, end, 0, t.block);
                    } else {
                        const uint32_t sub = 3 * GetSubBlockIdx();
                        Vector<3>(reinterpret_cast<__gm__ float*>(weights) + (firstRow + sub) * 16,
                                  reinterpret_cast<__gm__ float*>(q_descale) + (firstRow + sub) * 16, ks, map, end,
                                  pos + sub, out[(firstRow + sub) * 2048], nullptr, 0, nullptr, t.block);
                    }
                    AckHandoff();
                }
            }
        }
        const uint32_t mergeRow = job[wire::MergeRow];
        // Bad pages skip all reads but still publish a marker and arrive.
        bool failed = pools > t.capacity;
        const uint32_t firstPage = lo / t.block;
        const uint32_t limit = failed ? firstPage : ((shard + 1 == parts ? pools : hi) + t.block - 1) / t.block;
#pragma unroll 8
        for (uint32_t j = firstPage; j < limit; ++j) failed |= uint32_t(pages[j]) >= t.pages;
        if ASCEND_IS_AIC {
            if (!failed) Cube<3>(q[row * 2048], k, pages, hi - lo, 0, t.block, lo);
        } else {
            uint32_t sub = 3 * GetSubBlockIdx();
            // Up to four lists fit in a physical output row. The workspace
            // instead reserves exactly six logical rows per request, even
            // for padded Q. All offsets below are relative to this request.
            constexpr uint32_t extendedPitch = wire::MaxWaveParts * wire::WaveListWords;
            static_assert(extendedPitch <= wire::RawPoolsPerRow, "workspace row");
            const bool extended = parts > storage::LocalShards && !rawKeys;
            __gm__ uint16_t* requestSpace = nullptr;
            if (rawKeys || extended)
                requestSpace = reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace)) +
                               batchId * wire::DecodeRows * wire::RawPoolsPerRow;
            auto raw = rawKeys ? requestSpace : nullptr;
            const uint32_t listPitch = extended ? extendedPitch : storage::RowWords;
            auto scratch =
                extended ? requestSpace : reinterpret_cast<__gm__ uint16_t*>(indices) + row * storage::RowWords;
            if (!failed) {
                auto w = reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16;
                auto scales = reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16;
                if (parts == 1 && relative) {
                    // A near-capacity request may fail the four-way tail test and need wide direct IDs.
                    Vector<3, true>(w, scales, ks, pages, hi, start + sub, out[(row + sub) * 2048], nullptr, 0, nullptr,
                                    t.block);
                } else {
                    Vector<3>(w, scales, ks, pages, hi - lo, start + sub - 4 * lo, out[(row + sub) * 2048],
                              parts > 1 && !raw ? scratch + sub * listPitch + shard * storage::ShardWords : nullptr, lo,
                              raw ? raw + sub * wire::RawPoolsPerRow + lo : nullptr, t.block, listPitch, relative);
                }
            }
            if (failed && parts > 1) {
                if (raw) {
                    pki_blocks::MarkBadShard(raw + sub * wire::RawPoolsPerRow + lo, 3, wire::RawPoolsPerRow, hi - lo);
                } else if (!raw) {
                    pki_blocks::MarkBadShard(scratch + sub * listPitch + shard * storage::ShardWords, 3, listPitch);
                }
            }
            if (local && parts > 1) {
                PublishSelection(SelectionCounter(slot, core, batchId));
            } else if (!local) {
                SyncSelection(t, slot, core);
            }
            if (partnerFailed) PageError(slot, indices, partnerRow, wire::DecodeRows);
            if (failed && !GetSubBlockIdx()) slot[0] = -3;
            if (failed && parts == 1) PageError(slot, indices, row, wire::DecodeRows);
            auto counter = local && parts > 1 ? SelectionCounter(slot, core, batchId) : nullptr;
            if (counter && mergeRow < wire::DecodeRows) WaitSelection(counter, 2 * parts);
            PipeBarrier<PIPE_ALL>();
            // Two shards have four AIVs for six rows; the first pair owns rows 4/5 too.
            for (uint32_t m = mergeRow; m < wire::DecodeRows; m += parts * wire::DecodeTile) {
                uint32_t r = m + GetSubBlockIdx();
                auto partial = scratch + r * listPitch;
                const bool good =
                    raw ? MergeRaw(raw + r * wire::RawPoolsPerRow, out[(row + r) * 2048], start + r, stride, parts)
                        : MergeShards(partial, out[(row + r) * 2048], start + r, parts, relative ? stride : 0);
                if (!good) {
                    if (!GetSubBlockIdx()) slot[0] = -3;
                    pki_blocks::Fill(out[(row + r) * 2048], 0, 1, 1);
                }
                // B16 reuses the merge arena for a second row. Drain the previous
                // vector reads and output DMA before MTE2 replaces its inputs.
                if (m + parts * wire::DecodeTile < wire::DecodeRows) PipeBarrier<PIPE_ALL>();
            }
            if (counter && mergeRow < wire::DecodeRows) RetireSelection(counter, 2 * parts + wire::DecodeRows);
        }
        return;
    }
    const bool hasFullLaunch = validPrefillRange && prefill.launches;
    if (!pa) {
        const uint32_t parts = dense[wire::DenseWaveParts];
        if (parts) {
            auto wave = reinterpret_cast<__gm__ wire::WaveJob*>(plan + wire::WaveBase) + core;
            const uint32_t row = wave->row;
            const uint32_t start = batches[wire::FastStart] + row;
            const uint32_t lo = wave->begin, size = wave->count;
            auto lists = reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace));
            if (size) {
                if ASCEND_IS_AIC {
                    Cube<4>(q[row * 2048], k[uint64_t(lo) * storage::Dimension], nullptr, size);
                } else {
                    const uint32_t sub = GetSubBlockIdx() * 4;
                    Vector<4, true>(reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16,
                                    reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16, ks[lo], nullptr,
                                    size, start + sub - lo * wire::PoolTokens, out[(row + sub) * wire::FastTokens],
                                    lists + (core * wire::LaunchRows + sub) * wire::WaveListWords, lo);
                }
                AckHandoff();
            }
            if ASCEND_IS_AIV {
                const bool local = t.cores == wire::BalancedCoreGroups;
                __gm__ uint32_t* counter = nullptr;
                if (local && size) {
                    counter = SelectionCounter(slot, core, row / wire::LaunchRows);
                    PublishSelection(counter);
                } else if (!local) {
                    SyncSelection(t, slot, core);
                }
                const uint32_t mergeRow = wave->mergeRow + GetSubBlockIdx();
                const uint32_t waveSize = wire::LaunchRows;
                const uint32_t owned = 2 * (core % parts) + GetSubBlockIdx();
                if (local ? size && owned < waveSize : mergeRow < dense[wire::DenseWaveRows]) {
                    const uint32_t begin = local ? row + owned : mergeRow;
                    const uint32_t end = local ? row + waveSize : mergeRow + 1;
                    const uint32_t startToken = batches[wire::FastStart];
                    if (local) WaitSelection(counter, 2 * parts);
                    for (uint32_t r = begin; r < end; r += 2 * parts) {
                        const auto offset = ((r / waveSize) * parts * waveSize + r % waveSize) * wire::WaveListWords;
                        auto partial = lists + offset;
                        MergeShards(partial, out[r * wire::FastTokens], startToken + r, parts, 0,
                                    waveSize * wire::WaveListWords);
                        if (r + 2 * parts < end) PipeBarrier<PIPE_ALL>();
                    }
                    if (local) RetireSelection(counter, 2 * parts + wire::MinGroups(2 * parts, waveSize));
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        // The final incomplete launch has no padded Q storage. One group
        // per row uses the bounded single-row path. Idle AIVs pad physical rows.
        if ASCEND_IS_AIV {
            if (activeRows < t.rows) {
                LocalTensor<int32_t> padding(TPosition::VECCALC, 0, wire::FastTokens);
                Duplicate(padding, int32_t(-1), wire::FastTokens);
                Fence<HardEvent::V_MTE3>();
                for (uint32_t row = activeRows + 2 * core + GetSubBlockIdx(); row < t.rows; row += 2 * t.cores)
                    DataCopy(out[row * wire::FastTokens], padding, wire::FastTokens);
                PipeBarrier<PIPE_ALL>();
            }
        }
        const uint32_t fullRows = activeRows / wire::LaunchRows * wire::LaunchRows;
        for (uint32_t row = fullRows + core; row < activeRows; row += t.cores) {
            uint32_t pos = batches[wire::FastStart] + row, history = pos / wire::PoolTokens;
            if ASCEND_IS_AIC {
                if (history >= wire::Slots) {
                    Cube<2, true>(q[row * 2048], k, nullptr, history, wire::FastHeads);
                    if (row + t.cores < activeRows || hasFullLaunch) AckHandoff(true);
                }
            } else {
                if (!GetSubBlockIdx()) {
                    pki_general::Selector sel;
                    GlobalTensor<float> w, scale;
                    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
                    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_descale));
                    if (history >= wire::Slots)
                        pki_general::VectorRow(sel, w[row * 16], scale[row * 16], ks, nullptr, t.block, 16, 0, history,
                                               wire::Slots - 1);
                    sel.Write(out[row * wire::FastTokens], wire::FastTokens, wire::PoolTokens, pos, true);
                    if (history >= wire::Slots && (row + t.cores < activeRows || hasFullLaunch)) AckHandoff(true);
                }
            }
        }
        if (!validPrefillRange) {
            if ASCEND_IS_AIV {
                if (!GetSubBlockIdx()) slot[0] = -2;
                // The bounds come from the schedule math, not from the bad
                // prefix. These are only this group's full blocks, not wave rows.
                const uint32_t sub = GetSubBlockIdx() * (wire::LaunchRows / 2);
                for (uint32_t i = 0; i < prefill.launches; ++i) {
                    const uint32_t row = prefill.begin + i * prefill.stride + sub;
                    pki_blocks::Fill(out, row, row + wire::LaunchRows / 2, 1);
                }
            }
            return;
        }
    }
    if (core >= plan[wire::Cores]) return;
    uint32_t first = prefixes[core], limit = prefixes[core + 1];
    // Dense prefixes were checked against their exact derived range. Compact
    // decode has exactly one two-row task per working group.
    if (pa && (first != core || limit != core + 1)) {
        PageError(
            slot, indices,
            uint64_t(core / wire::DecodeTasksPerBatch) * t.rows + core % wire::DecodeTasksPerBatch * wire::DecodeTile,
            wire::DecodeTile, -2);
        return;
    }
    if (first == limit) return;
    const uint32_t b = tasks[wire::TaskWords * first + wire::Request];
    const uint32_t decodeBegin = core % wire::DecodeTasksPerBatch * wire::DecodeTile;
    if (pa && b != core / wire::DecodeTasksPerBatch) {
        PageError(slot, indices, uint64_t(core / wire::DecodeTasksPerBatch) * t.rows + decodeBegin, wire::DecodeTile,
                  -2);
        return;
    }
    auto batch = batches + wire::BatchWords * (pa ? b : 0);
    const uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
    const uint64_t qBase = pa ? uint64_t(b) * t.rows : 0;
    const uint32_t capacity = pa ? plan[wire::DecodeCapacity] : 0;
    if (pa && (!DecodeRecord(batch, b) || batch[wire::Splits] != 1 || (capacity && pools >= capacity))) {
        PageError(slot, indices, qBase + decodeBegin, wire::DecodeTile, -2);
        return;
    }
    auto pages = pa ? reinterpret_cast<__gm__ int32_t*>(block_table) + uint64_t(b) * t.width : nullptr;
    if (pages) {
        uint32_t invalid = pools > t.capacity;
        uint32_t count = invalid ? 0 : (pools + t.block - 1) / t.block;
#pragma unroll 8
        for (uint32_t j = 0; j < count; ++j) invalid |= uint32_t(pages[j]) >= t.pages;
        if (invalid) {
            PageError(slot, indices, qBase + decodeBegin, wire::DecodeTile);
            return;
        }
    }
    for (uint32_t taskId = first; taskId < limit; ++taskId) {
        auto task = tasks + wire::TaskWords * taskId;
        const uint32_t begin = task[wire::BeginRow], count = task[wire::RowCount];
        const uint32_t step = pa ? wire::DecodeTile : wire::LaunchRows;
        const uint32_t rowStride = task[wire::BeginPool];  // unused K origin in dense tasks
        const uint32_t stride = pa ? step : (rowStride ? rowStride : step * t.cores);
        const uint32_t done = (taskId - first) * launchesPerTask;
        const uint32_t expectedBegin = pa ? decodeBegin : prefill.begin + done * prefill.stride;
        const uint32_t remaining = pa ? 1 : prefill.launches - done;
        const uint32_t expectedCount = pa || remaining < launchesPerTask ? remaining : launchesPerTask;
        const uint32_t expectedEnd =
            (start + expectedBegin + (expectedCount - 1) * stride + step - 1) / wire::PoolTokens;
        if (begin != expectedBegin || count != expectedCount * step || task[wire::Request] != (pa ? b : 0) ||
            (pa ? rowStride != 0 : stride != prefill.stride) || task[wire::EndPool] != expectedEnd ||
            task[wire::Split] || task[wire::Merge] != UINT32_MAX) {
            if (pa) {
                PageError(slot, indices, qBase + decodeBegin, wire::DecodeTile, -2);
            } else if ASCEND_IS_AIV {
                if (!GetSubBlockIdx()) slot[0] = -2;
                const uint32_t sub = GetSubBlockIdx() * (wire::LaunchRows / 2);
                for (uint32_t i = done; i < prefill.launches; ++i) {
                    const uint32_t row = prefill.begin + i * prefill.stride + sub;
                    pki_blocks::Fill(out, row, row + wire::LaunchRows / 2, 1);
                }
            }
            return;
        }
        for (uint32_t launch = 0; launch < count / step; ++launch) {
            uint32_t r = begin + launch * stride;
            const uint64_t row = qBase + r;
            const uint32_t end = (start + r + step - 1) / wire::PoolTokens;
            if ASCEND_IS_AIC {
                if (pa)
                    Cube<1>(q[row * 2048], k, pages, end, 0, t.block);
                else
                    Cube<4>(q[row * 2048], k, nullptr, end);
            } else {
                uint32_t sub = GetSubBlockIdx() * (step / 2);
                auto w = reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16;
                auto qs = reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16;
                if (pa)
                    Vector<1>(w, qs, ks, pages, end, start + r + sub, out[(row + sub) * 2048], nullptr, 0, nullptr,
                              t.block);
                else if (end > wire::MaxPrefillPools || ((task[wire::Reserved] >> (launch * wire::StrategyBits)) & 3U))
                    Vector<4, true>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
                else
                    Vector<4>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
            }
            if (!pa && (launch + 1 < count / step || taskId + 1 < limit)) AckHandoff();
        }
    }
}
