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
template <uint32_t Rows, bool Single = false, bool Pair = false>
__aicore__ inline void Cube(GlobalTensor<F8> q, GlobalTensor<F8> k, __gm__ int32_t* pages, uint32_t end,
                            uint32_t heads = 0, uint32_t page = 0, uint32_t origin = 0)
{
    using Layout = storage::CubeLayout<Rows, Single>;
    constexpr uint32_t M = Layout::m, keyTile = Layout::key;
    LocalTensor<F8> qa(TPosition::A1, 0, Layout::query),
        ka(TPosition::A1, Layout::query * sizeof(F8), storage::Buffers * keyTile);
    LocalTensor<F8> a(TPosition::A2, 0, Layout::query), b(TPosition::B2, 0, storage::Buffers * keyTile);
    constexpr uint32_t depth = storage::Buffers;
    LocalTensor<float> c(TPosition::CO1, 0, Layout::accum * depth);
    Nd2NzParams nd{1, M, 128, 0, 128, M, 1, 0};
    if constexpr (Single || Pair) nd.nValue = heads;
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
    if constexpr (!Single && !Pair && Rows < 4) {
        if (end && page != storage::Tile) tile.Fetch(pages, 0, end, page, origin);
    }
    for (uint32_t g = 0; g < end; g += 128) {
        uint16_t slot = (g / 128) & 1;
        if (g >= 256) WaitFlag<HardEvent::MTE1_MTE2>(slot);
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
        } else if constexpr (Rows >= 4) {
            nd.nValue = end - g < 128 ? end - g : 128;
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
template <uint16_t Rows, uint32_t Window, uint16_t Heads = 16>
__simd_vf__ inline void Score128(__ubuf__ uint16_t* out, __ubuf__ float* dots, __ubuf__ float* params,
                                 __ubuf__ float* keys)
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
    for (uint16_t row = 0; row < Rows; ++row) {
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
                            shard.SetGlobalBuffer(partial + (Long ? wire::WaveListWords : listPitch) * i);
                            Fence<HardEvent::V_MTE3>();
                            DataCopy(shard, next, 1024);
                            // Each row has its own carry; the caller drains MTE3
                            // before the shard barrier and UB reuse.
                            continue;
                        }
                        if (!fullDecode && !finalIds) {
                            Widen511(winners + wire::Slots, result);
                            PipeBarrier<PIPE_V>();
                        }
                        Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ int32_t*>(result), 2044, 4 * history, 2045 + (t + i) % 4);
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
            Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr()), 4 * n, 4 * history, 4 * n + 1 + (t + i) % 4);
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
                                   uint32_t relativeStride)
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
    DataCopyParams shards{uint16_t(parts), 32, 32, 0};
    DataCopy(keys, src, shards);
    DataCopy(ids, src[512], shards);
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
    Expand(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
           reinterpret_cast<__ubuf__ int32_t*>(wide.GetPhyAddr()), 2044, t / 4 * 4, 2045 + t % 4);
    Fence<HardEvent::V_MTE3>();
    // Carry511 clears the final key. Read the DMA copy after vector work
    // so the error check doesn't stall threshold selection.
    Fence<HardEvent::MTE2_S>();
    uint16_t error = keys.GetValue(511) | keys.GetValue(1023);
    if (parts >= 3) error |= keys.GetValue(1535);
    for (uint32_t i = 4; i <= parts; ++i) error |= keys.GetValue(i * wire::Slots - 1);
    if (error) return false;
    DataCopy(out, dst, 2048);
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
    Expand(Ptr(dst), reinterpret_cast<__ubuf__ int32_t*>(Ptr(wide)), 2044, n * 4, 2045 + pos % 4);
    Fence<HardEvent::MTE2_S>();
    bool failed = false;
    for (uint32_t i = 0; i < parts; ++i) failed |= keys.GetValue(i * stride) == 0;
    Fence<HardEvent::V_MTE3>();
    if (failed) return false;
    DataCopy(out, dst, 2048);
    Fence<HardEvent::MTE3_V>();
    return true;
}
__aicore__ inline void PageError(__gm__ int32_t* status, GM_ADDR indices, uint32_t row, uint32_t count,
                                 int32_t code = -3)
{
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) status[0] = code;
        auto dst = reinterpret_cast<__gm__ int32_t*>(indices);
        for (uint32_t i = GetSubBlockIdx(); i < count; i += 2) {
            auto line = dst + uint64_t(row + i) * wire::FastTokens;
            for (uint32_t j = 0; j < wire::FastTokens; ++j) line[j] = -1;
        }
    }
}

// Each group owns a disjoint sequence of whole requests. Validate only the
// used page prefix on both sides of the FIX handoff, before publishing flags.
template <class T>
__aicore__ inline void DecodeRequests(const T& t, uint32_t core, __gm__ uint32_t* batches, GlobalTensor<F8> q,
                                      GlobalTensor<F8> k, __gm__ float* weights, __gm__ float* qs,
                                      GlobalTensor<float> ks, __gm__ int32_t* table, GlobalTensor<int32_t> out,
                                      GM_ADDR indices, __gm__ int32_t* status)
{
    for (uint32_t b = core; b < t.batches; b += wire::CoreGroups) {
        const auto batch = batches + b * wire::BatchWords;
        const uint32_t row = b * t.rows, pools = batch[wire::FastPools], start = batch[wire::FastStart];
        const uint32_t tokens = pools * wire::PoolTokens;
        if (pools > wire::MaxPools || start > tokens || start + wire::DecodeRows - tokens >= wire::PoolTokens ||
            batch[wire::FastRows] != wire::DecodeRows || batch[wire::QueryLow] != b * wire::DecodeRows ||
            batch[wire::QueryHigh] || batch[wire::Splits] != 1) {
            PageError(status, indices, row, wire::DecodeRows, -2);
            continue;
        }
        auto pages = table + b * t.width;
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
            Cube<3>(q[uint64_t(row) * wire::FastHeads * storage::Dimension], k, pages, end, 0, t.block);
        } else {
            const uint32_t sub = 3 * GetSubBlockIdx(), a = (row + sub) * wire::FastHeads;
            Vector<3, true>(weights + a, qs + a, ks, pages, end, start + sub,
                            out[uint64_t(row + sub) * wire::FastTokens], nullptr, 0, nullptr, t.block);
        }
        if (b + wire::CoreGroups < t.batches) {
            // Cube has consumed both releases from both AIVs. Acknowledge
            // locally before either consumer reissues its initial slot flags.
            constexpr uint16_t drained = storage::Buffers;
            if ASCEND_IS_AIC {
                CrossCoreSetFlag<4, PIPE_FIX>(drained);
                CrossCoreSetFlag<4, PIPE_FIX>(drained + 16);
            } else {
                PipeBarrier<PIPE_ALL>();
                CrossCoreWaitFlag<4, PIPE_V>(drained);
            }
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
    auto slot = reinterpret_cast<__gm__ int32_t*>(status) + 16 * (GetBlockIdx() / GetTaskRation());
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) reinterpret_cast<__gm__ uint64_t*>(slot)[i] = 0;
        }
    }
    if (TILING_KEY_IS(1)) {
        pki_general::Run(t, query, pool_key, weights, q_descale, k_descale, block_table, header, indices, slot);
        return;
    }
    if (!TILING_KEY_IS(0)) return;
    const bool pa = t.mode & wire::ModePaged, direct = header[wire::DirectDecode] == 1;
    const bool largeBatch = t.batches == wire::LargeBatch;
    const bool shardBatch = t.batches >= wire::MinShardBatch && t.batches <= wire::DecodeBatch;
    const bool sixRows = header[wire::RowTile] == wire::DecodeRows && header[wire::Cores] == wire::CoreGroups;
    const bool split = sixRows && header[wire::Tasks] == wire::CoreGroups && (shardBatch || largeBatch);
    const bool compact = t.batches == wire::DecodeBatch && header[wire::RowTile] == wire::DecodeTile &&
                         header[wire::Cores] == wire::DecodeCores;
    const bool decode = direct ? (sixRows && header[wire::Tasks] == t.batches) : (split || compact);
    if (header[wire::Version] != wire::FastVersion || header[wire::Status] || header[wire::Batches] != t.batches ||
        header[wire::DirectDecode] > 1 || pki_general::FastPaged(header) != pa ||
        (pa ? !decode
            : (header[wire::PrefillTag] != wire::DynamicTag ||
               header[wire::RowTile] > wire::MaxLaunchesPerTask * wire::LaunchRows)) ||
        pki_general::FastStale(t, header, pa)) {
        pki_general::Run(t, query, pool_key, weights, q_descale, k_descale, block_table, header, indices, slot);
        return;
    }
    uint32_t core = GetBlockIdx() / GetTaskRation();
    GlobalTensor<F8> q, k;
    GlobalTensor<float> ks;
    GlobalTensor<int32_t> out;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(query));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(pool_key));
    ks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_descale));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    auto batches = header + wire::HeaderWords;
    // The plan uses logical rows. BSND strides and output padding come from Q.
    if (pa && t.rows > wire::DecodeRows) {
        if ASCEND_IS_AIV {
            LocalTensor<int32_t> padding(TPosition::VECCALC, 0, wire::FastTokens);
            Duplicate(padding, int32_t(-1), wire::FastTokens);
            Fence<HardEvent::V_MTE3>();
            const uint32_t unused = t.rows - wire::DecodeRows;
            for (uint32_t i = 2 * core + GetSubBlockIdx(); i < unused * t.batches; i += 2 * wire::CoreGroups) {
                const uint32_t row = i / unused * t.rows + wire::DecodeRows + i % unused;
                DataCopy(out[uint64_t(row) * wire::FastTokens], padding, wire::FastTokens);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    // Direct records overlay all task/prefix/partner fields, including B16.
    if (direct) {
        DecodeRequests(t, core, batches, q, k, reinterpret_cast<__gm__ float*>(weights),
                       reinterpret_cast<__gm__ float*>(q_descale), ks, reinterpret_cast<__gm__ int32_t*>(block_table),
                       out, indices, slot);
        return;
    }
    auto plan = header;
    auto tasks = plan + (largeBatch ? wire::LargeTasks : wire::TaskBase);
    if (pa && split) {
        // B6/B7 leave gaps after short requests and at the end of the wave.
        // Skip their task reads but keep both AIVs on the common barrier path.
        const uint32_t owner = core / storage::LocalShards;
        const bool assigned =
            t.batches >= wire::DecodeBatch ||
            (owner < t.batches && core % storage::LocalShards < batches[owner * wire::BatchWords + wire::Splits]);
        uint32_t batchId = 0, stride = 0, lo = 0, hi = 0, parts = 0, mergeRow = UINT32_MAX, shard = 0;
        bool rawKeys = false;
        if (assigned) {
            auto job = tasks + core * wire::TaskWords;
            batchId = job[wire::Request];
            stride = job[wire::PoolStride];
            lo = job[wire::ShardBegin];
            hi = job[wire::ShardEnd];
            parts = job[wire::Shards];
            mergeRow = job[wire::MergeRow];
            shard = job[wire::ShardId];
            rawKeys = job[wire::RawKeys];
        }
        auto batch = batches + wire::BatchWords * batchId;
        uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
        const bool relative = shardBatch && pools > wire::LegacyMaxPools;
        bool active = shard < parts;
        auto pages = reinterpret_cast<__gm__ int32_t*>(block_table) + batchId * t.width;
        const uint32_t row = t.rows * batchId;
        if (largeBatch && parts == 1) {
            const uint32_t partner = plan[wire::LargeCapacity + 1 + batchId];
            if (partner && partner <= t.batches) {
                const uint32_t other = partner - 1, firstRow = other * t.rows;
                auto record = batches + wire::BatchWords * other;
                auto map = reinterpret_cast<__gm__ int32_t*>(block_table) + other * t.width;
                const uint32_t length = record[wire::FastPools], pos = record[wire::FastStart];
                const uint32_t end = (pos + wire::DecodeRows - 1) / wire::PoolTokens;
                bool valid = length <= t.capacity && end <= length;
                for (uint32_t j = 0; valid && j < (length + t.block - 1) / t.block; ++j)
                    valid = uint32_t(map[j]) < t.pages;
                if (!valid) {
                    PageError(slot, indices, firstRow, wire::DecodeRows);
                } else if ASCEND_IS_AIC {
                    Cube<3>(q[firstRow * 2048], k, map, end, 0, t.block);
                } else {
                    const uint32_t sub = 3 * GetSubBlockIdx();
                    Vector<3>(reinterpret_cast<__gm__ float*>(weights) + (firstRow + sub) * 16,
                              reinterpret_cast<__gm__ float*>(q_descale) + (firstRow + sub) * 16, ks, map, end,
                              pos + sub, out[(firstRow + sub) * 2048], nullptr, 0, nullptr, t.block);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        bool failed = false;
        if (active) {
            uint32_t bad =
                pools > t.capacity || hi > pools || hi <= lo || start > 4 * pools || start + 6 - 4 * pools > 3;
            bad |= pools > wire::MaxPools || hi - lo > wire::LegacyMaxPools;
            const uint32_t firstPage = lo / t.block;
            const uint32_t limit = bad ? firstPage : ((shard + 1 == parts ? pools : hi) + t.block - 1) / t.block;
#pragma unroll 8
            for (uint32_t j = firstPage; j < limit; ++j) bad |= uint32_t(pages[j]) >= t.pages;
            bad |= batch[wire::FastRows] != wire::DecodeRows || batch[wire::QueryLow] != batchId * wire::DecodeRows;
            failed = bad;
            active = !bad;
        }
        if ASCEND_IS_AIC {
            if (active) Cube<3>(q[row * 2048], k, pages, hi - lo, 0, t.block, lo);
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
            if (active)
                Vector<3>(reinterpret_cast<__gm__ float*>(weights) + (row + sub) * 16,
                          reinterpret_cast<__gm__ float*>(q_descale) + (row + sub) * 16, ks, pages, hi - lo,
                          start + sub - 4 * lo, out[(row + sub) * 2048],
                          parts > 1 && !raw ? scratch + sub * listPitch + shard * storage::ShardWords : nullptr, lo,
                          raw ? raw + sub * wire::RawPoolsPerRow + lo : nullptr, t.block, listPitch, relative);
            if (failed && parts > 1) {
                for (uint32_t r = sub; r < sub + 3; ++r) {
                    if (raw) {
                        raw[r * wire::RawPoolsPerRow + lo] = 0;
                        continue;
                    }
                    auto dst = scratch + r * listPitch + shard * storage::ShardWords;
                    for (uint32_t i = 0; i < storage::ShardWords; ++i) dst[i] = UINT16_MAX;
                }
                DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(out);
            }
            // Direct rows are disjoint from all shard buffers. Only the
            // publishing cores need a pipeline drain before the common barrier.
            if (parts > 1) PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (failed && parts == 1) PageError(slot, indices, row, 6);
            // Two shards have four AIVs for six rows; the first pair owns rows 4/5 too.
            for (; (active || failed) && mergeRow < 6; mergeRow += parts * wire::DecodeTile) {
                uint32_t r = mergeRow + GetSubBlockIdx();
                auto partial = scratch + r * listPitch;
                bool good =
                    raw ? MergeRaw(raw + r * wire::RawPoolsPerRow, out[(row + r) * 2048], start + r, stride, parts)
                        : MergeShards(partial, out[(row + r) * 2048], start + r, parts, relative ? stride : 0);
                if (!good) PageError(slot, indices, row + mergeRow, 2);
                // B16 reuses the merge arena for a second row. Drain the previous
                // vector reads and output DMA before MTE2 replaces its inputs.
                if (parts == 2 && mergeRow == 0) PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }
    const uint32_t activeRows = pa ? wire::DecodeRows : plan[wire::RowsLow];
    uint32_t tile = pa ? wire::DecodeTile : plan[wire::RowTile];
    if (!pa) {
        const uint32_t parts = plan[wire::WaveParts];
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
            }
            if ASCEND_IS_AIV {
                PipeBarrier<PIPE_ALL>();
                SyncAll<true>();
                const uint32_t mergeRow = wave->mergeRow + GetSubBlockIdx();
                if (mergeRow < plan[wire::WaveRows]) {
                    pki_general::Selector sel;
                    GlobalTensor<uint16_t> src;
                    src.SetGlobalBuffer(lists + ((mergeRow / wire::LaunchRows) * parts * wire::LaunchRows +
                                                 mergeRow % wire::LaunchRows) *
                                                    wire::WaveListWords);
                    for (uint32_t i = 0; i < parts; ++i) {
                        const auto offset = i * wire::LaunchRows * wire::WaveListWords;
                        DataCopy(sel.keys[i * wire::Slots], src[offset], wire::Slots);
                        DataCopy(sel.ids[i * wire::Slots], src[offset + wire::Slots], wire::Slots);
                    }
                    Fence<HardEvent::MTE2_V>();
                    sel.Select(parts * wire::Slots, wire::Slots - 1);
                    sel.Write(out[mergeRow * wire::FastTokens], wire::FastTokens, wire::PoolTokens,
                              batches[wire::FastStart] + mergeRow, true);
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
                for (uint32_t row = activeRows + 2 * core + GetSubBlockIdx(); row < t.rows; row += 2 * wire::CoreGroups)
                    DataCopy(out[row * wire::FastTokens], padding, wire::FastTokens);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (core < activeRows % wire::LaunchRows) {
            uint32_t row = activeRows / wire::LaunchRows * wire::LaunchRows + core;
            uint32_t pos = batches[wire::FastStart] + row, history = pos / wire::PoolTokens;
            if ASCEND_IS_AIC {
                if (history >= wire::Slots) Cube<2, true>(q[row * 2048], k, nullptr, history, wire::FastHeads);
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
                }
            }
        }
    }
    if (plan[wire::Cores] != (pa ? wire::DecodeCores : wire::CoreGroups) || plan[wire::Tasks] > wire::MaxTasks ||
        plan[wire::Merges] || plan[wire::TaskLimit] != wire::MaxTasks || plan[wire::MergeLimit] ||
        plan[wire::PartialLow] || plan[wire::PartialHigh] || plan[wire::RowsLow] != activeRows * t.batches ||
        plan[wire::RowsHigh] || plan[wire::RowTile] != tile || plan[wire::PoolTile] != wire::TilePools ||
        core >= plan[wire::Cores])
        return;
    auto prefixes = plan + wire::PrefixBase;
    uint32_t first = prefixes[core], limit = prefixes[core + 1];
    if (first >= limit || limit > plan[wire::Tasks] || limit - first > (pa ? 1 : wire::MaxTasks / wire::CoreGroups))
        return;
    uint32_t b = tasks[wire::TaskWords * first + wire::Request];
    if (b >= t.batches) return;
    auto batch = batches + wire::BatchWords * b;
    uint32_t pools = batch[wire::FastPools], start = batch[wire::FastStart];
    if (batch[wire::QueryLow] != b * activeRows || batch[wire::QueryHigh] || batch[wire::FastRows] != activeRows ||
        batch[wire::Splits] != 1 || (!pa && pools > t.capacity) || start > 4 * pools + 3 ||
        start + activeRows < 4 * pools || start + activeRows > 4 * pools + 3)
        return;
    auto pages = pa ? reinterpret_cast<__gm__ int32_t*>(block_table) + b * t.width : nullptr;
    if (pages) {
        uint32_t invalid = pools > t.capacity;
        uint32_t count = invalid ? 0 : (pools + t.block - 1) / t.block;
#pragma unroll 8
        for (uint32_t j = 0; j < count; ++j) invalid |= uint32_t(pages[j]) >= t.pages;
        if (invalid) {
            PageError(slot, indices, b * t.rows + tasks[wire::TaskWords * first + wire::BeginRow], wire::DecodeTile);
            return;
        }
    }
    for (uint32_t slot = first; slot < limit; ++slot) {
        auto task = tasks + wire::TaskWords * slot;
        uint32_t begin = task[wire::BeginRow], count = task[wire::RowCount];
        uint32_t step = pa ? wire::DecodeTile : wire::LaunchRows;
        const auto rowStride = task[wire::BeginPool];  // unused K origin in dense tasks
        uint32_t stride = pa ? step : (rowStride ? rowStride : step * wire::CoreGroups);
        if (!count || count > tile || count % step || begin % step || task[wire::Request] != b ||
            stride > step * wire::CoreGroups || begin + (count / step - 1) * stride + step > activeRows ||
            (pa && rowStride) || task[wire::Split] || task[wire::Merge] != UINT32_MAX)
            return;
        for (uint32_t launch = 0; launch < count / step; ++launch) {
            uint32_t r = begin + launch * stride;
            uint32_t row = b * t.rows + r, end = (start + r + step - 1) / wire::PoolTokens;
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
                else if ((task[wire::Reserved] >> (launch * wire::StrategyBits)) & 3U)
                    Vector<4, true>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
                else
                    Vector<4>(w, qs, ks, nullptr, end, start + r + sub, out[(row + sub) * 2048]);
            }
        }
    }
}
