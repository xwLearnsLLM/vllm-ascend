#pragma once
#include "pool_key_indexer_q8_schedule.h"

namespace pki_blocks {
using namespace AscendC;
using Layout = storage::BlockLayout;
using ShardLayout = storage::BlockShardLayout;
constexpr uint32_t Window = Layout::window, Rows = Layout::rows, Slots = wire::Slots;
constexpr uint32_t Budget = Slots - 1, Tile = storage::Tile;
constexpr uint32_t Q8Slots = storage::LocalShards;
constexpr uint32_t CarrySlotWords = Rows * storage::ShardWords;
static_assert(Q8Slots == 4 && wire::LaunchRows == 2 * Q8Slots && Q8Slots * storage::ShardWords == storage::RowWords,
              "four shard lists and two merge rows per group");
static_assert(storage::ScanKeys == 256, "scan alignment");

template <class T>
__aicore__ inline int32_t Validate(const T& t, __gm__ uint32_t* plan, bool paged)
{
    const uint32_t mode = plan[wire::BlockMode], blocks = plan[wire::Tasks];
    if (plan[wire::Status] || !t.batches || t.batches > wire::MaxBatch || plan[wire::Batches] != t.batches ||
        t.mode != (wire::PoolTokens | (paged ? wire::ModePaged : 0)) || t.heads != wire::FastHeads ||
        t.topk != wire::FastTokens || (mode != wire::DenseBlocks && mode != wire::PagedBlocks) || !blocks ||
        blocks > wire::MaxQueryBlocks || plan[wire::TaskLimit] != wire::MaxQueryBlocks ||
        plan[wire::RowTile] != wire::LaunchRows || plan[wire::PoolTile] != wire::TilePools || plan[wire::Merges] ||
        plan[wire::MergeLimit] || plan[wire::PartialLow] || plan[wire::PartialHigh] || plan[wire::RowsHigh] ||
        plan[wire::NeedsMerge])
        return -2;
    if (pki_general::FastStale(t, plan, paged, wire::BlockVersion)) return -4;

    const uint32_t cap = t.emptyKey ? 0 : t.capacity, limit = plan[wire::BlockCapacity];
    auto req = plan + wire::HeaderWords;
    uint32_t totalRows = 0, totalBlocks = 0;
    // Check all the cumulative boundaries before any group uses them to own output rows.
    for (uint32_t b = 0; b < t.batches; ++b, req += wire::BatchWords) {
        const uint32_t l = req[wire::FastRows], g = req[wire::FastPools], start = req[wire::FastStart];
        if (!l || l > wire::MaxRows || g > wire::MaxPools || req[wire::Splits] != 1 || req[wire::QueryHigh] ||
            req[wire::PoolLow] || req[wire::PoolHigh])
            return -2;
        if (l > t.rows || g > cap) return -4;
        const uint32_t tokens = wire::PoolTokens * g;
        if ((limit && g >= limit) || start > tokens + wire::PoolTokens - 1 || start + l < tokens ||
            start + l >= tokens + wire::PoolTokens)
            return -2;
        totalRows += l;
        totalBlocks += (l + wire::LaunchRows - 1) / wire::LaunchRows;
        if (req[wire::QueryBlockEnd] != totalBlocks) return -2;
    }
    return totalBlocks == blocks && totalRows == plan[wire::RowsLow] ? 0 : -2;
}

template <bool Aligned>
__aicore__ inline void CopyScales(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t len)
{
    constexpr uint32_t align = storage::Block / sizeof(float);
    if constexpr (Aligned) {
        if (len % align == 0) {
            DataCopy(dst, src, len);
            return;
        }
    }
    DataCopyExtParams copy{1, uint32_t(len * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{true, 0, uint8_t((-len) & (align - 1)), 0.0f};
    DataCopyPad(dst, src, copy, pad);
}

__aicore__ inline void PagedScales(LocalTensor<float> dst, GlobalTensor<float> ks, __gm__ int32_t* pages, uint32_t page,
                                   uint32_t col, uint32_t end)
{
    const uint32_t len = end - col < Tile ? end - col : Tile;
    if (page == Tile) {
        CopyScales<true>(dst, ks[uint64_t(pages[col / Tile]) * Tile], len);
        return;
    }
    PageTile tile;
    tile.Fetch(pages, col, end, page, 0);
    if (len == Tile && tile.Continuous()) {
        DataCopy(dst, ks[uint64_t(tile.id[0]) * wire::PagePools], Tile);
        return;
    }
#pragma unroll
    for (uint32_t j = 0; j < Tile; j += wire::PagePools) {
        if (j < len) {
            CopyScales<true>(dst[j], ks[uint64_t(tile.id[j / wire::PagePools]) * wire::PagePools],
                             len - j < wire::PagePools ? len - j : wire::PagePools);
        }
    }
}

// With at most 511 historical pools, every visible token fits. This also
// handles an empty history without gathering from an uninitialized ID list.
__simd_vf__ inline void VisiblePrefix(__ubuf__ int32_t* dst, uint32_t visible)
{
    constexpr uint16_t step = storage::Register / sizeof(int32_t);
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, pad, value;
    Reg::Arange(lane, int32_t(0));
    Reg::Duplicate(pad, int32_t(-1), all);
    for (uint16_t j = 0; j < wire::FastTokens; j += step) {
        auto live = Reg::UpdateMask<int32_t>(visible);
        Reg::Select(value, lane, pad, live);
        Reg::StoreAlign(dst + j, value, all);
        Reg::Adds(lane, lane, int32_t(step), all);
    }
}

__aicore__ inline void Store(LocalTensor<int32_t> dst, GlobalTensor<int32_t> out)
{
    Fence<HardEvent::V_MTE3>();
    DataCopy(out, dst, wire::FastTokens);
    Fence<HardEvent::MTE3_V>();
}

__aicore__ inline void WriteShort(GlobalTensor<int32_t> out, uint32_t pos, uint32_t rows)
{
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    for (uint32_t i = 0; i < rows; ++i) {
        if ((pos + i) / wire::PoolTokens > Budget) break;
        VisiblePrefix(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()), pos + i + 1);
        Store(dst, out[uint64_t(i) * wire::FastTokens]);
    }
}

// One selection stream per AIV, two carry slots per row. The stream contains
// only window-local u16 positions; CarryWide resolves them to logical pool IDs.
template <bool Partial = false>
__aicore__ inline void SelectWindow(LocalTensor<uint16_t> keys, GlobalTensor<int32_t> out, uint32_t rows, uint32_t pos,
                                    uint32_t base, uint32_t end = 0, __gm__ uint16_t* dstList = nullptr)
{
    LocalTensor<uint16_t> list(TPosition::VECCALC, Layout::List::offset, Layout::List::count);
    LocalTensor<uint16_t> keep(TPosition::VECCALC, Layout::CarryKeys::offset, Layout::CarryKeys::count);
    LocalTensor<uint32_t> ids(TPosition::VECCALC, Layout::CarryIds::offset, Layout::CarryIds::count);
    LocalTensor<uint32_t> state(TPosition::VECCALC, Layout::State::offset, Layout::State::count);
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, Layout::Output::count);
    const uint32_t prefix = base ? Slots : 0, slot = (base / Window) & 1;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t x = pos + i, visible = x / wire::PoolTokens;
        const uint32_t history = Partial ? wire::MinGroups(visible, end) : visible;
        if ((!Partial && history <= Budget) || history <= base) continue;
        const uint32_t begin = i * storage::Buffers * Slots, next = begin + slot * Slots;
        const uint32_t prev = begin + (slot ^ 1) * Slots;
        auto scanKeys = keys[i * Layout::keyPitch + Slots - prefix];
        if (prefix) Adds(scanKeys.ReinterpretCast<int16_t>(), keep[prev].ReinterpretCast<int16_t>(), int16_t(0), Slots);
        const uint32_t live = prefix + (history - base < Window ? history - base : Window);
        const uint32_t scan = (live + storage::ScanKeys - 1) & ~(storage::ScanKeys - 1);
        auto buf = reinterpret_cast<__ubuf__ uint16_t*>(scanKeys.GetPhyAddr());
        auto stream = reinterpret_cast<__ubuf__ uint16_t*>(list.GetPhyAddr());
        auto cdf = reinterpret_cast<__ubuf__ uint32_t*>(state.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        if (live != scan) {
            PadScan(buf + scan - storage::ScanKeys, live % storage::ScanKeys);
            PipeBarrier<PIPE_V>();
        }
        Quantile<false>(buf, cdf, scan);
        PipeBarrier<PIPE_V>();
        Quantile<true>(buf, cdf, scan);
        PipeBarrier<PIPE_V>();
        SelectStable(buf, stream, scan, cdf);
        PipeBarrier<PIPE_V>();
        auto result = reinterpret_cast<__ubuf__ uint32_t*>(ids[next].GetPhyAddr());
        CarryWide(buf, stream, reinterpret_cast<__ubuf__ uint16_t*>(keep[next].GetPhyAddr()),
                  reinterpret_cast<__ubuf__ uint32_t*>(ids[prev].GetPhyAddr()), result, base, prefix, Budget);
        PipeBarrier<PIPE_V>();
        if (history <= base + Window) {
            if constexpr (Partial) {
                GlobalTensor<uint16_t> dest;
                GlobalTensor<uint32_t> destIds;
                dest.SetGlobalBuffer(dstList + i * wire::RawPoolsPerRow);
                destIds.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dstList + i * wire::RawPoolsPerRow + Slots));
                Fence<HardEvent::V_MTE3>();
                DataCopy(dest, keep[next], Slots);
                DataCopy(destIds, ids[next], Slots);
            } else {
                Expand511(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ int32_t*>(result), history * wire::PoolTokens,
                          Budget * wire::PoolTokens + x % wire::PoolTokens + 1);
                Store(dst, out[uint64_t(i) * wire::FastTokens]);
            }
        }
    }
}

__aicore__ inline uint32_t ShardHistory(uint32_t pos, uint32_t end)
{
    const uint32_t history = pos / wire::PoolTokens;
    return history < end ? history : end;
}

__aicore__ inline void SelectShardWindow(LocalTensor<uint16_t> keys, uint32_t end, uint32_t pos, uint32_t base)
{
    LocalTensor<uint16_t> list(TPosition::VECCALC, Layout::List::offset, Layout::List::count);
    LocalTensor<uint16_t> carry(TPosition::VECCALC, ShardLayout::Carry::offset, ShardLayout::Carry::count);
    LocalTensor<uint32_t> states(TPosition::VECCALC, ShardLayout::States::offset, ShardLayout::States::count);
    const uint32_t prefix = base ? Slots : 0, slot = (base / Window) & 1;
    const uint32_t next = slot * CarrySlotWords, prev = (slot ^ 1) * CarrySlotWords;
    auto buf = reinterpret_cast<__ubuf__ uint16_t*>(keys[Slots - prefix].GetPhyAddr());
    auto stream = reinterpret_cast<__ubuf__ uint16_t*>(list.GetPhyAddr());
    auto cdf = reinterpret_cast<__ubuf__ uint32_t*>(states.GetPhyAddr());
    uint16_t scans[Rows]{};
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t i = 0; i < Rows; ++i) {
        const uint32_t history = ShardHistory(pos + i, end);
        if (history <= base) continue;
        if (prefix)
            Adds(keys[i * Layout::keyPitch].ReinterpretCast<int16_t>(),
                 carry[prev + i * storage::ShardWords].ReinterpretCast<int16_t>(), int16_t(0), Slots);
        const uint32_t live = prefix + (history - base < Window ? history - base : Window);
        const uint32_t scan = (live + storage::ScanKeys - 1) & ~(storage::ScanKeys - 1);
        scans[i] = scan;
        if (live != scan) PadScan(buf + i * Layout::keyPitch + scan - storage::ScanKeys, live % storage::ScanKeys);
    }
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t i = 0; i < Rows; ++i) {
        if (scans[i]) Quantile<false>(buf + i * Layout::keyPitch, cdf + i * storage::StatePitch, scans[i]);
    }
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t i = 0; i < Rows; ++i) {
        if (scans[i]) Quantile<true>(buf + i * Layout::keyPitch, cdf + i * storage::StatePitch, scans[i]);
    }
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t i = 0; i < Rows; ++i) {
        if (!scans[i]) continue;
        auto row = buf + i * Layout::keyPitch;
        SelectStable(row, stream, scans[i], cdf + i * storage::StatePitch);
        PipeBarrier<PIPE_V>();
        auto dst = reinterpret_cast<__ubuf__ uint16_t*>(carry[next + i * storage::ShardWords].GetPhyAddr());
        if (prefix) {
            auto saved = reinterpret_cast<__ubuf__ uint16_t*>(carry[prev + i * storage::ShardWords].GetPhyAddr());
            Carry511<false>(row, stream, saved, dst, uint16_t(base - prefix));
        } else {
            Carry511<true>(row, stream, nullptr, dst, 0);
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void PublishShard(__gm__ uint16_t* partial, uint32_t end, uint32_t pos, uint32_t pitch)
{
    GlobalTensor<uint16_t> dst;
    dst.SetGlobalBuffer(partial);
    LocalTensor<uint16_t> carry(TPosition::VECCALC, ShardLayout::Carry::offset, ShardLayout::Carry::count);
    const uint32_t first = (ShardHistory(pos, end) - 1) / Window;
    const uint32_t last = (ShardHistory(pos + Rows - 1, end) - 1) / Window;
    Fence<HardEvent::V_MTE3>();
    if (first == last) {
        constexpr uint32_t words = storage::Block / sizeof(uint16_t);
        DataCopy(dst, carry[(first & 1) * CarrySlotWords],
                 DataCopyParams{Rows, storage::ShardWords / words, 0, uint16_t((pitch - storage::ShardWords) / words)});
    } else {
        // Causality can put the final list of adjacent rows in opposite slots.
        for (uint32_t i = 0; i < Rows; ++i) {
            const uint32_t slot = ((ShardHistory(pos + i, end) - 1) / Window) & 1;
            DataCopy(dst[uint64_t(i) * pitch], carry[slot * CarrySlotWords + i * storage::ShardWords],
                     storage::ShardWords);
        }
    }
}

template <bool Paged, bool Sharded = false, bool Wide = false>
__aicore__ inline void Vector(GlobalTensor<float> w, GlobalTensor<float> qs, GlobalTensor<float> ks,
                              __gm__ int32_t* pages, uint32_t page, uint32_t end, uint32_t pos, uint32_t rows,
                              GlobalTensor<int32_t> out, uint32_t origin = 0, __gm__ uint16_t* partial = nullptr,
                              uint32_t pitch = storage::RowWords, bool raw = false)
{
    static_assert(!Sharded || Paged, "Q8 shards use paged K");
    LocalTensor<uint16_t> keys(TPosition::VECCALC, Layout::Keys::offset, Layout::Keys::count);
    LocalTensor<float> scales(TPosition::VECCALC, Layout::Scales::offset, Window);
    LocalTensor<float> params(TPosition::VECCALC, Layout::Params::offset, Layout::Params::count);
    // Both consumers own a FIX half, even when no row in this half needs scoring.
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    const bool score = Sharded || (rows && (pos + rows - 1) / wire::PoolTokens > Budget);
    if (score) {
        const uint32_t liveParams = 2 * rows * wire::FastHeads;
        Duplicate(params[liveParams], 0.0f, Layout::Params::count - liveParams);
        Fence<HardEvent::V_MTE2>();
        DataCopyParams interleaved{uint16_t(rows), 2, 0, 2};
        DataCopy(params, w, interleaved);
        DataCopy(params[wire::FastHeads], qs, interleaved);
        Fence<HardEvent::MTE2_V>();
        PrepareWeights<Rows>(reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()));
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t g = 0; g < end; g += Tile) {
        const uint16_t slot = (g / Tile) & 1;
        const uint32_t col = g % Window;
        if (score) {
            if (!col && end - g < Window && end % Tile) {
                Duplicate(scales[(end - g) / Tile * Tile], 0.0f, Tile);
                Fence<HardEvent::V_MTE2>();
            }
            if constexpr (Paged) {
                if (!col) {
                    PagedScales(scales, ks, pages, page, origin + g, origin + end);
                    SetFlag<HardEvent::MTE2_V>(slot);
                }
                if (col + Tile < Window && g + Tile < end) {
                    PagedScales(scales[col + Tile], ks, pages, page, origin + g + Tile, origin + end);
                    SetFlag<HardEvent::MTE2_V>(slot ^ 1);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
            } else if (!col) {
                // An odd dense S2 can give this request a non-aligned GM scale base.
                CopyScales<false>(scales, ks[uint64_t(g)], end - g < Window ? end - g : Window);
                Fence<HardEvent::MTE2_V>();
            }
        }
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        if (score) {
            LocalTensor<float> dots(TPosition::VECCALC, slot * sizeof(float) * Layout::dots, Layout::dots);
            Score128<Rows, Layout::keyPitch, wire::FastHeads, !Sharded>(
                reinterpret_cast<__ubuf__ uint16_t*>(keys[col + Slots].GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(dots.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(params.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(scales[col].GetPhyAddr()), rows);
        }
        CrossCoreSetFlag<4, PIPE_V>(slot);
        if (score && (col + Tile == Window || g + Tile >= end)) {
            if constexpr (Sharded) {
                if (raw) {
                    GlobalTensor<uint16_t> dst;
                    dst.SetGlobalBuffer(partial);
                    constexpr uint32_t perBlock = storage::Block / sizeof(uint16_t);
                    const uint16_t blocks = (end + perBlock - 1) / perBlock;
                    Fence<HardEvent::V_MTE3>();
                    DataCopy(dst, keys[Slots],
                             DataCopyParams{Rows, blocks, uint16_t(Layout::keyPitch / perBlock - blocks),
                                            uint16_t(pitch / perBlock - blocks)});
                    return;
                }
                if constexpr (Wide)
                    SelectWindow<true>(keys, out, rows, pos, g - col, end, partial);
                else
                    SelectShardWindow(keys, end, pos, g - col);
            } else {
                SelectWindow(keys, out, rows, pos, g - col);
            }
            // The next window can only replace scales after this one's last score read.
            if (g + Tile < end) Fence<HardEvent::V_MTE2>();
        }
    }
    if constexpr (Sharded && !Wide)
        PublishShard(partial, end, pos, pitch);
    else if constexpr (!Sharded)
        WriteShort(out, pos, rows);
}

__aicore__ inline void Fill(GlobalTensor<int32_t> out, uint64_t first, uint64_t end, uint32_t stride)
{
    if (first >= end) return;
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    Duplicate(dst, int32_t(-1), wire::FastTokens);
    Fence<HardEvent::V_MTE3>();
    for (; first < end; first += stride) DataCopy(out[first * wire::FastTokens], dst, wire::FastTokens);
    Fence<HardEvent::MTE3_V>();
}

template <class T>
__aicore__ inline void PadPhysical(const T& t, __gm__ uint32_t* plan, GlobalTensor<int32_t> out, uint32_t lane)
{
    if (plan[wire::RowsLow] == t.batches * t.rows) return;
    LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, wire::FastTokens);
    Duplicate(dst, int32_t(-1), wire::FastTokens);
    Fence<HardEvent::V_MTE3>();
    auto req = plan + wire::HeaderWords;
    const uint32_t lanes = 2 * t.cores;
    uint32_t firstLane = lane;
    for (uint32_t b = 0; b < t.batches; ++b, req += wire::BatchWords) {
        const uint32_t l = req[wire::FastRows], n = t.rows - l;
        const uint64_t first = uint64_t(b) * t.rows + l;
        // Stripe the concatenation of each request's physical padding.
        for (uint32_t i = firstLane; i < n; i += lanes)
            DataCopy(out[(first + i) * wire::FastTokens], dst, wire::FastTokens);
        firstLane = (firstLane + lanes - n % lanes) % lanes;
    }
    Fence<HardEvent::MTE3_V>();
}

template <bool Paged, class T>
__aicore__ inline void Schedule(const T& t, uint32_t core, __gm__ uint32_t* plan, GlobalTensor<F8> q,
                                GlobalTensor<F8> k, GlobalTensor<float> w, GlobalTensor<float> qs,
                                GlobalTensor<float> ks, __gm__ int32_t* table, GlobalTensor<int32_t> out,
                                __gm__ int32_t* status)
{
    auto req = plan + wire::HeaderWords;
    const uint32_t total = plan[wire::Tasks];
    uint32_t b = 0, lower = 0, upper = req[wire::QueryBlockEnd];
    uint32_t checked = wire::MaxBatch, rows = 0, start = 0;
    bool bad = false;
    __gm__ int32_t* pages = nullptr;
    uint64_t kBase = 0, qBase = 0;
    for (uint32_t block = core; block < total; block += t.cores) {
        while (block >= upper) {
            ++b;
            req += wire::BatchWords;
            lower = upper;
            upper = req[wire::QueryBlockEnd];
        }
        if (checked != b) {
            checked = b;
            rows = req[wire::FastRows];
            start = req[wire::FastStart];
            qBase = uint64_t(b) * t.rows;
            if constexpr (Paged) {
                pages = table + uint64_t(b) * t.width;
                const uint32_t n = (req[wire::FastPools] + t.block - 1) / t.block;
                bad = n > t.width;
                // Identical, read-only validation on the AIC and both AIVs.
                // Each sees this request only once, even across many block rounds.
                if (!bad) {
#pragma unroll 8
                    for (uint32_t j = 0; j < n; ++j) bad |= uint32_t(pages[j]) >= t.pages;
                }
                if ASCEND_IS_AIV {
                    if (bad && !GetSubBlockIdx()) status[0] = -3;
                }
            } else {
                kBase = uint64_t(b) * t.block;
            }
        }
        const uint32_t r = (block - lower) * wire::LaunchRows;
        const uint32_t live = rows - r < wire::LaunchRows ? rows - r : wire::LaunchRows;
        const uint32_t pos = start + r, end = (pos + live - 1) / wire::PoolTokens;
        const bool compute = !bad && end > Budget;
        constexpr uint16_t drained = storage::Buffers;
        if ASCEND_IS_AIC {
            if (compute) {
                Cube<Rows, false, false, true, Paged>(q[(qBase + r) * wire::FastHeads * storage::Dimension],
                                                      k[kBase * storage::Dimension], pages, end, live * wire::FastHeads,
                                                      t.block);
                // Cube has consumed both releases, including an unused slot.
                CrossCoreSetFlag<4, PIPE_FIX>(drained);
                CrossCoreSetFlag<4, PIPE_FIX>(drained + 16);
            }
        } else {
            const uint32_t sub = GetSubBlockIdx() * Rows;
            const uint32_t owned = live <= sub ? 0 : (live - sub < Rows ? live - sub : Rows);
            GlobalTensor<float> wb = w, qsb = qs;
            GlobalTensor<int32_t> ob = out;
            const uint64_t row = qBase + r + sub;
            if (owned) {
                ob = out[row * wire::FastTokens];
                if (compute) {
                    wb = w[row * wire::FastHeads];
                    qsb = qs[row * wire::FastHeads];
                }
            }
            if (compute) {
                Vector<Paged>(wb, qsb, ks[kBase], pages, t.block, end, pos + sub, owned, ob);
                PipeBarrier<PIPE_ALL>();
                // Always consume the acknowledgement in this round: the next
                // query block might do no FIX handoff at all.
                CrossCoreWaitFlag<4, PIPE_V>(drained);
            } else if (bad) {
                Fill(ob, 0, owned, 1);
            } else {
                WriteShort(ob, pos + sub, owned);
            }
        }
    }
}

__aicore__ inline void MarkBadShard(__gm__ uint16_t* partial, uint32_t rows = Rows, uint32_t pitch = storage::RowWords,
                                    uint32_t rawPools = 0)
{
    constexpr uint32_t rawWindow = storage::VectorLayout<3, false>::window;
    LocalTensor<uint16_t> marker(TPosition::VECCALC, Layout::Keys::offset, rawWindow);
    GlobalTensor<uint16_t> dst;
    dst.SetGlobalBuffer(partial);
    // MergeShards checks key[511]; MergeRaw checks the first key of the shard.
    constexpr uint32_t align = storage::Block / sizeof(uint16_t);
    const uint32_t words = rawPools ? (rawPools + align - 1) / align * align : storage::ShardWords;
    Duplicate(marker, rawPools ? uint16_t(0) : uint16_t(UINT16_MAX), words);
    Fence<HardEvent::V_MTE3>();
    for (uint32_t i = 0; i < rows; ++i) DataCopy(dst[uint64_t(i) * pitch], marker, words);
}

template <bool Local = false, class T>
__aicore__ inline void ScheduleQ8Shards(const T& t, uint32_t core, __gm__ uint32_t* plan, const uint32_t* schedule,
                                        GlobalTensor<F8> q, GlobalTensor<F8> k, GlobalTensor<float> w,
                                        GlobalTensor<float> qs, GlobalTensor<float> ks, __gm__ int32_t* table,
                                        GlobalTensor<int32_t> out, __gm__ uint16_t* scratch, __gm__ int32_t* status)
{
    uint32_t b = core / Q8Slots, shard = core % Q8Slots, parts = Q8Slots;
    if (schedule) {
        b = 0;
        shard = core;
        while (b < t.batches && shard >= schedule[b]) shard -= schedule[b++];
        if (b < t.batches) parts = schedule[b];
    }
    const uint64_t rowBase = uint64_t(b) * t.rows;
    uint32_t stride = 0, start = 0;
    bool bad = false;
    DecodeLists lists{};
    if (b < t.batches) {
        const auto req = plan + wire::HeaderWords + b * wire::BatchWords;
        const uint32_t pools = req[wire::FastPools];
        start = req[wire::FastStart];
        stride = Local ? wire::DecodeStride(pools, parts) : Q8Stride(pools, parts);
        const bool last = shard + 1 == parts;
        const uint32_t lo = shard * stride;
        const uint32_t hi = last ? (start + wire::LaunchRows - 1) / wire::PoolTokens : lo + stride;
        auto pages = table + uint64_t(b) * t.width;
        const uint32_t first = lo / t.block, limit = ((last ? pools : hi) + t.block - 1) / t.block;
        bad = pools > t.capacity || limit > t.width;
        if (!bad) {
#pragma unroll 8
            for (uint32_t j = first; j < limit; ++j) bad |= uint32_t(pages[j]) >= t.pages;
        }
        if ASCEND_IS_AIC {
            if (!bad)
                Cube<Rows, false, false, true, true>(q[rowBase * wire::FastHeads * storage::Dimension], k, pages,
                                                     hi - lo, wire::LaunchRows * wire::FastHeads, t.block, lo);
        } else {
            const uint32_t sub = GetSubBlockIdx();
            const uint64_t row = rowBase + sub * Rows;
            if constexpr (Local) {
                const bool raw = stride <= 4096 && pools <= wire::RawPoolsPerRow;
                const uint32_t words = stride > wire::LegacyMaxPools ? wire::WideListWords : wire::WaveListWords;
                lists = {scratch + b * wire::LaunchRows * wire::RawPoolsPerRow,
                         parts,
                         stride,
                         wire::RawPoolsPerRow,
                         words,
                         stride,
                         raw};
            } else {
                lists = {scratch + rowBase * storage::RowWords,
                         parts,
                         stride,
                         storage::RowWords,
                         wire::WaveListWords,
                         stride,
                         false};
            }
            auto dst = lists.Shard(sub * Rows, shard);
            if (bad) {
                MarkBadShard(dst, Rows, lists.pitch, lists.raw ? hi - lo : 0);
            } else {
                const uint64_t param = row * wire::FastHeads;
                const uint32_t pos = start + sub * Rows - wire::PoolTokens * lo;
                if constexpr (Local) {
                    if (lists.listWords == wire::WideListWords)
                        Vector<true, true, true>(w[param], qs[param], ks, pages, t.block, hi - lo, pos, Rows, out, lo,
                                                 dst, lists.pitch);
                    else
                        Vector<true, true>(w[param], qs[param], ks, pages, t.block, hi - lo, pos, Rows, out, lo, dst,
                                           lists.pitch, lists.raw);
                } else {
                    Vector<true, true>(w[param], qs[param], ks, pages, t.block, hi - lo, pos, Rows, out, lo, dst);
                }
            }
        }
    }
    if ASCEND_IS_AIV {
        const uint32_t lane = GetSubBlockIdx(), first = 2 * shard + lane;
        __gm__ uint32_t* counter = nullptr;
        if constexpr (Local) {
            if (b >= t.batches) return;
            counter = SelectionCounter(status, core, b);
            PublishSelection(counter);
            if (first < wire::LaunchRows) WaitSelection(counter, 2 * parts);
        } else {
            // Every AIV joins, including unused slots in a four-way wave at C>32.
            SyncSelection(t, status, core);
        }
        if (bad && !GetSubBlockIdx()) status[0] = -3;
        if (b < t.batches) {
            // With three shards the first group also owns rows 6/7. Its two
            // passes reuse UB, but each reads and overwrites only its own row.
            for (uint32_t r = first; r < wire::LaunchRows; r += 2 * parts) {
                const uint64_t row = rowBase + r;
                auto line = out[row * wire::FastTokens];
                if (!lists.Merge(line, r, start + r)) Fill(line, 0, 1, 1);
                if (r + 2 * parts < wire::LaunchRows) PipeBarrier<PIPE_ALL>();
            }
            if constexpr (Local) {
                if (first < wire::LaunchRows)
                    RetireSelection(counter, 2 * parts + wire::MinGroups(2 * parts, wire::LaunchRows));
            }
        }
    }
}

template <class T>
__aicore__ inline void Run(const T& t, GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR qscale, GM_ADDR kscale,
                           GM_ADDR table, __gm__ uint32_t* plan, GM_ADDR indices, __gm__ int32_t* status,
                           GM_ADDR workspace)
{
    const bool paged = t.mode & wire::ModePaged;
    const uint32_t core = GetBlockIdx() / GetTaskRation();
    const int32_t error = Validate(t, plan, paged);
    GlobalTensor<int32_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    if (error) {
        if ASCEND_IS_AIV {
            const uint32_t sub = GetSubBlockIdx();
            if (!sub) status[0] = error;
            Fill(out, 2 * core + sub, uint64_t(t.batches) * t.rows, 2 * t.cores);
        }
        return;
    }

    GlobalTensor<F8> q, k;
    GlobalTensor<float> w, qs, ks;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(query));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(key));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
    qs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qscale));
    ks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kscale));
    if (paged) {
        auto pages = reinterpret_cast<__gm__ int32_t*>(table);
        auto scratch = reinterpret_cast<__gm__ uint16_t*>(indices);
        // After Validate, B blocks and B*8 live rows imply exactly Q8 for every request.
        const bool q8Batch = t.canMerge && t.batches >= wire::MinShardBatch && t.batches <= wire::DecodeBatch &&
                             plan[wire::Tasks] == t.batches && plan[wire::RowsLow] == t.batches * wire::LaunchRows;
        bool fourWay = q8Batch && wire::CanUseFourWay(t.batches, t.cores);
        const auto batch = plan + wire::HeaderWords;
        for (uint32_t b = 0; fourWay && b < t.batches; ++b) fourWay = CanShardQ8(batch + b * wire::BatchWords, Q8Slots);
        uint32_t mixed[wire::DecodeBatch];
        if (q8Batch && t.cores == wire::BalancedCoreGroups && t.block == wire::LargePage && t.softSync &&
            PlanQ8Narrow(batch, t.batches, mixed)) {
            auto lists = reinterpret_cast<__gm__ uint16_t*>(GetUserWorkspace(workspace));
            ScheduleQ8Shards<true>(t, core, plan, mixed, q, k, w, qs, ks, pages, out, lists, status);
        } else if (fourWay) {
            ScheduleQ8Shards(t, core, plan, nullptr, q, k, w, qs, ks, pages, out, scratch, status);
        } else if (q8Batch && t.batches == wire::DecodeBatch && PlanQ8Mixed(batch, t.cores, t.block, mixed)) {
            ScheduleQ8Shards(t, core, plan, mixed, q, k, w, qs, ks, pages, out, scratch, status);
        } else {
            Schedule<true>(t, core, plan, q, k, w, qs, ks, pages, out, status);
        }
    } else {
        Schedule<false>(t, core, plan, q, k, w, qs, ks, nullptr, out, status);
    }
    if ASCEND_IS_AIV {
        PadPhysical(t, plan, out, 2 * core + GetSubBlockIdx());
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace pki_blocks
