// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_arch22_plan.h"

namespace qlih22 {
using namespace AscendC;
using LIMtpC8ServiceVec::SetWaitFlag;

__aicore__ inline GlobalTensor<int32_t> Ints(GM_ADDR p)
{
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p));
    return g;
}

__aicore__ inline void Read(LocalTensor<int32_t> local, GlobalTensor<int32_t> gm, uint32_t count)
{
    if (count) {
        DataCopyPad(local, gm, {1, count * 4U, 0, 0, 0}, {false, 0, 0, 0});
    }
}

__aicore__ inline void Store(GlobalTensor<int32_t> gm, LocalTensor<int32_t> local, uint32_t count)
{
    if (count) DataCopyPad(gm, local, DataCopyExtParams{1, count * 4U, 0, 0, 0});
}

struct IO {
    GlobalTensor<int32_t> ends, actual, first, entries, pool, epochs, state, candidates, counts, bits;
    GlobalTensor<int32_t> snap, topSrc, topDst, topCounts, copySrc, copyDst, copyCount;
    GlobalTensor<int32_t> offloaded, capacity, flags, routeCounts;
    GlobalTensor<uint32_t> pages;
    GlobalTensor<int32_t> hitMaps;
};

// UB per request: four TopK arrays, three bitmaps/slot lists and a small
// stream buffer for fills. The two score and plan phases never share UB.
class Planner {
    static constexpr int kPageWords = qlih_v1::ARCH22_PAGE_WINDOW_WORDS;
    static constexpr int kTile = 1024;
    static constexpr int kShortMergeMin = 64;
    static constexpr int kShortMergeMax = 1024;
    static constexpr int kBits = 4 * kUnion;
    static constexpr int kOld = kBits + kWords;
    static constexpr int kList = kOld + kWords;
    static constexpr int kPages = kList + kCandidates;
    static constexpr int kFillSrc = kPages + kPageWords;
    static constexpr int kFillDst = kFillSrc + kTile;
    static constexpr int kMeta = kFillDst + kTile;
    static constexpr int kSize = kMeta + 32;
    static_assert(kSize * sizeof(int32_t) < 192 * 1024);

public:
    IO io;
    QlihTilingData t;

    __aicore__ inline void Run(TPipe &pipe, int active, bool valid, bool hasPackedHits)
    {
        pipe.InitBuffer(buf, kSize * sizeof(int32_t));
        ub = buf.Get<int32_t>();
        auto ptr = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
        plan.sources = ptr;
        plan.slots = ptr + kUnion;
        plan.ids = ptr + 2 * kUnion;
        plan.dest = ptr + 3 * kUnion;
        plan.used = reinterpret_cast<__ubuf__ uint32_t *>(ptr + kBits);
        plan.previous = reinterpret_cast<__ubuf__ uint32_t *>(ptr + kOld);
        plan.candidates = ptr + kList;
        const uint32_t lane = GetBlockIdx();
        const uint32_t stride = 2U * GetBlockNum();
        // This guard is uniform across all AIVs, including those with no
        // active request or no packed row assigned to their lane.
        if (active && hasPackedHits) {
            PublishHits(lane, stride, active);
            SyncAll();
        }
        const int tail = active ? io.ends.GetValue(active - 1) : 0;
        for (uint32_t b = lane; b < t.batchSize; b += stride) {
            const int begin = b && b < active ? io.ends.GetValue(b - 1) : 0;
            const int end = b < active ? io.ends.GetValue(b) : 0;
            const int row = b < active ? io.entries.GetValue(b) : -1;
            const bool sink = t.poolEpochs && row == int(t.poolSize) - 1 && io.epochs.GetValue(row) == -1;
            const bool skip = sink || b >= active;
            int mode = Skip;
            copied = 0;
            for (int j = 0; j < 8; ++j) ub.SetValue(kMeta + j, 0);
            if (!valid) mode = -1;
            else if (!skip) mode = Prepare(b, row, begin, end - begin, active);
            if (mode < 0 || skip) {
                copied = 0;
                ClearRange(begin, end);
            }
            ub.SetValue(kMeta, mode);
            ub.SetValue(kMeta + 8, copied);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(io.snap[b * 8], ub[kMeta], 8);
            Store(io.copyCount[b], ub[kMeta + 8], 1);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        for (uint32_t r = tail + lane; r < t.totalQueryRows; r += stride) ClearRange(r, r + 1);
    }

private:
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<int32_t> ub;
    Merge plan;
    int copied;

    // Four-route requests use Pair0. Wider requests use the uncommitted
    // copyDst row for their packed bitmaps and error words.
    // Align the DMA pitch even when the caller's bitmap width is not aligned.
    static constexpr uint32_t kMaxPitch = (kWords + 8U) & ~7U;
    static_assert(kRoutes * kMaxPitch <= MtpC8Workspace::HIT_MAP_WORDS);
    static_assert(kRoutes * kMaxPitch <= kUnion);
    // Reuse the planner arena while no owner is reading its rank lists.
    // Slot -1 maps to the guard word immediately before the first flag.
    // The error flag occupies the first bit of the trailing status word.
    static constexpr uint32_t kFlags = 8U;
    static constexpr uint32_t kPacked = kFlags + kMaxPitch * 32U;
    static constexpr uint32_t kRouteSlots = kPacked + kMaxPitch;
    static_assert(kRouteSlots + kTop <= kSize);

    __aicore__ inline uint32_t Pitch() const
    {
        return (t.bitmapWords + 8U) & ~7U;
    }

    __aicore__ inline void PublishHits(uint32_t lane, uint32_t stride, int active)
    {
        const uint32_t pitch = Pitch();
        for (uint32_t i = lane; i < uint32_t(active) * t.scoreRoutes; i += stride) {
            const uint32_t b = i / t.scoreRoutes;
            const int begin = b ? io.ends.GetValue(b - 1) : 0;
            const int q = io.ends.GetValue(b) - begin;
            const int local = i % t.scoreRoutes;
            if (q < kRoutes || local >= q ||
                io.offloaded.GetValue(b) <= 0 || !io.flags.GetValue(b)) continue;
            const int row = io.entries.GetValue(b);
            if (row < 0 || row >= int(t.poolSize) ||
                (t.poolEpochs && row == int(t.poolSize) - 1 && io.epochs.GetValue(row) == -1)) continue;

            const int route = begin + local;
            const int misses = io.routeCounts.GetValue(uint64_t(route) * MtpC8Workspace::ROUTE_COUNT_STRIDE);
            // The owner rejects invalid prefix lengths before reading any maps.
            if (misses < 0 || misses > kTop) continue;
            const int filled = io.first.GetValue(b) == 1 ? 0 : io.state.GetValue(uint64_t(row) * 4 + 2);

            if (misses == kTop && uint32_t(filled) <= t.bitmapWords * 32U) {
                Duplicate(ub[kPacked], 0, pitch);
            } else {
                auto *scratch = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
                const uint32_t count = pitch * 32U;
                Read(ub[kRouteSlots], io.topDst[uint64_t(route) * kTop], kTop);
                Duplicate(ub[kFlags], 0, count);
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                const uint32_t limit = static_cast<uint32_t>(filled);
                bool bad = limit > t.bitmapWords * 32U;
                if (!bad) {
                    for (int j = misses; j < kTop; ++j) {
                        const uint32_t index = uint32_t(scratch[kRouteSlots + j]) + 1U;
                        if (index > limit) {
                            bad = true;
                            break;
                        }
                        scratch[kFlags - 1U + index] = 1;
                    }
                }
                if (bad) scratch[kFlags + t.bitmapWords * 32U] = 1;
                SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
                CompareScalar(ub[kPacked].ReinterpretCast<uint8_t>(), ub[kFlags], 1, CMPMODE::EQ, count);
            }
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            if (q > kRoutes) Store(io.copyDst[b * kPlan + local * pitch], ub[kPacked], pitch);
            else Store(io.hitMaps[(uint64_t(b) * kRoutes + local) * pitch], ub[kPacked], pitch);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
    }

    __aicore__ inline void CombineHits()
    {
        const uint32_t pitch = Pitch() * 2U;
        const uint32_t count = t.bitmapWords * 2U;
        auto maps = ub[kUnion].ReinterpretCast<uint16_t>();
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        Or(maps, maps, maps[pitch], count);
        Or(maps[2U * pitch], maps[2U * pitch], maps[3U * pitch], count);
        PipeBarrier<PIPE_V>();
        Or(ub[kBits].ReinterpretCast<uint16_t>(), maps, maps[2U * pitch], count);
    }

    __aicore__ inline bool ProtectSteadyHits(int begin, int filled)
    {
        constexpr int dmaLanes = 32 / sizeof(int32_t);
        constexpr uint32_t slotsPerWord = 32;
        constexpr uint32_t compareLanes = 256 / sizeof(int32_t);
        constexpr int hitRows = kBits - (kRoutes - 1) * kTop;
        constexpr int flagStart = dmaLanes;
        int hits = 0;
        for (int r = 0; r < plan.routes; ++r) {
            const int first = plan.lengths[r];
            const int aligned = first & -dmaLanes;
            if (first == kTop) continue;
            // Keep both DMA addresses aligned. At most seven miss-prefix
            // entries are transported and the scan starts after those entries.
            Read(ub[hitRows + r * kTop + aligned],
                 io.topDst[(begin + r) * kTop + aligned], kTop - aligned);
            hits += kTop - first;
        }
        const uint32_t flagCount =
            (t.bitmapWords * slotsPerWord + compareLanes - 1U) & ~(compareLanes - 1U);
        // For dense hit sets, mark one flag per slot across all routes, then
        // pack the flags into the used-slot bitmap in a single vector pass.
        const bool pack = hits >= kTop / 2 && flagStart + flagCount <= hitRows;
        if (pack) Duplicate(ub[flagStart], 0, flagCount);
        else Duplicate(ub[kBits], 0, t.bitmapWords);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        for (int r = 0; r < plan.routes; ++r) {
            auto *slots = plan.sources + hitRows + r * kTop;
            for (int i = plan.lengths[r]; i < kTop; ++i) {
                // Unsigned addition maps -1 to the guard word and any
                // invalid slot to an index above the filled limit.
                const uint32_t index = uint32_t(slots[i]) + 1U;
                if (index > uint32_t(filled)) return false;
                if (pack) plan.sources[flagStart - 1U + index] = 1;
                else if (index) plan.Protect(static_cast<int>(index) - 1);
            }
        }
        if (pack) {
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            CompareScalar(ub[kBits].ReinterpretCast<uint8_t>(), ub[flagStart], 1, CMPMODE::EQ, flagCount);
            // Miss-prefix DMA reuses the flag arena immediately afterward.
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        }
        return true;
    }

    __aicore__ inline void ClearRange(int begin, int end)
    {
        if (end <= begin) return;
        Duplicate(ub, -1, kTop);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        ub.SetValue(kMeta + 16, 0);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (int r = begin; r < end; ++r) {
            Store(io.topSrc[r * kTop], ub, kTop);
            Store(io.topDst[r * kTop], ub, kTop);
            Store(io.topCounts[r], ub[kMeta + 16], 1);
        }
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    }

    // Only gather whole 256-byte repeats. The tail is disjoint and remains
    // scalar, so no offset can come from an uninitialised rank or padding.
    template<bool Compact>
    __aicore__ inline void ResolveRows(const int *starts)
    {
        constexpr int lanes = 256 / sizeof(int32_t);
        auto offsets = ub.ReinterpretCast<uint32_t>();
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        for (int r = 0; r < plan.routes; ++r) {
            const int base = Compact ? starts[r] : r * kTop;
            const int bulk = plan.lengths[r] & -lanes;
            if (bulk) {
                ShiftLeft(offsets[base], ub[kUnion + base].ReinterpretCast<uint32_t>(), 2U, bulk);
            }
        }
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < plan.routes; ++r) {
            const int base = Compact ? starts[r] : r * kTop;
            const int bulk = plan.lengths[r] & -lanes;
            if (bulk) {
                Gather(ub[kUnion + base].ReinterpretCast<float>(), ub[3 * kUnion].ReinterpretCast<float>(),
                       offsets[base], 0U, bulk);
            }
            for (int j = bulk; j < plan.lengths[r]; ++j) {
                const int i = base + j;
                plan.slots[i] = plan.dest[plan.slots[i]];
            }
        }
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }

    __aicore__ inline int Prepare(uint32_t b, int row, int begin, int q, int active)
    {
        if (row < 0 || row >= int(t.poolSize) || q < 1 || q > int(t.scoreRoutes) || !io.flags.GetValue(b)) return -1;
        for (int i = 0; i < active; ++i) {
            if (i != int(b) && io.entries.GetValue(i) == row) return -1;
        }
        const int epoch = io.epochs.GetValue(t.poolEpochs ? row : b);
        const int a = io.actual.GetValue(b);
        const int off = io.offloaded.GetValue(b);
        const int c = io.capacity.GetValue(b);
        const bool first = io.first.GetValue(b) == 1;
        if (epoch < 0 || c < 0 || c > int(t.bitmapWords * 32) || off < 0 || off > a) return -1;
        ub.SetValue(kMeta + 1, row);
        ub.SetValue(kMeta + 2, epoch);
        ub.SetValue(kMeta + 3, q);
        ub.SetValue(kMeta + 4, a);
        ub.SetValue(kMeta + 5, c);
        ub.SetValue(kMeta + 6, off ? (1 << q) - 1 : 0);
        ub.SetValue(kMeta + 7, off);
        const int mode = !off ? (first ? Clear : Skip) :
                         off < c ? (first ? Fill : Append) : (first ? Rebuild : Steady);
        if (!off) {
            for (int j = 0; j < q; ++j) ub.SetValue(kMeta + 16 + j, 0);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(io.topCounts[begin], ub[kMeta + 16], q);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            if (first) {
                Duplicate(ub[kBits], 0, t.bitmapWords);
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                Store(io.bits[row * t.bitmapWords], ub[kBits], t.bitmapWords);
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
            return mode;
        }
        const int filled = first ? 0 : io.state.GetValue(row * 4 + 2);
        plan.cursor = first ? 0 : io.state.GetValue(row * 4 + 3);
        if (!c || (!first && (io.state.GetValue(row * 4) != epoch || io.state.GetValue(row * 4 + 1) != 1)) ||
            filled < 0 || (mode == Steady ? filled != c : filled > off) ||
            plan.cursor < 0 || plan.cursor >= c) return -1;
        plan.routes = q;
        plan.capacity = c;
        plan.candidateCount = mode == Steady ? io.counts.GetValue(row) : 0;
        if (plan.candidateCount < 0 || plan.candidateCount > kCandidates) plan.candidateCount = 0;
        for (int j = 0; j < q; ++j) {
            const int n = io.routeCounts.GetValue((begin + j) * MtpC8Workspace::ROUTE_COUNT_STRIDE);
            if (n < 0 || n > kTop) return -1;
            plan.lengths[j] = n;
            ub.SetValue(kMeta + 16 + j, n);
        }
        if (q > kRoutes && !WideHits(b, q)) return -1;
        const bool steadyHits = q < kRoutes && mode == Steady;
        if (steadyHits) {
            if (!ProtectSteadyHits(begin, filled)) return -1;
        } else if (q < kRoutes) {
            Duplicate(ub[kBits], 0, t.bitmapWords);
        }
        for (int j = 0; j < q; ++j) {
            Read(ub[j * kTop], io.topSrc[(begin + j) * kTop], plan.lengths[j]);
        }
        if (q == kRoutes) {
            Read(ub[kUnion], io.hitMaps[uint64_t(b) * kRoutes * Pitch()], kRoutes * Pitch());
            CombineHits();
        } else if (q < kRoutes && !steadyHits) {
            Read(ub[kUnion], io.topDst[begin * kTop], q * kTop);
        }
        if (mode == Steady) {
            Read(ub[kOld], io.bits[row * t.bitmapWords], t.bitmapWords);
            Read(ub[kList], io.candidates[row * kCandidates], plan.candidateCount);
        }
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        if (q > kRoutes && mode == Steady) {
            int total = 0;
            for (int r = 0; r < q; ++r) total += plan.lengths[r];
            if (total <= qlih_v1::COMPACT_MISSES) {
                int starts[kWideRoutes];
                copied = CompactSteady(total, a, starts);
                if (copied < 0 || !plan.AssignSteady(copied)) return -1;
                ResolveRows<true>(starts);
                return Publish(b, row, begin, mode, copied, starts);
            }
        }
        if (q > kRoutes) {
            int result = PlanWide(b, row, begin, mode, filled, a, off);
            plan.ids = plan.sources + 2 * kUnion;
            plan.dest = plan.sources + 3 * kUnion;
            return result;
        }
        if (q == kRoutes) {
            for (int r = 0; r < kRoutes; ++r) {
                if (ub.GetValue(kUnion + r * Pitch() + t.bitmapWords)) return -1;
            }
        } else if (!steadyHits && !plan.MarkHits(filled)) {
            return -1;
        }
        bool mergeShort = false;
        int total = 0;
        if (mode == Steady && q > 1 && q < kRoutes) {
            int nonempty = 0;
            for (int r = 0; r < q; ++r) {
                total += plan.lengths[r];
                nonempty += plan.lengths[r] > 0;
            }
            mergeShort = nonempty > 1 && total >= kShortMergeMin && total <= kShortMergeMax;
        }
        const int n = mergeShort ? MergeShortPrefixes(total, a) : plan.MergePrefixes(a);
        if (n < 0) return -1;
        if (mode == Steady) {
            if (!plan.AssignSteady(n)) return -1;
            copied = n;
        } else if (!ColdPlan(b, row, mode, n, filled, a, off)) {
            return -1;
        }
        if (mergeShort ||
            (q == kRoutes && (plan.lengths[0] | plan.lengths[1] | plan.lengths[2] | plan.lengths[3]) >= 64)) {
            ResolveRows<false>(nullptr);
        } else {
            plan.ResolveRanks();
        }
        return Publish(b, row, begin, mode, n, nullptr);
    }

    __aicore__ inline int Publish(uint32_t b, int row, int begin, int mode, int n, const int *starts)
    {
        const int q = plan.routes;
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (mode == Steady || mode == Rebuild) {
            Store(io.copySrc[b * kPlan], ub[2 * kUnion], n);
            Store(io.copyDst[b * kPlan], ub[3 * kUnion], n);
        }
        Store(io.bits[row * t.bitmapWords], ub[kBits], t.bitmapWords);
        Store(io.topCounts[begin], ub[kMeta + 16], q);
        for (int j = 0; j < q; ++j) {
            Store(io.topDst[(begin + j) * kTop], ub[kUnion + (starts ? starts[j] : j * kTop)], plan.lengths[j]);
        }
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        return mode;
    }

    // copyDst is scratch until planning begins. Reduce the packed maps
    // pairwise, including the unpaired tail for odd route counts.
    __aicore__ inline bool WideHits(uint32_t b, int q)
    {
        int pitch = Pitch();
        static_assert(kWideRoutes * kMaxPitch <= kBits);
        Read(ub, io.copyDst[b * kPlan], q * pitch);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        for (int r = 0; r < q; ++r) {
            if (ub.GetValue(r * pitch + t.bitmapWords)) return false;
        }
        auto maps = ub.ReinterpretCast<uint16_t>();
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        for (int step = 1; step < q; step *= 2) {
            for (int r = 0; r + step < q; r += 2 * step) {
                auto out = step * 2 >= q ? ub[kBits].ReinterpretCast<uint16_t>() : maps[2 * r * pitch];
                Or(out, maps[2 * r * pitch], maps[2 * (r + step) * pitch], 2 * t.bitmapWords);
            }
            PipeBarrier<PIPE_V>();
        }
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        return true;
    }

    __aicore__ inline int MergeShortPrefixes(int total, int a)
    {
        // BF16 LIM merges source-sorted pairs carrying their original route
        // position. Stage pairs in the destination region before assigning slots.
        constexpr int32_t keyBase = 0x40000000; // bits of 2.0f
        constexpr int wordsPerPair = 2;
        constexpr int wordsPerDma = 32 / sizeof(int32_t);
        static_assert(wordsPerPair * kShortMergeMax + kRoutes * (wordsPerDma - 1) <= kUnion);
        auto input = ub[3 * kUnion].ReinterpretCast<float>();
        LocalTensor<float> lists[kRoutes] = {input, input, input, input};
        MrgSort4Info params{};
        int listCount = 0;
        int offset = 0;
        for (int r = 0; r < plan.routes; ++r) {
            const int len = plan.lengths[r];
            if (!len) continue;
            const int base = r * kTop;
            lists[listCount] = input[offset];
            params.elementLengths[listCount++] = len;
            int last = -1;
            for (int i = 0; i < len; ++i) {
                const int source = plan.sources[base + i];
                if (source <= last || source >= a) return -1;
                last = source;
                const int pair = offset + wordsPerPair * i;
                plan.dest[pair] = keyBase - source;
                plan.dest[pair + 1] = base + i;
            }
            offset = (offset + wordsPerPair * len + wordsPerDma - 1) & -wordsPerDma;
        }
        params.ifExhaustedSuspension = false;
        params.validBit = (1U << listCount) - 1U;
        params.repeatTimes = 1;
        MrgSortSrcList<float> srcList;
        srcList.src1 = lists[0];
        srcList.src2 = lists[1];
        srcList.src3 = lists[2];
        srcList.src4 = lists[3];
        auto merged = ub.ReinterpretCast<float>();
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        MrgSort(merged, srcList, params);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        int count = 0;
        int last = -1;
        for (int i = 0; i < total; ++i) {
            const int pair = wordsPerPair * i;
            const int source = keyBase - plan.sources[pair];
            if (source != last) {
                if (count == plan.capacity) return -1;
                plan.ids[count++] = source;
                last = source;
            }
            plan.slots[plan.sources[pair + 1]] = count - 1;
        }
        return count;
    }

    // Like LIM, a small wide steady union fits both SortAll buffers and
    // the occurrence-to-slot map in UB. Larger totals retain MergeWide.
    __aicore__ inline int CompactSteady(int total, int a, int *starts)
    {
        static_assert(2 * qlih_v1::COMPACT_MISSES <= kUnion);
        static_assert(qlih_v1::COMPACT_MISSES + 7 * kWideRoutes <= kUnion);
        int bucket = 128;
        while (bucket < total) bucket *= 2;
        // Compact in ascending route order. The write cursor cannot pass
        // the current read position. Positive fp32 keys sort IDs ascending.
        constexpr int keyBase = 0x40000000;  // bits of 2.0f
        int count = 0, offset = 0;
        for (int r = 0; r < plan.routes; ++r) {
            starts[r] = offset;
            offset += (plan.lengths[r] + 7) & ~7;
            int last = -1;
            for (int i = 0; i < plan.lengths[r]; ++i) {
                int x = plan.sources[r * kTop + i];
                if (x <= last || x >= a) return -1;
                last = x;
                plan.sources[count++] = keyBase - x;
            }
        }
        if (!total) return 0;
        // Payloads point directly at DMA-aligned output prefixes. Write
        // them only after all input rows have been consumed.
        count = 0;
        for (int r = 0; r < plan.routes; ++r) {
            for (int i = 0; i < plan.lengths[r]; ++i) plan.sources[bucket + count++] = starts[r] + i;
        }
        for (int i = total; i < bucket; ++i) {
            plan.sources[i] = 0;
            plan.sources[bucket + i] = 0;
        }
        auto pairs = ub.ReinterpretCast<float>();
        auto tmp = ub[kUnion].ReinterpretCast<float>();
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        LIMtpC8ServiceVec::SortAll(pairs, tmp, bucket);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        int n = 0;
        for (int i = 0; i < total; ++i) {
            int x = keyBase - plan.sources[2 * i];
            if (!n || plan.ids[n - 1] != x) {
                if (n == plan.capacity) return -1;
                plan.ids[n++] = x;
            }
            plan.slots[plan.sources[2 * i + 1]] = n - 1;
        }
        return n;
    }

    __aicore__ inline int MergeWide(uint32_t b, int a)
    {
        WideMerge merge;
        if (!merge.Init(plan.sources, plan.lengths, plan.routes, a)) return -1;
        int n = 0, buffered = 0;
        while (merge.Head() < a) {
            int x = merge.Head();
            if (n == plan.capacity) return -1;
            do {
                if (!merge.Consume(plan.sources, n, a)) return -1;
            } while (merge.Head() == x);
            ub.SetValue(kFillSrc + buffered, x);
            ++n;
            if (++buffered == kTile || merge.Head() == a) {
                SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                Store(io.copySrc[b * kPlan + n - buffered], ub[kFillSrc], buffered);
                SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                buffered = 0;
            }
        }
        return n;
    }

    __aicore__ inline void ResolveWide(int begin)
    {
        constexpr int scratch = kWideRoutes * kTop;
        static_assert(scratch + 2 * kTop <= kBits);
        auto offsets = ub[scratch].ReinterpretCast<uint32_t>();
        auto out = ub[scratch + kTop];
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        for (int r = 0; r < plan.routes; ++r) {
            int len = plan.lengths[r];
            if (!len) continue;
            int bulk = len & ~63;
            auto row = io.topDst[(begin + r) * kTop];
            Read(ub[scratch], row, len);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            if (bulk) {
                ShiftLeft(offsets, offsets, 2U, bulk);
                PipeBarrier<PIPE_V>();
                Gather(out.ReinterpretCast<float>(), ub.ReinterpretCast<float>(), offsets, 0U, bulk);
            }
            for (int j = bulk; j < len; ++j) out.SetValue(j, plan.dest[ub.GetValue(scratch + j)]);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(row, out, len);
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
        }
    }

    __aicore__ inline int PlanWide(uint32_t b, int row, int begin, int mode, int filled, int a, int off)
    {
        int n = MergeWide(b, a);
        if (n < 0) return -1;
        // Spill ranks to the miss prefixes only. All hit slots stay intact.
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (int r = 0; r < plan.routes; ++r) {
            Store(io.topDst[(begin + r) * kTop], ub[r * kTop], plan.lengths[r]);
        }
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
        plan.dest = plan.ids = plan.sources;
        if (mode == Steady) {
            if (!plan.AssignSteady(n)) return -1;
            copied = n;
        } else {
            // ColdPlan consumes sorted IDs once. Append/Fill can replace
            // each matched ID with its slot as soon as it is consumed.
            Read(ub, io.copySrc[b * kPlan], n);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            if (!ColdPlan(b, row, mode, n, filled, a, off)) return -1;
            if (mode == Rebuild) {
                for (int i = 0; i < n; ++i) plan.dest[i] = i;
            }
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (mode == Steady || mode == Rebuild) Store(io.copyDst[b * kPlan], ub, n);
        Store(io.bits[row * t.bitmapWords], ub[kBits], t.bitmapWords);
        Store(io.topCounts[begin], ub[kMeta + 16], plan.routes);
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        if (mode != Rebuild && n) ResolveWide(begin);
        return mode;
    }

    // Rebuild publishes the sorted TopK union first, then fills remaining
    // slots in source order. Partial fills and appends use source order
    // throughout. Only selected slots are protected from the following FE.
    __aicore__ inline bool ColdPlan(uint32_t b, int row, int mode, int n, int filled, int a, int off)
    {
        const bool rebuild = mode == Rebuild;
        const int want = rebuild ? plan.capacity : off - filled;
        if (n > want) return false;
        if (rebuild) {
            for (int i = 0; i < n; ++i) {
                if (plan.routes <= kRoutes) plan.dest[i] = i;
                plan.Protect(i);
            }
            copied = n;
        }
        int matched = 0;
        int buffered = 0;
        const int pageSize = t.kvBlockSize;
        const uint32_t pageCount = a / pageSize;
        const uint32_t wordCount = (pageCount + 31U) / 32U;
        const uint64_t stride = MtpC8Workspace::OffloadBitmapStride(t.sourceCapacity, t.kvBlockSize);
        uint32_t window = UINT32_MAX;
        for (uint32_t page = 0; page < pageCount && copied < want; ++page) {
            const uint32_t word = page / 32U;
            const uint32_t base = word / kPageWords * kPageWords;
            if (base != window) {
                const uint32_t count = Min(uint32_t(kPageWords), wordCount - base);
                SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(ub[kPages].ReinterpretCast<uint32_t>(), io.pages[uint64_t(b) * stride + base],
                            DataCopyExtParams{1, count * 4U, 0, 0, 0},
                            DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                window = base;
            }
            const uint32_t mask = uint32_t(ub.GetValue(kPages + word - window));
            if (!mask) {
                page = (word + 1U) * 32U - 1U;
                continue;
            }
            if (!(mask & (1U << (page & 31)))) continue;
            for (int i = 0; i < pageSize && copied < want; ++i) {
                const int x = page * pageSize + i;
                if (mode == Append && io.pool.GetValue(uint64_t(row) * t.sourceCapacity + x) != INT32_MIN) continue;
                const int dst = filled + copied;
                if (matched < n && x == plan.ids[matched]) {
                    ++matched;
                    if (rebuild) continue;
                    plan.dest[matched - 1] = dst;
                    plan.Protect(dst);
                }
                ub.SetValue(kFillSrc + buffered, x);
                ub.SetValue(kFillDst + buffered, dst);
                ++copied;
                if (++buffered == kTile || copied == want) {
                    const int offset = b * kPlan + copied - buffered;
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    Store(io.copySrc[offset], ub[kFillSrc], buffered);
                    Store(io.copyDst[offset], ub[kFillDst], buffered);
                    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                    buffered = 0;
                }
            }
        }
        return want == copied && (rebuild || matched == n);
    }
};
}  // namespace qlih22
