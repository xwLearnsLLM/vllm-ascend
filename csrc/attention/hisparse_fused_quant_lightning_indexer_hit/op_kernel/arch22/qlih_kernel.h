// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../qlih_query_rows.h"
#include "qlih_score.h"
#include "qlih_compact.h"

namespace demand22 {
using namespace AscendC;
using namespace LIMtpC8Kernel;
using LIMtpC8ServiceVec::SetWaitFlag;
using qlih22::kTop;
using qlih22::kUnion;
using qlih22::kPlan;
namespace contract = qlih::demand;
constexpr uint32_t kWordBytes = sizeof(int32_t);

using ScoreType = LIType<int8_t, int8_t, bfloat16_t, int32_t>;

__aicore__ inline GlobalTensor<int32_t> Ints(GM_ADDR base)
{
    GlobalTensor<int32_t> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base));
    return x;
}

__aicore__ inline void Read(LocalTensor<int32_t> x, GlobalTensor<int32_t> g, int n)
{
    if (n) DataCopyPad(x, g, DataCopyExtParams{1, uint32_t(n) * kWordBytes, 0, 0, 0},
                       DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

__aicore__ inline void Write(GlobalTensor<int32_t> g, LocalTensor<int32_t> x, int n)
{
    if (n) DataCopyPad(g, x, DataCopyExtParams{1, uint32_t(n) * kWordBytes, 0, 0, 0});
}

// After the score reduction each AIV owns a complete query. The subsequent
// owner of each request reads only its sorted Miss prefixes on the usual path.
struct Selector {
    static constexpr int kTile = 64 * 1024;
    static constexpr int kSlotAlign = qlih::ALIGNMENT_BYTES / sizeof(int16_t);
    static constexpr int kWordAlign = qlih::ALIGNMENT_BYTES / kWordBytes;
    static constexpr int kSmallSort = 128;
    static constexpr int kMediumSort = 512;
    static constexpr int kWindow = 5 * kTop;
    static constexpr int kScratch = 4 * kUnion;
    // Reserve 22 TopK rows for reused lookup, sort and merge scratch.
    static constexpr int kCounts = 22 * kTop;
    static constexpr int kCountWords = 32;
    static constexpr int kWords = kCounts + kCountWords;
    static_assert(kCountWords >= qlih22::kWideRoutes);
    static_assert(kWords * kWordBytes < 192 * 1024);
    static_assert(kWindow + kTile / 2 + kSlotAlign <= kCounts);
    GlobalTensor<int32_t> ends, meta, empty, src, dst, counts, copySrc, copyDst, copies;
    GlobalTensor<int16_t> slots;
    LocalTensor<int32_t> ub;
    int pitch, depth;

    // One DMA for a 64K slot map. Sentinels just outside each tile make
    // out-of-tile indices contribute -2 to Max. Keep padding at -1.
    __aicore__ inline void Lookup(int b, int length)
    {
        auto ids = ub;
        auto offset = ub[kTop];
        auto found = ub[2 * kTop].ReinterpretCast<int16_t>();
        auto tileResult = found[kTop];
        auto window = ub[kWindow].ReinterpretCast<int16_t>();
        Duplicate(found, contract::MISS_SLOT, kTop);
        for (int base = 0; base < length; base += kTile) {
            int n = length - base < kTile ? length - base : kTile;
            int aligned = (n + kSlotAlign - 1) & -kSlotAlign;
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            DataCopy(window[kSlotAlign], slots[uint64_t(b) * pitch + base], aligned);
            Duplicate(window, int16_t(base ? contract::MISS_SLOT : contract::RESIDENT_SLOT), kSlotAlign);
            Duplicate(window[kSlotAlign + aligned], contract::MISS_SLOT, kSlotAlign);
            Adds(offset, ids, kSlotAlign - base, kTop);
            PipeBarrier<PIPE_V>();
            Maxs(offset, offset, 0, kTop);
            PipeBarrier<PIPE_V>();
            Mins(offset, offset, kSlotAlign + aligned, kTop);
            PipeBarrier<PIPE_V>();
            Muls(offset, offset, 2, kTop);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            PipeBarrier<PIPE_V>();
            Gather(tileResult.ReinterpretCast<uint16_t>(), window.ReinterpretCast<uint16_t>(),
                   offset.ReinterpretCast<uint32_t>(), 0U, uint32_t(kTop));
            PipeBarrier<PIPE_V>();
            Max(found, found, tileResult, kTop);
            PipeBarrier<PIPE_V>();
        }
        auto tmp = ub[3 * kTop].ReinterpretCast<float>();
        Cast(tmp, found, RoundMode::CAST_NONE, kTop);
        PipeBarrier<PIPE_V>();
        Cast(offset, tmp, RoundMode::CAST_RINT, kTop);
        PipeBarrier<PIPE_V>();
    }

    // Keep hit order. Sort just the compacted prefix. The index fits
    // exactly into float for all supported sequence lengths.
    __aicore__ inline void Partition(int row)
    {
        auto mask = ub[2 * kTop].ReinterpretCast<uint8_t>();
        auto misses = ub[3 * kTop];
        auto hits = ub[4 * kTop];
        auto targets = ub[5 * kTop];
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        CompareScalar(mask, ub[kTop], int32_t(contract::MISS_SLOT), CMPMODE::EQ, kTop);
        PipeBarrier<PIPE_V>();
        uint64_t size = 0;
        GatherMask(misses, ub, mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
        PipeBarrier<PIPE_V>();
        const int n = static_cast<int>(size);
        if (n < kTop) {
            Not(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), kTop / 16);
            PipeBarrier<PIPE_V>();
            GatherMask(hits, ub, mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
            GatherMask(targets, ub[kTop], mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(src[row * kTop + n], hits, kTop - n);
            Write(dst[row * kTop + n], targets, kTop - n);
        }
        if (n) {
            const int m = n <= kSmallSort ? kSmallSort : (n <= kMediumSort ? kMediumSort : kTop);
            auto keys = ub[6 * kTop].ReinterpretCast<float>();
            auto pairs = ub[7 * kTop].ReinterpretCast<float>();
            auto tmp = ub[9 * kTop].ReinterpretCast<float>();
            auto payload = misses.ReinterpretCast<uint32_t>();
            Duplicate(keys, -1.0e20f, m);
            PipeBarrier<PIPE_V>();
            Cast(keys, misses, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Muls(keys, keys, -1.0f, n);
            PipeBarrier<PIPE_V>();
            LIMtpC8ServiceVec::SortAll(pairs, keys, payload, tmp, m);
            LIMtpC8ServiceVec::ExtractIndex(ub.ReinterpretCast<uint32_t>(), pairs.ReinterpretCast<uint32_t>(), m);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(src[row * kTop], ub, n);
        }
        Count(counts[row], n);
    }

    __aicore__ inline void Count(GlobalTensor<int32_t> out, int n)
    {
        ub.SetValue(kCounts, n);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        Write(out, ub[kCounts], 1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Row(int row, int b)
    {
        if (b < 0) {
            Duplicate(ub, -1, kTop);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(src[row * kTop], ub, kTop);
            Write(dst[row * kTop], ub, kTop);
            Count(counts[row], 0);
            return;
        }
        if (!meta.GetValue(b * contract::META_WIDTH + contract::OFFLOAD_COUNT)) return;
        Read(ub, src[row * kTop], kTop);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        Lookup(b, meta.GetValue(b * contract::META_WIDTH + contract::SEQ_LENGTH));
        Partition(row);
    }

    // Empty slots have already been invalidated. Protect hits only when
    // the union overflows the reserve. The overflow scan ignores scores.
    static constexpr int kHitBase = kScratch + qlih22::kWords;
    static_assert(kHitBase + 2 * kTop <= kCounts);

    __aicore__ inline void LoadHits(const qlih22::Merge &plan, int begin, int route, int page)
    {
        const int first = plan.lengths[route];
        Read(ub[kHitBase + page * kTop], dst[(begin + route) * kTop + first], kTop - first);
    }

    __aicore__ inline bool ProtectHits(qlih22::Merge &plan, int begin)
    {
        auto scratch = ub[kScratch];
        Duplicate(scratch, 0, qlih22::kWords);
        plan.used = reinterpret_cast<__ubuf__ uint32_t *>(scratch.GetPhyAddr());
        int r = 0, page = 0;
        while (r < plan.routes && plan.lengths[r] == kTop) ++r;
        if (r < plan.routes) LoadHits(plan, begin, r, page);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        while (r < plan.routes) {
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            int next = r + 1;
            while (next < plan.routes && plan.lengths[next] == kTop) ++next;
            // Prefetch into the other page while scalar code marks this suffix.
            if (next < plan.routes) LoadHits(plan, begin, next, page ^ 1);
            auto row = reinterpret_cast<__ubuf__ const int32_t *>(ub.GetPhyAddr()) + kHitBase + page * kTop;
            const int length = kTop - plan.lengths[r];
            int i = 0;
            bool valid = true;
            for (; i + 4 <= length; i += 4) {
                const int a = row[i], b = row[i + 1], c = row[i + 2], d = row[i + 3];
                if (a >= plan.capacity || b >= plan.capacity || c >= plan.capacity || d >= plan.capacity) {
                    valid = false;
                    break;
                }
                // Keep ORs ordered: several slots may share one bitmap word.
                if (a >= 0) plan.Protect(a);
                if (b >= 0) plan.Protect(b);
                if (c >= 0) plan.Protect(c);
                if (d >= 0) plan.Protect(d);
            }
            for (; valid && i < length; ++i) {
                const int slot = row[i];
                if (slot >= plan.capacity) valid = false;
                else if (slot >= 0) plan.Protect(slot);
            }
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            if (!valid) {
                if (next < plan.routes) SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                return false;
            }
            page ^= 1;
            r = next;
        }
        return true;
    }

    // After hits and reserved slots are marked, the bitmap stays immutable.
    // Consume each word low bit first, even across WideMerge output chunks.
    struct FreeSlots {
        int word = 0;
        uint32_t available = 0;

        __aicore__ inline int Take(const qlih22::Merge &plan)
        {
            while (!available) {
                const int remaining = plan.capacity - word * 32;
                if (remaining <= 0) return -1;
                available = ~plan.used[word++];
                if (remaining < 32) available &= (1U << remaining) - 1U;
            }
            const uint64_t lowest = available & (0U - available);
            available &= available - 1U;
            return (word - 1) * 32 + int(63U - AscendC::ScalarCountLeadingZero(lowest));
        }
    };

    __aicore__ inline bool Spill(qlih22::Merge &plan, int begin, int used, int n)
    {
        if (!ProtectHits(plan, begin)) return false;
        for (int i = 0; i < used; ++i) plan.Protect(plan.dest[i]);
        FreeSlots cursor;
        while (used < n) {
            const int slot = cursor.Take(plan);
            if (slot < 0) return false;
            plan.dest[used++] = slot;
        }
        return true;
    }

    // Keep all sorted prefixes in UB. Consume replaces each source with
    // its final slot, so even 14 disjoint TopKs need no GM rank workspace.
    __aicore__ inline int AllocateWide(qlih22::Merge &plan, int b, int begin, int free, int sum)
    {
        constexpr int slotsBase = qlih22::kWideRoutes * kTop;
        constexpr int idsBase = slotsBase + kTop;
        static_assert(idsBase + kTop <= kScratch);
        static_assert(kScratch + qlih22::kWords + kTop <= kCounts);
        const int length = meta.GetValue(b * contract::META_WIDTH + contract::SEQ_LENGTH);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        qlih22::WideMerge merge;
        if (!merge.Init(plan.sources, plan.lengths, plan.routes, length)) return -1;
        int n = 0;
        FreeSlots cursor;
        while (merge.Head() < length) {
            if (n >= plan.capacity) return -1;
            const int pos = n % kTop;
            if (!pos && n < free) {
                const int available = (free < sum ? free : sum) - n;
                Read(ub[slotsBase], empty[uint64_t(b) * depth + n], available < kTop ? available : kTop);
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            }
            int slot;
            if (n < free) {
                slot = ub.GetValue(slotsBase + pos);
                if (slot < 0 || slot >= plan.capacity) return -1;
            } else {
                // n counts distinct misses. Only the first unserved ID needs
                // the hit bitmap, even if many routes share the same IDs.
                if (n == free) {
                    if (!ProtectHits(plan, begin)) return -1;
                    // The partial chunk is still in UB. Replay earlier full
                    // chunks from the immutable reserve using the hit scratch.
                    auto prior = ub[kHitBase];
                    for (int start = 0; start < free - pos; start += kTop) {
                        Read(prior, empty[uint64_t(b) * depth + start], kTop);
                        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                        for (int j = 0; j < kTop; ++j) plan.Protect(prior.GetValue(j));
                        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                    }
                    for (int j = 0; j < pos; ++j) plan.Protect(ub.GetValue(slotsBase + j));
                }
                slot = cursor.Take(plan);
                if (slot < 0) return -1;
                ub.SetValue(slotsBase + pos, slot);
            }
            const int id = merge.Head();
            do {
                if (!merge.Consume(plan.sources, slot, length)) return -1;
            } while (merge.Head() == id);
            ub.SetValue(idsBase + pos, id);
            ++n;
            if (pos + 1 == kTop || merge.Head() == length) {
                const uint64_t offset = uint64_t(b) * kPlan + n - pos - 1;
                SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
                Write(copySrc[offset], ub[idsBase], pos + 1);
                Write(copyDst[offset], ub[slotsBase], pos + 1);
                SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
            }
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (int r = 0; r < plan.routes; ++r) {
            Write(dst[(begin + r) * kTop], ub[r * kTop], plan.lengths[r]);
        }
        return n;
    }

    __aicore__ inline void RemapPrefix(int base, int len, int output)
    {
        auto offsets = ub[base].ReinterpretCast<uint32_t>();
        auto ranks = ub[kUnion + base];
        ShiftLeft(offsets, ranks.ReinterpretCast<uint32_t>(), 2U, len);
        PipeBarrier<PIPE_V>();
        Gather(ranks.ReinterpretCast<float>(), ub[3 * kUnion].ReinterpretCast<float>(), offsets, 0U, len);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        Write(dst[output], ranks, len);
    }

    static constexpr int kPartition = qlih::COMPACT_MISSES;
    static constexpr int kRetryWide = -2;
    static_assert(kHitBase + kPartition <= kCounts);
    static_assert(kPartition + qlih22::kWideRoutes * (kWordAlign - 1) <= kUnion);

    // Probe at most one compact bucket. The smallest last ID of a truncated
    // row bounds every other row too: each sorted prefix is strictly increasing.
    __aicore__ inline int PartitionRows(const qlih22::Merge &full, qlih22::Merge &part,
        int begin, const int *pos, int remaining, int length, int *starts)
    {
        int active = 0;
        for (int r = 0; r < full.routes; ++r) active += pos[r] < full.lengths[r];
        if (!active) return 0;
        const int width = (kPartition / active) & -kWordAlign;
        int cutoff = length - 1;
        if (remaining > kPartition) {
            int at = kHitBase;
            for (int r = 0; r < full.routes; ++r) {
                const int left = full.lengths[r] - pos[r];
                if (!left) continue;
                starts[r] = at;
                Read(ub[at], src[(begin + r) * kTop + pos[r]], left < width ? left : width);
                at += width;
            }
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (int r = 0; r < full.routes; ++r) {
                if (full.lengths[r] - pos[r] <= width) continue;
                const int last = ub.GetValue(starts[r] + width - 1);
                if (last < cutoff) cutoff = last;
            }
        }
        int total = 0, padded = 0;
        for (int r = 0; r < full.routes; ++r) {
            int n = full.lengths[r] - pos[r];
            if (remaining > kPartition && n) {
                int lo = 0, hi = n < width ? n : width;
                while (lo < hi) {
                    const int mid = (lo + hi) / 2;
                    if (ub.GetValue(starts[r] + mid) <= cutoff) lo = mid + 1;
                    else hi = mid;
                }
                n = lo;
            }
            starts[r] = padded;
            part.lengths[r] = n;
            total += n;
            padded += (n + kWordAlign - 1) & -kWordAlign;
        }
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        return total;
    }

    // Protect only the original hit suffixes, never already remapped misses.
    // The reserve is immutable, so it can be replayed once when spill begins.
    __aicore__ inline bool StartPartitionSpill(qlih22::Merge &full, int b, int begin, int free)
    {
        if (!ProtectHits(full, begin)) return false;
        auto prior = ub[kHitBase];
        for (int start = 0; start < free; start += kTop) {
            const int count = free - start < kTop ? free - start : kTop;
            Read(prior, empty[uint64_t(b) * depth + start], count);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (int i = 0; i < count; ++i) full.Protect(prior.GetValue(i));
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
        return true;
    }

    __aicore__ inline int AllocatePartitions(qlih22::Merge &full, int b, int begin, int free, int remaining)
    {
        const int length = meta.GetValue(b * contract::META_WIDTH + contract::SEQ_LENGTH);
        int pos[qlih22::kWideRoutes] = {};
        int starts[qlih22::kWideRoutes];
        qlih22::Merge part;
        part.routes = full.routes;
        part.capacity = full.capacity;
        part.sources = full.sources;
        part.slots = full.slots;
        part.ids = full.ids;
        part.dest = full.dest;
        FreeSlots cursor;
        int done = 0;
        while (remaining > 0) {
            const int total = PartitionRows(full, part, begin, pos, remaining, length, starts);
            if (total <= 0 || total > kPartition || total > remaining) return kRetryWide;
            for (int r = 0; r < part.routes; ++r) {
                if (part.lengths[r]) Read(ub[2 * kUnion + starts[r]],
                    src[(begin + r) * kTop + pos[r]], part.lengths[r]);
            }
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            const int n = qlih22::CompactSteady<true>(part, ub, total, length, starts);
            if (n <= 0 || n > total) return kRetryWide;
            if (done + n > full.capacity) return -1;
            const int reserve = done >= free ? 0 : (free - done < n ? free - done : n);
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            if (reserve) {
                Read(ub[3 * kUnion], empty[uint64_t(b) * depth + done], reserve);
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                for (int j = 0; j < reserve; ++j) {
                    if (part.dest[j] < 0 || part.dest[j] >= full.capacity) return -1;
                }
            }
            if (reserve < n && done <= free && !StartPartitionSpill(full, b, begin, free)) return -1;
            for (int j = reserve; j < n; ++j) {
                const int slot = cursor.Take(full);
                if (slot < 0) return -1;
                part.dest[j] = slot;
            }
            const uint64_t at = uint64_t(b) * kPlan + done;
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
            Write(copySrc[at], ub[2 * kUnion], n);
            Write(copyDst[at], ub[3 * kUnion], n);
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            for (int r = 0; r < part.routes; ++r) {
                const int len = part.lengths[r];
                if (!len) continue;
                RemapPrefix(starts[r], len, (begin + r) * kTop + pos[r]);
                pos[r] += len;
            }
            // Drain the output DMA before the next sort reuses pairs and ranks.
            PipeBarrier<PIPE_ALL>();
            done += n;
            remaining -= total;
        }
        return done;
    }

    __aicore__ inline int Allocate(int b, int begin, int q)
    {
        int capacity = meta.GetValue(b * contract::META_WIDTH + contract::HOT_CAPACITY);
        int free = meta.GetValue(b * contract::META_WIDTH + contract::FREE_COUNT);
        if (capacity < 0 || capacity > depth || free < 0 || free > capacity) return -1;
        qlih22::Merge plan;
        auto base = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
        plan.sources = base;
        plan.slots = base + kUnion;
        plan.ids = base + 2 * kUnion;
        plan.dest = base + 3 * kUnion;
        plan.routes = q;
        plan.capacity = capacity;
        Read(ub[kCounts], counts[begin], q);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        // Q2/Q3 otherwise scan all route heads twice per distinct miss.
        // Keep the existing single-row and specialized four-way paths.
        const bool wide = q > qlih22::kRoutes;
        const bool usePackedRows = wide || q == 2 || q == 3;
        int starts[qlih22::kWideRoutes];
        int sum = 0, padded = 0;
        for (int r = 0; r < q; ++r) {
            int len = ub.GetValue(kCounts + r);
            if (len < 0 || len > kTop) return -1;
            plan.lengths[r] = len;
            sum += len;
            if (usePackedRows) {
                starts[r] = padded;
                padded += (len + kWordAlign - 1) & -kWordAlign;
            } else {
                Read(ub[r * kTop], src[(begin + r) * kTop], len);
            }
        }
        if (!sum) return 0;
        const bool compact = usePackedRows && sum <= qlih::COMPACT_MISSES;
        if (usePackedRows && !compact) {
            if (wide) {
                const int count = AllocatePartitions(plan, b, begin, free, sum);
                if (count != kRetryWide) return count;
                PipeBarrier<PIPE_ALL>();
            }
            // Restore fixed-pitch rows for the original large-union merge.
            for (int r = 0; r < q; ++r)
                Read(ub[r * kTop], src[(begin + r) * kTop], plan.lengths[r]);
            if (wide) return AllocateWide(plan, b, begin, free, sum);
        }
        int n;
        if (compact) {
            for (int r = 0; r < q; ++r)
                Read(ub[2 * kUnion + starts[r]], src[(begin + r) * kTop], plan.lengths[r]);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            n = qlih22::CompactSteady<true>(plan, ub, sum, meta.GetValue(b * contract::META_WIDTH + contract::SEQ_LENGTH), starts);
            if (n < 0) return -1;
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            Read(ub[3 * kUnion], empty[uint64_t(b) * depth], free < n ? free : n);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        } else {
            // Prefetch slots alongside the small-route prefixes.
            Read(ub[3 * kUnion], empty[uint64_t(b) * depth], free < sum ? free : sum);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            n = plan.MergePrefixes(meta.GetValue(b * contract::META_WIDTH + contract::SEQ_LENGTH));
        }
        if (n < 0 || n > capacity || (n > free && !Spill(plan, begin, free, n))) return -1;
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
        Write(copySrc[uint64_t(b) * kPlan], ub[2 * kUnion], n);
        Write(copyDst[uint64_t(b) * kPlan], ub[3 * kUnion], n);
        // Convert per-route union ranks back into actual slots.
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        for (int r = 0; r < q; ++r) {
            const int len = plan.lengths[r];
            if (!len) continue;
            const int base = compact ? starts[r] : r * kTop;
            RemapPrefix(base, len, (begin + r) * kTop);
        }
        return n;
    }

    // The score-stage barrier has published every AIV's partial maximum.
    // Split the sequence across AIVs and reuse the selector's idle UB.
    // Only row zero survives. No inter-tile dependency or new barrier.
    __aicore__ inline void PoolScores(GM_ADDR scores, const LihTilingData &t, int active, int lane, int step)
    {
        constexpr int tile = 16384;
        static_assert(2 * tile * sizeof(int16_t) <= kWords * kWordBytes);
        GlobalTensor<int16_t> keys;
        keys.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(scores));
        auto best = ub.ReinterpretCast<int16_t>();
        auto next = best[tile];
        for (int i = 0; i < active; ++i) {
            const auto row = meta[i * contract::META_WIDTH];
            const int q = row.GetValue(contract::QUERY_COUNT);
            if (q == 1 || !row.GetValue(contract::OFFLOAD_COUNT)) continue;
            const int parts = 2 * (q / 4) + (q % 4 == 1 ? 1 : q % 4 ? 2 : 0);
            const int length = row.GetValue(contract::SEQ_LENGTH);
            const auto base = keys[uint64_t(i) * t.scoreRoutes * t.sourceCapacity];
            for (; lane * tile < length; lane += step) {
                const int start = lane * tile;
                const int n = length - start < tile ? length - start : tile;
                const int aligned = (n + kSlotAlign - 1) & -kSlotAlign;
                DataCopy(best, base[start], aligned);
                for (int p = 1; p < parts; ++p) {
                    DataCopy(next, base[p * t.sourceCapacity + start], aligned);
                    SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                    Max(best, best, next, n);
                    SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                }
                PipeBarrier<PIPE_V>();
                Adds(best, best, static_cast<int16_t>(-32768), n);
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                DataCopyPad(base[start], best, DataCopyExtParams{1, uint32_t(n) * 2U, 0, 0, 0});
                SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
            }
            lane -= (length + tile - 1) / tile;
        }
    }

    __aicore__ inline void Process(TPipe &pipe, int active, int batch, int total, GM_ADDR scores, const LihTilingData &t)
    {
        TBuf<TPosition::VECCALC> buf;
        pipe.InitBuffer(buf, kWords * sizeof(int32_t));
        ub = buf.Get<int32_t>();
        int lane = GetBlockIdx(), step = 2 * GetBlockNum();
        if (contract::POOL_SCORES) PoolScores(scores, t, active, lane, step);
        int b = 0;
        for (int i = lane; i < total; i += step) {
            while (b < active && i >= ends.GetValue(b)) ++b;
            Row(i, b < active ? b : -1);
        }
        SyncAll();
        for (int i = lane; i < batch; i += step) {
            if (!active) {
                Count(copies[i], 0);
                continue;
            }
            if (!meta.GetValue(i * contract::META_WIDTH + contract::OFFLOAD_COUNT)) continue;
            const int begin = i ? ends.GetValue(i - 1) : 0;
            Count(copies[i], Allocate(i, begin, ends.GetValue(i) - begin));
        }
    }
};

__aicore__ inline void Run(TPipe &pipe, const LihTilingData &t, GM_ADDR weights, GM_ADDR qs, GM_ADDR query,
    GM_ADDR ks, GM_ADDR key, GM_ADDR table, GM_ADDR ends, GM_ADDR lengths, GM_ADDR valid, GM_ADDR slots,
    GM_ADDR empty, GM_ADDR meta, GM_ADDR scores, GM_ADDR src, GM_ADDR dst, GM_ADDR counts,
    GM_ADDR copySrc, GM_ADDR copyDst, GM_ADDR copies, GM_ADDR workspace)
{
    const auto end = Ints(ends);
    const auto info = Ints(meta);
    const auto rows = contract::ReadRows(t, valid, ends, lengths, meta);
    const int active = rows.active, last = rows.last;
    const uint32_t offloaded = rows.offloaded;
    if (active) {
        LIMtpC8Preload<ScoreType> li;
        li.Init(query, key, weights, qs, ks, ends, lengths, table, src, dst, scores, counts,
                workspace, &t, active, last, &pipe);
        if ASCEND_IS_AIV {
            li.vectorService.InitDemandOutputs(meta, copies, offloaded, t.totalQueryRows, t.batchSize);
        }
        li.Process();
        if (!offloaded) return;
    }
    if ASCEND_IS_AIV {
        SyncAll();
        pipe.Reset();
        Selector op;
        op.ends = end;
        op.meta = info;
        op.empty = Ints(empty);
        op.slots.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(slots));
        op.src = Ints(src);
        op.dst = Ints(dst);
        op.counts = Ints(counts);
        op.copySrc = Ints(copySrc);
        op.copyDst = Ints(copyDst);
        op.copies = Ints(copies);
        op.depth = t.depth;
        op.pitch = t.slotPitch;
        // Active batches already published padding in the TopK stage.
        op.Process(pipe, active, active ? active : t.batchSize, active ? last : t.totalQueryRows, scores, t);
    }
}
} // namespace demand22
