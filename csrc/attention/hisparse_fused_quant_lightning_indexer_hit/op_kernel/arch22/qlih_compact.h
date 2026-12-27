// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_plan.h"

namespace qlih22 {
using namespace AscendC;
using LIMtpC8ServiceVec::SetWaitFlag;

// Each prefix is already sorted. Pack its keys and aligned rank offsets
// with Sort32, then merge the four unequal lists in a single instruction.
__aicore__ inline void MergeSortedRows(const Merge &plan, LocalTensor<int32_t> &ub,
    const int *starts, int padded, int keyBase)
{
    auto pairs = ub.ReinterpretCast<float>();
    auto tmp = ub[kUnion].ReinterpretCast<float>();
    auto payload = ub[padded];
    auto bias = ub[kUnion];
    Duplicate(ub, 0, padded);
    Duplicate(bias, keyBase, padded);
    ArithProgression<int32_t>(payload, 0, 1, padded);
    PipeBarrier<PIPE_V>();
    MrgSort4Info params;
    for (int r = 0; r < kRoutes; ++r) {
        const int base = starts[r];
        params.elementLengths[r] = (r + 1 < kRoutes ? starts[r + 1] : padded) - base;
        if (plan.lengths[r]) Sub(ub[base], bias, ub[2 * kUnion + base], plan.lengths[r]);
    }
    // ArithProgression below seeds the first eight offsets with scalar
    // stores over the raw prefix. Finish reading those IDs before reuse.
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    PipeBarrier<PIPE_V>();
    Sort32(tmp, pairs, payload.ReinterpretCast<uint32_t>(), padded / 32);
    PipeBarrier<PIPE_V>();
    MrgSortSrcList<float> list;
    list.src1 = tmp;
    list.src2 = tmp[2 * starts[1]];
    list.src3 = tmp[2 * starts[2]];
    list.src4 = tmp[2 * starts[3]];
    params.validBit = 0b1111;
    params.ifExhaustedSuspension = false;
    params.repeatTimes = 1;
    MrgSort<float>(pairs, list, params);
}

// Like LIM, a small wide steady union fits both SortAll buffers and
// the occurrence-to-slot map in UB. Larger totals retain MergeWide.
template<bool Packed = false>
__aicore__ inline int CompactSteady(Merge &plan, LocalTensor<int32_t> &ub, int total, int a, int *starts, int mergeLength = 0)
{
    static_assert(2 * qlih::COMPACT_MISSES <= kUnion);
    static_assert(qlih::COMPACT_MISSES + 7 * kWideRoutes <= kUnion);
    int bucket = 128;
    while (bucket < total) bucket *= 2;
    // Compact in ascending route order. The write cursor cannot pass
    // the current read position. Positive fp32 keys sort IDs ascending.
    constexpr int keyBase = 0x40000000;  // bits of 2.0f
    if (mergeLength) {
        MergeSortedRows(plan, ub, starts, mergeLength, keyBase);
    } else if constexpr (Packed) {
        // Encode only the aligned row region. Never interpret DMA fill as
        // an ID: explicitly clear each gap in the final Sort32 key array.
        const int last = plan.routes - 1;
        const int padded = starts[last] + ((plan.lengths[last] + 7) & ~7);
        auto raw = ub[2 * kUnion];
        auto constants = ub[kUnion];
        auto payload = ub[bucket];
        if (padded > bucket) {
            // Keep the original sort bucket. Strip the same DMA gaps from
            // source IDs and row offsets, retaining the aligned scatter map.
            constexpr int maskBase = 3 * kUnion;
            constexpr int maskWords = ((qlih::COMPACT_MISSES + 7 * kWideRoutes + 255) / 256) * 8;
            static_assert(maskWords + qlih::COMPACT_MISSES <= kUnion);
            auto mask = ub[maskBase];
            auto bias = ub[kUnion];  // Reuse row offsets after the second GatherMask.
            Duplicate(mask, -1, maskWords);
            ArithProgression<int32_t>(constants, 0, 1, padded);
            SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            for (int r = 0; r < plan.routes; ++r) {
                const int end = starts[r] + plan.lengths[r];
                const int gap = (8 - (end & 7)) & 7;
                if (!gap) continue;
                // Each gap ends on an 8-element boundary within one word.
                const uint32_t holes = ((1U << gap) - 1U) << (end & 31);
                const int word = maskBase + end / 32;
                ub.SetValue(word, int32_t(uint32_t(ub.GetValue(word)) & ~holes));
            }
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            GatherMaskParams params;
            params.repeatTimes = 1;
            params.src0BlockStride = 1;
            params.src0RepeatStride = 8;
            params.src1RepeatStride = 8;
            uint64_t valid = 0;
            auto packedIds = ub[maskBase + maskWords];
            Duplicate(payload, 0, bucket);
            PipeBarrier<PIPE_V>();
            GatherMask(packedIds, raw, mask.ReinterpretCast<uint32_t>(), true, uint32_t(padded), params, valid);
            if (valid != uint64_t(total)) return -1;
            GatherMask(payload, constants, mask.ReinterpretCast<uint32_t>(), true, uint32_t(padded), params, valid);
            PipeBarrier<PIPE_V>();
            Duplicate(bias, keyBase, bucket);
            Duplicate(ub, 0, bucket);
            PipeBarrier<PIPE_V>();
            Sub(ub, bias, packedIds, total);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(constants, keyBase, padded);
            ArithProgression<int32_t>(payload, 0, 1, bucket);
            PipeBarrier<PIPE_V>();
            Sub(ub, constants, raw, padded);
            if (padded < bucket) Duplicate(ub[padded], 0, bucket - padded);
            SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            for (int r = 0; r < plan.routes; ++r) {
                const int end = starts[r] + plan.lengths[r];
                for (int i = end; i < ((end + 7) & ~7); ++i) plan.sources[i] = 0;
            }
        }
    } else {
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
    }
    auto pairs = ub.ReinterpretCast<float>();
    if (!mergeLength) {
        auto tmp = ub[kUnion].ReinterpretCast<float>();
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        LIMtpC8ServiceVec::SortAll(pairs, tmp, bucket);
    }
    // Mark run heads like CompactWide. The sorted keys are positive,
    // normal float bit patterns, so adjacent equality is exact.
    // Reuse ids/dest until the scalar scatter starts. The head mask
    // stays above all DMA-aligned rank rows in the slots region.
    constexpr int limit = qlih::COMPACT_MISSES;
    constexpr int maskStart = kUnion + limit + ((7 * kWideRoutes + 7) & ~7);
    static_assert(maskStart + limit / 32 <= 2 * kUnion);
    auto offsets = ub[2 * kUnion];
    auto keys = ub[3 * kUnion].ReinterpretCast<float>();
    auto prev = ub[3 * kUnion + limit].ReinterpretCast<float>();
    auto heads = ub[maskStart].ReinterpretCast<uint8_t>();
    constexpr int pairBytes = 2 * sizeof(int32_t);
    const int aligned = (total + 63) & ~63;
    PipeBarrier<PIPE_V>();
    ArithProgression<int32_t>(offsets, -pairBytes, pairBytes, aligned);
    PipeBarrier<PIPE_V>();
    Maxs(offsets, offsets, 0, aligned);
    PipeBarrier<PIPE_V>();
    Gather(prev, pairs, offsets.ReinterpretCast<uint32_t>(), 0U, aligned);
    LIMtpC8ServiceVec::ExtractScoreBits(keys.ReinterpretCast<uint32_t>(),
                                        pairs.ReinterpretCast<uint32_t>(), aligned);
    PipeBarrier<PIPE_V>();
    Compare(heads, keys, prev, CMPMODE::NE, aligned);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    if constexpr (Packed) {
        // The predecessor of the first key is itself. Include it explicitly.
        // Do not count the transition to the first padding key, including
        // on hardware that reads the whole final 64-lane mask.
        const int tail = total & 31;
        if (tail) {
            const int word = maskStart + total / 32;
            ub.SetValue(word, uint32_t(ub.GetValue(word)) & ((1U << tail) - 1U));
        }
        if (((total + 31) / 32) & 1) ub.SetValue(maskStart + aligned / 32 - 1, 0);
        ub.SetValue(maskStart, ub.GetValue(maskStart) | 1);
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        auto decoded = prev.ReinterpretCast<int32_t>();
        Duplicate(offsets, keyBase, aligned);
        PipeBarrier<PIPE_V>();
        Sub(decoded, offsets, keys.ReinterpretCast<int32_t>(), aligned);
        PipeBarrier<PIPE_V>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t unique = 0;
        GatherMask(offsets, decoded, heads.ReinterpretCast<uint32_t>(), true, uint32_t(total), params, unique);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        if (unique > uint64_t(plan.capacity)) return -1;
        // Each payload is a distinct aligned-row position. Decode four
        // inclusive ranks from one nibble without testing each run head.
        int rank = -1;
        for (int base = 0; base < total; base += 32) {
            uint32_t bits = uint32_t(ub.GetValue(maskStart + base / 32));
            const int end = base + 32 < total ? base + 32 : total;
            int i = base;
            for (; i + 4 <= end; i += 4, bits >>= 4) {
                const int p0 = plan.sources[2 * i + 1], p1 = plan.sources[2 * i + 3];
                const int p2 = plan.sources[2 * i + 5], p3 = plan.sources[2 * i + 7];
                const int lo = (bits & 1U) + ((bits >> 1) & 1U);
                const int hi = ((bits >> 2) & 1U) + ((bits >> 3) & 1U);
                plan.slots[p0] = rank + int(bits & 1U);
                plan.slots[p1] = rank + lo;
                plan.slots[p2] = rank + lo + int((bits >> 2) & 1U);
                rank += lo + hi;
                plan.slots[p3] = rank;
            }
            for (; i < end; ++i, bits >>= 1) {
                rank += int(bits & 1U);
                plan.slots[plan.sources[2 * i + 1]] = rank;
            }
        }
        return rank + 1 == int(unique) ? int(unique) : -1;
    }
    int n = 0;
    for (int base = 0; base < total; base += 32) {
        uint32_t mask = static_cast<uint32_t>(ub.GetValue(maskStart + base / 32));
        if (!base) mask |= 1U; // The first key was compared with itself.
        const int end = base + 32 < total ? base + 32 : total;
        for (int i = base; i < end; ++i, mask >>= 1) {
            if (mask & 1U) {
                if (n == plan.capacity) return -1;
                plan.ids[n++] = keyBase - plan.sources[2 * i];
            }
            plan.slots[plan.sources[2 * i + 1]] = n - 1;
        }
    }
    return n;
}

} // namespace qlih22
