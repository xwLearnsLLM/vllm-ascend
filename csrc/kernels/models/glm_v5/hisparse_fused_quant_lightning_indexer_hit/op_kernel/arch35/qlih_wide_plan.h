// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_allocate.h"
#include "qlih_sort.h"

namespace qlih::demand {
// Window the source bitmap, not the token ID. The union has at most
// 14 * 2048 entries, so every occurrence rank fits in uint16 even at 2M.
constexpr int WIDE_ITEMS = MAX_ROUTES * TOPK;
constexpr int WINDOW_WORDS = 8 * LANES;
constexpr int WINDOW_TOKENS = WINDOW_WORDS * WARP;
constexpr int RANK_WORDS = WIDE_ITEMS / 2;
constexpr int WIDE_WORDS = WIDE_ITEMS + RANK_WORDS + 2 * WINDOW_WORDS + WARPS + 1 + MAX_ROUTES;
static_assert(WIDE_ITEMS <= PLAN && WIDE_ITEMS < (1 << 16));
static_assert(WIDE_WORDS * sizeof(int) <= UB_BYTES && BIT_WORDS <= WINDOW_WORDS);

// Compact layout in int32 words. Sorted pairs stay live through remapping.
// The sort scratch becomes the destination table after SortAll.
static_assert(COMPACT_MISSES == qlih_sort::CAPACITY);
constexpr int COMPACT_SCRATCH = 2 * COMPACT_MISSES;
constexpr int COMPACT_RAW = COMPACT_SCRATCH + 2 * COMPACT_MISSES;
constexpr int COMPACT_LENGTHS = COMPACT_RAW + WIDE_ITEMS;
constexpr int COMPACT_MASKS = COMPACT_LENGTHS + ((MAX_ROUTES + 7) & ~7);
constexpr int COMPACT_OFFSETS = COMPACT_MASKS + COMPACT_MISSES / WARP;
constexpr int COMPACT_BITS = COMPACT_OFFSETS + COMPACT_MISSES / WARP;
constexpr int COMPACT_SUMS = COMPACT_BITS + BIT_WORDS;
static_assert((COMPACT_SUMS + WARPS + 1) * sizeof(int) <= UB_BYTES);

__simt_vf__ __launch_bounds__(LANES) inline void PackWideMisses(__ubuf__ int* work, int q, int total, int bucket)
{
    const int tid = threadIdx.x;
    auto keys = reinterpret_cast<__ubuf__ float*>(work);
    auto payload = work + bucket;
    for (int i = total + tid; i < bucket; i += LANES) {
        keys[i] = -1.0e30F;
        payload[i] = 0;
    }
    int begin = 0;
    for (int r = 0; r < q; ++r) {
        const int len = work[COMPACT_LENGTHS + r];
        for (int i = tid; i < len; i += LANES) {
            const int j = r * TOPK + i;
            // Descending float order gives ascending full-width source IDs.
            keys[begin + i] = -static_cast<float>(work[COMPACT_RAW + j] + 1);
            payload[begin + i] = j;
        }
        begin += len;
    }
}

__simt_vf__ __launch_bounds__(LANES) inline void CompactWidePlan(__ubuf__ int* work, __gm__ const int* meta,
                                                                 __gm__ const int* freeSlots, __gm__ int* top,
                                                                 __gm__ int* copySrc, __gm__ int* copyDst,
                                                                 __gm__ int* copies, int q, int depth, int total)
{
    const int tid = threadIdx.x;
    const int cap = L2Load(meta + HOT_CAPACITY), empty = L2Load(meta + FREE_COUNT);
    bool ok = cap >= 0 && cap <= depth && empty >= 0 && empty <= cap;
    int count = 0;
    if (ok && total > 0) {
        auto keys = reinterpret_cast<__ubuf__ float*>(work);
        auto masks = reinterpret_cast<__ubuf__ uint32_t*>(work + COMPACT_MASKS);
        auto offsets = work + COMPACT_OFFSETS;
        auto sums = work + COMPACT_SUMS;
        auto dst = work + COMPACT_SCRATCH;
        // Every lane participates in the ballot, including the partial tail.
        for (int base = 0; base < total; base += LANES) {
            const int i = base + tid;
            const bool head = i < total && (!i || keys[2 * i] != keys[2 * i - 2]);
            const uint32_t mask = asc_ballot(int(head));
            if (!(tid & (WARP - 1))) masks[i / WARP] = mask;
        }
        asc_syncthreads();
        count = ScanMasks(masks, offsets, (total + WARP - 1) / WARP, sums);
        ok = count <= cap;
        if (ok) {
            for (int i = tid; i < count && i < empty; i += LANES) dst[i] = L2Load(freeSlots + i);
            if (count > empty) ok = Spill(dst, work + COMPACT_BITS, sums, top, q, cap, empty, count);
            asc_syncthreads();
            if (ok) {
                for (int i = tid; i < total; i += LANES) {
                    const bool head = (masks[i / WARP] & (1U << (i % WARP))) != 0;
                    const int rank = MaskRank(masks, offsets, i) + int(head) - 1;
                    const int slot = dst[rank];
                    if (head) {
                        L2Store(copySrc + rank, -static_cast<int>(keys[2 * i]) - 1);
                        L2Store(copyDst + rank, slot);
                    }
                    L2Store(top + work[2 * i + 1], slot);
                }
            }
        }
    }
    if (!tid) L2Store(copies, ok ? count : -1);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void WidePlan(__ubuf__ int* work, __gm__ const int* meta,
                                                          __gm__ const int* freeSlots, __gm__ const int* src,
                                                          __gm__ int* top, __gm__ const int* counts,
                                                          __gm__ int* copySrc, __gm__ int* copyDst, __gm__ int* copies,
                                                          int q, int depth)
{
    const int tid = threadIdx.x;
    const int cap = L2Load(meta + HOT_CAPACITY), empty = L2Load(meta + FREE_COUNT);
    const int length = L2Load(meta + SEQ_LENGTH);
    auto dst = work;
    auto ranks = reinterpret_cast<__ubuf__ uint16_t*>(dst + WIDE_ITEMS);
    auto bits = work + WIDE_ITEMS + RANK_WORDS;
    auto masks = reinterpret_cast<__ubuf__ uint32_t*>(bits);
    auto offsets = bits + WINDOW_WORDS;
    auto sums = offsets + WINDOW_WORDS;
    auto sizes = sums + WARPS + 1;
    if (tid < q) sizes[tid] = L2Load(counts + tid);
    asc_syncthreads();
    bool ok = cap >= 0 && cap <= depth && empty >= 0 && empty <= cap;
    for (int r = 0; r < q; ++r) ok = ok && sizes[r] >= 0 && sizes[r] <= TOPK;
    int count = 0;
    for (int base = 0; ok && base < length; base += WINDOW_TOKENS) {
        for (int i = tid; i < WINDOW_WORDS; i += LANES) bits[i] = 0;
        asc_syncthreads();
        for (int r = 0; r < q; ++r) {
            for (int i = tid; i < sizes[r]; i += LANES) {
                const int id = L2Load(src + r * TOPK + i) - base;
                if (uint32_t(id) < uint32_t(WINDOW_TOKENS)) Mark(bits, id);
            }
        }
        asc_syncthreads();
        // Prefix scans in source order also define the empty-slot order.
        for (int i = tid; i < WINDOW_WORDS; i += LANES) {
            uint32_t word = masks[i];
            int total = 0;
            int rank = count + Prefix(__popc(word), sums, total);
            offsets[i] = rank;
            while (word) {
                const uint32_t bit = word & (0U - word);
                L2Store(copySrc + rank++, int(base + i * WARP + __popc(bit - 1U)));
                word ^= bit;
            }
            count += total;
        }
        asc_syncthreads();
        for (int r = 0; r < q; ++r) {
            for (int i = tid; i < sizes[r]; i += LANES) {
                const int j = r * TOPK + i;
                const int id = L2Load(src + j) - base;
                if (uint32_t(id) < uint32_t(WINDOW_TOKENS)) ranks[j] = MaskRank(masks, offsets, id);
            }
        }
        asc_syncthreads();
        ok = count <= cap;
    }
    if (ok) {
        for (int i = tid; i < count && i < empty; i += LANES) dst[i] = L2Load(freeSlots + i);
        if (count > empty) ok = Spill(dst, bits, sums, top, q, cap, empty, count);
        asc_syncthreads();
        if (ok) {
            for (int i = tid; i < count; i += LANES) L2Store(copyDst + i, dst[i]);
            for (int r = 0; r < q; ++r) {
                for (int i = tid; i < sizes[r]; i += LANES) {
                    const int j = r * TOPK + i;
                    L2Store(top + j, dst[ranks[j]]);
                }
            }
        }
    }
    if (!tid) L2Store(copies, ok ? count : -1);
    asc_threadfence();
}
}  // namespace qlih::demand
