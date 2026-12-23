// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_plan.h"

namespace qlih {
// Only overflow needs a protection bitmap. The empty list and hits are
// disjoint by construction. Mark both before taking arbitrary other slots.
__simt_callee__ inline bool Spill(__ubuf__ int *work, __gm__ const int *top,
    int q, int capacity, int empty, int count)
{
    const int tid = threadIdx.x;
    auto dst = work + CANDIDATES;
    auto bits = work + PROTECTED;
    for (int i = tid; i < capacity / 32; i += LANES) bits[i] = 0;
    asc_syncthreads();
    for (int i = tid; i < empty; i += LANES) Mark(bits, dst[i]);
    for (int i = tid; i < TOPK * q; i += LANES) {
        const int slot = L2Load(top + i);
        if (slot >= 0 && slot < capacity) Mark(bits, slot);
    }
    asc_syncthreads();
    // Hot capacity is a multiple of 128. One or two 32-slot words per lane.
    int got = empty;
    for (int base = 0; base < capacity / 32 && got < count; base += LANES) {
        const int k = base + tid;
        uint32_t freeBits = k < capacity / 32 ? ~uint32_t(bits[k]) : 0;
        int total = 0;
        int j = got + Prefix(__popc(freeBits), work + SUMS, total);
        while (freeBits && j < count) {
            const uint32_t bit = freeBits & (0U - freeBits);
            dst[j++] = k * 32 + __popc(bit - 1U);
            freeBits ^= bit;
        }
        got += total;
        asc_syncthreads();
    }
    return got >= count;
}

// One thread owns a unique miss and all its occurrences in the MTP routes.
// Retain the full token id. The run heads and pairs live until remapping ends.
__simt_vf__ __launch_bounds__(LANES) inline void DemandPlan(
    __ubuf__ int *work, __gm__ const int *meta, __gm__ const int *freeSlots,
    __gm__ const int *top, __gm__ int *snap, __gm__ int *copies,
    int row, int q, int length, int written, int depth)
{
    const int tid = threadIdx.x;
    const int capacity = L2Load(meta), empty = L2Load(meta + 2);
    const int total = work[STAGED_TOTAL];
    int route = 0;
    if (!total) {
        while (route + 1 < q && !work[ROUTE_LENGTHS + route]) ++route;
    }
    const int count = total > 0 ? work[NARROW_UNIQUE] : work[ROUTE_LENGTHS + route];
    bool ok = total >= 0 && count >= 0 && count <= CAP && count <= capacity &&
        capacity <= depth && capacity % 128 == 0 && empty >= 0 && empty <= capacity;
    if (ok) {
        auto dst = work + CANDIDATES;
        for (int i = tid; i < count && i < empty; i += LANES) dst[i] = L2Load(freeSlots + i);
        if (count > empty) ok = Spill(work, top, q, capacity, empty, count);
        if (ok) {
            auto src = work + CAP / 2;
            auto remap = work + STAGED_DST;
            auto pairs = work + NARROW_PAIRS;
            auto keys = reinterpret_cast<__ubuf__ float *>(pairs);
            auto heads = work + NARROW_HEADS;
            for (int i = tid; i < count; i += LANES) {
                if (!total) {
                    const int j = route * TOPK + i;
                    src[i] = work[TEMP + j];
                    remap[j] = dst[i];
                } else {
                    const int start = heads[i], end = i + 1 == count ? total : heads[i + 1];
                    src[i] = -static_cast<int>(keys[2 * start]) - 1;
                    for (int j = start; j < end; ++j) remap[pairs[2 * j + 1]] = dst[i];
                }
            }
        }
    }
    if (!tid) {
        work[PLAN_DMA_MODE] = ok ? MODE_STEADY : MODE_SKIP;
        work[PLAN_DMA_COPIES] = ok ? count : 0;
        L2Store(copies, ok ? count : 0);
    }
    if (tid < SNAPSHOT_WIDTH) {
        const int fields[SNAPSHOT_WIDTH] = {ok ? 1 : -1, row, empty, q, length, capacity, written, L2Load(meta + 1)};
        L2Store(snap + tid, fields[tid]);
    }
    asc_threadfence();
}
} // namespace qlih
