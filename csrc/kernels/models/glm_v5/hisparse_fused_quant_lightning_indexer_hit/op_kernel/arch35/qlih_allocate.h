// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_parallel.h"

namespace qlih::demand {
// Each MTP route has at most TOPK misses. The merge inputs are no longer
// needed when the unique ids and their assigned slots are produced.
constexpr int NARROW_HEADS = CAP;
constexpr int TEMP = 2 * CAP;
constexpr int NARROW_PAIRS = TEMP;
constexpr int DEST = TEMP + 2 * CAP;
constexpr int STAGED_DST = DEST + CAP;
constexpr int PROTECTED = STAGED_DST + CAP;
constexpr int SUMS = PROTECTED + BIT_WORDS;
constexpr int ROUTE_LENGTHS = SUMS + WARPS + 1;
constexpr int STAGED_LENGTHS = (ROUTE_LENGTHS + SMALL_ROUTES + 7) & ~7;
constexpr int STAGED_TOTAL = STAGED_LENGTHS + 8;
constexpr int NARROW_UNIQUE = STAGED_TOTAL + 1;
constexpr int PLAN_DMA_COPIES = STAGED_TOTAL + 2;
static_assert((PLAN_DMA_COPIES + 1) * sizeof(int) <= UB_BYTES);

__simt_callee__ inline void Mark(__ubuf__ int* bits, int slot)
{
    asc_atomic_or(bits + (slot >> 5), static_cast<int>(1U << (slot & 31)));
}

__simt_vf__ __launch_bounds__(LANES) inline void PackNarrowPairs(__ubuf__ int* work, int q)
{
    auto keys = reinterpret_cast<__ubuf__ float*>(work);
    const int tid = threadIdx.x;
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < work[ROUTE_LENGTHS + r]; i += LANES) {
            const int j = r * TOPK + i;
            keys[2 * j] = -static_cast<float>(work[TEMP + j]) - 1.0F;
            work[2 * j + 1] = j;
        }
    }
}

// As in LIM's DeduplicateSortedPairs, compare adjacent keys and squeeze
// the run heads in SIMD. Store positions so the original occurrence ranks
// can be recovered without binary searching the deduplicated source list.
__simd_vf__ inline void CollectNarrowHeads(__ubuf__ uint32_t* heads, __ubuf__ uint32_t* pairs, uint32_t total)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> zero, one, limit, sentinel;
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    Duplicate(limit, total);
    Duplicate(sentinel, 0xffffffffU);
    ClearSpr<AscendC::SpecialPurposeReg::AR>();
    UnalignRegForStore cursor;
    for (uint32_t base = 0; base < total; base += VECTOR_U32_LANES) {
        RegTensor<int32_t> positions;
        Arange(positions, static_cast<int32_t>(base));
        auto& position = reinterpret_cast<RegTensor<uint32_t>&>(positions);
        MaskReg valid, first, hasPrevious;
        Compare<uint32_t, AscendC::CMPMODE::LT>(valid, position, limit, all);
        Compare<uint32_t, AscendC::CMPMODE::EQ>(first, position, zero, all);
        Compare<uint32_t, AscendC::CMPMODE::GT>(hasPrevious, position, zero, all);
        And(hasPrevious, hasPrevious, valid, all);
        RegTensor<uint32_t> offset, previousOffset, current, previous;
        Select(offset, position, zero, valid);
        Sub(previousOffset, position, one, all);
        Select(previousOffset, previousOffset, zero, hasPrevious);
        ShiftLefts(offset, offset, static_cast<int16_t>(1), all);
        ShiftLefts(previousOffset, previousOffset, static_cast<int16_t>(1), all);
        Gather(current, pairs, offset, all);
        Gather(previous, pairs, previousOffset, all);
        Select(previous, sentinel, previous, first);
        MaskReg keep;
        Compare<uint32_t, AscendC::CMPMODE::NE>(keep, current, previous, all);
        And(keep, keep, valid, all);
        RegTensor<uint32_t> compact;
        Squeeze<uint32_t, GatherMaskMode::STORE_REG>(compact, position, keep);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(heads, compact, cursor);
    }
    StoreUnAlignPost(heads, cursor);
}

// Only overflow needs a protection bitmap. The empty list and hits are
// disjoint by construction. Mark both before taking arbitrary other slots.
__simt_callee__ inline bool Spill(__ubuf__ int* dst, __ubuf__ int* bits, __ubuf__ int* sums, __gm__ const int* top,
                                  int q, int capacity, int empty, int count)
{
    const int tid = threadIdx.x;

    const int words = (capacity + WARP - 1) / WARP;
    for (int i = tid; i < words; i += LANES) bits[i] = 0;
    asc_syncthreads();
    for (int i = tid; i < empty; i += LANES) Mark(bits, dst[i]);
    for (int i = tid; i < TOPK * q; i += LANES) {
        const int slot = L2Load(top + i);
        if (slot >= 0 && slot < capacity) Mark(bits, slot);
    }
    asc_syncthreads();
    // Mask the unused tail of a partially occupied physical slot row.
    int got = empty;
    for (int base = 0; base < words && got < count; base += LANES) {
        const int k = base + tid;
        uint32_t freeBits = k < words ? ~uint32_t(bits[k]) : 0;
        if (k == words - 1 && capacity % WARP) freeBits &= (1U << (capacity % WARP)) - 1U;
        int total = 0;
        int j = got + Prefix(__popc(freeBits), sums, total);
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
__simt_vf__ __launch_bounds__(LANES) inline void DemandPlan(__ubuf__ int* work, __gm__ const int* meta,
                                                            __gm__ const int* freeSlots, __gm__ const int* top,
                                                            __gm__ int* copies, int q, int depth)
{
    const int tid = threadIdx.x;
    const int capacity = L2Load(meta + HOT_CAPACITY), empty = L2Load(meta + FREE_COUNT);
    const int total = work[STAGED_TOTAL];
    int route = 0;
    if (!total) {
        while (route + 1 < q && !work[ROUTE_LENGTHS + route]) ++route;
    }
    const int count = total > 0 ? work[NARROW_UNIQUE] : work[ROUTE_LENGTHS + route];
    bool ok = total >= 0 && count >= 0 && count <= CAP && count <= capacity && capacity <= depth && empty >= 0 &&
              empty <= capacity;
    if (ok) {
        auto dst = work + DEST;
        for (int i = tid; i < count && i < empty; i += LANES) dst[i] = L2Load(freeSlots + i);
        if (count > empty) ok = Spill(dst, work + PROTECTED, work + SUMS, top, q, capacity, empty, count);
        if (ok) {
            auto src = work;
            auto remap = work + STAGED_DST;
            auto pairs = work + NARROW_PAIRS;
            auto keys = reinterpret_cast<__ubuf__ float*>(pairs);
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
        work[PLAN_DMA_COPIES] = ok ? count : 0;
        L2Store(copies, ok ? count : -1);
    }
    asc_threadfence();
}
}  // namespace qlih::demand
