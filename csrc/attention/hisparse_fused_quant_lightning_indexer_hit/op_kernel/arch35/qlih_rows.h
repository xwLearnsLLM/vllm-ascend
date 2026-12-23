#pragma once
#include "qlih_parallel.h"

namespace qlih {
constexpr int ROW_TOTAL = TOPK + 2 * (TOPK / WARP) + WARPS + 1;
constexpr int KEY_START = 2304;
constexpr int PAGE_TABLE = KEY_START + 4 * TOPK;
constexpr int PAGE_LIMIT = TOPK;
constexpr int RESIDENT_ONLY = 2;
// The page table is dead after the first classification pass. Reuse it
// for contiguous source and destination output rows, separate from SortAll.
constexpr int ROW_SRC = PAGE_TABLE;
constexpr int ROW_DST = ROW_SRC + TOPK;
static_assert(ROW_TOTAL < KEY_START);

// Reuse the staged page table. Only a complete scan may bypass classification.
__simt_vf__ __launch_bounds__(LANES) inline void CheckResident(
    __ubuf__ int *work, __gm__ int *count, __gm__ int *status, int pages, int nullBlock)
{
    const int tid = threadIdx.x;
    if (!tid) work[ROW_TOTAL] = 0;
    asc_syncthreads();
    bool offloaded = false;
    for (int i = tid; i < pages; i += LANES) offloaded |= work[PAGE_TABLE + i] == nullBlock;
    const uint32_t found = asc_ballot(static_cast<int>(offloaded));
    if (found && tid % WARP == 0) asc_atomic_or(work + ROW_TOTAL, 1);
    asc_syncthreads();
    if (!tid && !work[ROW_TOTAL]) {
        L2Store(count, 0);
        L2Store(status, RESIDENT_ONLY);
        asc_threadfence();
    }
}

// A request's layout is immutable while this kernel runs. Cache the
// boundary of a verified offloaded prefix across routes on the same AIV.
// Any later offloaded run makes the layout mixed and requires page lookup.
__simt_vf__ __launch_bounds__(LANES) inline void CheckWideLayout(
    __ubuf__ int *work, int pages, int nullBlock)
{
    const int tid = threadIdx.x;
    if (!tid) {
        work[ROW_TOTAL] = pages;
        work[ROW_TOTAL + 1] = 0;
    }
    asc_syncthreads();
    int firstResident = pages;
    bool mixed = false;
    for (int i = tid; i < pages; i += LANES) {
        const bool offloaded = work[PAGE_TABLE + i] == nullBlock;
        const bool previousOffloaded = i && work[PAGE_TABLE + i - 1] == nullBlock;
        if (!offloaded && (!i || previousOffloaded) && i < firstResident) firstResident = i;
        if (offloaded && i && !previousOffloaded) mixed = true;
    }
    if (firstResident < pages) {
        asc_atomic_min(reinterpret_cast<__ubuf__ uint32_t *>(work + ROW_TOTAL),
            static_cast<uint32_t>(firstResident));
    }
    if (mixed) asc_atomic_or(work + ROW_TOTAL + 1, 1);
    asc_syncthreads();
    if (!tid && work[ROW_TOTAL + 1]) work[ROW_TOTAL] = -1;
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void PublishResidentStatus(
    __gm__ int *count, __gm__ int *status)
{
    if (!threadIdx.x) {
        L2Store(count, 0);
        L2Store(status, RESIDENT_ONLY);
        asc_threadfence();
    }
}

// Final TopK is still in UB. Keep retrieval order for every non-miss,
// including the -1 padding. A resident entry never consults the hot map.
__simt_vf__ __launch_bounds__(LANES) inline void Classify(
    __ubuf__ int *work, __ubuf__ const int *ids,
    __gm__ const int *resident, __gm__ const int *pool,
    __gm__ int *missCount,
    int kvBlock, int nullBlock, int first, int pages, int words, int prefixLimit)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + TOPK);
    auto offsets = work + TOPK + TOPK / WARP;
    auto keys = reinterpret_cast<__ubuf__ float *>(work + KEY_START);
    // A route has unique ids and the source-to-slot map is injective.
    // The byte flags are private to this route and die before key sorting.
    static_assert(PLAN == 4 * TOPK * sizeof(float));
    auto seen = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    for (int i = tid; i < words * 8; i += LANES) work[KEY_START + i] = 0;
    if (!tid) work[ROW_TOTAL + 1] = 0;
    asc_syncthreads();
    for (int i = tid; i < TOPK; i += LANES) {
        const int id = ids[i];
        int slot = -1;
        const int page = kvBlock == 128 ? id >> 7 : id / kvBlock;
        if (words == 0) {
            // PreparePlan already folded resident, miss and hot into one lookup.
            if (id >= 0) {
                slot = L2Load(reinterpret_cast<__gm__ const int16_t *>(pool) + id);
                if (slot == -2) slot = EMPTY;
            }
        } else if (id >= 0 && (prefixLimit >= 0 ? id < prefixLimit :
            (pages <= PAGE_LIMIT ? work[PAGE_TABLE + page] : L2Load(resident + page)) == nullBlock)) {
            slot = first ? EMPTY : L2Load(pool + id);
            // -1 is reserved for resident and padding. Do not allow a bad
            // forward entry to masquerade as resident in the plan validator.
            if (slot == -1) slot = -2;
            if (slot >= 0 && slot < words * 32) seen[slot] = 1;
            else if (slot != EMPTY) asc_atomic_or(work + ROW_TOTAL + 1, 1);
        }
        work[i] = slot;
        uint32_t mask = asc_ballot(int(slot == EMPTY));
        if (!(tid & 31)) masks[i / WARP] = mask;
    }
    asc_syncthreads();
    static_assert(BIT_WORDS <= 2 * LANES);
    uint32_t firstWord = 0, secondWord = 0;
    for (int i = tid; i < words; i += LANES) {
        uint32_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            // Four little-endian bytes, each 0 or 1, become four bits.
            uint32_t bytes = work[KEY_START + i * 8 + j];
            mask |= ((bytes * 0x01020408U) >> 24) << (4 * j);
        }
        if (i < LANES) firstWord = mask;
        else secondWord = mask;
    }
    int n = ScanMasks(masks, offsets, TOPK / WARP, offsets + TOPK / WARP);
    if (!tid) {
        work[ROW_TOTAL] = n;
        L2Store(missCount, n);
    }
    int bucket = n <= 512 ? ((n + 127) & ~127) : (n <= 1024 ? 1024 : TOPK);
    auto payload = work + KEY_START + bucket;
    auto src = work + ROW_SRC;
    auto dst = work + ROW_DST;
    for (int i = tid; i < TOPK; i += LANES) {
        int rank = MaskRank(masks, offsets, i);
        if (work[i] == EMPTY) {
            // Negative keys sort in ascending source order. All ids fit
            // exactly in float, no score or route bits share this word.
            keys[rank] = -static_cast<float>(ids[i] + 1);
            payload[rank] = ids[i];
            dst[rank] = -1;
        } else {
            int out = n + i - rank;
            src[out] = ids[i];
            dst[out] = work[i];
        }
    }
    // Sort32 carries the source ID as payload. Padding can never win.
    for (int i = n + tid; i < bucket; i += LANES) {
        keys[i] = -1.0e30F;
        payload[i] = 0;
    }
    // All per-token slot entries are dead after compaction. Reuse the
    // front of the scratch for the contiguous protection row and error word.
    asc_syncthreads();
    if (tid < words) work[tid] = static_cast<int>(firstWord);
    if (tid + LANES < words) work[tid + LANES] = static_cast<int>(secondWord);
    if (!tid) work[words] = work[ROW_TOTAL + 1];
    asc_threadfence();
}

// SortAll returns interleaved (key, source ID) pairs. Deinterleave the
// payloads in SIMD and leave the already-staged hit suffix untouched.
__simd_vf__ inline void EmitMisses(__ubuf__ uint32_t *pairs, __ubuf__ uint32_t *src, uint32_t n)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> limit;
    Duplicate(limit, n);
    for (uint32_t base = 0; base < n; base += VECTOR_U32_LANES) {
        RegTensor<uint32_t> left, right, keys, payload;
        LoadAlign<uint32_t>(left, pairs + 2 * base);
        LoadAlign<uint32_t>(right, pairs + 2 * base + VECTOR_U32_LANES);
        DeInterleave(keys, payload, left, right);
        RegTensor<int32_t> positions;
        Arange(positions, static_cast<int32_t>(base));
        MaskReg valid;
        Compare<uint32_t, AscendC::CMPMODE::LT>(valid,
            reinterpret_cast<RegTensor<uint32_t> &>(positions), limit, all);
        StoreAlign<uint32_t>(src + base, payload, valid);
    }
}
} // namespace qlih
