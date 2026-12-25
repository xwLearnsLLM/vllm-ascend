#pragma once
#include "qlih_parallel.h"

namespace qlih_v1 {
// Bound regular readers per request. The optional early pass has its
// own smaller reader group and completes before the regular pass.
constexpr uint32_t HOT_PREFETCH_MAX_AIVS = 8U;
constexpr uint32_t HOT_PREFETCH_SLOTS_PER_READER = 2048U;
constexpr int HOT_LIMIT = 16384;
constexpr int MASK_START = HOT_LIMIT;
constexpr int HOT_START = 24576;
static_assert(HOT_LIMIT / WARP <= LANES);
static_assert(HOT_LIMIT >= SMALL_ROUTES * TOPK);
static_assert(MASK_START + MAX_ROUTES * ((BIT_WORDS + 8) & ~7) <= PLAN);
static_assert(MASK_START + SMALL_ROUTES * ((BIT_WORDS + 8) & ~7) <= HOT_START);
static_assert((PLAN - HOT_START) * sizeof(int) == HOT_LIMIT * sizeof(uint16_t));

// For four AICs per request there are three free AIVs during merge.
// Each processes two groups of slots. The regular pass starts at
// EARLY_WORDS, with the original pitch for all four protection masks.
constexpr int EARLY_PARTS = 2 * 4 - SMALL_ROUTES - 1;
constexpr int EARLY_WORDS = 2 * EARLY_PARTS * LANES / WARP;

template<int Q>
__simt_callee__ inline uint16_t SlotScore(
    __gm__ const uint16_t *scores, int stride, int src, int length)
{
    static_assert(Q >= 1 && Q <= SMALL_ROUTES);
    // The last route always sees this source. Earlier routes may not see
    // the causal tail. The minimum is identical to FindEvict's full-score path.
    uint16_t m = L2Load(scores + (Q - 1) * stride + src);
    if constexpr (Q >= 2) {
        if (src <= length - Q) {
            uint16_t v = L2Load(scores + src);
            m = m < v ? m : v;
        }
    }
    if constexpr (Q >= 3) {
        if (src <= length - Q + 1) {
            uint16_t v = L2Load(scores + stride + src);
            m = m < v ? m : v;
        }
    }
    if constexpr (Q == 4) {
        if (src <= length - Q + 2) {
            uint16_t v = L2Load(scores + 2 * stride + src);
            m = m < v ? m : v;
        }
    }
    return m;
}

template<int Q>
__simt_callee__ inline uint32_t HitWord(__gm__ const int *masks, int pitch, int word)
{
    uint32_t mask = L2Load(masks + word);
    if constexpr (Q >= 2) mask |= L2Load(masks + word + pitch);
    if constexpr (Q >= 3) mask |= L2Load(masks + word + 2 * pitch);
    if constexpr (Q == 4) mask |= L2Load(masks + word + 3 * pitch);
    return mask;
}

// Score stores have all completed at the first SyncAll. Speculate on
// a bounded prefix of the old slots; FE consumes only those still unprotected.
template<int Q>
__simt_vf__ __launch_bounds__(LANES) inline void EarlyScore(
    __gm__ const int *reverse, __gm__ const uint16_t *scores, __gm__ uint16_t *packed,
    int slots, int stride, int length, int part, int parts)
{
    for (int i = part * LANES + threadIdx.x; i < slots; i += parts * LANES) {
        const int src = L2Load(reverse + i);
        if (src < 0 || src >= length) continue;
        L2Store(packed + i, SlotScore<Q>(scores, stride, src, length));
    }
    asc_threadfence();
}

#ifndef QLIH_HOST_TEST
// One AIV owns all eligible slots for a request. Pull bounded tiles of
// the active score rows with MTE2 and gather locally. No cross-AIV
// scratch or change to the shared full-score representation is needed.
constexpr uint32_t DMA_MAX_SLOTS = 12U * 1024U;
constexpr uint32_t DMA_MULTI_READER_SOURCE_PER_SLOT = 4U;
constexpr uint32_t DMA_MAX_SOURCE_PER_HOT_SLOT = 6U;
constexpr uint32_t DMA_SCORE_TILE = 18U * 1024U;
constexpr uint32_t DMA_RESULT = DMA_MAX_SLOTS * 2U;
constexpr uint32_t DMA_SCORES = DMA_RESULT + DMA_MAX_SLOTS;
static_assert((DMA_SCORES + 4U * DMA_SCORE_TILE) * sizeof(uint16_t) <= UB_BYTES);

// Full-row DMA is worthwhile only for dense score access. Remove current
// hits from the local reverse map once, so the SIMD gathers ignore them.
template<int Q>
__simt_vf__ __launch_bounds__(LANES) inline void MaskTiledReverse(
    __ubuf__ int *reverse, __gm__ const int *masks, int words)
{
    const int pitch = (words + 8) & ~7;
    for (int word = threadIdx.x; word < words; word += LANES) {
        uint32_t hits = HitWord<Q>(masks, pitch, word);
        while (hits) {
            const uint32_t bit = hits & (0U - hits);
            reverse[word * WARP + __popc(bit - 1U)] = -1;
            hits &= hits - 1U;
        }
    }
}

template<int Q>
__simd_vf__ inline void GatherScoreTile(
    __ubuf__ uint32_t *reverse, __ubuf__ uint16_t *scores, __ubuf__ uint16_t *packed,
    uint32_t slots, uint32_t first, uint16_t n, uint16_t n0, uint16_t n1, uint16_t n2)
{
    using namespace AscendC::MicroAPI;
    auto all32 = CreateMask<uint32_t, MaskPattern::ALL>();
    auto all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint32_t> origin;
    Duplicate(origin, first);
    RegTensor<uint16_t> zero, maximum;
    Duplicate(zero, static_cast<uint16_t>(0U));
    Duplicate(maximum, static_cast<uint16_t>(65535U));
    for (uint16_t k = 0; k < slots / VECTOR_U16_LANES; ++k) {
        RegTensor<uint32_t> left, right;
        LoadAlign<uint32_t>(left, reverse + k * VECTOR_U16_LANES);
        LoadAlign<uint32_t>(right, reverse + k * VECTOR_U16_LANES + VECTOR_U32_LANES);
        Sub(left, left, origin, all32);
        Sub(right, right, origin, all32);
        // Split only *after* 32-bit subtraction. Negative entries and
        // sources in another 64K window must never alias this tile.
        RegTensor<uint16_t> low, high, index;
        DeInterleave(low, high, reinterpret_cast<RegTensor<uint16_t> &>(left),
            reinterpret_cast<RegTensor<uint16_t> &>(right));
        MaskReg same, valid;
        Compare<uint16_t, AscendC::CMPMODE::EQ>(same, high, zero, all16);
        Compares<uint16_t, AscendC::CMPMODE::LT>(valid, low, n, same);
        Select(index, low, zero, valid);
        RegTensor<uint16_t> result, value;
        Gather(result, scores + (Q - 1) * DMA_SCORE_TILE, index, valid);
        if constexpr (Q >= 2) {
            MaskReg m0;
            Compares<uint16_t, AscendC::CMPMODE::LT>(m0, index, n0, valid);
            Gather(value, scores, index, m0);
            Select(value, value, maximum, m0);
            Min(result, result, value, all16);
        }
        if constexpr (Q >= 3) {
            MaskReg m1;
            Compares<uint16_t, AscendC::CMPMODE::LT>(m1, index, n1, valid);
            Gather(value, scores + DMA_SCORE_TILE, index, m1);
            Select(value, value, maximum, m1);
            Min(result, result, value, all16);
        }
        if constexpr (Q == 4) {
            MaskReg m2;
            Compares<uint16_t, AscendC::CMPMODE::LT>(m2, index, n2, valid);
            Gather(value, scores + 2 * DMA_SCORE_TILE, index, m2);
            Select(value, value, maximum, m2);
            Min(result, result, value, all16);
        }
        StoreAlign<uint16_t>(packed + k * VECTOR_U16_LANES, result, valid);
    }
}

#endif

// For sparse score access, DMA the contiguous reverse and result slices.
// Only the actual score gathers are random GM reads.
template<int Q>
__simt_vf__ __launch_bounds__(LANES) inline void StageScore(
    __ubuf__ int *scratch, __ubuf__ const int *reverse, __gm__ const uint16_t *scores, __ubuf__ uint16_t *packed,
    __gm__ const int *masks, int words, int stride, int length, int begin, int count)
{
    const int pitch = (words + 8) & ~7;
    const int tid = threadIdx.x;
    for (int i = tid; i < count; i += LANES) {
        scratch[i] = static_cast<int>(HitWord<Q>(masks, pitch, begin + i));
    }
    asc_syncthreads();
    for (int i = tid; i < count * WARP; i += LANES) {
        uint32_t hits = static_cast<uint32_t>(scratch[i / WARP]);
        const int src = reverse[i];
        packed[i] = (hits & (1U << (i & (WARP - 1)))) || src < 0 || src >= length
            ? static_cast<uint16_t>(65535) : SlotScore<Q>(scores, stride, src, length);
    }
}
} // namespace qlih_v1
