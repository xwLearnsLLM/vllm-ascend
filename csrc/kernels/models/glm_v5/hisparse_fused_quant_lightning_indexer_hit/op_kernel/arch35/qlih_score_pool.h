// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "qlih_sync.h"

namespace qlih::demand {
// A5's two-row query tiles place the two eviction keys on different AIVs.
// After TopK the entire arena is available for two pairs of 8 KiB rows.
constexpr uint32_t POOL_TILE_TOKENS = 32U * VECTOR_U16_LANES;
constexpr uint32_t POOL_PAIR_ELEMENTS = 2U * POOL_TILE_TOKENS;
static_assert(2U * POOL_PAIR_ELEMENTS * sizeof(uint16_t) <= UB_BYTES);
static_assert(VECTOR_U16_LANES * sizeof(uint16_t) % ALIGNMENT_BYTES == 0U);

__simd_vf__ inline void PoolScoreBlock(__ubuf__ uint16_t* pair, uint32_t count)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    const uint16_t loops = static_cast<uint16_t>(count / VECTOR_U16_LANES);
    for (uint16_t i = 0; i < loops; ++i) {
        const uint32_t offset = i * VECTOR_U16_LANES;
        RegTensor<uint16_t> first, second, maximum;
        MaskReg greater;
        LoadAlign<uint16_t>(first, pair + offset);
        LoadAlign<uint16_t>(second, pair + count + offset);
        Compare<uint16_t, AscendC::CMPMODE::GT>(greater, second, first, all);
        Select(maximum, second, first, greater);
        StoreAlign<uint16_t>(pair + offset, maximum, all);
    }
}

__aicore__ inline void LoadScorePair(const AscendC::LocalTensor<uint16_t>& pair,
                                     const AscendC::GlobalTensor<uint16_t>& scores, uint32_t start, uint32_t count,
                                     uint32_t pitch, event_t ready)
{
    // GM row gaps are bytes. The two whole-vector spans are adjacent in UB.
    const AscendC::DataCopyExtParams copy{2U, static_cast<uint32_t>(count * sizeof(uint16_t)),
                                          static_cast<uint32_t>((pitch - count) * sizeof(uint16_t)), 0U, 0U};
    const AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0U, 0U, 0U};
    AscendC::DataCopyPad(pair, scores[start], copy, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready);
}

__aicore__ inline void PoolScorePrefix(const AscendC::LocalTensor<uint8_t>& arena,
                                       const AscendC::GlobalTensor<uint16_t>& scores,
                                       AscendC::GlobalTensor<uint16_t> output, uint32_t pitch, uint32_t vectors,
                                       uint32_t part, uint32_t parts)
{
    // Keep each AIV's DMA contiguous and never split a vector across writers.
    const uint32_t begin = (vectors * part / parts) * VECTOR_U16_LANES;
    const uint32_t end = (vectors * (part + 1U) / parts) * VECTOR_U16_LANES;
    if (begin == end) return;
    auto buffer = arena.ReinterpretCast<uint16_t>();
    uint32_t count = end - begin < POOL_TILE_TOKENS ? end - begin : POOL_TILE_TOKENS;
    // Score and TopK events have been drained at the phase boundary.
    LoadScorePair(buffer, scores, begin, count, pitch, EVENT_ID0);
    for (uint32_t start = begin, slot = 0U; start < end; start += POOL_TILE_TOKENS, slot ^= 1U) {
        const event_t current = slot ? EVENT_ID1 : EVENT_ID0;
        const event_t future = slot ? EVENT_ID0 : EVENT_ID1;
        const uint32_t next = start + count;
        const uint32_t nextCount = end - next < POOL_TILE_TOKENS ? end - next : POOL_TILE_TOKENS;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(current);
        if (nextCount) {
            // The next slot is free initially, then owned by its last store.
            if (start != begin) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(future);
            LoadScorePair(buffer[(slot ^ 1U) * POOL_PAIR_ELEMENTS], scores, next, nextCount, pitch, future);
        }
        auto pair = buffer[slot * POOL_PAIR_ELEMENTS];
        PoolScoreBlock((__ubuf__ uint16_t*)pair.GetPhyAddr(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(current);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(current);
        AscendC::DataCopy(output[start], pair, count);
        if (next + nextCount < end) AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(current);
        count = nextCount;
    }
    // The next request or slot allocation may immediately reuse this arena.
    GlobalWritePipeBarrier();
}
}  // namespace qlih::demand
