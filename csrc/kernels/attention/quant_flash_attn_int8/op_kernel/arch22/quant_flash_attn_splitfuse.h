/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QUANT_FLASH_ATTN_SPLITFUSE_H_
#define QUANT_FLASH_ATTN_SPLITFUSE_H_

#include <cstdint>

namespace optiling {
#if defined(__NPU_ARCH__)
#define QFA_SPLITFUSE_INLINE __aicore__ inline
#else
#define QFA_SPLITFUSE_INLINE inline
#endif
constexpr uint32_t QFA_SPLITFUSE_CONFIG = 12U;
constexpr uint32_t QFA_D128_GQA_CONFIG = 14U;
constexpr uint32_t QFA_D128_GQA_ROWS = 256U;
constexpr uint32_t QFA_D128_GQA_SLOTS = 2U;
constexpr uint32_t QFA_D128_GQA_PV_ROWS = 64U;
constexpr uint32_t QFA_D128_GQA_QD_CACHE = 288U;
constexpr uint32_t QFA_SPLITFUSE_QS = 128U;
constexpr uint32_t QFA_SPLITFUSE_ROWS = 128U;
constexpr uint32_t QFA_SPLITFUSE_SLOTS = 3U;
constexpr uint32_t QFA_SPLITFUSE_PRE = 2U;

QFA_SPLITFUSE_INLINE constexpr bool QfaUseSplitFuse(int64_t maxSeqQ, int64_t pageSize, uint64_t allocatedRows)
{
    return maxSeqQ >= 32 && pageSize <= 512 && allocatedRows <= UINT32_MAX - QFA_D128_GQA_ROWS;
}

QFA_SPLITFUSE_INLINE constexpr uint32_t QfaSplitFuseDivUp(uint32_t value, uint32_t base)
{
    return value / base + (value % base != 0U);
}

QFA_SPLITFUSE_INLINE constexpr uint32_t QfaSplitFuseQueryHeads(uint32_t length, uint32_t group)
{
    // FIA uses an even number of heads where possible and clips the final group.
    const uint32_t even = (QFA_SPLITFUSE_ROWS / length) & ~1U;
    const uint32_t limit = even > 0U ? even : 1U;
    return group < limit ? group : limit;
}

struct QfaSplitFuseWorkspace {
    uint32_t scoreOffset, pOffset, oOffset, vec2Offset, stride;
};

QFA_SPLITFUSE_INLINE constexpr uint32_t QfaSplitFuseL1Bytes(uint32_t headDim)
{
    return (headDim == 128U ? 336U : 320U) * 1024U;
}

QFA_SPLITFUSE_INLINE constexpr uint32_t QfaSplitFuseL0ABytes(uint32_t headDim)
{
    // D128 keeps Q resident in a third INT8 128x128 L0A slot.
    return (headDim == 128U ? 48U : 32U) * 1024U;
}

// Match physical tensor pitches, including the historical P alignment reservation.
QFA_SPLITFUSE_INLINE constexpr QfaSplitFuseWorkspace QfaMakeSplitFuseWorkspace(uint32_t dim,
                                                                               uint32_t rows = QFA_SPLITFUSE_ROWS,
                                                                               uint32_t slots = QFA_SPLITFUSE_SLOTS,
                                                                               bool storeVec2 = false)
{
    const uint32_t scoreBytes = rows * 512U * 4U * slots;
    const uint32_t oOffset = rows * 512U * 6U * slots;
    const uint32_t oBytes = rows * dim * 4U * slots;
    const uint32_t endO = oOffset + oBytes;
    return {0U, scoreBytes, oOffset, storeVec2 ? endO : 0U, endO + (storeVec2 ? oBytes : 0U)};
}

QFA_SPLITFUSE_INLINE constexpr uint64_t QfaSplitFuseUbBytes(uint32_t headDim, uint32_t scratch)
{
    // HpInit: Vec1=16, Vec2=8, 64 rows per AIV, three softmax state slots.
    // D256 uses the existing compact FP32 Vector layout and 16 KiB softmax scratch.
    const uint32_t dim = (headDim + 31U) & ~31U;
    const uint32_t rows = headDim <= 128U || headDim == 256U ? 16U : 8U;
    const uint32_t score = 2U * rows * 512U * 4U;
    return score + 2ULL * rows * 512U + 16ULL * dim * 4U + 64ULL * dim * 4U + 8ULL * dim * 2U + scratch +
           (512U + QFA_SPLITFUSE_ROWS) * 4U + 512U + (headDim == 256U ? 2048U : 4096U) + 4096U +
           (3U * QFA_SPLITFUSE_SLOTS + 2U) * 64U * 4U;
}

QFA_SPLITFUSE_INLINE constexpr uint64_t QfaD128GqaUbBytes(uint32_t scratch)
{
    constexpr uint32_t rows = QFA_D128_GQA_ROWS / 2U;
    // Score and P ping-pong, one current PV tile, one previous FP32 tile, scales and softmax state.
    return 2U * 16U * 512U * 5U + 2U * QFA_D128_GQA_PV_ROWS * 128U * 4U + 128U * 2U + scratch +
           (512U + QFA_D128_GQA_QD_CACHE) * 4U + 512U + 4096U + 4096U + 3U * QFA_D128_GQA_SLOTS * rows * 4U +
           2U * 16U * 4U;
}
}  // namespace optiling
#undef QFA_SPLITFUSE_INLINE
#endif
