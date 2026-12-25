/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ported from ops-transformer attention/mixed_quant_sparse_flash_mla @ 42eb0f387.

/*!
 * \file mixed_quant_sparse_flash_mla_tiling.cpp
 * \brief Standalone arch22 host tiling for FiMixedQuantSparseFlashMla (GLM V5 signed INT8 656B PA_BSND).
 */

#include <algorithm>
#include <cstdint>
#include <exe_graph/runtime/tiling_context.h>
#include <register/op_impl_registry.h>
#include <tiling/platform/platform_ascendc.h>
#include "../fi_host_checks.h"
#include "../../op_kernel/arch22/mixed_quant_sparse_flash_mla_tiling_data_arch22.h"

namespace optiling {
namespace {
constexpr size_t IN_QUERY = 0U;
constexpr size_t IN_ORI_KV = 1U;
constexpr size_t IN_CMP_KV = 2U;
constexpr size_t IN_ORI_TABLE = 3U;
constexpr size_t IN_CMP_TABLE = 4U;
constexpr size_t IN_CMP_INDICES = 5U;
constexpr size_t IN_ORI_LENGTHS = 6U;
constexpr size_t IN_CMP_LENGTHS = 7U;
constexpr size_t IN_CU_SEQLENS_Q = 8U;

constexpr size_t ATTR_RETURN_LSE = 0U;
constexpr size_t ATTR_SOFTMAX_SCALE = 1U;

constexpr int32_t BATCH_CONSISTENCY_LEVEL = 3;

// One MIX block binds one cube to `vectorsPerBlock` vector lanes; the launch is
// limited by whichever runs out first. Works unchanged on 20-core A2 and 24-core A3.
inline uint32_t GetSelfScheduledMixBlocks(uint32_t cubes, uint32_t vectors, uint32_t vectorsPerBlock)
{
    const uint32_t vectorBlocks = vectors < vectorsPerBlock ? vectors : vectors / vectorsPerBlock;
    return cubes < vectorBlocks ? cubes : vectorBlocks;
}

inline uint32_t Align1K(uint32_t value)
{
    return (value + 1023U) & ~1023U;
}

inline uint32_t MaxTokForSplit(uint32_t s, uint32_t topk)
{
    const uint32_t oriBias = (topk >= 512U) ? 128U : 0U;
    const uint32_t effTotal = topk + oriBias;
    const uint32_t align = (topk >= 1024U) ? 256U : 64U;
    uint32_t prev = 0U;
    uint32_t worst = 0U;
    for (uint32_t k = 0U; k < s; ++k) {
        uint32_t end = topk;
        if (k + 1U < s) {
            const uint32_t pos = ((k + 1U) * effTotal + s / 2U) / s;
            const uint32_t raw = (pos > oriBias) ? (pos - oriBias) : 0U;
            end = ((raw + align / 2U) / align) * align;
            if (end > topk) {
                end = topk;
            }
            if (end < prev) {
                end = prev;
            }
        }
        const uint32_t tok = (end - prev) + (k == 0U ? oriBias : 0U);
        if (tok > worst) {
            worst = tok;
        }
        prev = end;
    }
    return worst;
}
}  // namespace

ge::graphStatus TilingFiMixedQuantSparseFlashMla(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("FiMixedQuantSparseFlashMla", "TilingContext is nullptr\n"),
                return ge::GRAPH_FAILED);

    const gert::StorageShape* qStorage = context->GetInputShape(IN_QUERY);
    const gert::StorageShape* oriKvStorage = context->GetInputShape(IN_ORI_KV);
    const gert::StorageShape* cmpKvStorage = context->GetInputShape(IN_CMP_KV);
    const gert::StorageShape* oriTableStorage = context->GetInputShape(IN_ORI_TABLE);
    const gert::StorageShape* cmpTableStorage = context->GetInputShape(IN_CMP_TABLE);
    const gert::StorageShape* cmpIdxStorage = context->GetInputShape(IN_CMP_INDICES);
    const gert::StorageShape* oriLenStorage = context->GetInputShape(IN_ORI_LENGTHS);
    const gert::StorageShape* cmpLenStorage = context->GetInputShape(IN_CMP_LENGTHS);
    const gert::StorageShape* cuQStorage = context->GetInputShape(IN_CU_SEQLENS_Q);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, qStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriKvStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpKvStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriTableStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpTableStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpIdxStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriLenStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpLenStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuQStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const gert::Shape& qShape = qStorage->GetStorageShape();
    const gert::Shape& oriKvShape = oriKvStorage->GetStorageShape();
    const gert::Shape& cmpKvShape = cmpKvStorage->GetStorageShape();
    const gert::Shape& oriTableShape = oriTableStorage->GetStorageShape();
    const gert::Shape& cmpTableShape = cmpTableStorage->GetStorageShape();
    const gert::Shape& cmpIdxShape = cmpIdxStorage->GetStorageShape();
    const gert::Shape& oriLenShape = oriLenStorage->GetStorageShape();
    const gert::Shape& cmpLenShape = cmpLenStorage->GetStorageShape();
    const gert::Shape& cuQShape = cuQStorage->GetStorageShape();

    const gert::CompileTimeTensorDesc* qDesc = context->GetInputDesc(IN_QUERY);
    const gert::CompileTimeTensorDesc* oriKvDesc = context->GetInputDesc(IN_ORI_KV);
    const gert::CompileTimeTensorDesc* cmpKvDesc = context->GetInputDesc(IN_CMP_KV);
    OP_CHECK_NULL_WITH_CONTEXT(context, qDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriKvDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpKvDesc);

    OP_CHECK_IF(qDesc->GetDataType() != ge::DT_BF16 || oriKvDesc->GetDataType() != ge::DT_INT8 ||
                    cmpKvDesc->GetDataType() != ge::DT_INT8,
                OP_LOGE("FiMixedQuantSparseFlashMla", "Requires BF16 query and signed INT8 ori_kv/cmp_kv\n"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(qShape.GetDimNum() != 3U || qShape.GetDim(0) <= 0 || qShape.GetDim(2) != 576,
                OP_LOGE("FiMixedQuantSparseFlashMla", "query must be [T, N1, 576] with T > 0\n"),
                return ge::GRAPH_FAILED);
    const uint32_t numHeadsQ = static_cast<uint32_t>(qShape.GetDim(1));
    OP_CHECK_IF(numHeadsQ != 4U && numHeadsQ != 8U && numHeadsQ != 16U && numHeadsQ != 64U,
                OP_LOGE("FiMixedQuantSparseFlashMla", "Requires N1 in {4, 8, 16, 64}, got %u\n", numHeadsQ),
                return ge::GRAPH_FAILED);

    constexpr int64_t EXPECTED_KV_DIM = 656;
    constexpr int64_t EXPECTED_BLOCK_SIZE = 128;
    OP_CHECK_IF(
        oriKvShape.GetDimNum() != 4U || oriKvShape.GetDim(0) <= 0 || oriKvShape.GetDim(1) != EXPECTED_BLOCK_SIZE ||
            oriKvShape.GetDim(2) != 1 || oriKvShape.GetDim(3) != EXPECTED_KV_DIM || cmpKvShape.GetDimNum() != 4U ||
            cmpKvShape.GetDim(0) <= 0 || cmpKvShape.GetDim(1) != EXPECTED_BLOCK_SIZE || cmpKvShape.GetDim(2) != 1 ||
            cmpKvShape.GetDim(3) != EXPECTED_KV_DIM,
        OP_LOGE("FiMixedQuantSparseFlashMla", "ori_kv and cmp_kv must be [P, 128, 1, 656]\n"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(oriTableShape.GetDimNum() != 2U || cmpTableShape.GetDimNum() != 2U || oriTableShape.GetDim(0) <= 0 ||
                    oriTableShape.GetDim(0) != cmpTableShape.GetDim(0) || oriTableShape.GetDim(1) <= 0 ||
                    cmpTableShape.GetDim(1) <= 0,
                OP_LOGE("FiMixedQuantSparseFlashMla", "Invalid ori_block_table or cmp_block_table shape\n"),
                return ge::GRAPH_FAILED);
    const int64_t batchSize = oriTableShape.GetDim(0);
    OP_CHECK_IF(oriLenShape.GetDimNum() != 1U || oriLenShape.GetDim(0) != batchSize || cmpLenShape.GetDimNum() != 1U ||
                    cmpLenShape.GetDim(0) != batchSize || cuQShape.GetDimNum() != 1U ||
                    cuQShape.GetDim(0) != batchSize + 1,
                OP_LOGE("FiMixedQuantSparseFlashMla", "ori_lengths/cmp_lengths/cu_seqlens_q batch mismatch\n"),
                return ge::GRAPH_FAILED);

    const bool validIdx2d =
        (cmpIdxShape.GetDimNum() == 2U && cmpIdxShape.GetDim(0) == qShape.GetDim(0) && cmpIdxShape.GetDim(1) == 2048);
    const bool validIdx3d = (cmpIdxShape.GetDimNum() == 3U && cmpIdxShape.GetDim(0) == qShape.GetDim(0) &&
                             cmpIdxShape.GetDim(1) == 1 && cmpIdxShape.GetDim(2) == 2048);
    OP_CHECK_IF(!validIdx2d && !validIdx3d,
                OP_LOGE("FiMixedQuantSparseFlashMla", "cmp_sparse_indices must be [T, 2048] or [T, 1, 2048]\n"),
                return ge::GRAPH_FAILED);

    const bool* returnLsePtr = attrs->GetAttrPointer<bool>(ATTR_RETURN_LSE);
    const float* scalePtr = attrs->GetAttrPointer<float>(ATTR_SOFTMAX_SCALE);
    const bool returnSoftmaxLse = (returnLsePtr != nullptr) && (*returnLsePtr);
    const float softmaxScale = (scalePtr != nullptr) ? *scalePtr : (1.0f / 24.0f);
    const bool batchConsistency = (context->GetDeterministicLevel() == BATCH_CONSISTENCY_LEVEL);

    constexpr uint32_t VECTORS_PER_BLOCK = 2U;
    constexpr uint32_t KV_TILE_DECODE = 512U;
    constexpr uint32_t KV_TILE_PREDEQ = 512U;
    constexpr uint32_t KV_RING_ALLOC_DECODE = 4U;  // 3 CMP ring slots + 1 dedicated ORI circular reuse slot
    constexpr uint32_t KV_RING_ALLOC_PREDEQ = 3U;  // 3 CMP ring slots (ORI goes direct from Phase-1 workspace)
    constexpr uint32_t PRELOAD_NUM = 2U;
    constexpr uint32_t BF16_BYTES = 2U;
    constexpr uint32_t FP32_BYTES = 4U;
    constexpr uint32_t CMP_PLAN_BYTES = 16U * 1024U;

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t mixCores =
        GetSelfScheduledMixBlocks(platform.GetCoreNumAic(), platform.GetCoreNumAiv(), VECTORS_PER_BLOCK);
    OP_CHECK_IF(mixCores == 0U, OP_LOGE("FiMixedQuantSparseFlashMla", "Insufficient cores for one MIX block\n"),
                return ge::GRAPH_FAILED);

    auto* data = context->GetTilingData<MixedQuantSparseFlashMlaQm2TilingData>();
    auto* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(data == nullptr || workspaces == nullptr,
                OP_LOGE("FiMixedQuantSparseFlashMla", "Missing tiling or workspace buffer\n"), return ge::GRAPH_FAILED);

    const uint32_t oriTableWidth = static_cast<uint32_t>(oriTableShape.GetDim(1));
    const uint32_t cmpTableWidth = static_cast<uint32_t>(cmpTableShape.GetDim(1));
    const uint32_t s2Size = oriTableWidth * static_cast<uint32_t>(EXPECTED_BLOCK_SIZE);
    const uint32_t cmpS2Size = cmpTableWidth * static_cast<uint32_t>(EXPECTED_BLOCK_SIZE);

    *data = {};
    data->batchSize = static_cast<uint32_t>(batchSize);
    data->queryTokens = static_cast<uint64_t>(qShape.GetDim(0));
    data->oriPhysicalBlocks = static_cast<uint64_t>(oriKvShape.GetDim(0));
    data->cmpPhysicalBlocks = static_cast<uint64_t>(cmpKvShape.GetDim(0));
    data->qkHeadDim = 576U;
    data->ropeHeadDim = 64U;
    data->vHeadDim = 512U;
    data->kvBlockSize = static_cast<uint32_t>(EXPECTED_BLOCK_SIZE);
    data->oriTableWidth = oriTableWidth;
    data->cmpTableWidth = cmpTableWidth;
    data->cmpTopk = 2048U;
    data->cmpMaskMode = 3U;
    data->hasSeqUsedQ = 0U;
    data->returnSoftmaxLse = returnSoftmaxLse ? 1U : 0U;
    data->softmaxScale = softmaxScale;
    data->kvTile = KV_TILE_DECODE;
    data->batchConsistency = batchConsistency ? 1U : 0U;

    // Native small N1: N1 == 64 keeps mTile == 64; N1 in {4, 8, 16} runs mTile == 16.
    data->numHeadsQ = numHeadsQ;
    constexpr uint32_t SMALL_N_M_TILE = 16U;
    const bool mTile16 = (numHeadsQ <= SMALL_N_M_TILE);
    const bool smallN = (numHeadsQ < SMALL_N_M_TILE);
    data->needZeroSentinel = smallN ? 1U : 0U;
    data->zeroSentinelOffset = 0ULL;

    // Pre-dequant-once eligibility (high KV page reuse, workspace within cap).
    constexpr uint64_t PRE_DEQUANT_PAGE_BYTES = 128ULL * (512ULL + 64ULL) * 2ULL;  // 144 KiB
    constexpr uint64_t PRE_DEQUANT_WS_CAP_SMALL = 1024ULL << 20;
    constexpr uint64_t PRE_DEQUANT_WS_CAP_LARGE = 2560ULL << 20;
    data->enablePreDequant = 0U;
    data->preDequantPageTokens = 128U;
    data->preDequantBytes = 0ULL;
    data->preDequantOriNopeOffset = 0ULL;
    data->preDequantOriRopeOffset = 0ULL;
    data->preDequantCmpNopeOffset = 0ULL;
    data->preDequantCmpRopeOffset = 0ULL;
    {
        const uint64_t oriPages = data->oriPhysicalBlocks;
        const uint64_t cmpPages = data->cmpPhysicalBlocks;
        const uint64_t wsKv = (oriPages + cmpPages) * PRE_DEQUANT_PAGE_BYTES;
        const uint64_t cap = (data->queryTokens >= 2048ULL) ? PRE_DEQUANT_WS_CAP_LARGE : PRE_DEQUANT_WS_CAP_SMALL;
        const uint64_t maxOriS2 = static_cast<uint64_t>(s2Size);
        const uint64_t maxCmpS2 = static_cast<uint64_t>(cmpS2Size);
        const uint64_t cmpTopk = static_cast<uint64_t>(data->cmpTopk);
        const uint64_t effTokPerQ = (maxOriS2 < 128ULL ? maxOriS2 : 128ULL) + (maxCmpS2 < cmpTopk ? maxCmpS2 : cmpTopk);
        const uint64_t reuseDenom = (oriPages > 0ULL ? oriPages : 1ULL) * 128ULL;
        const double reuseRatio =
            static_cast<double>(data->queryTokens) * static_cast<double>(effTokPerQ) / static_cast<double>(reuseDenom);
        const double minRatio = (wsKv <= (96ULL << 20)) ? 4.0 : 6.0;
        if (data->queryTokens >= static_cast<uint64_t>(mixCores) && wsKv <= cap && reuseRatio >= minRatio) {
            data->enablePreDequant = 1U;
        }
    }

    // Small-B Decode Split-KV (Uniform for q <= mixCores, Tail-Wave for q <= 4 * mixCores).
    data->splitHeads = 1U;
    data->splitK = 1U;
    data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
    data->splitSlotBytes = 0U;
    data->splitKvOffset = 0ULL;
    data->splitRankSlice = 0U;
    uint32_t blockDim = mixCores;
    if (!batchConsistency && data->enablePreDequant == 0U && (data->cmpMaskMode == 0U || data->cmpMaskMode == 3U) &&
        data->queryTokens > 0ULL && data->cmpTopk >= 512U && s2Size >= 1024U && cmpS2Size >= 1024U) {
        const uint64_t q = data->queryTokens;
        const bool saturated = cmpS2Size < data->cmpTopk;
        const uint32_t effTopk = saturated ? cmpS2Size : data->cmpTopk;
        if (q <= mixCores) {
            uint32_t bestS = 1U;
            uint64_t bestScore = static_cast<uint64_t>(effTopk) + 128ULL;
            for (uint32_t s = 2U; s <= 5U; ++s) {
                const uint64_t waves = (q * s + mixCores - 1ULL) / mixCores;
                const uint64_t score = waves * static_cast<uint64_t>(MaxTokForSplit(s, effTopk));
                if (score * 100ULL < bestScore * 85ULL) {
                    bestScore = score;
                    bestS = s;
                }
            }
            if (bestS > 1U) {
                const uint32_t minSForOneTile = (effTopk + KV_TILE_DECODE - 1U) / KV_TILE_DECODE;
                if (bestS > minSForOneTile && minSForOneTile >= 2U) {
                    bestS = minSForOneTile;
                }
                data->splitK = bestS;
                data->splitRowBegin = 0U;
                blockDim = mixCores;
            }
        } else if (q <= 4ULL * mixCores) {
            const uint32_t rem = static_cast<uint32_t>(q % mixCores);
            if (rem > 0U && rem <= mixCores / 2U) {
                const uint32_t tailS = std::min<uint32_t>(5U, mixCores / rem);
                if (tailS >= 2U) {
                    data->splitK = tailS;
                    data->splitRowBegin = static_cast<uint32_t>(q - rem);
                    blockDim = mixCores;
                }
            }
        }
    }
    if (data->splitK > 1U && cmpS2Size < data->cmpTopk) {
        data->splitRankSlice = 1U;
    }
    if (!batchConsistency && data->enablePreDequant == 0U && data->splitK == 1U && numHeadsQ == 64U &&
        (data->cmpMaskMode == 0U || data->cmpMaskMode == 3U) && data->queryTokens > 0ULL &&
        data->queryTokens < 2ULL * mixCores) {
        const uint64_t baseWaves = (data->queryTokens + mixCores - 1ULL) / mixCores;
        uint32_t bestSplit = 1U;
        const uint32_t splits[2] = {2U, 4U};
        for (uint32_t i = 0U; i < 2U; ++i) {
            const uint32_t s = splits[i];
            if ((data->queryTokens * s + mixCores - 1ULL) / mixCores == baseWaves) {
                bestSplit = s;
            }
        }
        data->splitHeads = bestSplit;
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(mixCores, data->queryTokens * data->splitHeads));
    }
    if (data->enablePreDequant != 0U) {
        data->splitHeads = 1U;
        data->splitK = 1U;
        data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
        blockDim = mixCores;
    }
    if (numHeadsQ < 64U) {
        data->splitHeads = 1U;
    }
    data->mTile = mTile16 ? SMALL_N_M_TILE : (numHeadsQ / data->splitHeads);
    data->blockDim = blockDim;

    const bool preDequantL1 = (data->enablePreDequant != 0U);
    constexpr uint32_t KV_TILE_RANK_SLICE = 256U;
    const uint32_t kvTile =
        preDequantL1 ? KV_TILE_PREDEQ
                     : ((data->splitK > 1U && data->splitRankSlice != 0U) ? KV_TILE_RANK_SLICE : KV_TILE_DECODE);
    const uint32_t kvRingAlloc = preDequantL1 ? KV_RING_ALLOC_PREDEQ : KV_RING_ALLOC_DECODE;
    data->kvTile = kvTile;
    data->kvFp16 = 0U;
    data->qHalfOffset = 0ULL;

    auto& gm = data->workspace;
    const uint32_t kvSlotElems = kvTile * data->qkHeadDim;
    const uint32_t scoreSlotElems = data->mTile * kvTile;
    const uint32_t mm2SlotElems = data->mTile * data->vHeadDim;
    const bool ubAcc = mTile16 && (data->enablePreDequant == 0U);
    const uint32_t vec2SlotElems = (preDequantL1 || ubAcc) ? 0U : (data->mTile * data->vHeadDim);
    gm.kvSlotElems = kvSlotElems;
    gm.mm1SlotElems = scoreSlotElems;
    gm.vec1SlotElems = scoreSlotElems;
    gm.mm2SlotElems = mm2SlotElems;
    gm.vec2SlotElems = vec2SlotElems;
    gm.cmpPlanBytes = CMP_PLAN_BYTES;

    uint32_t cursor = 0U;
    gm.kvMergeOffset = cursor;
    cursor += Align1K(kvRingAlloc * kvSlotElems * BF16_BYTES);
    gm.mm1ResOffset = cursor;
    cursor += Align1K(PRELOAD_NUM * scoreSlotElems * FP32_BYTES);
    gm.vec1ResOffset = cursor;
    cursor += Align1K(PRELOAD_NUM * scoreSlotElems * BF16_BYTES);
    gm.mm2ResOffset = cursor;
    cursor += Align1K(PRELOAD_NUM * mm2SlotElems * FP32_BYTES);
    gm.vec2ResOffset = cursor;
    cursor += Align1K(PRELOAD_NUM * vec2SlotElems * FP32_BYTES);
    gm.cmpPlanOffset = cursor;
    cursor += Align1K(CMP_PLAN_BYTES);
    gm.coreBytes = cursor;

    uint64_t wsBytes = static_cast<uint64_t>(blockDim) * gm.coreBytes;
    if (data->enablePreDequant != 0U) {
        const uint64_t oriKvBytes = data->oriPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        const uint64_t cmpKvBytes = data->cmpPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        data->preDequantOriNopeOffset = wsBytes;
        wsBytes += oriKvBytes;
        data->preDequantCmpNopeOffset = wsBytes;
        wsBytes += cmpKvBytes;
        data->preDequantCmpRopeOffset = 0ULL;
    }
    if (data->enablePreDequant != 0U || data->needZeroSentinel != 0U) {
        data->zeroSentinelOffset = wsBytes;
        wsBytes += Align1K(16U * 576U * BF16_BYTES);
        data->preDequantOriRopeOffset = data->zeroSentinelOffset;
        if (data->enablePreDequant != 0U) {
            data->preDequantBytes = wsBytes - static_cast<uint64_t>(blockDim) * gm.coreBytes;
        }
    }
    if (data->splitK > 1U) {
        const uint32_t oBytes = 2U * data->mTile * 256U * FP32_BYTES;
        const uint32_t msBytes = 2U * data->mTile * FP32_BYTES;
        data->splitSlotBytes = Align1K(oBytes + msBytes);
        data->splitKvOffset = wsBytes;
        const uint64_t numSplitRows = data->queryTokens - data->splitRowBegin;
        wsBytes += numSplitRows * static_cast<uint64_t>(data->splitK) * data->splitSlotBytes;
    }
    workspaces[0] = platform.GetLibApiWorkSpaceSize() + static_cast<size_t>(wsBytes);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0ULL);
    context->SetScheduleMode((data->enablePreDequant != 0U || data->splitK > 1U) ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
