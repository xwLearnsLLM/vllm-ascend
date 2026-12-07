/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_flash_attn_tiling_a8c8.h"
#include "../qfa_tiling_info.h"
#include "../host_checks.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch22/quant_flash_attn_a8_c8_kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"
#include "../../op_kernel/arch22/quant_flash_attn_tiling_data_int8.h"
#include "../../op_kernel/arch22/quant_flash_attn_metadata_paged.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>
#include "tiling/softmax/softmax_tiling.h"

// The decode host also includes the Host tiling data class. Declare only the
// shared seven-field key ABI here, without including the Kernel selector header.
ASCENDC_TPL_ARGS_DECL(FiQuantFlashAttnInt8,
                      ASCENDC_TPL_UINT_DECL(InOutLayoutType, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 255),
                      ASCENDC_TPL_UINT_DECL(Config, 10, ASCENDC_TPL_UI_RANGE, 1, 0, 1023),
                      ASCENDC_TPL_UINT_DECL(QuantMode, 5, ASCENDC_TPL_UI_RANGE, 1, 0, 31),
                      ASCENDC_TPL_BOOL_DECL(HasAttenMask, 0, 1),
                      ASCENDC_TPL_UINT_DECL(KvLayoutType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 3),
                      ASCENDC_TPL_BOOL_DECL(IsFd, 0, 1), ASCENDC_TPL_BOOL_DECL(HasVTail, 0, 1));

namespace optiling {
namespace quant_flash_attn {

namespace {

ge::graphStatus CheckPagedBlockSize(const gert::TilingContext* context, const QfaTilingInfo& qfaInfo,
                                    uint32_t& pageQCheck)
{
    // SplitFuse accepts 16-aligned pages up to 512. Retain FIA GQA's larger-page rules.
    const auto page = qfaInfo.blockSize;
    const auto dim = qfaInfo.qkHeadDim;
    const bool needsMultiQ = page > 512 && dim != 64 && dim != 128;
    OP_CHECK_IF(page < 16 || page > 1024 || page % 16 != 0 || (needsMultiQ && page % 128 != 0),
                OP_LOGE(context, "Unsupported FIA GQA block_size: %ld", static_cast<long>(page)),
                return ge::GRAPH_FAILED);
    pageQCheck = needsMultiQ ? QFA_PAGE_Q_GT1_ONLY : QFA_PAGE_ANY_Q;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckPagedMetadata(const gert::TilingContext* context, const QfaTilingInfo& qfaInfo)
{
    const auto& metadata = qfaInfo.opParamInfo.metadata;
    const auto* inputShape = context->GetInputShape(METADATA_INDEX);
    OP_CHECK_IF(inputShape == nullptr || metadata.desc == nullptr,
                OP_LOGE(context, "A2/A3 paged QFA requires metadata from QuantFlashAttnMetadata"),
                return ge::GRAPH_FAILED);
    constexpr int64_t metadataRows = 2;
    const auto& shape = inputShape->GetOriginShape();
    const auto& storageShape = inputShape->GetStorageShape();
    const int64_t rowWords = shape.GetDimNum() == 2U ? shape.GetDim(1) : 0;
    const auto* strides = context->GetInputStride(METADATA_INDEX);
    const bool nonContiguous =
        strides != nullptr && strides->GetDimNum() != 0U &&
        (strides->GetDimNum() != 2U || strides->GetStride(0) != rowWords || strides->GetStride(1) != 1);
    OP_CHECK_IF(metadata.desc->GetDataType() != ge::DT_INT32 || shape.GetDimNum() != 2U ||
                    shape.GetDim(0) != metadataRows || rowWords < optiling::QFA_PAGED_METADATA_WORDS ||
                    storageShape.GetShapeSize() / metadataRows < rowWords || nonContiguous,
                OP_LOGE(context, "A2/A3 paged metadata requires contiguous INT32 (2, S) with S >= %u",
                        optiling::QFA_PAGED_METADATA_WORDS),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateA8C8(const gert::TilingContext* context, const QfaTilingInfo& qfaInfo, uint32_t& pageQCheck)
{
    OP_CHECK_IF(qfaInfo.quantMode != QfaQuantMode::A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR,
                OP_LOGE(context, "A2/A3 QFA only supports A8C8 INT8 quantization"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.qLayout != QfaLayout::TND, OP_LOGE(context, "A3 QFA requires layout_q=TND"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.layoutQDescale != QfaLayout::NT, OP_LOGE(context, "A3 QFA requires layout_q_descale=NT"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.outLayout != QfaLayout::TND, OP_LOGE(context, "A3 QFA requires layout_out=TND"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.kvLayout != QfaLayout::PA_BBND && qfaInfo.kvLayout != QfaLayout::PA_BNBD &&
                    qfaInfo.kvLayout != QfaLayout::PA_NZ,
                OP_LOGE(context, "A3 QFA requires PA_BBND, PA_BNBD or PA_NZ cache layout"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.inputQType != ge::DT_INT8 || qfaInfo.inputKvType != ge::DT_INT8 ||
                    qfaInfo.opParamInfo.value.desc->GetDataType() != ge::DT_INT8,
                OP_LOGE(context, "A2/A3 QFA requires INT8 Q/K/V"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.outputType != ge::DT_BF16, OP_LOGE(context, "A2/A3 QFA requires BF16 output"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.qDescaleType != ge::DT_FLOAT || qfaInfo.kDescaleType != ge::DT_FLOAT ||
                    qfaInfo.vDescaleType != ge::DT_FLOAT,
                OP_LOGE(context, "A3 QFA requires FP32 descale tensors"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.qkHeadDim <= 0 || qfaInfo.qkHeadDim > 256,
                OP_LOGE(context, "A3 QFA head_dim must be in [1,256]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!qfaInfo.pageAttentionFlag || qfaInfo.maxBlockNumPerBatch <= 0,
                OP_LOGE(context, "A2/A3 QFA requires a non-empty block_table"), return ge::GRAPH_FAILED);
    if (CheckPagedBlockSize(context, qfaInfo, pageQCheck) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckPagedMetadata(context, qfaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(qfaInfo.maxSeqQ < -1, OP_LOGE(context, "A2/A3 paged QFA requires max_seqlen_q >= -1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.maxSeqKv < -1 || qfaInfo.maxSeqKv == 0,
                OP_LOGE(context, "A2/A3 paged metadata requires -1 or a positive max_seqlen_kv"),
                return ge::GRAPH_FAILED);
    const auto* usedKvShape = context->GetInputShape(SEQUSED_KV_INDEX);
    const auto* usedKvDesc = qfaInfo.opParamInfo.sequsedKv.desc;
    OP_CHECK_IF(usedKvShape == nullptr || usedKvDesc == nullptr || usedKvDesc->GetDataType() != ge::DT_INT32 ||
                    usedKvShape->GetOriginShape().GetDimNum() != 1U ||
                    usedKvShape->GetOriginShape().GetDim(0) != qfaInfo.bSize,
                OP_LOGE(context, "A2/A3 paged QFA requires seqused_kv with dtype INT32 and shape [B]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.opParamInfo.pScale.shape == nullptr ||
                    qfaInfo.opParamInfo.pScale.shape->GetOriginShape().GetShapeSize() != 1,
                OP_LOGE(context, "A3 QFA requires scalar p_scale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfaInfo.maskMode != 0 && qfaInfo.maskMode != 3, OP_LOGE(context, "A3 QFA supports mask_mode 0 and 3"),
                return ge::GRAPH_FAILED);
    if (qfaInfo.softmaxLseFlag) {
        const auto& lse = qfaInfo.opParamInfo.lseOut;
        OP_CHECK_IF(lse.desc == nullptr || lse.shape == nullptr || lse.desc->GetDataType() != ge::DT_FLOAT ||
                        lse.shape->GetOriginShape().GetDimNum() != 2U ||
                        lse.shape->GetOriginShape().GetDim(0) != qfaInfo.n1Size ||
                        lse.shape->GetOriginShape().GetDim(1) != qfaInfo.qTSize,
                    OP_LOGE(context, "A2/A3 QFA requires FP32 LSE in [Hq, T]"), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

uint32_t KvLayoutCode(QfaLayout layout)
{
    if (layout == QfaLayout::PA_BBND) {
        return QFA_A8C8_KV_LAYOUT_PA_BBND;
    }
    if (layout == QfaLayout::PA_BNBD) {
        return QFA_A8C8_KV_LAYOUT_PA_BNBD;
    }
    return QFA_A8C8_KV_LAYOUT_PA_NZ;
}

ge::graphStatus MakeSplitFusePlan(const gert::TilingContext* context, const QfaTilingInfo& info,
                                  platform_ascendc::PlatformAscendC& platform, QfaLaunchConfig& plan, size_t& workspace,
                                  bool gqaD128)
{
    // Reserve for the shape upper bound. Devices enumerate only allocated rows.
    OP_CHECK_IF(info.gSize == 0U, OP_LOGE(context, "Invalid SplitFuse head group"), return ge::GRAPH_FAILED);
    const uint32_t qn = QfaSplitFuseQueryHeads(info.maxSeqQ, info.gSize);
    const uint64_t rowsPerHead = static_cast<uint64_t>(info.maxSeqQ) * info.gSize;
    OP_CHECK_IF(rowsPerHead > UINT32_MAX, OP_LOGE(context, "Invalid grouped query row count"), return ge::GRAPH_FAILED);
    const uint64_t tasksPerHead = gqaD128 ? QfaSplitFuseDivUp(rowsPerHead, QFA_D128_GQA_ROWS)
                                          : static_cast<uint64_t>(QfaSplitFuseDivUp(info.maxSeqQ, QFA_SPLITFUSE_QS)) *
                                                QfaSplitFuseDivUp(info.gSize, qn);
    const uint64_t batchHeads = static_cast<uint64_t>(info.bSize) * info.n2Size;
    const uint32_t cores = platform.GetCoreNumAic();
    OP_CHECK_IF(cores == 0U || batchHeads == 0U || batchHeads > UINT32_MAX / tasksPerHead,
                OP_LOGE(context, "Invalid SplitFuse task bound"), return ge::GRAPH_FAILED);
    const uint32_t taskBound = static_cast<uint32_t>(batchHeads * tasksPerHead);
    plan.cores = std::min(cores, taskBound);
    plan.m = gqaD128 ? QFA_D128_GQA_ROWS : QFA_SPLITFUSE_ROWS;
    plan.headGroupSize = 1U;
    plan.hpRows = info.qkHeadDim <= 128U || info.qkHeadDim == 256U ? 16U : 8U;
    plan.hpVec2Rows = gqaD128 ? QFA_D128_GQA_PV_ROWS : 8U;
    ge::Shape shape({plan.hpRows, 512U});
    const uint32_t scratchFloor = gqaD128 || info.qkHeadDim == 256U ? 16384U : 32768U;
    plan.hpScratchBytes = std::max(
        scratchFloor, (AscendC::GetSoftMaxFlashV2MinTmpSize(shape, 4U, 4U, true, false, false) + 255U) & ~255U);
    plan.returnSoftmaxLse = info.softmaxLseFlag;
    const uint32_t dim = (info.qkHeadDim + 31U) & ~31U;
    uint64_t ub = 0U, l1 = 0U, l0a = 0U, l0b = 0U, l0c = 0U, l2 = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0a);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0b);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0c);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2);
    const auto ws = QfaMakeSplitFuseWorkspace(dim, plan.m, gqaD128 ? QFA_D128_GQA_SLOTS : QFA_SPLITFUSE_SLOTS, gqaD128);
    workspace = static_cast<uint64_t>(ws.stride) * plan.cores;
    const uint64_t ubBytes =
        gqaD128 ? QfaD128GqaUbBytes(plan.hpScratchBytes) : QfaSplitFuseUbBytes(info.qkHeadDim, plan.hpScratchBytes);
    const uint32_t l1Bytes = gqaD128 ? QfaSplitFuseL1Bytes(256U) : QfaSplitFuseL1Bytes(info.qkHeadDim);
    const uint32_t l0aBytes = gqaD128 ? QfaSplitFuseL0ABytes(256U) : QfaSplitFuseL0ABytes(info.qkHeadDim);
    OP_CHECK_IF(ubBytes > std::min<uint64_t>(ub, 192ULL * 1024U) || l1 < l1Bytes || l0a < l0aBytes || l0b < 65536U ||
                    l0c < 131072U || workspace > l2,
                OP_LOGE(context,
                        "SplitFuse budget exceeded: UB %llu/%llu (scratch %u), L1 %u/%llu, L0A %u/%llu, "
                        "L0B %llu, L0C %llu, L2 %zu/%llu",
                        ubBytes, ub, plan.hpScratchBytes, l1Bytes, l1, l0aBytes, l0a, l0b, l0c, workspace, l2),
                return ge::GRAPH_FAILED);

    OP_LOGI(context, "SplitFuse task bound=%u cores=%u UB=%llu workspace=%zu", taskBound, plan.cores, ubBytes,
            workspace);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetStaticLengthBounds(const gert::TilingContext* context, const QfaTilingInfo& info,
                                      uint32_t& staticMaxQ, uint32_t& staticMaxKv)
{
    const int64_t qCapacity = info.qTSize;
    const int64_t kvCapacity = info.s2Size;
    const int64_t maxQ = info.maxSeqQ > 0 ? info.maxSeqQ : qCapacity;
    const int64_t maxKv = info.maxSeqKv > 0 ? info.maxSeqKv : kvCapacity;
    OP_CHECK_IF(maxQ <= 0 || qCapacity <= 0 || maxKv <= 0 || maxKv > kvCapacity ||
                    maxQ > std::numeric_limits<uint32_t>::max() || qCapacity > std::numeric_limits<uint32_t>::max() ||
                    maxKv > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context,
                        "A2/A3 QFA invalid static bounds or capacity: maxQ=%ld qCapacity=%ld maxKv=%ld "
                        "kvCapacity=%ld",
                        maxQ, qCapacity, maxKv, kvCapacity),
                return ge::GRAPH_FAILED);
    staticMaxQ = static_cast<uint32_t>(maxQ);
    staticMaxKv = static_cast<uint32_t>(maxKv);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MakeLaunchConfig(const gert::TilingContext* context, const QfaTilingInfo& info, uint32_t aicNum,
                                 QfaLaunchConfig& plan, bool& useOptimizedVectorService, bool allowPairedHeads,
                                 uint32_t staticMaxQ, uint32_t staticMaxKv)
{
    BaseInfo base;
    base.bSize = info.bSize;
    base.n2Size = info.n2Size;
    base.gSize = info.gSize;
    base.s1Size = info.maxSeqQ > 0 ? staticMaxQ : 0U;
    base.s2Size = info.maxSeqKv > 0 ? staticMaxKv : 0U;
    const auto scratchBytes = [](uint32_t rows, uint32_t floor) {
        uint32_t bytes = floor;
        for (uint32_t r = 1U; r <= rows; ++r) {
            ge::Shape shape({r, 512U});
            bytes = std::max(bytes,
                             (AscendC::GetSoftMaxFlashV2MinTmpSize(shape, 4U, 4U, true, false, false) + 255U) & ~255U);
        }
        return bytes;
    };
    const bool valid =
        a8c8_plan::QfaBuildLaunchConfig(base, info.qkHeadDim, KvLayoutCode(info.kvLayout), info.blockSize, aicNum, plan,
                                        useOptimizedVectorService, allowPairedHeads, scratchBytes);
    OP_CHECK_IF(!valid, OP_LOGE(context, "No valid QFA launch configuration"), return ge::GRAPH_FAILED);
    plan.returnSoftmaxLse = info.softmaxLseFlag;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

ge::graphStatus TilingQuantFlashAttnA8C8(gert::TilingContext* context, const QfaTilingInfo& qfaInfo)
{
    uint32_t pageQCheck = QFA_PAGE_ANY_Q;
    auto status = ValidateA8C8(context, qfaInfo, pageQCheck);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is nullptr"), return ge::GRAPH_FAILED);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t aivNum = platform.GetCoreNumAiv();
    const uint32_t aicNum = platform.GetCoreNumAic();
    OP_CHECK_IF(aivNum == 0 || aicNum == 0, OP_LOGE(context, "AIV/AIC core num is 0"), return ge::GRAPH_FAILED);

    QuantFlashAttnA8C8TilingData tilingData;
    tilingData.batchSize = (static_cast<uint32_t>(qfaInfo.bSize));
    tilingData.totalTokens = (static_cast<uint32_t>(qfaInfo.qTSize));
    tilingData.qHeadNum = (static_cast<uint32_t>(qfaInfo.n1Size));
    tilingData.kvHeadNum = (static_cast<uint32_t>(qfaInfo.n2Size));
    tilingData.groupSize = (static_cast<uint32_t>(qfaInfo.gSize));
    tilingData.headDim = (static_cast<uint32_t>(qfaInfo.qkHeadDim));
    tilingData.blockSize = (static_cast<uint32_t>(qfaInfo.blockSize));
    tilingData.maxBlockNum = (static_cast<uint32_t>(qfaInfo.maxBlockNumPerBatch));
    tilingData.pageQCheck = pageQCheck;
    OP_CHECK_IF(qfaInfo.bSize > QFA_PLAN_MAX_BATCH || aicNum > QFA_PLAN_MAX_CORES,
                OP_LOGE(context, "A2/A3 QFA host-plan capacity exceeded"), return ge::GRAPH_FAILED);
    constexpr uint32_t kvTile = 512U;
    tilingData.kvTile = (kvTile);
    constexpr uint32_t BATCH_MODE_SCHEDULE = 1U;
    const auto scheduleStatus = context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    OP_CHECK_IF(scheduleStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetScheduleMode(BATCH_MODE) failed, ret=%u", static_cast<uint32_t>(scheduleStatus)),
                return ge::GRAPH_FAILED);
    tilingData.kvLayout = (KvLayoutCode(qfaInfo.kvLayout));
    tilingData.maskMode = (static_cast<uint32_t>(qfaInfo.maskMode));
    tilingData.softmaxScale = (qfaInfo.softmaxScale);

    const uint64_t dim = static_cast<uint64_t>(qfaInfo.qkHeadDim);
    const uint64_t blockSize = static_cast<uint64_t>(qfaInfo.blockSize);
    const uint64_t kvHeads = static_cast<uint64_t>(qfaInfo.n2Size);
    const uint64_t dBlocks = (dim + QFA_A8C8_D_BLOCK - 1U) / QFA_A8C8_D_BLOCK;
    uint64_t keyBlock = kvHeads * blockSize * dim;
    uint64_t keyHead = blockSize * dim;
    uint64_t keySlot = dim;
    uint64_t keyDim = 1U;
    uint64_t keyDBlock = 0U;
    uint64_t keyInner = 0U;
    uint64_t valueBlock = keyBlock;
    uint64_t valueHead = keyHead;
    uint64_t valueSlot = keySlot;
    uint64_t valueDim = 1U;
    uint64_t valueDBlock = 0U;
    uint64_t valueInner = 0U;
    if (qfaInfo.kvLayout == QfaLayout::PA_BBND) {
        keyBlock = blockSize * kvHeads * dim;
        keyHead = dim;
        keySlot = kvHeads * dim;
        valueBlock = keyBlock;
        valueHead = keyHead;
        valueSlot = keySlot;
    } else if (qfaInfo.kvLayout == QfaLayout::PA_NZ) {
        keyBlock = kvHeads * dBlocks * blockSize * QFA_A8C8_D_BLOCK;
        keyHead = dBlocks * blockSize * QFA_A8C8_D_BLOCK;
        keySlot = QFA_A8C8_D_BLOCK;
        keyDim = 1U;
        keyDBlock = blockSize * QFA_A8C8_D_BLOCK;
        keyInner = 1U;
        valueBlock = keyBlock;
        valueHead = keyHead;
        valueSlot = keySlot;
        valueDBlock = keyDBlock;
        valueInner = keyInner;
    }
    if (qfaInfo.keyStrides != nullptr) {
        keyBlock = qfaInfo.keyStrides->GetStride(0);
        keyHead = qfaInfo.keyStrides->GetStride(1);
        if (qfaInfo.kvLayout == QfaLayout::PA_BBND) {
            keySlot = qfaInfo.keyStrides->GetStride(1);
            keyHead = qfaInfo.keyStrides->GetStride(2);
            keyDim = qfaInfo.keyStrides->GetStride(3);
        } else if (qfaInfo.kvLayout == QfaLayout::PA_NZ) {
            keyDBlock = qfaInfo.keyStrides->GetStride(2);
            keySlot = qfaInfo.keyStrides->GetStride(3);
            keyInner = qfaInfo.keyStrides->GetStride(4);
        } else {
            keySlot = qfaInfo.keyStrides->GetStride(2);
            keyDim = qfaInfo.keyStrides->GetStride(3);
        }
    }
    if (qfaInfo.valueStrides != nullptr) {
        valueBlock = qfaInfo.valueStrides->GetStride(0);
        valueHead = qfaInfo.valueStrides->GetStride(1);
        if (qfaInfo.kvLayout == QfaLayout::PA_BBND) {
            valueSlot = qfaInfo.valueStrides->GetStride(1);
            valueHead = qfaInfo.valueStrides->GetStride(2);
            valueDim = qfaInfo.valueStrides->GetStride(3);
        } else if (qfaInfo.kvLayout == QfaLayout::PA_NZ) {
            valueDBlock = qfaInfo.valueStrides->GetStride(2);
            valueSlot = qfaInfo.valueStrides->GetStride(3);
            valueInner = qfaInfo.valueStrides->GetStride(4);
        } else {
            valueSlot = qfaInfo.valueStrides->GetStride(2);
            valueDim = qfaInfo.valueStrides->GetStride(3);
        }
    }
    const uint64_t kDescaleBlock =
        qfaInfo.kDescaleStrides != nullptr ? qfaInfo.kDescaleStrides->GetStride(0) : kvHeads * blockSize;
    const uint64_t kDescaleHead =
        qfaInfo.kDescaleStrides != nullptr ? qfaInfo.kDescaleStrides->GetStride(1) : blockSize;
    const uint64_t kDescaleSlot = qfaInfo.kDescaleStrides != nullptr ? qfaInfo.kDescaleStrides->GetStride(2) : 1U;
    const uint64_t vDescaleHead = qfaInfo.vDescaleStrides != nullptr ? qfaInfo.vDescaleStrides->GetStride(0) : 1U;
    tilingData.keyStrideBlock = (keyBlock);
    tilingData.keyStrideHead = (keyHead);
    tilingData.keyStrideSlot = (keySlot);
    tilingData.keyStrideDim = (keyDim);
    tilingData.keyStrideDBlock = (keyDBlock);
    tilingData.keyStrideInner = (keyInner);
    tilingData.valueStrideBlock = (valueBlock);
    tilingData.valueStrideHead = (valueHead);
    tilingData.valueStrideSlot = (valueSlot);
    tilingData.valueStrideDim = (valueDim);
    tilingData.valueStrideDBlock = (valueDBlock);
    tilingData.valueStrideInner = (valueInner);
    tilingData.kDescaleStrideBlock = (kDescaleBlock);
    tilingData.kDescaleStrideHead = (kDescaleHead);
    tilingData.kDescaleStrideSlot = (kDescaleSlot);
    tilingData.vDescaleStrideHead = (vDescaleHead);

    constexpr size_t QFA_A8C8_CUBE_SYSTEM_WORKSPACE_SIZE = 16U * 1024U * 1024U;

    tilingData.kScaleDenseStride = (0U);
    tilingData.kScaleDenseOffset = (0ULL);
    tilingData.shortQRoute = (1U);

    QfaLaunchConfig plan{};
    bool useOptimizedVectorService = false;
    size_t plannedWorkspace = 0U;
    uint32_t staticMaxQ = 0U;
    uint32_t staticMaxKv = 0U;
    if (GetStaticLengthBounds(context, qfaInfo, staticMaxQ, staticMaxKv) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tilingData.maxSeqQ = staticMaxQ;
    tilingData.maxSeqKv = staticMaxKv;
    // The metadata tensor is produced on device. Host can select a long-Q key only
    // when the caller supplies the Q bound. Keep larger pages on the existing route.
    const uint64_t allocatedRows = static_cast<uint64_t>(qfaInfo.qTSize) * qfaInfo.gSize;
    const bool useSplitFuse = QfaUseSplitFuse(qfaInfo.maxSeqQ, qfaInfo.blockSize, allocatedRows);
    const bool useGqaD128 = useSplitFuse && qfaInfo.qkHeadDim == 128U;
    if (useSplitFuse) {
        const auto result = MakeSplitFusePlan(context, qfaInfo, platform, plan, plannedWorkspace, useGqaD128);
        if (result != ge::GRAPH_SUCCESS) {
            return result;
        }
    } else {
        const bool allowPairedHeads = keyHead == dim && valueHead == dim && keySlot == kvHeads * dim &&
                                      valueSlot == kvHeads * dim && keyDim == 1U && valueDim == 1U;
        const auto result = MakeLaunchConfig(context, qfaInfo, aicNum, plan, useOptimizedVectorService,
                                             allowPairedHeads, staticMaxQ, staticMaxKv);
        if (result != ge::GRAPH_SUCCESS) return result;
        tilingData.metadataPlanKind =
            plan.headGroupSize == 2U ? QFA_PAGED_PLAN_PAGE_128_ALLOW_PAIRED : QFA_PAGED_PLAN_GENERAL;
        tilingData.smallDQtile = (plan.m > 64U ? 1U : 0U);
        const uint64_t rows = std::max(64U, plan.m * plan.headGroupSize);
        const uint64_t coreStride =
            QFA_A8C8_CUBE_SEQ_Q_BYTES + rows * 512ULL * 12ULL + rows * 256ULL * 20ULL + rows * 8ULL;
        const uint32_t coreCap = plan.cores;
        const uint32_t partialCap = 2U * plan.headGroupSize * coreCap;
        tilingData.coreCap = coreCap;
        tilingData.partialCap = partialCap;
        plannedWorkspace = coreStride * partialCap;
    }

    tilingData.reservedNativeContext = plan.m;
    tilingData.coreNum = plan.cores;

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(rawTilingData == nullptr || rawTilingData->GetData() == nullptr,
                OP_LOGE(context, "raw tiling data is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(QfaLaunchTilingPayload),
                OP_LOGE(context, "raw tiling capacity=%zu, required=%zu", rawTilingData->GetCapacity(),
                        sizeof(QfaLaunchTilingPayload)),
                return ge::GRAPH_FAILED);
    const uint32_t lengthFlags =
        (qfaInfo.maxSeqQ > 0 ? QFA_HAS_MAX_Q : 0U) | (qfaInfo.maxSeqKv > 0 ? QFA_HAS_MAX_KV : 0U);
    const QfaLaunchTilingPayload payload{tilingData, plan, lengthFlags};
    std::memcpy(rawTilingData->GetData(), &payload, sizeof(payload));
    rawTilingData->SetDataSize(sizeof(payload));

    context->SetBlockDim(plan.cores);
    const uint64_t key = !useOptimizedVectorService || plan.hpScratchBytes != 32768U ? 10003U
                         : plan.hpRows == 8U                                         ? 10005U
                         : qfaInfo.qkHeadDim == 128U && plan.hpVec2Rows == 16U       ? 10004U
                                                                                     : 10006U;
    const bool compactD256 = qfaInfo.qkHeadDim == 256U && plan.m == 128U && plan.hpRows == 16U &&
                             plan.hpVec2Rows == 8U && plan.hpScratchBytes == 16384U;
    const uint64_t vectorKey = compactD256 ? 10011U : key;
    const uint64_t decodeKey = useGqaD128                 ? QFA_D128_GQA_CONFIG
                               : useSplitFuse             ? QFA_SPLITFUSE_CONFIG
                               : plan.headGroupSize == 2U ? (plan.m > 32U ? 8U : 7U)
                                                          : vectorKey - 10000U;
    context->SetTilingKey(GET_TPL_TILING_KEY(QFA_INT8_TPL_TND, decodeKey, QFA_INT8_QUANT_MODE, false,
                                             QFA_INT8_TPL_PAGED_KV_LAYOUT, false, false));
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspace == nullptr, OP_LOGE(context, "workspace size pointer is nullptr"), return ge::GRAPH_FAILED);
    workspace[0] = QFA_A8C8_CUBE_SYSTEM_WORKSPACE_SIZE + plannedWorkspace;
    return ge::GRAPH_SUCCESS;
}

}  // namespace quant_flash_attn
}  // namespace optiling
