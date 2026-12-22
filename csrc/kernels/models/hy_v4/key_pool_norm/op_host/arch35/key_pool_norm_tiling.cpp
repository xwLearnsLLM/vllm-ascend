/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Adapted from vllm-ascend c47d861a, attention/key_pool.

/*!
 * \file key_pool_norm_tiling.cpp
 * \file key_pool_norm_tiling.cpp
 * \brief
 */

#include <functional>
#include <algorithm>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "../fi_host_checks.h"
#include "platform/soc_spec.h"
#include "register/op_def_registry.h"
#include "key_pool_norm_tiling_arch35.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
void KeyPoolNormTiling::ConvertRequiredParams(gert::TilingContext& context, KeyPoolNormContext& key_pool_normContext)
{
    key_pool_normContext.hidden_states.desc = context.GetRequiredInputDesc(HIDDEN_STATES_INPUT_INDEX);
    key_pool_normContext.hidden_states.shape = context.GetRequiredInputShape(HIDDEN_STATES_INPUT_INDEX);
    key_pool_normContext.wk.desc = context.GetRequiredInputDesc(WK_INPUT_INDEX);
    key_pool_normContext.wk.shape = context.GetRequiredInputShape(WK_INPUT_INDEX);
    key_pool_normContext.gate_weight.desc = context.GetRequiredInputDesc(GATE_WEIGHT_INPUT_INDEX);
    key_pool_normContext.gate_weight.shape = context.GetRequiredInputShape(GATE_WEIGHT_INPUT_INDEX);
    key_pool_normContext.ape.desc = context.GetRequiredInputDesc(APE_INPUT_INDEX);
    key_pool_normContext.ape.shape = context.GetRequiredInputShape(APE_INPUT_INDEX);
    key_pool_normContext.stateCache.desc = context.GetOptionalInputDesc(STATE_CACHE_INPUT_INDEX);
    key_pool_normContext.stateCache.shape = context.GetOptionalInputShape(STATE_CACHE_INPUT_INDEX);

    key_pool_normContext.pooledKey.desc = context.GetOutputDesc(POOLED_KEY_OUTPUT_INDEX);
    key_pool_normContext.pooledKey.shape = context.GetOutputShape(POOLED_KEY_OUTPUT_INDEX);

    key_pool_normContext.dtype = key_pool_normContext.hidden_states.desc->GetDataType();
    auto hiddenStatesDimNum = key_pool_normContext.hidden_states.shape->GetStorageShape().GetDimNum();
    if (hiddenStatesDimNum == KEY_POOL_NORM_DIM_NUM_3) {
        key_pool_normContext.layout = LayoutType::LAYOUT_BSH;
    } else if (hiddenStatesDimNum == KEY_POOL_NORM_DIM_NUM_2) {
        key_pool_normContext.layout = LayoutType::LAYOUT_TH;
    }
}

void KeyPoolNormTiling::ConvertOptionalParams(gert::TilingContext& context, KeyPoolNormContext& key_pool_normContext)
{
    key_pool_normContext.cacheBlockTable.desc = context.GetOptionalInputDesc(CACHE_BLOCK_TABLE_INPUT_INDEX);
    key_pool_normContext.cacheBlockTable.shape = context.GetOptionalInputShape(CACHE_BLOCK_TABLE_INPUT_INDEX);
    key_pool_normContext.startPos.desc = context.GetOptionalInputDesc(START_POS_INPUT_INDEX);
    key_pool_normContext.startPos.shape = context.GetOptionalInputShape(START_POS_INPUT_INDEX);
    key_pool_normContext.cos.desc = context.GetOptionalInputDesc(COS_INPUT_INDEX);
    key_pool_normContext.cos.shape = context.GetOptionalInputShape(COS_INPUT_INDEX);
    key_pool_normContext.sin.desc = context.GetOptionalInputDesc(SIN_INPUT_INDEX);
    key_pool_normContext.sin.shape = context.GetOptionalInputShape(SIN_INPUT_INDEX);
    key_pool_normContext.seqLens.desc = context.GetOptionalInputDesc(CU_SEQLENS_INPUT_INDEX);
    key_pool_normContext.seqLens.shape = context.GetOptionalInputShape(CU_SEQLENS_INPUT_INDEX);
}

ge::graphStatus KeyPoolNormTiling::ConvertContext(gert::TilingContext& context,
                                                  KeyPoolNormContext& key_pool_normContext)
{
    if (context.GetNodeName() == nullptr) {
        OP_LOGE("KeyPoolNorm", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }

    OP_LOGI("Getting Context");

    key_pool_normContext.opName = context.GetNodeName();
    key_pool_normContext.opType = context.GetNodeType();
    key_pool_normContext.platformInfo = context.GetPlatformInfo();
    ConvertRequiredParams(context, key_pool_normContext);
    ConvertOptionalParams(context, key_pool_normContext);

    auto attrs = context.GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context.GetNodeName(), "attrs got from ge is nullptr"),
                return ge::GRAPH_FAILED);
    key_pool_normContext.cmpRatio = attrs->GetAttrPointer<int>(CMP_RATIO_ATTR_INDEX);
    key_pool_normContext.normEps = attrs->GetAttrPointer<float>(NORM_EPS_ATTR_INDEX);
    key_pool_normContext.rotaryMode = attrs->GetAttrPointer<int64_t>(ROTARY_MODE_ATTR_INDEX);
    key_pool_normContext.stateCacheStrideDim0 = attrs->GetAttrPointer<int>(STATE_CACHE_STRIDE_DIM0_ATTR_INDEX);

    OP_CHECK_IF(key_pool_normContext.rotaryMode == nullptr,
                OP_LOGE(context.GetNodeName(), "attr rotaryMode is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        *key_pool_normContext.rotaryMode != 0 && *key_pool_normContext.rotaryMode != 1,
        OP_LOGE(context.GetNodeName(), "rotaryMode must be 0 or 1, but got %ld", *key_pool_normContext.rotaryMode),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((key_pool_normContext.cos.desc == nullptr) != (key_pool_normContext.sin.desc == nullptr),
                OP_LOGE(context.GetNodeName(), "RoPE requires cos and sin together"), return ge::GRAPH_FAILED);
    key_pool_normContext.batchConsistency = context.GetDeterministicLevel();
    OP_LOGD(context.GetNodeName(), "deterministic_level=%d", context.GetDeterministicLevel());
    OP_CHECK_IF(context.GetWorkspaceSizes(1) == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "workSpaceSize got from ge is nullptr"),
                return ge::GRAPH_FAILED);
    key_pool_normContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::GetNpuInfo()
{
    OP_CHECK_IF(context_->platformInfo == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    OP_CHECK_IF(ascendcPlatform.GetCurNpuArch() != NpuArch::DAV_3510,
                OP_LOGE(context_->opName, "KeyPoolNorm requires Ascend 950"), return ge::GRAPH_FAILED);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum_ == 0 || ascendcPlatform.GetCoreNumAiv() == 0,
                OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "num of core obtained is 0."), return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::SetBaseInfo()
{
    if (context_->hidden_states.shape->GetStorageShape().GetDimNum() == KEY_POOL_NORM_DIM_NUM_3) {
        baseParams_->batchSize = context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0);
        baseParams_->seqSize = context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_1);
        baseParams_->hiddenSize = context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_2);
        baseParams_->tokenSize = baseParams_->batchSize * baseParams_->seqSize;
    } else {
        baseParams_->batchSize = context_->seqLens.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0) - 1;
        baseParams_->tokenSize = context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0);
        baseParams_->hiddenSize = context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_1);
    }

    baseParams_->headDim = context_->wk.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0);
    baseParams_->cmpRatio = static_cast<uint32_t>(*context_->cmpRatio);
    baseParams_->csSize = baseParams_->seqSize - (baseParams_->seqSize % baseParams_->cmpRatio);
    baseParams_->stateCacheStrideDim0 = static_cast<uint64_t>(*context_->stateCacheStrideDim0);
    baseParams_->nSize = 2;  // 2:每个核处理两个基本块后做全核同步
    baseParams_->usedCoreNum = aicNum_;
    constexpr uint32_t SMALL_TOKEN_LIMIT = 256U;
    constexpr uint32_t MODEL_HEAD_DIM = 128U;
    constexpr uint32_t SMALL_INPUT_CORE_LIMIT = 8U;
    // Keep launch size and task partitioning consistent for small workloads.
    if (baseParams_->headDim == MODEL_HEAD_DIM && baseParams_->tokenSize <= SMALL_TOKEN_LIMIT) {
        baseParams_->usedCoreNum = std::min(aicNum_, SMALL_INPUT_CORE_LIMIT);
    }
    baseParams_->batchConsistency = static_cast<uint32_t>(context_->batchConsistency);
    OP_LOGI(context_->opName, "[TILING] bSize:%u  tSize:%u cmpRatio:%u, stateCacheStrideDim0:%u",
            baseParams_->batchSize, baseParams_->tokenSize, baseParams_->cmpRatio, baseParams_->stateCacheStrideDim0);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::SetPageAttentionInfo()
{
    pageAttentionParams_->blockNum = context_->stateCache.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0);
    pageAttentionParams_->blockSize = context_->stateCache.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_1);
    pageAttentionParams_->maxBlockNumPerBatch =
        context_->cacheBlockTable.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_1);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::SetWorkSpaceInfo()
{
    workspaceParams_->dbWorkspaceRatio = 2;
    workspaceParams_->mm1KvResSize = innerSplitParams_->mBaseSize * baseParams_->headDim;
    workspaceParams_->mm1ScoreResSize = innerSplitParams_->mBaseSize * baseParams_->headDim;
    workspaceParams_->vec1ResSize = innerSplitParams_->mBaseSize * baseParams_->headDim * baseParams_->nSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::SetTemplateId()
{
    if (context_->templateId == TemplateId::EMPTY_HIDDEN_STATES) {
        return ge::GRAPH_SUCCESS;
    }
    if (context_->dtype != ge::DT_FLOAT && context_->layout == LayoutType::LAYOUT_BSH && baseParams_->seqSize <= 4 &&
        baseParams_->tokenSize <= 256) {
        context_->templateId = TemplateId::FULL_LOAD;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::SetInnerSplitInfo()
{
    if (context_->templateId == TemplateId::FULL_LOAD) {
        innerSplitParams_->mBaseSize = 256;  // 256:核间切分，M轴基本块大小
        innerSplitParams_->dBaseSize = 128;  // nBase = dBase * 2
        uint32_t dBaseNum = baseParams_->headDim / innerSplitParams_->dBaseSize;
        uint32_t mBaseNum = (baseParams_->tokenSize + innerSplitParams_->mBaseSize - 1) / innerSplitParams_->mBaseSize;
        baseParams_->coreGroupNum = baseParams_->usedCoreNum / dBaseNum;
        baseParams_->kBaseNum = 1;
        baseParams_->kBaseSize = baseParams_->hiddenSize;
        if ((dBaseNum * mBaseNum) < baseParams_->usedCoreNum && baseParams_->batchConsistency != BATCH_CONSISTENCY) {
            uint32_t candidateKBaseNum = baseParams_->usedCoreNum / dBaseNum;
            uint32_t kBlockNum = (baseParams_->hiddenSize + 15) / 16;
            baseParams_->kBaseNum = candidateKBaseNum < kBlockNum ? candidateKBaseNum : kBlockNum;
            uint32_t kAlignSize = (baseParams_->hiddenSize + baseParams_->kBaseNum - 1) / baseParams_->kBaseNum;
            baseParams_->kBaseSize = kAlignSize / 16 * 16;  // 切k的size需要16对齐
        }
        for (uint32_t i = 0; i < baseParams_->usedCoreNum; i++) {
            baseParams_->splitCoreParam[i].nStart = (i % dBaseNum) * innerSplitParams_->dBaseSize;
            baseParams_->splitCoreParam[i].nEnd = baseParams_->splitCoreParam[i].nStart + innerSplitParams_->dBaseSize;
            if (baseParams_->kBaseNum > 1) {
                uint32_t kStartIdx = i / dBaseNum;
                if (kStartIdx + 1 < baseParams_->coreGroupNum) {
                    uint32_t dealKSize = baseParams_->kBaseSize;
                    baseParams_->splitCoreParam[i].kStart = kStartIdx * baseParams_->kBaseSize;
                    baseParams_->splitCoreParam[i].kEnd = baseParams_->splitCoreParam[i].kStart + dealKSize;
                } else {
                    uint32_t dealKSize = kStartIdx < baseParams_->coreGroupNum
                                             ? baseParams_->hiddenSize - kStartIdx * baseParams_->kBaseSize
                                             : 0;
                    baseParams_->splitCoreParam[i].kStart = kStartIdx * baseParams_->kBaseSize;
                    baseParams_->splitCoreParam[i].kEnd = baseParams_->splitCoreParam[i].kStart + dealKSize;
                }
                baseParams_->splitCoreParam[i].mStart = 0;
                baseParams_->splitCoreParam[i].mEnd = baseParams_->tokenSize;
                baseParams_->mLoopNum = 1;
            } else {
                baseParams_->splitCoreParam[i].kStart = 0;
                baseParams_->splitCoreParam[i].kEnd = baseParams_->splitCoreParam[i].kStart + baseParams_->kBaseSize;
                baseParams_->splitCoreParam[i].mStart = (i / dBaseNum) * innerSplitParams_->mBaseSize;
                baseParams_->splitCoreParam[i].mEnd =
                    baseParams_->splitCoreParam[i].mStart + innerSplitParams_->mBaseSize;
                baseParams_->mLoopNum = mBaseNum / baseParams_->coreGroupNum;
            }
        }
    } else {
        // The normal Cube path has four L0C slots. FP32 uses two 64-row
        // tiles and two 64-column tiles for the paired projections.
        innerSplitParams_->mBaseSize = context_->dtype == ge::DT_FLOAT ? 128 : 256;
        // The paired 64x128 FP32 weight tiles occupy the existing 64 KiB
        // L1 weight buffer. Keep the per-core D tile at 64 for this path.
        innerSplitParams_->dBaseSize = context_->dtype == ge::DT_FLOAT ? 64 : 128;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CalcWorkSpace()
{
    constexpr uint32_t MM1_RES_ELEM_SIZE = 4;  // 4: fp32
    constexpr uint32_t V1_RES_ELEM_SIZE = 4;   // 4: fp32
    uint32_t maxGroupNum = aicNum_ / (baseParams_->headDim / innerSplitParams_->dBaseSize);
    workspaceSize_ = libapiSize_;
    workspaceSize_ +=
        workspaceParams_->mm1KvResSize * maxGroupNum * MM1_RES_ELEM_SIZE * workspaceParams_->dbWorkspaceRatio;
    workspaceSize_ +=
        workspaceParams_->mm1ScoreResSize * maxGroupNum * MM1_RES_ELEM_SIZE * workspaceParams_->dbWorkspaceRatio;
    workspaceSize_ += workspaceParams_->vec1TailCacheSize * MM1_RES_ELEM_SIZE * workspaceParams_->dbWorkspaceRatio *
                      2;  // 2 kv和score
    workspaceSize_ +=
        workspaceParams_->vec1ResSize * maxGroupNum * V1_RES_ELEM_SIZE * workspaceParams_->dbWorkspaceRatio;

    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }

    OP_LOGI(context_->opName, "Tiling info: workspaceSize_ = %zu", workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckEmptyTensor() const
{
    if ((context_->layout == LayoutType::LAYOUT_BSH &&
         context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0) == 0) ||
        (context_->layout == LayoutType::LAYOUT_BSH &&
         context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_1) == 0) ||
        (context_->layout == LayoutType::LAYOUT_TH &&
         context_->hidden_states.shape->GetStorageShape().GetDim(KEY_POOL_NORM_DIM_INDEX_0) == 0)) {
        context_->templateId = TemplateId::EMPTY_HIDDEN_STATES;
    } else {
        if (context_->hidden_states.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->wk.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->gate_weight.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->stateCache.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->ape.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->cacheBlockTable.shape->GetStorageShape().GetShapeSize() == 0) {
            OP_LOGE(context_->opName, "Only input tensor hidden_states dim B or S or T supports to be 0");
            return ge::GRAPH_FAILED;
        }
        context_->templateId = TemplateId::NORMAL;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::RunBigKernelTiling(KeyPoolNormTilingData* tilingData)
{
    this->baseParams_ = &tilingData->baseParams;
    this->pageAttentionParams_ = &tilingData->pageAttentionParams;
    this->innerSplitParams_ = &tilingData->innerSplitParams;
    this->workspaceParams_ = &tilingData->workspaceParams;
    using StatusFunction = std::function<ge::graphStatus()>;
    std::vector<StatusFunction> requiredTilingFuncs{std::bind(&KeyPoolNormTiling::GetNpuInfo, this),
                                                    std::bind(&KeyPoolNormTiling::CheckRequiredParaExistence, this),
                                                    std::bind(&KeyPoolNormTiling::CheckEmptyTensor, this),
                                                    std::bind(&KeyPoolNormTiling::CheckSinglePara, this),
                                                    std::bind(&KeyPoolNormTiling::SetBaseInfo, this),
                                                    std::bind(&KeyPoolNormTiling::SetPageAttentionInfo, this),
                                                    std::bind(&KeyPoolNormTiling::CheckFeature, this),
                                                    std::bind(&KeyPoolNormTiling::CheckMultiParaConsistency, this),
                                                    std::bind(&KeyPoolNormTiling::CheckBlockDimConstrain, this),
                                                    std::bind(&KeyPoolNormTiling::SetTemplateId, this),
                                                    std::bind(&KeyPoolNormTiling::SetInnerSplitInfo, this),
                                                    std::bind(&KeyPoolNormTiling::SetWorkSpaceInfo, this)};
    for (const auto& func : requiredTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    if (context_->templateId == TemplateId::EMPTY_HIDDEN_STATES) {
        workspaceSize_ = libapiSize_;
        if (context_->workSpaces) {
            context_->workSpaces[0] = workspaceSize_;
        }
        GenTilingKey();
        context_->blockDim = 1U;
        return ge::GRAPH_SUCCESS;
    }
    std::vector<StatusFunction> optionalTilingFuncs{std::bind(&KeyPoolNormTiling::CalcWorkSpace, this),
                                                    std::bind(&KeyPoolNormTiling::GenTilingKey, this)};
    for (const auto& func : optionalTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    context_->blockDim = baseParams_->usedCoreNum;

    OP_LOGI("Run big kernel");

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::GenTilingKey() const
{
    // 0: BSH 1:TH
    uint8_t layout = 0;
    uint8_t templateId = static_cast<uint8_t>(context_->templateId);
    auto hiddenStatesDimNum = context_->hidden_states.shape->GetStorageShape().GetDimNum();
    if (hiddenStatesDimNum == KEY_POOL_NORM_DIM_NUM_3) {
        layout = 0;
    } else {
        layout = 1;
    }

    context_->tilingKey = GET_TPL_TILING_KEY(layout, templateId);
    OP_LOGI(context_->opName, "KeyPoolNorm layout:%hhu template_id:%hhu", layout, templateId);
    OP_LOGI(context_->opName, "KeyPoolNorm tilingKey:%lu", context_->tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSinglePara() const
{
    if (ge::GRAPH_SUCCESS != CheckSingleParaHiddenStates() || ge::GRAPH_SUCCESS != CheckSingleParaWk() ||
        ge::GRAPH_SUCCESS != CheckSingleParaGateWeight() || ge::GRAPH_SUCCESS != CheckSingleParaStateCache() ||
        ge::GRAPH_SUCCESS != CheckSingleParaApe() || ge::GRAPH_SUCCESS != CheckSingleParaCacheBlockTable() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSeqLens() || ge::GRAPH_SUCCESS != CheckSingleParaStartPos() ||
        ge::GRAPH_SUCCESS != CheckSingleParaPooledKey() || ge::GRAPH_SUCCESS != CheckSingleParaCmpRatio()) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(context_->normEps != nullptr && !(*context_->normEps > 0.0f),
                OP_LOGE(context_->opName, "norm_eps must be greater than 0, but got %f", *context_->normEps),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus KeyPoolNormTiling::CheckFeatureValueSupport(const T* featureValue,
                                                            const std::vector<T>& expectFeatureValList,
                                                            const std::string& name) const
{
    if (std::find(expectFeatureValList.begin(), expectFeatureValList.end(), *featureValue) ==
        expectFeatureValList.end()) {
        LogErrorNumberSupport(expectFeatureValList, *featureValue, name, "feature value");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus KeyPoolNormTiling::CheckAttrValueSupport(const T* attrValue, const std::vector<T>& expectAttrValList,
                                                         const std::string& name) const
{
    if (attrValue == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    if (std::find(expectAttrValList.begin(), expectAttrValList.end(), *attrValue) == expectAttrValList.end()) {
        LogErrorNumberSupport(expectAttrValList, *attrValue, name, "attr value");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

template <typename T>
std::string to_string(const T& value)
{
    if (std::is_same<T, bool>::value) {
        return value ? "true" : "false";
    } else {
        return std::to_string(value);
    }
}

template <typename T>
void KeyPoolNormTiling::LogErrorNumberSupport(const std::vector<T>& expectNumberList, const T& actualValue,
                                              const std::string& name, const std::string subName) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectNumberList.size(); ++i) {
        oss << to_string(expectNumberList[i]);
        if (i < expectNumberList.size() - 1) {
            oss << ", ";
        }
    }

    OP_LOGE(context_->opName, "%s %s only supports %s, but got %s", name.c_str(), subName.c_str(), oss.str().c_str(),
            to_string(actualValue).c_str());
}

static std::string LayoutTypeToStr(LayoutType layout)
{
    switch (layout) {
        case LayoutType::LAYOUT_BSH:
            return "BSH";
        case LayoutType::LAYOUT_TH:
            return "TH";
        default:
            return "UNKNOWN_LAYOUT";
    }
}

ge::graphStatus KeyPoolNormTiling::CheckDimNumInLayoutSupport(const std::string& layout,
                                                              const gert::StorageShape* shape,
                                                              const std::string& name) const
{
    const auto& dimIt = LAYOUT_DIM_MAP.find(layout);
    OP_CHECK_IF(shape->GetStorageShape().GetDimNum() != dimIt->second,
                OP_LOGE(context_->opName, "When layout is %s, %s dimension should be %u, but it's %zu", layout.c_str(),
                        name.c_str(), dimIt->second, shape->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckDtypeSupport(const gert::CompileTimeTensorDesc* desc,
                                                     const std::string& name) const
{
    if (desc != nullptr) {
        const auto& it = DTYPE_SUPPORT_MAP.find(name);
        OP_CHECK_IF(
            it == DTYPE_SUPPORT_MAP.end(),
            OP_LOGE(context_->opName, "%s datatype support list should be specify in DTYPE_SUPPORT_MAP", name.c_str()),
            return ge::GRAPH_FAILED);
        auto& expectDtypeList = it->second;
        OP_CHECK_IF(
            std::find(expectDtypeList.begin(), expectDtypeList.end(), desc->GetDataType()) == expectDtypeList.end(),
            LogErrorDtypeSupport(expectDtypeList, desc->GetDataType(), name), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

void KeyPoolNormTiling::LogErrorDtypeSupport(const std::vector<ge::DataType>& expectDtypeList,
                                             const ge::DataType& actualDtype, const std::string& name) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectDtypeList.size(); ++i) {
        oss << DataTypeToSerialString(expectDtypeList[i]);
        if (i < expectDtypeList.size() - 1) {
            oss << ", ";
        }
    }
    OP_LOGE(context_->opName, "Tensor %s only supports dtype %s, but got %s", name.c_str(), oss.str().c_str(),
            DataTypeToSerialString(actualDtype).c_str());
}

static std::string DataTypeToSerialString(ge::DataType type)
{
    const auto it = DATATYPE_TO_STRING_MAP.find(type);
    if (it != DATATYPE_TO_STRING_MAP.end()) {
        return it->second;
    } else {
        OP_LOGE("KeyPoolNorm", "datatype %d not support", type);
        return "UNDEFINED";
    }
}

ge::graphStatus KeyPoolNormTiling::CheckDimNumSupport(const gert::StorageShape* shape, const std::string& name) const
{
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto& it = DIM_NUM_MAP.find(name);
    OP_CHECK_IF(it == DIM_NUM_MAP.end(),
                OP_LOGE(context_->opName, "%s dim number support list should be specify in DIM_NUM_MAP", name.c_str()),
                return ge::GRAPH_FAILED);
    auto& expectDimNumList = it->second;
    OP_CHECK_IF(std::find(expectDimNumList.begin(), expectDimNumList.end(), shape->GetStorageShape().GetDimNum()) ==
                    expectDimNumList.end(),
                LogErrorNumberSupport(expectDimNumList, static_cast<uint32_t>(shape->GetStorageShape().GetDimNum()),
                                      name, "dimension"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaHiddenStates() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->hidden_states.desc, HIDDEN_STATES_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->hidden_states.shape, HIDDEN_STATES_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumInLayoutSupport(LayoutTypeToStr(context_->layout),
                                                        context_->hidden_states.shape, HIDDEN_STATES_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaWk() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->wk.desc, WK_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->wk.shape, WK_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaGateWeight() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->gate_weight.desc, GATE_WEIGHT_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->gate_weight.shape, GATE_WEIGHT_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaStateCache() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->stateCache.desc, STATE_CACHE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->stateCache.shape, STATE_CACHE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaApe() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->ape.desc, APE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->ape.shape, APE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaCacheBlockTable() const
{
    if (context_->cacheBlockTable.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->cacheBlockTable.desc, CACHE_BLOCK_TABLE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->cacheBlockTable.shape, CACHE_BLOCK_TABLE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaSeqLens() const
{
    if (context_->seqLens.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->seqLens.desc, CU_SEQLENS_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->seqLens.shape, CU_SEQLENS_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaStartPos() const
{
    if (context_->startPos.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->startPos.desc, START_POS_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->startPos.shape, START_POS_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaPooledKey() const
{
    if (context_->pooledKey.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->pooledKey.desc, POOLED_KEY_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->pooledKey.shape, POOLED_KEY_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckSingleParaCmpRatio() const
{
    uint32_t cmpRatio = static_cast<uint32_t>(*context_->cmpRatio);
    OP_CHECK_IF(cmpRatio > MAX_CMPRATIO_SIZE || cmpRatio < MIN_CMPRATIO_SIZE,
                OP_LOGE(context_->opName, "cmpRatio should be within [%u, %u], but got %u", MIN_CMPRATIO_SIZE,
                        MAX_CMPRATIO_SIZE, cmpRatio),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckRequiredParaExistence() const
{
    if (CheckRequiredInOutExistence() != ge::GRAPH_SUCCESS || CheckRequiredAttrExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckRequiredInOutExistence() const
{
    OP_CHECK_IF(context_->hidden_states.shape == nullptr, OP_LOGE(context_->opName, "tensor hidden_states is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->hidden_states.desc == nullptr, OP_LOGE(context_->opName, "tensor hidden_states is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->wk.shape == nullptr, OP_LOGE(context_->opName, "tensor wk is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->wk.desc == nullptr, OP_LOGE(context_->opName, "tensor wk is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->gate_weight.shape == nullptr, OP_LOGE(context_->opName, "tensor gate_weight is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->gate_weight.desc == nullptr, OP_LOGE(context_->opName, "tensor gate_weight is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->stateCache.shape == nullptr, OP_LOGE(context_->opName, "tensor stateCache is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->stateCache.desc == nullptr, OP_LOGE(context_->opName, "tensor stateCache is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->ape.shape == nullptr, OP_LOGE(context_->opName, "tensor ape is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->ape.desc == nullptr, OP_LOGE(context_->opName, "tensor ape is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->cacheBlockTable.shape == nullptr,
                OP_LOGE(context_->opName, "tensor cacheBlockTable is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->cacheBlockTable.desc == nullptr,
                OP_LOGE(context_->opName, "tensor cacheBlockTable is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->startPos.shape == nullptr, OP_LOGE(context_->opName, "tensor startPos is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->startPos.desc == nullptr, OP_LOGE(context_->opName, "tensor startPos is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->pooledKey.shape == nullptr, OP_LOGE(context_->opName, "tensor pooledKey is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->pooledKey.desc == nullptr, OP_LOGE(context_->opName, "tensor pooledKey is nullptr"),
                return ge::GRAPH_FAILED);
    if (context_->layout == LayoutType::LAYOUT_TH) {
        OP_CHECK_IF(context_->seqLens.desc == nullptr,
                    OP_LOGE(context_->opName, "In TH layout, tensor seqLens should not be nullptr"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(context_->seqLens.shape == nullptr,
                    OP_LOGE(context_->opName, "In TH layout, tensor seqLens should not be nullptr"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(context_->seqLens.desc != nullptr,
                    OP_LOGE(context_->opName, "In BSH layout, tensor seqLens must be nullptr"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(context_->seqLens.shape != nullptr,
                    OP_LOGE(context_->opName, "In BSH layout, tensor seqLens must be nullptr"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckRequiredAttrExistence() const
{
    OP_CHECK_IF(context_->cmpRatio == nullptr, OP_LOGE(context_->opName, "attr cmpRatio is nullptr"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckFeature() const
{
    if (ge::GRAPH_SUCCESS != CheckFeatureValueSupport(&baseParams_->headDim, HEAD_DIM, "headDim")) {
        return ge::GRAPH_FAILED;
    }
    if (context_->dtype == ge::DT_FLOAT) {
        OP_CHECK_IF(baseParams_->hiddenSize != 128 || baseParams_->headDim != 128 || baseParams_->cmpRatio != 4,
                    OP_LOGE(context_->opName,
                            "FP32 is currently limited to hiddenSize=128, headDim=128, cmpRatio=4; got "
                            "hiddenSize=%u, headDim=%u, cmpRatio=%u",
                            baseParams_->hiddenSize, baseParams_->headDim, baseParams_->cmpRatio),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(baseParams_->hiddenSize > MAX_HIDDEN_SIZE || baseParams_->hiddenSize < MIN_HIDDEN_SIZE ||
                        baseParams_->hiddenSize % ALIGN_FACTOR_HIDDEN_SIZE != 0,
                    OP_LOGE(context_->opName, "hiddenSize should be within [%u, %u] and be 512-aligned, but got %u",
                            MIN_HIDDEN_SIZE, MAX_HIDDEN_SIZE, baseParams_->hiddenSize),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(pageAttentionParams_->blockSize > MAX_BLOCK_SIZE || pageAttentionParams_->blockSize < MIN_BLOCK_SIZE,
                OP_LOGE(context_->opName, "blockSize should be within [%u, %u], but got %u", MIN_BLOCK_SIZE,
                        MAX_BLOCK_SIZE, pageAttentionParams_->blockSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->cacheBlockTable.shape->GetStorageShape().GetDimNum() != KEY_POOL_NORM_DIM_NUM_2,
                OP_LOGE(context_->opName, "cacheBlockTable dimension should be 2 for linear cache"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::LogErrorShapeConsistency(const std::string& name, const gert::StorageShape* shape,
                                                            const uint32_t& dimNum, const std::string& subName,
                                                            const uint32_t& expectNum) const
{
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t actualNum = shape->GetStorageShape().GetDim(dimNum);
    OP_CHECK_IF(actualNum != expectNum,
                OP_LOGE(context_->opName, "%s shape dim %u, should be equal to %s: %u, but got %u", name.c_str(),
                        dimNum, subName.c_str(), expectNum, actualNum),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckShapeConsistency() const
{
    uint32_t stateNum = 2;
    if (ge::GRAPH_SUCCESS != LogErrorShapeConsistency("cacheBlockTable", context_->cacheBlockTable.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_0, "batchSize", baseParams_->batchSize) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("seqLens", context_->seqLens.shape, KEY_POOL_NORM_DIM_INDEX_0,
                                                      "batchSize+1", baseParams_->batchSize + 1) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("startPos", context_->startPos.shape, KEY_POOL_NORM_DIM_INDEX_0,
                                                      "batchSize", baseParams_->batchSize) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("wk", context_->wk.shape, KEY_POOL_NORM_DIM_INDEX_1, "hiddenSize",
                                                      baseParams_->hiddenSize) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("gate_weight", context_->gate_weight.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_1, "hiddenSize",
                                                      baseParams_->hiddenSize) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("wk", context_->wk.shape, KEY_POOL_NORM_DIM_INDEX_0, "headDim",
                                                      baseParams_->headDim) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("gate_weight", context_->gate_weight.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_0, "headDim", baseParams_->headDim) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("stateCache", context_->stateCache.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_2, "2*headDim",
                                                      stateNum * baseParams_->headDim) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("ape", context_->ape.shape, KEY_POOL_NORM_DIM_INDEX_1, "headDim",
                                                      baseParams_->headDim) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("ape", context_->ape.shape, KEY_POOL_NORM_DIM_INDEX_0, "cmpRatio",
                                                      baseParams_->cmpRatio)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS != LogErrorShapeConsistency("stateCache", context_->stateCache.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_0, "blockNum",
                                                      pageAttentionParams_->blockNum) ||
        ge::GRAPH_SUCCESS != LogErrorShapeConsistency("stateCache", context_->stateCache.shape,
                                                      KEY_POOL_NORM_DIM_INDEX_1, "blockSize",
                                                      pageAttentionParams_->blockSize)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckDtypeConsistencyHiddenStates(const gert::CompileTimeTensorDesc* desc,
                                                                     const std::string& name) const
{
    const auto actualDtype = desc->GetDataType();
    OP_CHECK_IF(actualDtype != context_->dtype,
                OP_LOGE(context_->opName, "%s datatype should be same with hidden_states: %s, but got %s", name.c_str(),
                        DataTypeToSerialString(actualDtype).c_str(), DataTypeToSerialString(context_->dtype).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckDtypeConsistency() const
{
    if (CheckDtypeConsistencyHiddenStates(context_->wk.desc, WK_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyHiddenStates(context_->gate_weight.desc, GATE_WEIGHT_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyHiddenStates(context_->pooledKey.desc, POOLED_KEY_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckDimNumConsistency() const
{
    const auto& outputShape = context_->pooledKey.shape->GetStorageShape();
    const bool isBsh = context_->layout == LayoutType::LAYOUT_BSH;
    const uint32_t rank = isBsh ? KEY_POOL_NORM_DIM_NUM_3 : KEY_POOL_NORM_DIM_NUM_2;
    OP_CHECK_IF(outputShape.GetDimNum() != rank,
                OP_LOGE(context_->opName, "pooledKey rank must match hidden_states rank"), return ge::GRAPH_FAILED);
    const uint32_t capacity = isBsh ? (baseParams_->seqSize + baseParams_->cmpRatio - 1) / baseParams_->cmpRatio
                                    : std::min(baseParams_->tokenSize,
                                               baseParams_->tokenSize / baseParams_->cmpRatio + baseParams_->batchSize);
    OP_CHECK_IF(outputShape.GetDim(rank - 1) != baseParams_->headDim || outputShape.GetDim(rank - 2) != capacity ||
                    (isBsh && outputShape.GetDim(0) != baseParams_->batchSize),
                OP_LOGE(context_->opName, "pooledKey shape must use current-input capacity"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckBlockDimConstrain() const
{
    uint32_t minBlockNum = baseParams_->headDim / 64;  // 64 is the largest dBaseSize
    OP_CHECK_IF(aicNum_ < minBlockNum,
                OP_LOGE(context_->opName, "aicNum is %u, which should not be less than %u", aicNum_, minBlockNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KeyPoolNormTiling::CheckMultiParaConsistency() const
{
    if (CheckShapeConsistency() != ge::GRAPH_SUCCESS || CheckDtypeConsistency() != ge::GRAPH_SUCCESS ||
        CheckDimNumConsistency() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TileNoCache(gert::TilingContext* context, const KeyPoolNormContext& params)
{
    const auto& x = params.hidden_states.shape->GetStorageShape();
    const auto* rms = context->GetOptionalInputShape(RMS_NORM_WEIGHT_INPUT_INDEX);
    auto* data = context->GetTilingData<KeyPoolNormTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!data || !workspace || !params.platformInfo || !params.cmpRatio || *params.cmpRatio != 4 || !params.normEps ||
        !(*params.normEps > 0) || x.GetDimNum() != 3 || x.GetDim(2) != 128 || x.GetDim(0) <= 0 || x.GetDim(1) < 4 ||
        x.GetDim(0) > UINT32_MAX / 128 / x.GetDim(1) || params.seqLens.desc || params.dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    for (size_t index = 1; index <= 3; ++index) {
        const auto& shape = context->GetRequiredInputShape(index)->GetStorageShape();
        if (shape.GetDimNum() != 2 || shape.GetDim(0) != (index == 3 ? 4 : 128) || shape.GetDim(1) != 128 ||
            context->GetRequiredInputDesc(index)->GetDataType() != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
    }
    if (rms && (rms->GetStorageShape().GetDimNum() != 1 || rms->GetStorageShape().GetDim(0) != 128 ||
                context->GetOptionalInputDesc(RMS_NORM_WEIGHT_INPUT_INDEX)->GetDataType() != ge::DT_FLOAT)) {
        return ge::GRAPH_FAILED;
    }
    const auto& out = params.pooledKey.shape->GetStorageShape();
    if (out.GetDimNum() != 3 || out.GetDim(0) != x.GetDim(0) || out.GetDim(1) != x.GetDim(1) / 4 ||
        out.GetDim(2) != 128 || params.pooledKey.desc->GetDataType() != (rms ? ge::DT_BF16 : ge::DT_FLOAT)) {
        return ge::GRAPH_FAILED;
    }
    if (params.cos.desc) {
        OP_CHECK_IF(!rms || *params.rotaryMode != 1,
                    OP_LOGE(context->GetNodeName(), "RoPE requires RMSNorm and rotary_mode=1"),
                    return ge::GRAPH_FAILED);
        for (const auto* factor : {&params.cos, &params.sin}) {
            if (!factor->shape || factor->desc->GetDataType() != ge::DT_FLOAT) {
                return ge::GRAPH_FAILED;
            }
            const auto& shape = factor->shape->GetStorageShape();
            if (shape.GetDimNum() != 3 || shape.GetDim(0) != out.GetDim(0) || shape.GetDim(1) != out.GetDim(1) ||
                shape.GetDim(2) != 32) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    platform_ascendc::PlatformAscendC platform(params.platformInfo);
    uint32_t cores = platform.GetCoreNumAic();
    if (platform.GetCurNpuArch() != NpuArch::DAV_3510 || !cores) {
        return ge::GRAPH_FAILED;
    }
    auto& base = data->baseParams;
    base.seqSize = x.GetDim(1);
    base.tokenSize = x.GetDim(0) * (x.GetDim(1) / 4);
    base.normEps = *params.normEps;
    context->SetBlockDim(std::min(cores, (base.tokenSize + 3) / 4));
    context->SetTilingKey(GET_TPL_TILING_KEY(0, 3));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

CMP_EXTERN_C ge::graphStatus TilingKeyPoolNorm(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("KeyPoolNorm", "Context is nullptr."),
                return ge::GRAPH_FAILED);

    OP_LOGI("Getting Tiling");

    KeyPoolNormContext key_pool_normContext{};
    if (KeyPoolNormTiling::ConvertContext(*context, key_pool_normContext) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Error occurred while converting tilingContext to KeyPoolNorm context");
        return ge::GRAPH_FAILED;
    }
    const bool noCache = key_pool_normContext.stateCache.desc == nullptr;
    if ((key_pool_normContext.startPos.desc == nullptr) != noCache ||
        (key_pool_normContext.cacheBlockTable.desc == nullptr) != noCache) {
        return ge::GRAPH_FAILED;
    }
    if (noCache) {
        return TileNoCache(context, key_pool_normContext);
    }
    if (context->GetOptionalInputDesc(RMS_NORM_WEIGHT_INPUT_INDEX) || key_pool_normContext.cos.desc) {
        return ge::GRAPH_FAILED;
    }
    KeyPoolNormTiling key_pool_normTiling(&key_pool_normContext);
    KeyPoolNormTilingData* tilingData = context->GetTilingData<KeyPoolNormTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(key_pool_normContext.opName, "TilingData is nullptr."),
                return ge::GRAPH_FAILED);
    // 使用SyncAll，需要设置为batchmode模式，所有核同时启动，否则多流方式下执行可能会卡死
    context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    if (key_pool_normTiling.RunBigKernelTiling(tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(key_pool_normContext.tilingKey);
    context->SetBlockDim(key_pool_normContext.blockDim);
    OP_LOGI(key_pool_normContext.opName, "block dim: %u.", key_pool_normContext.blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForKeyPoolNorm(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FiKeyPoolNorm)
    .Tiling(TilingKeyPoolNorm)
    .TilingParse<KeyPoolNormCompileInfo>(TilingPrepareForKeyPoolNorm);
}  // namespace optiling
