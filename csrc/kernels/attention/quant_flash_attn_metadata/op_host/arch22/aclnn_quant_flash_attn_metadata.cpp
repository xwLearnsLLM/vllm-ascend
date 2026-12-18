/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../op_api/aclnn_quant_flash_attn_metadata.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

#include <string_view>

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FiQuantFlashAttnMetadata);

aclError LaunchInt8Metadata(const aclTensor* cuSeqlensQ, const aclTensor* sequsedQ, const aclTensor* sequsedKv,
                            const aclTensor* metadata, int64_t batch, int64_t numHeadsQ, int64_t numHeadsKv,
                            int64_t headDim, const char* layoutKv, int64_t maskMode, int64_t maxSeqlenQ,
                            int64_t maxSeqlenKv, uint32_t aic, aclOpExecutor* executor)
{
    static internal::AicpuTaskSpace space("FiQuantFlashAttnMetadata");
    return ADD_TO_LAUNCHER_LIST_AICPU(
        FiQuantFlashAttnMetadata,
        OP_ATTR_NAMES({"batch_size", "num_heads_q", "num_heads_kv", "head_dim", "layout_kv", "mask_mode",
                       "max_seqlen_q", "max_seqlen_kv", "aic_core_num"}),
        OP_INPUT(cuSeqlensQ, sequsedQ, sequsedKv), OP_OUTPUT(metadata),
        OP_ATTR(batch, numHeadsQ, numHeadsKv, headDim, layoutKv, maskMode, maxSeqlenQ, maxSeqlenKv,
                static_cast<int64_t>(aic)));
}
}  // namespace l0op

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnFiQuantFlashAttnMetadataGetWorkspaceSize(
    const aclTensor* cuSeqlensQ, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKv, int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
    int64_t numHeadsKv, int64_t headDim, int64_t headDimV, int64_t quantMode, int64_t maskMode, int64_t winLeft,
    int64_t winRight, const char* layoutQ, const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
    bool isGradEnabled, const aclTensor* metadata, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFiQuantFlashAttnMetadata,
                   DFX_IN(cuSeqlensQ, cuSeqlensKvOptional, sequsedQOptional, sequsedKv, batchSize, maxSeqlenQ,
                          maxSeqlenKv, numHeadsQ, numHeadsKv, headDim, headDimV, quantMode, maskMode, winLeft, winRight,
                          layoutQ, layoutQDescale, layoutKv, layoutOut, isGradEnabled),
                   DFX_OUT(metadata));
    if (cuSeqlensQ == nullptr || sequsedKv == nullptr || metadata == nullptr || layoutKv == nullptr ||
        layoutQ == nullptr || layoutQDescale == nullptr || layoutOut == nullptr || workspaceSize == nullptr ||
        executor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (cuSeqlensKvOptional != nullptr || quantMode != 12 || headDimV != headDim || isGradEnabled || winLeft != -1 ||
        winRight != -1 || std::string_view(layoutQ) != "TND" || std::string_view(layoutQDescale) != "NT" ||
        std::string_view(layoutOut) != "TND") {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto &cuShape = cuSeqlensQ->GetViewShape(), &kvShape = sequsedKv->GetViewShape();
    const auto& outShape = metadata->GetViewShape();
    const std::string_view layout(layoutKv);
    if (cuShape.GetDimNum() != 1 || kvShape.GetDimNum() != 1 || outShape.GetDimNum() != 2 || outShape.GetDim(0) != 2 ||
        outShape.GetDim(1) != 4096 || cuSeqlensQ->GetDataType() != DataType::DT_INT32 ||
        sequsedKv->GetDataType() != DataType::DT_INT32 || metadata->GetDataType() != DataType::DT_INT32 ||
        numHeadsKv <= 0 || numHeadsQ <= 0 || numHeadsQ > INT32_MAX || numHeadsQ % numHeadsKv != 0 || headDim <= 0 ||
        headDim > 256 || (layout != "PA_NZ" && layout != "PA_BNBD" && layout != "PA_BBND") ||
        (maskMode != 0 && maskMode != 3) || maxSeqlenQ < -1 || maxSeqlenQ == 0 || maxSeqlenQ > INT32_MAX ||
        maxSeqlenKv < -1 || maxSeqlenKv == 0 || maxSeqlenKv > INT32_MAX) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t batch = kvShape.GetDim(0);
    if (batch <= 0 || batch > 256 || batchSize != batch || cuShape.GetDim(0) != batch + 1) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (sequsedQOptional != nullptr) {
        const auto& qShape = sequsedQOptional->GetViewShape();
        if (qShape.GetDimNum() != 1 || qShape.GetDim(0) != batch ||
            sequsedQOptional->GetDataType() != DataType::DT_INT32) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    auto unique = CREATE_EXECUTOR();
    CHECK_RET(unique.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    uint32_t aic = 0;
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &aic) != ACL_SUCCESS) {
        aic = GetCurrentPlatformInfo().GetCubeCoreNum();
    }
    const auto status =
        l0op::LaunchInt8Metadata(cuSeqlensQ, sequsedQOptional, sequsedKv, metadata, batch, numHeadsQ, numHeadsKv,
                                 headDim, layoutKv, maskMode, maxSeqlenQ, maxSeqlenKv, aic, unique.get());
    CHECK_RET(status == ACL_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = unique->GetWorkspaceSize();
    unique.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnFiQuantFlashAttnMetadata(void* workspace,
                                                                                            uint64_t workspaceSize,
                                                                                            aclOpExecutor* executor,
                                                                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFiQuantFlashAttnMetadata);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
