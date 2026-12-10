/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include "aclnn_mixed_quant_flash_attn_metadata.h"

#include "../../../common/op_kernel/load_balance/load_balance_common.h"
#include "../../../mixed_quant_flash_attn/op_kernel/arch35/mixed_quant_flash_attn_tiling_data.h"
#include "acl/acl_rt.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"

using namespace op;
namespace {
OP_TYPE_REGISTER(FiMixedQuantFlashAttnMetadata);

bool VectorOf(const aclTensor* tensor, int64_t length)
{
    return tensor != nullptr && tensor->GetDataType() == op::DataType::DT_INT32 &&
           tensor->GetViewShape().GetDimNum() == 1 && tensor->GetViewShape().GetDim(0) == length;
}

template <typename ResKind>
uint32_t QueryThreadCoreCount(ResKind resKind, uint32_t fallbackCount)
{
    uint32_t count = 0;
    const aclError err = aclrtGetResInCurrentThread(resKind, &count);
    return (err == ACL_SUCCESS) ? count : fallbackCount;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnFiMixedQuantFlashAttnMetadata(
    void* workspaceAddr, uint64_t workspaceBytes, aclOpExecutor* opExecutor, aclrtStream rtStream)
{
    const aclnnStatus execStatus = CommonOpExecutorRun(workspaceAddr, workspaceBytes, opExecutor, rtStream);
    return execStatus;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnFiMixedQuantFlashAttnMetadataGetWorkspaceSize(
    const aclTensor* cuQ, const aclTensor* usedKv, const aclTensor* usedQ, int64_t heads, int64_t kvHeads, int64_t dim,
    int64_t maxQ, int64_t maxKv, int64_t mask, const char* layout, int64_t bnSplitMode, int64_t batch,
    const aclTensor* metadata, uint64_t* outWorkspaceSize, aclOpExecutor** outExecutor)
{
    const auto kvLayout = mixed_quant_flash_attn::ParseKvLayout(layout);
    CHECK_COND(batch > 0 && batch <= 65535 && heads > 0 && heads <= 256 && kvHeads > 0 && heads % kvHeads == 0 &&
                   heads / kvHeads <= 64 && mixed_quant_flash_attn::SupportedHeadDim(dim) && (mask == 0 || mask == 3) &&
                   kvLayout != mixed_quant_flash_attn::KvLayout::Invalid,
               ACLNN_ERR_PARAM_INVALID, "invalid metadata attributes");
    using load_balance::KernelSplitMode;
    CHECK_COND(bnSplitMode == static_cast<int64_t>(KernelSplitMode::BN2_S1G_S2) ||
                   bnSplitMode == static_cast<int64_t>(KernelSplitMode::BN1_S1_S2),
               ACLNN_ERR_PARAM_INVALID, "invalid bn_split_mode");
    CHECK_COND(VectorOf(cuQ, batch + 1) && VectorOf(usedKv, batch) && (usedQ == nullptr || VectorOf(usedQ, batch)) &&
                   metadata != nullptr && metadata->GetDataType() == op::DataType::DT_INT32,
               ACLNN_ERR_PARAM_INVALID, "invalid metadata tensors");
    const auto& shape = metadata->GetViewShape();
    const auto capacity = mixed_quant_flash_attn::ScheduleCapacity(batch, heads);
    CHECK_COND(capacity <= INT32_MAX && shape.GetDimNum() == 2 && shape.GetDim(0) == 1 && shape.GetDim(1) == capacity,
               ACLNN_ERR_PARAM_INVALID, "invalid metadata capacity");
    const op::PlatformInfo& platform = op::GetCurrentPlatformInfo();
    const uint32_t cube = QueryThreadCoreCount(ACL_RT_DEV_RES_CUBE_CORE, platform.GetCubeCoreNum());
    const uint32_t vector = QueryThreadCoreCount(ACL_RT_DEV_RES_VECTOR_CORE, platform.GetVectorCoreNum());
    CHECK_COND(mixed_quant_flash_attn::HasMixedCoreRatio(cube, vector), ACLNN_ERR_PARAM_INVALID,
               "KERNEL_TYPE_MIX_AIC_1_2 requires one cube core per two vector cores");
    auto execHolder = CREATE_EXECUTOR();
    auto* rawExec = execHolder.get();
    CHECK_RET(rawExec != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    const auto status = [&](aclOpExecutor* executor) {
        static internal::AicpuTaskSpace space("FiMixedQuantFlashAttnMetadata");
        return ADD_TO_LAUNCHER_LIST_AICPU(
            FiMixedQuantFlashAttnMetadata,
            OP_ATTR_NAMES({"num_heads_q", "num_heads_kv", "max_seqlen_q", "max_seqlen_kv", "mask_mode", "batch_size",
                           "capacity", "has_used_q", "cube_cores", "vector_cores", "bn_split_mode", "head_dim",
                           "kv_layout"}),
            OP_INPUT(cuQ, usedKv, usedQ), OP_OUTPUT(metadata),
            OP_ATTR(heads, kvHeads, maxQ, maxKv, mask, batch, capacity, static_cast<int64_t>(usedQ != nullptr),
                    static_cast<int64_t>(cube), static_cast<int64_t>(vector), bnSplitMode, dim,
                    static_cast<int64_t>(kvLayout)));
    }(rawExec);
    if (status != ACLNN_SUCCESS) {
        OP_LOGE(status, "Failed to register FiMixedQuantFlashAttnMetadata AICPU task");
        return status;
    }
    const uint64_t requiredBytes = rawExec->GetWorkspaceSize();
    execHolder.ReleaseTo(outExecutor);
    *outWorkspaceSize = requiredBytes;
    return ACLNN_SUCCESS;
}
