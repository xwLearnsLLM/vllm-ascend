// SPDX-License-Identifier: Apache-2.0
#include "aclnn/aclnn_base.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HisparseEvictSlots);

static aclnnStatus HisparseEvictSlots(
        const aclTensor *meta, const aclTensor *scores, const aclTensor *src, const aclTensor *dst,
        const aclTensor *counts, const aclTensor *source, const aclTensor *inverse, const aclTensor *tags,
        const aclTensor *empty, int64_t reserve, int64_t groupSize,
        aclOpExecutor *executor)
{
    static internal::AicpuTaskSpace space("HisparseEvictSlots");
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparseEvictSlots, OP_ATTR_NAMES({"reserve", "group_size"}),
        OP_INPUT(meta, scores, src, dst, counts, source, inverse, tags),
        OP_OUTPUT(tags, empty),
        OP_ATTR(reserve, groupSize));
}
}  // namespace l0op

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparseEvictSlotsGetWorkspaceSize(
        const aclTensor *meta, const aclTensor *scores, const aclTensor *src, const aclTensor *dst,
        const aclTensor *counts, const aclTensor *source, const aclTensor *inverse, const aclTensor *tags,
        const aclTensor *empty, int64_t reserve, int64_t groupSize,
        uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor) return ACLNN_ERR_INNER_NULLPTR;
    for (const aclTensor *t : {meta, scores, src, dst, counts, source, inverse, tags, empty}) {
        if (!t) return ACLNN_ERR_INNER_NULLPTR;
        t->SetOriginalShape(t->GetViewShape());
    }
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto rc = l0op::HisparseEvictSlots(
        meta, scores, src, dst, counts, source, inverse, tags, empty, reserve, groupSize, exec.get());
    if (rc != ACLNN_SUCCESS) return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparseEvictSlots(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
