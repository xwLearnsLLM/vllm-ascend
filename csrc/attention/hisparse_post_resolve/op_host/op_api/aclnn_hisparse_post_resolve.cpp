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
OP_TYPE_REGISTER(HisparsePostResolve);

static aclnnStatus HisparsePostResolve(
    const aclTensor *mask, const aclTensor *src, const aclTensor *dst, const aclTensor *counts,
    const aclTensor *source, const aclTensor *tags, const aclTensor *lru, aclOpExecutor *executor)
{
    static internal::AicpuTaskSpace space("HisparsePostResolve");
    return ADD_TO_LAUNCHER_LIST_AICPU(HisparsePostResolve, OP_ATTR_NAMES({"page_size"}),
        OP_INPUT(mask, src, dst, counts, source, tags, lru), OP_OUTPUT(tags, lru), OP_ATTR(int64_t(128)));
}
}  // namespace l0op

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparsePostResolveGetWorkspaceSize(
    const aclTensor *mask, const aclTensor *src, const aclTensor *dst, const aclTensor *counts,
    const aclTensor *source, const aclTensor *tags, const aclTensor *lru,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor) return ACLNN_ERR_INNER_NULLPTR;
    for (const aclTensor *t : {mask, src, dst, counts, source, tags, lru}) {
        if (!t) return ACLNN_ERR_INNER_NULLPTR;
        t->SetOriginalShape(t->GetViewShape());
    }
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto rc = l0op::HisparsePostResolve(mask, src, dst, counts, source, tags, lru, exec.get());
    if (rc != ACLNN_SUCCESS) return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparsePostResolve(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
