// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "aclnn/aclnn_base.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HisparsePreQLIH);

static aclnnStatus HisparsePreQLIH(const aclTensor* starts, const aclTensor* requests, const aclTensor* lengths,
                                   const aclTensor* states, const aclTensor* source, const aclTensor* resident,
                                   const aclTensor* hot, const aclTensor* projection, const aclTensor* tables,
                                   const aclTensor* valid, const aclTensor* ends, const aclTensor* tags,
                                   const aclTensor* inverse, const aclTensor* slots, const aclTensor* empty,
                                   const aclTensor* meta, int64_t pageStride, int64_t sourceWidth, int64_t sourceStride,
                                   int64_t residentWidth, int64_t residentStride, int64_t hotWidth, int64_t hotStride,
                                   int64_t block, int64_t nullPage, aclOpExecutor* executor)
{
    static internal::AicpuTaskSpace space("HisparsePreQLIH");
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparsePreQLIH,
        OP_ATTR_NAMES({"page_stride", "source_width", "source_stride", "resident_width", "resident_stride", "hot_width",
                       "hot_stride", "kv_block_size", "resident_hot_block_null_value"}),
        OP_INPUT(starts, requests, lengths, states, source, resident, hot, projection, tags),
        OP_OUTPUT(projection, tables, valid, ends, tags, inverse, slots, empty, meta),
        OP_ATTR(pageStride, sourceWidth, sourceStride, residentWidth, residentStride, hotWidth, hotStride, block,
                nullPage));
}
}  // namespace l0op

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparsePreQLIHGetWorkspaceSize(
    const aclTensor* starts, const aclTensor* requests, const aclTensor* lengths, const aclTensor* states,
    const aclTensor* source, const aclTensor* resident, const aclTensor* hot, const aclTensor* projection,
    const aclTensor* tables, const aclTensor* valid, const aclTensor* ends, const aclTensor* tags,
    const aclTensor* inverse, const aclTensor* slots, const aclTensor* empty, const aclTensor* meta, int64_t pageStride,
    int64_t sourceWidth, int64_t sourceStride, int64_t residentWidth, int64_t residentStride, int64_t hotWidth,
    int64_t hotStride, int64_t block, int64_t nullPage, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (!workspaceSize || !executor) return ACLNN_ERR_INNER_NULLPTR;
    for (const aclTensor* t : {starts, requests, lengths, states, source, resident, hot, projection, tables, valid,
                               ends, tags, inverse, slots, empty, meta}) {
        if (!t) return ACLNN_ERR_INNER_NULLPTR;
        t->SetOriginalShape(t->GetViewShape());
    }
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto rc = l0op::HisparsePreQLIH(starts, requests, lengths, states, source, resident, hot, projection, tables, valid,
                                    ends, tags, inverse, slots, empty, meta, pageStride, sourceWidth, sourceStride,
                                    residentWidth, residentStride, hotWidth, hotStride, block, nullPage, exec.get());
    if (rc != ACLNN_SUCCESS) return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparsePreQLIH(void* workspace,
                                                                                   uint64_t workspaceSize,
                                                                                   aclOpExecutor* executor,
                                                                                   aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
