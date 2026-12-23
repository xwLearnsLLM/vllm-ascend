#include "aclnn_hisparse_find_evict.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HisparseFindEvict);

static aclnnStatus HisparseFindEvict(
    const aclTensor *snapshot, const aclTensor *scoreKeys, const aclTensor *usedSlotBitmap,
    const aclTensor *missSrcIds, const aclTensor *missDstSlots, const aclTensor *missCounts,
    const aclTensor *cacheSlotsPool, const aclTensor *slotSrcPool, const aclTensor *rowState,
    const aclTensor *evictSlots, const aclTensor *evictCounts, aclOpExecutor *executor)
{
    L0_DFX(HisparseFindEvict, snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots,
           missCounts, cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts);

    // AI CPU serializes the original shape. Torch supplies flat allocation
    // sizes for storage, including for views of a larger backing tensor.
    for (const aclTensor *tensor : {snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots,
                                    missCounts, cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts}) {
        tensor->SetOriginalShape(tensor->GetViewShape());
    }
    static internal::AicpuTaskSpace space("HisparseFindEvict");
    // The same buffers must reach the kernel in both lists. In particular, never
    // materialize a contiguous copy of the Pool or allocate temporary outputs.
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparseFindEvict, OP_ATTR_NAMES(),
        OP_INPUT(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                 cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts),
        OP_OUTPUT(cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts), OP_ATTR());
}
}  // namespace l0op

extern "C" aclnnStatus aclnnHisparseFindEvictGetWorkspaceSize(
    const aclTensor *snapshot, const aclTensor *scoreKeys, const aclTensor *usedSlotBitmap,
    const aclTensor *missSrcIds, const aclTensor *missDstSlots, const aclTensor *missCounts,
    const aclTensor *cacheSlotsPool, const aclTensor *slotSrcPool, const aclTensor *rowState,
    const aclTensor *evictSlots, const aclTensor *evictCounts,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor || !snapshot || !scoreKeys || !usedSlotBitmap || !missSrcIds ||
        !missDstSlots || !missCounts || !cacheSlotsPool || !slotSrcPool || !rowState || !evictSlots || !evictCounts) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnHisparseFindEvict,
                   DFX_IN(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                          cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts),
                   DFX_OUT(cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts));
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (!uniqueExecutor.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto ret = l0op::HisparseFindEvict(snapshot, scoreKeys, usedSlotBitmap, missSrcIds, missDstSlots, missCounts,
                                     cacheSlotsPool, slotSrcPool, rowState, evictSlots, evictCounts,
                                     uniqueExecutor.get());
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHisparseFindEvict(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHisparseFindEvict);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

// The demand path shares the registered AICPU kernel with the pool ABI.
namespace l0op {
static aclnnStatus HisparseFindEvictDemand(
        const aclTensor *snapshot, const aclTensor *scores, const aclTensor *src, const aclTensor *dst,
        const aclTensor *counts, const aclTensor *source, const aclTensor *inverse, const aclTensor *tags,
        const aclTensor *empty, int64_t reserve,
        aclOpExecutor *executor)
{
    static internal::AicpuTaskSpace space("HisparseFindEvict");
    return ADD_TO_LAUNCHER_LIST_AICPU(
        HisparseFindEvict, OP_ATTR_NAMES({"reserve"}),
        OP_INPUT(snapshot, scores, src, dst, counts, source, inverse, tags),
        OP_OUTPUT(tags, empty),
        OP_ATTR(reserve));
}
}  // namespace l0op

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparseFindEvictDemandGetWorkspaceSize(
        const aclTensor *snapshot, const aclTensor *scores, const aclTensor *src, const aclTensor *dst,
        const aclTensor *counts, const aclTensor *source, const aclTensor *inverse, const aclTensor *tags,
        const aclTensor *empty, int64_t reserve,
        uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor) return ACLNN_ERR_INNER_NULLPTR;
    for (const aclTensor *t : {snapshot, scores, src, dst, counts, source, inverse, tags, empty}) {
        if (!t) return ACLNN_ERR_INNER_NULLPTR;
        t->SetOriginalShape(t->GetViewShape());
    }
    auto exec = CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto rc = l0op::HisparseFindEvictDemand(
        snapshot, scores, src, dst, counts, source, inverse, tags, empty, reserve, exec.get());
    if (rc != ACLNN_SUCCESS) return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnHisparseFindEvictDemand(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
