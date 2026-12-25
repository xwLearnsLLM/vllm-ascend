#pragma once
#include "aclnn/aclnn_base.h"
#ifdef __cplusplus
extern "C" {
#endif
aclnnStatus aclnnHisparseFindEvictGetWorkspaceSize(
    const aclTensor *meta, const aclTensor *scores, const aclTensor *src, const aclTensor *dst,
    const aclTensor *counts, const aclTensor *source, const aclTensor *inverse, const aclTensor *tags,
    const aclTensor *empty, int64_t reserve, int64_t groupSize, int64_t kvBlockSize, uint64_t *size, aclOpExecutor **executor);
aclnnStatus aclnnHisparseFindEvict(void *workspace, uint64_t size, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
