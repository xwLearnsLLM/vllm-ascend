// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "aclnn/aclnn_base.h"
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) aclnnStatus aclnnHisparsePreQLIHGetWorkspaceSize(
    const aclTensor* starts, const aclTensor* requests, const aclTensor* lengths, const aclTensor* states,
    const aclTensor* source, const aclTensor* resident, const aclTensor* hot, const aclTensor* projection,
    const aclTensor* tables, const aclTensor* valid, const aclTensor* ends, const aclTensor* tags,
    const aclTensor* inverse, const aclTensor* slots, const aclTensor* empty, const aclTensor* meta, int64_t pageStride,
    int64_t sourceWidth, int64_t sourceStride, int64_t residentWidth, int64_t residentStride, int64_t hotWidth,
    int64_t hotStride, int64_t kvBlockSize, int64_t residentHotBlockNullValue, uint64_t* workspaceSize,
    aclOpExecutor** executor);
__attribute__((visibility("default"))) aclnnStatus aclnnHisparsePreQLIH(void* workspace, uint64_t workspaceSize,
                                                                        aclOpExecutor* executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
