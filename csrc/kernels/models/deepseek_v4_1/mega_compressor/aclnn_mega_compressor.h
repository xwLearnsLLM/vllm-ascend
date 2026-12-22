#ifndef FLASHINFER_ACLNN_MEGA_COMPRESSOR_H
#define FLASHINFER_ACLNN_MEGA_COMPRESSOR_H

#include <aclnn/aclnn_base.h>

#ifdef __cplusplus
extern "C" {
#endif

// Register the matching FiMegaCompressor package before the first ACL call.
// For T>0 the Compressor inputs must select token-aligned TH inference.
// Cache metadata and device-resident indices follow the component contracts:
// views are writable and non-overlapping, and each slot is valid and unique
// or is [-1,-1]. Mutable tensors must not overlap any other argument.
ACL_FUNC_VISIBILITY aclnnStatus aclnnFiMegaCompressorGetWorkspaceSize(
    const aclTensor* x, const aclTensor* qr, const aclTensor* wqBNz, const aclTensor* wqBScale, const aclTensor* wW,
    const aclTensor* sin, const aclTensor* cos, const aclTensor* wkv, const aclTensor* wgate, aclTensor* state,
    const aclTensor* gamma, const aclTensor* wK, const aclTensor* gammaK, const aclTensor* cacheIndex, aclTensor* key,
    aclTensor* scale, aclTensor* longKv, const aclTensor* blockTable, const aclTensor* cuSeqlens,
    const aclTensor* seqused, const aclTensor* startPos, const aclTensor* ape, int64_t cmpRatio, int64_t coff,
    int64_t cacheMode, bool gradEnabled, double softmaxScale, double normEps, const aclTensor* q,
    const aclTensor* qDescale, const aclTensor* weights, uint64_t* workspaceSize, aclOpExecutor** executor);
ACL_FUNC_VISIBILITY aclnnStatus aclnnFiMegaCompressor(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif
