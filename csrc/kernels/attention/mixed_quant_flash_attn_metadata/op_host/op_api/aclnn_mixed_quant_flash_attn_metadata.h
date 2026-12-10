#ifndef ACLNN_FI_MIXED_QUANT_FLASH_ATTN_METADATA_H
#define ACLNN_FI_MIXED_QUANT_FLASH_ATTN_METADATA_H
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif
aclnnStatus aclnnFiMixedQuantFlashAttnMetadataGetWorkspaceSize(const aclTensor* cuSeqlensQ, const aclTensor* sequsedKv,
                                                               const aclTensor* sequsedQOptional, int64_t numHeadsQ,
                                                               int64_t numHeadsKv, int64_t headDim, int64_t maxSeqlenQ,
                                                               int64_t maxSeqlenKv, int64_t maskMode,
                                                               const char* layoutKv, int64_t bnSplitMode,
                                                               int64_t batchSize, const aclTensor* metadata,
                                                               uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnFiMixedQuantFlashAttnMetadata(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                               aclrtStream stream);
#ifdef __cplusplus
}
#endif

#endif
