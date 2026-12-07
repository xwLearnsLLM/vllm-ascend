/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "aclnn/aclnn_base.h"

extern "C" aclnnStatus aclnnFiQuantFlashAttnInt8MetadataGetWorkspaceSize(
    const aclTensor* cuSeqlensQ, const aclTensor* sequsedQOptional, const aclTensor* sequsedKv, int64_t numHeadsQ,
    int64_t numHeadsKv, int64_t headDim, const char* layoutKv, int64_t maskMode, int64_t maxSeqlenQ,
    int64_t maxSeqlenKv, const aclTensor* metadata, uint64_t* workspaceSize, aclOpExecutor** executor);
extern "C" aclnnStatus aclnnFiQuantFlashAttnInt8Metadata(void* workspace, uint64_t workspaceSize,
                                                         aclOpExecutor* executor, aclrtStream stream);
