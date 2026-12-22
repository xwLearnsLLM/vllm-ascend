/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_pool_tiling.h
 * \brief
 */

#ifndef MEGA_POOL_TILING_H
#define MEGA_POOL_TILING_H
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

const uint32_t CMP_MAX_AIC_CORE_NUM = 24;
// Deterministic mode fixes D partitioning and the Cube accumulation order.
constexpr uint32_t BATCH_CONSISTENCY = 3;
constexpr uint32_t CMP_RMS_NORM_WIDTH = 512;
constexpr uint32_t CMP_RMS_NORM_TMP_BYTES = 32U * 1024U;
constexpr float CMP_RMS_NORM_EPSILON = 1.0e-6F;

namespace optiling {

// 1. 基础参数结构体
struct MegaPoolBaseParams {
    uint32_t batchSize = 0;   // batch size（批大小）
    uint32_t hiddenSize = 0;  // hidden size（隐藏层大小）
    uint32_t tokenSize = 0;
    uint32_t headDim = 0;               // head size of kv
    uint32_t cmpRatio = 2;              // Compress ratio
    uint32_t usedCoreNum = 0;           // 使用核数
    uint64_t stateCacheStrideDim0 = 0;  // stateCache第0维的stride
    uint32_t batchConsistency = 0;      // batch一致性等级(aclrtSetSysParamOpt ACL_OPT_DETERMINISTIC)
};

struct MegaPoolWorkspaceParams {
    uint32_t dbWorkspaceRatio = 1;
    uint64_t stateCacheSnapshotOffset = 0;
    uint64_t stateCacheSnapshotSize = 0;
};

struct MegaPoolRmsNormParams {
    AscendC::tiling::RmsNormTiling tiling;
    uint32_t tmpBufferSize = 0;
    uint32_t width = CMP_RMS_NORM_WIDTH;
    float epsilon = CMP_RMS_NORM_EPSILON;
};

struct MegaPoolTilingData {
    MegaPoolBaseParams baseParams;
    uint32_t blockSize;
    uint32_t mBaseSize;
    MegaPoolWorkspaceParams workspaceParams;
    MegaPoolRmsNormParams rmsNormParams;
};
}  // namespace optiling

#endif  // MEGA_POOL_TILING_H
