/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Adapted from vllm-ascend c47d861a, attention/key_pool.
#include "arch35/key_pool_norm_kernel.h"
#include "arch35/key_pool_norm_kernel_full_load.h"
#include "no_cache.h"

using namespace KeyPoolNorm;

#define INVOKE_KEY_POOL_NORM_GENERAL_OP_IMPL(templateClass, ...)                                                  \
    do {                                                                                                          \
        templateClass<COMPType<__VA_ARGS__>> op(&pipe, tilingData);                                               \
        op.Init(hidden_states, wk, gateWeight, stateCache, ape, cacheBlockTable, seqLens, startPos, pooledKeyOut, \
                workspace);                                                                                       \
        op.Process();                                                                                             \
    } while (0)

template <uint8_t HiddenStatesLayout, uint8_t TemplateId>
__global__ __aicore__ void fi_key_pool_norm(__gm__ uint8_t* hidden_states, __gm__ uint8_t* wk,
                                            __gm__ uint8_t* gateWeight, __gm__ uint8_t* ape, __gm__ uint8_t* stateCache,
                                            __gm__ uint8_t* cacheBlockTable, __gm__ uint8_t* startPos,
                                            __gm__ uint8_t* cos, __gm__ uint8_t* sin, __gm__ uint8_t* seqLens,
                                            __gm__ uint8_t* rmsWeight, __gm__ uint8_t* pooledKeyOut,
                                            __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(optiling::KeyPoolNormTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    if constexpr (static_cast<TEMPLATE_ID>(TemplateId) == TEMPLATE_ID::EMPTY_HIDDEN_STATES) {
        return;
    }

    if constexpr (TemplateId == 3) {
        // The cache-free path only needs three scalars, not the per-core split table.
        const __gm__ auto* p = reinterpret_cast<const __gm__ optiling::KeyPoolNormBaseParams*>(tiling);
        AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC, 0, 4096);
        if ASCEND_IS_AIC {
            NoCache::Project(hidden_states, wk, gateWeight, ub, p->seqSize, p->tokenSize);
        } else {
            NoCache::PoolAndStore(ub, ape, rmsWeight, cos, sin, pooledKeyOut, p->tokenSize, p->normEps);
        }
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(optiling::KeyPoolNormTilingData, tilingDataIn, tiling);
    const optiling::KeyPoolNormTilingData* __restrict tilingData = &tilingDataIn;
    TPipe pipe;
    constexpr auto hiddenStatesLayout = static_cast<HIDDEN_STATES_LAYOUT>(HiddenStatesLayout);
    // The operator compiler provides the actual C++ input type.  Keep it out
    // of tiling keys so each data type shares the same shape/layout schedule.
    if constexpr (IsSameType<DTYPE_HIDDEN_STATES, float>::value) {
        INVOKE_KEY_POOL_NORM_GENERAL_OP_IMPL(KeyPoolNormKernel, hiddenStatesLayout, DTYPE_HIDDEN_STATES);
    } else if constexpr (static_cast<TEMPLATE_ID>(TemplateId) == TEMPLATE_ID::FULL_LOAD) {
        INVOKE_KEY_POOL_NORM_GENERAL_OP_IMPL(KeyPoolNormKernelFullLoad, hiddenStatesLayout, DTYPE_HIDDEN_STATES);
    } else {
        INVOKE_KEY_POOL_NORM_GENERAL_OP_IMPL(KeyPoolNormKernel, hiddenStatesLayout, DTYPE_HIDDEN_STATES);
    }
}
