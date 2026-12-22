/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "arch22/compressor_kernel_perf.h"
#include "arch22/compressor_kernel_full_load.h"
#else
#error "Compressor Ascend C requires arch22"
#endif

using namespace Compressor;

template <uint8_t XLayout, uint8_t XDType, uint8_t Coff, uint8_t CacheMode, uint8_t TemplateId, uint8_t GradEnabled>
__global__ __aicore__ void compressor(__gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate,
                                      __gm__ uint8_t* stateCache, __gm__ uint8_t* normWeight, __gm__ uint8_t* ape,
                                      __gm__ uint8_t* stateBlockTable, __gm__ uint8_t* cuSeqlens,
                                      __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos, __gm__ uint8_t* cmpKvOut,
                                      __gm__ uint8_t* stateCacheOut, __gm__ uint8_t* softmaxScoreOut,
                                      __gm__ uint8_t* kvOut, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(optiling::CompressorTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if constexpr (static_cast<TEMPLATE_ID>(TemplateId) == TEMPLATE_ID::EMPTY_X) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(optiling::CompressorTilingData, tilingData, tiling);
    TPipe pipe;
    using Config = COMPType<static_cast<X_LAYOUT>(XLayout), static_cast<X_DTYPE>(XDType), static_cast<COFF>(Coff),
                            static_cast<CACHE_MODE>(CacheMode), static_cast<GRAD_ENABLED>(GradEnabled)>;
    using Kernel = std::conditional_t<static_cast<TEMPLATE_ID>(TemplateId) == TEMPLATE_ID::FULL_LOAD,
                                      CompressorKernelFullLoad<Config>, CompressorKernelPerf<Config>>;
    Kernel op(&pipe, &tilingData);
    op.Init(x, wKv, wGate, stateCache, normWeight, ape, stateBlockTable, cuSeqlens, seqUsed, startPos, cmpKvOut,
            softmaxScoreOut, kvOut, workspace);
    op.Process();
}
