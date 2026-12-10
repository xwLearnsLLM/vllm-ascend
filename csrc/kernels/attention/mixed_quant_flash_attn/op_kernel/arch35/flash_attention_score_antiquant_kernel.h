/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_antiquant_kernel.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_ANTIQUANT_KERNEL_H_
#define FLASH_ATTENTION_SCORE_ANTIQUANT_KERNEL_H_

const int CV_L1_EVENT[2] = {0, 1};
const int CV_MM1RES_EVENT[2] = {2, 3};
const int CV_MM2RES_EVENT[2] = {4, 5};

const int VC_L1_EVENT[2] = {6, 7};
const int VC_MM1RES_EVENT[2] = {8, 9};
const int VC_MM2RES_EVENT[2] = {10, 15};

#include "../../../common/op_kernel/arch35/util_regbase.h"

#include "../../../common/op_kernel/matmul.h"

#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "kernel_operator.h"
#include "flash_attention_score_antiquant_block_vec.h"
#include "flash_attention_score_antiquant_block_cube.h"
#include "../../../common/op_kernel/arch35/pse_arch35.h"
#include "../../../common/op_kernel/arch35/attenmask_arch35.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using matmul::MatmulType;

namespace BaseApi {
template <typename AntiquantCubeBlockType, typename AntiquantVecBlockType>
class FlashAttentionScoreAntiquantKernel {
public:
    /*Template Variable*/
    ARGS_TRAITS_ANTIQUANT;
    /*Compile Variable*/
    static constexpr uint32_t s1BaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t mm2LeftSize = s1BaseSize * s2BaseSize * sizeof(Q_T);
    static constexpr uint32_t dTemplateAlign64 = Align64FuncAntiquantup((uint16_t)dVTemplateType);
    static constexpr uint32_t kvAntiquantResSize = s2BaseSize * dTemplateAlign64 * sizeof(Q_T);
    static constexpr uint32_t mm1ResultSize = s1BaseSize / CV_RATIO * s2BaseSize * sizeof(T);
    static constexpr uint32_t mm2ResultSize = s1BaseSize / CV_RATIO * dTemplateAlign64 * sizeof(T);
    __aicore__ inline FlashAttentionScoreAntiquantKernel(){};
    /*Public Function*/
    __aicore__ inline void InitBuffer();
    __aicore__ inline void UninitBuffer();
    __aicore__ inline void ComputeBmm1Tail(RunInfo<isInfer>& runInfo, RunParamStr<isInfer>& runParam);

    /*Public Variable*/
    ConstInfo<isInfer, hasRope> constInfo;
    AttenMaskInfo attenMaskInfo;
    TPipe* pipe;
    BufferManager<BufferType::L1> l1BufferManager;
    BuffersPolicyDB<BufferType::L1> mm2AL1Buffers;
    BuffersPolicyDB<BufferType::L1> kvAntiquantRes;
    TBuf<TPosition::VECIN> bmm1ResBuf[2];
    TBuf<TPosition::VECIN> bmm2ResBuf[2];
    /* Block */
    AntiquantCubeBlockType cubeBlock;
    AntiquantVecBlockType vecBlock;
    /*GM*/
    GlobalTensor<KV_T> keyGm;
    int32_t aicIdx;
};

template <typename AntiquantCubeBlockType, typename AntiquantVecBlockType>
__aicore__ inline void FlashAttentionScoreAntiquantKernel<AntiquantCubeBlockType, AntiquantVecBlockType>::InitBuffer()
{
    /*Init Cube and Vec Common L1 Buffer*/
    l1BufferManager.Init(pipe, 524288);  // 524288 is 512 * 1024
    mm2AL1Buffers.Init(l1BufferManager, mm2LeftSize);
    kvAntiquantRes.Init(l1BufferManager, kvAntiquantResSize);
    /*Init Cube and Vec Common UB Buffer*/
    this->pipe->InitBuffer(this->bmm1ResBuf[0], mm1ResultSize);
    this->pipe->InitBuffer(this->bmm1ResBuf[1], mm1ResultSize);
    this->pipe->InitBuffer(this->bmm2ResBuf[0], mm2ResultSize);
    this->pipe->InitBuffer(this->bmm2ResBuf[1], mm2ResultSize);
    if ASCEND_IS_AIC {
        /*Init Cube Local Buffer*/
        this->cubeBlock.InitLocalBuffer();
        this->cubeBlock.SetCrossCoreFlag();
    } else {
        /*Init Vec Local Buffer*/
        this->vecBlock.InitLocalBuffer(this->constInfo);
        this->vecBlock.SetCrossCoreFlag();
    }
}

template <typename AntiquantCubeBlockType, typename AntiquantVecBlockType>
__aicore__ inline void FlashAttentionScoreAntiquantKernel<AntiquantCubeBlockType, AntiquantVecBlockType>::UninitBuffer()
{
    mm2AL1Buffers.Uninit(l1BufferManager);
    kvAntiquantRes.Uninit(l1BufferManager);
    if ASCEND_IS_AIC {
        this->cubeBlock.UninitLocalBuffer();
        this->cubeBlock.WaitCrossCoreFlag();
    } else {
        this->vecBlock.WaitCrossCoreFlag();
    }
}

template <typename AntiquantCubeBlockType, typename AntiquantVecBlockType>
__aicore__ inline void
FlashAttentionScoreAntiquantKernel<AntiquantCubeBlockType, AntiquantVecBlockType>::ComputeBmm1Tail(
    RunInfo<isInfer>& runInfo, RunParamStr<isInfer>& runParam)
{
    // ------------------------S1 Base Related---------------------------
    runInfo.s1RealSize = runParam.s1RealSize;
    runInfo.s1RealSizeAlign32 = runParam.s1RealSizeAlign32;
    runInfo.halfS1RealSize = runParam.halfS1RealSize;
    runInfo.firstHalfS1RealSize = runParam.firstHalfS1RealSize;

    runInfo.vec2S1BaseSize = runInfo.halfS1RealSize;

    // ------------------------S2 Base Related----------------------------
    runInfo.s2RealSize = s2BaseSize;
    runInfo.s2AlignedSize = runInfo.s2RealSize;
    if (runInfo.s2StartIdx + (runInfo.s2LoopCount + 1) * runInfo.s2RealSize > runInfo.s2EndIdx) {
        runInfo.s2RealSize = runInfo.s2EndIdx - runInfo.s2LoopCount * runInfo.s2RealSize - runInfo.s2StartIdx;
        runInfo.s2AlignedSize = Align(runInfo.s2RealSize);
    }
}

}  // namespace BaseApi
#endif
