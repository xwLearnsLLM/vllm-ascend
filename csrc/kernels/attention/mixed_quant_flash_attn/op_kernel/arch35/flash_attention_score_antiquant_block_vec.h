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
 * \file flash_attention_score_antiquant_block_vec.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_ANTIQUANT_BLOCK_VEC_BASE_H_
#define FLASH_ATTENTION_SCORE_ANTIQUANT_BLOCK_VEC_BASE_H_
#include "../../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz.h"
#include "../../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#include "../../../common/op_kernel/arch35/vf/vf_flash_decode_arch35.h"
#include "flash_attention_score_antiquant_processor.h"
#include "../../../common/op_kernel/arch35/util_regbase.h"
using namespace FaVectorApi;
#include "mixed_quant_flash_attn_tiling_data.h"

namespace BaseApi {
// S1G results are contiguous within each token's KV group in TND.
template <int32_t HeadDim, typename Output>
__aicore__ inline void CopyGroupedOutput(GlobalTensor<Output>& dst, const LocalTensor<Output>& src, int64_t heads,
                                         int64_t start, int64_t firstRow, int64_t firstHead, int64_t group,
                                         int32_t rows)
{
    for (int32_t copied = 0; copied < rows;) {
        const int64_t row = firstRow + copied;
        const int64_t headInGroup = row % group;
        const int32_t count = Min(rows - copied, static_cast<int32_t>(group - headInGroup));
        const int64_t token = start + row / group;
        const int64_t offset = (token * heads + firstHead + headInGroup) * HeadDim;
        DataCopyPad(dst[offset], src[copied * HeadDim],
                    DataCopyExtParams{1, static_cast<uint32_t>(count * HeadDim * sizeof(Output)), 0, 0, 0});
        copied += count;
    }
}

__aicore__ inline void CopyGroupedLse(GlobalTensor<float>& dst, const LocalTensor<float>& src, int64_t tokens,
                                      int64_t start, int64_t firstRow, int64_t firstHead, int64_t group, int32_t rows)
{
    for (int32_t i = 0; i < rows; ++i) {
        const int64_t row = firstRow + i;
        const int64_t token = start + row / group;
        const int64_t head = firstHead + row % group;
        DataCopyPad(dst[head * tokens + token], src[i * mixed_quant_flash_attn::kLseAlign],
                    DataCopyExtParams{1, sizeof(float), 0, 0, 0});
    }
}

__aicore__ inline constexpr uint16_t Align64FuncAntiquantup(uint16_t data)
{
    return (data + ADD_NUM_63) >> SHIFT_NUM_6 << SHIFT_NUM_6;
}

#define MIXED_QUANT_VEC_TEMPLATE                                               \
    template <mixed_quant_flash_attn::KvLayout KvLayoutType,                   \
              ANTIQUANT_CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TEMPLATE_TYPE_NODEF) \
                  ANTIQUANT_CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TEMPLATE_CONST_NODEF) bool end>
#define MIXED_QUANT_VEC_TEMPLATE_ARGS KvLayoutType, ANTIQUANT_TEMPLATE_ARGS

template <mixed_quant_flash_attn::KvLayout KvLayoutType,
          ANTIQUANT_CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TYPE_PARAM)
              ANTIQUANT_CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_CONST_PARAM) bool end = true>
class FABlockVecAntiquant {
public:
    /*Compile Static Variable*/
    static constexpr uint32_t s1BaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t vec1ScmBlockTrue = s1BaseSize * (16 / 2);
    static constexpr uint32_t vec1Srcstride = (s1BaseSize / CV_RATIO) + 1;
    static constexpr uint32_t dTemplateAlign64 = Align64FuncAntiquantup((uint16_t)dVTemplateType);
    static constexpr uint32_t BUFFER_SIZE_BYTE_5K_ANTIQUANT = 5120;  // 5K deal the tail
    static constexpr uint32_t attenMaskSize = s1BaseSize / CV_RATIO * s2BaseSize * 1;
    static constexpr uint32_t kvInputSize = dTemplateAlign64 * s2BaseSize / 4;
    static constexpr uint32_t kvOutSize = mixed_quant_flash_attn::KvOutputBufferBytes(dTemplateAlign64, s2BaseSize);
    static constexpr uint32_t stage1OutQueSize = (s1BaseSize / CV_RATIO + 1) * s2BaseSize * sizeof(Q_T);
    static constexpr uint32_t stage2OutQueSize = s1BaseSize / CV_RATIO * dTemplateAlign64 * sizeof(T);
    /*Public Function*/
    __aicore__ inline void SetPartialWorkspace(GM_ADDR workspace)
    {
        partialWorkspaceGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    }
    __aicore__ inline LocalTensor<float> AllocReductionScratch()
    {
        if constexpr (kQueuedAntiquant) {
            return antiquantBuffers.AllocScratch();
        } else {
            antiquantBuffers.WaitForResults();
            return antiquantBuffers.output.template Get<float>();
        }
    }
    __aicore__ inline void FreeReductionScratch(LocalTensor<float>& scratch)
    {
        if constexpr (kQueuedAntiquant) {
            antiquantBuffers.FreeScratch(scratch);
        } else {
            antiquantBuffers.ReturnResultCredits();
        }
    }
    __aicore__ inline void CopyPartialStats(int32_t partialRow, int32_t rows, LocalTensor<float>& sumUb,
                                            LocalTensor<float>& maxUb);

    __aicore__ inline FABlockVecAntiquant(){};
    __aicore__ inline void InitVecBlock(GM_ADDR value, GM_ADDR attentionOut, GM_ADDR softmaxLse, GM_ADDR attenMask,
                                        GM_ADDR blockTable, TPipe* pipe, AttenMaskInfo& attenMaskInfo);
    __aicore__ inline void SetCrossCoreFlag();
    __aicore__ inline void WaitCrossCoreFlag();
    __aicore__ inline void InitLocalBuffer(ConstInfo<isInfer, hasRope>& constInfo);
    __aicore__ inline void SoftmaxInitBuffer();
    __aicore__ inline void InitQuant(GM_ADDR keyAntiquantScale, GM_ADDR valueAntiquantScale);
    __aicore__ inline void setConstAntiTaskParam(ConstInfo<isInfer, hasRope>& constInfo, bool scaleIsE8M0);
    __aicore__ inline void AntiquantKey(const RunInfo<isInfer>& runInfo, int64_t subTaskId,
                                        Buffer<BufferType::L1>& outBufAntiKey, GlobalTensor<KV_T>& key,
                                        ConstInfo<isInfer, hasRope>& constInfo);
    __aicore__ inline void SetAntiqParamCommon(const RunInfo<isInfer>& runInfo, ConstInfo<isInfer, hasRope>& constInfo,
                                               bool isKey);
    __aicore__ inline void AntiquantValue(const RunInfo<isInfer>& runInfo, int64_t subTaskId,
                                          Buffer<BufferType::L1>& outBufAntiValue,
                                          ConstInfo<isInfer, hasRope>& constInfo);
    __aicore__ inline void ProcessVec1(RunInfo<isInfer>& runInfo, ConstInfo<isInfer, hasRope>& constInfo,
                                       LocalTensor<T>& inputTensorVec, Buffer<BufferType::L1>& outBufVec1,
                                       int32_t partialRow, int32_t causalOffset);
    __aicore__ inline void UpdateVec2Result(RunInfo<isInfer>& runInfo, LocalTensor<T>& vec2ResUb,
                                            LocalTensor<T>& inputTensorVec, LocalTensor<T>& expUb);
    __aicore__ inline void ProcessVec2(RunInfo<isInfer>& runInfo, LocalTensor<T>& inputTensorVec,
                                       ConstInfo<isInfer, hasRope>& constInfo, int32_t partialRow);
    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float>& softmaxSumTmp, LocalTensor<float>& softmaxMaxTmp,
                                             const RunInfo<isInfer>& runInfo, ConstInfo<isInfer, hasRope>& constInfo);
    __aicore__ inline void Bmm2DataCopyOut(const RunInfo<isInfer>& runInfo, LocalTensor<T>& vec2ResUb,
                                           int64_t vec2CalcSize, ConstInfo<isInfer, hasRope>& constInfo);

protected:
    __aicore__ inline void GetExtremeValue(T& negativeScalar);
    GlobalTensor<KV_T> valueGm;
    T negativeFloatScalar;
    TBuf<> kvAntiqMxScaleRes;  // for w4
    TBuf<> softmaxMaxBuf[3];
    TBuf<> softmaxSumBuf[3];
    TBuf<> softmaxExpBuf[3];
    TBuf<> vselrIndexesBuf[4];
    TQue<QuePosition::VECOUT, 1> maxBrdcst;
    TQue<QuePosition::VECOUT, 1> sumBrdcst;
    TBuf<> commonTBuf;
    TBuf<> lseTmpBuff;
    TQue<QuePosition::VECIN, 1> attenMaskInQue[2];
    TQue<QuePosition::VECOUT, 1> softmaxLseQueue;
    TBuf<> stage1Output, stage2Output;
    TEventID stage1Free, stage1Ready, stage2Free, stage2Ready;
    /*伪量化参数*/
    GlobalTensor<Q_T> keyAntiqScaleGm;
    GlobalTensor<Q_T> valueAntiqScaleGm;
    bool isBeforeHalf;
    AntiquantTaskParamBaseAPI taskParam;
    static constexpr bool kQueuedAntiquant = KvLayoutType == mixed_quant_flash_attn::KvLayout::BBND;
    using AntiquantProcessor =
        AntiquantProcessorBaseAPI<KvLayoutType, Q_T, KV_T, static_cast<uint32_t>(dTemplateType), s2BaseSize>;
    typename AntiquantProcessor::Buffers antiquantBuffers;

private:
    TPipe* tPipe;
    GlobalTensor<OUTPUT_T> attentionOutGm;
    using pseShiftType = OUTPUT_T;

    template <bool ApplyMask>
    __aicore__ inline void ProcessVec1Softmax(const RunInfo<isInfer>& runInfo,
                                              const ConstInfo<isInfer, hasRope>& constInfo,
                                              const LocalTensor<T>& inputTensorVec,
                                              const LocalTensor<Q_T>& stage1CastTensor,
                                              const LocalTensor<uint8_t>& attenMaskUb, const LocalTensor<float>& sumUb,
                                              const LocalTensor<float>& maxUb, const LocalTensor<float>& expUb,
                                              const LocalTensor<uint8_t>& apiTmpBuffer);

    using attenMaskGmType = typename std::conditional<hasAtten, GlobalTensor<uint8_t>, int8_t>::type;
    attenMaskGmType attenMaskGmInt;
    GlobalTensor<float> softmaxLseGm;
    GlobalTensor<int32_t> blockTableGm;
    LocalTensor<pseShiftType> dummyPseTensor;
    LocalTensor<uint8_t> dummyAttenMaskTensor;
    AttenMaskInfo attenMaskInfo;
    GlobalTensor<float> partialWorkspaceGm;
};

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::InitVecBlock(
    GM_ADDR value, GM_ADDR attentionOut, GM_ADDR softmaxLse, GM_ADDR attenMask, GM_ADDR blockTable, TPipe* pipe,
    AttenMaskInfo& attenMaskInfo)
{
    this->tPipe = pipe;
    this->valueGm.SetGlobalBuffer((__gm__ KV_T*)value);
    this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T*)attentionOut);
    this->softmaxLseGm.SetGlobalBuffer((__gm__ float*)softmaxLse);
    if constexpr (hasAtten) {
        attenMaskGmInt.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        this->attenMaskInfo = attenMaskInfo;
    }
    this->blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
    this->GetExtremeValue(this->negativeFloatScalar);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::GetExtremeValue(T& negativeScalar)
{
    uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
    negativeScalar = *((float*)&tmp1);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::SetCrossCoreFlag()
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM1RES_EVENT[0]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM1RES_EVENT[1]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM2RES_EVENT[0]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM2RES_EVENT[1]);
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::WaitCrossCoreFlag()
{
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(CV_L1_EVENT[0]);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(CV_L1_EVENT[1]);
        if constexpr (!kQueuedAntiquant) {
            antiquantBuffers.Release(*tPipe);
        }
        WaitFlag<HardEvent::MTE3_V>(stage1Free);
        WaitFlag<HardEvent::MTE3_V>(stage2Free);
        tPipe->ReleaseEventID<HardEvent::MTE3_V>(stage1Free);
        tPipe->ReleaseEventID<HardEvent::MTE3_V>(stage2Free);
        tPipe->ReleaseEventID<HardEvent::V_MTE3>(stage1Ready);
        tPipe->ReleaseEventID<HardEvent::V_MTE3>(stage2Ready);
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::InitLocalBuffer(
    ConstInfo<isInfer, hasRope>& constInfo)
{
    if constexpr (kQueuedAntiquant) {
        antiquantBuffers.Init(*tPipe, kvInputSize, kvOutSize);
    } else {
        antiquantBuffers.Init(*tPipe, kvInputSize, kvOutSize, 3072);
    }
    this->tPipe->InitBuffer(kvAntiqMxScaleRes, BUFFER_SIZE_BYTE_5K_ANTIQUANT);
    this->SoftmaxInitBuffer();
    this->tPipe->InitBuffer(commonTBuf, COMMON_TEMP_BUF_SIZE);  // 0.5K 内存
    if constexpr (hasAtten) {
        this->tPipe->InitBuffer(attenMaskInQue[0], 1, attenMaskSize);
        this->tPipe->InitBuffer(attenMaskInQue[1], 1, attenMaskSize);
    }
    if (constInfo.isSoftmaxLseEnable) {
        // 每行结果存为8个重复lse元素(32B对齐)
        this->tPipe->InitBuffer(softmaxLseQueue, 1, (s1BaseSize / CV_RATIO) * sizeof(float) * 8);
    }
    this->tPipe->InitBuffer(stage1Output, stage1OutQueSize);
    this->tPipe->InitBuffer(stage2Output, stage2OutQueSize);
    stage1Free = tPipe->AllocEventID<HardEvent::MTE3_V>();
    stage1Ready = tPipe->AllocEventID<HardEvent::V_MTE3>();
    stage2Free = tPipe->AllocEventID<HardEvent::MTE3_V>();
    stage2Ready = tPipe->AllocEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::MTE3_V>(stage1Free);
    SetFlag<HardEvent::MTE3_V>(stage2Free);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::SoftmaxInitBuffer()
{
    this->tPipe->InitBuffer(this->softmaxSumBuf[0], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] SOFTMAXSUMBUF_SIZE:256
    this->tPipe->InitBuffer(this->softmaxSumBuf[1], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 1 is second buffer,
    this->tPipe->InitBuffer(this->softmaxSumBuf[2], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 2 is third buffer
    this->tPipe->InitBuffer(this->maxBrdcst, 1, SOFTMAX_BRDCST_BUF_SIZE);   // [64, 8] SUMBRDCST_SIZE:2048
    this->tPipe->InitBuffer(this->sumBrdcst, 1, SOFTMAX_BRDCST_BUF_SIZE);   // [64, 8] SUMBRDCST_SIZE:2048
    this->tPipe->InitBuffer(this->softmaxMaxBuf[0], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] SOFTMAXMAXBUF_SIZE:256
    this->tPipe->InitBuffer(this->softmaxMaxBuf[1], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 1 is second buffer
    this->tPipe->InitBuffer(this->softmaxMaxBuf[2], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 2 is the third buffer
    this->tPipe->InitBuffer(this->softmaxExpBuf[0], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] SOFTMAXEXPBUF_SIZE:256
    this->tPipe->InitBuffer(this->softmaxExpBuf[1], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 1 is second buffer
    this->tPipe->InitBuffer(this->softmaxExpBuf[2], SOFTMAX_ROW_BUF_SIZE);  // [64, 1] 2 is the third buffer
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::InitQuant(GM_ADDR keyAntiquantScale,
                                                                                     GM_ADDR valueAntiquantScale)
{
    keyAntiqScaleGm.SetGlobalBuffer((__gm__ Q_T*)keyAntiquantScale);
    valueAntiqScaleGm.SetGlobalBuffer((__gm__ Q_T*)valueAntiquantScale);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::setConstAntiTaskParam(
    ConstInfo<isInfer, hasRope>& constInfo, bool scaleIsE8M0)
{
    isBeforeHalf = ((constInfo.aivIdx & 1) == 0);
    taskParam.scaleIsE8M0 = scaleIsE8M0;
    taskParam.kvCacheBlockSize = constInfo.blockSize;
    // Host tiling accepts only power-of-two page sizes.
    taskParam.pageShift = __builtin_ctz(taskParam.kvCacheBlockSize);
    taskParam.maxBlockNumPerSeq = constInfo.blockTableDim2;
    taskParam.paRowStride = constInfo.dSize;
    taskParam.scaleRowStride = constInfo.dSize / 32;
    if constexpr (KvLayoutType == mixed_quant_flash_attn::KvLayout::BBND) {
        taskParam.paRowStride *= constInfo.n2Size;
        taskParam.scaleRowStride *= constInfo.n2Size;
    } else if constexpr (KvLayoutType == mixed_quant_flash_attn::KvLayout::NZ) {
        taskParam.paRowStride = 16;
        taskParam.scaleRowStride = 1;
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::AntiquantKey(
    const RunInfo<isInfer>& runInfo, int64_t subTaskId, Buffer<BufferType::L1>& outBufAntiKey, GlobalTensor<KV_T>& key,
    ConstInfo<isInfer, hasRope>& constInfo)
{
    SetAntiqParamCommon(runInfo, constInfo, true);
    AntiquantProcessor::Process(outBufAntiKey, key, keyAntiqScaleGm, blockTableGm, kvAntiqMxScaleRes, antiquantBuffers,
                                taskParam, subTaskId, isBeforeHalf, runInfo.s2RealSize);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::SetAntiqParamCommon(
    const RunInfo<isInfer>& runInfo, ConstInfo<isInfer, hasRope>& constInfo, bool isKey)
{
    const uint32_t firstHalf = GetRealDealSize(runInfo.s2RealSize);
    taskParam.copyTotalS = isBeforeHalf ? firstHalf : runInfo.s2RealSize - firstHalf;
    uint32_t curSequence =
        constInfo.s2BaseSize * runInfo.s2LoopCount + runInfo.kvLeftPaddingSize + constInfo.subBlockIdx * firstHalf;
    curSequence += runInfo.s2StartIdx;
    taskParam.s2BatchOffset = curSequence;
    taskParam.bIdx = runInfo.boIdx;
    taskParam.n2Idx = runInfo.n2oIdx;
    taskParam.scaleBnStride = isKey ? constInfo.kScaleBnStride : constInfo.vScaleBnStride;
    taskParam.scaleN2Stride = isKey ? constInfo.kScaleN2Stride : constInfo.vScaleN2Stride;

    const uint64_t headStride = isKey ? constInfo.keyN2Stride : constInfo.valueN2Stride;
    taskParam.paBlockStride = isKey ? constInfo.keyBnStride : constInfo.valueBnStride;
    taskParam.paN2HeadOffset = taskParam.n2Idx * headStride;
}

MIXED_QUANT_VEC_TEMPLATE
template <bool ApplyMask>
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::ProcessVec1Softmax(
    const RunInfo<isInfer>& runInfo, const ConstInfo<isInfer, hasRope>& constInfo, const LocalTensor<T>& inputTensorVec,
    const LocalTensor<Q_T>& stage1CastTensor, const LocalTensor<uint8_t>& attenMaskUb, const LocalTensor<float>& sumUb,
    const LocalTensor<float>& maxUb, const LocalTensor<float>& expUb, const LocalTensor<uint8_t>& apiTmpBuffer)
{
    LocalTensor<pseShiftType> pseUb = dummyPseTensor;
    LocalTensor<uint8_t> dropMaskUb;
    float slopes = 0.0f;
    float posShift = 0.0f;
    if (unlikely(runInfo.s2LoopCount == 0)) {
        if (runInfo.s2RealSize == 128) {  // 128 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, false, s1BaseSize, s2BaseSize, EQ_128, ApplyMask, pseMode, false>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb, maxUb, attenMaskUb,
                pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize, runInfo.s2RealSize, 0, slopes, posShift,
                static_cast<T>(constInfo.scaleValue), 1.0, negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 64) {  // 64 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, false, s1BaseSize, s2BaseSize, GT_0_AND_LTE_64, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 128 && runInfo.s2RealSize > 64) {  // 64 and 128 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, false, s1BaseSize, s2BaseSize, GT_64_AND_LTE_128, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 256 && runInfo.s2RealSize > 128) {  // 128 and 256 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, false, s1BaseSize, s2BaseSize, GT_128_AND_LTE_256, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 512 && runInfo.s2RealSize > 256) {  // 256 and 512 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, false, s1BaseSize, s2BaseSize, GT_256_AND_LTE_512, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        }
    } else {
        if (runInfo.s2RealSize == 128) {  // 128 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, true, s1BaseSize, s2BaseSize, EQ_128, ApplyMask, pseMode, false>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb, maxUb, attenMaskUb,
                pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize, runInfo.s2RealSize, 0, slopes, posShift,
                static_cast<T>(constInfo.scaleValue), 1.0, negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 64) {  // 64 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, true, s1BaseSize, s2BaseSize, GT_0_AND_LTE_64, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 128 && runInfo.s2RealSize > 64) {  // 64 and 128 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, true, s1BaseSize, s2BaseSize, GT_64_AND_LTE_128, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 256 && runInfo.s2RealSize > 128) {  // 128 and 256 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, true, s1BaseSize, s2BaseSize, GT_128_AND_LTE_256, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        } else if (runInfo.s2RealSize <= 512 && runInfo.s2RealSize > 256) {  // 256 and 512 is s2RealSize
            ProcessVec1Vf<T, Q_T, pseShiftType, true, s1BaseSize, s2BaseSize, GT_256_AND_LTE_512, ApplyMask, pseMode,
                          false>(stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, inputTensorVec, expUb, sumUb,
                                 maxUb, attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, expUb, runInfo.halfS1RealSize,
                                 runInfo.s2RealSize, 0, slopes, posShift, static_cast<T>(constInfo.scaleValue), 1.0,
                                 negativeFloatScalar, constInfo.keepProb);
        }
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::ProcessVec1(
    RunInfo<isInfer>& runInfo, ConstInfo<isInfer, hasRope>& constInfo, LocalTensor<T>& inputTensorVec,
    Buffer<BufferType::L1>& outBufVec1, int32_t partialRow, int32_t causalOffset)
{
    if (runInfo.actualS2Size == 0) {
        return;
    }
    CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(CV_MM1RES_EVENT[runInfo.taskIdMod2]);
    LocalTensor<uint8_t> attenMaskUb = dummyAttenMaskTensor;
    bool applyMask = false;
    if constexpr (hasAtten) {
        const int64_t firstRow = runInfo.gS1Idx + runInfo.vecCoreOffset;
        const int64_t firstQuery = constInfo.isGqa ? firstRow / constInfo.gSize : firstRow;
        const int64_t lastKey = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize + runInfo.s2RealSize - 1;
        // The first query has the smallest causal limit of this vector's rows.
        applyMask = runInfo.halfS1RealSize != 0 && firstQuery + causalOffset < lastKey;
        if (applyMask) {
            AttenMaskCopyIn(this->attenMaskInQue[runInfo.taskIdMod2], this->attenMaskGmInt, runInfo, constInfo,
                            attenMaskInfo);
            attenMaskUb = this->attenMaskInQue[runInfo.taskIdMod2].template DeQue<uint8_t>();
        }
    }

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> expUb = this->softmaxExpBuf[runInfo.taskIdMod3].template Get<T>();
    auto apiTmpBuffer = this->commonTBuf.template Get<uint8_t>();
    WaitFlag<HardEvent::MTE3_V>(stage1Free);
    auto stage1CastTensor = stage1Output.Get<Q_T>();
    if (applyMask) {
        ProcessVec1Softmax<hasAtten>(runInfo, constInfo, inputTensorVec, stage1CastTensor, attenMaskUb, sumUb, maxUb,
                                     expUb, apiTmpBuffer);
    } else {
        ProcessVec1Softmax<false>(runInfo, constInfo, inputTensorVec, stage1CastTensor, attenMaskUb, sumUb, maxUb,
                                  expUb, apiTmpBuffer);
    }
    CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM1RES_EVENT[runInfo.taskIdMod2]);
    if constexpr (hasAtten) {
        if (applyMask) {
            this->attenMaskInQue[runInfo.taskIdMod2].template FreeTensor(attenMaskUb);
        }
    }

    // ===============DataCopy to L1===============
    SetFlag<HardEvent::V_MTE3>(stage1Ready);
    WaitFlag<HardEvent::V_MTE3>(stage1Ready);
    LocalTensor<Q_T> mm2AL1Tensor = outBufVec1.GetTensor<Q_T>();

    if (likely(runInfo.halfS1RealSize != 0)) {
        DataCopy(mm2AL1Tensor[constInfo.subBlockIdx * vec1ScmBlockTrue], stage1CastTensor,
                 {s2BaseSize / 16, (uint16_t)runInfo.halfS1RealSize, (uint16_t)(vec1Srcstride - runInfo.halfS1RealSize),
                  (uint16_t)(s1BaseSize - runInfo.halfS1RealSize)});
    }
    SetFlag<HardEvent::MTE3_V>(stage1Free);
    // =======================================================
    if (runInfo.s2LoopCount != 0) {
        UpdateExpSumAndExpMax<T>(sumUb, maxUb, expUb, sumUb, maxUb, apiTmpBuffer, runInfo.halfS1RealSize);
    }

    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (partialRow >= 0) {
            CopyPartialStats(partialRow, runInfo.halfS1RealSize, sumUb, maxUb);
            return;
        }
        SoftmaxLseCopyOut(sumUb, maxUb, runInfo, constInfo);
    }
    return;
}

// Use FIA's broadcast format for FP32 softmax statistics in SectionStreamK slots.
MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::CopyPartialStats(int32_t partialRow,
                                                                                            int32_t rows,
                                                                                            LocalTensor<float>& sumUb,
                                                                                            LocalTensor<float>& maxUb)
{
    if (rows == 0) {
        return;
    }
    const int32_t row = partialRow % mixed_quant_flash_attn::kQueryTile;
    const int32_t slot = partialRow / mixed_quant_flash_attn::kQueryTile;
    const int64_t offset = static_cast<int64_t>(slot) * mixed_quant_flash_attn::kPartialWords<dTemplateAlign64> +
                           row * mixed_quant_flash_attn::kLseAlign;
    auto sumOut = sumBrdcst.template AllocTensor<float>();
    auto maxOut = maxBrdcst.template AllocTensor<float>();
    FaVectorApi::BroadcastMaxSum(sumOut, sumUb, rows);
    FaVectorApi::BroadcastMaxSum(maxOut, maxUb, rows);
    sumBrdcst.EnQue(sumOut);
    maxBrdcst.EnQue(maxOut);
    sumBrdcst.template DeQue<float>();
    maxBrdcst.template DeQue<float>();
    DataCopy(partialWorkspaceGm[offset], maxOut, rows * mixed_quant_flash_attn::kLseAlign);
    DataCopy(partialWorkspaceGm[offset + mixed_quant_flash_attn::kStatsWords], sumOut,
             rows * mixed_quant_flash_attn::kLseAlign);
    sumBrdcst.FreeTensor(sumOut);
    maxBrdcst.FreeTensor(maxOut);
}

// fd
MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::SoftmaxLseCopyOut(
    LocalTensor<float>& softmaxSumTmp, LocalTensor<float>& softmaxMaxTmp, const RunInfo<isInfer>& runInfo,
    ConstInfo<isInfer, hasRope>& constInfo)
{
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }

    if (!constInfo.isSoftmaxLseEnable) {
        return;
    }
    LocalTensor<float> lseUb = this->softmaxLseQueue.template AllocTensor<float>();
    ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, runInfo.halfS1RealSize);
    softmaxLseQueue.template EnQue(lseUb);
    softmaxLseQueue.DeQue<float>();
    DataCopyExtParams intriParams1;
    intriParams1.blockLen = sizeof(float);
    intriParams1.blockCount = runInfo.halfS1RealSize;
    intriParams1.srcStride = 0;
    intriParams1.dstStride = 0;
    if (constInfo.isGqa) {
        CopyGroupedLse(this->softmaxLseGm, lseUb, constInfo.s1Size, runInfo.s1SizeAcc,
                       runInfo.gS1Idx + runInfo.vecCoreOffset, runInfo.n2oIdx * constInfo.gSize, constInfo.gSize,
                       runInfo.halfS1RealSize);
    } else {
        DataCopyPad(this->softmaxLseGm[runInfo.softmaxLseOffset], lseUb, intriParams1);
    }

    softmaxLseQueue.FreeTensor(lseUb);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::AntiquantValue(
    const RunInfo<isInfer>& runInfo, int64_t subTaskId, Buffer<BufferType::L1>& outBufAntiValue,
    ConstInfo<isInfer, hasRope>& constInfo)
{
    SetAntiqParamCommon(runInfo, constInfo, false);
    AntiquantProcessor::Process(outBufAntiValue, this->valueGm, valueAntiqScaleGm, blockTableGm, kvAntiqMxScaleRes,
                                antiquantBuffers, taskParam, subTaskId, isBeforeHalf, runInfo.s2RealSize);
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::UpdateVec2Result(
    RunInfo<isInfer>& runInfo, LocalTensor<T>& vec2ResUb, LocalTensor<T>& inputTensorVec, LocalTensor<T>& expUb)
{
    float deSCalePreVValue = 1.0f;
    if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
        if (runInfo.s2LoopCount == 1) {
            FlashUpdateNew<T, Q_T, OUTPUT_T, dTemplateAlign64, true, false>(vec2ResUb, inputTensorVec, vec2ResUb, expUb,
                                                                            expUb, runInfo.vec2S1RealSize,
                                                                            dTemplateAlign64, 1.0, deSCalePreVValue);
        } else {
            FlashUpdateNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false, false>(vec2ResUb, inputTensorVec, vec2ResUb,
                                                                             expUb, expUb, runInfo.vec2S1RealSize,
                                                                             dTemplateAlign64, 1.0, deSCalePreVValue);
        }
    } else {
        LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
        if (runInfo.s2LoopCount == 1) {
            FlashUpdateLastNew<T, Q_T, OUTPUT_T, dTemplateAlign64, true, false>(
                vec2ResUb, inputTensorVec, vec2ResUb, expUb, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                1.0, deSCalePreVValue);
        } else {
            FlashUpdateLastNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false, false>(
                vec2ResUb, inputTensorVec, vec2ResUb, expUb, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                1.0, deSCalePreVValue);
        }
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::ProcessVec2(
    RunInfo<isInfer>& runInfo, LocalTensor<T>& inputTensorVec, ConstInfo<isInfer, hasRope>& constInfo,
    int32_t partialRow)
{
    if (runInfo.actualS2Size == 0) {
        return;
    }
    CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(CV_MM2RES_EVENT[runInfo.taskIdMod2]);
    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    if (unlikely(runInfo.vec2S1RealSize == 0)) {
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM2RES_EVENT[runInfo.taskIdMod2]);
        return;
    }
    auto vec2ResUb = stage2Output.Get<T>();
    int64_t vec2CalcSize = runInfo.vec2S1RealSize * dTemplateAlign64;
    if (unlikely(runInfo.s2LoopCount == 0)) {
        WaitFlag<HardEvent::MTE3_V>(stage2Free);
        DataCopy(vec2ResUb, inputTensorVec, vec2CalcSize);
    } else {
        LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod3].template Get<T>();
        UpdateVec2Result(runInfo, vec2ResUb, inputTensorVec, expUb);
    }
    CrossCoreSetFlag<SYNC_MODE, PIPE_V>(VC_MM2RES_EVENT[runInfo.taskIdMod2]);
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (unlikely(runInfo.s2LoopCount == 0)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
            LastDivNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false>(vec2ResUb, vec2ResUb, sumUb, runInfo.vec2S1RealSize,
                                                                  (uint16_t)dTemplateAlign64, 1.0);
        }

        if (partialRow >= 0) {
            SetFlag<HardEvent::V_MTE3>(stage2Ready);
            WaitFlag<HardEvent::V_MTE3>(stage2Ready);
            // FIA Vec2 has normalized this partition by its local softmax sum.
            const int32_t row = partialRow % mixed_quant_flash_attn::kQueryTile;
            const int32_t slot = partialRow / mixed_quant_flash_attn::kQueryTile;
            const int64_t offset =
                static_cast<int64_t>(slot) * mixed_quant_flash_attn::kPartialWords<dTemplateAlign64> +
                2 * mixed_quant_flash_attn::kStatsWords + row * dTemplateAlign64;
            DataCopy(partialWorkspaceGm[offset], vec2ResUb, vec2CalcSize);
        } else {
            Bmm2DataCopyOut(runInfo, vec2ResUb, vec2CalcSize, constInfo);
        }
        SetFlag<HardEvent::MTE3_V>(stage2Free);
    }
}

MIXED_QUANT_VEC_TEMPLATE
__aicore__ inline void FABlockVecAntiquant<MIXED_QUANT_VEC_TEMPLATE_ARGS>::Bmm2DataCopyOut(
    const RunInfo<isInfer>& runInfo, LocalTensor<T>& vec2ResUb, int64_t vec2CalcSize,
    ConstInfo<isInfer, hasRope>& constInfo)
{
    LocalTensor<OUTPUT_T> attenOut;
    attenOut = vec2ResUb.template ReinterpretCast<OUTPUT_T>();
    int64_t dSizeAligned64 = (int64_t)dVTemplateType;
    Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, vec2CalcSize);
    SetFlag<HardEvent::V_MTE3>(stage2Ready);
    WaitFlag<HardEvent::V_MTE3>(stage2Ready);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4;
    dataCopyParams.dstStride = constInfo.attentionOutStride;
    dataCopyParams.blockCount = runInfo.vec2S1RealSize;

    if (constInfo.isGqa) {
        CopyGroupedOutput<dTemplateAlign64>(this->attentionOutGm, attenOut, constInfo.n2G, runInfo.s1SizeAcc,
                                            runInfo.gS1Idx + runInfo.vecCoreOffset, runInfo.n2oIdx * constInfo.gSize,
                                            constInfo.gSize, runInfo.vec2S1RealSize);
    } else {
        DataCopyPad(this->attentionOutGm[runInfo.attentionOutOffset], attenOut, dataCopyParams);
    }
}

#undef MIXED_QUANT_VEC_TEMPLATE_ARGS
#undef MIXED_QUANT_VEC_TEMPLATE

ANTIQUANT_TEMPLATES_DEF
class FABlockVecAntiquantDummy {
public:
    __aicore__ inline void SetPartialWorkspace(GM_ADDR) {}
    __aicore__ inline LocalTensor<float> AllocReductionScratch()
    {
        return {};
    }
    __aicore__ inline void FreeReductionScratch(LocalTensor<float>&) {}
    __aicore__ inline void InitVecBlock(GM_ADDR value, GM_ADDR attentionOut, GM_ADDR softmaxLse, GM_ADDR attenMask,
                                        GM_ADDR blockTable, TPipe* pipe, AttenMaskInfo& attenMaskInfo)
    {
    }
    __aicore__ inline void SetCrossCoreFlag() {}
    __aicore__ inline void WaitCrossCoreFlag() {}
    __aicore__ inline void setConstAntiTaskParam(ConstInfo<isInfer, hasRope>& constInfo, bool scaleIsE8M0) {}
    __aicore__ inline void InitLocalBuffer(ConstInfo<isInfer, hasRope>& constInfo) {}
    __aicore__ inline void InitQuant(GM_ADDR keyAntiquantScale, GM_ADDR valueAntiquantScale) {}
};

}  // namespace BaseApi
#endif
