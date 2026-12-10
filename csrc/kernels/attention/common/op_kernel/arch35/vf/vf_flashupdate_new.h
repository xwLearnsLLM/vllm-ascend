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
 * \file vf_flashupdate_new.h
 * \brief
 */
#ifndef MY_FLASH_UPDATE_NEW_INTERFACE_H
#define MY_FLASH_UPDATE_NEW_INTERFACE_H

#include "kernel_tensor.h"

namespace FaVectorApi {
template <typename T>
__simd_vf__ inline void BroadCastMaxSumVF(__ubuf__ float* out_ub, __ubuf__ float* ori_ub, const uint16_t loopM)
{
    Reg::RegTensor<float> broadcast_reg;
    Reg::MaskReg preg_all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loopM; ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_E2B_B32>(broadcast_reg, ori_ub + i * 8);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)out_ub + i * 64, broadcast_reg, preg_all);
    }
}

template <typename T>
__aicore__ inline void BroadcastMaxSum(const LocalTensor<T>& outTensor, const LocalTensor<T>& oriTensor,
                                       uint32_t vecS1RealSize)
{
    __ubuf__ float* out_ub = (__ubuf__ T*)outTensor.GetPhyAddr();
    __ubuf__ float* ori_ub = (__ubuf__ T*)oriTensor.GetPhyAddr();

    // Align8, broadcast one element to 8 elements, one register can store 64 elements,
    // so we can handle 64 / 8 = 8 elements per loop.
    uint16_t loopM = (vecS1RealSize + 7) >> 3;
    BroadCastMaxSumVF<T>(out_ub, ori_ub, loopM);
}

// bf16->fp32
static constexpr Reg::CastTrait castTraitFp16_32_update = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr uint16_t REDUCE_SIZE = 1;
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre,
          bool isMlaFullQuant>
__simd_vf__ inline void FlashUpdateBasicVF(__ubuf__ float* dstUb, __ubuf__ float* curUb, __ubuf__ float* preUb,
                                           __ubuf__ float* expMaxUb, __ubuf__ float* rowMaxUb, const uint16_t m,
                                           const uint16_t d, const float deScaleV, const float deScaleVPre)
{
    constexpr uint16_t floatRepSize = 64;
    constexpr uint16_t dLoops = srcD / floatRepSize;
    RegTensor<float> vreg_exp_max;
    RegTensor<float> vreg_row_max;
    RegTensor<float> vreg_input_pre;
    RegTensor<float> vreg_input_cur;
    RegTensor<float> vreg_mul;
    RegTensor<float> vreg_add;

    MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();

    // dstTensor = preTensor * expMaxTensor + curTensor
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);  // [m,8]

        for (uint16_t j = 0; j < dLoops; ++j) {
            LoadAlign(vreg_input_pre, preUb + i * d + j * floatRepSize);
            LoadAlign(vreg_input_cur, curUb + i * d + j * floatRepSize);
            Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
            Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)dstUb + i * d + j * floatRepSize, vreg_add,
                                                         preg_all);
        }
    }
}
/* **************************************************************************************************
 * FlashUpdate, fp32
 * ************************************************************************************************* */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre,
          bool isMlaFullQuant>
__aicore__ inline void FlashUpdateBasic(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                        const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                        const LocalTensor<T>& rowMaxTensor, const uint16_t m, const uint16_t d,
                                        const float deScaleV, const float deScaleVPre)
{
    __ubuf__ float* dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float* preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float* expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float* rowMaxUb = (__ubuf__ T*)rowMaxTensor.GetPhyAddr();

    FlashUpdateBasicVF<T, INPUT_T, OUTPUT_T, srcD, reduceSize, isUpdatePre, isMlaFullQuant>(
        dstUb, curUb, preUb, expMaxUb, rowMaxUb, m, d, deScaleV, deScaleVPre);
}

/*
 * @ingroup FlashUpdate
 * @brief compute, dstTensor = preTensor * expMaxTensor + curTensor
 * @param [out] dstTensor, output LocalTensor
 * @param [in] curTensor, input LocalTensor
 * @param [in] preTensor, input LocalTensor
 * @param [in] expMaxTensor, input LocalTensor
 * @param [in] m, input rows
 * @param [in] d, input colums, should be 32 bytes aligned
 */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre, bool isMlaFullQuant>
__aicore__ inline void FlashUpdateNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                      const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                      const LocalTensor<T>& rowMaxTensor, const uint16_t m, const uint16_t d,
                                      const float deScaleV, const float deScaleVPre)
{
    static_assert(IsSameType<T, float>::value, "VF FlashUpdate, T must be float");

    constexpr uint16_t floatRepSize = 64;
    FlashUpdateBasic<T, INPUT_T, OUTPUT_T, srcD, REDUCE_SIZE, isUpdatePre, isMlaFullQuant>(
        dstTensor, curTensor, preTensor, expMaxTensor, rowMaxTensor, m, d, deScaleV, deScaleVPre);
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre,
          bool isMlaFullQuant>
__simd_vf__ inline void FlashUpdateLastBasicVF(__ubuf__ float* dstUb, __ubuf__ float* curUb, __ubuf__ float* preUb,
                                               __ubuf__ float* expMaxUb, __ubuf__ float* expSumUb,
                                               __ubuf__ float* rowMaxUb, const uint16_t m, const uint16_t d,
                                               const float deScaleV, const float deScaleVPre)
{
    RegTensor<float> vreg_exp_max;
    RegTensor<float> vreg_row_max;
    RegTensor<float> vreg_input_pre;
    RegTensor<float> vreg_input_cur;
    RegTensor<float> vreg_mul;
    RegTensor<float> vreg_add;
    RegTensor<float> vreg_div;
    RegTensor<half> vreg_cast;
    RegTensor<float> vreg_exp_sum;

    MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
    constexpr uint16_t floatRepSize = 64;
    constexpr uint16_t dLoops = srcD / floatRepSize;
    constexpr float fp8e4m3MaxValueRec = 1 / 448.0f;
    constexpr float int8MaxValueRec = 1 / 127.0f;
    constexpr float hifp8MaxValueRec = 1 / 32768.0f;

    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i * reduceSize);
        for (uint16_t j = 0; j < dLoops; ++j) {
            LoadAlign(vreg_input_pre, preUb + i * d + j * floatRepSize);
            LoadAlign(vreg_input_cur, curUb + i * d + j * floatRepSize);
            Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
            Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
            Div(vreg_div, vreg_add, vreg_exp_sum, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)dstUb + i * d + j * floatRepSize, vreg_div,
                                                         preg_all);
        }
    }
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre,
          bool isMlaFullQuant>
__aicore__ inline void FlashUpdateLastBasic(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                            const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                            const LocalTensor<T>& rowMaxTensor, const LocalTensor<T>& expSumTensor,
                                            const uint16_t m, const uint16_t d, const float deScaleV,
                                            const float deScaleVPre)
{
    __ubuf__ float* dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float* preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float* expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float* expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();
    __ubuf__ float* rowMaxUb = (__ubuf__ T*)rowMaxTensor.GetPhyAddr();

    FlashUpdateLastBasicVF<T, INPUT_T, OUTPUT_T, srcD, reduceSize, isUpdatePre, isMlaFullQuant>(
        dstUb, curUb, preUb, expMaxUb, expSumUb, rowMaxUb, m, d, deScaleV, deScaleVPre);
}

/*
 * @ingroup FlashUpdateLast
 * @brief compute, dstTensor = (preTensor * expMaxTensor + curTensor) / expSumTensor
 * @param [out] dstTensor, output LocalTensor
 * @param [in] curTensor, input LocalTensor
 * @param [in] preTensor, input LocalTensor
 * @param [in] expMaxTensor, input LocalTensor
 * @param [in] expSumTensor, input LocalTensor
 * @param [in] m, input rows
 * @param [in] d, input colums, 32 bytes align
 */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre, bool isMlaFullQuant>
__aicore__ inline void FlashUpdateLastNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                          const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                          const LocalTensor<T>& rowMaxTensor, const LocalTensor<T>& expSumTensor,
                                          uint16_t m, uint16_t d, const float deScaleV, const float deScaleVPre)
{
    static_assert(IsSameType<T, float>::value, "VF FlashUpdateLast, T must be float");

    constexpr uint16_t floatRepSize = 64;
    FlashUpdateLastBasic<T, INPUT_T, OUTPUT_T, srcD, REDUCE_SIZE, isUpdatePre, isMlaFullQuant>(
        dstTensor, curTensor, preTensor, expMaxTensor, rowMaxTensor, expSumTensor, m, d, deScaleV, deScaleVPre);
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint32_t srcD, bool isMlaFullQuant>
__simd_vf__ inline void LastDivNewVF(__ubuf__ float* dstUb, __ubuf__ float* curUb, __ubuf__ float* expSumUb,
                                     const uint16_t m, const uint16_t d, const float deScaleV)
{
    RegTensor<float> vreg_input_cur;
    RegTensor<float> vreg_div;
    RegTensor<float> vreg_exp_sum;
    MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
    constexpr uint16_t floatRepSize = 64;
    const uint16_t dLoops = d >> 6;
    constexpr float fp8e4m3MaxValueRec = 1 / 448.0f;
    constexpr float int8MaxValueRec = 1 / 127.0f;
    constexpr float hifp8MaxValueRec = 1 / 32768.0f;

    for (uint16_t i = 0; i < m; ++i) {
        uint32_t sreg_init = d;
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i * REDUCE_SIZE);
        for (uint16_t j = 0; j < dLoops; ++j) {
            MaskReg preg_update = UpdateMask<float>(sreg_init);

            LoadAlign(vreg_input_cur, curUb + i * d + j * floatRepSize);
            Div(vreg_div, vreg_input_cur, vreg_exp_sum, preg_update);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)dstUb + i * d + j * floatRepSize, vreg_div,
                                                         preg_update);
        }
    }
}

// dstTensor = curTensor / expSumTensor, curTensor: [64,128], expSumTensor: [64,8]
template <typename T, typename INPUT_T, typename OUTPUT_T, uint32_t srcD, bool isMlaFullQuant>
__aicore__ inline void LastDivNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                  const LocalTensor<T>& expSumTensor, const uint16_t m, const uint16_t d,
                                  const float deScaleV)
{
    __ubuf__ float* dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float* curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float* expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();

    LastDivNewVF<T, INPUT_T, OUTPUT_T, srcD, isMlaFullQuant>(dstUb, curUb, expSumUb, m, d, deScaleV);
}

template <typename T>
__simd_vf__ inline void ComputeLseOutputVF(__ubuf__ T* srcSumUb, __ubuf__ T* srcMaxUb, __ubuf__ T* dstUb,
                                           const uint32_t dealCount, const uint32_t min = 0xFF7FFFFF)
{
    Reg::RegTensor<T> vregSum;
    Reg::RegTensor<T> vregMax;
    Reg::RegTensor<T> vregRes;
    Reg::RegTensor<T> vregResFinal;
    Reg::RegTensor<float> vregMinValue;
    Reg::RegTensor<float> vregInfValue;
    Reg::MaskReg pregCompare;
    constexpr uint32_t dealRows = 8;
    constexpr uint32_t floatRepSize = 64;  // 64: 一个寄存器存64个float
    constexpr float infValue = 3e+99;      // 3e+99 for float inf
    const float minValue = *((float*)&min);
    uint16_t updateLoops = dealCount / dealRows;
    uint16_t tailLSize = dealCount % dealRows * 8;
    uint32_t pltTail = static_cast<uint32_t>(tailLSize);

    Reg::MaskReg pregAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::MaskReg pregTail = Reg::UpdateMask<T>(pltTail);
    Reg::Duplicate<float, float>(vregMinValue, minValue);
    Reg::Duplicate<float, float>(vregInfValue, infValue);

    for (uint16_t i = 0; i < updateLoops; ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_E2B_B32>(vregSum, srcSumUb + (i * dealRows));
        Reg::LoadAlign<T, Reg::LoadDist::DIST_E2B_B32>(vregMax, srcMaxUb + (i * dealRows));

        Reg::Log<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregSum, pregAll);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregRes, vregMax, pregAll);

        Reg::Compare<float, CMPMODE::EQ>(pregCompare, vregMax, vregMinValue, pregAll);
        Reg::Select<T>(vregResFinal, vregInfValue, vregRes, pregCompare);

        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(dstUb + (i * floatRepSize), vregResFinal, pregAll);
    }

    if (tailLSize != 0) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_E2B_B32>(vregSum, srcSumUb + dealRows * updateLoops);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_E2B_B32>(vregMax, srcMaxUb + dealRows * updateLoops);

        Reg::Log<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregSum, pregTail);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregRes, vregRes, vregMax, pregTail);

        Reg::Compare<float, CMPMODE::EQ>(pregCompare, vregMax, vregMinValue, pregTail);
        Reg::Select<T>(vregResFinal, vregInfValue, vregRes, pregCompare);

        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(dstUb + floatRepSize * updateLoops, vregResFinal, pregTail);
    }
}

template <typename T>
__aicore__ inline void ComputeLseOutputVF(const LocalTensor<T>& dstTensor, const LocalTensor<T>& softmaxSumTensor,
                                          const LocalTensor<T>& softmaxMaxTensor, uint32_t dealCount,
                                          const uint32_t min = 0xFF7FFFFF)
{
    __ubuf__ T* srcSumUb = (__ubuf__ T*)softmaxSumTensor.GetPhyAddr();
    __ubuf__ T* srcMaxUb = (__ubuf__ T*)softmaxMaxTensor.GetPhyAddr();
    __ubuf__ T* dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();

    ComputeLseOutputVF<T>(srcSumUb, srcMaxUb, dstUb, dealCount, min);
}

}  // namespace FaVectorApi

#endif  // MY_FLASH_UPDATE_INTERFACE_H
