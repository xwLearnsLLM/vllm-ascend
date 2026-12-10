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
 * \file vf_basic_block_unaligned512_common.h
 * \brief shared __simd_callee__ helpers for unaligned512 no_update / update VF kernels
 */
#ifndef VF_BASIC_BLOCK_UNALIGNED512_COMMON_H
#define VF_BASIC_BLOCK_UNALIGNED512_COMMON_H

#include "vf_basic_block_utils.h"
#include "../pse_arch35.h"

using namespace regbaseutil;

namespace FaVectorApi {

#define VREG_FLOAT_CAST_STORE_EXP_512_DECL                                                                           \
    RegTensor<float>&vreg_exp_even1, RegTensor<float>&vreg_exp_odd1, RegTensor<float>&vreg_exp_even2,                \
        RegTensor<float>&vreg_exp_odd2, RegTensor<float>&vreg_exp_even3, RegTensor<float>&vreg_exp_odd3,             \
        RegTensor<float>&vreg_exp_even4, RegTensor<float>&vreg_exp_odd4, __ubuf__ T2 *&expUb1, __ubuf__ T2 *&expUb2, \
        __ubuf__ T2 *&expUb3, __ubuf__ T2 *&expUb4, const uint32_t blockStride, const uint32_t repeatStride,         \
        MaskReg &preg_all, MaskReg &storeMask

template <typename T, typename T2>
__simd_callee__ inline void ExpSumReduceStore512(RegTensor<float>& vreg_exp_sum3, RegTensor<float>& vreg_exp_even1,
                                                 RegTensor<float>& vreg_exp_odd1, RegTensor<float>& vreg_exp_even2,
                                                 RegTensor<float>& vreg_exp_odd2, RegTensor<float>& vreg_exp_even3,
                                                 RegTensor<float>& vreg_exp_odd3, RegTensor<float>& vreg_exp_even4,
                                                 RegTensor<float>& vreg_exp_odd4, UnalignRegForStore& ureg_exp_sum,
                                                 __ubuf__ T*& expSumUb, MaskReg& preg_all)
{
    RegTensor<float> vreg_exp_sum1, vreg_exp_sum2, vreg_exp_sum4;
    Add(vreg_exp_sum1, vreg_exp_even1, vreg_exp_odd1, preg_all);
    Add(vreg_exp_sum2, vreg_exp_even2, vreg_exp_odd2, preg_all);
    Add(vreg_exp_sum3, vreg_exp_even3, vreg_exp_odd3, preg_all);
    Add(vreg_exp_sum4, vreg_exp_even4, vreg_exp_odd4, preg_all);
    Add(vreg_exp_sum1, vreg_exp_sum1, vreg_exp_sum2, preg_all);
    Add(vreg_exp_sum3, vreg_exp_sum3, vreg_exp_sum4, preg_all);
    Add(vreg_exp_sum3, vreg_exp_sum1, vreg_exp_sum3, preg_all);
    Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(vreg_exp_sum3, vreg_exp_sum3, preg_all);
    StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)expSumUb), vreg_exp_sum3, ureg_exp_sum, 1);
}

template <typename T2>
__simd_callee__ inline void CastStoreExpBf16_512(VREG_FLOAT_CAST_STORE_EXP_512_DECL)
{
    RegTensor<bfloat16_t> vreg_exp_even1_bf16, vreg_exp_odd1_bf16;
    RegTensor<bfloat16_t> vreg_exp_even2_bf16, vreg_exp_odd2_bf16;
    RegTensor<bfloat16_t> vreg_exp_even3_bf16, vreg_exp_odd3_bf16;
    RegTensor<bfloat16_t> vreg_exp_even4_bf16, vreg_exp_odd4_bf16;
    RegTensor<bfloat16_t> vreg_exp1_bf16, vreg_exp2_bf16, vreg_exp3_bf16, vreg_exp4_bf16;
    DO_CAST_EVEN_ODD_4(T2, float, vreg_exp_even, vreg_exp_odd, _bf16, preg_all);
    DO_OR_4(vreg_exp, vreg_exp_even, vreg_exp_odd, _bf16, storeMask);
    StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T2*&)expUb1), vreg_exp1_bf16, blockStride, repeatStride, storeMask);
    StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T2*&)expUb2), vreg_exp2_bf16, blockStride, repeatStride, storeMask);
    StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T2*&)expUb3), vreg_exp3_bf16, blockStride, repeatStride, storeMask);
    StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T2*&)expUb4), vreg_exp4_bf16, blockStride, repeatStride, storeMask);
}

__simd_callee__ inline void MaxReduce4(RegTensor<float>& vreg_input_max, RegTensor<float>& vreg_a1,
                                       RegTensor<float>& vreg_a2, RegTensor<float>& vreg_a3, RegTensor<float>& vreg_a4,
                                       RegTensor<float>& vreg_b1, RegTensor<float>& vreg_b2, RegTensor<float>& vreg_b3,
                                       RegTensor<float>& vreg_b4, MaskReg& preg_all)
{
    RegTensor<float> vreg_max_tmp1;
    RegTensor<float> vreg_max_tmp2;
    RegTensor<float> vreg_max_tmp3;
    RegTensor<float> vreg_max_tmp4;
    Max(vreg_max_tmp1, vreg_a1, vreg_a2, preg_all);
    Max(vreg_max_tmp2, vreg_a3, vreg_a4, preg_all);
    Max(vreg_max_tmp3, vreg_b1, vreg_b2, preg_all);
    Max(vreg_max_tmp4, vreg_b3, vreg_b4, preg_all);
    Max(vreg_max_tmp1, vreg_max_tmp1, vreg_max_tmp2, preg_all);
    Max(vreg_max_tmp3, vreg_max_tmp3, vreg_max_tmp4, preg_all);
    Max(vreg_max_tmp3, vreg_max_tmp1, vreg_max_tmp3, preg_all);
    Reduce<Reg::ReduceType::MAX, float, float, Reg::MaskMergeMode::ZEROING>(vreg_input_max, vreg_max_tmp3, preg_all);
}

template <typename T>
__simd_callee__ inline void LoadInput8(RegTensor<float>& vreg_input_x1, RegTensor<float>& vreg_input_x2,
                                       RegTensor<float>& vreg_input_x3, RegTensor<float>& vreg_input_x4,
                                       RegTensor<float>& vreg_input_x5, RegTensor<float>& vreg_input_x6,
                                       RegTensor<float>& vreg_input_x7, RegTensor<float>& vreg_input_x8,
                                       __ubuf__ T*& srcUb, const uint16_t i, const uint32_t s2BaseSize)
{
    DO_LOADALIGN_8(vreg_input_x, srcUb, s2BaseSize, i);
}

template <typename T>
__simd_callee__ inline void LoadInput6(RegTensor<float>& vreg_input_x1, RegTensor<float>& vreg_input_x2,
                                       RegTensor<float>& vreg_input_x3, RegTensor<float>& vreg_input_x4,
                                       RegTensor<float>& vreg_input_x5, RegTensor<float>& vreg_input_x6,
                                       __ubuf__ T*& srcUb, const uint16_t i, const uint32_t s2BaseSize)
{
    DO_LOADALIGN_6(vreg_input_x, srcUb, s2BaseSize, i);
}

__simd_callee__ inline void ScaleInput4x4(RegTensor<float>& v1, RegTensor<float>& v2, RegTensor<float>& v3,
                                          RegTensor<float>& v4, RegTensor<float>& v5, RegTensor<float>& v6,
                                          RegTensor<float>& v7, RegTensor<float>& v8, const float scale,
                                          MaskReg& preg_all, MaskReg& m1, MaskReg& m2, MaskReg& m3, MaskReg& m4)
{
    Muls(v1, v1, scale, preg_all);
    Muls(v2, v2, scale, preg_all);
    Muls(v3, v3, scale, preg_all);
    Muls(v4, v4, scale, preg_all);
    Muls(v5, v5, scale, m1);
    Muls(v6, v6, scale, m2);
    Muls(v7, v7, scale, m3);
    Muls(v8, v8, scale, m4);
}

__simd_callee__ inline void ScaleInput4x2(RegTensor<float>& v1, RegTensor<float>& v2, RegTensor<float>& v3,
                                          RegTensor<float>& v4, RegTensor<float>& v5, RegTensor<float>& v6,
                                          const float scale, MaskReg& preg_all, MaskReg& m1, MaskReg& m2)
{
    Muls(v1, v1, scale, preg_all);
    Muls(v2, v2, scale, preg_all);
    Muls(v3, v3, scale, preg_all);
    Muls(v4, v4, scale, preg_all);
    Muls(v5, v5, scale, m1);
    Muls(v6, v6, scale, m2);
}

__simd_callee__ inline void LoadAttenMask8(MaskReg& preg_compare1, MaskReg& preg_compare2, MaskReg& preg_compare3,
                                           MaskReg& preg_compare4, MaskReg& preg_compare5, MaskReg& preg_compare6,
                                           MaskReg& preg_compare7, MaskReg& preg_compare8, VREG_FLOAT_MASKUB_REF_8_DECL,
                                           const uint32_t nPadding)
{
    DO_LOADALIGN_MASK_8(preg_compare, maskUb, nPadding);
}

__simd_callee__ inline void LoadAttenMask6(MaskReg& preg_compare1, MaskReg& preg_compare2, MaskReg& preg_compare3,
                                           MaskReg& preg_compare4, MaskReg& preg_compare5, MaskReg& preg_compare6,
                                           VREG_FLOAT_MASKUB_REF_6_DECL, const uint32_t nPadding)
{
    DO_LOADALIGN_MASK_6(preg_compare, maskUb, nPadding);
}

__simd_callee__ inline void ApplyAttenMaskSelect8(RegTensor<float>& s1, RegTensor<float>& s2, RegTensor<float>& s3,
                                                  RegTensor<float>& s4, RegTensor<float>& s5, RegTensor<float>& s6,
                                                  RegTensor<float>& s7, RegTensor<float>& s8,
                                                  RegTensor<float>& vreg_min, RegTensor<float>& x1,
                                                  RegTensor<float>& x2, RegTensor<float>& x3, RegTensor<float>& x4,
                                                  RegTensor<float>& x5, RegTensor<float>& x6, RegTensor<float>& x7,
                                                  RegTensor<float>& x8, MaskReg& c1, MaskReg& c2, MaskReg& c3,
                                                  MaskReg& c4, MaskReg& c5, MaskReg& c6, MaskReg& c7, MaskReg& c8)
{
    DO_SELECT_8(s, vreg_min, x, c);
}

__simd_callee__ inline void ApplyAttenMaskSelect6(RegTensor<float>& s1, RegTensor<float>& s2, RegTensor<float>& s3,
                                                  RegTensor<float>& s4, RegTensor<float>& s5, RegTensor<float>& s6,
                                                  RegTensor<float>& vreg_min, RegTensor<float>& x1,
                                                  RegTensor<float>& x2, RegTensor<float>& x3, RegTensor<float>& x4,
                                                  RegTensor<float>& x5, RegTensor<float>& x6, MaskReg& c1, MaskReg& c2,
                                                  MaskReg& c3, MaskReg& c4, MaskReg& c5, MaskReg& c6)
{
    DO_SELECT_6(s, vreg_min, x, c);
}

template <typename T>
__simd_callee__ inline void StoreAlign8(RegTensor<float>& v1, RegTensor<float>& v2, RegTensor<float>& v3,
                                        RegTensor<float>& v4, RegTensor<float>& v5, RegTensor<float>& v6,
                                        RegTensor<float>& v7, RegTensor<float>& v8, __ubuf__ T*& srcUb,
                                        const uint16_t i, const uint32_t s2BaseSize, MaskReg& preg_all)
{
    DO_STOREALIGN_8(T, srcUb, v, s2BaseSize, i, preg_all);
}

template <typename T>
__simd_callee__ inline void StoreAlign6(RegTensor<float>& v1, RegTensor<float>& v2, RegTensor<float>& v3,
                                        RegTensor<float>& v4, RegTensor<float>& v5, RegTensor<float>& v6,
                                        __ubuf__ T*& srcUb, const uint16_t i, const uint32_t s2BaseSize,
                                        MaskReg& preg_all)
{
    DO_STOREALIGN_6(T, srcUb, v, s2BaseSize, i, preg_all);
}

template <typename T>
__simd_callee__ inline void LoadInputDinterleave4(RegTensor<float>& x1, RegTensor<float>& x2, RegTensor<float>& x3,
                                                  RegTensor<float>& x4, RegTensor<float>& x5, RegTensor<float>& x6,
                                                  RegTensor<float>& x7, RegTensor<float>& x8, __ubuf__ T*& srcUb,
                                                  const uint16_t i, const uint32_t s2BaseSize)
{
    LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B32>(x1, x2, srcUb + i * s2BaseSize);
    LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B32>(x3, x4, srcUb + floatRepSize * 2 + i * s2BaseSize);
    LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B32>(x5, x6, srcUb + floatRepSize * 4 + i * s2BaseSize);
    LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B32>(x7, x8, srcUb + floatRepSize * 6 + i * s2BaseSize);
}

__simd_callee__ inline void ExpSub8(RegTensor<float>& e1, RegTensor<float>& o1, RegTensor<float>& e2,
                                    RegTensor<float>& o2, RegTensor<float>& e3, RegTensor<float>& o3,
                                    RegTensor<float>& e4, RegTensor<float>& o4, RegTensor<float>& x1,
                                    RegTensor<float>& x2, RegTensor<float>& x3, RegTensor<float>& x4,
                                    RegTensor<float>& x5, RegTensor<float>& x6, RegTensor<float>& x7,
                                    RegTensor<float>& x8, RegTensor<float>& vreg_max, MaskReg& preg_all)
{
    DO_EXPSUB_PAIRS_4(e, o, x, vreg_max, preg_all);
}

template <typename T, typename T2, typename OUTPUT_T, uint32_t s2BaseSize, bool hasAtten, PseTypeEnum pseMode>
__simd_callee__ static inline void ProcessVec1TailLoop512(__ubuf__ T* srcUb, __ubuf__ OUTPUT_T* pseUb,
                                                          __ubuf__ uint32_t* maskUb7, __ubuf__ uint32_t* maskUb8,
                                                          const uint32_t nPadding, uint32_t pltOriTailN3,
                                                          uint32_t pltOriTailN4, const uint16_t m,
                                                          const uint32_t pseStride, const float slopes,
                                                          const float posShift, const T scale, const T minValue)
{
    RegTensor<float> vreg_min;
    RegTensor<float> vreg_sel7;
    RegTensor<float> vreg_sel8;
    RegTensor<float> vreg_sel7_new;
    RegTensor<float> vreg_sel8_new;

    RegTensor<float> vreg_input_x7;
    RegTensor<float> vreg_input_x8;
    RegTensor<float> vreg_input_x7_new;
    RegTensor<float> vreg_input_x8_new;

    RegTensor<float> vreg_pse7;
    RegTensor<float> vreg_pse8;

    RegTensor<float> vreg_alibi1;
    RegTensor<float> vreg_alibi7;
    RegTensor<float> vreg_alibi8;

    MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

    MaskReg preg_ori_tail_n3 = UpdateMask<T>(pltOriTailN3);

    MaskReg preg_ori_tail_n4 = UpdateMask<T>(pltOriTailN4);

    MaskReg preg_compare7;
    MaskReg preg_compare8;

    Duplicate(vreg_min, minValue);
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign(vreg_input_x7, srcUb + floatRepSize * 6 + i * s2BaseSize);
        LoadAlign(vreg_input_x8, srcUb + floatRepSize * 7 + i * s2BaseSize);
        Muls(vreg_input_x7, vreg_input_x7, scale, preg_ori_tail_n3);
        Muls(vreg_input_x8, vreg_input_x8, scale, preg_ori_tail_n4);

        if constexpr (hasAtten == 1) {
            // atten mask
            LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(
                preg_compare7, (__ubuf__ uint32_t*&)maskUb7, nPadding);
            LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(
                preg_compare8, (__ubuf__ uint32_t*&)maskUb8, nPadding);

            Select(vreg_sel7, vreg_min, vreg_input_x7, preg_compare7);
            Select(vreg_sel8, vreg_min, vreg_input_x8, preg_compare8);

            Select(vreg_sel7_new, vreg_sel7, vreg_min, preg_ori_tail_n3);
            Select(vreg_sel8_new, vreg_sel8, vreg_min, preg_ori_tail_n4);

            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)srcUb + floatRepSize * 6 + i * s2BaseSize,
                                                         vreg_sel7_new, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)srcUb + floatRepSize * 7 + i * s2BaseSize,
                                                         vreg_sel8_new, preg_all);
        } else {
            Select(vreg_input_x7_new, vreg_input_x7, vreg_min, preg_ori_tail_n3);
            Select(vreg_input_x8_new, vreg_input_x8, vreg_min, preg_ori_tail_n4);

            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)srcUb + floatRepSize * 6 + i * s2BaseSize,
                                                         vreg_input_x7_new, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)srcUb + floatRepSize * 7 + i * s2BaseSize,
                                                         vreg_input_x8_new, preg_all);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

}  // namespace FaVectorApi

#endif  // VF_BASIC_BLOCK_UNALIGNED512_COMMON_H
