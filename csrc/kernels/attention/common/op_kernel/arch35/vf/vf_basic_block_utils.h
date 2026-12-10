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
 * \file vf_basic_block_utils.h
 * \brief
 */
#ifndef VF_BASIC_BLOCK_UTILS_H
#define VF_BASIC_BLOCK_UTILS_H

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace FaVectorApi {
constexpr uint32_t floatRepSize = 64;
constexpr uint32_t halfRepSize = 128;
constexpr uint32_t blockBytesU8 = 32;
constexpr uint32_t NUM_264 = 264;
constexpr float fp8e4m3MaxValue = 448.0f;
constexpr float int8MaxValue = 127.0f;
constexpr float hifp8MaxValue = 32768.0f;
constexpr float hifp8ScaleValue = 16.0f;
constexpr float floatEps = 2.220446049250313e-16;
constexpr float LN2 = static_cast<float>(0.6931471806f);
constexpr float INV_LN2 = static_cast<float>(1.4426950409F);
/* **************************************************************************************************
 * Muls + Select(optional) + SoftmaxFlashV2 + Cast(fp32->fp16/bf16) + ND2NZ
 * ************************************************************************************************* */
using namespace Reg;

constexpr static AscendC::Reg::CastTrait castTraitNoneZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

constexpr static AscendC::Reg::CastTrait castTraitZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitOne = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitTwo = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitThree = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitRintZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitRintOne = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitRintTwo = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitRintThree = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitZeroMerge = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_ROUND,
};

/* **************************************************************************************************
 * Abs operation: Abs(dst_i, src_i, mask)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Sqrt operation: Sqrt(dst_i, src_i, mask)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Muls operation: Muls(dst_i, dst_i, val, mask)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Adds operation: Adds(dst_i, dst_i, val, mask)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Cast operation: Cast<DstT, SrcT, trait>(dst_i, src_i_sfx, mask)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Cast even/odd alternating: Cast<DstT, SrcT, castTraitZero/One>(dst_i_sfx, src_i, mask)
 * ************************************************************************************************* */
#define DO_CAST_EVEN_ODD_2(DstT, SrcT, even_pre, odd_pre, dst_sfx, mask)          \
    do {                                                                          \
        Cast<DstT, SrcT, castTraitZero>(even_pre##1##dst_sfx, even_pre##1, mask); \
        Cast<DstT, SrcT, castTraitOne>(odd_pre##1##dst_sfx, odd_pre##1, mask);    \
        Cast<DstT, SrcT, castTraitZero>(even_pre##2##dst_sfx, even_pre##2, mask); \
        Cast<DstT, SrcT, castTraitOne>(odd_pre##2##dst_sfx, odd_pre##2, mask);    \
    } while (0)

#define DO_CAST_EVEN_ODD_4(DstT, SrcT, even_pre, odd_pre, dst_sfx, mask)          \
    do {                                                                          \
        DO_CAST_EVEN_ODD_2(DstT, SrcT, even_pre, odd_pre, dst_sfx, mask);         \
        Cast<DstT, SrcT, castTraitZero>(even_pre##3##dst_sfx, even_pre##3, mask); \
        Cast<DstT, SrcT, castTraitOne>(odd_pre##3##dst_sfx, odd_pre##3, mask);    \
        Cast<DstT, SrcT, castTraitZero>(even_pre##4##dst_sfx, even_pre##4, mask); \
        Cast<DstT, SrcT, castTraitOne>(odd_pre##4##dst_sfx, odd_pre##4, mask);    \
    } while (0)

/* **************************************************************************************************
 * Interleave pairs: Interleave(dst_(2K-1)_sfx, dst_(2K)_sfx, src_K, src_K)
 * ************************************************************************************************* */

/* **************************************************************************************************
 * Declare N RegTensor<float> variables: name##1 .. name##N
 * ************************************************************************************************* */
#define VREG_FLOAT_DECL_6(name) \
    RegTensor<float> name##1;   \
    RegTensor<float> name##2;   \
    RegTensor<float> name##3;   \
    RegTensor<float> name##4;   \
    RegTensor<float> name##5;   \
    RegTensor<float> name##6

#define VREG_FLOAT_DECL_8(name) \
    VREG_FLOAT_DECL_6(name);    \
    RegTensor<float> name##7;   \
    RegTensor<float> name##8

/* **************************************************************************************************
 * Declare N even/odd float pairs: name##_even1..N, name##_odd1..N
 * ************************************************************************************************* */
#define VREG_FLOAT_DECL_EXP_PAIRS_4(name) \
    RegTensor<float> name##_even1;        \
    RegTensor<float> name##_odd1;         \
    RegTensor<float> name##_even2;        \
    RegTensor<float> name##_odd2;         \
    RegTensor<float> name##_even3;        \
    RegTensor<float> name##_odd3;         \
    RegTensor<float> name##_even4;        \
    RegTensor<float> name##_odd4

/* **************************************************************************************************
 * Declare N MaskReg comparison variables: preg_compare1 .. preg_compareN
 * ************************************************************************************************* */
#define VREG_PREG_COMPARE_DECL_6() \
    MaskReg preg_compare1;         \
    MaskReg preg_compare2;         \
    MaskReg preg_compare3;         \
    MaskReg preg_compare4;         \
    MaskReg preg_compare5;         \
    MaskReg preg_compare6

#define VREG_PREG_COMPARE_DECL_8() \
    VREG_PREG_COMPARE_DECL_6();    \
    MaskReg preg_compare7;         \
    MaskReg preg_compare8

/* **************************************************************************************************
 * Or even/odd pair: Or((uint16_t&)dst_K_sfx, (uint16_t&)even_K_sfx, (uint16_t&)odd_K_sfx, mask)
 * ************************************************************************************************* */
#define DO_OR_2(dst, even, odd, sfx, mask)                                                                           \
    do {                                                                                                             \
        Or((RegTensor<uint16_t>&)dst##1##sfx, (RegTensor<uint16_t>&)even##1##sfx, (RegTensor<uint16_t>&)odd##1##sfx, \
           mask);                                                                                                    \
        Or((RegTensor<uint16_t>&)dst##2##sfx, (RegTensor<uint16_t>&)even##2##sfx, (RegTensor<uint16_t>&)odd##2##sfx, \
           mask);                                                                                                    \
    } while (0)

#define DO_OR_4(dst, even, odd, sfx, mask)                                                                           \
    do {                                                                                                             \
        DO_OR_2(dst, even, odd, sfx, mask);                                                                          \
        Or((RegTensor<uint16_t>&)dst##3##sfx, (RegTensor<uint16_t>&)even##3##sfx, (RegTensor<uint16_t>&)odd##3##sfx, \
           mask);                                                                                                    \
        Or((RegTensor<uint16_t>&)dst##4##sfx, (RegTensor<uint16_t>&)even##4##sfx, (RegTensor<uint16_t>&)odd##4##sfx, \
           mask);                                                                                                    \
    } while (0)

/* **************************************************************************************************
 * ExpSub even/odd pairs: ExpSub(even_K ← inp_(2K-1)), ExpSub(odd_K ← inp_(2K))
 * ************************************************************************************************* */
#define DO_EXPSUB_PAIRS_4(even, odd, inp, maxreg, mask) \
    do {                                                \
        ExpSub(even##1, inp##1, maxreg, mask);          \
        ExpSub(odd##1, inp##2, maxreg, mask);           \
        ExpSub(even##2, inp##3, maxreg, mask);          \
        ExpSub(odd##2, inp##4, maxreg, mask);           \
        ExpSub(even##3, inp##5, maxreg, mask);          \
        ExpSub(odd##3, inp##6, maxreg, mask);           \
        ExpSub(even##4, inp##7, maxreg, mask);          \
        ExpSub(odd##4, inp##8, maxreg, mask);           \
    } while (0)

/* **************************************************************************************************
 * Select operation: Select(sel_K, min, inp_K, cmp_K)
 * ************************************************************************************************* */
#define DO_SELECT_6(sel, mins, inp, cmp)      \
    do {                                      \
        Select(sel##1, mins, inp##1, cmp##1); \
        Select(sel##2, mins, inp##2, cmp##2); \
        Select(sel##3, mins, inp##3, cmp##3); \
        Select(sel##4, mins, inp##4, cmp##4); \
        Select(sel##5, mins, inp##5, cmp##5); \
        Select(sel##6, mins, inp##6, cmp##6); \
    } while (0)

#define DO_SELECT_8(sel, mins, inp, cmp)      \
    do {                                      \
        DO_SELECT_6(sel, mins, inp, cmp);     \
        Select(sel##7, mins, inp##7, cmp##7); \
        Select(sel##8, mins, inp##8, cmp##8); \
    } while (0)

/* **************************************************************************************************
 * LoadAlign sequential: LoadAlign(reg_K, buf + floatRepSize*(K-1) + idx*stride)
 * ************************************************************************************************* */
#define DO_LOADALIGN_6(reg, buf, stride, idx)                     \
    do {                                                          \
        LoadAlign(reg##1, buf + floatRepSize * 0 + idx * stride); \
        LoadAlign(reg##2, buf + floatRepSize * 1 + idx * stride); \
        LoadAlign(reg##3, buf + floatRepSize * 2 + idx * stride); \
        LoadAlign(reg##4, buf + floatRepSize * 3 + idx * stride); \
        LoadAlign(reg##5, buf + floatRepSize * 4 + idx * stride); \
        LoadAlign(reg##6, buf + floatRepSize * 5 + idx * stride); \
    } while (0)

#define DO_LOADALIGN_8(reg, buf, stride, idx)                     \
    do {                                                          \
        DO_LOADALIGN_6(reg, buf, stride, idx);                    \
        LoadAlign(reg##7, buf + floatRepSize * 6 + idx * stride); \
        LoadAlign(reg##8, buf + floatRepSize * 7 + idx * stride); \
    } while (0)

/* **************************************************************************************************
 * LoadAlign for mask: LoadAlign<u32, POST_MODE_UPDATE, DIST_DS>(cmp_K, mub_K, pad)
 * ************************************************************************************************* */
#define DO_LOADALIGN_MASK_6(cmp, mub, pad)                                                                    \
    do {                                                                                                      \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##1, mub##1, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##2, mub##2, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##3, mub##3, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##4, mub##4, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##5, mub##5, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##6, mub##6, pad); \
    } while (0)

#define DO_LOADALIGN_MASK_8(cmp, mub, pad)                                                                    \
    do {                                                                                                      \
        DO_LOADALIGN_MASK_6(cmp, mub, pad);                                                                   \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##7, mub##7, pad); \
        LoadAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_DS>(cmp##8, mub##8, pad); \
    } while (0)

/* **************************************************************************************************
 * StoreAlign sequential: StoreAlign<T, DIST_NORM_B32>(buf + floatRepSize*(K-1) + idx*stride, val_K, mask)
 * ************************************************************************************************* */
#define DO_STOREALIGN_6(T, buf, val, stride, idx, mask)                                                           \
    do {                                                                                                          \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 0 + idx * stride, val##1, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 1 + idx * stride, val##2, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 2 + idx * stride, val##3, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 3 + idx * stride, val##4, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 4 + idx * stride, val##5, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 5 + idx * stride, val##6, \
                                                     mask);                                                       \
    } while (0)

#define DO_STOREALIGN_8(T, buf, val, stride, idx, mask)                                                           \
    do {                                                                                                          \
        DO_STOREALIGN_6(T, buf, val, stride, idx, mask);                                                          \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 6 + idx * stride, val##7, \
                                                     mask);                                                       \
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)buf + floatRepSize * 7 + idx * stride, val##8, \
                                                     mask);                                                       \
    } while (0)

/* **************************************************************************************************
 * maskUb reference-pointer declarations: __ubuf__ uint32_t *&maskUbN
 * ************************************************************************************************* */
#define VREG_FLOAT_MASKUB_REF_6_DECL                                                       \
    __ubuf__ uint32_t *&maskUb1, __ubuf__ uint32_t *&maskUb2, __ubuf__ uint32_t *&maskUb3, \
        __ubuf__ uint32_t *&maskUb4, __ubuf__ uint32_t *&maskUb5, __ubuf__ uint32_t *&maskUb6

#define VREG_FLOAT_MASKUB_REF_8_DECL \
    VREG_FLOAT_MASKUB_REF_6_DECL, __ubuf__ uint32_t *&maskUb7, __ubuf__ uint32_t *&maskUb8

/* **************************************************************************************************
 * maskUb plain pointer declarations: __ubuf__ uint32_t * maskUbN
 * ************************************************************************************************* */
#define VREG_FLOAT_MASKUB_6_DECL                                                                                    \
    __ubuf__ uint32_t *maskUb1, __ubuf__ uint32_t *maskUb2, __ubuf__ uint32_t *maskUb3, __ubuf__ uint32_t *maskUb4, \
        __ubuf__ uint32_t *maskUb5, __ubuf__ uint32_t *maskUb6

#define VREG_FLOAT_MASKUB_8_DECL VREG_FLOAT_MASKUB_6_DECL, __ubuf__ uint32_t *maskUb7, __ubuf__ uint32_t *maskUb8

/* **************************************************************************************************
 * maskUb local initialization: __ubuf__ uint32_t * maskUbN = (__ubuf__ uint32_t *)(maskTensor.GetPhyAddr() + offset)
 * ************************************************************************************************* */
#define DO_MASKUB_INIT_8(maskTensor)                                                               \
    __ubuf__ uint32_t* maskUb1 = (__ubuf__ uint32_t*)maskTensor.GetPhyAddr();                      \
    __ubuf__ uint32_t* maskUb2 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize);     \
    __ubuf__ uint32_t* maskUb3 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 2); \
    __ubuf__ uint32_t* maskUb4 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 3); \
    __ubuf__ uint32_t* maskUb5 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 4); \
    __ubuf__ uint32_t* maskUb6 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 5); \
    __ubuf__ uint32_t* maskUb7 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 6); \
    __ubuf__ uint32_t* maskUb8 = (__ubuf__ uint32_t*)(maskTensor.GetPhyAddr() + floatRepSize * 7)

}  // namespace FaVectorApi

#endif  // VF_BASIC_BLOCK_UTILS_H
