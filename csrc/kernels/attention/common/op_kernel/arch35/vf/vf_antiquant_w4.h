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
 * \file vf_antiquant_w4.h
 * \brief
 */

#ifndef VF_ANTIQUANT_W4_H
#define VF_ANTIQUANT_W4_H

namespace FaVectorApi {
// w4转Q_T
static constexpr Reg::CastTrait castTraitW4 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                               RoundMode::UNKNOWN};

template <typename Q_T, typename KV_T, uint32_t baseSize, bool hasOffset = false>
__simd_vf__ void AntiquantVFImplFP4_norm(__ubuf__ uint8_t* ubSrcAddr, __ubuf__ Q_T* ubDstAddr,
                                         __ubuf__ Q_T* ubScalerSrcAddr, uint32_t dealRowCount)
{
    Reg::RegTensor<fp4x2_e2m1_t> w_nd_f4;
    Reg::RegTensor<bfloat16_t> w_nd_bf16;
    Reg::RegTensor<bfloat16_t> v_mul_res;
    Reg::RegTensor<bfloat16_t> scale;

    Reg::MaskReg preg_0;
    preg_0 = Reg::CreateMask<Q_T, Reg::MaskPattern::ALL>();

    uint32_t blockStride = dealRowCount + 1;
    uint32_t repeatStride = 1;
    const uint16_t colLoopCnt = static_cast<uint16_t>(baseSize / 128);

    for (uint16_t colLoopIdx = 0; colLoopIdx < colLoopCnt; colLoopIdx++) {
        __ubuf__ Q_T* ubDstAddrTmp = ubDstAddr + blockStride * 128 * colLoopIdx;
        __ubuf__ uint8_t* ubSrcTemp = ubSrcAddr + colLoopIdx * 64;
        __ubuf__ Q_T* ubScalerSrcAddrTemp = ubScalerSrcAddr + colLoopIdx * 8;  // 每次内层循环开始的ub
        for (uint16_t i = 0; i < static_cast<uint16_t>(dealRowCount); i++) {
            Reg::LoadAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK4_B8>(
                (Reg::RegTensor<uint8_t>&)w_nd_f4, ubSrcTemp, baseSize / 2);  // 每次ub往后偏移baseSize / 2

            // cast操作
            Reg::Cast<bfloat16_t, KV_T, castTraitW4>(w_nd_bf16, (Reg::RegTensor<KV_T>&)w_nd_f4, preg_0);
            // 加载 scale
            Reg::LoadAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
                scale, (__ubuf__ bfloat16_t*&)ubScalerSrcAddrTemp, 8 * colLoopCnt);
            // mul操作
            Reg::Mul<bfloat16_t, Reg::MaskMergeMode::ZEROING>(v_mul_res, w_nd_bf16, scale, preg_0);

            // 将输出结果copy到UB
            Reg::StoreAlign<Q_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                ubDstAddrTmp, v_mul_res, blockStride, repeatStride, preg_0);
        }
    }
}

template <typename Q_T, typename KV_T, uint32_t baseSize, bool hasOffset = false>
__aicore__ inline void AntiquantVFFP4_norm(LocalTensor<KV_T>& antiqInUb, LocalTensor<Q_T>& antiqResUb,
                                           LocalTensor<Q_T>& antiqScaleUb, uint32_t dealRowCount)
{
    __ubuf__ uint8_t* ubSrcAddr = (__ubuf__ uint8_t*)(antiqInUb.GetPhyAddr());
    __ubuf__ Q_T* ubDstAddr = (__ubuf__ Q_T*)(antiqResUb.GetPhyAddr());
    __ubuf__ Q_T* ubScalerSrcAddr = (__ubuf__ Q_T*)antiqScaleUb.GetPhyAddr();

    AntiquantVFImplFP4_norm<Q_T, KV_T, baseSize, hasOffset>(ubSrcAddr, ubDstAddr, ubScalerSrcAddr, dealRowCount);
}

template <typename Q_T, typename KV_T>
__simd_callee__ inline void CastMulStoreW4GroupNz(Reg::RegTensor<KV_T>& vKvData, Reg::RegTensor<bfloat16_t>& vRes,
                                                  Reg::RegTensor<bfloat16_t>& vScale, __ubuf__ Q_T* ubDstAddr,
                                                  __ubuf__ uint8_t* ubSrcAddr, Reg::MaskReg& kvTypeMaskAll,
                                                  Reg::MaskReg& qTypeMaskAll)
{
    Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK4_B8>((Reg::RegTensor<uint8_t>&)vKvData, ubSrcAddr);
    Reg::Cast<bfloat16_t, KV_T, castTraitW4>(vRes, vKvData, kvTypeMaskAll);
    Reg::Mul<bfloat16_t, Reg::MaskMergeMode::ZEROING>(vRes, vRes, vScale, qTypeMaskAll);
    Reg::StoreAlign<Q_T, Reg::StoreDist::DIST_NORM_B16>(ubDstAddr, vRes, qTypeMaskAll);
}

template <typename Q_T, typename KV_T, uint32_t baseSize>
__aicore__ inline void AntiquantVFImplW4PerTokenGroupNz(LocalTensor<KV_T>& antiqInUb, LocalTensor<Q_T>& antiqResUb,
                                                        LocalTensor<Q_T>& antiqScaleUb, uint32_t dealRowCount,
                                                        uint32_t copyTotalS)
{
    __VEC_SCOPE__
    {
        __ubuf__ uint8_t* ubSrcAddr = (__ubuf__ uint8_t*)(antiqInUb.GetPhyAddr());
        __ubuf__ Q_T* ubDstAddr = (__ubuf__ Q_T*)(antiqResUb.GetPhyAddr());
        __ubuf__ bfloat16_t* ubScaleAddr = (__ubuf__ bfloat16_t*)antiqScaleUb.GetPhyAddr();

        Reg::RegTensor<KV_T> vKvData;
        Reg::RegTensor<bfloat16_t> vScaleFirst, vScaleBack, vRes;

        Reg::MaskReg kvTypeMaskAll = Reg::CreateMask<Q_T, Reg::MaskPattern::ALL>();
        Reg::MaskReg qTypeMaskAll = Reg::CreateMask<Q_T, Reg::MaskPattern::ALL>();  // Q_T 所有元素（共128个）

        // UB总共dealRowCount行 * baseSize列，每次处理8行 * 16列 = 128个元素
        const uint32_t rowBaseSize = 8;    // 8行
        const uint32_t colBaseSize = 16;   // 16列
        const uint32_t dealBaseNum = 128;  // 128个元素
        const uint32_t doubleRowBaseSize = 16;

        const uint32_t rowScaleStride = doubleRowBaseSize;
        const uint32_t rowDstStride = doubleRowBaseSize * colBaseSize;
        const uint32_t rowSrcStride = doubleRowBaseSize * colBaseSize / 2;
        const uint32_t colDstStride = dealRowCount * colBaseSize;
        const uint32_t colSrcStride = (dealRowCount * colBaseSize / 2 + 31) / 32 * 32;  // 32B对齐
        const uint16_t innerLoopCnt = 2;  // D方向，每个group内部的VF基本块循环次数（=2）
        const uint16_t colLoopCnt = static_cast<uint16_t>(baseSize / (colBaseSize * innerLoopCnt));
        const uint16_t rowLoopCnt =
            static_cast<uint16_t>((dealRowCount + doubleRowBaseSize - 1) / doubleRowBaseSize);  // 16行对齐
        const uint32_t colScaleStride = (copyTotalS + 31) / 32 * 32;  // 伪量化参数32byte对齐

        for (uint16_t rowLoop = 0; rowLoop < rowLoopCnt; rowLoop++) {
            uint16_t rowLoopIdx = rowLoopCnt - 1 - rowLoop;
            for (uint16_t colLoopIdx = 0; colLoopIdx < colLoopCnt; colLoopIdx++) {
                __ubuf__ bfloat16_t* ubScaleAddrTmp =
                    ubScaleAddr + rowScaleStride * rowLoopIdx + colLoopIdx * colScaleStride;
                Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_E2B_B16>(vScaleFirst, ubScaleAddrTmp);
                Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_E2B_B16>(vScaleBack, ubScaleAddrTmp + rowBaseSize);
                for (uint16_t innerLoopIdx = 0; innerLoopIdx < innerLoopCnt; innerLoopIdx++) {
                    __ubuf__ uint8_t* ubSrcTemp = ubSrcAddr + rowSrcStride * rowLoopIdx +
                                                  colLoopIdx * innerLoopCnt * colSrcStride +
                                                  innerLoopIdx * colSrcStride;
                    __ubuf__ Q_T* ubDstAddrTmp = ubDstAddr + rowDstStride * rowLoopIdx +
                                                 colLoopIdx * innerLoopCnt * colDstStride + innerLoopIdx * colDstStride;
                    // 后半组
                    CastMulStoreW4GroupNz<Q_T, KV_T>(vKvData, vRes, vScaleBack, ubDstAddrTmp + dealBaseNum,
                                                     ubSrcTemp + 64, kvTypeMaskAll, qTypeMaskAll);
                    // 前半组
                    CastMulStoreW4GroupNz<Q_T, KV_T>(vKvData, vRes, vScaleFirst, ubDstAddrTmp, ubSrcTemp, kvTypeMaskAll,
                                                     qTypeMaskAll);
                }
            }
        }
    }
}

// FIA V5 AntiqScaleByVF: expand an E8M0 exponent into the BF16 bit pattern.
__simd_callee__ inline void LoadE8M0ScaleAsBf16(__ubuf__ uint8_t* src, Reg::RegTensor<bfloat16_t>& result,
                                                Reg::MaskReg& mask)
{
    Reg::RegTensor<uint8_t> bytes;
    Reg::RegTensor<uint16_t> bits, zero, nanExponent, minScale, nan;
    Reg::MaskReg nonzero, isNumber;
    Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(bytes, src);
    Reg::ShiftLefts(bits, (Reg::RegTensor<uint16_t>&)bytes, static_cast<int16_t>(7), mask);
    Reg::Duplicate(zero, static_cast<uint16_t>(0x0000));
    Reg::Duplicate(nanExponent, static_cast<uint16_t>(0x7f80));
    Reg::Duplicate(minScale, static_cast<uint16_t>(0x0040));
    Reg::Duplicate(nan, static_cast<uint16_t>(0x7fff));
    Reg::Compare<uint16_t, CMPMODE::NE>(nonzero, bits, zero, mask);
    Reg::Select(bits, bits, minScale, nonzero);
    Reg::Compare<uint16_t, CMPMODE::NE>(isNumber, bits, nanExponent, mask);
    Reg::Select((Reg::RegTensor<uint16_t>&)result, bits, nan, isNumber);
}

}  // namespace FaVectorApi
#endif
