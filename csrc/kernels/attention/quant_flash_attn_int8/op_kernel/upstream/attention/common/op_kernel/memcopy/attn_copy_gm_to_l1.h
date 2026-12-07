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
 * \file attn_copy_gm_to_l1.h
 * \brief
 */
#ifndef COPY_GM_TO_L1_H
#define COPY_GM_TO_L1_H

#include "../../../../../../../common/op_kernel/memcopy/gm_layout.h"
#include "fa_l1_tensor.h"
#include "../../../../../../../common/op_kernel/const_def.h"

template <typename T>
__aicore__ inline void CopySingleMatrixNDToNZ(LocalTensor<T> l1Tensor, const GlobalTensor<T> gmTensor, uint32_t nValue,
                                              uint32_t dValue, uint32_t srcDValue, uint32_t dstNzC0Stride)
{
    constexpr uint32_t SRCDVALUE_LIMIT = 65536;
    Nd2NzParams nd2nzPara;
    if (unlikely(srcDValue < SRCDVALUE_LIMIT)) {
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = nValue;        // nd矩阵的行数
        nd2nzPara.dValue = dValue;        // nd矩阵的列数
        nd2nzPara.srcDValue = srcDValue;  // 同一nd矩阵相邻行起始地址间的偏移
        nd2nzPara.dstNzC0Stride = dstNzC0Stride;
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        DataCopy(l1Tensor, gmTensor, nd2nzPara);
    } else {
        constexpr uint32_t BLOCK_ELEMENT_CNT = AttentionCommon::BYTE_BLOCK / sizeof(T);
        uint64_t l1Offset = 0;
        uint64_t gmOffset = 0;
        nd2nzPara.dstNzC0Stride = dstNzC0Stride;
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = 1;
        nd2nzPara.dValue = dValue;
        nd2nzPara.srcDValue = dValue;
        for (uint32_t i = 0; i < nValue; i++) {
            DataCopy(l1Tensor[l1Offset], gmTensor[gmOffset], nd2nzPara);
            gmOffset += srcDValue;
            l1Offset += BLOCK_ELEMENT_CNT;
        }
    }
}

struct GmKvCoord {
    uint32_t bIdx;
    uint32_t n2Idx;
    uint32_t s2Idx;
    uint32_t dIdx;
    uint32_t s2DealSize;
    uint32_t dDealSize;
};

template <typename KV_T, GmFormat GM_FORMAT, L1Format L1_FORMAT = L1Format::NZ>
class CopyKvGmToL1 {
public:
    template <typename FaGmTensorType>
    __aicore__ inline void operator()(FaL1Tensor<KV_T, L1_FORMAT>& dstTensor, FaGmTensorType& srcTensor,
                                      GmKvCoord& gmCoord)
    {
        static_assert(
            GM_FORMAT == GmFormat::PA_BnBsND || GM_FORMAT == GmFormat::PA_BnNBsD || GM_FORMAT == GmFormat::PA_NZ,
            "INT8 QFA requires a paged KV layout");
        auto& offsetCalculator = srcTensor.offsetCalculator;
        uint32_t copyFinishRowCnt = 0;
        uint32_t curS2Idx = gmCoord.s2Idx;
        constexpr uint32_t blockElementCnt = AttentionCommon::BYTE_BLOCK / sizeof(KV_T);
        while (copyFinishRowCnt < gmCoord.s2DealSize) {
            // 获取需要拷贝的行数
            uint32_t copyRowCnt = offsetCalculator.GetBlockSize() - curS2Idx % offsetCalculator.GetBlockSize();
            if (copyFinishRowCnt + copyRowCnt > gmCoord.s2DealSize) {
                copyRowCnt = gmCoord.s2DealSize - copyFinishRowCnt;  // 一个block未拷满
            }

            // 计算offset
            uint64_t gmOffset = offsetCalculator.GetOffset(gmCoord.bIdx, gmCoord.n2Idx, curS2Idx, gmCoord.dIdx);
            uint64_t l1Offset = copyFinishRowCnt * blockElementCnt;

            // 拷贝数据
            if constexpr (GM_FORMAT == GmFormat::PA_NZ) {
                DataCopyParams intriParams;
                intriParams.blockCount = gmCoord.dDealSize / blockElementCnt;
                intriParams.blockLen = copyRowCnt;
                intriParams.dstStride = dstTensor.rowCount - copyRowCnt;
                intriParams.srcStride = offsetCalculator.GetBlockSize() - copyRowCnt;
                DataCopy(dstTensor.tensor[l1Offset], srcTensor.gmTensor[gmOffset], intriParams);
            } else {
                CopySingleMatrixNDToNZ(dstTensor.tensor[l1Offset], srcTensor.gmTensor[gmOffset], copyRowCnt,
                                       gmCoord.dDealSize, offsetCalculator.GetStrideBlockSize(), dstTensor.rowCount);
            }

            // 更新完成拷贝的行数和s2Idx
            copyFinishRowCnt += copyRowCnt;
            curS2Idx += copyRowCnt;
        }
    }
};

#endif
