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
 * \file attenmask_arch35.h
 * \brief
 */

#ifndef ATTENMASK_ARCH35_H
#define ATTENMASK_ARCH35_H

#include "util_regbase.h"
#include "flash_attention_score_common_regbase_arch35.h"
#include "../const_def.h"
#include "../arch_info.h"

using namespace AscendC;
using namespace AscendC::Reg;
namespace regbaseutil {
struct AttenMaskInfo {
    int64_t attenMaskS2Size;
};

__aicore__ inline void BoolCopyInRegbase(LocalTensor<uint8_t>& dstTensor, GlobalTensor<uint8_t>& srcTensor,
                                         int64_t srcOffset, uint32_t s1Size, uint32_t s2Size, int64_t totalS2Size,
                                         int64_t s2BaseSize)
{
    if (s1Size == 0 || s2Size == 0) {
        return;
    }

    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = s1Size;
    dataCopyParams.blockLen = CeilDiv(s2Size, blockBytes);
    dataCopyParams.dstStride = CeilDiv(s2BaseSize, blockBytes) - dataCopyParams.blockLen;
    if (totalS2Size % blockBytes == 0 && s2Size % blockBytes == 0) {
        dataCopyParams.srcStride = (totalS2Size - s2Size) / blockBytes;
        DataCopy(dstTensor, srcTensor[srcOffset], dataCopyParams);
    } else {
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = s1Size;
        dataCopyExtParams.dstStride = CeilDiv(s2BaseSize, blockBytes) - CeilDiv(s2Size, blockBytes);
        dataCopyExtParams.blockLen = s2Size;
        dataCopyExtParams.srcStride = totalS2Size - s2Size;
        DataCopyPadExtParams<uint8_t> dataCopyPadParams;
        DataCopyPad(dstTensor, srcTensor[srcOffset], dataCopyExtParams, dataCopyPadParams);
    }
}

__aicore__ inline int64_t ComputeOffsetForCausal(const int64_t& delta, const uint32_t& s1BaseSize,
                                                 const uint32_t& s2BaseSize, const uint32_t& attenMaskS2Size,
                                                 const int64_t& vecCoreOffset)
{
    if (delta <= 0) {
        return AttentionCommon::Min(-1 * delta, s1BaseSize) + vecCoreOffset * attenMaskS2Size;
    }
    return (AttentionCommon::Min(delta, s2BaseSize) + vecCoreOffset) * attenMaskS2Size;
}

__aicore__ inline void AttenMaskCopyIn(TQue<QuePosition::VECIN, 1>& attenMaskInQue, GlobalTensor<uint8_t>& srcTensor,
                                       const RunInfo<true>& runInfo, const ConstInfo<true, false>& constInfo,
                                       const AttenMaskInfo& attenMaskInfo)
{
    // FIA's right-down causal offset for TND inference.
    int64_t deltaN = runInfo.actualS1Size - runInfo.actualS2Size;
    int64_t s1Offset = runInfo.s1oIdx * constInfo.s1BaseSize;
    int64_t s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * constInfo.s2BaseSize;
    LocalTensor<uint8_t> attenMaskUb = attenMaskInQue.template AllocTensor<uint8_t>();
    if (constInfo.isGqa) {
        const int64_t firstRow = runInfo.gS1Idx + runInfo.vecCoreOffset;
        for (int32_t i = 0; i < runInfo.halfS1RealSize; ++i) {
            const int64_t queryToken = (firstRow + i) / constInfo.gSize;
            const int64_t delta = queryToken - s2Offset - deltaN;
            const int64_t offset = ComputeOffsetForCausal(delta, constInfo.s1BaseSize, constInfo.s2BaseSize,
                                                          attenMaskInfo.attenMaskS2Size, 0);
            auto maskRow = attenMaskUb[i * constInfo.s2BaseSize];
            BoolCopyInRegbase(maskRow, srcTensor, offset, 1, runInfo.s2RealSize, attenMaskInfo.attenMaskS2Size,
                              constInfo.s2BaseSize);
        }
        attenMaskInQue.template EnQue(attenMaskUb);
        return;
    }
    int64_t delta = s1Offset - s2Offset - deltaN;
    int64_t maskOffset = ComputeOffsetForCausal(delta, constInfo.s1BaseSize, constInfo.s2BaseSize,
                                                attenMaskInfo.attenMaskS2Size, runInfo.vecCoreOffset);
    BoolCopyInRegbase(attenMaskUb, srcTensor, maskOffset, runInfo.halfS1RealSize, runInfo.s2RealSize,
                      attenMaskInfo.attenMaskS2Size, constInfo.s2BaseSize);
    attenMaskInQue.template EnQue(attenMaskUb);
}
}  // namespace regbaseutil

#endif
