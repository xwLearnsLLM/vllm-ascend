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
 * \file mega_pool_common.h
 * \brief
 */

#ifndef MEGA_POOL_COMMON_H
#define MEGA_POOL_COMMON_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

using namespace AscendC;

namespace MegaPool {
template <typename T>
__aicore__ inline T CeilDivT(T num1, T num2)
{
    if (num2 == 0) {
        return static_cast<T>(0);
    }
    T quotient = num1 / num2;
    T remainder = num1 % num2;
    if (remainder != 0 && ((num1 > 0 && num2 > 0) || (num1 < 0 && num2 < 0))) {
        return quotient + 1;
    }
    return quotient;
}

template <typename T>
__aicore__ inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

template <typename T>
__aicore__ inline T Trunc(T num, T rnd)
{
    return ((rnd) == 0) ? 0 : (((num) / (rnd) * (rnd)));
}

template <typename T>
__aicore__ inline T FloorPow2(T num)
{
    if (num == 0) return 1;
    for (uint32_t i = 1; i < sizeof(T) * 8; i <<= 1) {
        num |= (num >> i);
    }
    return num - (num >> 1);
}

template <typename T>
__aicore__ inline T CeilPow2(T num)
{
    if (num <= 1) return 1;
    num--;
    for (uint32_t i = 1; i < sizeof(T) * 8; i <<= 1) {
        num |= (num >> i);
    }
    num++;
    return num;
}

struct Vec1SplitInfo {
    uint32_t dealSeqStartIdx = 0;
    uint32_t dealSeqCnt = 0;
    uint32_t dBaseSize = 0;
    uint32_t vec1GroupSize = 0;
    uint32_t vec1GroupNum = 0;
    uint32_t dealTcSize = 0;
    uint32_t dealTcNum = 0;
    uint32_t dealBatchNum = 0;
    uint32_t preDealTcSize = 0;
    uint32_t preDealBatchNum = 0;
    uint32_t curBStart = 0;
    uint32_t curSStart = 0;
    uint32_t curCompressedCnt = 0;
    uint32_t preCompressedCnt = 0;
    uint32_t totalCompressedCnt = 0;
    uint32_t tcSplitSize = 0;
    uint32_t dSplitSize = 0;
    uint32_t dLoopCount = 0;
};

struct CmpBlockInfo {
    __aicore__ inline CmpBlockInfo(){};
    __aicore__ inline CmpBlockInfo(uint32_t bIdx, uint32_t sIdx, bool needReset = false)
        : bIdx(bIdx), sIdx(sIdx), needReset(needReset){};

    uint32_t bIdx = 0U;
    uint32_t sIdx = 0U;
    uint32_t bSeqUsed = 0U;
    uint32_t bStartPos = 0U;
    bool needReset = false;
    bool isFirst = true;

    uint32_t headSeqCnt = 0U;
    uint32_t validSeqCnt = 0U;
    uint32_t tailSeqCnt = 0U;
    bool isCompress = 0U;
};

struct BasicBlockInfo {
    uint32_t bIdx = 0;
    uint32_t sIdx = 0;
    uint32_t compressedTcNum = 0;
    uint32_t dealSeqCnt = 0;
    uint32_t dealTcNum = 0;
};

struct BatchInfo {
    uint32_t tcNum = 0;
    uint32_t compressedTcNum = 0;
    uint32_t remSeqCnt = 0;
    uint32_t seqCnt = 0;
    uint32_t seqUsedCnt = 0;
    uint32_t headHolderSeq = 0;
    uint32_t bStartPos = 0;
    uint32_t bIdx = 0;
    uint32_t sIdx = 0;
};

struct ConstInfo {
    // 整个AICORE的任务信息, 左闭右开区间[ (bStart, s2Start), (bEnd, s2End) )

    // 分核相关
    uint32_t usedCoreNum = 0;
    uint32_t dBaseSize = 0;
    uint32_t mBaseSize = 0;
    uint32_t dBasicBlockNum = 0;
    uint32_t coreGroupNum = 0;
    uint32_t dIdx = 0;
    uint32_t batchConsistency = 0;  // batch一致性等级, ==BATCH_CONSISTENCY时关闭切K/动态D分块/h错位
    uint32_t bIdxOfLastTc = 0;

    // shape及参数
    uint32_t batchSize = 0;
    uint32_t hSize = 0;
    uint32_t headDim = 0;
    uint32_t cmpRatio = 0;
    uint64_t stateCacheStrideDim0 = 0;

    uint32_t curGroupIdx = 0;

    // pageAttention
    uint32_t blockSize = 0;

    // workSpace
    uint32_t dbWorkspaceRatio = 1;
    uint64_t mm1KvResSize = 0;
    uint64_t mm1ScoreResSize = 0;
    uint64_t stateCacheSnapshotOffset = 0;
    uint64_t stateCacheSnapshotSize = 0;

    uint32_t aiCoreIdx = 0;

    uint64_t dbSize = 0;
};

struct RunInfo {
    bool isValid = false;
    uint32_t cubeDbIdx = 0;  // kernel主循环索引

    // 增加字段
    uint32_t dealTcNum = 0;
    // 右边相关信息
    uint32_t bStart = 0;
    uint32_t sStart = 0;
    uint32_t dealSeqCnt = 0;
    // 左边相关信息
    uint32_t preBStart = 0;
    uint32_t preSStart = 0;
    uint32_t preDealSeqCnt = 0;   // 左边需要处理的s大小
    uint32_t preFirstSeqCnt = 0;  // 左边首块大小

    uint32_t bEnd = 0;
    uint32_t sEnd = 0;
    uint32_t bStartSeqIdx = 0;
    uint32_t bEndSeqIdx = 0;

    // v2分核信息 sc是左闭右开
    uint32_t scStart = 0;
    uint32_t scEnd = 0;
    uint32_t dealScSize = 0;

    uint64_t vec1ResOffset = 0;
};

struct Vec1RunInfo {
    // vec相关信息，一次syncAll需处理数据的起始索引
    uint32_t c1v1DbIdx = 0;  // vec1 doubleBuffer索引
    uint32_t v1v2DbIdx = 0;  // v1v2 doubleBuffer索引
    uint32_t bStart = 0;
    uint32_t sStart = 0;
    uint32_t dealTcNum = 0;
    uint32_t dealScSize = 0;
};

struct MSplitInfo {
    uint32_t vecStartB = 0U;
    uint32_t vecStartS = 0U;
    uint32_t vecEndB = 0U;
    uint32_t vecEndS = 0U;
    uint32_t dealTcNum = 0U;
    // vec1Res offset
    uint64_t vec1StartOffset = 0;
    uint64_t vec1ResOffset = 0;
};

// BUFFER的字节数
inline constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
inline constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384;
inline constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768;
inline constexpr uint32_t BUFFER_SIZE_BYTE_64K = 65536;

// BLOCK和REPEAT的字节数
inline constexpr uint32_t BYTE_BLOCK = 32UL;
inline constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
// BLOCK和REPEAT的FP32元素数
inline constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);          // 8
inline constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);  // 64
inline constexpr uint32_t REPEAT_MAX_NUM = 255;
inline constexpr uint32_t MAX_R = 256;

inline constexpr uint32_t NZ_FRACTAL_DIM = 16;
inline constexpr uint32_t WEIGHT_MATRIX_NUM = 2;
inline constexpr uint32_t STATE_INTERLEAVE_FACTOR = 2;

template <typename C>
__aicore__ inline constexpr uint32_t BlockElementNum()
{
    return static_cast<uint32_t>(BYTE_BLOCK / sizeof(C));
}

template <typename T>
__aicore__ inline void CopySingleMatrixNDToNZ(LocalTensor<T> l1Tensor, const GlobalTensor<T> gmTensor, uint32_t nValue,
                                              uint32_t dValue, uint32_t srcDValue, uint32_t dstNzC0Stride)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = nValue;        // nd矩阵的行数
    nd2nzPara.dValue = dValue;        // nd矩阵的列数
    nd2nzPara.srcDValue = srcDValue;  // 同一nd矩阵相邻行起始地址间的偏移

    nd2nzPara.dstNzC0Stride = dstNzC0Stride;
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(l1Tensor, gmTensor, nd2nzPara);
}
}  // namespace MegaPool
#endif
