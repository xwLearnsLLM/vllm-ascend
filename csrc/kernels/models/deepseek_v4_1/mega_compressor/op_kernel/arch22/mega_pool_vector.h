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
 * \file mega_pool_vector.h
 * \brief
 */

#ifndef MEGA_POOL_VECTOR_H
#define MEGA_POOL_VECTOR_H

#include "mega_pool_common.h"
#include "mega_pool_tools.h"
#include "mega_pool_vector_utils.h"
#include "mega_pool_softmax.h"
#include "adv_api/normalization/rmsnorm.h"

using namespace AscendC;

namespace MegaPool {
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

class PoolVector {
public:
    // =================================类型定义区=================================
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using X_T = bfloat16_t;

    __aicore__ inline PoolVector(){};
    // =================================设置参数=================================
    __aicore__ inline void InitParams(const ConstInfo& constInfo, const optiling::MegaPoolRmsNormParams& rmsNormParams,
                                      const PoolTools& tools);
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate,
                                __gm__ uint8_t* stateCache, __gm__ uint8_t* normWeight, __gm__ uint8_t* ape,
                                __gm__ uint8_t* stateBlockTable, __gm__ uint8_t* cuSeqlens, __gm__ uint8_t* seqUsed,
                                __gm__ uint8_t* startPos, __gm__ uint8_t* cmpKvOut);
    // =================================资源管理=================================
    __aicore__ inline void InitBuffers(TPipe* pipe);
    __aicore__ inline void ZeroInvalidOutputRows(uint32_t tokenSize);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    // =================================执行计算=================================
    __aicore__ inline void ComputeVec1(const Vec1RunInfo& info);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<T> kvMm1ResGm, GlobalTensor<T> scoreMm1ResGm,
                                                GlobalTensor<T> stateCacheSnapshotGm);
    __aicore__ inline bool IsPotentialStateCacheConflict();
    __aicore__ inline bool NeedBatchPrefixSnapshot(uint64_t startPos, uint32_t seqUsed);
    __aicore__ inline void SetStateCacheSnapshotEnabled(bool enabled);
    __aicore__ inline void SnapshotStateCache();

protected:
    GlobalTensor<T> scoreMm1ResGm_;
    GlobalTensor<T> kvMm1ResGm_;

private:
    __aicore__ inline uint32_t GetSeqUsed(uint32_t bIdx);
    __aicore__ inline uint32_t GetStartPos(uint32_t bIdx);
    __aicore__ inline uint32_t GetSeqLength(uint32_t bIdx);
    __aicore__ inline void DealVec1BaseBlock(const Vec1RunInfo& info, MegaPoolVec1SliceIterator& sliceIterator,
                                             uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void CopyInApe(const LocalTensor<T>& apeUb, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void AddApeToScore(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& apeUb,
                                         const Vec1SliceInfo& sliceInfo, uint32_t dDealSize);
    template <typename O>
    __aicore__ inline void DataCopyAlignUbToUb(const LocalTensor<O> dstLocal, const LocalTensor<O> srcLocal,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O>
    __aicore__ inline void DataCopyAlignGmToUb(const LocalTensor<O> dstLocal, const GlobalTensor<O> srcGm,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O>
    __aicore__ inline void DataCopyAlignUbToGm(const GlobalTensor<O> dstGm, const LocalTensor<O> srcLocal,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O>
    __aicore__ inline void DataCopyWithOutputQue(const GlobalTensor<O> dstGm, const LocalTensor<O> srcLocal,
                                                 uint32_t copyRowCount, uint32_t copyColCount,
                                                 uint32_t srcSingleRowCount, uint32_t dstSingleRowCount);
    __aicore__ inline void PadAlign(const LocalTensor<T> dstLocal, const LocalTensor<T> srcLocal,
                                    const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx, uint32_t dDealSize);
    template <bool IS_SCORE>
    __aicore__ inline void AssemblePair(const LocalTensor<T> dstLocal, const LocalTensor<T> srcLocal,
                                        const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void FromWorkspaceToUb(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGm,
                                             const Vec1SliceInfo& sliceInfo, const StatisticInfo& statisticInfo,
                                             uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void WriteToCacheState(const GlobalTensor<T>& state, const GlobalTensor<int32_t>& blockTableGm,
                                             const LocalTensor<T>& input, uint32_t batchIdx, uint32_t startSeqIdx,
                                             uint32_t endSeqIdx, uint32_t dStartIdx, uint32_t dDealSize,
                                             uint32_t stateIdx);
    __aicore__ inline void ReadFromCacheState(const LocalTensor<T>& output, const GlobalTensor<T>& state,
                                              const GlobalTensor<int32_t>& blockTableGm, uint32_t batchIdx,
                                              uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                              uint32_t dDealSize, uint32_t stateIdx);
    __aicore__ inline void ReadFromStateCacheSnapshot(const LocalTensor<T>& output, const Vec1SliceInfo& sliceInfo,
                                                      uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                                      uint32_t dDealSize, uint32_t stateIdx);
    __aicore__ inline void SoftmaxDN(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& tmpUb, uint32_t tcDealSize,
                                     uint32_t dDealSize);
    __aicore__ inline void KvMulReduceScore(const LocalTensor<T>& kvLocal, const LocalTensor<T>& scoreLocal,
                                            const LocalTensor<T>& dstLocal, const LocalTensor<T>& tmpUb,
                                            uint32_t tcDealSize, uint32_t dDealSize);
    __aicore__ inline void ApplyFusedRmsNorm(const LocalTensor<T>& input, const LocalTensor<T>& output,
                                             const LocalTensor<T>& tmpUb, uint32_t rows, uint32_t dDealSize,
                                             uint32_t weightStartIdx);
    __aicore__ inline void PrepareScoreAndKv(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& kvLocal,
                                             const Vec1RunInfo& info, const StatisticInfo& statisticInfo,
                                             const Vec1SliceInfo& originSliceInfo, uint32_t dStartIdx,
                                             uint32_t dDealSize, uint32_t needDealTcSize);
    __aicore__ inline void CopyTokenAlignedOutput(const LocalTensor<X_T>& outputUb, const Vec1SliceInfo& sliceInfo,
                                                  uint32_t resultCount, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void WriteZeroRows(const LocalTensor<X_T>& zeroUb, uint64_t firstRow, uint32_t rowCount,
                                         uint32_t rowStep, uint32_t rowsInUb);
    __aicore__ inline void CopyOutVec1ResToOutput(const LocalTensor<T>& normalizedUb, const Vec1SliceInfo& sliceInfo,
                                                  uint32_t compressTcSize, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void CalcGroupInfo(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline void CalcTaskDistribution(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline void UpdateIteratorState(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline void CalcTilingStrategy(Vec1SplitInfo& splitInfo);
    __aicore__ inline Vec1SplitInfo SplitCoreV1(const Vec1RunInfo& info);
    __aicore__ inline void SaveState(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm,
                                     const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                     uint32_t dStartIdx, uint32_t dDealSize, uint32_t stateIdx);
    template <bool IS_SCORE>
    __aicore__ inline void ReadState(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm,
                                     const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                     uint32_t dStartIdx, uint32_t dDealSize, uint32_t stateIdx);
    uint32_t cmpRatio_ = 0U;
    uint32_t curStartPos_ = 0;
    uint32_t curActSeqLength_ = 0;
    uint32_t v1SplitSize_ = 0;
    uint32_t v1ScLoopTimes_ = 0;
    uint32_t v1DLoopTimes_ = 0;
    uint32_t dealTcNum_ = 0;
    bool apeIsLoad_ = false;
    bool isExistSeqUsed = false;
    bool isExistStartPos = false;
    // vec2
    uint32_t mmResColSize_ = 128;
    PoolTools tools_;
    ConstInfo constInfo_ = {};
    optiling::MegaPoolRmsNormParams rmsNormParams_ = {};
    MSplitInfo mSplitInfo = {};
    GlobalTensor<int32_t> startPosGm_;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> sequsedGm_;
    GlobalTensor<int32_t> stateBlockTableGm_;
    GlobalTensor<T> stateCacheGm_;
    GlobalTensor<X_T> normWeightGm_;
    GlobalTensor<T> stateCacheSnapshotGm_;
    bool isStateCacheSnapshotEnabled_ = false;
    bool hasApe_ = false;
    GlobalTensor<T> apeGm_;
    GlobalTensor<X_T> cmpKvOutGm_;

    // ================================Local Buffer区====================================
    // TBuf<TPosition::VECIN> mm1ResUb;
    LocalTensor<T> mm1ResTensor;
    LocalTensor<T> leftStateTensor;
    LocalTensor<T> rightStateTensor;
    LocalTensor<T> apeUb;
    // 临时tbuf
    TBuf<TPosition::VECCALC> tmpBuff1;
    TBuf<TPosition::VECCALC> tmpBuff2;
    TBuf<TPosition::VECCALC> apeBuf;
    TBuf<TPosition::VECCALC> normWeightBuf;
    LocalTensor<X_T> normWeightInputUb_;
    LocalTensor<T> normWeightUb_;
    // in queue
    TQue<QuePosition::VECIN, 1> inputQue1;
    // out queue
    TQue<QuePosition::VECOUT, 1> outputQue1;
};

__aicore__ inline void PoolVector::InitParams(const ConstInfo& constInfo,
                                              const optiling::MegaPoolRmsNormParams& rmsNormParams,
                                              const PoolTools& tools)
{
    this->constInfo_ = constInfo;
    this->rmsNormParams_ = rmsNormParams;
    this->tools_ = tools;
    cmpRatio_ = constInfo.cmpRatio;
}

__aicore__ inline void PoolVector::Init(__gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate,
                                        __gm__ uint8_t* stateCache, __gm__ uint8_t* normWeight, __gm__ uint8_t* ape,
                                        __gm__ uint8_t* stateBlockTable, __gm__ uint8_t* cuSeqlens,
                                        __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos, __gm__ uint8_t* cmpKvOut)
{
    stateBlockTableGm_.SetGlobalBuffer((__gm__ int32_t*)stateBlockTable);
    stateCacheGm_.SetGlobalBuffer((__gm__ T*)stateCache);
    normWeightGm_.SetGlobalBuffer((__gm__ X_T*)normWeight);
    hasApe_ = ape != nullptr;
    if (hasApe_) {
        apeGm_.SetGlobalBuffer((__gm__ T*)ape);
    }
    cmpKvOutGm_.SetGlobalBuffer((__gm__ X_T*)cmpKvOut);
    isExistSeqUsed = (seqUsed != nullptr);
    isExistStartPos = (startPos != nullptr);
    cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t*)cuSeqlens);
    if (isExistSeqUsed) {
        sequsedGm_.SetGlobalBuffer((__gm__ int32_t*)seqUsed);
    }
    if (isExistStartPos) {
        startPosGm_.SetGlobalBuffer((__gm__ int32_t*)startPos);
    }
}

__aicore__ inline void PoolVector::InitBuffers(TPipe* pipe)
{
    pipe->InitBuffer(inputQue1, 1, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(tmpBuff1, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(tmpBuff2, BUFFER_SIZE_BYTE_64K);
    pipe->InitBuffer(outputQue1, 1, BUFFER_SIZE_BYTE_16K);
    pipe->InitBuffer(apeBuf, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(normWeightBuf, constInfo_.headDim * (sizeof(X_T) + sizeof(T)));
    normWeightInputUb_ = normWeightBuf.Get<X_T>();
    normWeightUb_ = normWeightBuf.Get<T>()[constInfo_.headDim * sizeof(X_T) / sizeof(T)];
    apeUb = apeBuf.Get<T>();
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PoolVector::AllocEventID() {}

__aicore__ inline void PoolVector::FreeEventID() {}

__aicore__ inline void PoolVector::InitVec1GlobalTensor(GlobalTensor<T> kvMm1ResGm, GlobalTensor<T> scoreMm1ResGm,
                                                        GlobalTensor<T> stateCacheSnapshotGm)
{
    this->kvMm1ResGm_ = kvMm1ResGm;
    this->scoreMm1ResGm_ = scoreMm1ResGm;
    this->stateCacheSnapshotGm_ = stateCacheSnapshotGm;
}

__aicore__ inline bool PoolVector::NeedBatchPrefixSnapshot(uint64_t startPos, uint32_t seqUsed)
{
    uint32_t prefixSize = startPos % cmpRatio_;
    return prefixSize != 0 && seqUsed != 0 && (startPos + seqUsed) / cmpRatio_ != startPos / cmpRatio_ &&
           static_cast<uint64_t>(prefixSize) + min(seqUsed, constInfo_.blockSize) > constInfo_.blockSize;
}

__aicore__ inline bool PoolVector::IsPotentialStateCacheConflict()
{
    if (constInfo_.stateCacheSnapshotSize == 0 || constInfo_.blockSize == 0 || cmpRatio_ <= 1) {
        return false;
    }

    bool hasRingSlotOverlap = false;
    for (uint32_t batchIdx = 0; batchIdx < constInfo_.batchSize; ++batchIdx) {
        uint64_t startPos = tools_.GetStartPos(batchIdx);
        uint32_t seqLength = tools_.GetSeqLength(batchIdx);
        uint32_t seqUsed = tools_.GetSeqUsed(batchIdx);
        uint32_t prefixSize = startPos % cmpRatio_;
        if (NeedBatchPrefixSnapshot(startPos, seqUsed)) {
            hasRingSlotOverlap = true;
        }
    }
    // A ring slot can be overwritten between the score and KV passes on the same
    // core even when the compression work is assigned to a single vector group.
    return hasRingSlotOverlap;
}

__aicore__ inline void PoolVector::SetStateCacheSnapshotEnabled(bool enabled)
{
    isStateCacheSnapshotEnabled_ = enabled;
}

__aicore__ inline void PoolVector::SnapshotStateCache()
{
    isStateCacheSnapshotEnabled_ = true;
    const uint32_t maxPrefixSize = cmpRatio_ - 1;
    const uint32_t dChunkAlignment = BlockElementNum<T>();
    const uint32_t maxDChunkSize = (BUFFER_SIZE_BYTE_32K / sizeof(T)) / maxPrefixSize;
    const uint32_t dChunkSize =
        min(constInfo_.headDim, max(dChunkAlignment, (maxDChunkSize / dChunkAlignment) * dChunkAlignment));
    const uint32_t dChunkNum = CeilDivT(constInfo_.headDim, dChunkSize);
    LocalTensor<T> snapshotUb = tmpBuff1.Get<T>();

    for (uint32_t dChunkIdx = 0; dChunkIdx < dChunkNum; ++dChunkIdx) {
        uint32_t dStartIdx = dChunkIdx * dChunkSize;
        uint32_t dDealSize = min(dChunkSize, constInfo_.headDim - dStartIdx);
        for (uint32_t batchIdx = constInfo_.aiCoreIdx; batchIdx < constInfo_.batchSize;
             batchIdx += constInfo_.usedCoreNum) {
            uint64_t startPos = tools_.GetStartPos(batchIdx);
            uint32_t seqUsed = tools_.GetSeqUsed(batchIdx);
            uint32_t prefixSize = startPos % cmpRatio_;
            if (!NeedBatchPrefixSnapshot(startPos, seqUsed)) {
                continue;
            }

            uint64_t ringBlockId = stateBlockTableGm_.GetValue(batchIdx);
            uint32_t copiedRows = 0;
            for (uint32_t stateIdx = 0; stateIdx < STATE_INTERLEAVE_FACTOR; ++stateIdx) {
                copiedRows = 0;
                uint64_t seqIdx = startPos - prefixSize;
                while (copiedRows < prefixSize) {
                    uint32_t ringOffset = seqIdx % constInfo_.blockSize;
                    uint32_t copyRows = min(constInfo_.blockSize - ringOffset, prefixSize - copiedRows);
                    uint64_t stateOffset = ringBlockId * constInfo_.stateCacheStrideDim0 +
                                           ringOffset * STATE_INTERLEAVE_FACTOR * constInfo_.headDim +
                                           stateIdx * constInfo_.headDim + dStartIdx;
                    DataCopyAlignGmToUb(snapshotUb[copiedRows * dDealSize], stateCacheGm_[stateOffset], copyRows,
                                        dDealSize, STATE_INTERLEAVE_FACTOR * constInfo_.headDim, dDealSize);
                    event_t eventIdMte2Mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                    SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2Mte3);
                    WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2Mte3);

                    uint64_t snapshotOffset =
                        ((static_cast<uint64_t>(batchIdx) * STATE_INTERLEAVE_FACTOR + stateIdx) * maxPrefixSize +
                         copiedRows) *
                            constInfo_.headDim +
                        dStartIdx;
                    DataCopyAlignUbToGm(stateCacheSnapshotGm_[snapshotOffset], snapshotUb[copiedRows * dDealSize],
                                        copyRows, dDealSize, dDealSize, constInfo_.headDim);
                    event_t eventIdMte3Mte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                    SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3Mte2);
                    WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3Mte2);
                    copiedRows += copyRows;
                    seqIdx += copyRows;
                }
            }
        }
    }
    PipeBarrier<PIPE_MTE3>();
}

__aicore__ inline uint32_t PoolVector::GetSeqUsed(uint32_t bIdx)
{
    if (isExistSeqUsed) {
        return (uint32_t)sequsedGm_.GetValue(bIdx);
    } else {
        return (uint32_t)(cuSeqlensGm_.GetValue(bIdx + 1) - cuSeqlensGm_.GetValue(bIdx));
    }
}

__aicore__ inline uint32_t PoolVector::GetStartPos(uint32_t bIdx)
{
    if (isExistStartPos) {
        return startPosGm_.GetValue(bIdx);
    }
    return 0;
}

__aicore__ inline uint32_t PoolVector::GetSeqLength(uint32_t bIdx)
{
    return cuSeqlensGm_.GetValue(bIdx + 1) - cuSeqlensGm_.GetValue(bIdx);
}

__aicore__ inline void PoolVector::CopyInApe(const LocalTensor<T>& apeUb, uint32_t dStartIdx, uint32_t dDealSize)
{
    if (!hasApe_) {
        return;
    }
    LocalTensor<T> apeUbTmp = inputQue1.AllocTensor<T>();

    uint32_t copyRowCount = constInfo_.cmpRatio;
    uint32_t copyColCount = dDealSize;
    uint32_t dstSingleRowCount = dDealSize;
    uint32_t srcSingleRowCount = constInfo_.headDim;

    uint64_t gmOffset = dStartIdx;
    DataCopyAlignGmToUb(apeUbTmp, apeGm_[gmOffset], copyRowCount, copyColCount, srcSingleRowCount, dstSingleRowCount);
    inputQue1.EnQue(apeUbTmp);
    inputQue1.DeQue<T>();
    DataCopy(apeUb, apeUbTmp, dDealSize * constInfo_.cmpRatio);
    inputQue1.FreeTensor(apeUbTmp);
}

__aicore__ inline void PoolVector::AddApeToScore(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& apeUb,
                                                 const Vec1SliceInfo& sliceInfo, uint32_t dDealSize)
{
    if (!hasApe_) {
        return;
    }
    uint32_t singleRowElemNum = dDealSize;
    uint64_t scoreOffset = sliceInfo.dealedSeqCnt * singleRowElemNum;

    uint32_t tcDealSize = sliceInfo.dealTcSize;
    if (sliceInfo.headHolderSeqCnt > 0) {
        uint64_t apeOffset = sliceInfo.headHolderSeqCnt * singleRowElemNum;
        uint32_t rCnt = tcDealSize == 1 ? sliceInfo.validSeqCnt * singleRowElemNum
                                        : (constInfo_.cmpRatio - sliceInfo.headHolderSeqCnt) * singleRowElemNum;
        Add(scoreLocal[scoreOffset], scoreLocal[scoreOffset], apeUb[apeOffset], rCnt);
        scoreOffset += rCnt;
        tcDealSize -= 1;
    }
    if (tcDealSize == 0) {
        return;
    }
    if (sliceInfo.tailHolderSeqCnt > 0) {
        tcDealSize -= 1;
        uint64_t apeOffset = 0;
        uint32_t rCnt = (constInfo_.cmpRatio - sliceInfo.tailHolderSeqCnt) * singleRowElemNum;
        uint32_t tailScoreOffset = scoreOffset + tcDealSize * constInfo_.cmpRatio * singleRowElemNum;
        Add(scoreLocal[tailScoreOffset], scoreLocal[tailScoreOffset], apeUb[apeOffset], rCnt);
    }
    if (tcDealSize == 0) {
        return;
    }
    uint32_t rCnt = constInfo_.cmpRatio * singleRowElemNum;
    for (uint32_t r = 0; r < tcDealSize; r++) {
        Add(scoreLocal[scoreOffset + r * rCnt], scoreLocal[scoreOffset + r * rCnt], apeUb, rCnt);
    }
}

template <typename O>
__aicore__ inline void PoolVector::DataCopyAlignUbToUb(const LocalTensor<O> dstLocal, const LocalTensor<O> srcLocal,
                                                       uint32_t copyRowCount, uint32_t copyColCount,
                                                       uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    DataCopyParams intriParams;
    intriParams.blockCount = copyRowCount;
    intriParams.blockLen = copyColCount / BlockElementNum<O>();
    intriParams.dstGap = (dstSingleRowCount - copyColCount) / BlockElementNum<O>();
    intriParams.srcGap = (srcSingleRowCount - copyColCount) / BlockElementNum<O>();
    DataCopy(dstLocal, srcLocal, intriParams);
}

template <typename O>
__aicore__ inline void PoolVector::DataCopyAlignGmToUb(const LocalTensor<O> dstLocal, const GlobalTensor<O> srcGm,
                                                       uint32_t copyRowCount, uint32_t copyColCount,
                                                       uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    DataCopyParams intriParams;
    intriParams.blockCount = copyRowCount;
    intriParams.blockLen = copyColCount / BlockElementNum<O>();
    intriParams.dstGap = (dstSingleRowCount - copyColCount) / BlockElementNum<O>();
    intriParams.srcGap = (srcSingleRowCount - copyColCount) / BlockElementNum<O>();
    DataCopy(dstLocal, srcGm, intriParams);
}

template <typename O>
__aicore__ inline void PoolVector::DataCopyAlignUbToGm(const GlobalTensor<O> dstGm, const LocalTensor<O> srcLocal,
                                                       uint32_t copyRowCount, uint32_t copyColCount,
                                                       uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    DataCopyParams intriParams;
    intriParams.blockCount = copyRowCount;
    intriParams.blockLen = copyColCount / BlockElementNum<O>();
    intriParams.dstGap = (dstSingleRowCount - copyColCount) / BlockElementNum<O>();
    intriParams.srcGap = (srcSingleRowCount - copyColCount) / BlockElementNum<O>();
    DataCopy(dstGm, srcLocal, intriParams);
}

template <typename O>
__aicore__ inline void PoolVector::DataCopyWithOutputQue(const GlobalTensor<O> dstGm, const LocalTensor<O> srcLocal,
                                                         uint32_t copyRowCount, uint32_t copyColCount,
                                                         uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    uint32_t singleCopyRowCount = BUFFER_SIZE_BYTE_16K / (copyColCount * sizeof(O));
    for (uint32_t rowCount = 0; rowCount < copyRowCount; rowCount += singleCopyRowCount) {
        uint64_t srcOffset = rowCount * srcSingleRowCount;
        uint64_t dstOffset = rowCount * dstSingleRowCount;
        uint32_t curCopyRowCount = min(singleCopyRowCount, copyRowCount - rowCount);

        LocalTensor<O> outputUb = outputQue1.AllocTensor<O>();

        DataCopyAlignUbToUb(outputUb, srcLocal[srcOffset], curCopyRowCount, copyColCount, srcSingleRowCount,
                            copyColCount);
        PipeBarrier<PIPE_V>();

        outputQue1.EnQue(outputUb);
        outputQue1.DeQue<O>();

        DataCopyAlignUbToGm(dstGm[dstOffset], outputUb, curCopyRowCount, copyColCount, copyColCount, dstSingleRowCount);

        outputQue1.FreeTensor(outputUb);
    }
}

__aicore__ inline void PoolVector::PadAlign(const LocalTensor<T> dstLocal, const LocalTensor<T> srcLocal,
                                            const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx, uint32_t dDealSize)
{
    uint32_t srcSingleRowElemNum = dDealSize;
    uint32_t copyRowCount = sliceInfo.compressTcSize * constInfo_.cmpRatio - sliceInfo.headHolderSeqCnt;
    uint32_t copyColCount = dDealSize;
    uint32_t srcSingleRowCount = srcSingleRowElemNum;
    uint32_t dstSingleRowCount = srcSingleRowElemNum;
    uint64_t srcLocalOffset = sliceInfo.dealedSeqCnt * srcSingleRowElemNum;

    uint64_t dstUbOffset = sliceInfo.compressoredScCnt * constInfo_.cmpRatio * dstSingleRowCount;

    dstUbOffset += sliceInfo.headHolderSeqCnt * dstSingleRowCount;
    DataCopyAlignUbToUb(dstLocal[dstUbOffset], srcLocal[srcLocalOffset], copyRowCount, copyColCount, srcSingleRowCount,
                        dstSingleRowCount);
}

template <bool IS_SCORE>
__aicore__ inline void PoolVector::AssemblePair(const LocalTensor<T> dstLocal, const LocalTensor<T> srcLocal,
                                                const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx, uint32_t dDealSize)
{
    if (sliceInfo.dealTcSize == 0) {
        return;
    }

    if constexpr (IS_SCORE) {
        AddApeToScore(srcLocal, apeUb, sliceInfo, dDealSize);
        PipeBarrier<PIPE_V>();
    }

    event_t eventId_V_MTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId_V_MTE2);
    WaitFlag<HardEvent::V_MTE2>(eventId_V_MTE2);
    ReadState<IS_SCORE>(dstLocal, stateCacheGm_, stateBlockTableGm_, sliceInfo, dStartIdx, dDealSize,
                        static_cast<uint32_t>(IS_SCORE));

    if (sliceInfo.compressTcSize > 0) {
        PadAlign(dstLocal, srcLocal, sliceInfo, dStartIdx, dDealSize);
    }
    event_t eventId_MTE2_V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId_MTE2_V);
    WaitFlag<HardEvent::MTE2_V>(eventId_MTE2_V);
    SaveState(srcLocal, stateCacheGm_, stateBlockTableGm_, sliceInfo, dStartIdx, dDealSize,
              static_cast<uint32_t>(IS_SCORE));
}

__aicore__ inline void PoolVector::FromWorkspaceToUb(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGm,
                                                     const Vec1SliceInfo& sliceInfo, const StatisticInfo& statisticInfo,
                                                     uint32_t dStartIdx, uint32_t dDealSize)
{
    uint32_t srcSingleRowElemNum = constInfo_.headDim;
    uint32_t copyRowCount = statisticInfo.dealSeqCnt;
    uint32_t copyColCount = dDealSize;
    uint32_t srcSingleRowCount = srcSingleRowElemNum;
    uint32_t dstSingleRowCount = dDealSize;
    uint64_t srcGmOffset = (uint64_t)sliceInfo.dealedSeqCnt * srcSingleRowElemNum + dStartIdx;
    DataCopyAlignGmToUb(dstLocal, srcGm[srcGmOffset], copyRowCount, copyColCount, srcSingleRowCount, dstSingleRowCount);
}

__aicore__ inline void PoolVector::ReadFromCacheState(const LocalTensor<T>& output, const GlobalTensor<T>& state,
                                                      const GlobalTensor<int32_t>& blockTableGm, uint32_t batchIdx,
                                                      uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                                      uint32_t dDealSize, uint32_t stateIdx)
{
    const uint64_t ringBlockId = blockTableGm.GetValue(batchIdx);
    uint32_t curSeqIdx = startSeqIdx;
    uint32_t copyFinishRowCnt = 0;
    uint32_t seqCnt = endSeqIdx - startSeqIdx;
    uint64_t stateCacheStrideDim0 = constInfo_.stateCacheStrideDim0;
    uint32_t blockSize = constInfo_.blockSize;
    uint32_t headDim = constInfo_.headDim;
    while (copyFinishRowCnt < seqCnt) {
        uint64_t remainRowCnt = curSeqIdx % blockSize;
        uint64_t idInBlockTable = ringBlockId;

        uint32_t copyRowCount = blockSize - remainRowCnt;
        if (copyFinishRowCnt + copyRowCount > seqCnt) {
            copyRowCount = seqCnt - copyFinishRowCnt;
        }
        uint64_t stateOffset = idInBlockTable * stateCacheStrideDim0 +
                               remainRowCnt * STATE_INTERLEAVE_FACTOR * headDim + stateIdx * headDim + dStartIdx;

        DataCopyAlignGmToUb(output[copyFinishRowCnt * dDealSize], state[stateOffset], copyRowCount, dDealSize,
                            STATE_INTERLEAVE_FACTOR * constInfo_.headDim, dDealSize);
        copyFinishRowCnt += copyRowCount;
        curSeqIdx += copyRowCount;
    }
}

__aicore__ inline void PoolVector::ReadFromStateCacheSnapshot(const LocalTensor<T>& output,
                                                              const Vec1SliceInfo& sliceInfo, uint32_t startSeqIdx,
                                                              uint32_t endSeqIdx, uint32_t dStartIdx,
                                                              uint32_t dDealSize, uint32_t stateIdx)
{
    if (endSeqIdx <= startSeqIdx) {
        return;
    }

    uint32_t prefixStartSeqIdx = sliceInfo.bStartPos - sliceInfo.bStartPos % cmpRatio_;
    uint32_t rowStart = startSeqIdx - prefixStartSeqIdx;
    uint32_t copyRowCount = endSeqIdx - startSeqIdx;
    uint32_t maxPrefixSize = cmpRatio_ - 1;
    uint64_t snapshotOffset =
        ((static_cast<uint64_t>(sliceInfo.bIdx) * STATE_INTERLEAVE_FACTOR + stateIdx) * maxPrefixSize + rowStart) *
            constInfo_.headDim +
        dStartIdx;
    DataCopyAlignGmToUb(output, stateCacheSnapshotGm_[snapshotOffset], copyRowCount, dDealSize, constInfo_.headDim,
                        dDealSize);
}

__aicore__ inline void PoolVector::WriteToCacheState(const GlobalTensor<T>& state,
                                                     const GlobalTensor<int32_t>& blockTableGm,
                                                     const LocalTensor<T>& input, uint32_t batchIdx,
                                                     uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                                     uint32_t dDealSize, uint32_t stateIdx)
{
    const uint64_t ringBlockId = blockTableGm.GetValue(batchIdx);
    uint32_t curSeqIdx = startSeqIdx;
    uint32_t copyFinishRowCnt = 0;
    uint32_t seqCnt = endSeqIdx - startSeqIdx;
    uint64_t stateCacheStrideDim0 = constInfo_.stateCacheStrideDim0;
    uint32_t blockSize = constInfo_.blockSize;
    uint32_t headDim = constInfo_.headDim;
    while (copyFinishRowCnt < seqCnt) {
        uint64_t remainRowCnt = curSeqIdx % blockSize;
        uint64_t idInBlockTable = ringBlockId;

        uint32_t copyRowCount = blockSize - remainRowCnt;
        if (copyFinishRowCnt + copyRowCount > seqCnt) {
            copyRowCount = seqCnt - copyFinishRowCnt;
        }
        uint64_t stateOffset = idInBlockTable * stateCacheStrideDim0 +
                               remainRowCnt * STATE_INTERLEAVE_FACTOR * headDim + stateIdx * headDim + dStartIdx;
        DataCopyWithOutputQue(state[stateOffset], input[copyFinishRowCnt * dDealSize], copyRowCount, dDealSize,
                              dDealSize, STATE_INTERLEAVE_FACTOR * headDim);

        copyFinishRowCnt += copyRowCount;
        curSeqIdx += copyRowCount;
    }
}

__aicore__ inline void PoolVector::SaveState(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm,
                                             const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                             uint32_t dStartIdx, uint32_t dDealSize, uint32_t stateIdx)
{
    uint64_t startSeqIdx = sliceInfo.bStartPos + sliceInfo.sIdx;
    uint32_t endSeqIdx = startSeqIdx + sliceInfo.validSeqCnt;
    uint64_t srcBaseOffset = sliceInfo.dealedSeqCnt * dDealSize;

    uint64_t seqEnd = sliceInfo.bStartPos + sliceInfo.bSeqUsed;
    uint64_t writeSeqStartIdx = seqEnd > constInfo_.blockSize ? seqEnd - constInfo_.blockSize : 0;
    if (endSeqIdx <= writeSeqStartIdx) {
        return;
    }
    uint64_t validStartSeqIdx = startSeqIdx > writeSeqStartIdx ? startSeqIdx : static_cast<uint64_t>(writeSeqStartIdx);
    srcBaseOffset += (validStartSeqIdx - startSeqIdx) * dDealSize;
    startSeqIdx = validStartSeqIdx;

    WriteToCacheState(stateGm, blockTableGm, srcLocal[srcBaseOffset], sliceInfo.bIdx, startSeqIdx, endSeqIdx, dStartIdx,
                      dDealSize, stateIdx);
}

template <bool IS_SCORE>
__aicore__ inline void PoolVector::ReadState(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& stateGm,
                                             const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                             uint32_t dStartIdx, uint32_t dDealSize, uint32_t stateIdx)
{
    // 没有需要压缩的块时, 不需要读state的信息
    if (sliceInfo.compressTcSize == 0) {
        return;
    }
    // 填充右边
    if (sliceInfo.headHolderSeqCnt > 0) {
        // 整个batch的第一块
        uint64_t startSeqIdx = Trunc(sliceInfo.bStartPos + sliceInfo.sIdx, (uint64_t)constInfo_.cmpRatio);
        uint32_t endSeqIdx = sliceInfo.bStartPos;
        uint64_t dstBaseOffset = sliceInfo.compressoredScCnt * constInfo_.cmpRatio * dDealSize;

        if (isStateCacheSnapshotEnabled_ &&
            NeedBatchPrefixSnapshot(sliceInfo.bStartPos, tools_.GetSeqUsed(sliceInfo.bIdx))) {
            ReadFromStateCacheSnapshot(dstLocal[dstBaseOffset], sliceInfo, startSeqIdx, endSeqIdx, dStartIdx, dDealSize,
                                       stateIdx);
        } else {
            ReadFromCacheState(dstLocal[dstBaseOffset], stateGm, blockTableGm, sliceInfo.bIdx, startSeqIdx, endSeqIdx,
                               dStartIdx, dDealSize, stateIdx);
        }
    }
}

__aicore__ inline void PoolVector::SoftmaxDN(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& tmpUb,
                                             uint32_t tcDealSize, uint32_t dDealSize)
{
    uint32_t ReduceSize = constInfo_.cmpRatio;
    uint32_t rCnt = ReduceSize * dDealSize;
    for (uint32_t r = 0; r < tcDealSize; r++) {
        ColumnSoftMax(scoreLocal[r * rCnt], scoreLocal[r * rCnt], tmpUb[r * rCnt], ReduceSize, dDealSize);
    }
}

__aicore__ inline void PoolVector::KvMulReduceScore(const LocalTensor<T>& kvLocal, const LocalTensor<T>& scoreLocal,
                                                    const LocalTensor<T>& dstLocal, const LocalTensor<T>& tmpUb,
                                                    uint32_t tcDealSize, uint32_t dDealSize)
{
    uint32_t ReduceSize = constInfo_.cmpRatio;
    uint32_t rCnt = ReduceSize * dDealSize;
    Mul(kvLocal, kvLocal, scoreLocal, tcDealSize * rCnt);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < tcDealSize; r++) {
        ColumnSum(dstLocal[r * dDealSize], kvLocal[r * rCnt], tmpUb[r * rCnt], ReduceSize, dDealSize);
    }
}

__aicore__ inline void PoolVector::ApplyFusedRmsNorm(const LocalTensor<T>& input, const LocalTensor<T>& output,
                                                     const LocalTensor<T>& tmpUb, uint32_t rows, uint32_t dDealSize,
                                                     uint32_t weightStartIdx)
{
    if (rmsNormParams_.tmpBufferSize == 0U || dDealSize != rmsNormParams_.width || weightStartIdx != 0U) {
        return;
    }
    // Match the model's BF16 pooling boundary before FP32 RMSNorm.
    // The output buffer is free until normalization starts.
    const uint32_t count = rows * dDealSize;
    auto pooledBf16 = output.template ReinterpretCast<bfloat16_t>();
    Cast(pooledBf16, input, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(input, pooledBf16, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    const LocalTensor<uint8_t> normTmpUb = tmpUb.template ReinterpretCast<uint8_t>();
    DataCopy(normWeightInputUb_, normWeightGm_, rmsNormParams_.width);
    event_t eventIdMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2V);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2V);
    Cast(normWeightUb_, normWeightInputUb_, RoundMode::CAST_NONE, rmsNormParams_.width);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < rows; ++row) {
        const uint64_t offset = static_cast<uint64_t>(row) * dDealSize;
        AscendC::RmsNorm<float, false>(output[offset], input[offset], normWeightUb_, normTmpUb, rmsNormParams_.epsilon,
                                       rmsNormParams_.tiling);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void PoolVector::WriteZeroRows(const LocalTensor<X_T>& zeroUb, uint64_t firstRow, uint32_t rowCount,
                                                 uint32_t rowStep, uint32_t rowsInUb)
{
    const uint32_t d = constInfo_.headDim;
    for (uint32_t offset = 0; offset < rowCount; offset += rowsInUb) {
        const uint32_t rows = min(rowCount - offset, rowsInUb);
        const uint64_t gmOffset = (firstRow + static_cast<uint64_t>(offset) * rowStep) * d;
        DataCopyAlignUbToGm(cmpKvOutGm_[gmOffset], zeroUb, rows, d, d, rowStep * d);
    }
}

__aicore__ inline void PoolVector::ZeroInvalidOutputRows(uint32_t tokenSize)
{
    // Partition physical rows so a long request can use multiple AIVs.
    const uint32_t rowsPerCore = CeilDivT(tokenSize, constInfo_.usedCoreNum * 2);
    const uint64_t begin = static_cast<uint64_t>(GetBlockIdx()) * rowsPerCore;
    if (begin >= tokenSize) {
        return;
    }
    const uint64_t end = min(begin + rowsPerCore, static_cast<uint64_t>(tokenSize));
    uint32_t batch = 0;
    uint32_t hi = constInfo_.batchSize;
    while (batch < hi) {
        const uint32_t mid = batch + (hi - batch) / 2;
        if (tools_.GetTIdxByBatch(mid + 1) <= begin) {
            batch = mid + 1;
        } else {
            hi = mid;
        }
    }

    const uint32_t d = constInfo_.headDim;
    const uint32_t rowsInUb = min(rowsPerCore, static_cast<uint32_t>(BUFFER_SIZE_BYTE_16K / (d * sizeof(X_T))));
    LocalTensor<X_T> zeroUb;
    bool hasBuffer = false;
    uint64_t batchBegin = tools_.GetTIdxByBatch(batch);
    for (; batch < constInfo_.batchSize && batchBegin < end; ++batch) {
        const uint64_t batchEnd = tools_.GetTIdxByBatch(batch + 1);
        const uint64_t lo = max(begin, batchBegin);
        const uint64_t hiRow = min(end, batchEnd);
        const uint64_t usedEnd = batchBegin + tools_.GetSeqUsed(batch);
        const uint64_t validEnd = min(hiRow, usedEnd);
        const uint64_t paddingBegin = max(lo, usedEnd);
        const uint64_t firstGap = lo + ((tools_.GetStartPos(batch) + lo - batchBegin) & 1U);
        if (firstGap < validEnd || paddingBegin < hiRow) {
            if (!hasBuffer) {
                zeroUb = outputQue1.AllocTensor<X_T>();
                // FP16 and BF16 both represent positive zero with all bits zero.
                Duplicate(zeroUb.template ReinterpretCast<int16_t>(), static_cast<int16_t>(0), rowsInUb * d);
                outputQue1.EnQue(zeroUb);
                outputQue1.DeQue<X_T>();
                hasBuffer = true;
            }
            if (firstGap < validEnd) {
                const uint32_t zeroRows = static_cast<uint32_t>((validEnd - firstGap + 1) / 2);
                WriteZeroRows(zeroUb, firstGap, zeroRows, 2, rowsInUb);
            }
            if (paddingBegin < hiRow) {
                WriteZeroRows(zeroUb, paddingBegin, static_cast<uint32_t>(hiRow - paddingBegin), 1, rowsInUb);
            }
        }
        batchBegin = batchEnd;
    }
    if (hasBuffer) {
        const auto event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
        outputQue1.FreeTensor(zeroUb);
    }
}

__aicore__ inline void PoolVector::CopyTokenAlignedOutput(const LocalTensor<X_T>& outputUb,
                                                          const Vec1SliceInfo& sliceInfo, uint32_t resultCount,
                                                          uint32_t dStartIdx, uint32_t dDealSize)
{
    const uint32_t d = constInfo_.headDim;
    uint32_t seqOffset = sliceInfo.sIdx;
    uint32_t copied = 0;
    for (uint32_t batch = sliceInfo.bIdx; copied < resultCount && batch < constInfo_.batchSize; ++batch) {
        const uint64_t startPos = tools_.GetStartPos(batch);
        const uint64_t firstGroup = (startPos + seqOffset) / 2;
        const uint64_t endGroup = (startPos + tools_.GetSeqUsed(batch)) / 2;
        if (firstGroup < endGroup) {
            const uint32_t rows =
                static_cast<uint32_t>(min(endGroup - firstGroup, static_cast<uint64_t>(resultCount - copied)));
            const uint64_t firstRow = tools_.GetTIdxByBatch(batch) + 2 * firstGroup + 1 - startPos;
            DataCopyAlignUbToGm(cmpKvOutGm_[firstRow * d + dStartIdx], outputUb[copied * dDealSize], rows, dDealSize,
                                dDealSize, 2 * d);
            copied += rows;
        }
        seqOffset = 0;
    }
}

__aicore__ inline void PoolVector::CopyOutVec1ResToOutput(const LocalTensor<T>& normalizedUb,
                                                          const Vec1SliceInfo& sliceInfo, uint32_t compressTcSize,
                                                          uint32_t dStartIdx, uint32_t dDealSize)
{
    LocalTensor<X_T> outputUb = outputQue1.AllocTensor<X_T>();
    Cast(outputUb, normalizedUb, RoundMode::CAST_ROUND, compressTcSize * dDealSize);
    outputQue1.EnQue(outputUb);
    outputQue1.DeQue<X_T>();
    CopyTokenAlignedOutput(outputUb, sliceInfo, compressTcSize, dStartIdx, dDealSize);
    outputQue1.FreeTensor(outputUb);
}

__aicore__ inline void PoolVector::PrepareScoreAndKv(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& kvLocal,
                                                     const Vec1RunInfo& info, const StatisticInfo& statisticInfo,
                                                     const Vec1SliceInfo& originSliceInfo, uint32_t dStartIdx,
                                                     uint32_t dDealSize, uint32_t needDealTcSize)
{
    MegaPoolVec1SliceIterator pairIterator(tools_);
    pairIterator.SetMaxBatchSize(constInfo_.batchSize);
    Vec1SliceInfo& pairSlice = pairIterator.GetSlice();

    GlobalTensor<T> scoreDBMm1ResGm = scoreMm1ResGm_[info.c1v1DbIdx * constInfo_.dbSize];
    LocalTensor<T> scoreUb = inputQue1.AllocTensor<T>();
    FromWorkspaceToUb(scoreUb, scoreDBMm1ResGm, originSliceInfo, statisticInfo, dStartIdx, dDealSize);
    inputQue1.EnQue(scoreUb);
    inputQue1.DeQue<T>();
    pairIterator.Reset(originSliceInfo.bIdx, originSliceInfo.sIdx, 0U, 0U);
    pairIterator.SetNeedDealTcSize(needDealTcSize);
    while (!pairIterator.IsEnd()) {
        pairIterator.GetSlice();
        AssemblePair<true>(scoreLocal, scoreUb, pairSlice, dStartIdx, dDealSize);
        pairIterator.IteratorSlice();
    }
    inputQue1.FreeTensor(scoreUb);

    GlobalTensor<T> kvDBMm1ResGm = kvMm1ResGm_[info.c1v1DbIdx * constInfo_.dbSize];
    LocalTensor<T> kvUb = inputQue1.AllocTensor<T>();
    FromWorkspaceToUb(kvUb, kvDBMm1ResGm, originSliceInfo, statisticInfo, dStartIdx, dDealSize);

    inputQue1.EnQue(kvUb);
    inputQue1.DeQue<T>();
    pairIterator.Reset(originSliceInfo.bIdx, originSliceInfo.sIdx, 0U, 0U);
    pairIterator.SetNeedDealTcSize(needDealTcSize);
    while (!pairIterator.IsEnd()) {
        pairIterator.GetSlice();
        AssemblePair<false>(kvLocal, kvUb, pairSlice, dStartIdx, dDealSize);
        pairIterator.IteratorSlice();
    }
    inputQue1.FreeTensor(kvUb);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PoolVector::DealVec1BaseBlock(const Vec1RunInfo& info, MegaPoolVec1SliceIterator& sliceIterator,
                                                     uint32_t dStartIdx, uint32_t dDealSize)
{
    Vec1SliceInfo originSliceInfo = sliceIterator.GetSlice();
    uint32_t needDealTcSize = sliceIterator.GetNeedDealTcSize();
    StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
    if (statisticInfo.actualTcCnt == 0) {
        return;
    }
    LocalTensor<T> scoreLocal = tmpBuff1.Get<T>();
    LocalTensor<T> kvLocal = tmpBuff2.Get<T>();

    PrepareScoreAndKv(scoreLocal, kvLocal, info, statisticInfo, originSliceInfo, dStartIdx, dDealSize, needDealTcSize);

    if (statisticInfo.compressorScCnt > 0) {
        LocalTensor<T> tmpUb = kvLocal[BUFFER_SIZE_BYTE_32K / sizeof(T)];
        SoftmaxDN(scoreLocal, tmpUb, statisticInfo.compressorScCnt, dDealSize);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> pooledUb = scoreLocal;
        PipeBarrier<PIPE_V>();
        KvMulReduceScore(kvLocal, scoreLocal, pooledUb, tmpUb, statisticInfo.compressorScCnt, dDealSize);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> normalizedUb = kvLocal;
        ApplyFusedRmsNorm(pooledUb, normalizedUb, tmpUb, statisticInfo.compressorScCnt, dDealSize, dStartIdx);
        CopyOutVec1ResToOutput(normalizedUb, originSliceInfo, statisticInfo.compressorScCnt, dStartIdx, dDealSize);
    }
}

__aicore__ inline void PoolVector::CalcGroupInfo(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo)
{
    uint32_t aiCoreNum = constInfo_.usedCoreNum * 2;
    splitInfo.dBaseSize =
        constInfo_.headDim % CMP_RMS_NORM_WIDTH == 0U
            ? min(constInfo_.headDim, CMP_RMS_NORM_WIDTH)
            : constInfo_.headDim / min(FloorPow2(aiCoreNum), CeilPow2(CeilDivT(aiCoreNum, info.dealTcNum)));
    if (constInfo_.cmpRatio <= 4U) {
        // A full D tile lets one AIV compute the same RMS statistic for the
        // complete compressed row. Wider compression ratios use the existing
        // tiled path and need a row-wide reduction before they can be normalized.
        splitInfo.dBaseSize = constInfo_.headDim;
    }
    // 32B(8个FP32)对齐的UB列窗口上限（同 arch35 NORMAL 修复）：dBaseSize 超过它时
    // CalcTilingStrategy 的 dSplitSize = dBaseSize/dLoopCount 整数除法会切出非32B
    // 对齐的列窗口（DataCopy blockLen/srcGap 整数除法错位 → 数据错乱）。
    uint32_t maxDealColNum = BUFFER_SIZE_BYTE_32K / (cmpRatio_ * sizeof(T));
    splitInfo.dBaseSize = min(splitInfo.dBaseSize, FloorPow2(Trunc(maxDealColNum, BlockElementNum<T>())));
    // 结果输出到GM前必须转换成X_T，dBaseSize * sizeof(X_T)需32B对齐
    splitInfo.dBaseSize = max(splitInfo.dBaseSize, BlockElementNum<X_T>());
    splitInfo.vec1GroupSize = constInfo_.headDim / splitInfo.dBaseSize;
    splitInfo.vec1GroupNum = min(static_cast<uint32_t>(aiCoreNum / splitInfo.vec1GroupSize), info.dealTcNum);
}

__aicore__ inline void PoolVector::CalcTaskDistribution(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo)
{
    uint32_t blockIdx = GetBlockIdx();
    uint32_t groupSize = splitInfo.vec1GroupSize;
    uint32_t groupNum = splitInfo.vec1GroupNum;
    uint32_t dealTcNum = info.dealTcNum;

    if (blockIdx < groupSize * (dealTcNum % groupNum)) {
        splitInfo.dealTcSize = dealTcNum / groupNum + 1;
        splitInfo.preDealTcSize = splitInfo.dealTcSize * (blockIdx / groupSize);
    } else if (blockIdx < groupSize * groupNum) {
        splitInfo.dealTcSize = dealTcNum / groupNum;
        splitInfo.preDealTcSize = splitInfo.dealTcSize * (blockIdx / groupSize) + dealTcNum % groupNum;
    } else {
        splitInfo.dealTcSize = 0;
        splitInfo.preDealTcSize = dealTcNum;
    }
}

__aicore__ inline void PoolVector::UpdateIteratorState(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo)
{
    MegaPoolVec1SliceIterator sliceIterator(tools_);
    sliceIterator.SetMaxBatchSize(constInfo_.batchSize);
    sliceIterator.Reset(info.bStart, info.sStart, 0U, 0U);
    Vec1SliceInfo& sliceInfo = sliceIterator.GetSlice();

    // 处理前序任务量，更新起始索引
    if (splitInfo.preDealTcSize > 0) {
        sliceIterator.SetNeedDealTcSize(splitInfo.preDealTcSize);
        StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
        splitInfo.curCompressedCnt = statisticInfo.compressorScCnt;
        splitInfo.dealSeqStartIdx = sliceInfo.dealedSeqCnt;
        splitInfo.curBStart = sliceInfo.bIdx;
        splitInfo.curSStart = sliceInfo.sIdx;
    } else {
        splitInfo.curCompressedCnt = 0;
        splitInfo.dealSeqStartIdx = 0;
        splitInfo.curBStart = info.bStart;
        splitInfo.curSStart = info.sStart;
    }

    // 处理当前核实际要跑的任务量
    sliceIterator.SetNeedDealTcSize(info.dealTcNum - splitInfo.preDealTcSize);
    StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
    splitInfo.totalCompressedCnt = splitInfo.curCompressedCnt + statisticInfo.compressorScCnt;
}

__aicore__ inline void PoolVector::CalcTilingStrategy(Vec1SplitInfo& splitInfo)
{
    // 计算headDim和Tc方向切分大小
    uint32_t maxDealColNum = BUFFER_SIZE_BYTE_32K / (constInfo_.cmpRatio * sizeof(T));

    // 切块逻辑
    if (maxDealColNum < splitInfo.dBaseSize) {
        splitInfo.tcSplitSize = 1;
        splitInfo.dLoopCount = CeilDivT(splitInfo.dBaseSize, maxDealColNum);
        splitInfo.dSplitSize = splitInfo.dBaseSize / splitInfo.dLoopCount;
    } else {
        splitInfo.dSplitSize = splitInfo.dBaseSize;
        splitInfo.dLoopCount = splitInfo.dBaseSize / splitInfo.dSplitSize;  // 此处常等于1，保留原逻辑
        splitInfo.tcSplitSize = maxDealColNum / splitInfo.dBaseSize;
    }
}

__aicore__ inline Vec1SplitInfo PoolVector::SplitCoreV1(const Vec1RunInfo& info)
{
    Vec1SplitInfo splitInfo;

    // 1. 计算基础分组和分片大小
    CalcGroupInfo(info, splitInfo);

    // 2. 根据当前的 BlockIdx 计算任务分配（负载均衡）
    CalcTaskDistribution(info, splitInfo);

    // 3. 刷新迭代器并获取当前核的起始位置状态
    UpdateIteratorState(info, splitInfo);

    if (splitInfo.dealTcSize == 0) {
        return splitInfo;
    }

    // 4. 计算具体在内存中的切块（Tiling）逻辑
    CalcTilingStrategy(splitInfo);

    return splitInfo;
}

__aicore__ inline void PoolVector::ComputeVec1(const Vec1RunInfo& info)
{
    if (info.dealTcNum == 0) {
        return;
    }
    Vec1SplitInfo splitInfo = SplitCoreV1(info);
    // 计算当前VecCore的任务量
    if (splitInfo.dealTcSize == 0) {
        return;
    }

    MegaPoolVec1SliceIterator sliceIterator(tools_);
    sliceIterator.SetMaxBatchSize(constInfo_.batchSize);
    uint64_t baseOffset = (GetBlockIdx() % splitInfo.vec1GroupSize) * splitInfo.dBaseSize;
    for (uint32_t dLoopIdx = 0; dLoopIdx < splitInfo.dLoopCount; dLoopIdx++) {
        uint64_t dBaseOffset = baseOffset + dLoopIdx * splitInfo.dSplitSize;

        CopyInApe(apeUb, dBaseOffset, splitInfo.dSplitSize);

        sliceIterator.Reset(splitInfo.curBStart, splitInfo.curSStart, splitInfo.dealSeqStartIdx, 0U);
        for (uint32_t tcIdx = 0; tcIdx < splitInfo.dealTcSize; tcIdx += splitInfo.tcSplitSize) {
            uint32_t actDealTcSize = min(splitInfo.tcSplitSize, splitInfo.dealTcSize - tcIdx);

            // 处理单个切块
            sliceIterator.SetNeedDealTcSize(actDealTcSize);
            sliceIterator.SetDealedTcCnt(0U);
            DealVec1BaseBlock(info, sliceIterator, dBaseOffset, splitInfo.dSplitSize);
        }
    }
}
}  // namespace MegaPool
#endif  // MEGA_POOL_VECTOR_H
