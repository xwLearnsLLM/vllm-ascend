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
 * \file flash_attention_score_antiquant_processor.h
 * \brief
 */
#ifndef FLASH_ATTENTION_SCORE_ANTIQUANT_PROCESSOR_H
#define FLASH_ATTENTION_SCORE_ANTIQUANT_PROCESSOR_H

#include "mixed_quant_flash_attn_tiling_data.h"
#include "../../../common/op_kernel/arch35/vf/vf_antiquant_w4.h"

using namespace AscendC;
using namespace fa_base_matmul;

enum class AntiquantTypeEnum : uint8_t { PER_CHANNEL = 0 };

namespace BaseApi {
template <typename ScaleT, bool duplicate>
__simd_vf__ inline void ExpandPagedScale(__ubuf__ ScaleT* src, __ubuf__ bfloat16_t* dst, uint16_t repeats)
{
    auto mask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < repeats; ++i) {
        Reg::RegTensor<bfloat16_t> input;
        if constexpr (sizeof(ScaleT) == 1) {
            FaVectorApi::LoadE8M0ScaleAsBf16(src + i * 128, input, mask);
        } else {
            Reg::LoadAlign(input, src + i * 128);
        }
        if constexpr (duplicate) {
            // The FIA ND FP4 VF uses DIST_E2B_B16 and needs two entries per D32 group.
            Reg::RegTensor<bfloat16_t> first, second;
            Reg::Interleave(first, second, input, input);
            Reg::StoreAlign(dst + i * 256, first, mask);
            Reg::StoreAlign(dst + i * 256 + 128, second, mask);
        } else {
            Reg::StoreAlign(dst + i * 128, input, mask);
        }
    }
}

// The interleaved BBND copy puts each head's scale row in one 32-byte UB block.
template <typename ScaleT>
__simd_vf__ inline void ExpandPagedBbndScale(__ubuf__ ScaleT* src, __ubuf__ bfloat16_t* dst, uint16_t rows,
                                             uint16_t groups)
{
    Reg::UnalignRegForStore dstState;
    auto mask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        Reg::RegTensor<bfloat16_t> input, first, second;
        auto* rowSrc = src + row * (ONE_BLK_SIZE / sizeof(ScaleT));
        if constexpr (sizeof(ScaleT) == 1) {
            FaVectorApi::LoadE8M0ScaleAsBf16(rowSrc, input, mask);
        } else {
            Reg::LoadAlign(input, rowSrc);
        }
        Reg::Interleave(first, second, input, input);
        Reg::StoreUnAlign<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dst, first, dstState, groups * 2);
    }
    Reg::StoreUnAlignPost<bfloat16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dst, dstState, 0);
}

__aicore__ constexpr uint16_t GetRealDealSize(uint16_t realSize)
{
    uint16_t dealSize = ((realSize >> 1) + 31) >> 5 << 5;  // 31 & 5 is Alighup 32
    return (dealSize > realSize) ? realSize : dealSize;
}

struct AntiquantTaskParamBaseAPI {
    bool scaleIsE8M0;
    uint32_t copyTotalS;
    uint32_t s2BatchOffset;
    uint64_t bIdx;
    uint64_t n2Idx;
    uint32_t kvCacheBlockSize;
    uint32_t pageShift;
    uint32_t maxBlockNumPerSeq;
    uint64_t scaleBnStride;
    uint64_t scaleN2Stride;
    uint32_t scaleRowStride;
    uint64_t paBlockStride;
    uint64_t paRowStride;
    uint64_t paN2HeadOffset;
};

struct FixedAntiquantBuffers {
    TBuf<> data, scale, output;
    TEventID inputReady, inputFree, resultReady;
    TEventID resultFree;

    __aicore__ inline void Init(TPipe& pipe, uint32_t inputBytes, uint32_t outputBytes, uint32_t scaleBytes)
    {
        pipe.InitBuffer(data, inputBytes);
        pipe.InitBuffer(scale, scaleBytes);
        pipe.InitBuffer(output, 2 * outputBytes);
        inputReady = pipe.AllocEventID<HardEvent::MTE2_V>();
        inputFree = pipe.AllocEventID<HardEvent::V_MTE2>();
        resultReady = pipe.AllocEventID<HardEvent::V_MTE3>();
        resultFree = pipe.AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::V_MTE2>(inputFree);
        ReturnResultCredits();
    }

    __aicore__ inline void WaitForResults()
    {
        WaitFlag<HardEvent::MTE3_V>(resultFree);
    }

    __aicore__ inline void ReturnResultCredits()
    {
        SetFlag<HardEvent::MTE3_V>(resultFree);
    }

    __aicore__ inline void Release(TPipe& pipe)
    {
        WaitForResults();
        WaitFlag<HardEvent::V_MTE2>(inputFree);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(inputReady);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(inputFree);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(resultReady);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(resultFree);
    }
};

struct QueuedBbndBuffers {
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<> scalePadding;

    __aicore__ inline void Init(TPipe& pipe, uint32_t inputBytes, uint32_t outputBytes)
    {
        pipe.InitBuffer(input, 3, inputBytes);
        pipe.InitBuffer(output, 2, outputBytes);
        // Reserve the former K/V scale slots to keep the original BBND Vec1/Vec2 buffer offsets.
        pipe.InitBuffer(scalePadding, 6144);
    }

    __aicore__ inline LocalTensor<float> AllocScratch()
    {
        return output.template AllocTensor<float>();
    }
    __aicore__ inline void FreeScratch(LocalTensor<float>& scratch)
    {
        output.FreeTensor(scratch);
    }
};

template <mixed_quant_flash_attn::KvLayout Layout, typename Q_T, typename KV_T, uint32_t dBaseSize, uint32_t KvRows>
class AntiquantProcessorBaseAPI {
public:
    using Buffers = typename std::conditional<Layout == mixed_quant_flash_attn::KvLayout::BBND, QueuedBbndBuffers,
                                              FixedAntiquantBuffers>::type;
    static __aicore__ inline void Process(Buffer<BufferType::L1>& l1Buffer, GlobalTensor<KV_T>& kvGm,
                                          GlobalTensor<Q_T>& scaleGm, GlobalTensor<int32_t>& blockTableGm,
                                          TBuf<>& decodedScale, Buffers& buffers,
                                          const AntiquantTaskParamBaseAPI& taskParam, int32_t taskId, bool isBeforeHalf,
                                          int32_t s2RealSize)
    {
        if (taskParam.copyTotalS == 0) {
            CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(CV_L1_EVENT[taskId & 1]);
            CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(VC_L1_EVENT[taskId & 1]);
            return;
        }
        if constexpr (kBbnd) {
            if (taskParam.scaleIsE8M0) {
                ProcessBbndHalfTile<uint8_t>(l1Buffer, kvGm, scaleGm, blockTableGm, decodedScale, buffers, taskParam,
                                             taskId, isBeforeHalf, s2RealSize);
            } else {
                ProcessBbndHalfTile<Q_T>(l1Buffer, kvGm, scaleGm, blockTableGm, decodedScale, buffers, taskParam,
                                         taskId, isBeforeHalf, s2RealSize);
            }
        } else if (taskParam.scaleIsE8M0) {
            ProcessHalfTile<uint8_t>(l1Buffer, kvGm, scaleGm, blockTableGm, decodedScale, buffers, taskParam, taskId,
                                     isBeforeHalf, s2RealSize);
        } else {
            ProcessHalfTile<Q_T>(l1Buffer, kvGm, scaleGm, blockTableGm, decodedScale, buffers, taskParam, taskId,
                                 isBeforeHalf, s2RealSize);
        }
    }

private:
    static constexpr bool kNz = Layout == mixed_quant_flash_attn::KvLayout::NZ;
    static constexpr bool kBbnd = Layout == mixed_quant_flash_attn::KvLayout::BBND;
    static constexpr uint32_t kGroups = dBaseSize / 32;
    static constexpr uint32_t kBbndChunkRows = KvRows / 4;

    template <typename ScaleT>
    static __aicore__ inline void ProcessBbndHalfTile(Buffer<BufferType::L1>& l1Buffer, GlobalTensor<KV_T>& kvGm,
                                                      GlobalTensor<Q_T>& scaleGm, GlobalTensor<int32_t>& blockTableGm,
                                                      TBuf<>& decodedScale, QueuedBbndBuffers& buffers,
                                                      const AntiquantTaskParamBaseAPI& taskParam, int32_t taskId,
                                                      bool isBeforeHalf, int32_t s2RealSize)
    {
        constexpr uint32_t maxPages = KvRows / (2 * 64) + 1;
        constexpr uint32_t scaleBytes = sizeof(ScaleT);
        const uint32_t totalRows = taskParam.copyTotalS;
        const uint32_t pageSize = taskParam.kvCacheBlockSize;
        const uint32_t firstInPage = taskParam.s2BatchOffset & (pageSize - 1);
        const uint64_t tableStart =
            taskParam.bIdx * taskParam.maxBlockNumPerSeq + (taskParam.s2BatchOffset >> taskParam.pageShift);
        const uint64_t scaleHeadOffset = taskParam.n2Idx * taskParam.scaleN2Stride;
        const uint32_t scaleStride = (taskParam.scaleRowStride - kGroups) * scaleBytes;
        auto scale = scaleGm.template ReinterpretCast<ScaleT>();
        auto packed = buffers.input.template AllocTensor<ScaleT>();
        // Resolve each physical page once and reuse its ID in the following KV chunks.
        uint32_t pages[maxPages];

        for (uint32_t done = 0, i = 0, inPage = firstInPage; done < totalRows; ++i) {
            const uint32_t page = blockTableGm.GetValue(tableStart + i);
            pages[i] = page;
            const uint32_t rows = Min(pageSize - inPage, totalRows - done);
            const uint64_t offset =
                page * taskParam.scaleBnStride + scaleHeadOffset + inPage * taskParam.scaleRowStride;
            DataCopyPad(packed[done * (ONE_BLK_SIZE / scaleBytes)], scale[offset],
                        DataCopyExtParams{static_cast<uint16_t>(rows), kGroups * scaleBytes, scaleStride, 0, 0},
                        DataCopyPadExtParams<ScaleT>{false, 0, 0, 0});
            done += rows;
            inPage = 0;
        }
        buffers.input.EnQue(packed);
        auto validScale = buffers.input.template DeQue<ScaleT>();
        auto scales = DecodeScale(validScale, decodedScale, totalRows, 0);
        buffers.input.FreeTensor(validScale);

        auto out = l1Buffer.GetTensor<Q_T>();
        auto src = kvGm.template ReinterpretCast<uint8_t>();
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(CV_L1_EVENT[taskId & 1]);
        // Separate queue slots let MTE2, the FIA VF, and MTE3 overlap between chunks.
        for (uint32_t begin = 0; begin < totalRows;) {
            const uint32_t rows = Min(totalRows - begin, kBbndChunkRows);
            auto input = buffers.input.template AllocTensor<KV_T>();
            auto dst = input.template ReinterpretCast<uint8_t>();
            LoadBbndKv(dst, src, pages, firstInPage, begin, begin + rows, taskParam);
            buffers.input.EnQue(input);
            auto raw = buffers.input.template DeQue<KV_T>();
            auto result = buffers.output.template AllocTensor<Q_T>();
            auto chunkScale = scales[begin * kGroups * 2];
            FaVectorApi::AntiquantVFFP4_norm<Q_T, KV_T, dBaseSize, false>(raw, result, chunkScale, rows);
            buffers.input.FreeTensor(raw);
            buffers.output.EnQue(result);
            auto output = buffers.output.template DeQue<Q_T>();
            CopyAntiquantResToL1(out, output, rows, isBeforeHalf, s2RealSize, begin);
            buffers.output.FreeTensor(output);
            begin += rows;
        }
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(VC_L1_EVENT[taskId & 1]);
    }

    static __aicore__ inline void LoadBbndKv(LocalTensor<uint8_t>& dst, GlobalTensor<uint8_t>& src,
                                             const uint32_t* pages, uint32_t firstInPage, uint32_t begin, uint32_t end,
                                             const AntiquantTaskParamBaseAPI& taskParam)
    {
        const uint32_t pageSize = taskParam.kvCacheBlockSize;
        const uint32_t stride = (taskParam.paRowStride - dBaseSize) / 2;
        for (uint32_t done = begin; done < end;) {
            const uint32_t logical = firstInPage + done;
            const uint32_t inPage = logical & (pageSize - 1);
            const uint32_t page = pages[logical >> taskParam.pageShift];
            const uint32_t rows = Min(pageSize - inPage, end - done);
            const uint64_t offset =
                page * taskParam.paBlockStride + taskParam.paN2HeadOffset + inPage * taskParam.paRowStride;
            DataCopyPad(dst[(done - begin) * dBaseSize / 2], src[offset / 2],
                        DataCopyExtParams{static_cast<uint16_t>(rows), dBaseSize / 2, stride, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            done += rows;
        }
    }

    template <typename ScaleT>
    static __aicore__ inline void ProcessHalfTile(Buffer<BufferType::L1>& l1Buffer, GlobalTensor<KV_T>& kvGm,
                                                  GlobalTensor<Q_T>& scaleGm, GlobalTensor<int32_t>& blockTableGm,
                                                  TBuf<>& decodedScale, FixedAntiquantBuffers& buffers,
                                                  const AntiquantTaskParamBaseAPI& taskParam, int32_t taskId,
                                                  bool isBeforeHalf, int32_t s2RealSize)
    {
        WaitFlag<HardEvent::V_MTE2>(buffers.inputFree);
        auto packedScale = buffers.scale.Get<ScaleT>();
        auto raw = buffers.data.Get<KV_T>();
        auto scale = scaleGm.template ReinterpretCast<ScaleT>();
        auto bytes = kvGm.template ReinterpretCast<uint8_t>();
        auto rawBytes = raw.template ReinterpretCast<uint8_t>();
        constexpr uint32_t scaleBytes = sizeof(ScaleT);
        const uint32_t totalRows = taskParam.copyTotalS;
        const uint32_t pageSize = taskParam.kvCacheBlockSize;
        const uint32_t groupStride = (totalRows + 31) / 32 * 32;
        uint32_t inPage = taskParam.s2BatchOffset & (pageSize - 1);
        uint64_t tableIndex =
            taskParam.bIdx * taskParam.maxBlockNumPerSeq + (taskParam.s2BatchOffset >> taskParam.pageShift);
        const uint64_t scaleHeadOffset = taskParam.n2Idx * taskParam.scaleN2Stride;
        const DataCopyPadExtParams<uint8_t> noBytePad{false, 0, 0, 0};
        const DataCopyPadExtParams<ScaleT> noScalePad{false, 0, 0, 0};

        for (uint32_t done = 0; done < totalRows;) {
            const uint32_t page = blockTableGm.GetValue(tableIndex++);
            const uint32_t rows = Min(pageSize - inPage, totalRows - done);
            const uint64_t rawOffset =
                page * taskParam.paBlockStride + taskParam.paN2HeadOffset + inPage * taskParam.paRowStride;
            const uint64_t scaleOffset =
                page * taskParam.scaleBnStride + scaleHeadOffset + inPage * taskParam.scaleRowStride;
            if constexpr (kNz) {
                CopyKVPaNz(rawBytes[done * 8], bytes[rawOffset / 2], rows, totalRows, pageSize);
                constexpr uint32_t blockElems = ONE_BLK_SIZE / scaleBytes;
                const uint32_t dstSkip = groupStride / blockElems - (rows + blockElems - 1) / blockElems;
                DataCopyPad(packedScale[done], scale[scaleOffset],
                            DataCopyExtParams{kGroups, rows * scaleBytes, (pageSize - rows) * scaleBytes, dstSkip, 0},
                            noScalePad);
            } else {
                DataCopyPad(rawBytes[done * dBaseSize / 2], bytes[rawOffset / 2],
                            DataCopyExtParams{1, rows * dBaseSize / 2, 0, 0, 0}, noBytePad);
                DataCopyPad(packedScale[done * kGroups], scale[scaleOffset],
                            DataCopyExtParams{1, rows * kGroups * scaleBytes, 0, 0, 0}, noScalePad);
            }
            done += rows;
            inPage = 0;
        }
        SetFlag<HardEvent::MTE2_V>(buffers.inputReady);
        WaitFlag<HardEvent::MTE2_V>(buffers.inputReady);
        auto scales = DecodeScale(packedScale, decodedScale, totalRows, groupStride);

        auto out = l1Buffer.GetTensor<Q_T>();
        auto result = buffers.output.Get<Q_T>();
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(CV_L1_EVENT[taskId & 1]);
        WaitFlag<HardEvent::MTE3_V>(buffers.resultFree);
        if constexpr (kNz) {
            FaVectorApi::AntiquantVFImplW4PerTokenGroupNz<Q_T, KV_T, dBaseSize>(raw, result, scales, totalRows,
                                                                                totalRows);
        } else {
            FaVectorApi::AntiquantVFFP4_norm<Q_T, KV_T, dBaseSize, false>(raw, result, scales, totalRows);
        }
        SetFlag<HardEvent::V_MTE3>(buffers.resultReady);
        WaitFlag<HardEvent::V_MTE3>(buffers.resultReady);
        CopyAntiquantResToL1(out, result, totalRows, isBeforeHalf, s2RealSize);
        SetFlag<HardEvent::MTE3_V>(buffers.resultFree);
        SetFlag<HardEvent::V_MTE2>(buffers.inputFree);
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(VC_L1_EVENT[taskId & 1]);
    }

    template <typename ScaleT>
    static __aicore__ inline LocalTensor<Q_T> DecodeScale(LocalTensor<ScaleT>& packed, TBuf<>& decoded, uint32_t rows,
                                                          uint32_t groupStride)
    {
        if constexpr (kNz && sizeof(ScaleT) == sizeof(Q_T)) {
            return packed;
        } else {
            auto result = decoded.Get<Q_T>();
            auto* src = reinterpret_cast<__ubuf__ ScaleT*>(packed.GetPhyAddr());
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
            if constexpr (kBbnd) {
                ExpandPagedBbndScale(src, dst, rows, kGroups);
            } else if constexpr (kNz) {
                ExpandPagedScale<ScaleT, false>(src, dst, (groupStride * kGroups + 127) / 128);
            } else {
                ExpandPagedScale<ScaleT, true>(src, dst, (rows * kGroups + 127) / 128);
            }
            return result;
        }
    }

    static __aicore__ inline void CopyKVPaNz(const LocalTensor<uint8_t>& dst, const GlobalTensor<uint8_t>& src,
                                             uint32_t rows, uint32_t totalRows, uint32_t pageSize)
    {
        constexpr uint32_t d0 = 16;
        constexpr uint32_t rowBytes = d0 / 2;
        const uint32_t rowBlocks = (rows * rowBytes + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE;
        const uint32_t dstRowStride = (totalRows * rowBytes + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE;
        const DataCopyExtParams params{dBaseSize / d0, rows * rowBytes, (pageSize - rows) * rowBytes,
                                       dstRowStride - rowBlocks, 0};
        DataCopyPad(dst, src, params, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }

    static __aicore__ inline void CopyAntiquantResToL1(LocalTensor<Q_T>& dst, LocalTensor<Q_T>& src, uint32_t rows,
                                                       bool isBeforeHalf, int32_t s2RealSize, uint32_t rowOffset = 0)
    {
        const uint16_t dstStep = (s2RealSize + 15) / 16 * 16;
        const uint32_t offset = ((isBeforeHalf ? 0 : GetRealDealSize(s2RealSize)) + rowOffset) * 16;
        DataCopyParams params;
        params.blockCount = dBaseSize / (ONE_BLK_SIZE / sizeof(Q_T));
        params.blockLen = rows;
        params.srcStride = kNz ? 0 : 1;
        params.dstStride = dstStep - rows;
        DataCopy(dst[offset], src, params);
    }
};
}  // namespace BaseApi
#endif
