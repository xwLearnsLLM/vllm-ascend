// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// 版权归华为技术有限公司（2026）；依 CANN 开源软件许可协议 2.0 授权。

// 独立分页算子仅共享 Vector 原语，分开保护以允许随后包含完整公共实现。
#ifndef INDEXER_REGION_SCORE_COMMON_VECTOR_H
#define INDEXER_REGION_SCORE_COMMON_VECTOR_H
#include "kernel_operator.h"
#include "detail/head_reduce_vf.hpp"
namespace IndexerRegionScoreVector {
using namespace AscendC;

constexpr uint32_t H4_HEADS = 4U;
constexpr uint32_t H4_ROWS_PER_AIV = 16U;
constexpr uint32_t H4_VECTOR_LANES = 64U;
constexpr uint32_t H4_NEG_INF_BITS = 0xFF800000U;

template <uint32_t SEGMENTS, uint32_t WEIGHT_ROW_STRIDE>
__simd_callee__ inline void AccumulateH4RemainingHeads(
    __ubuf__ float* src0, __ubuf__ float* src1, __ubuf__ float* weights, uint16_t row, uint32_t headStride,
    MicroAPI::MaskReg& mask, MicroAPI::RegTensor<float>& in00, MicroAPI::RegTensor<float>& in01,
    MicroAPI::RegTensor<float>& in10, MicroAPI::RegTensor<float>& in11, MicroAPI::RegTensor<float>& wt0,
    MicroAPI::RegTensor<float>& wt1, MicroAPI::RegTensor<float>& acc00, MicroAPI::RegTensor<float>& acc01,
    MicroAPI::RegTensor<float>& acc10, MicroAPI::RegTensor<float>& acc11)
{
    for (uint16_t head = 1U; head < H4_HEADS; ++head) {
        MicroAPI::LoadAlign(in00, src0 + head * headStride);
        MicroAPI::LoadAlign(in10, src1 + head * headStride);
        if constexpr (SEGMENTS == 2U) {
            MicroAPI::LoadAlign(in01, src0 + head * headStride + H4_VECTOR_LANES);
            MicroAPI::LoadAlign(in11, src1 + head * headStride + H4_VECTOR_LANES);
        }
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(wt0, weights + row * WEIGHT_ROW_STRIDE + head);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(wt1,
                                                                     weights + (row + 1U) * WEIGHT_ROW_STRIDE + head);
        MicroAPI::MulAddDst(acc00, in00, wt0, mask);
        MicroAPI::MulAddDst(acc10, in10, wt1, mask);
        if constexpr (SEGMENTS == 2U) {
            MicroAPI::MulAddDst(acc01, in01, wt0, mask);
            MicroAPI::MulAddDst(acc11, in11, wt1, mask);
        }
    }
}

template <uint32_t SEGMENTS, uint32_t WEIGHT_ROW_STRIDE, uint32_t ROWS, bool CAUSAL>
__simd_vf__ inline void WeightedReduceH4RowsVFImpl(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* weights,
                                                   uint32_t headStride, uint32_t dstRowStride,
                                                   __ubuf__ int32_t* visible, int32_t tileBegin)
{
    static_assert(SEGMENTS == 1U || SEGMENTS == 2U, "regular H4 VF supports one or two 64-lane segments");
    static_assert(ROWS > 0U && ROWS <= H4_ROWS_PER_AIV && ROWS % 2U == 0U, "regular H4 VF requires complete row pairs");
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> in00, in01, in10, in11;
    MicroAPI::RegTensor<float> wt0, wt1;
    MicroAPI::RegTensor<float> acc00, acc01, acc10, acc11;
    MicroAPI::RegTensor<int32_t> columns0, columns1, visible0, visible1;
    MicroAPI::RegTensor<uint32_t> negativeInfinityBits;
    if constexpr (CAUSAL) {
        MicroAPI::Duplicate(negativeInfinityBits, H4_NEG_INF_BITS, mask);
        MicroAPI::Arange(columns0, tileBegin);
        MicroAPI::Arange(columns1, tileBegin + H4_VECTOR_LANES);
    }
    MicroAPI::MaskReg keep00, keep01, keep10, keep11;

    for (uint16_t row = 0U; row < ROWS; row += 2U) {
        __ubuf__ float* src0 = src + row * H4_HEADS * headStride;
        __ubuf__ float* src1 = src0 + H4_HEADS * headStride;
        MicroAPI::LoadAlign(in00, src0);
        MicroAPI::LoadAlign(in10, src1);
        if constexpr (SEGMENTS == 2U) {
            MicroAPI::LoadAlign(in01, src0 + H4_VECTOR_LANES);
            MicroAPI::LoadAlign(in11, src1 + H4_VECTOR_LANES);
        }
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(wt0, weights + row * WEIGHT_ROW_STRIDE);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(wt1, weights + (row + 1U) * WEIGHT_ROW_STRIDE);
        MicroAPI::Mul(acc00, in00, wt0, mask);
        MicroAPI::Mul(acc10, in10, wt1, mask);
        if constexpr (SEGMENTS == 2U) {
            MicroAPI::Mul(acc01, in01, wt0, mask);
            MicroAPI::Mul(acc11, in11, wt1, mask);
        }

        AccumulateH4RemainingHeads<SEGMENTS, WEIGHT_ROW_STRIDE>(src0, src1, weights, row, headStride, mask, in00, in01,
                                                                in10, in11, wt0, wt1, acc00, acc01, acc10, acc11);

        if constexpr (CAUSAL) {
            MicroAPI::LoadAlign<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(visible0, visible + row);
            MicroAPI::LoadAlign<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(visible1, visible + row + 1U);
            MicroAPI::Compare<int32_t, CMPMODE::LT>(keep00, columns0, visible0, mask);
            MicroAPI::Compare<int32_t, CMPMODE::LT>(keep10, columns0, visible1, mask);
            MicroAPI::Select(acc00, acc00, reinterpret_cast<MicroAPI::RegTensor<float>&>(negativeInfinityBits), keep00);
            MicroAPI::Select(acc10, acc10, reinterpret_cast<MicroAPI::RegTensor<float>&>(negativeInfinityBits), keep10);
            if constexpr (SEGMENTS == 2U) {
                MicroAPI::Compare<int32_t, CMPMODE::LT>(keep01, columns1, visible0, mask);
                MicroAPI::Compare<int32_t, CMPMODE::LT>(keep11, columns1, visible1, mask);
                MicroAPI::Select(acc01, acc01, reinterpret_cast<MicroAPI::RegTensor<float>&>(negativeInfinityBits),
                                 keep01);
                MicroAPI::Select(acc11, acc11, reinterpret_cast<MicroAPI::RegTensor<float>&>(negativeInfinityBits),
                                 keep11);
            }
        }

        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * dstRowStride, acc00, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + (row + 1U) * dstRowStride, acc10, mask);
        if constexpr (SEGMENTS == 2U) {
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * dstRowStride + H4_VECTOR_LANES,
                                                                        acc01, mask);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(
                dst + (row + 1U) * dstRowStride + H4_VECTOR_LANES, acc11, mask);
        }
    }
}

template <uint32_t SEGMENTS, uint32_t WEIGHT_ROW_STRIDE = H4_HEADS, uint32_t ROWS = H4_ROWS_PER_AIV>
__aicore__ inline void WeightedReduceH4RowsVF(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                              const LocalTensor<float>& weights, uint32_t weightOffset,
                                              uint32_t headStride, uint32_t dstRowStride)
{
    auto dstPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    auto srcPtr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    auto weightPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
    asc_vf_call<WeightedReduceH4RowsVFImpl<SEGMENTS, WEIGHT_ROW_STRIDE, ROWS, false>>(
        dstPtr, srcPtr, weightPtr + weightOffset, headStride, dstRowStride, static_cast<__ubuf__ int32_t*>(nullptr), 0);
}

template <uint32_t SEGMENTS, uint32_t WEIGHT_ROW_STRIDE = H4_HEADS, uint32_t ROWS = H4_ROWS_PER_AIV>
__aicore__ inline void WeightedReduceH4MaskedRowsVF(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                                    const LocalTensor<float>& weights, uint32_t weightOffset,
                                                    uint32_t headStride, uint32_t dstRowStride,
                                                    const LocalTensor<int32_t>& visible, int32_t tileBegin)
{
    auto dstPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    auto srcPtr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    auto weightPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
    asc_vf_call<WeightedReduceH4RowsVFImpl<SEGMENTS, WEIGHT_ROW_STRIDE, ROWS, true>>(
        dstPtr, srcPtr, weightPtr + weightOffset, headStride, dstRowStride,
        reinterpret_cast<__ubuf__ int32_t*>(visible.GetPhyAddr()), tileBegin);
}

}  // namespace IndexerRegionScoreVector
#endif  // 结束保护 INDEXER_REGION_SCORE_COMMON_VECTOR_H
