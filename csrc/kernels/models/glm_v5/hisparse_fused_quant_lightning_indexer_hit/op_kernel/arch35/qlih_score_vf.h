// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_QLIH_ARCH35_SCORE_VF_H
#define VLLM_QLIH_ARCH35_SCORE_VF_H

#include "kernel_operator.h"
#include "qlih_constants.h"

namespace qlih {

// Two independent score groups, each [row][page][128]. Keep the
// per-page FIX-to-vector ring separate from this vector-to-MTE3 ring.
constexpr uint32_t SCORE_STORE_PAGES = 16U;
static_assert(SCORE_STORE_PAGES && SCORE_STORE_PAGES <= 16U && (SCORE_STORE_PAGES & (SCORE_STORE_PAGES - 1U)) == 0U);
constexpr uint32_t SCORE_STORE_ROW_ELEMENTS = SCORE_STORE_PAGES * VECTOR_U16_LANES;

struct QliV2Bf16SortConstants {
    AscendC::MicroAPI::RegTensor<uint16_t> zero;
    AscendC::MicroAPI::RegTensor<uint16_t> fullMask;
    AscendC::MicroAPI::RegTensor<uint16_t> sign;
    AscendC::MicroAPI::RegTensor<uint16_t> nan;
};

__simd_callee__ inline void InitBf16SortConstants(QliV2Bf16SortConstants& constants, AscendC::MicroAPI::MaskReg& mask)
{
    AscendC::MicroAPI::Duplicate(constants.zero, static_cast<uint16_t>(0), mask);
    AscendC::MicroAPI::Duplicate(constants.fullMask, static_cast<uint16_t>(0xffffU), mask);
    AscendC::MicroAPI::Duplicate(constants.sign, static_cast<uint16_t>(0x8000U), mask);
    AscendC::MicroAPI::Duplicate(constants.nan, static_cast<uint16_t>(0x7fc0U), mask);
}

__simd_callee__ inline void Bf16ToSortable(AscendC::MicroAPI::RegTensor<uint16_t>& output,
                                           AscendC::MicroAPI::RegTensor<bfloat16_t>& input,
                                           QliV2Bf16SortConstants& constants, AscendC::MicroAPI::MaskReg& mask)
{
    auto& bits = reinterpret_cast<AscendC::MicroAPI::RegTensor<uint16_t>&>(input);
    AscendC::MicroAPI::MaskReg isNan;
    AscendC::MicroAPI::MaskReg isNegative;
    AscendC::MicroAPI::RegTensor<uint16_t> sign;
    AscendC::MicroAPI::RegTensor<uint16_t> xorMask;
    AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::EQ>(isNan, bits, constants.nan, mask);
    AscendC::MicroAPI::Select(output, constants.fullMask, bits, isNan);
    AscendC::MicroAPI::And(sign, output, constants.sign, mask);
    AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::GT>(isNegative, sign, constants.zero, mask);
    AscendC::MicroAPI::Select(xorMask, constants.fullMask, constants.sign, isNegative);
    AscendC::MicroAPI::Xor(output, output, xorMask, mask);
}

__simd_callee__ inline void PackBf16PairRna(AscendC::MicroAPI::RegTensor<bfloat16_t>& packed,
                                            AscendC::MicroAPI::RegTensor<float>& first,
                                            AscendC::MicroAPI::RegTensor<float>& second,
                                            AscendC::MicroAPI::MaskReg& mask32)
{
    static constexpr AscendC::MicroAPI::CastTrait castEven = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::MERGING, AscendC::RoundMode::CAST_ROUND};
    static constexpr AscendC::MicroAPI::CastTrait castOdd = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};
    AscendC::MicroAPI::DeInterleave(first, second, first, second);
    AscendC::MicroAPI::Cast<bfloat16_t, float, castOdd>(packed, second, mask32);
    AscendC::MicroAPI::Cast<bfloat16_t, float, castEven>(packed, first, mask32);
}

__simd_callee__ inline void AccumulateHead(AscendC::MicroAPI::RegTensor<float>& leftSum,
                                           AscendC::MicroAPI::RegTensor<float>& rightSum,
                                           AscendC::MicroAPI::RegTensor<float>& weights,
                                           AscendC::MicroAPI::RegTensor<uint32_t>& headLane, __ubuf__ float* qk,
                                           uint32_t secondBankStride, AscendC::MicroAPI::MaskReg& mask)
{
    AscendC::MicroAPI::RegTensor<float> weight;
    AscendC::MicroAPI::RegTensor<float> left;
    AscendC::MicroAPI::RegTensor<float> right;
    AscendC::MicroAPI::Gather(weight, weights, headLane);
    AscendC::MicroAPI::LoadAlign<float>(left, qk);
    AscendC::MicroAPI::LoadAlign<float>(right, qk + secondBankStride);
    AscendC::MicroAPI::Relu(left, left, mask);
    AscendC::MicroAPI::Relu(right, right, mask);
    AscendC::MicroAPI::MulAddDst(leftSum, left, weight, mask);
    AscendC::MicroAPI::MulAddDst(rightSum, right, weight, mask);
}

__simd_callee__ inline void WeightedRowKey(AscendC::MicroAPI::RegTensor<uint16_t>& sortable,
                                           AscendC::MicroAPI::RegTensor<float>& leftSum,
                                           AscendC::MicroAPI::RegTensor<float>& rightSum,
                                           AscendC::MicroAPI::RegTensor<float>& leftScale,
                                           AscendC::MicroAPI::RegTensor<float>& rightScale,
                                           QliV2Bf16SortConstants& constants, AscendC::MicroAPI::MaskReg& all32,
                                           AscendC::MicroAPI::MaskReg& all16)
{
    AscendC::MicroAPI::Mul(leftSum, leftSum, leftScale, all32);
    AscendC::MicroAPI::Mul(rightSum, rightSum, rightScale, all32);
    AscendC::MicroAPI::RegTensor<bfloat16_t> packed;
    PackBf16PairRna(packed, leftSum, rightSum, all32);
    Bf16ToSortable(sortable, packed, constants, all16);
}

// Each AIV owns at most two causal rows. Two rows share one head traversal;
// a single row accumulates even and odd heads independently.
template <bool TwoRows, bool Pool = false>
__simd_vf__ inline void WeightedScoreHeads(__ubuf__ uint16_t* output, __ubuf__ float* qk, uint32_t secondBankStride,
                                           __ubuf__ float* weights, uint32_t heads, __ubuf__ float* keyScale,
                                           uint32_t outputPitch, __ubuf__ uint16_t* pooled = nullptr)
{
    auto all32 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    auto all16 = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<float> weights0;
    AscendC::MicroAPI::RegTensor<float> left0, right0, left1, right1;
    AscendC::MicroAPI::LoadAlign<float>(weights0, weights);
    AscendC::MicroAPI::Duplicate(left0, 0.0F, all32);
    AscendC::MicroAPI::Duplicate(right0, 0.0F, all32);
    AscendC::MicroAPI::Duplicate(left1, 0.0F, all32);
    AscendC::MicroAPI::Duplicate(right1, 0.0F, all32);
    if constexpr (TwoRows) {
        for (uint16_t head = 0; head < static_cast<uint16_t>(heads); ++head) {
            AscendC::MicroAPI::RegTensor<uint32_t> lane;
            AscendC::MicroAPI::Duplicate(lane, static_cast<uint32_t>(head));
            auto headQk = qk + head * VECTOR_U16_LANES;
            using namespace AscendC::MicroAPI;
            auto second = headQk + heads * VECTOR_U16_LANES;
            RegTensor<float> a, b, c, d, w0, w1;
            LoadAlign<float>(a, headQk);
            LoadAlign<float>(b, headQk + secondBankStride);
            LoadAlign<float>(c, second);
            LoadAlign<float>(d, second + secondBankStride);
            Gather(w0, weights0, lane);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(w1, weights + VECTOR_U16_LANES + head);
            Relu(a, a, all32);
            Relu(b, b, all32);
            Relu(c, c, all32);
            Relu(d, d, all32);
            MulAddDst(left0, a, w0, all32);
            MulAddDst(right0, b, w0, all32);
            MulAddDst(left1, c, w1, all32);
            MulAddDst(right1, d, w1, all32);
        }
    } else {
        // Match LIM's single-row C8 unroll2: independent even/odd
        // accumulators shorten the dependent multiply-add chain.
        for (uint16_t head = 0; head < static_cast<uint16_t>(heads); head += 2U) {
            AscendC::MicroAPI::RegTensor<uint32_t> lane;
            AscendC::MicroAPI::Duplicate(lane, static_cast<uint32_t>(head));
            auto headQk = qk + head * VECTOR_U16_LANES;
            AccumulateHead(left0, right0, weights0, lane, headQk, secondBankStride, all32);
            AscendC::MicroAPI::Duplicate(lane, static_cast<uint32_t>(head + 1U));
            AccumulateHead(left1, right1, weights0, lane, headQk + VECTOR_U16_LANES, secondBankStride, all32);
        }
        AscendC::MicroAPI::Add(left0, left0, left1, all32);
        AscendC::MicroAPI::Add(right0, right0, right1, all32);
    }
    AscendC::MicroAPI::RegTensor<float> leftScale, rightScale;
    AscendC::MicroAPI::LoadAlign<float>(leftScale, keyScale);
    AscendC::MicroAPI::LoadAlign<float>(rightScale, keyScale + VECTOR_U32_LANES);
    QliV2Bf16SortConstants constants;
    InitBf16SortConstants(constants, all16);
    AscendC::MicroAPI::RegTensor<uint16_t> key0;
    WeightedRowKey(key0, left0, right0, leftScale, rightScale, constants, all32, all16);
    AscendC::MicroAPI::StoreAlign<uint16_t>(output, key0, all16);
    if constexpr (TwoRows) {
        AscendC::MicroAPI::RegTensor<uint16_t> key1;
        WeightedRowKey(key1, left1, right1, leftScale, rightScale, constants, all32, all16);
        AscendC::MicroAPI::StoreAlign<uint16_t>(output + outputPitch, key1, all16);
        if constexpr (Pool) {
            // Compare the encoded unsigned keys exactly as PoolScores does.
            // Both original rows remain intact for histogram TopK.
            AscendC::MicroAPI::MaskReg greater;
            AscendC::MicroAPI::RegTensor<uint16_t> maximum;
            AscendC::MicroAPI::Compare<uint16_t, AscendC::CMPMODE::GT>(greater, key1, key0, all16);
            AscendC::MicroAPI::Select(maximum, key1, key0, greater);
            AscendC::MicroAPI::StoreAlign<uint16_t>(pooled, maximum, all16);
        }
    }
}

}  // namespace qlih

#endif
