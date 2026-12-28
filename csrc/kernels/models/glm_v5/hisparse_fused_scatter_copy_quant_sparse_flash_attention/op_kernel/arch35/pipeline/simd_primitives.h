// SPDX-License-Identifier: Apache-2.0
// Ascend C primitives derived from the DSL 0.8.4 reference.
#pragma once
#include "layout.h"
namespace copy_sfa_pipeline {
namespace simd {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
// Disjoint even/odd conversions zero the unused lanes. Merge their bits
// directly rather than sending already rounded BF16 values through an add.
__simd_callee__ inline void PackPairs(vector_bfloat16_t& dst, vector_float even, vector_float odd, vector_bool floats,
                                      vector_bool packed)
{
    vector_bfloat16_t lo, hi;
    cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(lo, even, floats);
    cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(hi, odd, floats);
    asc_or((vector_uint16_t&)dst, (vector_uint16_t&)lo, (vector_uint16_t&)hi, packed);
}
#endif

// Packed KV row: 4 x 128 FP8 values, 64 BF16 RoPE values and 4 FP32 scales.
// Each 16-column NZ block leaves one extra 16-element row in UB.
__simd_vf__ inline void Dequant16(__ubuf__ uint8_t* raw, __ubuf__ bfloat16_t* nz)
{
    constexpr int nzStride = 17;
    constexpr int groupStride = 128 * nzStride;
    uint32_t nf = 64, nb = 128, nr = 64, nx = 256;
    vector_bool floats = asc_update_mask_b32(nf);
    vector_bool values = asc_update_mask_b16(nb);
    vector_bool rope = asc_update_mask_b16(nr);
    vector_bool bytes = asc_update_mask_b8(nx);
    for (int row = 0; row < 16; ++row) {
        auto src = raw + row * RawPitch;
        auto dst = nz + row * 16;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            vector_float scale, even, odd, lo, hi;
            vector_uint8_t packed;
            asc_loadalign_brc(scale, (__ubuf__ float*)(src + 640) + group);
            asc_loadalign_unpack(packed, src + group * 128);
            auto& fp8 = (vector_fp8_e4m3fn_t&)packed;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
            asc_e4m32float(even, fp8, bytes, ASC_DISPERSE_FIRST_QUARTER);
#else
            asc_e4m32float(even, fp8, bytes);
#endif
            asc_e4m32float_v3(odd, fp8, bytes);
            asc_mul(lo, even, scale, floats);
            asc_mul(hi, odd, scale, floats);
            vector_bfloat16_t merged;
            PackPairs(merged, lo, hi, floats, values);
            asc_storealign(dst + group * groupStride, merged, nzStride, 0, values);
        }
        vector_bfloat16_t rotary;
        asc_loadalign(rotary, (__ubuf__ bfloat16_t*)(src + 512), 1, 0, rope);
        asc_storealign(dst + 4 * groupStride, rotary, nzStride, 0, rope);
    }
}

// Scores for one head occupy 128 FP32 lanes. Split even/odd tokens so the
// reductions use 64 lanes and the packed BF16 probabilities go straight to NZ.
// The first lane of each reduction is the per-head scalar.
template <int Rows, bool First, bool Masked>
__simd_vf__ inline void OnlineSoftmax(__ubuf__ float* scores, __ubuf__ float* maximum, __ubuf__ float* sum,
                                      __ubuf__ float* correction, __ubuf__ bfloat16_t* probability, float scale,
                                      int valid)
{
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool packed = asc_create_mask_b16(PAT_ALL);
    uint32_t count = 1, width = Rows;
    vector_bool scalar = asc_update_mask_b32(count);
    vector_bool heads = asc_update_mask_b32(width);
    vector_float previous, previousSum, factor;
    if constexpr (!First) {
        vector_float old;
        asc_loadalign(old, maximum);
        asc_mem_bar(VLD_VST);
        asc_loadalign(previousSum, sum);
        asc_mul_scalar(previous, old, scale, heads);
    }
    vector_int32_t negInf;
    vector_bool padEven, padOdd;
    if constexpr (Masked) {
        vector_int32_t lane, even, odd;
        asc_duplicate_scalar(negInf, -8388608);  // 0xff800000 = -inf
        asc_arange(lane, 0);
        asc_mul_scalar(even, lane, 2, all);
        asc_add_scalar(odd, even, 1, all);
        asc_ge_scalar(padEven, even, valid, all);
        asc_ge_scalar(padOdd, odd, valid, all);
    }

    vector_store_unalign maxCursor, sumCursor;
    auto maxDst = maximum;
#pragma unroll 1
    for (int head = 0; head < Rows; ++head) {
        vector_float even, odd, pairs, peak;
        asc_loadalign_deintlv(even, odd, scores + head * 128);
        if constexpr (Masked) {
            asc_select(even, (vector_float&)negInf, even, padEven);
            asc_select(odd, (vector_float&)negInf, odd, padOdd);
        }
        asc_max(pairs, even, odd, all);
        asc_reduce_max(peak, pairs, all);
        if constexpr (!First) {
            vector_float old;
            asc_loadalign_brc(old, maximum + head);
            asc_max(peak, peak, old, scalar);
        }
        asc_storeunalign_postupdate(maxDst, maxCursor, peak, 1U);
    }
    asc_storeunalign_post(maxDst, maxCursor);
    asc_mem_bar(VST_VLD);
    if constexpr (!First) {
        vector_float updated, scaled;
        asc_loadalign(updated, maximum);
        asc_mul_scalar(scaled, updated, scale, heads);
        asc_exp_sub(factor, previous, scaled, heads);
        asc_storealign(correction, factor, heads);
    }

    auto sumDst = sum;
#pragma unroll 1
    for (int head = 0; head < Rows; ++head) {
        vector_float even, odd, peak, offset, x, y, p, q;
        asc_loadalign_deintlv(even, odd, scores + head * 128);
        if constexpr (Masked) {
            asc_select(even, (vector_float&)negInf, even, padEven);
            asc_select(odd, (vector_float&)negInf, odd, padOdd);
        }
        asc_loadalign_brc(peak, maximum + head);
        asc_mul_scalar(offset, peak, scale, all);
        asc_mul_scalar(x, even, scale, all);
        asc_exp_sub(p, x, offset, all);
        asc_mul_scalar(y, odd, scale, all);
        asc_exp_sub(q, y, offset, all);

        vector_float pairs, total;
        asc_add(pairs, p, q, all);
        asc_reduce_sum(total, pairs, all);
        asc_storeunalign_postupdate(sumDst, sumCursor, total, 1U);
        vector_bfloat16_t nz;
        PackPairs(nz, p, q, all, packed);
        asc_storealign(probability + head * 16, nz, (uint16_t)33, (uint16_t)0, packed);
    }
    asc_storeunalign_post(sumDst, sumCursor);
    if constexpr (!First) {
        asc_mem_bar(VST_VLD);
        vector_float current;
        asc_loadalign(current, sum);
        asc_madd(previousSum, factor, current, heads);
        asc_storealign(sum, previousSum, heads);
    }
}

// Each PV half has 256 columns per head. The first tile initializes the
// accumulator; later tiles arrive 8192 floats above it. On the last tile
// each BF16 store overwrites only already consumed FP32 values.
template <int Rows, bool First, bool Last>
__simd_vf__ inline void Accumulate(__ubuf__ float* pv, __ubuf__ float* correction, __ubuf__ float* sum)
{
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (int head = 0; head < Rows; ++head) {
        vector_float factor, inverse;
        if constexpr (!First) asc_loadalign_brc(factor, correction + head);
        if constexpr (Last) {
            vector_float one, norm;
            asc_duplicate_scalar(one, 1.0f);
            asc_loadalign_brc(norm, sum + head);
            asc_div(inverse, one, norm, all);
        }
#pragma unroll
        for (int col = 0; col < 256; col += 64) {
            auto dst = pv + head * 256 + col;
            vector_float acc;
            asc_loadalign(acc, dst);
            if constexpr (!First) {
                vector_float next;
                asc_loadalign(next, dst + 8192);
                asc_madd(acc, factor, next, all);
            }
            if constexpr (Last) {
                vector_float scaled;
                vector_bfloat16_t result;
                asc_mul(scaled, acc, inverse, all);
                cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(result, scaled, all);
                auto out = (__ubuf__ bfloat16_t*)(pv + 8192) + head * 512 + col;
                asc_storealign_pack((__ubuf__ uint32_t*)out, *(vector_uint32_t*)&result, all);
            } else {
                asc_storealign(dst, acc, all);
            }
        }
    }
}

__simd_vf__ inline void ZeroOutputRow(__ubuf__ bfloat16_t* row)
{
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, __builtin_bit_cast(bfloat16_t, uint16_t(0)), all);
    for (int col = 0; col < ValueDim; col += 128) asc_storealign(row + col, zero, all);
}

}  // namespace simd
}  // namespace copy_sfa_pipeline
