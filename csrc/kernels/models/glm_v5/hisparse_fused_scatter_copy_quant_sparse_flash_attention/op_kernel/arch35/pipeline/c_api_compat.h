// SPDX-License-Identifier: Apache-2.0
// Ascend C primitives derived from the DSL 0.8.4 reference.
#pragma once
#include <c_api/asc_simd.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
namespace cannbotdsl_92 {

template <typename T>
__aicore__ inline void cannbotdsl_copy_gm2ub_align(__ubuf__ T* dst, __gm__ T* src, uint32_t burst_count,
                                                   uint32_t burst_len, uint8_t left_padding_num,
                                                   uint8_t right_padding_num, bool enable_constant_pad,
                                                   uint8_t l2_cache_mode, uint64_t src_stride, uint32_t dst_stride)
{
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_gm2ub_align takes asc_load_l2_cache_mode.
        // The uint8_t overload is a declaration without a .vector body.
        asc_copy_gm2ub_align(dst, src, burst_count, burst_len, left_padding_num, right_padding_num, enable_constant_pad,
                             static_cast<asc_load_l2_cache_mode>(l2_cache_mode), src_stride, dst_stride);
#else
        copy_gm_to_ubuf_align_v2(dst, src, 0, burst_count, burst_len, left_padding_num, right_padding_num,
                                 enable_constant_pad, l2_cache_mode, src_stride, dst_stride);
#endif
    }
}

template <typename T>
__aicore__ inline void cannbotdsl_copy_ub2gm_align(__gm__ T* dst, __ubuf__ T* src, uint32_t burst_count,
                                                   uint32_t burst_len, uint8_t l2_cache_mode, uint64_t dst_stride,
                                                   uint32_t src_stride)
{
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_ub2gm_align takes asc_store_l2_cache_mode and
        // calls the 12-arg copy_ubuf_to_gm_align_v2. The 8-arg A5 intrinsic
        // does not support dav-9201.
        asc_copy_ub2gm_align(dst, src, burst_count, burst_len, static_cast<asc_store_l2_cache_mode>(l2_cache_mode),
                             dst_stride, src_stride);
#else
        copy_ubuf_to_gm_align_v2((__gm__ void*)dst, (__ubuf__ void*)src, 0, burst_count, burst_len, l2_cache_mode,
                                 dst_stride, src_stride);
#endif
    }
}

__aicore__ inline void asc_set_l0c_copy_prequant(uint64_t config)
{
    if ASC_IS_AIC {
        set_quant_pre(config);
    }
}

// Both QK and PV publish FP32 tiles split between the two vector cores.
__aicore__ inline void StoreTile(__ubuf__ float* dst, __cc__ float* src, uint16_t columns, uint16_t heads,
                                 uint32_t pitch, uint8_t unitFlag)
{
    if ASC_IS_AIC {
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        copy_matrix_cc_to_ub(dst, src, 0, columns, heads, pitch, heads, 1, false, 0, unitFlag, QuantMode_t::NoQuant, 0,
                             false, true, static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false,
                             false, false, false);
    }
}

// Stable FP32 -> BF16 register casts: preserve SDK 9.2 position semantics.
template <bool Odd>
__simd_callee__ inline void cannbotdsl_float2bfloat16_rn(vector_bfloat16_t& dst, vector_float src, vector_bool mask)
{
    if ASC_IS_AIV {
        if constexpr (Odd) {
            vcvt(dst, src, mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
        } else {
            vcvt(dst, src, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        }
    }
}

}  // namespace cannbotdsl_92
#endif
