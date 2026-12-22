#pragma once

#include <gemm/bf16_tiling.hpp>

#include "gemm_config.hpp"

namespace flashinfer::deepseek {

inline Bf16TilingData make_bf16_tiling(const GemmDesc& desc, const GemmConfig& config, unsigned mode)
{
    if (!config.mad_n || config.mad_n > 256 || config.mad_n % (mode == 2 ? 64 : 16))
        throw std::runtime_error("Unsupported BF16 GEMM tile width");
    const auto args = desc.epilogue_class->make_epilogue_operator_args(desc.n);
    return {reinterpret_cast<uintptr_t>(desc.a_ptr),
            reinterpret_cast<uintptr_t>(desc.b_ptr),
            reinterpret_cast<uintptr_t>(desc.d_ptr),
            args.bias,
            desc.outer_stride_a,
            desc.outer_stride_b,
            desc.outer_stride_d,
            desc.m,
            desc.n,
            config.num_blocks,
            config.block_m,
            config.block_n,
            config.block_k,
            config.mad_m,
            config.mad_n,
            config.mad_k,
            config.num_l1_stages,
            config.num_l0_stages,
            config.num_epilogue_stages,
            static_cast<uint32_t>(config.l2_ctrl_a),
            static_cast<uint32_t>(config.l2_ctrl_b),
            static_cast<uint32_t>(config.l2_ctrl_store_cd),
            static_cast<uint32_t>(desc.major_a),
            static_cast<uint32_t>(desc.major_b),
            desc.acc,
            desc.cd_dtype == ScalarType::FP32,
            config.resident_a,
            config.resident_b,
            args.alpha};
}

}  // namespace flashinfer::deepseek
