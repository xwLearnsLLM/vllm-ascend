// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Portions adapted from DeepGEMM-Ascend csrc/jit_kernels/gemm_config.hpp.

#pragma once

#include "../utils/format.hpp"
#include "gemm_config.hpp"

namespace std {

template <>
struct formatter<flashinfer::deepseek::GemmDesc> : formatter<string_view> {
    static auto format(flashinfer::deepseek::GemmDesc v, format_context& context)
    {
        std::format_to(context.out(),
                       "GemmDesc(m={}, n={}, k={}, cd_dtype={}, major_a={}, major_b={}, acc={}, "
                       "epilogue_type={}, compiled_dims='{}', gemm_type={}",
                       v.m, v.n, v.k, flashinfer::deepseek::GemmDesc::dtype_to_kernel_type(v.cd_dtype), v.major_a,
                       v.major_b, v.acc, v.epilogue_class->get_epilogue_operator_type(), v.compiled_dims, v.gemm_type);
        if (is_m_grouped(v.gemm_type))
            std::format_to(context.out(), ", num_groups={}, expected_m={}", v.num_groups, v.expected_m);
        if (is_k_grouped(v.gemm_type))
            std::format_to(context.out(), ", num_groups={}, expected_k={}", v.num_groups, v.expected_k);
        if (is_batched(v.gemm_type)) std::format_to(context.out(), ", batch={}", v.num_groups);
        std::format_to(context.out(), ")");
        return context.out();
    }
};

template <>
struct formatter<flashinfer::deepseek::GemmConfig> : formatter<string_view> {
    static auto format(flashinfer::deepseek::GemmConfig v, format_context& context)
    {
        return std::format_to(context.out(),
                              "GemmConfig(block={}x{}x{}, mad={}x{}x{}, l1_stages={}, l0_stages={}, "
                              "epi_stages={}, l1_sf_stages={}, sf_k_blocks={}, l2_ctrl={}/{}/{}, direct_store={}, "
                              "resident={}/{}/{}, dual_aiv_dequant={}, launch_options=LaunchOptions(num_blocks={}))",
                              v.block_m, v.block_n, v.block_k, v.mad_m, v.mad_n, v.mad_k, v.num_l1_stages,
                              v.num_l0_stages, v.num_epilogue_stages, v.num_l1_sf_stages, v.sf_k_blocks, v.l2_ctrl_a,
                              v.l2_ctrl_b, v.l2_ctrl_store_cd, v.direct_store, v.resident_a, v.resident_b,
                              v.resident_sf, v.dual_aiv_dequant, v.num_blocks);
    }
};

}  // namespace std
