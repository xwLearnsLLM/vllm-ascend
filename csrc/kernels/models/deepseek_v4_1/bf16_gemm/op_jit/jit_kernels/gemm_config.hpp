// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Portions adapted from DeepGEMM-Ascend csrc/jit_kernels/gemm_config.hpp.

#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>

#include "../utils/dtype.hpp"
#include <gemm/common.hpp>
#include "epilogue_class.hpp"

namespace flashinfer::deepseek {

inline constexpr uint32_t kMemoryReferenceCubeCount = 32;

// Return dim value if name is in compiled_dims, else 0 (meaning "use runtime value").
static uint32_t get_compiled_dim(uint32_t dim, char name, const std::string& compiled_dims)
{
    for (const char& c : compiled_dims)
        if (c == name) return dim;
    return 0;
}

// Problem descriptor: what to compute (dimensions, dtypes, pointers, layouts).
// major_a/major_b are the GM major axis of each operand (Major::K / Major::MN); D is
// always N-major and SF is always MN-major.
struct GemmDesc {
    void* a_ptr;
    void* b_ptr;
    void* d_ptr;
    ScalarType a_dtype, b_dtype, d_dtype;
    void* sfa_ptr;  // FP8 only; nullptr for BF16
    void* sfb_ptr;  // FP8 only; nullptr for BF16
    uint32_t m, n, k;
    uint32_t num_cores;
    ScalarType cd_dtype;
    Major major_a, major_b;
    bool acc;  // accumulate into D (D += A@B)
    std::shared_ptr<EpilogueClass> epilogue_class;
    std::string compiled_dims;  // e.g. "nk" = compile N,K as constants; M is runtime

    // m-grouped (MoE) extension. For Normal these stay at their defaults below.
    GemmType gemm_type = GemmType::Normal;
    void* grouped_layout = nullptr;  // psum prefix-sum-of-rows, int32[num_groups];
                                     // k-grouped: cumulative end K per group
    uint32_t num_groups = 0;
    uint32_t expected_m = 0;  // m-grouped: host config hint for dynamic grouped M
    uint32_t expected_k = 0;  // k-grouped: host config hint for per-group K estimate

    // Batched GEMM: per-batch strides (in ELEMENTS) of A/B/D's leading batch axis. After a
    // .permute() the batch dim's stride is not M*K / N*K / M*N, so it is carried at runtime.
    // num_groups holds the batch count. SFA/SFB are host-normalized to a dense [B, mn, k/64]
    // layout, so their per-batch block is mn*(k/64) (no extra stride needed). 0 if unbatched.
    uint64_t stride_batch_a = 0, stride_batch_b = 0, stride_batch_d = 0;

    // Physical dim0 (non-contiguous axis) row strides, in ELEMENTS, for the kernel's
    // gm_ptr. Tight inputs make these equal to k / k / n (A/B/D), reproducing the old
    // hard-coded behavior; strided or permuted operands carry their real strides. The
    // inner axis is always contiguous.
    //   outer_stride_a: A's stride along MN (K-major) or along K (MN-major)
    //   outer_stride_b: B's stride along MN (K-major) or along K (MN-major)
    //   outer_stride_d: D's stride along M (D is always N-major)
    uint64_t outer_stride_a = 0, outer_stride_b = 0, outer_stride_d = 0;
    uint32_t memory_reference_cores = kMemoryReferenceCubeCount;

    static const char* dtype_to_kernel_type(ScalarType dtype)
    {
        switch (dtype) {
            case ScalarType::E4M3FN:
                return "float8_e4m3_t";
            case ScalarType::PackedFP4:
                return "float4_e2m1x2_t";
            default:
                return dtype_to_cd_kernel_type(dtype);
        }
    }

    static const char* dtype_to_cd_kernel_type(ScalarType dtype)
    {
        switch (dtype) {
            case ScalarType::BF16:
                return "bfloat16_t";
            case ScalarType::FP32:
                return "float";
            case ScalarType::E4M3FN:
                return "float8_e4m3_t";
            default:
                throw std::invalid_argument("Unsupported cd_dtype");
        }
    }
};

// Execution configuration: how to compute (tiling, pipeline, launch).
struct GemmConfig {
    // Tile sizes
    uint32_t block_m, block_n, block_k;
    uint32_t mad_m, mad_n, mad_k;

    // Pipeline depths
    uint32_t num_l1_stages;        // L1 data buffer stages (MTE2 <-> MTE1)
    uint32_t num_l0_stages;        // L0 AB buffer stages (MTE1 <-> Cube)
    uint32_t num_epilogue_stages;  // UB epilogue stages per AIV (AIC -> AIV)
    uint32_t num_l1_sf_stages;     // L1 SF buffer stages (0 for BF16)
    uint32_t sf_k_blocks;          // K-blocks per SF chunk (0 for BF16)

    bool direct_store = false;
    bool resident_a = false, resident_b = false, resident_sf = false;
    bool dual_aiv_dequant = false;

    // L2 cache control
    asc_load_l2_cache_mode l2_ctrl_a;
    asc_load_l2_cache_mode l2_ctrl_b;
    asc_store_l2_cache_mode l2_ctrl_store_cd;

    // Launch
    uint32_t num_blocks;
};

// Kernel launch arguments: desc + config
struct GemmArgs {
    GemmDesc desc;
    GemmConfig config;
};

}  // namespace flashinfer::deepseek
