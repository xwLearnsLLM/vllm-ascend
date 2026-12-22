#pragma once

#include <gemm/common.hpp>

namespace flashinfer::deepseek {

// Shared ABI of the offline-built Normal GEMM kernels. Shape and tile selection
// are host decisions, including the optional K residency and cache hints.
struct Bf16TilingData {
    uintptr_t a, b, d, bias;
    uint64_t stride_a, stride_b, stride_d;
    uint32_t m, n, num_cores;
    uint32_t block_m, block_n, block_k;
    uint32_t mad_m, mad_n, mad_k;
    uint32_t l1_stages, l0_stages, epilogue_stages;
    uint32_t load_a, load_b, store_d;
    uint32_t major_a, major_b, accumulate, fp32;
    uint32_t resident_a, resident_b;
    float alpha;
};

static_assert(sizeof(Bf16TilingData) == 144);

}  // namespace flashinfer::deepseek
