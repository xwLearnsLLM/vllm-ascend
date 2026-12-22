#pragma once

#include <cstdint>

namespace flashinfer::deepseek {

struct Fp8TilingData {
    uintptr_t a, b, d, sfa, sfb, bias, sfd;
    uint64_t stride_a, stride_b, stride_d, stride_sfd;
    uint32_t m, n, k;
    uint32_t block_m, block_n, block_k;
    uint32_t mad_m, mad_n, mad_k;
    uint32_t l1_stages, l0_stages, sf_stages, sf_k_blocks, epilogue_stages;
    uint32_t load_a, load_b, store_d;
    uint32_t major_a, major_b, accumulate, fp32, num_cores;
    float alpha;
};

static_assert(sizeof(Fp8TilingData) == 184);

}  // namespace flashinfer::deepseek
