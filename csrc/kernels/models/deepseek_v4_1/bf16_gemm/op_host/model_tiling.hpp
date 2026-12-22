#pragma once

#include <gemm/bf16_tiling.hpp>

#include "../../gemm_common/op_host/one_wave_tiling.hpp"
#include "jit_kernels/heuristics.hpp"
#include "jit_kernels/runtime_tiling.hpp"

namespace flashinfer::deepseek {

inline bool prepare_model_bf16(Bf16TilingData& data, uint32_t m, uint32_t n, uint32_t cores)
{
    constexpr uint32_t k = 5120;
    if (!m || (n != 1024 && n != 129280) || (cores != 28 && cores != 32 && cores != 36))
        throw std::invalid_argument("unsupported DSV4.1 BF16 GEMM shape or Cube count");
    const auto dtype = n == 1024 ? ScalarType::FP32 : ScalarType::BF16;
    const GemmDesc desc{
        .a_ptr = reinterpret_cast<void*>(data.a),
        .b_ptr = reinterpret_cast<void*>(data.b),
        .d_ptr = reinterpret_cast<void*>(data.d),
        .a_dtype = ScalarType::BF16,
        .b_dtype = ScalarType::BF16,
        .d_dtype = dtype,
        .sfa_ptr = nullptr,
        .sfb_ptr = nullptr,
        .m = m,
        .n = n,
        .k = k,
        .num_cores = cores,
        .cd_dtype = dtype,
        .major_a = Major::K,
        .major_b = Major::K,
        .acc = false,
        .epilogue_class = make_bf16_epilogue(0, 0, 1.0f),
        .compiled_dims = "nk",
        .expected_m = m,
        .expected_k = k,
        .outer_stride_a = k,
        .outer_stride_b = k,
        .outer_stride_d = n,
    };
    auto config = select_gemm_config(desc);
    const auto gemm_dtype = get_gemm_dtype(desc);
    // Reuse the aligned 32-Cube tile for the shortest wide projections.
    if (cores == 36 && n == 129280 && m <= 4 && !config.direct_store &&
        data.d % get_hw_desc(desc.memory_reference_cores).ub_bank_bytes == 0) {
        auto reference_desc = desc;
        reference_desc.num_cores = kMemoryReferenceCubeCount;
        auto direct = select_gemm_config(reference_desc);
        if (direct.direct_store && can_direct_store(desc, gemm_dtype, direct)) {
            direct.num_blocks = cores;
            config = direct;
        }
    }

    // Long streamed-B projections can benefit from keeping a whole N stripe in
    // L0C. Compare the full-device bandwidth estimate when fewer Cube cores are
    // available than in the calibration. Require even M stripes and no N MAD split.
    const uint64_t weight_bytes = uint64_t(n) * k * sizeof(uint16_t);
    if (cores < kMemoryReferenceCubeCount && weight_bytes > L2CacheSizeBytes && !config.direct_store &&
        ceil_div(m, config.block_m) >= 3 && config.mad_n < config.block_n) {
        auto device_desc = desc;
        device_desc.memory_reference_cores = cores;
        const auto device = select_gemm_config(device_desc);
        if (!device.direct_store && m % device.block_m == 0 && device.mad_n == device.block_n &&
            device.mad_m < device.block_m)
            config = device;
    }
    // When B streams without allocating sectors in L2, keep the output
    // cached if the current stripe's A and D fit alongside each other.
    if (weight_bytes > L2CacheSizeBytes && config.l2_ctrl_b == asc_load_l2_cache_mode::NOTALLOC_KEEP &&
        uint64_t(std::min(m, config.block_m)) * (k + n) * sizeof(uint16_t) <= L2CacheSizeBytes)
        config.l2_ctrl_store_cd = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    if (const auto aligned_tiles = select_aligned_tiles_in_one_wave(
            desc, config, 512, element_size(dtype),
            [&](uint32_t bm, uint32_t bn, uint32_t bk) {
                auto candidate = make_gemm_candidate(desc, gemm_dtype, bm, bn, bk);
                if (candidate) {
                    candidate->l2_ctrl_store_cd = config.l2_ctrl_store_cd;
                    *candidate = refine_gemm_pipeline(desc, gemm_dtype, *candidate);
                }
                return candidate;
            },
            [&](const GemmConfig& candidate) { return get_gemm_k_cost(desc, gemm_dtype, candidate); }))
        config = *aligned_tiles;

    if (uint64_t(ceil_div(m, config.block_m)) * ceil_div(n, config.block_n) > UINT32_MAX - cores)
        throw std::invalid_argument("DSV4.1 BF16 GEMM tile count exceeds uint32");
    data = make_bf16_tiling(desc, config, 0);
    return config.direct_store;
}

}  // namespace flashinfer::deepseek
