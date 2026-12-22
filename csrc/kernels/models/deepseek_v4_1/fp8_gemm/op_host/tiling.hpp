#pragma once

#include <gemm/fp8_tiling.hpp>

#include "../../gemm_common/op_host/one_wave_tiling.hpp"
#include "jit_kernels/heuristics.hpp"

namespace flashinfer::deepseek {

inline bool prepare_model_fp8(Fp8TilingData& data, uint32_t m, uint32_t cores, DType input = DType::FP8)
{
    constexpr uint32_t k = 5120, n = 1792;
    if (!m || (cores != 28 && cores != 32 && cores != 36))
        throw std::invalid_argument("unsupported DSV4.1 MXFP8 GEMM shape or Cube count");
    const uint32_t width = input == DType::PackedFP4 ? k / 2 : k;
    const GemmDesc desc{
        data.d,   input,
        input,    m,
        n,        k,
        cores,    DType::BF16,
        Major::K, Major::K,
        false,    Epilogue::Identity,
        "nk",     GemmType::Normal,
        nullptr,  0,
        m,        k,
        0,        0,
        0,        width,
        width,    n,
    };
    auto config = select_gemm_config(desc);
    const uint64_t tasks = uint64_t(ceil_div(m, config.block_m)) * ceil_div(n, config.block_n);
    if (tasks > UINT32_MAX - cores) throw std::invalid_argument("DSV4.1 MXFP8 GEMM tile count exceeds uint32");

    constexpr uint32_t min_cores = 28;
    constexpr uint32_t core_step = 4;
    const auto dtype = get_gemm_dtype(desc);
    const uint32_t max_block = input == DType::PackedFP4 ? 256 : 512;
    if (const auto aligned_tiles = select_aligned_tiles_in_one_wave(
            desc, config, max_block, sizeof(uint16_t),
            [&](uint32_t bm, uint32_t bn, uint32_t bk) {
                auto candidate = make_gemm_candidate(desc, dtype, bm, bn, bk);
                if (candidate) {
                    candidate->l2_ctrl_store_cd = config.l2_ctrl_store_cd;
                    *candidate = prefer_native_full_mad(desc, dtype, refine_gemm_pipeline(desc, dtype, *candidate));
                }
                return candidate;
            },
            [&](const GemmConfig& candidate) { return get_gemm_k_cost(desc, dtype, candidate); })) {
        config = *aligned_tiles;
    } else if (cores > min_cores && config.direct_store && tasks <= cores && config.block_m == config.mad_m &&
               config.block_n == config.mad_n) {
        // Fewer M stripes can avoid rereading B for full-MAD direct tiles.
        auto compact_desc = desc;
        compact_desc.num_cores = cores - core_step;
        const auto compact = select_gemm_config(compact_desc);
        const uint32_t m_tiles = ceil_div(m, config.block_m);
        const uint32_t compact_m_tiles = ceil_div(m, compact.block_m);
        const uint64_t compact_tasks = uint64_t(compact_m_tiles) * ceil_div(n, compact.block_n);
        const bool packs_full_tiles = compact.block_m == config.block_m && m % compact.block_m == 0 &&
                                      n % compact.block_n == 0 && compact.mad_k >= config.mad_k;
        if (compact.direct_store && compact.block_m == compact.mad_m && compact.block_n == compact.mad_n &&
            compact_tasks <= compact_desc.num_cores && compact_tasks < tasks &&
            (compact_m_tiles < m_tiles || packs_full_tiles))
            config = compact;
    }

    // Use a sector-wide N stripe if it keeps the same wave count and L1
    // pipeline depth while increasing MAD_N without fragmenting MAD_M.
    const uint32_t sector_rows = kL2SectorBytes / sizeof(uint16_t);
    if (input == DType::FP8 && !config.direct_store && tasks > cores && config.block_n % sector_rows) {
        const uint32_t block_n = align(config.block_n, sector_rows);
        if (block_n <= n && n % block_n == 0) {
            const uint32_t n_tiles = n / block_n;
            const uint32_t m_tiles = tasks / n_tiles;
            if (m_tiles > ceil_div(m, config.block_m)) {
                const uint32_t block_m = align(ceil_div(m, m_tiles), FRAC_MN);
                auto candidate = make_gemm_candidate(desc, dtype, block_m, block_n, config.block_k);
                if (candidate && candidate->mad_m == block_m && candidate->mad_n > config.mad_n &&
                    candidate->num_l1_stages >= config.num_l1_stages &&
                    uint64_t(ceil_div(m, block_m)) * n_tiles == tasks) {
                    candidate->l2_ctrl_store_cd = config.l2_ctrl_store_cd;
                    config = *candidate;
                }
            }
        }
    }
    if (!config.mad_n || config.mad_n > 512 || config.mad_n % 16 ||
        config.num_l1_stages + config.num_l1_sf_stages > kNumPipeEvents)
        throw std::invalid_argument("unsupported DSV4.1 MXFP8 GEMM tile or pipeline");
    data.m = m;
    data.stride_a = data.stride_b = width;
    data.stride_d = n;
    data.block_m = config.block_m;
    data.block_n = config.block_n;
    data.block_k = config.block_k;
    data.mad_m = config.mad_m;
    data.mad_n = config.mad_n;
    data.mad_k = config.mad_k;
    data.l1_stages = config.num_l1_stages;
    data.l0_stages = config.num_l0_stages;
    data.sf_stages = config.num_l1_sf_stages;
    data.sf_k_blocks = config.sf_k_blocks;
    data.epilogue_stages = config.num_epilogue_stages;
    data.load_a = static_cast<uint32_t>(config.l2_ctrl_a);
    data.load_b = static_cast<uint32_t>(config.l2_ctrl_b);
    data.store_d = static_cast<uint32_t>(config.l2_ctrl_store_cd);
    data.num_cores =
        config.direct_store
            ? std::min<uint64_t>(config.num_blocks, uint64_t(ceil_div(m, config.block_m)) * ceil_div(n, config.block_n))
            : config.num_blocks;
    return config.direct_store;
}

}  // namespace flashinfer::deepseek
