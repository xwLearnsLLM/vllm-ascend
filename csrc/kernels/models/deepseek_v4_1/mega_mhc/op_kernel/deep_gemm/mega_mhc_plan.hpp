#pragma once
// Host side of the mega_mhc kernel: the core geometries that the kernel source supports, the geometry
// to use for a token count, and the block sizes that go with it. The launcher passes the chosen
// geometry to the kernel as its first two template arguments (core count, lanes per split).

#include <deep_gemm/layout/mega_mhc.hpp>
#include <algorithm>

namespace deep_gemm::layout::mega_mhc {

// Core counts that the kernel source can be built for
constexpr uint32_t kSupportedAicCores[]{28, 32, 36};

// Callers that choose between implementations ask this before calling the operator
constexpr bool is_supported_core_count(uint32_t num_ai_cores)
{
    for (const auto cores : kSupportedAicCores) {
        if (cores == num_ai_cores) {
            return true;
        }
    }
    return false;
}

// On 28 cores, use 14 splits of two lanes through 96 tokens and four splits of
// seven lanes for 129..224 tokens. The latter covers up to seven M32 blocks in one wave.
// Other batches use seven splits of four lanes. On 36 cores use four groups of nine.
//
// With a hidden size, 32 cores use a second rule: when the number of H tiles is not a multiple of
// eight, four splits of eight lanes give every split the same number of tiles. The lanes of a split
// share its token blocks of 32 rows, so the split takes one step per token block and H tile of a
// lane. Eight lanes are used when that makes the main loop at least 7% shorter, from 768 to 2304
// tokens: measured on Ascend 950DT, the gain shows in that range only.
constexpr CoreGeometry get_geometry(uint32_t num_ai_cores, uint32_t shape_m, uint32_t shape_h = 0)
{
    if (num_ai_cores == 28 or num_ai_cores == 32) {
        if (shape_m <= 96) {
            return CoreGeometry{num_ai_cores, 2};
        }
        if (num_ai_cores == 28 and shape_m > 128 and shape_m <= 224) {
            return CoreGeometry{28, 7};
        }
        if (num_ai_cores == 32 and shape_h != 0 and shape_m >= 768 and shape_m <= 2304) {
            const uint32_t tiles = shape_h / 128;
            const uint32_t blocks = (shape_m + 31) / 32;
            const uint32_t steps_eight_lanes = ((blocks + 7) / 8) * (tiles / 4);
            const uint32_t steps_four_lanes = ((blocks + 3) / 4) * ((tiles + 7) / 8);
            if (tiles % 8 != 0 and steps_eight_lanes * 100 <= steps_four_lanes * 93) {
                return CoreGeometry{32, 8};
            }
        }
        return CoreGeometry{num_ai_cores, 4};
    }
    return num_ai_cores == 36 ? CoreGeometry{36, 9} : CoreGeometry{num_ai_cores, 4};
}

// Rows per task in the Norm/Quant and Mix epilogue. A chunk that cannot hold a 16-row wave takes 8-row tasks
constexpr uint32_t get_epilogue_block_m(uint32_t shape_m, const CoreGeometry& geometry)
{
    const bool wave_of_16 = geometry.epilogue_wave_tokens() == geometry.num_aivs() * kMaxEpilogueBlockM;
    return shape_m <= 96 or not wave_of_16 ? 8 : kMaxEpilogueBlockM;
}

// The largest multiple of 256 that divides the hidden size and is not larger than the limit; when
// there is none, the smallest multiple of 256 that divides it. The vector code of Norm/Quant needs
// such a width, and the hidden size has to be a multiple of it.
constexpr uint32_t fit_norm_block_h(uint32_t shape_h, uint32_t limit)
{
    for (uint32_t width = limit / 256 * 256; width >= 256; width -= 256) {
        if (shape_h % width == 0) {
            return width;
        }
    }
    for (uint32_t width = 256; width < shape_h; width += 256) {
        if (shape_h % width == 0) {
            return width;
        }
    }
    return shape_h;
}

// Use H1024 when Norm/Quant and Mix fit on separate AIVs
constexpr uint32_t get_norm_block_h(uint32_t shape_m, uint32_t shape_h, uint32_t epilogue_block_m,
                                    const CoreGeometry& geometry)
{
    const uint32_t num_mix_tasks = (shape_m + epilogue_block_m - 1) / epilogue_block_m;
    const uint32_t narrow = fit_norm_block_h(shape_h, 1024);
    const uint32_t num_norm_tasks = num_mix_tasks * (shape_h / narrow);
    if (num_norm_tasks + num_mix_tasks <= geometry.num_aivs()) {
        return narrow;
    }
    return shape_h <= 8192 ? fit_norm_block_h(shape_h, shape_h / 4)
                           : (shape_h % 2048 == 0 ? 2048 : fit_norm_block_h(shape_h, 1024));
}

// Keep M32 when Norm/Quant needs more than one AIV wave. Otherwise use M16 when it balances the work
// of the busiest AIC, and always with two lanes per split, where the square-sum layout allows it
constexpr uint32_t get_main_block_m(uint32_t shape_m, uint32_t shape_h, uint32_t epilogue_block_m,
                                    uint32_t norm_block_h, const CoreGeometry& geometry)
{
    const uint32_t num_epilogue_tasks =
        ((shape_m + epilogue_block_m - 1) / epilogue_block_m) * (shape_h / norm_block_h);
    if (num_epilogue_tasks > geometry.num_aivs()) {
        return BLOCK_M;
    }
    if (geometry.cores_per_split() == 2) {
        return BLOCK_M / 2;
    }
    // Count valid rows on the busiest AIC, including the partial final block
    const auto max_rows_per_aic = [&](uint32_t block_m) {
        const uint32_t rows_per_chunk = geometry.cores_per_split() * block_m;
        return shape_m / rows_per_chunk * block_m + std::min(shape_m % rows_per_chunk, block_m);
    };
    return max_rows_per_aic(BLOCK_M) - max_rows_per_aic(BLOCK_M / 2) >= BLOCK_M / 2 ? BLOCK_M / 2 : BLOCK_M;
}

// Keep one coefficient block per resident M block on the busiest AIC
constexpr uint32_t get_num_l1_coeff_stages(uint32_t shape_m, uint32_t block_m, const CoreGeometry& geometry)
{
    const uint32_t rows_per_lane = geometry.cores_per_split() * block_m;
    return (std::min(shape_m, geometry.tokens_per_chunk()) + rows_per_lane - 1) / rows_per_lane;
}

// Assign Mix from the last AIV when its M blocks and the Norm/Quant H tiles fit on separate cores
constexpr bool get_mix_on_tail_aivs(uint32_t shape_m, uint32_t shape_h, uint32_t epilogue_block_m,
                                    uint32_t norm_block_h, const CoreGeometry& geometry)
{
    const uint32_t tasks_per_m_block = 1 + shape_h / norm_block_h;
    return shape_m <= epilogue_block_m * (geometry.num_aivs() / tasks_per_m_block);
}

// The new residual of this many final chunks stays in the L2 cache when the kernel writes it, and is
// written back to main memory after the kernel. Up to about 120 MiB of it (3072 tokens with a hidden
// size of 5120) the whole stream is kept, which makes the kernel 7% to 30% faster than writing straight
// to main memory. Beyond that, keeping everything is slower than the previous behaviour, and only the
// final two chunks are kept, which is still about 5% faster.
constexpr uint32_t get_keep_last_chunks(uint32_t shape_m, uint32_t shape_h)
{
    constexpr uint64_t kKeepAllBytes = 120ull * 1024 * 1024;
    const uint64_t new_residual_bytes = uint64_t(shape_m) * kNumRoutes * shape_h * sizeof(uint16_t);
    return new_residual_bytes <= kKeepAllBytes ? 64 : 2;
}

// The L2 cache mode of the residual loads. Two modes were measured and rejected, because the official
// test of DeepGEMM-Ascend fails with them (the outputs of repeated calls are no longer identical):
// NOTALLOC_DROP also destroyed the content of the buffer it had just read in a direct check,
// NOTALLOC_CLEAN did not show that in the check but failed the test as well.
//
// A load with NOTALLOC_KEEP stays slow even when the data is in the cache: one load of the residual of
// a step takes about three quarters of a microsecond against a third for a load with a normal
// allocation that hits the cache. Reading with a normal allocation is faster while the new residual
// that the previous call kept in the cache is at most 40 MiB, which is the case up to 1024 tokens for
// a hidden size of 5120, and much slower beyond that. So it is used up to that size and NOTALLOC_KEEP
// above it.
constexpr uint32_t get_residual_l2_mode(uint32_t shape_m, uint32_t shape_h)
{
    constexpr uint64_t kNormalAllocationBytes = 40ull * 1024 * 1024;
    const uint64_t new_residual_bytes = uint64_t(shape_m) * kNumRoutes * shape_h * sizeof(uint16_t);
    return new_residual_bytes <= kNormalAllocationBytes ? 0 : 4;
}

// The L2 cache mode of the x loads. In a model, x is produced by the operator that runs before this
// one, so it is still in the L2 cache when the kernel starts, where a load with a normal allocation
// reads it while a load with NOTALLOC_KEEP stays slow (see the residual loads above). Measured on the
// compiled operator, with another kernel writing x before every call and the new residual of a call
// being the residual of the next: up to 384 tokens the normal allocation makes the kernel faster, by
// 15% at 64 tokens, 12% at 128 tokens and 1.5% to 7% from 192 to 384 tokens for a hidden size of
// 5120, and it does not make it slower at 16 and 32 tokens. From 448 tokens on it makes no
// difference. So it is used up to 384 tokens and NOTALLOC_KEEP above that.
constexpr uint32_t get_x_l2_mode(uint32_t shape_m)
{
    constexpr uint32_t kNormalAllocationTokens = 384;
    return shape_m <= kNormalAllocationTokens ? 0 : 4;
}

}  // namespace deep_gemm::layout::mega_mhc
