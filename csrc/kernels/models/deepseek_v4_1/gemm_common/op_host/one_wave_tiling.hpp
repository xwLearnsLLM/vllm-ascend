#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <tuple>

#include <gemm/common.hpp>

namespace flashinfer::deepseek {

template <typename Desc, typename Config, typename Fit, typename Score>
std::optional<Config> select_aligned_tiles_in_one_wave(const Desc& d, const Config& base, uint32_t max_block,
                                                       uint32_t output_bytes, Fit fit, Score score)
{
    const auto tile_count = [](uint32_t size, uint32_t block) { return size / block + (size % block != 0); };
    const uint32_t base_m_tiles = tile_count(d.m, base.block_m);
    const uint32_t base_n_tiles = tile_count(d.n, base.block_n);
    if (!base.direct_store || uint64_t(base_m_tiles) * base_n_tiles != d.num_cores || d.n % base.block_n == 0 ||
        base.block_n * output_bytes % kL2SectorBytes == 0)
        return std::nullopt;

    // Count repeated operand rows and output boundaries relative to a row
    // start. The launch ABI reports output alignment, not the base address.
    const auto unaligned_boundaries = [output_bytes](uint32_t block_n, uint32_t n_tiles) {
        const uint32_t period = kL2SectorBytes / std::gcd(kL2SectorBytes, block_n * output_bytes);
        const uint32_t boundaries = n_tiles - 1;
        return boundaries - boundaries / period;
    };
    const uint64_t base_reads = uint64_t(d.m) * base_n_tiles + uint64_t(d.n) * base_m_tiles;
    const auto base_splits = unaligned_boundaries(base.block_n, base_n_tiles);
    const auto base_mads =
        tile_count(std::min(d.m, base.block_m), base.mad_m) * tile_count(std::min(d.n, base.block_n), base.mad_n);
    const auto k_tiles = tile_count(d.k, base.block_k);
    const auto sf_loads = [tile_count, k_tiles](const Config& c) {
        return c.sf_k_blocks ? tile_count(k_tiles, c.sf_k_blocks) : 0u;
    };

    std::optional<Config> best;
    std::tuple<int64_t, uint64_t, uint32_t, uint32_t> best_rank{};
    for (uint32_t m_tiles = 1; m_tiles < d.num_cores; ++m_tiles) {
        const uint32_t block_m = d.m / m_tiles;
        if (d.m % m_tiles || block_m > max_block || block_m % FRAC_MN) continue;
        for (uint32_t n_tiles = 1; m_tiles * n_tiles < d.num_cores; ++n_tiles) {
            const uint32_t block_n = d.n / n_tiles;
            if (d.n % n_tiles || block_n > max_block || block_n % FRAC_MN) continue;
            const uint64_t reads = uint64_t(d.m) * n_tiles + uint64_t(d.n) * m_tiles;
            const auto splits = unaligned_boundaries(block_n, n_tiles);
            if (reads > base_reads || splits >= base_splits) continue;

            const auto candidate = fit(block_m, block_n, base.block_k);
            if (!candidate || !candidate->direct_store || candidate->mad_k != base.mad_k ||
                candidate->num_l1_stages < base.num_l1_stages || candidate->num_l0_stages < base.num_l0_stages ||
                candidate->num_l1_sf_stages < base.num_l1_sf_stages || sf_loads(*candidate) > sf_loads(base) ||
                candidate->resident_a != base.resident_a || candidate->resident_b != base.resident_b ||
                candidate->resident_sf != base.resident_sf ||
                (block_m / candidate->mad_m) * (block_n / candidate->mad_n) > base_mads)
                continue;

            const auto rank = std::make_tuple(score(*candidate), reads, splits, m_tiles * n_tiles);
            if (!best || rank < best_rank) {
                best = candidate;
                best_rank = rank;
            }
        }
    }
    return best;
}

}  // namespace flashinfer::deepseek
