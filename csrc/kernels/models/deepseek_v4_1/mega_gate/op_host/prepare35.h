#pragma once
#include "rank_width.h"
#include <deep_gemm/layout/mega_gate.hpp>

template <class OptionalShape>
static bool Prepare35(platform_ascendc::PlatformAscendC& platform, Plan& p, uint64_t& bytes, uint32_t m, uint32_t n,
                      uint32_t k, uint32_t t, uint32_t shared, float scale, int64_t rank, uint32_t duplicates,
                      bool deterministic, OptionalShape opt)
{
    using namespace OriginalRank;
    namespace layout = deep_gemm::mega_gate::layout;
    p.m = m;
    if (!m) return true;
    const uint32_t cores = platform.GetCoreNumAic();
    if (!cores || platform.GetCoreNumAiv() != cores * 2) return false;
    const bool simple = !(opt(2) || opt(4) || opt(6) || opt(10));
    const uint32_t fixed = deterministic ? get_num_packed_rows(8, t + shared, simple) : 0;
    // Cache pure tiling decisions only. Each thread may switch devices or routing modes.
    using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t, uint32_t>;
    const Key key{m, n, k, t, shared, simple, fixed, cores};
    static thread_local Key previous{};
    static thread_local std::pair<GemmConfig, uint32_t> selection{};
    if (previous != key) {
        selection = get_mega_gate_config(m, n, k, t, shared, simple, fixed, cores);
        previous = key;
    }
    const auto& c = selection.first;
    if (!c.block_n || !c.block_m || !c.mad_n) return false;
    const uint32_t splits = selection.second;
    const uint32_t tasks = ceil_div(n, c.block_n) * splits;
    const uint32_t wave = std::min(m, ceil_div(cores, tasks) * c.block_m);
    const uint32_t rows = fixed ? fixed : std::min(64u / splits, ceil_div(wave, 2 * cores));
    const uint32_t wide = c.block_n <= 192 ? c.block_n : (c.block_n % 192 == 0 ? 192 : c.mad_n);
    p.n = n;
    p.k = k;
    p.cores = cores;
    p.rows = rows;
    p.t = t;
    p.shared = shared;
    p.rank = rank;
    p.scale = scale;
    p.mapWidth = duplicates;
    p.blockM = c.block_m;
    p.blockN = c.block_n;
    p.blockK = c.block_k;
    p.madM = c.mad_m;
    p.madN = c.block_n % wide == 0 && uint64_t(c.num_l0_stages) * wide * c.mad_k * 2 <= L0BSizeBytes ? wide : c.mad_n;
    p.madK = c.mad_k;
    p.l1Stages = c.num_l1_stages;
    p.l0Stages = c.num_l0_stages;
    p.bypassA = c.l2_ctrl_a == OriginalRank::asc_load_l2_cache_mode::NOTALLOC_KEEP;
    p.bypassB = c.l2_ctrl_b == OriginalRank::asc_load_l2_cache_mode::NOTALLOC_KEEP;
    p.splits = splits;
    p.pipeline = uint64_t(ceil_div(m, c.block_m)) * tasks > cores;
    auto ub = [&](uint32_t cached) {
        return layout::UBLayout{n,
                                shared,
                                rows,
                                splits,
                                cached,
                                bool(opt(4)),
                                bool(opt(2)),
                                bool(opt(6)),
                                bool(opt(7)),
                                bool(opt(9)),
                                bool(opt(10)),
                                256,
                                t};
    };
    p.cached = !(opt(10) && opt(6) && opt(4) && rows > 2) && ub(duplicates).num_bytes <= UBSizeBytes ? duplicates : 0;
    if (!rows || ub(p.cached).num_bytes > UBSizeBytes) return false;
    bytes = platform.GetLibApiWorkSpaceSize() + uint64_t(m) * splits * ub(p.cached).stride * sizeof(float);
    return true;
}
