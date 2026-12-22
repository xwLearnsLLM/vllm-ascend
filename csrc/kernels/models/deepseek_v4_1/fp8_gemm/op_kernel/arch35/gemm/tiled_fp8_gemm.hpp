// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Adapted from DeepGEMM-Ascend deep_gemm/include/deep_gemm/fp8_gemm.hpp.

#pragma once

#include <gemm/fp8_tiling.hpp>
#include <gemm/scheduler.hpp>

namespace flashinfer::deepseek::tiled {

template <typename Out>
__aicore__ inline void drain(const Fp8TilingData& t, const gm_ptr<Out>& d, uint32_t m_idx, uint32_t n_idx,
                             uint32_t actual_m, uint32_t actual_n, uint32_t& s_epi)
{
    const ub_ptr<Out> ub(t.mad_m, t.mad_n);
    const uint32_t aiv_id = asc_get_sub_block_id();
    const auto store_d = static_cast<asc_store_l2_cache_mode>(t.store_d);
    for (uint32_t m = 0; m < actual_m; m += t.mad_m) {
        for (uint32_t n = 0; n < actual_n; n += t.mad_n, s_epi = s_epi == 2 * t.epilogue_stages - 1 ? 0 : s_epi + 1) {
            if (aiv_id != s_epi % 2) continue;
            const auto stage = s_epi / 2;
            const auto event = static_cast<event_t>(stage % kNumPipeEvents);
            const uint32_t rows = min(actual_m - m, t.mad_m);
            const uint32_t cols = min(actual_n - n, t.mad_n);
            wait_intra_block(PIPE_V, aiv_id, stage);
            const ub_ptr<Out> output(t.mad_m, t.mad_n, ub[stage].addr);
            asc_sync_notify(PIPE_V, PIPE_MTE3, event);
            asc_sync_wait(PIPE_V, PIPE_MTE3, event);
            copy_ub_to_gm(d.index(m_idx + m, n_idx + n).ptr(), output, rows, cols, d.stride_outer * sizeof(Out),
                          store_d);
            set_intra_block(PIPE_MTE3, aiv_id, stage);
        }
    }
}

// The data and scale pipelines use independent event rings.
// The host selects the tile geometry for each launch.
template <uint32_t N, uint32_t K, bool direct, typename Out, Major major_a, Major major_b, typename Ab>
__aicore__ inline void compute(const Fp8TilingData& t)
{
    asc_init();
    constexpr auto frac_k = get_frac_k<Ab>();
    // The pointers use logical indices. For FP4, gm_ptr divides the packed
    // axis by two and interprets the outer strides as packed byte counts.
    const gm_ptr<Ab, major_a> gm_a(t.stride_a, t.a);
    const gm_ptr<Ab, major_b> gm_b(t.stride_b, t.b);
    const gm_ptr<Out> gm_d(t.stride_d, t.d);
    const gm_ptr<int16_t, Major::MN> gm_sfa(t.m, t.sfa);
    const gm_ptr<int16_t, Major::MN> gm_sfb(N, t.sfb);
    const auto load_a = static_cast<asc_load_l2_cache_mode>(t.load_a);
    const auto load_b = static_cast<asc_load_l2_cache_mode>(t.load_b);
    const auto store_d = static_cast<asc_store_l2_cache_mode>(t.store_d);
    const auto m_blocks = ceil_div(t.m, t.block_m);
    const auto n_blocks = ceil_div(N, t.block_n);
    const auto num_k_blocks = ceil_div(K, t.block_k);
    const auto sf_per_k_block = t.block_k / MX_SF_DIVISOR;
    const auto sf_per_chunk = sf_per_k_block * t.sf_k_blocks;
    const auto num_cd_stages = (t.block_m / t.mad_m) * (t.block_n / t.mad_n);
    const l1_ptr<Ab, major_a> l1a(t.block_m, t.block_k);
    const l1_ptr<Ab, major_b> l1b(t.block_n, t.block_k, l1a.offset(t.l1_stages));
    const l1_ptr<int16_t> l1_sfa(t.block_m, sf_per_chunk, l1b.offset(t.l1_stages));
    const l1_ptr<int16_t> l1_sfb(t.block_n, sf_per_chunk, l1_sfa.offset(t.sf_stages));
    const l0a_ptr<Ab> l0a(t.mad_m, t.mad_k);
    const l0b_ptr<Ab> l0b(t.mad_n, t.mad_k);
    const l0c_ptr<float> l0c(t.mad_m, t.mad_n);
    const ub_ptr<Out> ub(t.mad_m, t.mad_n);
    uint32_t m_block_idx, n_block_idx;

    if ASCEND_IS_AIC {
        if constexpr (direct && std::is_same_v<Out, float>) {
            if (t.accumulate) asc_set_atomic_add_float();
        }
        asc_set_mmad_direction_n();

        for (uint32_t stage = 0; stage < t.l0_stages; ++stage)
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
        for (uint32_t stage = 0; stage < t.l1_stages + t.sf_stages; ++stage)
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(stage));

        uint32_t l1_event_idx = 0;
        uint32_t l1_sf_event_idx = 0;
        uint32_t l1a_base_stage_idx = 0, l1a_stage_idx = 0;
        uint32_t l1b_base_stage_idx = 0, l1b_stage_idx = 0;
        uint32_t l1_sfa_base_stage_idx = 0, l1_sfa_stage_idx = 0;
        uint32_t l1_sfb_base_stage_idx = 0, l1_sfb_stage_idx = 0;
        uint32_t epi_base_idx = 0;
        uintptr_t last_a = 0, last_b = 0, last_sfa = 0, last_sfb = 0;

        const bool can_reuse_a = t.m <= t.block_m && ceil_div(N, t.block_n) > t.num_cores;
        const bool can_reuse_b = N <= t.block_n && ceil_div(t.m, t.block_m) > t.num_cores;

        for (uint32_t idx = block_idx; idx < m_blocks * n_blocks; idx += t.num_cores) {
            swizzled_block(idx, m_blocks, n_blocks, 4, true, true, m_block_idx, n_block_idx);
            const uint32_t m_idx = m_block_idx * t.block_m;
            const uint32_t n_idx = n_block_idx * t.block_n;
            const auto a = gm_a.index(m_idx, 0);
            const auto b = gm_b.index(n_idx, 0);
            const auto sfa = gm_sfa.index(m_idx, 0);
            const auto sfb = gm_sfb.index(n_idx, 0);
            const bool can_reuse = num_k_blocks <= t.l1_stages;
            const bool can_reuse_sf = can_reuse && num_k_blocks <= t.sf_k_blocks;
            const bool reuse_a = can_reuse_a && can_reuse && a.addr == last_a;
            const bool reuse_b = can_reuse_b && can_reuse && b.addr == last_b;
            const bool reuse_sfa = can_reuse_a && can_reuse_sf && sfa.addr == last_sfa;
            const bool reuse_sfb = can_reuse_b && can_reuse_sf && sfb.addr == last_sfb;
            // Rewind reused operands; new loads follow the previous task's last read.
            l1a_stage_idx = l1a_base_stage_idx = reuse_a ? l1a_base_stage_idx : l1a_stage_idx;
            l1b_stage_idx = l1b_base_stage_idx = reuse_b ? l1b_base_stage_idx : l1b_stage_idx;
            l1_sfa_stage_idx = l1_sfa_base_stage_idx = reuse_sfa ? l1_sfa_base_stage_idx : l1_sfa_stage_idx;
            l1_sfb_stage_idx = l1_sfb_base_stage_idx = reuse_sfb ? l1_sfb_base_stage_idx : l1_sfb_stage_idx;

            const uint32_t actual_m = min(t.m - m_idx, t.block_m);
            const uint32_t actual_n = min(N - n_idx, t.block_n);
            uint32_t epi_stage_idx = epi_base_idx;

            for (uint32_t k_block_idx = 0, k_within_chunk = 0; k_block_idx < num_k_blocks; k_block_idx++) {
                const uint32_t k_idx = k_block_idx * t.block_k;
                const uint32_t actual_k = k_block_idx < K / t.block_k ? t.block_k : K % t.block_k;
                const uint32_t k64 = aligned(actual_k, MX_SF_DIVISOR);
                const uint32_t kc0 = aligned(actual_k, frac_k);

                // Data load: GM → L1 (helper picks ND vs DN path from the tile's compile-time layout)
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(l1_event_idx));
                if (!reuse_a) copy_gm_to_l1(l1a[l1a_stage_idx], a.index(0, k_idx), actual_m, actual_k, load_a);
                if (!reuse_b) copy_gm_to_l1(l1b[l1b_stage_idx], b.index(0, k_idx), actual_n, actual_k, load_b);
                const bool fill_a = (major_a == Major::K ? kc0 : actual_k) < k64;
                const bool fill_b = (major_b == Major::K ? kc0 : actual_k) < k64;
                if (fill_a && !reuse_a) fill_tail_block(l1a[l1a_stage_idx], actual_k);
                if (fill_b && !reuse_b) fill_tail_block(l1b[l1b_stage_idx], actual_k);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(l1_event_idx));

                if (k_within_chunk == 0) {
                    uint32_t chunk_k_blocks = min(num_k_blocks - k_block_idx, t.sf_k_blocks);
                    uint32_t chunk_k_end = min(k_idx + chunk_k_blocks * t.block_k, K);
                    uint32_t chunk_sf_pairs = ceil_div(chunk_k_end - k_idx, MX_SF_DIVISOR);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(t.l1_stages + l1_sf_event_idx));
                    if (!reuse_sfa)
                        copy_gm_to_l1_mx(l1_sfa[l1_sfa_stage_idx], sfa.index(0, k_block_idx * sf_per_k_block), actual_m,
                                         chunk_sf_pairs, load_a);
                    if (!reuse_sfb)
                        copy_gm_to_l1_mx(l1_sfb[l1_sfb_stage_idx], sfb.index(0, k_block_idx * sf_per_k_block), actual_n,
                                         chunk_sf_pairs, load_b);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(t.l1_stages + l1_sf_event_idx));
                }

                // Wait AB; SF is waited at its first L0 copy.
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(l1_event_idx));

                epi_stage_idx = epi_base_idx;
                for (uint32_t m_mad_idx = 0, s_cd = 0; m_mad_idx < actual_m; m_mad_idx += t.mad_m) {
                    for (uint32_t n_mad_idx = 0; n_mad_idx < actual_n;
                         n_mad_idx += t.mad_n, s_cd = s_cd == num_cd_stages - 1 ? 0 : s_cd + 1) {
                        const auto eff_mad_m = min(actual_m - m_mad_idx, t.mad_m);
                        const auto eff_mad_n = min(actual_n - n_mad_idx, t.mad_n);
                        // copy_l1_to_l0x transpose requires the m/n to aligned with frac_k
                        const auto mad_m = major_a == Major::MN ? aligned(eff_mad_m, frac_k) : eff_mad_m;
                        const auto mad_n = aligned(eff_mad_n, major_b == Major::MN ? frac_k : get_frac_k<Out>());
                        auto l0c_tile = l0c[s_cd].as_mad_aligned(mad_m, mad_n);

                        if (k_block_idx == 0 && !direct)
                            wait_intra_block(PIPE_FIX, epi_stage_idx % 2, epi_stage_idx / 2);

                        for (uint32_t k_mad_idx = 0, s_l0_ab = 0; k_mad_idx < k64;
                             k_mad_idx += t.mad_k, s_l0_ab = s_l0_ab == t.l0_stages - 1 ? 0 : s_l0_ab + 1) {
                            const auto is_first = k_block_idx == 0 && k_mad_idx == 0;
                            const auto is_last = k_block_idx == num_k_blocks - 1 && k_mad_idx + t.mad_k >= k64;
                            const auto eff_mad_k = min(t.mad_k, k64 - k_mad_idx);
                            const auto sf_y =
                                static_cast<uint16_t>(k_within_chunk * sf_per_k_block + k_mad_idx / MX_SF_DIVISOR);
                            auto l0a_tile = l0a[s_l0_ab].as_mad_aligned(mad_m, eff_mad_k);
                            auto l0b_tile = l0b[s_l0_ab].as_mad_aligned(mad_n, eff_mad_k);

                            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_l0_ab));
                            if (t.block_n == t.mad_n || t.block_k > t.mad_k * t.l0_stages || n_mad_idx == 0)
                                copy_l1_to_l0a(l0a_tile, l1a[l1a_stage_idx], m_mad_idx, k_mad_idx);
                            if (t.block_m == t.mad_m || t.block_n != t.mad_n || t.block_k > t.mad_k * t.l0_stages ||
                                m_mad_idx == 0)
                                copy_l1_to_l0b(l0b_tile, l1b[l1b_stage_idx], n_mad_idx, k_mad_idx);
                            // AB can enter L0 while the first SF request is still in flight.
                            if (k_within_chunk == 0 && m_mad_idx == 0 && n_mad_idx == 0 && k_mad_idx == 0)
                                asc_sync_wait(PIPE_MTE2, PIPE_MTE1,
                                              static_cast<event_t>(t.l1_stages + l1_sf_event_idx));
                            if (t.block_n == t.mad_n || t.block_k > t.mad_k * t.l0_stages || n_mad_idx == 0)
                                copy_l1_to_l0a_mx(l0a_tile, l1_sfa[l1_sfa_stage_idx], m_mad_idx, sf_y, eff_mad_k);
                            if (t.block_m == t.mad_m || t.block_n != t.mad_n || t.block_k > t.mad_k * t.l0_stages ||
                                m_mad_idx == 0)
                                copy_l1_to_l0b_mx(l0b_tile, l1_sfb[l1_sfb_stage_idx], n_mad_idx, sf_y, eff_mad_k);
                            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0_ab));

                            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0_ab));
                            mad(l0c_tile, l0a_tile, l0b_tile, mad_m, mad_n, eff_mad_k,
                                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                                is_first);
                            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_l0_ab));
                        }

                        if (k_block_idx == num_k_blocks - 1) {
                            if constexpr (direct) {
                                const auto& d = gm_d;
                                copy_l0c_to_gm(d.index(m_idx + m_mad_idx, n_idx + n_mad_idx).ptr(), l0c_tile, mad_m,
                                               mad_n, d.stride_outer, store_d);
                            } else {
                                const auto stage = epi_stage_idx / 2;
                                const auto aiv = epi_stage_idx % 2;
                                copy_l0c_to_ub(ub[stage], l0c_tile, mad_m, mad_n, asc_dual_dst_mode::DUAL_DST_DISABLE,
                                               aiv);
                                set_intra_block(PIPE_FIX, aiv, stage);
                            }
                        }
                        epi_stage_idx = epi_stage_idx == 2 * t.epilogue_stages - 1 ? 0 : epi_stage_idx + 1;
                    }
                }

                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(l1_event_idx));
                l1_event_idx = l1_event_idx == t.l1_stages - 1 ? 0 : l1_event_idx + 1;
                l1a_stage_idx = !can_reuse_a ? l1_event_idx : l1a_stage_idx == t.l1_stages - 1 ? 0 : l1a_stage_idx + 1;
                l1b_stage_idx = !can_reuse_b ? l1_event_idx : l1b_stage_idx == t.l1_stages - 1 ? 0 : l1b_stage_idx + 1;

                k_within_chunk++;
                if (k_within_chunk >= t.sf_k_blocks || k_block_idx == num_k_blocks - 1) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(t.l1_stages + l1_sf_event_idx));
                    l1_sf_event_idx = l1_sf_event_idx == t.sf_stages - 1 ? 0 : l1_sf_event_idx + 1;
                    l1_sfa_stage_idx = !can_reuse_a                          ? l1_sf_event_idx
                                       : l1_sfa_stage_idx == t.sf_stages - 1 ? 0
                                                                             : l1_sfa_stage_idx + 1;
                    l1_sfb_stage_idx = !can_reuse_b                          ? l1_sf_event_idx
                                       : l1_sfb_stage_idx == t.sf_stages - 1 ? 0
                                                                             : l1_sfb_stage_idx + 1;
                    k_within_chunk = 0;
                }
            }
            epi_base_idx = epi_stage_idx;
            last_a = a.addr;
            last_b = b.addr;
            last_sfa = sfa.addr;
            last_sfb = sfb.addr;
        }
    } else if constexpr (!direct) {
        const auto aiv = asc_get_sub_block_id();
        for (uint32_t stage = 0; stage < t.epilogue_stages; ++stage) set_intra_block(PIPE_V, aiv, stage);
        if (t.accumulate) {
            if constexpr (std::is_same_v<Out, bfloat16_t>)
                asc_set_atomic_add_bfloat();
            else
                asc_set_atomic_add_float();
        }
        uint32_t s_epi = 0;
        for (uint32_t idx = block_idx; idx < m_blocks * n_blocks; idx += t.num_cores) {
            swizzled_block(idx, m_blocks, n_blocks, 4, true, true, m_block_idx, n_block_idx);
            const uint32_t m_idx = m_block_idx * t.block_m;
            const uint32_t n_idx = n_block_idx * t.block_n;
            drain(t, gm_d, m_idx, n_idx, min(t.m - m_idx, t.block_m), min(N - n_idx, t.block_n), s_epi);
        }
    }
}

template <uint32_t N, uint32_t K, bool direct, typename Out = bfloat16_t, typename Ab = float8_e4m3_t>
__aicore__ inline void run_model(const Fp8TilingData& t)
{
    compute<N, K, direct, Out, Major::K, Major::K, Ab>(t);
}

}  // namespace flashinfer::deepseek::tiled
