// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Adapted from DeepGEMM-Ascend deep_gemm/include/deep_gemm/bf16_gemm.hpp.

#pragma once

#include <gemm/bf16_tiling.hpp>
#include <gemm/scheduler.hpp>

namespace flashinfer::deepseek::tiled {

template <uint32_t N>
__aicore__ inline void bf16_tile(uint32_t idx, uint32_t m_blocks, uint32_t n_blocks, uint32_t& m_block_idx,
                                 uint32_t& n_block_idx)
{
    constexpr uint32_t group_m = 4;
    if constexpr (N == 129280) {
        // The LM head's weights exceed L2 capacity. Interleave three-row
        // tail groups so neighboring cores can reuse the same weight tile.
        constexpr uint32_t tail_rows = group_m - 1;
        const uint32_t m_tail = m_blocks % group_m;
        const uint32_t m_base = m_blocks - m_tail;
        const uint32_t tail_base = m_base * n_blocks;
        if (m_tail == tail_rows && idx >= tail_base) {
            const uint32_t tail_idx = idx - tail_base;
            m_block_idx = m_base + tail_idx % tail_rows;
            n_block_idx = tail_idx / tail_rows;
            return;
        }
    }
    swizzled_block(idx, m_blocks, n_blocks, group_m, true, true, m_block_idx, n_block_idx);
}

template <typename Out>
__aicore__ inline void drain(const Bf16TilingData& t, const gm_ptr<Out>& d, uint32_t m_idx, uint32_t n_idx,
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

// The host supplies the per-call tile geometry for dense GEMM.
template <uint32_t N, uint32_t K, bool direct, typename Out, Major major_a, Major major_b, uint32_t TileK = 0,
          uint32_t MadK = 0>
__aicore__ inline void compute(const Bf16TilingData& t)
{
    asc_init();
    const uint32_t block_k = TileK ? TileK : t.block_k;
    const uint32_t mad_k = MadK ? MadK : t.mad_k;
    const uint32_t l0_stages = TileK ? 2 : t.l0_stages;
    const gm_ptr<bfloat16_t, major_a> a(t.stride_a, t.a);
    const gm_ptr<bfloat16_t, major_b> b(t.stride_b, t.b);
    const gm_ptr<Out> d(t.stride_d, t.d);
    const auto load_a = static_cast<asc_load_l2_cache_mode>(t.load_a);
    const auto load_b = static_cast<asc_load_l2_cache_mode>(t.load_b);
    const auto store_d = static_cast<asc_store_l2_cache_mode>(t.store_d);
    const uint32_t m_blocks = ceil_div(t.m, t.block_m);
    const uint32_t n_blocks = ceil_div(N, t.block_n);
    const uint32_t num_k_blocks = ceil_div(K, block_k);
    const uint32_t num_mad_cd_stages = (t.block_m / t.mad_m) * (t.block_n / t.mad_n);
    const l1_ptr<bfloat16_t, major_a> l1a(t.block_m, t.resident_a ? aligned(K, FRAC_MN) : block_k);
    const l1_ptr<bfloat16_t, major_b> l1b(t.block_n, block_k, l1a.offset(t.resident_a ? 1 : t.l1_stages));
    const l0a_ptr<bfloat16_t> l0a(t.mad_m, mad_k);
    const l0b_ptr<bfloat16_t> l0b(t.mad_n, mad_k);
    const l0c_ptr<float> l0c(t.mad_m, t.mad_n);
    const ub_ptr<Out> ub(t.mad_m, t.mad_n);

    if ASCEND_IS_AIC {
        if constexpr (direct) {
            if (t.accumulate) asc_set_atomic_add_float();
        }
        for (uint32_t i = 0; i < t.l1_stages; ++i) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        for (uint32_t i = 0; i < l0_stages; ++i) asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    } else {
        if constexpr (direct) return;
        for (uint32_t i = 0; i < t.epilogue_stages; ++i) set_intra_block(PIPE_V, asc_get_sub_block_id(), i);
        if (t.accumulate) {
            if constexpr (std::is_same_v<Out, bfloat16_t>)
                asc_set_atomic_add_bfloat();
            else
                asc_set_atomic_add_float();
        }
    }
    uint32_t epi_base = 0;
    uint32_t last_m_idx = t.m, last_n_idx = N;
    for (uint32_t idx = block_idx; idx < m_blocks * n_blocks; idx += t.num_cores) {
        uint32_t m_block_idx, n_block_idx;
        bf16_tile<N>(idx, m_blocks, n_blocks, m_block_idx, n_block_idx);
        const uint32_t m_idx = m_block_idx * t.block_m;
        const uint32_t n_idx = n_block_idx * t.block_n;
        const uint32_t actual_m = min(t.m - m_idx, t.block_m);
        const uint32_t actual_n = min(N - n_idx, t.block_n);
        if ASCEND_IS_AIC {
            const bool reuse_a = m_idx == last_m_idx;
            const bool reuse_b = n_idx == last_n_idx;
            uint32_t s_epi = epi_base;
            if (t.resident_a && !reuse_a) copy_gm_to_l1(l1a[0], a.index(m_idx, 0), actual_m, K, load_a);

            for (uint32_t k_blk_idx = 0, s = 0; k_blk_idx < num_k_blocks;
                 k_blk_idx++, s = s == t.l1_stages - 1 ? 0 : s + 1) {
                const uint32_t k_idx = k_blk_idx * block_k;
                const uint32_t actual_k = min(K - k_blk_idx * block_k, block_k);

                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
                if (!t.resident_a) copy_gm_to_l1(l1a[s], a.index(m_idx, k_idx), actual_m, actual_k, load_a);
                if (!t.resident_b || !reuse_b) copy_gm_to_l1(l1b[s], b.index(n_idx, k_idx), actual_n, actual_k, load_b);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));

                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
                s_epi = epi_base;
                for (uint32_t m_mad_idx = 0, s_cd = 0; m_mad_idx < actual_m; m_mad_idx += t.mad_m) {
                    for (uint32_t n_mad_idx = 0; n_mad_idx < actual_n;
                         n_mad_idx += t.mad_n, s_cd = s_cd == num_mad_cd_stages - 1 ? 0 : s_cd + 1) {
                        uint32_t eff_mad_m = min(actual_m - m_mad_idx, t.mad_m);
                        uint32_t eff_mad_n = aligned(min(actual_n - n_mad_idx, t.mad_n), get_frac_k<Out>());
                        auto l0c_tile = l0c[s_cd].as_mad_aligned(eff_mad_m, eff_mad_n);

                        if (k_blk_idx == 0 && !direct) {
                            wait_intra_block(PIPE_FIX, s_epi % 2, s_epi / 2);
                        }

                        for (uint32_t k_mad_idx = 0, s_ab = 0; k_mad_idx < actual_k;
                             k_mad_idx += mad_k, s_ab = s_ab == l0_stages - 1 ? 0 : s_ab + 1) {
                            bool is_first = k_blk_idx == 0 && k_mad_idx == 0;
                            bool is_last = k_blk_idx == num_k_blocks - 1 && k_mad_idx + mad_k >= actual_k;

                            uint32_t eff_mad_k = min(actual_k - k_mad_idx, mad_k);
                            auto l0a_tile = l0a[s_ab].as_mad_aligned(eff_mad_m, eff_mad_k);
                            auto l0b_tile = l0b[s_ab].as_mad_aligned(eff_mad_n, eff_mad_k);

                            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
                            if (t.block_n == t.mad_n || block_k > mad_k * l0_stages || n_mad_idx == 0)
                                copy_l1_to_l0a(l0a_tile, l1a[t.resident_a ? 0 : s], m_mad_idx,
                                               (t.resident_a ? k_blk_idx * block_k : 0) + k_mad_idx);
                            if ((!t.resident_b || !reuse_b) && (t.block_m == t.mad_m || t.block_n != t.mad_n ||
                                                                block_k > mad_k * l0_stages || m_mad_idx == 0))
                                copy_l1_to_l0b(l0b_tile, l1b[s], n_mad_idx, k_mad_idx);
                            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));

                            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));
                            mad(l0c_tile, l0a_tile, l0b_tile, eff_mad_m, eff_mad_n, eff_mad_k,
                                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                                is_first);
                            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
                        }

                        if (k_blk_idx == num_k_blocks - 1) {
                            if constexpr (direct) {
                                copy_l0c_to_gm(d.index(m_idx + m_mad_idx, n_idx + n_mad_idx).ptr(), l0c_tile, eff_mad_m,
                                               eff_mad_n, d.stride_outer, store_d);
                            } else {
                                copy_l0c_to_ub(ub[s_epi / 2], l0c_tile, eff_mad_m, eff_mad_n,
                                               asc_dual_dst_mode::DUAL_DST_DISABLE, s_epi % 2);
                                set_intra_block(PIPE_FIX, s_epi % 2, s_epi / 2);
                            }
                        }
                        s_epi = s_epi == (2 * t.epilogue_stages) - 1 ? 0 : s_epi + 1;
                    }
                }
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
            }
            epi_base = s_epi;
            last_m_idx = m_idx;
            last_n_idx = n_idx;
        } else if constexpr (!direct) {
            drain(t, d, m_idx, n_idx, actual_m, actual_n, epi_base);
        }
    }
}

template <uint32_t N, uint32_t K, bool direct, typename Out>
__aicore__ inline void run_model(const Bf16TilingData& t)
{
    if constexpr (N == 129280) {
        // Constant K strides and loop bounds for the common LM head tile.
        if (t.block_k == 128 && t.mad_k == 64 && t.l0_stages == 2)
            return compute<N, K, direct, Out, Major::K, Major::K, 128, 64>(t);
    }
    compute<N, K, direct, Out, Major::K, Major::K>(t);
}

}  // namespace flashinfer::deepseek::tiled
