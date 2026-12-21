/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 *
 * Portions of this file are derived from DeepGEMM-Ascend
 * (https://github.com/deepseek-ai/DeepGEMM-Ascend),
 * Copyright (c) 2026 DeepSeek, licensed under the MIT License.
 * The MIT License text is reproduced in THIRD_PARTY_NOTICES.md.
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ranking tie layout adapted from deepseek-ai/DeepGEMM-Ascend
// fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7, Mega Gate configuration selector.
#pragma once
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include <tuple>
#include <utility>
namespace OriginalRank {
static int64_t Gcd(int64_t a, int64_t b)
{
    while (b) {
        auto r = a % b;
        a = b;
        b = r;
    }
    return a;
}
template <class A, class B>
constexpr auto ceil_div(A a, B b) -> decltype((a + b - 1) / b)
{
    return (a + b - 1) / b;
}
template <class A, class B>
constexpr auto align(A a, B b) -> decltype(ceil_div(a, b) * b)
{
    return ceil_div(a, b) * b;
}
constexpr uint32_t L1SizeBytes = 512 * 1024, L0ASizeBytes = 65536, L0BSizeBytes = 65536, L0CSizeBytes = 256 * 1024,
                   UBSizeBytes = 256 * 1024, kL2SectorBytes = 128, kNumPipeEvents = 8, FRAC_MN = 16;
enum class asc_load_l2_cache_mode { NOTALLOC_KEEP, NORMAL_FIRST_VICTIM };
enum class Major { K, MN };
constexpr bool is_k_major(Major v)
{
    return v == Major::K;
}
constexpr bool is_mn_major(Major v)
{
    return v == Major::MN;
}
struct GemmDesc {
    uint32_t m, n, k, num_cores, num_groups, expected_k = 0, expected_m = 0;
    int64_t outer_stride_a = 0, outer_stride_b = 0, outer_stride_d = 0, stride_batch_a = 0, stride_batch_b = 0;
    Major major_a = Major::K, major_b = Major::K;
};
struct GemmConfig {
    uint32_t block_m, block_n, block_k, mad_m, mad_n, mad_k, num_l1_stages, num_l0_stages, num_epilogue_stages,
        num_l1_sf_stages, sf_k_blocks;
    bool direct_store = false, resident_a = false, resident_b = false, resident_sf = false, dual_aiv_dequant = false;
    asc_load_l2_cache_mode l2_ctrl_a, l2_ctrl_b;
};
constexpr uint32_t get_num_packed_rows(uint32_t num_rows, uint32_t num_physical_topk, bool simple_routing)
{
    return num_physical_topk > 16 ? 1
           : num_rows >= 8        ? 8
           : num_rows >= 4        ? 4
                                  : (simple_routing and num_rows >= 2 ? 2 : 1);
}
struct HWDesc {
    int gm_bw_gbps, l2_bw_gbps;
    int aic_clock_mhz;
    int bf16_flops_per_cycle;
    int gm_to_l1_bytes_per_cycle;
    int l1_to_l0_bytes_per_cycle;
    int l1_to_l0_sf_bytes_per_cycle;
    int l0c_to_ub_bytes_per_cycle;
    int ub_to_l1_bytes_per_cycle;
    int vector_reg_bytes, fp4_decode_bytes_per_cycle;
    int ub_bank_bytes, l1_bank_bytes;
    int num_pipe_events, num_intra_block_events;
    int64_t l2_size_bytes;
    int l2_sector_bytes, sf_elements_per_pair, fractal_row_bytes;

    constexpr int get_mad_alignment_mn() const
    {
        return FRAC_MN;
    }

    constexpr int get_mad_alignment_k(int elem_bits) const
    {
        return fractal_row_bytes * 8 / elem_bits;
    }

    constexpr int get_mad_flops_per_cycle(int elem_bits) const
    {
        return bf16_flops_per_cycle * (sizeof(uint16_t) * 8) / elem_bits;
    }
};

static constexpr HWDesc get_hw_desc()
{
    // Ascend 950: effective chip rates and CANN's per-core UB -> L1 rate.
    return {
        .gm_bw_gbps = 3500,
        .l2_bw_gbps = 4500,
        .aic_clock_mhz = 1650,
        .bf16_flops_per_cycle = 8192,  // 4096 multiply-adds; each counts as two FLOPs.
        .gm_to_l1_bytes_per_cycle = 256,
        .l1_to_l0_bytes_per_cycle = 256,
        .l1_to_l0_sf_bytes_per_cycle = 32,  // Measured SF transfer rate.
        .l0c_to_ub_bytes_per_cycle = 128,
        .ub_to_l1_bytes_per_cycle = 128,
        .vector_reg_bytes = 256,
        .fp4_decode_bytes_per_cycle = 64,  // 512 decoded bytes per eight vector cycles.
        .ub_bank_bytes = 32,
        .l1_bank_bytes = 32,
        .num_pipe_events = kNumPipeEvents,
        .num_intra_block_events = 16,
        .l2_size_bytes = 128 * 1024 * 1024,
        .l2_sector_bytes = kL2SectorBytes,
        .sf_elements_per_pair = 64,
        .fractal_row_bytes = 32,
    };
}

struct GemmDtype {
    int elem_bits;  // Operand width in L1; dequantized B is FP8 here.
    int epilogue_elem_bits;
    bool has_sf;
    bool dequant_b;
};

static GemmDtype get_gemm_dtype(const GemmDesc&)
{
    return {16, 32, false, false};
}
static bool can_stochastic_round_fp8(const HWDesc& hw, int mad_m, int mad_n)
{
    const int step_bytes = 4 * hw.vector_reg_bytes;
    return (step_bytes / static_cast<int>(sizeof(float))) % mad_n == 0 &&
           static_cast<int64_t>(mad_m) * (mad_n / hw.sf_elements_per_pair) * static_cast<int64_t>(sizeof(uint16_t)) <=
               step_bytes;
}

static bool make_gemm_candidate(GemmConfig& c, const GemmDesc& d, const GemmDtype& dtype, int block_m, int block_n,
                                int block_k)
{
    const auto hw = get_hw_desc();
    c = GemmConfig{};
    c.block_m = block_m;
    c.block_n = block_n;
    c.block_k = block_k;

    // Check BLOCK_M, BLOCK_N: must fit L0C
    const uint64_t block_bytes = static_cast<uint64_t>(block_m) * block_n * sizeof(float);
    if (block_bytes > L0CSizeBytes) return false;

    // Check MGroupedLayout: must use the fixed BLOCK_M for contiguous layout
    // TODO: pad zero manually in output buffer for MGroupedLayout

    const int k_alignment = dtype.has_sf ? hw.sf_elements_per_pair : hw.get_mad_alignment_k(dtype.elem_bits);
    if (block_k % k_alignment) return false;

    // Select L0 stages: always 2 stage
    c.num_l0_stages = 2;

    const bool with_bias = false;
    const bool with_fp8_sr = false;

    // Search MAD_M, MAD_N, MAD_K
    // 1. at least 2 stage in L0C, to overlap mad and store
    // 2. fit l0a and l0b, to overlap load and mad
    const bool with_fp8_cast = false;
    const int align_m = is_mn_major(d.major_a) ? hw.get_mad_alignment_k(dtype.elem_bits) : hw.get_mad_alignment_mn();
    const int align_n = with_bias                ? hw.vector_reg_bytes / sizeof(float)
                        : with_fp8_cast          ? hw.vector_reg_bytes / sizeof(uint16_t)
                        : is_mn_major(d.major_b) ? hw.get_mad_alignment_k(dtype.elem_bits)
                                                 : hw.get_mad_alignment_mn();
    c.mad_m = c.mad_n = c.mad_k = 0;
    // search mad_m = block_m / split_m, mad_n = block_n / split_n
    for (auto split : {std::make_pair(1, 1), std::make_pair(1, 2), std::make_pair(2, 1)}) {
        const int split_m = split.first, split_n = split.second;
        if (block_m % (split_m * align_m) || block_n % (split_n * align_n)) continue;
        const int mad_m = block_m / split_m, mad_n = block_n / split_n;
        if (mad_m * mad_n * sizeof(float) > L0CSizeBytes / 2) continue;
        if (with_fp8_sr && !can_stochastic_round_fp8(hw, mad_m, mad_n)) continue;

        // Determine MAD_K:
        // 1. ensure enough l0a and l0b stages
        // 2. ensure mad_k is aligned to k_alignment
        // 3. ensure mad_k is a divisor of block_k
        const int l0a_k = L0ASizeBytes * 8 / (c.num_l0_stages * mad_m * dtype.elem_bits);
        const int l0b_k = L0BSizeBytes * 8 / (c.num_l0_stages * mad_n * dtype.elem_bits);
        int mad_k = std::min({l0a_k, l0b_k, std::max(k_alignment, block_k / static_cast<int>(c.num_l0_stages))});
        mad_k = mad_k / k_alignment * k_alignment;
        while (mad_k && block_k % mad_k) mad_k -= k_alignment;
        // Split MN before shortening the base K block's double-buffered L0 stages.
        const int mte1_copy_k = hw.l1_to_l0_bytes_per_cycle * 8 / dtype.elem_bits;
        // Prevent MAD_K from being too small, which wastes mte1 bandwidth and causes a heavy copy amplification
        // TODO: this is a bad heuristic, we should consider a better one, such as enumerate some possible MAD_K and
        // select by the cost
        if (mad_k < std::min(block_k, mte1_copy_k) / static_cast<int>(c.num_l0_stages)) continue;
        c.mad_m = mad_m;
        c.mad_n = mad_n;
        c.mad_k = mad_k;
        break;
    }
    if (!c.mad_m || !c.mad_n || !c.mad_k) return false;

    // Dequant kernel supports BLOCK_K <= 512 and 256 / 512 row elements for B.
    if (dtype.dequant_b) {
        const int row_elements = is_k_major(d.major_b) ? block_k : block_n;
        if (block_k > 512 || (row_elements != 256 && row_elements != 512)) return false;
    }

    // Select SF_K_BLOCKS
    if (dtype.has_sf) {
        const int k = false ? d.num_groups * d.expected_k : d.k;
        c.sf_k_blocks = std::min<int>(4, ceil_div(k, block_k));
        c.num_l1_sf_stages = 2;
    } else {
        c.sf_k_blocks = 0;
        c.num_l1_sf_stages = 0;
    }

    // Share L1 capacity and pipe events between operands and scale factors.
    constexpr int kNumMaxL1StagesWithSF = 4;
    const int num_max_l1_stages =
        dtype.has_sf ? std::min(kNumMaxL1StagesWithSF, hw.num_pipe_events - static_cast<int>(c.num_l1_sf_stages))
                     : hw.num_pipe_events;
    if (num_max_l1_stages < 2) return false;
    const int64_t sf_bytes = static_cast<int64_t>(block_m + block_n) * (block_k / hw.sf_elements_per_pair) *
                             sizeof(int16_t) * c.sf_k_blocks * c.num_l1_sf_stages;
    const int64_t ab_bytes = static_cast<int64_t>(block_m + block_n) * block_k * dtype.elem_bits / 8;
    const int num_l1_stages =
        std::min<int64_t>(num_max_l1_stages, (static_cast<int64_t>(L1SizeBytes) - sf_bytes) / ab_bytes);
    if (num_l1_stages < 2) return false;
    c.num_l1_stages = num_l1_stages;

    // Native SF loads overlap operand transfers; dequant loads SF before A.
    if (dtype.has_sf) {
        const int k = false ? d.num_groups * d.expected_k : d.k;
        const int num_k_blocks = ceil_div(k, block_k);
        const int sf_k_blocks = dtype.dequant_b ? ceil_div(num_k_blocks, c.num_l1_sf_stages) : num_k_blocks;
        const int num_sf_k_blocks_fit = (L1SizeBytes - ab_bytes * num_l1_stages) / (sf_bytes / c.sf_k_blocks);
        c.sf_k_blocks = std::min(num_sf_k_blocks_fit, std::max(sf_k_blocks, static_cast<int>(c.sf_k_blocks)));
    }

    // Match epilogue::Params and operator UB layouts when selecting stages per AIV.
    const uint32_t num_aivs = dtype.dequant_b ? 1 : 2;
    const uint32_t num_cd_stages = (block_m / c.mad_m) * (block_n / c.mad_n);
    const uint32_t epilogue_bytes = c.mad_m * c.mad_n * dtype.epilogue_elem_bits / 8 + (with_bias ? block_n * 4 : 0) +
                                    (false ? c.mad_m * c.mad_n / 32 : 0);
    c.num_epilogue_stages = std::min<uint32_t>(hw.num_intra_block_events, UBSizeBytes / epilogue_bytes);
    const uint32_t num_batches = true || false ? d.num_groups : 1;
    const uint64_t num_blocks = static_cast<uint64_t>(ceil_div(d.m, block_m)) * ceil_div(d.n, block_n) * num_batches;
    c.num_epilogue_stages =
        std::min<uint64_t>(c.num_epilogue_stages, ceil_div(num_blocks, d.num_cores) * num_cd_stages);
    if (c.num_epilogue_stages * num_aivs < num_cd_stages) return false;

    // Select Cache Hints
    // TODO: smarter heuristics for L2 hints
    const int num_m_blocks = ceil_div(false ? d.expected_m : d.m, block_m);
    const int num_n_blocks = ceil_div(d.n, block_n);
    c.l2_ctrl_a = num_n_blocks <= 2 && num_m_blocks > num_n_blocks ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                                                   : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    c.l2_ctrl_b = num_m_blocks <= (false ? 1 : 2) && num_n_blocks > num_m_blocks
                      ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                      : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;

    return true;
}

struct GemmComputeCost {
    int64_t mflops, time_ns, num_tail_blocks;
};

static GemmComputeCost get_gemm_compute_cost(const GemmDesc& d, const GemmDtype& dtype, int block_m, int block_n)
{
    constexpr int kBlockSwizzleM = 4;
    const auto hw = get_hw_desc();
    const int m = d.m, n = d.n;
    const int64_t k = false ? d.expected_k : d.k;
    const int num_m_blocks = ceil_div(m, block_m);
    const int num_n_blocks = ceil_div(n, block_n);
    const int64_t num_blocks = static_cast<int64_t>(num_m_blocks) * num_n_blocks;
    const int num_batches = true || false ? d.num_groups : 1;
    const int64_t num_waves = ceil_div(num_blocks * num_batches, d.num_cores);

    const int align_m = is_mn_major(d.major_a) ? hw.get_mad_alignment_k(dtype.elem_bits) : hw.get_mad_alignment_mn();
    const int align_n = is_mn_major(d.major_b) ? hw.get_mad_alignment_k(dtype.elem_bits) : hw.get_mad_alignment_mn();

    // Derive Actual MatMul Shape
    // M-Grouped GEMM always uses BLOCK_M, rather than Expected M
    // TODO: pad zero manually in output buffer for MGroupedLayout
    const int compute_m = false ? block_m : align(std::min(m, block_m), align_m);
    const int compute_n = align(std::min(n, block_n), align_n);

    // Derive MatMul FLOPS and MatMul Time
    int64_t compute_mn = num_waves * compute_m * compute_n;
    int64_t num_tail_blocks = 0;
    const int tail_stride = num_m_blocks % kBlockSwizzleM ? 1 : kBlockSwizzleM;
    // Adjust compute MN for the tail blocks
    if (!false && Gcd(tail_stride, d.num_cores) == 1) {
        const int num_core_classes = Gcd(num_blocks, d.num_cores);
        const int num_groups_per_period = d.num_cores / num_core_classes;
        const int num_remaining_groups = num_batches % num_groups_per_period;
        const int64_t num_full_per_period = ceil_div(num_blocks - num_n_blocks, num_core_classes);
        const int tail_remainder = num_n_blocks % d.num_cores;
        const int tail_suffix = tail_stride == 1 ? tail_remainder : std::min(tail_remainder, 1);
        const int64_t num_full_per_group = ceil_div(num_blocks - tail_suffix, d.num_cores) - num_n_blocks / d.num_cores;
        // Bound full blocks on the busiest core over complete periods and the remaining groups.
        const int64_t num_full_remaining = std::min(num_remaining_groups * num_full_per_group, num_full_per_period);
        const int64_t num_full_blocks = num_batches / num_groups_per_period * num_full_per_period + num_full_remaining;
        num_tail_blocks = std::max<int64_t>(0, num_waves - num_full_blocks);
        const int tail_m = align(m - (num_m_blocks - 1) * block_m, align_m);
        compute_mn -= num_tail_blocks * (compute_m - tail_m) * compute_n;
    }
    const int64_t compute_flops = compute_mn * 2 * k;
    const int64_t compute_mflops = static_cast<int64_t>(hw.get_mad_flops_per_cycle(dtype.elem_bits)) * hw.aic_clock_mhz;
    const int64_t compute_time_ns = ceil_div(compute_flops * 1000, compute_mflops);
    return {.mflops = compute_mflops, .time_ns = compute_time_ns, .num_tail_blocks = num_tail_blocks};
}

static int64_t get_gemm_cost(const GemmDesc& d, const GemmDtype& dtype, const GemmConfig& c,
                             const GemmComputeCost& compute_cost,
                             int64_t best_cost = std::numeric_limits<int64_t>::max())
{
    constexpr int kBlockSwizzleM = 4;
    const auto hw = get_hw_desc();
    // Single-M scheduling keeps actual extents and traffic; no scalar-cycle discount is modeled.
    const int m = d.m, n = d.n;
    const int64_t k = false ? d.expected_k : d.k;
    const int block_m = c.block_m, block_n = c.block_n;
    const int num_m_blocks = ceil_div(m, block_m);
    const int num_n_blocks = ceil_div(n, block_n);
    const int64_t num_blocks = static_cast<int64_t>(num_m_blocks) * num_n_blocks;
    const int num_batches = true || false ? d.num_groups : 1;
    const int64_t num_waves = ceil_div(num_blocks * num_batches, d.num_cores);
    const int b_elem_bits = dtype.dequant_b ? dtype.elem_bits / 2 : dtype.elem_bits;
    const int64_t sf_row_bytes = dtype.has_sf ? ceil_div(k, hw.sf_elements_per_pair) * sizeof(int16_t) : 0;

    const int align_m = is_mn_major(d.major_a) ? hw.get_mad_alignment_k(dtype.elem_bits) : hw.get_mad_alignment_mn();
    const int align_n = is_mn_major(d.major_b) ? hw.get_mad_alignment_k(dtype.elem_bits) : hw.get_mad_alignment_mn();

    // Derive Actual MatMul Shape
    // M-Grouped GEMM always uses BLOCK_M, rather than Expected M
    // TODO: pad zero manually in output buffer for MGroupedLayout
    const int compute_m = false ? block_m : align(std::min(m, block_m), align_m);
    const int compute_n = align(std::min(n, block_n), align_n);

    const auto compute_mflops = compute_cost.mflops, compute_time_ns = compute_cost.time_ns,
               num_tail_blocks = compute_cost.num_tail_blocks;

    // Derive the memory loads in a block (BLOCK_M, BLOCK_N)
    const auto gm_load_bytes = [&](int mn, int64_t k, int total_mn, int elem_bits, Major major,
                                   int64_t outer_stride) -> int64_t {
        const bool mn_major = is_mn_major(major);
        const int64_t row_bytes = ceil_div((mn_major ? total_mn : k) * elem_bits, 8);
        const int64_t block_bytes = ceil_div((mn_major ? mn : c.block_k) * elem_bits, 8);
        // Packed FP4 strides count bytes, while its logical extents count nibbles.
        const int64_t stride_bytes = outer_stride ? outer_stride * std::max(elem_bits, 8) / 8 : row_bytes;
        const int64_t num_row_blocks = ceil_div(row_bytes, block_bytes);
        const int64_t stride_gcd = Gcd(stride_bytes, int64_t(hw.l2_sector_bytes));
        const int64_t boundary_period = stride_gcd / Gcd(block_bytes, stride_gcd);
        // Average covered sectors over row-address phases, including shared block boundaries.
        const int64_t row_load_bytes = align(row_bytes, stride_gcd) + num_row_blocks * hw.l2_sector_bytes -
                                       stride_gcd * (1 + (num_row_blocks - 1) / boundary_period);
        return mn_major ? ceil_div(k * row_load_bytes, num_row_blocks) : mn * row_load_bytes;
    };
    const auto sf_load_bytes = [&](int mn, int64_t k, int total_mn) -> int64_t {
        return dtype.has_sf ? gm_load_bytes(mn, ceil_div(k, hw.sf_elements_per_pair), total_mn, sizeof(int16_t) * 8,
                                            Major::MN, total_mn)
                            : 0;
    };
    const int load_m = false ? num_m_blocks * block_m : m;
    const int64_t sfa_block_bytes = sf_load_bytes(block_m, k, load_m);
    const int64_t sfb_block_bytes = sf_load_bytes(block_n, k, n);
    int64_t wa_block_bytes = gm_load_bytes(block_m, k, load_m, dtype.elem_bits, d.major_a, d.outer_stride_a);
    const int64_t wb_block_bytes = gm_load_bytes(block_n, k, n, b_elem_bits, d.major_b, d.outer_stride_b);
    if (dtype.elem_bits == 16 && c.resident_a && is_k_major(d.major_a))
        wa_block_bytes = int64_t(block_m) * align(k * sizeof(uint16_t), hw.l2_sector_bytes);
    const int64_t a_block_bytes = wa_block_bytes + sfa_block_bytes;
    const int64_t b_block_bytes = wb_block_bytes + sfb_block_bytes;

    // L2 residency uses logical bytes within one group; SF inherits its operand's hint.
    const int64_t l2_a_row_bytes =
        c.l2_ctrl_a == asc_load_l2_cache_mode::NOTALLOC_KEEP ? 0 : sf_row_bytes + ceil_div(k * dtype.elem_bits, 8);
    const int64_t l2_b_row_bytes =
        c.l2_ctrl_b == asc_load_l2_cache_mode::NOTALLOC_KEEP ? 0 : sf_row_bytes + ceil_div(k * b_elem_bits, 8);

    // Derive the total cold GM loads for A/B and SF of all blocks
    int64_t total_gm_a_bytes, total_gm_b_bytes;
    std::tie(total_gm_a_bytes, total_gm_b_bytes) = [&]() {
        const int block_swizzle_m = std::min(num_m_blocks, kBlockSwizzleM);
        const int block_swizzle_n = std::min(num_n_blocks, int(d.num_cores) / block_swizzle_m);
        const int64_t l2_block_swizzle_a_bytes = std::min(m, block_swizzle_m * block_m) * l2_a_row_bytes;
        const int64_t l2_block_swizzle_b_bytes = std::min(n, block_swizzle_n * block_n) * l2_b_row_bytes;

        // First use loads each A/B block from GM; eviction reloads it at each swizzle boundary.
        int64_t num_a_gm_blocks = static_cast<int64_t>(num_m_blocks) * num_batches;
        int64_t num_b_gm_blocks = static_cast<int64_t>(num_n_blocks) * num_batches;
        if (l2_block_swizzle_a_bytes + l2_block_swizzle_b_bytes > hw.l2_size_bytes) {
            num_a_gm_blocks *= ceil_div(num_n_blocks, block_swizzle_n);
        }
        if (l2_block_swizzle_a_bytes + n * l2_b_row_bytes > hw.l2_size_bytes) {
            num_b_gm_blocks *= ceil_div(num_m_blocks, block_swizzle_m);
        }
        if (false)
            num_b_gm_blocks =
                std::min(num_blocks, std::max(num_b_gm_blocks, static_cast<int64_t>(num_n_blocks) * d.num_groups));
        if (c.l2_ctrl_a == asc_load_l2_cache_mode::NOTALLOC_KEEP) num_a_gm_blocks = num_blocks * num_batches;
        if (c.l2_ctrl_b == asc_load_l2_cache_mode::NOTALLOC_KEEP) num_b_gm_blocks = num_blocks * num_batches;
        const int64_t gm_a_bytes = num_a_gm_blocks * a_block_bytes;
        const int64_t gm_b_bytes = num_b_gm_blocks * b_block_bytes;

        return std::make_tuple(gm_a_bytes, gm_b_bytes);
    }();

    // Derive the total load time for A/B matrix
    const auto get_load_time_ns = [&](int64_t total_gm_bytes, int64_t total_load_bytes) {
        total_gm_bytes = std::min(total_gm_bytes, total_load_bytes);
        const int64_t l2_bytes = total_load_bytes - total_gm_bytes;
        // Not all aicores are active to access GM, we use the wave utilization to estimate the effective GM bandwidth
        //   active_gm_gbps = gm_bw_gbps * (num_blocks * num_batches / (num_waves * d.num_cores))
        //   gm_time_ns = gm_bytes / active_gm_gbps
        // The above formula is equivalent to the following, which avoids float arithmetic
        const int64_t gm_time_ns = ceil_div(static_cast<__int128>(total_gm_bytes) * num_waves * d.num_cores,
                                            num_blocks * num_batches * hw.gm_bw_gbps);
        const int64_t l2_time_ns = ceil_div(static_cast<__int128>(l2_bytes) * num_waves * d.num_cores,
                                            num_blocks * num_batches * hw.l2_bw_gbps);
        return gm_time_ns + l2_time_ns;
    };
    int64_t a_load_blocks = c.resident_a && num_m_blocks == 1 ? std::min(num_blocks, int64_t(d.num_cores)) * num_batches
                                                              : num_blocks * num_batches;
    int64_t b_load_blocks = c.resident_b && num_n_blocks == 1
                                ? std::min(num_blocks, int64_t(d.num_cores) * (false ? d.num_groups : 1)) * num_batches
                                : num_blocks * num_batches;
    const int64_t sfa_load_blocks = c.resident_sf ? a_load_blocks : num_blocks * num_batches;
    const int64_t sfb_load_blocks = c.resident_sf ? b_load_blocks : num_blocks * num_batches;
    // Broadcast data can stay resident across batches; transformed SF remains batch-specific.
    if (dtype.has_sf && true) {
        if (c.resident_a && d.stride_batch_a == 0) a_load_blocks /= num_batches;
        if (c.resident_b && d.stride_batch_b == 0) b_load_blocks /= num_batches;
    }
    const int64_t load_a_time_ns =
        get_load_time_ns(total_gm_a_bytes, a_load_blocks * wa_block_bytes + sfa_load_blocks * sfa_block_bytes);
    const int64_t load_b_time_ns =
        get_load_time_ns(total_gm_b_bytes, b_load_blocks * wb_block_bytes + sfb_load_blocks * sfb_block_bytes);

    // UB -> L1 copies half-row B slices.
    constexpr int64_t dequant_bytes = 0, dequant_time_ns = 0;
    const int64_t memory_time_ns = load_a_time_ns + load_b_time_ns + dequant_time_ns;
    if (memory_time_ns > best_cost) return memory_time_ns;

    // Limit the compute discount by the first tail wave's cold-A service.
    const int64_t tail_memory_delay_ns = [&]() {
        const int tail_m = m - (num_m_blocks - 1) * block_m;
        const int tail_compute_m = align(tail_m, align_m);
        const int64_t discount_ns =
            ceil_div(num_tail_blocks * (compute_m - tail_compute_m) * compute_n * 2 * k * 1000, compute_mflops);
        if (!discount_ns) return int64_t(0);

        const auto mn_tail_bytes = [&](int64_t num_rows, int elem_bits, int64_t stride_bytes) {
            const int64_t stride_gcd = Gcd(stride_bytes, int64_t(hw.l2_sector_bytes));
            const int64_t offset_bytes = int64_t(m - tail_m) * elem_bits / 8;
            const int64_t row_bytes = ceil_div(tail_m * elem_bits, 8);
            return num_rows *
                   (align(offset_bytes % stride_gcd + row_bytes, stride_gcd) + hw.l2_sector_bytes - stride_gcd);
        };
        const int64_t a_stride_bytes =
            d.outer_stride_a ? d.outer_stride_a * std::max(dtype.elem_bits, 8) / 8 : ceil_div(m * dtype.elem_bits, 8);
        const int64_t tail_a_bytes = is_mn_major(d.major_a)
                                         ? mn_tail_bytes(k, dtype.elem_bits, a_stride_bytes)
                                         : gm_load_bytes(tail_m, k, m, dtype.elem_bits, d.major_a, d.outer_stride_a);
        const int64_t tail_sfa_bytes =
            dtype.has_sf ? mn_tail_bytes(ceil_div(k, hw.sf_elements_per_pair), sizeof(int16_t) * 8, m * sizeof(int16_t))
                         : 0;
        const bool reuse_b =
            num_m_blocks > 1 && c.l2_ctrl_b != asc_load_l2_cache_mode::NOTALLOC_KEEP &&
            std::min(m, kBlockSwizzleM * block_m) * l2_a_row_bytes + n * l2_b_row_bytes <= hw.l2_size_bytes;
        const int num_tail_wave_blocks = std::min<int>(num_n_blocks, d.num_cores);
        const int64_t tail_memory_ns =
            ceil_div((tail_a_bytes + tail_sfa_bytes) * num_tail_wave_blocks, hw.gm_bw_gbps) +
            ceil_div(b_block_bytes * num_tail_wave_blocks, reuse_b ? hw.l2_bw_gbps : hw.gm_bw_gbps) +
            ceil_div(dequant_time_ns, num_waves);
        const int64_t tail_compute_ns = ceil_div(int64_t(tail_compute_m) * compute_n * 2 * k * 1000, compute_mflops);
        const int64_t num_cold_tail_waves = c.l2_ctrl_a == asc_load_l2_cache_mode::NOTALLOC_KEEP
                                                ? num_tail_blocks
                                                : std::min<int64_t>(num_batches, num_tail_blocks);
        return std::min(discount_ns, num_cold_tail_waves * std::max<int64_t>(0, tail_memory_ns - tail_compute_ns));
    }();

    // First fill includes the full resident-A load before the K loop; it cannot overlap compute.
    auto first_load_time_ns = [&]() {
        const int64_t first_k = std::min<int64_t>(k, c.block_k);
        const int64_t first_sf_k = std::min<int64_t>(k, c.block_k * c.sf_k_blocks);
        const int64_t first_sfa_bytes = sf_load_bytes(block_m, first_sf_k, load_m);
        const int64_t first_sfb_bytes = sf_load_bytes(block_n, first_sf_k, n);
        const int64_t first_a_bytes =
            dtype.elem_bits == 16 && c.resident_a
                ? a_block_bytes
                : gm_load_bytes(block_m, first_k, load_m, dtype.elem_bits, d.major_a, d.outer_stride_a) +
                      first_sfa_bytes;
        const int64_t first_b_bytes =
            gm_load_bytes(block_n, first_k, n, b_elem_bits, d.major_b, d.outer_stride_b) + first_sfb_bytes;

        // Estimate A, B, Dequant, SF time by the total stage time with the following formula:
        //    first-stage-time = total-stage-time * (first-stage-bytes / total-bytes)
        const int64_t first_dequant_ns =
            ceil_div(dequant_bytes * first_k / k * 1000, hw.ub_to_l1_bytes_per_cycle * hw.aic_clock_mhz);
        const int64_t first_stage_time_ns =
            (ceil_div(load_a_time_ns * first_a_bytes, a_block_bytes) +
             ceil_div(load_b_time_ns * first_b_bytes, b_block_bytes) + first_dequant_ns);
        const int64_t sf_startup_time_ns = (ceil_div(load_a_time_ns * first_sfa_bytes, a_block_bytes) +
                                            ceil_div(load_b_time_ns * first_sfb_bytes, b_block_bytes));

        const int64_t prefetch_k = std::min<int64_t>(k, (c.num_l1_stages - 1) * c.block_k);
        const int64_t prefetch_compute_ns = ceil_div(prefetch_k * 2 * compute_m * compute_n * 1000, compute_mflops);
        const int64_t sf_overlap_time_ns =
            c.num_l1_sf_stages > 1 ? std::min(sf_startup_time_ns / num_waves, prefetch_compute_ns) : 0;
        const int64_t first_load_time_ns = first_stage_time_ns - (num_waves - 1) * sf_overlap_time_ns;
        return first_load_time_ns;
    }();

    // Derive the time to load A/B/SF from L1 to L0, this is overlapped with compute
    const int64_t l0_time_ns = [&]() {
        // Measure l0 reuse: when m,k or n,k is small, they can reside in L0
        const int num_l0a_loads = c.block_k <= c.mad_k * c.num_l0_stages ? 1 : block_n / c.mad_n;
        const int num_l0b_loads = block_n == c.mad_n && c.block_k <= c.mad_k * c.num_l0_stages ? 1 : block_m / c.mad_m;
        const int64_t num_l0_rows = num_waves * (block_m * num_l0a_loads + block_n * num_l0b_loads);
        const int64_t a_bytes = num_waves * block_m * num_l0a_loads * k * dtype.elem_bits / 8;
        const int64_t b_bytes =
            (dtype.elem_bits == 16 && c.resident_b ? 1 : num_waves) * block_n * num_l0b_loads * k * dtype.elem_bits / 8;

        // Measure L0 copy amplification, if the copy is not aligned to the transfer bytes, the bandwidth is wasted
        const int a_contiguous_bytes = (is_k_major(d.major_a) ? c.mad_m : c.mad_k) * hw.fractal_row_bytes;
        const int b_contiguous_bytes = (is_k_major(d.major_b) ? c.mad_n : c.mad_k) * hw.fractal_row_bytes;
        const int64_t ab_bytes = a_bytes * align(a_contiguous_bytes, hw.l1_to_l0_bytes_per_cycle) / a_contiguous_bytes +
                                 b_bytes * align(b_contiguous_bytes, hw.l1_to_l0_bytes_per_cycle) / b_contiguous_bytes;
        const int64_t sf_bytes = num_l0_rows * sf_row_bytes;

        const int64_t l0_time_ns = (ceil_div(ab_bytes * 1000, hw.l1_to_l0_bytes_per_cycle * hw.aic_clock_mhz) +
                                    ceil_div(sf_bytes * 1000, hw.l1_to_l0_sf_bytes_per_cycle * hw.aic_clock_mhz));
        return l0_time_ns;
    }();

    // Derive the compute-bound total time
    // TODO: add first_l0_load_ns and last_mte3_copy_ns
    const int64_t compute_bound_time_ns =
        first_load_time_ns + std::max(l0_time_ns, compute_time_ns + tail_memory_delay_ns);

    // Total loads include the first fill; the last K block still needs its MADs.
    // TODO: add last_mte3_copy_ns
    const int64_t last_k = k % c.block_k ? k % c.block_k : c.block_k;
    const int64_t last_compute_time_ns = ceil_div(last_k * compute_m * compute_n * 2 * 1000, compute_mflops);
    const int64_t memory_bound_time_ns = memory_time_ns + last_compute_time_ns;

    return std::max(compute_bound_time_ns, memory_bound_time_ns);
}

static int64_t get_gemm_cost(const GemmDesc& d, const GemmDtype& dtype, const GemmConfig& c)
{
    return get_gemm_cost(d, dtype, c, get_gemm_compute_cost(d, dtype, c.block_m, c.block_n));
}

static double get_mega_gate_cost(const GemmDesc& d, const GemmConfig& c, uint32_t num_topk, uint32_t num_shared_experts,
                                 bool simple_routing, uint32_t num_fixed_rows)
{
    const auto hw = get_hw_desc();
    const auto dtype = get_gemm_dtype(d);
    const uint32_t num_k_splits = d.num_groups;
    const uint32_t num_m_blocks = ceil_div(d.m, c.block_m), num_n_blocks = ceil_div(d.n, c.block_n);
    const uint32_t num_tasks_per_row = num_n_blocks * num_k_splits;
    const uint32_t num_waves = ceil_div(uint64_t(num_m_blocks) * num_tasks_per_row, uint64_t(d.num_cores));

    // AIC: the GEMM service plus the split-partial store.
    const int64_t gemm_ns = get_gemm_cost(d, dtype, c);
    const uint64_t partial_bytes = uint64_t(d.m) * d.n * num_k_splits * sizeof(float);
    const int64_t partial_write_ns = std::max(
        ceil_div(partial_bytes * 1000, uint64_t(hw.l0c_to_ub_bytes_per_cycle) * d.num_cores * hw.aic_clock_mhz),
        ceil_div(partial_bytes, uint64_t(hw.gm_bw_gbps)));
    const double aic_time_ns = double(gemm_ns + partial_write_ns);

    // AIV: per gate wave, one vector pass per packed column and batch, plus partial traffic.
    const uint32_t num_gate_waves = std::min(num_waves, num_m_blocks);
    const uint32_t num_local_tokens = ceil_div(d.m, 2 * d.num_cores * num_gate_waves);
    const uint32_t num_wave_tokens = std::min(d.m, ceil_div(d.num_cores, num_tasks_per_row) * c.block_m);
    const uint32_t num_rows = std::min(64u / num_k_splits, ceil_div(num_wave_tokens, 2 * d.num_cores));
    // Empirical column cost and fixed batch overhead in equivalent column passes.
    constexpr uint32_t kAivColumnCycles = 80, kAivBatchPasses = 10;
    const uint32_t num_physical_topk = num_topk + num_shared_experts;
    const uint32_t runtime_rows = std::min(num_rows, num_local_tokens);
    const uint32_t packed_rows =
        num_fixed_rows ? num_fixed_rows : get_num_packed_rows(runtime_rows, num_physical_topk, simple_routing);
    const uint32_t packed_width = uint32_t(hw.vector_reg_bytes / sizeof(float)) / packed_rows;
    const uint32_t num_columns = ceil_div(d.n, packed_width);
    const uint32_t num_batches = ceil_div(num_local_tokens, packed_rows);
    const double aiv_cycles = double(num_batches) * kAivColumnCycles * (kAivBatchPasses + num_columns);
    // Approximate AIV service by the larger vector or L2 bandwidth bound.
    const double aiv_vector_ns = aiv_cycles * 1000 / hw.aic_clock_mhz;
    const double aiv_traffic_ns =
        double(num_local_tokens) * d.n * num_k_splits * sizeof(float) * 2 * d.num_cores / hw.l2_bw_gbps;
    const double aiv_time_ns = std::max(aiv_vector_ns, aiv_traffic_ns) * num_gate_waves;

    // AIC and AIV pipeline over the gate waves; the last minor wave is exposed.
    return (std::max(aic_time_ns, aiv_time_ns) + std::min(aic_time_ns, aiv_time_ns) / num_gate_waves) / 1000;
}

static std::pair<GemmConfig, uint32_t> get_mega_gate_config(uint32_t m, uint32_t n, uint32_t k, uint32_t num_topk,
                                                            uint32_t num_shared_experts, bool simple_routing,
                                                            uint32_t num_fixed_rows, uint32_t cores)
{
    GemmDesc d{};
    d.m = m;
    d.n = n;
    d.num_cores = cores;
    d.outer_stride_a = d.outer_stride_b = k;
    const auto hw = get_hw_desc();
    const auto dtype = get_gemm_dtype(d);
    const uint32_t min_block_k = hw.l1_to_l0_bytes_per_cycle / sizeof(uint16_t);
    // The fitter permits two MAD tiles along one MN axis, with two L0 operand buffers.
    const uint32_t m_limit = std::min<uint32_t>(2 * L0ASizeBytes / (min_block_k * sizeof(uint16_t)), align(m, FRAC_MN));
    const uint32_t n_limit = 2 * L0BSizeBytes / (min_block_k * sizeof(uint16_t));
    GemmConfig config{};
    uint32_t num_best_k_splits = 1;
    double best_cost = std::numeric_limits<double>::infinity();
    // Keep split K aligned to the base K block and at least four base blocks long.
    uint32_t max_splits = 1;
    while (2 * max_splits <= d.num_cores and k % (2 * max_splits * min_block_k) == 0 and
           k / (2 * max_splits) >= 4 * min_block_k)
        max_splits *= 2;
    // A batch-independent partition preserves the order of floating-point accumulation.
    if (num_fixed_rows) max_splits = std::min(max_splits, 4u);
    for (uint32_t num_k_splits = num_fixed_rows ? max_splits : 1; num_k_splits <= max_splits; num_k_splits *= 2) {
        d.k = k / num_k_splits;
        d.num_groups = num_k_splits;
        d.outer_stride_d = n * num_k_splits;
        for (uint32_t block_m = FRAC_MN; block_m <= m_limit; block_m += FRAC_MN) {
            for (uint32_t block_n = FRAC_MN; block_n <= n_limit; block_n += FRAC_MN) {
                for (uint32_t block_k : {min_block_k, 2 * min_block_k}) {
                    GemmConfig candidate{};
                    if (!make_gemm_candidate(candidate, d, dtype, block_m, block_n, block_k)) continue;
                    const auto cost =
                        get_mega_gate_cost(d, candidate, num_topk, num_shared_experts, simple_routing, num_fixed_rows);
                    if (cost >= best_cost) continue;
                    best_cost = cost;
                    config = candidate;
                    num_best_k_splits = num_k_splits;
                }
            }
        }
    }
    return {config, num_best_k_splits};
}

static int width(uint32_t m, uint32_t n, uint32_t k, uint32_t t, uint32_t shared, bool simple, bool det)
{
    if (t + shared > 16) return 0;
    if (det) return 8;
    if (m <= 64) return 0;
    struct Cache {
        uint32_t m, n, k, t, shared;
        bool simple;
        int value;
    };
    static thread_local Cache last{};
    if (last.m == m && last.n == n && last.k == k && last.t == t && last.shared == shared && last.simple == simple)
        return last.value;
    const auto config = get_mega_gate_config(m, n, k, t, shared, simple, 0, 32u);
    if (!config.first.block_n) return -1;
    const uint32_t tasks = ceil_div(n, config.first.block_n) * config.second;
    const uint32_t wave = std::min(m, ceil_div(32u, tasks) * config.first.block_m);
    const uint32_t rows = std::min(64u / config.second, ceil_div(wave, 64u));
    const uint32_t packed = get_num_packed_rows(rows, t + shared, simple);
    last = {m, n, k, t, shared, simple, packed == 1 ? 0 : int(64 / packed)};
    return last.value;
}
}  // namespace OriginalRank
