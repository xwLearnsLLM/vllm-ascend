/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_deep_gemm.cpp
 * \brief Kernel entry of mHC (DeepGEMM) for arch35 (Ascend950 with 28, 32 or 36 Cube cores)
 *
 * The computation is the mega_mhc kernel of DeepGEMM-Ascend, kept under op_kernel/deep_gemm/.
 * It is compiled in the variants listed in op_host/arch35/mega_mhc_deep_gemm_variants.h, one
 * tiling key per variant, and the host tiling selects the variant for a call.
 *
 * The entry receives the tensors in the order of the operator definition
 * (op_host/fi_mega_mhc_deep_gemm.cpp), collects them into the argument structure of the
 * kernel together with the scalars of the tiling data, and calls the kernel.
 * x, residual, rmsnorm_weight, new_residual and y are BF16; the other tensors are FP32.
 * Ascend910B and Ascend910C are not supported by this entry: the kernel is written for the
 * mixed Cube/Vector cores of Ascend950.
 */

// The kernel itself uses only the C API of AscendC (through the headers of DeepGEMM). The
// wrapper that the op-package build generates around the entry uses the classes of the
// high-level interface, so its header has to be included here.
#include "kernel_operator.h"

#define DG_AOT_KERNEL 1
#include "arch35/mega_mhc_deep_gemm_tiling_key.h"
#include "arch35/mega_mhc_deep_gemm_tiling_data.h"
#include "deep_gemm/mega_mhc.hpp"

using namespace optiling;

namespace mega_mhc_deep_gemm {
namespace layout = deep_gemm::layout::mega_mhc;

// Preserve padding between adjacent H5120 specializations. The compact table has
// different section starts, so offsets must be measured again on the linked image.
#if defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 346
// Cube entries 340..345 shrink by 3288 bytes in total on CANN 9.2.0. The linker
// places every AIV after the Cube section, including the 28- and 32-core AIVs.
static_assert(kKernelVariants[340].aic_cores == 36 && kKernelVariants[340].hidden == 5120 &&
                  kKernelVariants[340].l1_coeff_stages == 2 && kKernelVariants[345].l1_coeff_stages == 3 &&
                  kKernelVariants[346].aic_cores == 36 && kKernelVariants[346].l1_coeff_stages == 4,
              "Recheck the 36-core Cube layout and downstream AIV offsets");
asm(".text\n.space 3288, 0");
#elif defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 213
// The three-stage residual path shortens Cube entry 212 by 384 bytes on CANN 9.2.0.
// Preserve the original addresses of the full-block and subsequent entries.
static_assert(kKernelVariants[212].aic_cores == 32 && kKernelVariants[212].hidden == 5120 &&
                  kKernelVariants[212].l1_coeff_stages == 8 && !kKernelVariants[212].full_m_blocks &&
                  kKernelVariants[212].residual_l2_mode == 4 && kKernelVariants[213].full_m_blocks,
              "Recheck the Cube layout for the H5120 partial chunk");
asm(".text\n.space 384, 0");
#elif defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 214
// The full-block pipeline shortens Cube entry 213 by 352 bytes on CANN 9.2.0.
static_assert(kKernelVariants[213].aic_cores == 32 && kKernelVariants[213].hidden == 5120 &&
                  kKernelVariants[213].l1_coeff_stages == 8 && kKernelVariants[213].full_m_blocks &&
                  kKernelVariants[213].residual_l2_mode == 4 && !kKernelVariants[214].full_m_blocks,
              "Recheck the Cube layout for the H5120 full chunk");
asm(".text\n.space 352, 0");
#elif defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 215
// Four residual slots shorten streamed partial entry 214 by 416 bytes on CANN 9.2.0.
static_assert(kKernelVariants[214].aic_cores == 32 && kKernelVariants[214].hidden == 5120 &&
                  kKernelVariants[214].keep_last_chunks == 2 && !kKernelVariants[214].full_m_blocks,
              "Recheck the streamed partial H5120 Cube layout");
asm(".text\n.space 416, 0");
#elif defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 216
// The streamed full-block schedule shortens Cube entry 215 by 264 bytes on CANN 9.2.0.
static_assert(kKernelVariants[215].aic_cores == 32 && kKernelVariants[215].hidden == 5120 &&
                  kKernelVariants[215].keep_last_chunks == 2 && kKernelVariants[215].full_m_blocks,
              "Recheck the streamed H5120 Cube layout");
asm(".text\n.space 264, 0");
#elif defined(__DAV_CUBE__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) &&                \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) &&                                     \
    (TILING_KEY_VAR == 185 || TILING_KEY_VAR == 187 || TILING_KEY_VAR == 188 || TILING_KEY_VAR == 190 || \
     TILING_KEY_VAR == 192 || TILING_KEY_VAR == 195 || TILING_KEY_VAR == 197 || TILING_KEY_VAR == 199)
// Keep the following Cube entries at their previous offsets after shortening the decode kernels.
static_assert(kKernelVariants[TILING_KEY_VAR - 1].aic_cores == 32 &&
                  kKernelVariants[TILING_KEY_VAR - 1].hidden == 5120 &&
                  kKernelVariants[TILING_KEY_VAR - 1].lanes_per_split == (TILING_KEY_VAR <= 192 ? 2 : 4),
              "Recheck the Cube layout after the small H5120 decode variants");
#if TILING_KEY_VAR == 185 || TILING_KEY_VAR == 187 || TILING_KEY_VAR >= 195
asm(".text\n.space 16, 0");
#elif TILING_KEY_VAR == 188
asm(".text\n.space 40, 0");
#else
asm(".text\n.space 48, 0");
#endif
#elif defined(__DAV_VEC__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 201
static_assert(kKernelVariants[200].aic_cores == 32 && kKernelVariants[200].hidden == 5120 &&
                  kKernelVariants[200].l1_coeff_stages == 3 && !kKernelVariants[200].full_m_blocks &&
                  kKernelVariants[201].aic_cores == 32 && kKernelVariants[201].hidden == 5120 &&
                  kKernelVariants[201].l1_coeff_stages == 3 && kKernelVariants[201].full_m_blocks,
              "Recheck the AIV layout for the H5120 two-wave variants");
asm(".text\n.space 1024, 0");
#elif defined(__DAV_VEC__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && (TILING_KEY_VAR == 206 || TILING_KEY_VAR == 210)
// The four- and five-stage variants shrink by 3328 bytes after alignment. The next
// pair of stages saves the same amount. Restore the start of each pair to keep the
// subsequent variants at their original offsets. See tools/check_mega_mhc_aot_layout.py.
static_assert(kKernelVariants[TILING_KEY_VAR].aic_cores == 32 && kKernelVariants[TILING_KEY_VAR].hidden == 5120 &&
                  kKernelVariants[TILING_KEY_VAR].l1_coeff_stages == (TILING_KEY_VAR == 206 ? 6 : 8) &&
                  !kKernelVariants[TILING_KEY_VAR].full_m_blocks,
              "Recheck the AIV layout for the H5120 multi-wave variants");
asm(".text\n.space 3328, 0");
#elif defined(__DAV_VEC__) && __NPU_ARCH__ == 3510 && defined(ASC_DEVKIT_VERSION_NUM) && \
    ASC_DEVKIT_VERSION_NUM == 90200000 && defined(TILING_KEY_VAR) && TILING_KEY_VAR == 211
// The partial eight-stage path saves 1 KiB. Keep the full path and all later variants in place.
static_assert(kKernelVariants[210].aic_cores == 32 && kKernelVariants[210].hidden == 5120 &&
                  kKernelVariants[210].l1_coeff_stages == 8 && !kKernelVariants[210].full_m_blocks &&
                  kKernelVariants[210].residual_l2_mode == 0 && kKernelVariants[211].full_m_blocks,
              "Recheck the AIV layout for the H5120 eight-stage variants");
asm(".text\n.space 1024, 0");
#endif

// Calls the kernel of one variant. The template arguments follow the declaration of
// mega_mhc_kernel; the ones that are the same for every variant are written out here.
template <uint32_t kVariantId>
__aicore__ inline void RunVariant(const layout::KernelArgs& kernel_args)
{
    if constexpr (kVariantId < kNumKernelVariants) {
        constexpr KernelVariant variant = kKernelVariants[kVariantId];
        constexpr bool static_tail = kVariantId >= kFirstWideTailVariant && !variant.full_m_blocks;
        constexpr bool wide_tail = static_tail && variant.block_m == 32;
        constexpr bool dynamic_m = variant.hidden != 5120 && !variant.full_m_blocks && !static_tail;
        static_assert(!static_tail || wide_tail ||
                      (variant.aic_cores == 32 && variant.lanes_per_split == 4 && variant.hidden == 2048 &&
                       variant.block_m == 16 && variant.l1_coeff_stages == 3 && variant.mix_on_tail_aivs));
        static_assert(!wide_tail ||
                      (variant.aic_cores == 32 && variant.lanes_per_split == 4 && variant.block_m == 32 &&
                       !variant.full_m_blocks && variant.l1_coeff_stages >= 3 && variant.l1_coeff_stages <= 7 &&
                       (variant.hidden == 4096 || variant.hidden == 6144 || variant.hidden == 7168)));
        deep_gemm::mega_mhc::mega_mhc_kernel<
            variant.aic_cores, variant.lanes_per_split, layout::kNumRoutes * variant.hidden, variant.norm_block_h,
            variant.l1_coeff_stages,
            true,  // the scale factors of the FP8 output are row-major
            true,  // store y as BF16
            true,  // store y as FP8 with its scale factors
            variant.epilogue_block_m, variant.mix_on_tail_aivs, variant.block_m,
            false,  // Norm/Quant is not split over the AIVs of a block
            variant.full_m_blocks, variant.keep_last_chunks, variant.residual_l2_mode, variant.x_l2_mode,
            false,  // the narrow third-wave FN window is JIT-only
            dynamic_m>(kernel_args);
    }
}
}  // namespace mega_mhc_deep_gemm

template <uint32_t variant>
__global__ __aicore__ void fi_mega_mhc_deep_gemm(GM_ADDR x, GM_ADDR residual, GM_ADDR previous_mix, GM_ADDR post_mix,
                                                 GM_ADDR comb_res_mix, GM_ADDR fn, GM_ADDR mix_scales,
                                                 GM_ADDR mix_bases, GM_ADDR rmsnorm_weight, GM_ADDR new_residual,
                                                 GM_ADDR new_post_mix, GM_ADDR new_comb_res_mix, GM_ADDR y,
                                                 GM_ADDR new_previous_mix, GM_ADDR y_fp8, GM_ADDR y_sf,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MegaMhcDeepGemmTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    const uint32_t hidden = tilingData.hidden;
    const uint32_t routes = mega_mhc_deep_gemm::layout::kNumRoutes;
    const uint32_t mix_rows = mega_mhc_deep_gemm::layout::kNumHCOutputs;
    const auto address = [](GM_ADDR tensor) { return reinterpret_cast<uintptr_t>(tensor); };

    // The tensors are contiguous; a stride is the distance between two rows in elements. The scale
    // factors of y are row-major with the stride of a row. The workspace pointer of the entry
    // covers the CANN-owned system workspace first; the part of the kernel comes after it.
    mega_mhc_deep_gemm::layout::KernelArgs kernel_args{
        .gm_residual = {routes * hidden, address(residual)},
        .gm_fn = {routes * hidden, address(fn)},
        .workspace = reinterpret_cast<__gm__ float*>(AscendC::GetUserWorkspace(workspace)),
        .norm_args =
            {
                .shape_m = tilingData.tokens,
                .weight = {hidden, address(rmsnorm_weight)},
                .new_residual = {routes * hidden, address(new_residual)},
                .eps = tilingData.rmsnormEps,
                .scale = tilingData.rmsnormScale,
                .y_bf16 = {hidden, address(y)},
                .y_fp8 = {hidden, address(y_fp8)},
                .y_sf = {hidden / 64, address(y_sf)},
                .y_sf_stride = hidden / 64,
            },
        .gm_layer_input = {hidden, address(x)},
        .gm_shifted_prev_mix = {routes, address(previous_mix)},
        .gm_post_mix = {routes, address(post_mix)},
        .gm_comb_res_mix = {routes, address(comb_res_mix), routes * routes},
        .mix_args =
            {
                .scales = {3, address(mix_scales)},
                .bases = {mix_rows, address(mix_bases)},
                .new_prev_mix = {routes, address(new_previous_mix)},
                .new_post_mix = {routes, address(new_post_mix)},
                .new_comb_res_mix = {routes, address(new_comb_res_mix), routes * routes},
                .hc_norm_eps = tilingData.hcNormEps,
                .hc_pre_eps = tilingData.hcPreEps,
                .hc_post_scale = tilingData.hcPostScale,
                .sinkhorn_eps = tilingData.sinkhornEps,
                .num_sinkhorn_iters = tilingData.sinkhornIters,
            },
    };

    mega_mhc_deep_gemm::RunVariant<variant>(kernel_args);
}
