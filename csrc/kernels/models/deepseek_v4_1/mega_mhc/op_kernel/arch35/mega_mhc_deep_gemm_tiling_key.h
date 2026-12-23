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
 * \file mega_mhc_deep_gemm_tiling_key.h
 * \brief TilingKey template argument of mHC (DeepGEMM) for arch35
 *
 * The key is the index of one compiled kernel variant in the table
 * op_host/arch35/mega_mhc_deep_gemm_variants.h. The entry of the kernel is the template
 * fi_mega_mhc_deep_gemm<variant>; the host tiling selects the index with
 * ASCENDC_TPL_SEL_PARAM. Do not use the TILING_KEY_IS macros: the entry dispatches with
 * if constexpr on the template argument. The argument is declared as a range of nine bits, which
 * the table of the variants has to fit in.
 */

#ifndef __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__
#define __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"
#include "arch35/mega_mhc_deep_gemm_variants.h"

// CANN names the widths of one, two, four and eight bits; the key needs nine for the table
#ifndef ASCENDC_TPL_9_BW
#define ASCENDC_TPL_9_BW 9
#endif

// Select only the keys populated by the generator.
#define MEGA_MHC_DEEP_GEMM_VARIANT_MAX 438U

// Keep the compiled range synchronized with the generated table.
static_assert(mega_mhc_deep_gemm::kNumKernelVariants == MEGA_MHC_DEEP_GEMM_VARIANT_MAX + 1U,
              "the variant table and the tiling key range must match");

ASCENDC_TPL_ARGS_DECL(FiMegaMhcDeepGemm,
                      ASCENDC_TPL_UINT_DECL(Variant, ASCENDC_TPL_9_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 438));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Variant, ASCENDC_TPL_UI_RANGE, 1, 0, 438)), );

#endif  // __MEGA_MHC_DEEP_GEMM_TILING_KEY_H__
