/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//
// Ported from nanovllm-DSA-offload @ 4235e004 (branch origin/ops_copysfa_c8_hisparse).
// Source path: csrc/src/hisparse_fused_scatter_copy_quant_sparse_flash_attention/reference/
//   op_kernel/hisparse_template_tiling_key.h
// One tiling key selects the generic, split-head or specialized Ascend950 pipeline.

/*!
 * \file hisparse_template_tiling_key.h
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_TEMPLATE_TILING_KEY_H
#define HISPARSE_QUANT_SFA_TEMPLATE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(HisparseFusedScatterCopyQuantSparseFlashAttention,
                      ASCENDC_TPL_UINT_DECL(ROUTE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(ROUTE, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3)));

#endif
