/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_FLASH_ATTN_TEMPLATE_TILING_KEY_ARCH22_H_
#define QUANT_FLASH_ATTN_TEMPLATE_TILING_KEY_ARCH22_H_

#include "ascendc/host_api/tiling/template_argument.h"
#include "quant_flash_attn_tiling_data_int8.h"
#include "quant_flash_attn_a8_c8_kernel_tiling.h"

// Preserve the seven-field ABI. Config uses 10 bits (pipeline, window and LSE), quant mode 5 bits,
// and KV layout 2 bits. Each unsigned field declares one inclusive range from zero to its bit-width limit.
ASCENDC_TPL_ARGS_DECL(FiQuantFlashAttnInt8,
                      ASCENDC_TPL_UINT_DECL(InOutLayoutType, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 255),
                      ASCENDC_TPL_UINT_DECL(Config, 10, ASCENDC_TPL_UI_RANGE, 1, 0, 1023),
                      ASCENDC_TPL_UINT_DECL(QuantMode, 5, ASCENDC_TPL_UI_RANGE, 1, 0, 31),
                      ASCENDC_TPL_BOOL_DECL(HasAttenMask, 0, 1),
                      ASCENDC_TPL_UINT_DECL(KvLayoutType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 3),
                      ASCENDC_TPL_BOOL_DECL(IsFd, 0, 1), ASCENDC_TPL_BOOL_DECL(HasVTail, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, QFA_INT8_TPL_TND),
                                     ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, 3, 4, 5, 6, 7, 8, 11, 12, 14),
                                     ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_INT8_QUANT_MODE),
                                     ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0),
                                     ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST,
                                                          QFA_INT8_TPL_PAGED_KV_LAYOUT),
                                     ASCENDC_TPL_BOOL_SEL(IsFd, 0), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QfaLaunchTilingPayload)));
#endif
