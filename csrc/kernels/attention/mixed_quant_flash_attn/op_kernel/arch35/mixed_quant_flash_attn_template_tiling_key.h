/* Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under CANN Open Software License Agreement v2.0. */
#ifndef FLASHINFER_MIXED_QUANT_FLASH_ATTN_TEMPLATE_TILING_KEY_H
#define FLASHINFER_MIXED_QUANT_FLASH_ATTN_TEMPLATE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "mixed_quant_flash_attn_tiling_data.h"

ASCENDC_TPL_ARGS_DECL(FiMixedQuantFlashAttn,
                      ASCENDC_TPL_UINT_DECL(Config, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            Config_S1Aligned16_S2Aligned512_DAligned128_DVAligned128,
                                            Config_S1Aligned32_S2Aligned512_DAligned128_DVAligned128,
                                            Config_S1Aligned16_S2Aligned256_DAligned256_DVAligned256,
                                            Config_S1Aligned32_S2Aligned256_DAligned256_DVAligned256),
                      ASCENDC_TPL_BOOL_DECL(HasMask, 0, 1),
                      ASCENDC_TPL_UINT_DECL(KvLayoutType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                      ASCENDC_TPL_BOOL_DECL(IsFd, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                                          Config_S1Aligned16_S2Aligned512_DAligned128_DVAligned128,
                                                          Config_S1Aligned32_S2Aligned512_DAligned128_DVAligned128,
                                                          Config_S1Aligned16_S2Aligned256_DAligned256_DVAligned256,
                                                          Config_S1Aligned32_S2Aligned256_DAligned256_DVAligned256),
                                     ASCENDC_TPL_BOOL_SEL(HasMask, 0, 1),
                                     ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                                     ASCENDC_TPL_BOOL_SEL(IsFd, 0, 1),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(mixed_quant_flash_attn::MixedQuantFlashAttnTiling)));

#endif
