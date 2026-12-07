#include "kernel_operator.h"

#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
#error "INT8 paged QuantFlashAttn requires arch22"
#endif

#include "arch22/quant_flash_attn_template_tiling_key_arch22.h"
#include "arch22/quant_flash_attn_entry_arch22.h"

template <uint8_t inOutLayoutType, uint16_t rawConfig, uint8_t quantMode, bool hasAttenMask, uint8_t kvLayoutType,
          bool isFd, bool hasVTail>
__global__ __aicore__ void fi_quant_flash_attn_int8(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR qDescale,
                                                    GM_ADDR kDescale, GM_ADDR vDescale, GM_ADDR blockTable,
                                                    GM_ADDR pScale, GM_ADDR cuSeqlensQ, GM_ADDR sequsedQ,
                                                    GM_ADDR sequsedKv, GM_ADDR metadata, GM_ADDR output, GM_ADDR lse,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::QfaLaunchTilingPayload);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    quant_flash_attn_decode<rawConfig>(query, key, value, qDescale, kDescale, vDescale, blockTable, pScale, cuSeqlensQ,
                                       nullptr, sequsedQ, sequsedKv, nullptr, nullptr, metadata, nullptr, nullptr,
                                       nullptr, output, lse, workspace, tiling);
}
