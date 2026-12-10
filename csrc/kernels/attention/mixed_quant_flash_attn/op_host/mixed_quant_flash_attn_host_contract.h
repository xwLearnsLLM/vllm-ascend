#ifndef FLASHINFER_MIXED_QUANT_FLASH_ATTN_HOST_CONTRACT_H
#define FLASHINFER_MIXED_QUANT_FLASH_ATTN_HOST_CONTRACT_H

#include "graph/types.h"

namespace mixed_quant_flash_attn_host {
constexpr auto kE2M1 = ge::DT_FLOAT4_E2M1;
constexpr auto kE8M0 = ge::DT_FLOAT8_E8M0;
enum Input { Q, K, V, KScale, VScale, PageTable, CuQ, UsedKv, UsedQ, AttnMask, Metadata };
enum Attribute { SoftmaxScale, MaskMode, MaxQ, MaxKv, Layout, ReturnLse };
}  // namespace mixed_quant_flash_attn_host

#endif
