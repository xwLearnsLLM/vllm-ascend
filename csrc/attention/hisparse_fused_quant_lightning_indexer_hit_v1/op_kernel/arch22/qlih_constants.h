/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */

#ifndef VLLM_QLIH_ARCH22_CONSTANTS_H
#define VLLM_QLIH_ARCH22_CONSTANTS_H

#include <cstdint>
#include "../qli_v2_contract.h"

namespace QlihArch22Config {

constexpr uint32_t TOPK = qlih_v1::TOPK;
constexpr uint32_t CACHE_BLOCK_SIZE = qlih_v1::BLOCK_SIZE;
constexpr uint32_t MIN_CONTIGUOUS_KV_BLOCK_SIZE = 64U;
constexpr uint32_t MAX_ROUTES = qlih_v1::MAX_ROUTES;
constexpr uint32_t MAX_CACHE_TOKENS = qlih_v1::MAX_HOT_TOKENS;

constexpr int32_t REQUEST_STATE_NON_OFFLOAD = -3;
constexpr int32_t REQUEST_STATE_FIRST_DECODE = -2;
constexpr int32_t REQUEST_STATE_STEADY = -1;
constexpr int32_t REQUEST_STATE_MIXED_STEADY = -4;
constexpr int32_t REQUEST_STATE_MIXED_FIRST_FILL = -5;

}  // namespace QlihArch22Config

#endif  // VLLM_QLIH_ARCH22_CONSTANTS_H
