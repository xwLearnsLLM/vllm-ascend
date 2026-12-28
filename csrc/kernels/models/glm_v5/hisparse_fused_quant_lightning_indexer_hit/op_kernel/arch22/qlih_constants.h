/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */

#ifndef VLLM_QLIH_ARCH22_CONSTANTS_H
#define VLLM_QLIH_ARCH22_CONSTANTS_H

#include <cstdint>
#include "../qlih_contract.h"

namespace QlihArch22Config {

constexpr uint32_t TOPK = qlih::TOPK;
constexpr uint32_t CACHE_BLOCK_SIZE = qlih::BLOCK_SIZE;
constexpr uint32_t MAX_ROUTES = qlih::MAX_ROUTES;
}  // namespace QlihArch22Config

#endif  // VLLM_QLIH_ARCH22_CONSTANTS_H
