// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../qlih_contract.h"

namespace qlih {
constexpr uint32_t A5_GLOBAL_MAX_CORES = 64U;
constexpr uint32_t A5_GLOBAL_MIN_TOKENS = 64U * 1024U;
constexpr uint32_t A5_GLOBAL_SLOT_MULTIPLIER = 2U;
constexpr int64_t REQUEST_ROUTE_LIMIT = SMALL_ROUTES;
constexpr int64_t FILL_TILE_TOKENS = 16384;
constexpr uint64_t UB_BYTES = 216U * 1024U;
constexpr int64_t MIX_AIV_PER_AIC = 2;
constexpr int64_t VECTOR_BYTES = 256;
constexpr int64_t VECTOR_U16_LANES = 128;
constexpr int64_t VECTOR_U32_LANES = 64;
constexpr int64_t CUBE_TILE_ROWS = 16;
}  // namespace qlih
