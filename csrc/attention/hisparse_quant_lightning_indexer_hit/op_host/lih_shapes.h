// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/qli_v2_contract.h"
#include "../op_kernel/lih_tiling.h"
#include <cstddef>

namespace qlih::demand {
enum Input : size_t {
    WEIGHTS, QUERY_SCALE, QUERY, KEY_SCALE, KEY, INDEX_TABLE,
    QUERY_ENDS, KEY_LENGTHS, VALID_ROWS, SLOTS, EMPTY_SLOTS, META, INPUT_COUNT
};
enum Output : size_t {
    SCORE_KEYS, TOPK_SRC, TOPK_DST, TOPK_COUNTS, MISS_SRC, MISS_DST, MISS_COUNTS, OUTPUT_COUNT
};
} // namespace qlih::demand
