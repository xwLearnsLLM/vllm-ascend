// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_CONTRACT_H
#define VLLM_HISPARSE_QLIH_QLI_V2_CONTRACT_H

#include <cstdint>
namespace qlih_v1 {

constexpr int64_t TOPK = 2048;
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t HEAD_DIM = 128;
// The score tile and the small-union fast path stay four rows wide.
constexpr int64_t SMALL_ROUTES = 4;
constexpr int64_t MAX_ROUTES = 14;
// A flattened A5 score schedule may place one fragment on each side of
// an inter-request boundary. Reserve up to two partial slots per core.
constexpr uint32_t A5_GLOBAL_MAX_CORES = 64U;
constexpr uint32_t A5_GLOBAL_MIN_TOKENS = 64U * 1024U;
constexpr uint32_t A5_GLOBAL_SLOT_MULTIPLIER = 2U;
constexpr int PLAN_CAPACITY = 32768;
constexpr int MAX_HOT_TOKENS = 32640;
// LIM compact-sort cutoff, counted before cross-route deduplication.
constexpr int COMPACT_MISSES = 4096;
constexpr int CANDIDATE_COUNT = 1024;
constexpr int STATE_WIDTH = 4;
constexpr int SNAPSHOT_WIDTH = 8;
constexpr int HOT_KEY_FLAG = 1 << SMALL_ROUTES;
constexpr int64_t REQUEST_ROUTE_LIMIT = SMALL_ROUTES;
constexpr uint64_t UB_BYTES = 216U * 1024U;
constexpr int64_t MIX_AIV_PER_AIC = 2;
constexpr int64_t FILL_TILE_TOKENS = 16384;
constexpr int64_t ALIGNMENT_BYTES = 32;
constexpr int64_t VECTOR_BYTES = 256;
constexpr int64_t VECTOR_U16_LANES = 128;
constexpr int64_t VECTOR_U32_LANES = 64;
constexpr int64_t CUBE_TILE_ROWS = 16;
} // namespace qlih_v1
#endif
