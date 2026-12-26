// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_QLIH_CONTRACT_H
#define VLLM_QLIH_CONTRACT_H

#include <cstdint>
namespace qlih {

constexpr int64_t TOPK = 2048;
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t HEAD_DIM = 128;
// The score tile and the small-union fast path stay four rows wide.
constexpr int64_t SMALL_ROUTES = 4;
constexpr int64_t MAX_ROUTES = 14;
constexpr int PLAN_CAPACITY = 32768;
namespace demand {
#ifdef VLLM_HISPARSE_POOL_SCORES
constexpr bool POOL_SCORES = true;
#else
constexpr bool POOL_SCORES = false;
#endif
constexpr int MAX_HOT_SLOTS = 1 << 15;
constexpr int MAX_SOURCE_TOKENS = 1 << 21;
constexpr int MAX_KV_BLOCK_SIZE = 4096;
constexpr int16_t RESIDENT_SLOT = -1;
constexpr int16_t MISS_SLOT = -2;
enum MetaField : int { POOL_ROW, HOT_CAPACITY, FREE_COUNT, QUERY_COUNT, SEQ_LENGTH, OFFLOAD_COUNT, META_WIDTH };
static_assert(MAX_HOT_SLOTS <= PLAN_CAPACITY);
} // namespace demand
// LIM compact-sort cutoff, counted before cross-route deduplication.
constexpr int COMPACT_MISSES = 4096;
constexpr int64_t ALIGNMENT_BYTES = 32;
} // namespace qlih
#endif
