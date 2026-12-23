// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include "../../aclnn_torch_adapter/hisparse_op_api.h"

#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "qlih_input_checks.h"

namespace hisparse_split {

inline void check_tensor(const at::Tensor& tensor, const c10::Device& device,
                         at::IntArrayRef shape, const char* name,
                         at::ScalarType dtype = at::kInt) {
  TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                  tensor.is_contiguous() && tensor.sizes() == shape,
              name, " must be contiguous ", dtype, " ", shape, " on ", device, ".");
}

// Neither dispatch path reads device data. The worker validates logical row
// lengths and epochs, including when running under graph capture.
inline void check_state(const c10::Device& device, int64_t batch, int64_t pool,
                        int64_t capacity, const at::Tensor& snapshot,
                        const at::Tensor& score_keys, const at::Tensor& used_slot_bitmap,
                        const at::Tensor& row_state, const at::Tensor& evict_slots,
                        const at::Tensor& evict_counts, bool demand = false) {
  TORCH_CHECK(device.is_privateuseone() || device.is_meta(),
              "QLIH and FE require NPU or Meta tensors.");
  TORCH_CHECK(batch > 0 && batch <= INT32_MAX / qlih::MAX_ROUTES &&
                  pool > 0 && pool <= INT32_MAX && capacity > 0 &&
                  capacity <= qlih::MAX_SOURCE && capacity % qlih::BLOCK_SIZE == 0,
              "Invalid batch, pool size or source capacity.");
  TORCH_CHECK(used_slot_bitmap.dim() == 2 && used_slot_bitmap.size(1) > 0 &&
                  used_slot_bitmap.size(1) <= qlih::MAX_PLAN / 32,
              "used_slot_bitmap must have between 1 and 1024 words per row.");
  check_tensor(used_slot_bitmap, device, {pool, used_slot_bitmap.size(1)}, "used_slot_bitmap");
  check_tensor(snapshot, device, {batch, 8}, "snapshot");
  TORCH_CHECK(score_keys.dim() == 3 && score_keys.size(1) >= qlih::SMALL_ROUTES &&
                  score_keys.size(1) <= qlih::MAX_ROUTES,
              "score_keys must have shape [B, R, S] with 4 <= R <= 14.");
  check_tensor(score_keys, device, {batch, score_keys.size(1), capacity},
               "score_keys", at::ScalarType::UInt16);
  check_tensor(row_state, device, {pool, 4}, "row_state");
  check_tensor(evict_slots, device, {pool, demand ? used_slot_bitmap.size(1) * 32 : 1024}, "evict_slots");
  check_tensor(evict_counts, device, {pool}, "evict_counts");
}

template <bool Meta>
void hit(const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
         const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
         const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
         int64_t kv_block_size, int64_t resident_hot_block_null_value,
         const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
         const at::Tensor& actual_seq_lengths_query, const at::Tensor& actual_seq_lengths_key,
         const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
         const at::Tensor& req_pool_entries, const at::Tensor& cache_slots_pool,
         const at::Tensor& req_epochs, const at::Tensor& row_state,
         const at::Tensor& evict_slots, const at::Tensor& evict_counts,
         at::Tensor used_slot_bitmap, at::Tensor score_keys, at::Tensor snapshot,
         at::Tensor topk_src_ids, at::Tensor topk_dst_slots, at::Tensor topk_miss_counts,
         at::Tensor miss_src_ids, at::Tensor miss_dst_slots, at::Tensor miss_counts,
         const std::optional<at::Tensor>& slot_src_pool) {
  [[maybe_unused]] const auto strides = qlih::CheckInputs(
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, kv_block_size, resident_hot_block_null_value,
      resident_block_table, hot_block_table, actual_seq_lengths_query, actual_seq_lengths_key,
      num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
  const auto device = query.device();
  const auto batch = index_block_table.size(0);
  const bool demand = cache_slots_pool.scalar_type() == at::kShort;
  TORCH_CHECK(!demand || (batch == cache_slots_pool.size(0) && !slot_src_pool && req_epochs.numel() >= batch &&
                          score_keys.dim() == 3 && score_keys.size(1) == qlih::SMALL_ROUTES),
              "A5 demand fill expects batch-local slots, four score rows, and no reverse pool.");
  check_state(device, batch, cache_slots_pool.size(0), cache_slots_pool.size(1),
              snapshot, score_keys, used_slot_bitmap, row_state, evict_slots, evict_counts, demand);
  const int64_t score_routes = score_keys.size(1);
  TORCH_CHECK(query.size(0) <= batch * score_routes, "QLIH query count exceeds score_keys route capacity.");
  // vLLM passes a pool-indexed vector with one extra scratch row. The
  // standalone interface accepts a batch-indexed vector of exactly B entries.
  const auto pool = demand ? req_epochs.numel() : cache_slots_pool.size(0);
  check_tensor(req_epochs, device, {pool > batch && req_epochs.numel() == pool ? pool : batch}, "req_epochs");
  if (slot_src_pool) {
    check_tensor(*slot_src_pool, device,
                 {cache_slots_pool.size(0), used_slot_bitmap.size(1) * 32}, "slot_src_pool");
  }
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    // The fixed ACLNN signature uses the read-only [P,4] state as a marker
    // for legacy calls. Every actual reverse map has at least 32 columns.
    // Preserve the existing ACL int32 ABI without a conversion kernel.
    const auto forward = demand ? cache_slots_pool.view(at::kInt) : cache_slots_pool;
    const auto& reverse_input = slot_src_pool ? *slot_src_pool : row_state;
    auto keepalive = std::make_tuple(
        index_weights, query_dequant_scale, query, index_key_dequant_scale,
        index_key_cache, index_block_table, resident_block_table, hot_block_table,
        actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows, is_first_fill,
        req_pool_entries, forward, req_epochs, row_state, evict_slots,
        evict_counts, used_slot_bitmap, reverse_input, score_keys, snapshot, topk_src_ids,
        topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
    // Previous usage is read before overwriting the same bitmap. No other
    // persistent state is modified until FE consumes this step's plan.
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseFusedQuantLightningIndexerHit");
    launch(keepalive,
        index_weights, query_dequant_scale, query, index_key_dequant_scale,
        index_key_cache, index_block_table, resident_block_table, hot_block_table,
        actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows, is_first_fill,
        req_pool_entries, forward, req_epochs, row_state, evict_slots,
        evict_counts, used_slot_bitmap, reverse_input, kv_block_size, resident_hot_block_null_value,
        strides.key, strides.scale, strides.weight, score_routes,
        used_slot_bitmap, score_keys, snapshot, topk_src_ids, topk_dst_slots,
        topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
  }
}

template <bool Meta>
void find_evict(const at::Tensor& snapshot, const at::Tensor& score_keys,
                const at::Tensor& used_slot_bitmap, const at::Tensor& miss_src_ids,
                const at::Tensor& miss_dst_slots, const at::Tensor& miss_counts,
                at::Tensor cache_slots_pool, at::Tensor slot_src_pool,
                at::Tensor row_state, at::Tensor evict_slots, at::Tensor evict_counts) {
  TORCH_CHECK(snapshot.dim() == 2 && cache_slots_pool.dim() == 2,
              "snapshot and cache_slots_pool must have rank two.");
  const auto device = snapshot.device();
  const auto batch = snapshot.size(0);
  const auto pool = cache_slots_pool.size(0);
  const auto capacity = cache_slots_pool.size(1);
  check_state(device, batch, pool, capacity, snapshot, score_keys,
              used_slot_bitmap, row_state, evict_slots, evict_counts);
  check_tensor(cache_slots_pool, device, {pool, capacity}, "cache_slots_pool");
  check_tensor(slot_src_pool, device, {pool, used_slot_bitmap.size(1) * 32}, "slot_src_pool");
  check_tensor(miss_src_ids, device, {batch, qlih::MAX_PLAN}, "miss_src_ids");
  check_tensor(miss_dst_slots, device, {batch, qlih::MAX_PLAN}, "miss_dst_slots");
  check_tensor(miss_counts, device, {batch}, "miss_counts");
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keepalive = std::make_tuple(
        snapshot, score_keys, used_slot_bitmap, miss_src_ids, miss_dst_slots,
        miss_counts, cache_slots_pool, slot_src_pool, row_state, evict_slots, evict_counts);
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseFindEvict");
    launch(keepalive,
        snapshot, score_keys, used_slot_bitmap, miss_src_ids, miss_dst_slots,
        miss_counts, cache_slots_pool, slot_src_pool, row_state, evict_slots, evict_counts);
  }
}

template <bool Meta>
void commit(const at::Tensor& snapshot, const at::Tensor& scores, const at::Tensor& src,
            const at::Tensor& dst, const at::Tensor& counts, const at::Tensor& source,
            const at::Tensor& inverse, at::Tensor tags, at::Tensor empty, int64_t reserve) {
  const auto device = snapshot.device();
  const auto batch = snapshot.size(0);
  TORCH_CHECK(batch > 0 && reserve >= 0 && reserve <= 32640 && tags.dim() == 2 &&
              tags.size(0) >= batch && tags.size(1) <= qlih::MAX_PLAN, "Invalid FE batch, tags or reserve");
  check_tensor(snapshot, device, {batch, 8}, "snapshot");
  check_tensor(scores, device, {batch, 4, scores.size(2)}, "scores", at::ScalarType::UInt16);
  check_tensor(src, device, {batch, qlih::MAX_PLAN}, "miss_src_ids");
  check_tensor(dst, device, {batch, qlih::MAX_PLAN}, "miss_dst_slots");
  check_tensor(counts, device, {batch}, "miss_counts");
  check_tensor(source, device, {batch, source.size(1)}, "source");
  check_tensor(inverse, device, {batch, inverse.size(1)}, "inverse");
  check_tensor(tags, device, {tags.size(0), tags.size(1)}, "tags");
  check_tensor(empty, device, {batch, tags.size(1)}, "empty");
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keepalive = std::make_tuple(snapshot, scores, src, dst, counts, source, inverse, tags, empty);
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseFindEvictDemand");
    launch(keepalive, snapshot, scores, src, dst, counts, source, inverse, tags, empty, reserve);
  }
}
}  // namespace hisparse_split

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "hisparse_fused_quant_lightning_indexer_hit(Tensor index_weights,"
      " Tensor query_dequant_scale, Tensor query,"
      " Tensor index_key_dequant_scale, Tensor index_key_cache,"
      " Tensor index_block_table, int kv_block_size, int resident_hot_block_null_value,"
      " Tensor resident_block_table, Tensor hot_block_table, Tensor actual_seq_lengths_query,"
      " Tensor actual_seq_lengths_key, Tensor num_valid_rows, Tensor is_first_fill,"
      " Tensor req_pool_entries, Tensor cache_slots_pool, Tensor req_epochs,"
      " Tensor row_state, Tensor evict_slots, Tensor evict_counts,"
      " Tensor(a!) used_slot_bitmap, Tensor(b!) score_keys, Tensor(c!) snapshot,"
      " Tensor(d!) topk_src_ids, Tensor(e!) topk_dst_slots, Tensor(f!) topk_miss_counts,"
      " Tensor(g!) miss_src_ids, Tensor(h!) miss_dst_slots, Tensor(i!) miss_counts,"
      " Tensor? slot_src_pool=None) -> ()");
  ops.def(
      "hisparse_find_evict(Tensor snapshot, Tensor score_keys, Tensor used_slot_bitmap,"
      " Tensor miss_src_ids, Tensor miss_dst_slots, Tensor miss_counts,"
      " Tensor(a!) cache_slots_pool, Tensor(b!) slot_src_pool, Tensor(c!) row_state,"
      " Tensor(d!) evict_slots, Tensor(e!) evict_counts) -> ()");
  ops.def("hisparse_find_evict.demand(Tensor snapshot, Tensor scores, Tensor src, Tensor dst,"
          " Tensor counts, Tensor source, Tensor inverse, Tensor(a!) tags, Tensor(b!) empty, int reserve) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_split::hit<false>);
  ops.impl("hisparse_find_evict", &hisparse_split::find_evict<false>);
  ops.impl("hisparse_find_evict.demand", &hisparse_split::commit<false>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_split::hit<true>);
  ops.impl("hisparse_find_evict", &hisparse_split::find_evict<true>);
  ops.impl("hisparse_find_evict.demand", &hisparse_split::commit<true>);
}
