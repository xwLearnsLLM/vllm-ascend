// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "../../aclnn_torch_adapter/hisparse_op_api.h"
#include "hisparse_fused_quant_lightning_indexer_hit_torch_adpt.h"
#include "../hisparse_post_qlih/hisparse_post_qlih_torch_adpt.h"

#include "../hisparse_fused_scatter_copy_quant_sparse_flash_attention/hisparse_fused_scatter_copy_quant_sparse_flash_attention_torch_adpt.h"

namespace hisparse_demand {

// Include padding between rows in the bounded 1-D view, without packing a
// strided table on AI Core. The kernel gets logical widths and row pitches.
at::Tensor storage_span(const at::Tensor& table, int64_t rows) {
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= rows && table.size(1) > 0 &&
                  table.stride(1) == 1 && table.stride(0) >= table.size(1),
              "HiSparse plan requires non-overlapping row-major tables");
  return table.as_strided({(rows - 1) * table.stride(0) + table.size(1)}, {1});
}

template <bool Meta>
void prepare(const Tensor& starts, const Tensor& requests, const Tensor& lengths, const Tensor& states,
             const Tensor& source, const Tensor& resident, const Tensor& hot,
             Tensor tables, Tensor valid, Tensor ends, Tensor tags,
             Tensor inverse, Tensor slots, Tensor empty, Tensor meta, int64_t page_stride,
             int64_t kv_block_size, int64_t resident_hot_block_null_value,
             const std::optional<Tensor>& projection) {
  TORCH_CHECK(kv_block_size >= 1 && kv_block_size <= 4096 && !(kv_block_size & (kv_block_size - 1)),
              "Invalid main KV block size");
  TORCH_CHECK(resident_hot_block_null_value >= INT32_MIN && resident_hot_block_null_value <= INT32_MAX,
              "Null block must fit int32");
  const auto device = starts.device();
  const int64_t b = lengths.numel(), p = states.numel();
  TORCH_CHECK(b > 0 && p >= b && p <= INT32_MAX && page_stride > 0 && page_stride <= INT32_MAX &&
              requests.numel() > 0, "Invalid HiSparse batch or page stride");
  auto src = storage_span(source, b);
  auto res = storage_span(resident, p);
  auto hot_ids = storage_span(hot, b);
  const auto width = std::max({source.size(1), resident.size(1), hot.size(1)});
  check(starts, device, {b + 1});
  check(requests, device, {requests.numel()});
  check(lengths, device, {b});
  check(states, device, {p});
  for (auto& span : {src, res, hot_ids}) check(span, device, {span.numel()});
  if (projection) {
    check(*projection, device, {p, tags.size(1) + 3});
    TORCH_CHECK(!projection->is_alias_of(tags), "Projection must not alias the authoritative tags");
  }
  check(tables, device, {3, p, width});
  check(valid, device, {1});
  check(ends, device, {b});
  check(tags, device, {p, tags.size(1)});
  check(inverse, device, {b, inverse.size(1)});
  check(slots, device, {b, (width * kv_block_size + 127) / 128 * 128}, at::kShort);
  check(empty, device, {b, (tags.size(1) + 127) / 128 * 128});
  check(meta, device, {b, 6});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    // Use tags as a non-null sentinel for the fixed AICPU signature.
    const auto& history = projection ? *projection : tags;
    auto keep = std::make_tuple(starts, requests, lengths, states, src, res, hot_ids, history, tables, valid, ends, tags, inverse, slots, empty, meta);
    static const OrderedOp launch("aclnnHisparsePreQLIH");
    const int64_t sw = source.size(1), ss = source.stride(0), rw = resident.size(1), rs = resident.stride(0);
    const int64_t hw = hot.size(1), hs = hot.stride(0);
    launch(keep, starts, requests, lengths, states, src, res, hot_ids, history,
           tables, valid, ends, tags, inverse, slots, empty, meta, page_stride, sw, ss, rw, rs, hw, hs,
           kv_block_size, resident_hot_block_null_value);
  }
}

}  // namespace hisparse_demand

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hisparse_pre_qlih(Tensor starts, Tensor requests, Tensor lengths, Tensor states,"
          " Tensor source, Tensor resident, Tensor hot,"
          " Tensor(d!) tables, Tensor(e!) valid, Tensor(f!) ends, Tensor(g!) tags,"
          " Tensor(h!) inverse, Tensor(i!) slots, Tensor(j!) empty, Tensor(k!) meta, int page_stride,"
          " int kv_block_size=128, int resident_hot_block_null_value=0, Tensor(a!)? projection_state=None) -> ()");
  ops.def("hisparse_fused_quant_lightning_indexer_hit(Tensor weights, Tensor qs, Tensor query, Tensor ks,"
          " Tensor key, Tensor table, Tensor ends, Tensor lengths, Tensor valid, Tensor slots, Tensor empty,"
          " Tensor meta, Tensor(a!) scores, Tensor(b!) top_src, Tensor(c!) top_dst, Tensor(d!) top_counts,"
          " Tensor(e!) src, Tensor(f!) dst, Tensor(g!) counts, int max_query_rows=14) -> ()");
    ops.def(
        "hisparse_fused_scatter_copy_quant_sparse_flash_attention(Tensor query, Tensor(a!) hbm_kv_bytes, Tensor dram_kv_bytes, "
        "int resident_block_null_value, Tensor source_block_table, Tensor resident_block_table, Tensor hot_block_table, "
        "Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_key, Tensor is_first_fill, "
        "Tensor topk_src_ids, Tensor topk_dst_slots, Tensor topk_miss_counts, "
        "Tensor copy_src_ids, Tensor copy_dst_slots, Tensor copy_counts, float scale_value, "
        "Tensor(b!) attention_out, Tensor? query_rope=None) -> ()");
  ops.def("hisparse_post_qlih(Tensor meta, Tensor scores, Tensor src, Tensor dst, Tensor counts,"
          " Tensor source, Tensor inverse, Tensor(a!) tags, Tensor(b!) empty, int reserve, int group_size, int kv_block_size=128) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_pre_qlih", &hisparse_demand::prepare<false>);
  ops.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", &vllm_ascend::hisparse_copy_sfa::Npu);
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_demand::hit<false>);
  ops.impl("hisparse_post_qlih", &hisparse_demand::evict<false>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_pre_qlih", &hisparse_demand::prepare<true>);
  ops.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", &vllm_ascend::hisparse_copy_sfa::Meta);
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_demand::hit<true>);
  ops.impl("hisparse_post_qlih", &hisparse_demand::evict<true>);
}
