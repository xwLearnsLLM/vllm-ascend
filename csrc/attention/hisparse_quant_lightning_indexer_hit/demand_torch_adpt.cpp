// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "../../aclnn_torch_adapter/hisparse_op_api.h"
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace hisparse_demand {

// Include padding between rows in the bounded 1-D view, without packing a
// strided table on AI Core. The kernel gets logical widths and row pitches.
at::Tensor storage_span(const at::Tensor& table, int64_t rows) {
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= rows && table.size(1) > 0 &&
                  table.stride(1) == 1 && table.stride(0) >= table.size(1),
              "HiSparse plan requires non-overlapping row-major tables");
  return table.as_strided({(rows - 1) * table.stride(0) + table.size(1)}, {1});
}

using Tensor = at::Tensor;
using vllm_ascend::hisparse::OrderedOp;

void check(const Tensor& t, const c10::Device& device, at::IntArrayRef shape, at::ScalarType dtype = at::kInt) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
              "Expected contiguous ", dtype, " ", shape, " on ", device, ", got shape ", t.sizes());
}

template <bool Meta>
void prepare(const Tensor& starts, const Tensor& requests, const Tensor& lengths, const Tensor& states,
             const Tensor& source, const Tensor& resident, const Tensor& hot, Tensor last_hot,
             Tensor last_pages, Tensor last_seq, Tensor tables, Tensor valid, Tensor ends, Tensor tags,
             Tensor inverse, Tensor slots, Tensor empty, Tensor meta, int64_t page_stride) {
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
  check(last_hot, device, {p + 1, hot.size(1)});
  check(last_pages, device, {p + 1});
  check(last_seq, device, {p + 1});
  check(tables, device, {3, p, width});
  check(valid, device, {1});
  check(ends, device, {b});
  check(tags, device, {p, tags.size(1)});
  check(inverse, device, {b, inverse.size(1)});
  check(slots, device, {b, width * 128}, at::kShort);
  check(empty, device, {b, tags.size(1)});
  check(meta, device, {b, 6});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keep = std::make_tuple(starts, requests, lengths, states, src, res, hot_ids, last_hot, last_pages,
                                last_seq, tables, valid, ends, tags, inverse, slots, empty, meta);
    static const OrderedOp launch("aclnnHisparsePrepareSlots");
    const int64_t sw = source.size(1), ss = source.stride(0), rw = resident.size(1), rs = resident.stride(0);
    const int64_t hw = hot.size(1), hs = hot.stride(0);
    launch(keep, starts, requests, lengths, states, src, res, hot_ids, last_hot, last_pages, last_seq,
           tables, valid, ends, tags, inverse, slots, empty, meta, page_stride, sw, ss, rw, rs, hw, hs);
  }
}

template <bool Meta>
void hit(const Tensor& weights, const Tensor& qs, const Tensor& query, const Tensor& ks, const Tensor& key,
         const Tensor& table, const Tensor& ends, const Tensor& lengths, const Tensor& valid,
         const Tensor& slots, const Tensor& empty, const Tensor& meta, Tensor scores,
         Tensor top_src, Tensor top_dst, Tensor top_counts, Tensor src, Tensor dst, Tensor counts) {
  const auto device = query.device();
  const int64_t b = table.size(0), t = query.size(0), h = query.size(1);
  TORCH_CHECK(b > 0 && b <= INT32_MAX / 4 && t > 0 && t <= b * 4 && h >= 1 && h <= 64,
              "HiSparse QLIH expects 1-64 index heads and 1-4 queries per request");
#ifdef VLLM_HISPARSE_QLIH_ARCH35
  constexpr auto qtype = at::ScalarType::Float8_e4m3fn, scale = at::kFloat;
#else
  constexpr auto qtype = at::kChar, scale = at::kHalf;
#endif
  check(query, device, {t, h, 128}, qtype);
  check(qs, device, {t, h}, scale);
  TORCH_CHECK(weights.device() == device && weights.scalar_type() == at::kBFloat16 &&
              weights.dim() == 2 && weights.size(0) == t && weights.size(1) == h &&
              weights.stride(1) == 1 && weights.stride(0) >= h, "Expected BF16 index weights");
  TORCH_CHECK(key.device() == device && ks.device() == device && key.scalar_type() == qtype &&
              ks.scalar_type() == scale && key.dim() == 4 && ks.dim() == 3 && key.size(0) == ks.size(0) &&
              key.size(1) == 128 && key.size(2) == 1 && key.size(3) == 128 && key.stride(1) == 128 &&
              key.stride(3) == 1 && ks.size(1) == 128 && ks.size(2) == 1 && ks.stride(1) == 1,
              "Expected page-strided keys and scales matching the quantized query");
  check(table, device, {b, table.size(1)});
  check(ends, device, {b});
  check(lengths, device, {b});
  check(valid, device, {1});
  check(slots, device, {b, slots.size(1)}, at::kShort);
  check(empty, device, {b, empty.size(1)});
  check(meta, device, {b, 6});
  check(scores, device, {b, 4, table.size(1) * 128}, at::ScalarType::UInt16);
  check(top_src, device, {t, 1, 2048});
  check(top_dst, device, {t, 1, 2048});
  check(top_counts, device, {t});
  check(src, device, {b, 32768});
  check(dst, device, {b, 32768});
  check(counts, device, {b});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keep = std::make_tuple(weights, qs, query, ks, key, table, ends, lengths, valid, slots, empty, meta,
                                scores, top_src, top_dst, top_counts, src, dst, counts);
    static const OrderedOp launch("aclnnHisparseQuantLightningIndexerHit");
    const int64_t key_stride = key.stride(0), scale_stride = ks.stride(0), weight_stride = weights.stride(0);
    launch(keep, weights, qs, query, ks, key, table, ends, lengths, valid, slots, empty, meta,
           key_stride, scale_stride, weight_stride, scores, top_src, top_dst, top_counts, src, dst, counts);
  }
}

template <bool Meta>
void evict(const at::Tensor& meta, const at::Tensor& scores, const at::Tensor& src,
            const at::Tensor& dst, const at::Tensor& counts, const at::Tensor& source,
            const at::Tensor& inverse, at::Tensor tags, at::Tensor empty, int64_t reserve, int64_t group_size) {
  const auto device = meta.device();
  const auto batch = meta.size(0);
  TORCH_CHECK(batch > 0 && group_size > 0 && reserve >= 0 && reserve <= 32640 && tags.dim() == 2 &&
              tags.size(0) >= batch && tags.size(1) <= 32768, "Invalid FE batch, group size, tags or reserve");
  check(meta, device, {batch, 6});
  check(scores, device, {batch, 4, scores.size(2)}, at::ScalarType::UInt16);
  check(src, device, {batch, 32768});
  check(dst, device, {batch, 32768});
  check(counts, device, {batch});
  check(source, device, {batch, source.size(1)});
  check(inverse, device, {batch, inverse.size(1)});
  check(tags, device, {tags.size(0), tags.size(1)});
  check(empty, device, {batch, tags.size(1)});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keepalive = std::make_tuple(meta, scores, src, dst, counts, source, inverse, tags, empty);
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseEvictSlots");
    launch(keepalive, meta, scores, src, dst, counts, source, inverse, tags, empty, reserve, group_size);
  }
}
}  // namespace hisparse_demand

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hisparse_prepare_slots(Tensor starts, Tensor requests, Tensor lengths, Tensor states,"
          " Tensor source, Tensor resident, Tensor hot, Tensor(a!) last_hot, Tensor(b!) last_pages,"
          " Tensor(c!) last_seq, Tensor(d!) tables, Tensor(e!) valid, Tensor(f!) ends, Tensor(g!) tags,"
          " Tensor(h!) inverse, Tensor(i!) slots, Tensor(j!) empty, Tensor(k!) meta, int page_stride) -> ()");
  ops.def("hisparse_quant_lightning_indexer_hit(Tensor weights, Tensor qs, Tensor query, Tensor ks,"
          " Tensor key, Tensor table, Tensor ends, Tensor lengths, Tensor valid, Tensor slots, Tensor empty,"
          " Tensor meta, Tensor(a!) scores, Tensor(b!) top_src, Tensor(c!) top_dst, Tensor(d!) top_counts,"
          " Tensor(e!) src, Tensor(f!) dst, Tensor(g!) counts) -> ()");
  ops.def("hisparse_evict_slots(Tensor meta, Tensor scores, Tensor src, Tensor dst, Tensor counts,"
          " Tensor source, Tensor inverse, Tensor(a!) tags, Tensor(b!) empty, int reserve, int group_size) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_prepare_slots", &hisparse_demand::prepare<false>);
  ops.impl("hisparse_quant_lightning_indexer_hit", &hisparse_demand::hit<false>);
  ops.impl("hisparse_evict_slots", &hisparse_demand::evict<false>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_prepare_slots", &hisparse_demand::prepare<true>);
  ops.impl("hisparse_quant_lightning_indexer_hit", &hisparse_demand::hit<true>);
  ops.impl("hisparse_evict_slots", &hisparse_demand::evict<true>);
}
