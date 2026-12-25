// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/hisparse_torch_common.h"

namespace hisparse_demand {
template <bool Meta>
void hit(const Tensor& weights, const Tensor& qs, const Tensor& query, const Tensor& ks, const Tensor& key,
         const Tensor& table, const Tensor& ends, const Tensor& lengths, const Tensor& valid,
         const Tensor& slots, const Tensor& empty, const Tensor& meta, Tensor scores,
         Tensor top_src, Tensor top_dst, Tensor top_counts, Tensor src, Tensor dst, Tensor counts) {
  const auto device = query.device();
  const int64_t b = table.size(0), t = query.size(0), h = query.size(1);
  const int64_t routes = scores.size(1);
  TORCH_CHECK(routes >= qlih::SMALL_ROUTES && routes <= qlih::MAX_ROUTES,
              "Invalid LIH score route capacity");
  TORCH_CHECK(b > 0 && b <= INT32_MAX / qlih::MAX_ROUTES &&
              t > 0 && t <= b * routes && h >= 1 && h <= 64, "Invalid LIH batch, queries or heads");
#ifdef VLLM_HISPARSE_QLIH_ARCH35
  constexpr auto qtype = at::ScalarType::Float8_e4m3fn, scale = at::kFloat;
#else
  constexpr auto qtype = at::kChar, scale = at::kHalf;
#endif
  check(query, device, {t, h, qlih::HEAD_DIM}, qtype);
  check(qs, device, {t, h}, scale);
  TORCH_CHECK(weights.device() == device && weights.scalar_type() == at::kBFloat16 &&
              weights.dim() == 2 && weights.size(0) == t && weights.size(1) == h &&
              weights.stride(1) == 1 && weights.stride(0) >= h, "Expected BF16 index weights");
  TORCH_CHECK(key.device() == device && ks.device() == device && key.scalar_type() == qtype &&
              ks.scalar_type() == scale && key.dim() == 4 && ks.dim() == 3 && key.size(0) == ks.size(0) &&
              key.size(1) == qlih::BLOCK_SIZE && key.size(2) == 1 && key.size(3) == qlih::HEAD_DIM &&
              key.stride(1) == qlih::HEAD_DIM && key.stride(3) == 1 &&
              ks.size(1) == qlih::BLOCK_SIZE && ks.size(2) == 1 && ks.stride(1) == 1,
              "Expected page-strided keys and scales matching the quantized query");
  check(table, device, {b, table.size(1)});
  check(ends, device, {b});
  check(lengths, device, {b});
  check(valid, device, {1});
  check(slots, device, {b, slots.size(1)}, at::kShort);
  check(empty, device, {b, empty.size(1)});
  check(meta, device, {b, contract::META_WIDTH});
  check(scores, device, {b, routes, table.size(1) * qlih::BLOCK_SIZE}, at::ScalarType::UInt16);
  check(top_src, device, {t, 1, qlih::TOPK});
  check(top_dst, device, {t, 1, qlih::TOPK});
  check(top_counts, device, {t});
  check(src, device, {b, qlih::PLAN_CAPACITY});
  check(dst, device, {b, qlih::PLAN_CAPACITY});
  check(counts, device, {b});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keep = std::make_tuple(weights, qs, query, ks, key, table, ends, lengths, valid, slots, empty, meta,
                                scores, top_src, top_dst, top_counts, src, dst, counts);
    static const OrderedOp launch("aclnnHisparseFusedQuantLightningIndexerHit");
    const int64_t key_stride = key.stride(0), scale_stride = ks.stride(0), weight_stride = weights.stride(0);
    launch(keep, weights, qs, query, ks, key, table, ends, lengths, valid, slots, empty, meta,
           key_stride, scale_stride, weight_stride, routes, scores, top_src, top_dst, top_counts, src, dst, counts);
  }
}
}  // namespace hisparse_demand
