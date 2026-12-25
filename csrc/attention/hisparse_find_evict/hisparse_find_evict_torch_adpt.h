// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/hisparse_torch_common.h"

namespace hisparse_demand {
template <bool Meta>
void evict(const at::Tensor& meta, const at::Tensor& scores, const at::Tensor& src,
            const at::Tensor& dst, const at::Tensor& counts, const at::Tensor& source,
            const at::Tensor& inverse, at::Tensor tags, at::Tensor empty, int64_t reserve, int64_t group_size, int64_t kv_block_size) {
  TORCH_CHECK(kv_block_size >= 1 && kv_block_size <= contract::MAX_KV_BLOCK_SIZE && !(kv_block_size & (kv_block_size - 1)),
              "kv_block_size must be a power of two in [1,4096]");
  const auto device = meta.device();
  const auto batch = meta.size(0);
  TORCH_CHECK(batch > 0 && group_size > 0 && reserve >= 0 && reserve <= contract::MAX_HOT_SLOTS && tags.dim() == 2 &&
              tags.size(0) >= batch && tags.size(1) <= contract::MAX_HOT_SLOTS, "Invalid FE batch, group size, tags or reserve");
  check(meta, device, {batch, contract::META_WIDTH});
  TORCH_CHECK(scores.size(1) >= qlih::SMALL_ROUTES && scores.size(1) <= qlih::MAX_ROUTES,
              "Invalid FindEvict score route capacity");
  check(scores, device, {batch, scores.size(1), scores.size(2)}, at::ScalarType::UInt16);
  check(src, device, {batch, qlih::PLAN_CAPACITY});
  check(dst, device, {batch, qlih::PLAN_CAPACITY});
  check(counts, device, {batch});
  check(source, device, {batch, source.size(1)});
  check(inverse, device, {batch, inverse.size(1)});
  check(tags, device, {tags.size(0), tags.size(1)});
  check(empty, device, {batch, tags.size(1)});
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keepalive = std::make_tuple(meta, scores, src, dst, counts, source, inverse, tags, empty);
    static const OrderedOp launch("aclnnHisparseFindEvict");
    launch(keepalive, meta, scores, src, dst, counts, source, inverse, tags, empty, reserve, group_size, kv_block_size);
  }
}
}  // namespace hisparse_demand
