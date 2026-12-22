// SPDX-License-Identifier: Apache-2.0
// Standalone bindings to the PR's production adapters. No vLLM import is needed.
#include <torch/library.h>
#include <torch/torch.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "attention/quant_lightning_indexer_v2/quant_lightning_indexer_v2_torch_adpt.h"
#include "attention/hisparse_ordered_resolve/hisparse_ordered_resolve_torch_adpt.h"

thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;

namespace {
at::Tensor schedule(const at::Tensor& starts, const at::Tensor& lengths, int64_t heads) {
  return vllm_ascend::qli_v2::QuantLightningIndexerMetadata(heads, 1, 128, 2048, 1, starts, {}, {}, lengths, {}, {},
                                                            lengths.numel(), -1, -1, "TND", "PA_BBND", 3, 1);
}

at::Tensor indexer(const at::Tensor& q, const at::Tensor& k, const at::Tensor& weights, const at::Tensor& qs,
                   const at::Tensor& ks, const at::Tensor& starts, const at::Tensor& lengths, const at::Tensor& pages,
                   const at::Tensor& meta, int64_t mode) {
  auto result = vllm_ascend::qli_v2::QuantLightningIndexerCandidate(q, k, weights, qs, ks, 2048, 1, {}, starts, {}, {},
                                                                    lengths, {}, pages, {}, meta, -1, "TND", "PA_BBND",
                                                                    3, 1, mode, 2048, 8, false, 1, 0, 1, {}, {}, 0);
  return std::get<0>(result);
}
}  // namespace

TORCH_LIBRARY(hisparse_bench, ops) {
  ops.def("schedule", &schedule);
  ops.def("indexer", &indexer);
  ops.def(
      "ordered_resolve(Tensor logical, Tensor starts, Tensor states, Tensor source, Tensor resident, "
      "Tensor hot, Tensor valid_rows, Tensor? lengths, Tensor? write_slots, Tensor request_ids, "
      "Tensor(a!) tags, Tensor(b!) shadow, Tensor(c!) lru, Tensor(d!) physical, Tensor(e!) attention, "
      "Tensor(f!) swap_host, Tensor(g!) swap_device, Tensor(h!) swap_counts, Tensor(i!) stats, "
      "int host_rows, int hot_rows, int attention_block_stride, int requests, "
      "Tensor(j!) exchange, int team_size, Tensor(k!)? refill_plan=None) -> ()",
      &vllm_ascend::hisparse::ordered_resolve);
}
