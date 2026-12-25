// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <acl/acl.h>
#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <optional>
#include <string>
#include "hisparse_op_api.h"

#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../attention/hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_contract.h"

namespace hisparse_demand {
namespace contract = qlih::demand;
using Tensor = at::Tensor;
using vllm_ascend::hisparse::OrderedOp;

inline void check(const Tensor& t, const c10::Device& device, at::IntArrayRef shape, at::ScalarType dtype = at::kInt) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
              "Expected contiguous ", dtype, " ", shape, " on ", device, ", got shape ", t.sizes());
}
}  // namespace hisparse_demand
