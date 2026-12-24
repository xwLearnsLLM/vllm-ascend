// SPDX-License-Identifier: Apache-2.0
#include "api.h"

#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <cmath>
#include <climits>
#include <dlfcn.h>
#include <tuple>

namespace {
using at::Tensor;
constexpr int kTopK = 2048;
constexpr int kPage = 128;
constexpr int kBytes = 656;

void use_stream(aclrtStream stream) {
    using Function = aclError (*)(aclrtStream);
    static auto handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    static auto use = handle ? reinterpret_cast<Function>(dlsym(handle, "aclrtUseStreamResInCurrentThread")) : nullptr;
    TORCH_CHECK(use && use(stream) == ACL_SUCCESS, "CopySFA cannot use the capture stream");
}

Tensor copy_sfa_meta(const Tensor& q, const Tensor& rope, const Tensor& kv, const Tensor& host,
                     const Tensor& indices, const Tensor& plan, const Tensor& src, const Tensor& dst,
                     const Tensor& counts, double scale) {
    return at::empty({q.size(0), q.size(1), 512}, q.options());
}

Tensor copy_sfa(const Tensor& q, const Tensor& rope, const Tensor& kv, const Tensor& host,
                const Tensor& indices, const Tensor& plan, const Tensor& src, const Tensor& dst,
                const Tensor& counts, double scale) {
    const auto device = q.device();
    const c10_npu::NPUGuard guard(device);
    TORCH_CHECK(q.dim() == 3 && (q.size(1) == 32 || q.size(1) == 64) &&
                q.size(0) > 0 && q.size(0) <= INT_MAX / kTopK, "Expected CopySFA query [T, 32|64, 512]");
    const int rows = q.size(0), heads = q.size(1);
    for (auto* t : {&q, &rope}) {
        const int width = t == &q ? 512 : 64;
        TORCH_CHECK(t->device() == device && t->scalar_type() == at::kBFloat16 &&
                    t->sizes() == at::IntArrayRef({rows, heads, width}) && t->stride(2) == 1 &&
                    t->stride(1) >= width && t->stride(1) <= INT_MAX / 2,
                    "CopySFA requires BF16 NoPE and RoPE with dense last dimensions");
    }
    TORCH_CHECK(std::isfinite(scale) && scale > 0, "Expected a positive finite attention scale");
    TORCH_CHECK(kv.device() == device && kv.scalar_type() == at::kFloat8_e4m3fn &&
                kv.dim() == 3 && kv.size(0) > 0 && kv.size(0) <= INT_MAX / kPage &&
                kv.size(1) == kPage && kv.size(2) == kBytes && kv.stride(2) == 1 && kv.stride(1) == kBytes &&
                kv.stride(0) >= kPage * kBytes && kv.stride(0) % kBytes == 0,
                "Expected a paged FP8 C8 cache [pages, 128, 656]");
    const auto span = (kv.size(0) - 1) * (kv.stride(0) / kBytes) + kPage;
    TORCH_CHECK(span <= INT_MAX && host.device() == device && host.scalar_type() == kv.scalar_type() &&
                host.dim() == 3 && host.size(0) > 0 && host.size(0) <= INT_MAX && host.size(1) == 1 &&
                host.size(2) == kBytes && host.is_contiguous(), "Expected a mapped FP8 C8 host view [rows, 1, 656]");
    for (auto* t : {&indices, &plan, &src, &dst, &counts}) {
        TORCH_CHECK(t->device() == device && t->scalar_type() == at::kInt &&
                    (t == &indices || t->is_contiguous()), "Invalid CopySFA plan dtype, device or layout");
    }
    TORCH_CHECK(indices.sizes() == at::IntArrayRef({rows, kTopK}) && indices.stride(1) == 1 &&
                indices.stride(0) >= kTopK && src.sizes() == indices.sizes() && dst.sizes() == indices.sizes() &&
                counts.sizes() == at::IntArrayRef({rows}) && plan.sizes() == at::IntArrayRef({rows, 2}),
                "Expected TopK physical indices, swap chunks, swap counts and [miss, valid] counts");
    auto output = copy_sfa_meta(q, rope, kv, host, indices, plan, src, dst, counts, scale);
    const HisparseCopySfaArgs args{
        q.data_ptr(), rope.data_ptr(), kv.data_ptr(), host.data_ptr(), indices.data_ptr(), plan.data_ptr(),
        src.data_ptr(), dst.data_ptr(), counts.data_ptr(), output.data_ptr(),
        q.stride(0), rope.stride(0), kv.stride(0), indices.stride(0),
        int32_t(q.stride(1)), int32_t(rope.stride(1)), rows, uint32_t(host.size(0)),
        uint32_t(kv.size(0) * kPage), uint32_t(span), float(scale)};
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) use_stream(stream);
    // Preserve the tensor owners until the PTA consumer has submitted this launch.
    auto submit = [args, stream, heads, keep = std::make_tuple(q, rope, kv, host, indices, plan, src, dst, counts, output)]() -> int {
        (void)keep;
        if (c10_npu::check_dequeue_need_use(stream)) use_stream(stream);
        HisparseCopySfaLaunch(stream, &args, heads);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("HisparseFusedScatterCopyQuantSparseFlashAttention", submit);
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("hisparse_fused_scatter_copy_quant_sparse_flash_attention(Tensor query, Tensor rope, Tensor(a!) kv, "
            "Tensor host, Tensor indices, Tensor query_plan, Tensor swap_host, Tensor swap_device, "
            "Tensor swap_counts, float scale) -> Tensor");
    ops.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", c10::kPrivateUse1, &copy_sfa);
    ops.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", c10::kMeta, &copy_sfa_meta);
}
