"""Time the Torch fused MoE and the CANN split chain on identical A8W4 inputs."""

import argparse
import ctypes
import json
import math
import os
from statistics import median

import torch
import torch_npu

from flashinfer.fused_moe import add_rms_norm_moe


class Fp32Router:
    """BF16 MatMul with a genuinely FP32 output via CANN Mm."""

    def __init__(self, weight):
        self.weight = weight.T.contiguous()
        pointer = ctypes.c_void_p
        u64 = ctypes.c_uint64
        i64p = ctypes.POINTER(ctypes.c_int64)
        base = ctypes.CDLL("libnnopbase.so")
        api = ctypes.CDLL("libopapi.so")
        self.create = base.aclCreateTensor
        self.create.argtypes = [i64p, u64, ctypes.c_int, i64p, ctypes.c_int64, ctypes.c_int, i64p, u64, pointer]
        self.create.restype = pointer
        self.destroy = base.aclDestroyTensor
        self.destroy.argtypes = [pointer]
        self.query = api.aclnnMmGetWorkspaceSize
        self.query.argtypes = [pointer, pointer, pointer, ctypes.c_int8, ctypes.POINTER(u64), ctypes.POINTER(pointer)]
        self.launch = api.aclnnMm
        self.launch.argtypes = [pointer, u64, pointer, pointer]
        self.descriptors = []
        self.workspace = None

    def _tensor(self, tensor, acl_dtype):
        dims = (ctypes.c_int64 * tensor.ndim)(*tensor.shape)
        strides = (ctypes.c_int64 * tensor.ndim)(*tensor.stride())
        # ACL_FORMAT_ND
        descriptor = self.create(dims, tensor.ndim, acl_dtype, strides, 0, 2, dims, tensor.ndim, tensor.data_ptr())
        if not descriptor:
            raise RuntimeError("aclCreateTensor failed for router projection")
        self.descriptors.append(descriptor)
        return descriptor

    def __call__(self, x):
        logits = torch.empty((x.shape[0], self.weight.shape[1]), device=x.device, dtype=torch.float32)
        size = ctypes.c_uint64()
        executor = ctypes.c_void_p()
        # ACL_BF16 = 27 and ACL_FLOAT = 0.
        status = self.query(
            self._tensor(x, 27),
            self._tensor(self.weight, 27),
            self._tensor(logits, 0),
            0,
            ctypes.byref(size),
            ctypes.byref(executor),
        )
        if status:
            raise RuntimeError(f"FP32 router aclnnMmGetWorkspaceSize failed with {status}")
        self.workspace = torch.empty(size.value, dtype=torch.uint8, device=x.device)
        stream = torch.npu.current_stream(x.device).npu_stream
        status = self.launch(self.workspace.data_ptr() if size.value else None, size, executor, stream)
        if status:
            raise RuntimeError(f"FP32 router aclnnMm failed with {status}")
        return logits

    def release(self):
        for descriptor in reversed(self.descriptors):
            self.destroy(descriptor)
        self.descriptors.clear()
        self.workspace = None


def _expert_weights(experts, k, n, device, *, down=False):
    scales = (torch.rand((experts, n), device=device) + 0.5) / (4 * math.sqrt(k))
    packed = torch.empty((experts, k, n // 2), dtype=torch.int8, device=device)
    sums = torch.empty((experts, n), dtype=torch.float32, device=device)
    for start in range(0, experts, 16):
        rows = min(16, experts - start)
        weight = torch.randint(-8, 8, (rows, k, n), dtype=torch.int8, device=device)
        even, odd = weight[..., 0::2], weight[..., 1::2]
        packed[start : start + rows].copy_((even & 15) | (odd << 4))
        sums[start : start + rows] = weight.sum(dim=1, dtype=torch.int32)
    physical = packed.reshape(experts, k // 16, 16, n // 64, 32).permute(0, 3, 1, 2, 4)
    physical = torch_npu.npu_format_cast(physical.contiguous().view(torch.int32), 2)
    carrier = torch_npu.npu_format_cast(packed, 29).view(torch.int32).contiguous() if down else physical
    scale_bits = scales.view(torch.int32).to(torch.int64)
    return (physical, scale_bits, 8 * sums * scales), carrier


def _split(inputs, down_nz, router, top_k, epsilon):
    a, r, gamma, router_weight, w1, s1, a1, _, s2, a2, shared_up, shared_down, shared_gate = inputs
    tokens, experts = a.shape[0], router_weight.shape[0]
    x, _, residual = torch_npu.npu_add_rms_norm(a, r, gamma, epsilon)
    probabilities, ids, _ = torch_npu.npu_moe_gating_top_k(router(x), k=top_k, renorm=1, norm_type=0)
    sorted_x, row_index, counts, token_scale = torch_npu.npu_moe_init_routing_v2(
        x,
        ids,
        active_num=tokens * top_k,
        expert_num=experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        quant_mode=1,
        active_expert_range=[0, experts],
    )
    counts = counts.to(torch.int64)
    hidden, hidden_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        sorted_x,
        [w1],
        [s1.view(torch.uint64)],
        token_scale,
        counts,
        weight_assist_matrix=[a1],
        dequant_mode=0,
        group_list_type=1,
    )
    expert = torch_npu.npu_grouped_matmul(
        [hidden],
        [down_nz],
        bias=[a2],
        scale=[s2.unsqueeze(1)],
        per_token_scale=[hidden_scale],
        group_list=counts,
        group_list_type=1,
        group_type=0,
        split_item=2,
        output_dtype=torch.bfloat16,
    )[0]
    routed = torch_npu.npu_moe_token_unpermute(expert, row_index.abs(), probabilities.to(torch.bfloat16))
    linear = torch.nn.functional.linear
    shared = linear(torch_npu.npu_swiglu(linear(x, shared_up), dim=-1), shared_down)
    shared = shared * linear(x, shared_gate).sigmoid()
    return torch._foreach_add([routed], [shared])[0], residual


def _one_case(tokens, warmup, sample_count):
    h, i, e, top_k = (4096, 512, 256, 8) if tokens == 8192 else (2048, 512, 256, 8)
    epsilon = 1e-6
    torch.manual_seed(6132)
    torch.npu.manual_seed(6132)
    device = torch.device("npu:0")

    def random(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16) / math.sqrt(shape[-1])

    w1, _ = _expert_weights(e, h, 2 * i, device)
    w2, down_nz = _expert_weights(e, i, h, device, down=True)
    inputs = (
        random(tokens, h),
        random(tokens, h),
        torch.ones(h, dtype=torch.bfloat16, device=device),
        random(e, h),
        *w1,
        *w2,
        random(2 * i, h),
        random(h, i),
        random(1, h),
    )
    router = Fp32Router(inputs[3])

    def fused():
        return add_rms_norm_moe(*inputs, top_k=top_k, epsilon=epsilon)

    def split():
        return _split(inputs, down_nz, router, top_k, epsilon)

    try:
        actual = fused()
        expected = split()
        torch.npu.synchronize()
        router.release()
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
        error = (actual[0].float() - expected[0].float()).abs()
        matched = (error <= 0.0156 * (1 + expected[0].float().abs())).float().mean().item()
        max_abs = error.max().item()
        if matched < 0.999 or max_abs > 1.0 or not torch.isfinite(error).all().item():
            raise AssertionError(f"split accuracy failed: matched={matched}, max_abs={max_abs}")
        samples = {"fused": [], "split": []}
        for index in range(warmup + sample_count):
            order = (("fused", fused), ("split", split))
            for name, run in order if index % 2 == 0 else reversed(order):
                begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                begin.record()
                outputs = run()
                end.record()
                end.synchronize()
                if index >= warmup:
                    samples[name].append(begin.elapsed_time(end) * 1000)
                router.release()
                del outputs
        fused_us, split_us = median(samples["fused"]), median(samples["split"])
        return dict(
            shape=[tokens, h, i, e, top_k],
            matched=matched,
            max_abs=max_abs,
            residual_exact=True,
            fused_us=fused_us,
            split_us=split_us,
            ratio=fused_us / split_us,
            samples_us=samples,
        )
    finally:
        torch.npu.synchronize()
        router.release()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[4, 8, 8192, 32768])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=11)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1 or any(not 1 <= token <= 32768 for token in args.tokens):
        parser.error("require positive sample count, nonnegative warmup, and 1 <= T <= 32768")
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 before launch to preserve TorchNPU/ACL stream submission order")
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    for tokens in args.tokens:
        print(json.dumps(_one_case(tokens, args.warmup, args.samples)), flush=True)


if __name__ == "__main__":
    main()
