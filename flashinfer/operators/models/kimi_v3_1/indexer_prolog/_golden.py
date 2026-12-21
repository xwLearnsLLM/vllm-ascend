"""indexer_prolog 标杆（golden / reference）实现与双标杆比对基础。

算子链路（Kimi V3.1 indexer prologue，T in [1,256]，Ascend950）：
  1. Q 分支：MXFP8 Q projection (q_c, q_c_scale, wq_b, wq_b_scale)；
  2. Q Hadamard 与 FP8 动态量化 -> q_fp8 [T*32,128]、q_scale [T*32]；
  3. K/weights 合并投影：hidden[bf16] @ wk_w.T -> kw[bf16]；
  4. K LayerNorm（FP32 归约，BF16 输出）与 Hadamard；
  5. K FP8 动态量化并按 slots 写入 k_cache/k_scale_cache；
  6. weights 输出 [T,32]，每例可选 bfloat16 或 float32。

双标杆口径：
  * golden_math  —— CPU FP64 高精度数学标杆；
  * golden_small_ops —— CPU FP32 累加、按 BF16 中间物化、FP8 动态量化及
                        paged K-cache scatter 的小算子链；
  * 被测 CATLASS kernel 以同一数学语义对照两套标杆，按 MARE/MERE/RMSE
    比例与阈值（L2: 2.0 / 1.2 / 1.2）判定；
  * NPU 输入路径由 to_npu_inputs 构造：FP8/E8M0 原生 dtype、native NZ
    权重格式、非连续 cache view 与 slots 均在设备侧生成并交给被测算子。

本文件只包含输入构造与数值标杆，不依赖算子实现或 ATK 运行时。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
HEAD_DIM = 128
Q_LORA = 1536
HIDDEN = 7168
MX_GROUP = 32
FP8_MAX = 448.0
LN_EPS = 1e-6
ORDER = (
    "hidden",
    "wk_w",
    "q_c",
    "q_c_scale",
    "wq_b",
    "wq_b_scale",
    "ln_w",
    "ln_b",
    "had",
    "k_cache",
    "k_scale_cache",
    "slots",
)


def _e4m3(bits):
    return bits.contiguous().view(torch.uint8).view(FP8).float()


def _decode_paired_e8m0(scale, rows, length):
    groups = (length + MX_GROUP - 1) // MX_GROUP
    paired = (groups + 1) // 2
    codes = scale.contiguous().view(torch.uint8).reshape(rows, paired, 2)
    return torch.pow(2.0, codes.reshape(rows, -1)[:, :groups].float() - 127.0)


def _decode_weight_e8m0(scale, cols, length):
    groups = (length + MX_GROUP - 1) // MX_GROUP
    paired = (groups + 1) // 2
    codes = scale.contiguous().view(torch.uint8).reshape(paired, cols, 2)
    return torch.pow(2.0, codes.permute(1, 0, 2).reshape(cols, -1)[:, :groups].float() - 127.0)


def _repeat_mx_scale(scale, length):
    return scale.repeat_interleave(MX_GROUP, dim=-1)[:, :length]


def _dynamic_quant_fp8(x):
    amax = x.float().abs().amax(dim=-1)
    scale = amax / FP8_MAX
    inv = torch.where(amax > 0, FP8_MAX / amax, torch.zeros_like(amax))
    q = (x.float() * inv[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale.to(torch.float32)


_TORCH_DTYPE = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "uint8": torch.uint8,
    "int32": torch.int32,
}


def make_slots(mode, tokens, total_slots, seed):
    if mode == "boundary":
        values = []
        if tokens >= 1:
            values.append(0)
        if tokens >= 2:
            values.append(total_slots - 1)
        used = set(values)
        index = 0
        while len(values) < tokens:
            value = (index * 37 + 11) % total_slots
            if value not in used:
                values.append(value)
                used.add(value)
            index += 1
    elif mode == "random":
        start = (seed * 997 + 13) % total_slots
        values = [(start + index * 37) % total_slots for index in range(tokens)]
    else:
        values = [(index * 37 + 11) % total_slots for index in range(tokens)]
    if len(set(values)) != tokens:
        raise ValueError(f"duplicate slots generated for mode={mode}")
    return torch.tensor(values, dtype=torch.int32)


def _normalized_hadamard():
    matrix = torch.ones((1, 1), dtype=torch.int64)
    while matrix.shape[0] < HEAD_DIM:
        matrix = torch.cat((torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)), 0)
    return (matrix.to(torch.bfloat16) / math.sqrt(HEAD_DIM)).to(torch.bfloat16)


def apply_special(inputs, special, tokens):
    if special == "zero_q":
        inputs[2].zero_()
        inputs[3].fill_(127)
    elif special == "zero_hidden":
        inputs[0].zero_()
    elif special == "zero_rows":
        for row in sorted({0, tokens // 2, tokens - 1}):
            inputs[0][row].zero_()
            inputs[2][row].zero_()
    elif special == "tiny_amax":
        inputs[2].fill_(1)
        inputs[3].fill_(127)
    elif special == "small_scale":
        inputs[3].fill_(0)
        inputs[5].fill_(0)
    elif special == "large_scale":
        inputs[3].fill_(135)
        inputs[5].fill_(135)
    elif special == "normalized_hadamard":
        inputs[8].copy_(_normalized_hadamard())
    elif special == "signed_fp8":
        for index in (2, 4):
            bits = inputs[index] & 0x7F
            sign = torch.zeros_like(bits)
            sign[::2] = 128
            inputs[index].copy_(bits | sign)
    elif special not in ("none", "mixed_native_noncontig"):
        raise ValueError(f"unknown special scenario: {special}")


def _strided_cache(pages):
    k_stride = HEAD_DIM * HEAD_DIM + 64
    s_stride = HEAD_DIM + 17
    k_backing = torch.zeros((pages * k_stride,), dtype=torch.uint8)
    s_backing = torch.zeros((pages * s_stride,), dtype=torch.float32)
    k_cache = torch.as_strided(k_backing, (pages, HEAD_DIM, 1, HEAD_DIM), (k_stride, HEAD_DIM, HEAD_DIM, 1))
    s_cache = torch.as_strided(s_backing, (pages, HEAD_DIM, 1, 1), (s_stride, 1, 1, 1))
    return k_cache, s_cache, k_backing, s_backing


def build_base_inputs(spec):
    torch.manual_seed(int(spec.get("seed", 1)))
    values = []
    for name in ORDER:
        item = spec["inputs"][name]
        dtype = _TORCH_DTYPE[item["dtype"]]
        shape = item["shape"]
        if item["type"] == "zeros":
            value = torch.zeros(shape, dtype=dtype)
        elif item["type"] == "ones":
            value = torch.ones(shape, dtype=dtype)
        else:
            if dtype.is_floating_point:
                value = torch.randn(shape, dtype=dtype)
            else:
                low, high = item.get("range", [-16, 16])
                value = torch.randint(low, high, shape, dtype=dtype)
        values.append(value)
    tokens = int(spec["tokens"])
    apply_special(values, spec.get("special", "none"), tokens)
    pages = int(values[9].shape[0])
    values[11] = make_slots(
        spec.get("slots_mode", "seq"),
        tokens,
        pages * HEAD_DIM,
        int(spec.get("seed", 1)),
    )
    keep = []
    if spec.get("cache_mode") == "noncontiguous":
        values[9], values[10], kb, sb = _strided_cache(pages)
        keep.extend((kb, sb))
    return values, keep


def to_npu_inputs(spec, base_values, device):
    import torch_npu

    values = [value.to(device) for value in base_values]
    pages = int(values[9].shape[0])
    if spec.get("cache_mode") == "noncontiguous":
        k_stride = HEAD_DIM * HEAD_DIM + 64
        s_stride = HEAD_DIM + 17
        kb = torch.zeros((pages * k_stride,), dtype=torch.uint8, device=device)
        sb = torch.zeros((pages * s_stride,), dtype=torch.float32, device=device)
        values[9] = torch.as_strided(kb, (pages, HEAD_DIM, 1, HEAD_DIM), (k_stride, HEAD_DIM, HEAD_DIM, 1))
        values[10] = torch.as_strided(sb, (pages, HEAD_DIM, 1, 1), (s_stride, 1, 1, 1))
    mode = spec.get("input_mode", "uint8_nd")
    if mode != "uint8_nd":
        values[2] = values[2].view(FP8)
        values[3] = values[3].view(E8M0)
        if mode == "native_nz":
            wq = values[4].view(FP8).transpose(0, 1).contiguous()
            values[4] = torch_npu.npu_format_cast(wq, torch_npu.Format.FRACTAL_NZ, customize_dtype=FP8)
        else:
            values[4] = torch_npu.npu_format_cast(values[4].view(FP8), torch_npu.Format.FRACTAL_NZ, customize_dtype=FP8)
        values[5] = values[5].view(E8M0)
        values[9] = values[9].view(FP8)
    return values


def golden_outputs(spec, values):
    hidden, wk_w, q_c, q_c_scale, wq_b, wq_b_scale = values[:6]
    ln_w, ln_b, had, _k_cache, _k_scale_cache, _slots = values[6:]
    tokens = int(hidden.shape[0])
    kw = (hidden.float() @ wk_w.float().transpose(0, 1)).to(torch.bfloat16)
    weights = kw[:, HEAD_DIM:160].contiguous()
    q_a = _e4m3(q_c) * _repeat_mx_scale(_decode_paired_e8m0(q_c_scale, tokens, Q_LORA), Q_LORA)
    q_b = _e4m3(wq_b) * _repeat_mx_scale(_decode_weight_e8m0(wq_b_scale, 4096, Q_LORA), Q_LORA)
    q_li = (q_a @ q_b.transpose(0, 1)).to(torch.bfloat16).reshape(tokens, 32, HEAD_DIM)
    q_had = (q_li.float() @ had.float()).to(torch.bfloat16)
    q_fp8, q_scale = _dynamic_quant_fp8(q_had.reshape(-1, HEAD_DIM))
    k_norm = F.layer_norm(kw[:, :HEAD_DIM].float(), (HEAD_DIM,), weight=ln_w, bias=ln_b, eps=LN_EPS)
    k_had = (k_norm.to(torch.bfloat16).reshape(tokens, HEAD_DIM).float() @ had.float()).to(torch.bfloat16)
    k_fp8, k_scale = _dynamic_quant_fp8(k_had)
    # Reproduce the fused paged-cache scatter in the CPU same-precision golden.
    slots = values[11].to(torch.int64)
    pages = (slots // HEAD_DIM).to(k_fp8.device)
    rows = (slots % HEAD_DIM).to(k_fp8.device)
    values[9][pages, rows, 0, :] = k_fp8.view(torch.uint8)
    values[10][pages, rows, 0, 0] = k_scale
    out_dtype = torch.bfloat16 if spec.get("weights_dtype", "bfloat16") == "bfloat16" else torch.float32
    return weights.to(out_dtype), q_fp8, q_scale


def high_precision_outputs(spec, values):
    """CPU FP64 high-precision reference; final tensors are returned as FP32."""
    hidden, wk_w, q_c, q_c_scale, wq_b, wq_b_scale = values[:6]
    had = values[8]
    tokens = int(hidden.shape[0])
    kw = hidden.double() @ wk_w.double().transpose(0, 1)
    weights = kw[:, HEAD_DIM:160].contiguous().float()
    q_a = _e4m3(q_c).double() * _repeat_mx_scale(_decode_paired_e8m0(q_c_scale, tokens, Q_LORA), Q_LORA).double()
    q_b = _e4m3(wq_b).double() * _repeat_mx_scale(_decode_weight_e8m0(wq_b_scale, 4096, Q_LORA), Q_LORA).double()
    q_li = q_a @ q_b.transpose(0, 1)
    q_had = (q_li.reshape(tokens, 32, HEAD_DIM) @ had.double()).reshape(-1, HEAD_DIM)
    amax = q_had.abs().amax(dim=-1)
    q_scale = amax / FP8_MAX
    inv = torch.where(amax > 0, FP8_MAX / amax, torch.zeros_like(amax))
    q_fp8 = (q_had * inv[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return weights, q_fp8.float(), q_scale.float()


# Public golden aliases used by the delivery executors and standalone checks.
golden_math = high_precision_outputs
golden_small_ops = golden_outputs
high_precision_golden = high_precision_outputs
small_ops_golden = golden_outputs


def golden_outputs_by_dtype(spec, values):
    """Return the 3 delivery outputs in (weights, q_fp8, q_scale) order."""
    return golden_outputs(spec, values)


def dual_benchmark_report(actual, math_golden, small_ops, dtype, level="L2"):
    """Compare candidate against FP64 math and CPU same-precision goldens."""
    try:
        from . import precision_standard as ps  # type: ignore
    except ImportError:
        import precision_standard as ps

    return ps.compare_outputs(
        {"weights": actual[0], "q_fp8": actual[1], "q_scale": actual[2]},
        {"weights": small_ops[0], "q_fp8": small_ops[1], "q_scale": small_ops[2]},
        {"weights": math_golden[0], "q_fp8": math_golden[1], "q_scale": math_golden[2]},
        dtype,
        level=level,
    )
