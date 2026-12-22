"""Compressed sparse MLA with a local original-KV window."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "glm_v5.sparse_flash_mla_csa"
SEQ_LEN = 16384
TOKEN_SHAPES = ((64, 512), (1, 512), (1, 512), (1, 2048), (1,), (64, 64), (1, 64), (1, 64))
INPUTS = (
    "q",
    "ori_kv",
    "cmp_kv",
    "cmp_sparse_indices",
    "cmp_topk_length",
    "q_rope",
    "ori_kv_rope",
    "cmp_kv_rope",
)
INPUT_DTYPES = ("bfloat16",) * 3 + ("int32",) * 2 + ("bfloat16",) * 3
DTYPE_SIGNATURES = tuple(INPUT_DTYPES + (sink, "bfloat16", "float32") for sink in ("none", "float32"))
CU_SEQLENS = ("cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv")
VARLEN_DTYPE_SIGNATURES = tuple(signature[:-2] + ("int32",) * 3 + signature[-2:] for signature in DTYPE_SIGNATURES)


def infer(arguments, layouts):
    inputs = tuple(arguments[name] for name in INPUTS)
    q = inputs[0]
    boundaries = tuple(arguments.get(name) for name in CU_SEQLENS)
    varlen = any(boundary is not None for boundary in boundaries)
    if varlen:
        if q.ndim != 3 or any(boundary is None for boundary in boundaries):
            raise ValueError("Variable-length TND requires all three cu_seqlens tensors and rank-3 query")
        for name, boundary in zip(CU_SEQLENS, boundaries):
            if (
                boundary.ndim != 1
                or str(boundary.dtype).removeprefix("torch.") != "int32"
                or boundary.device != q.device
                or not boundary.is_contiguous()
            ):
                raise ValueError(f"{name} requires contiguous int32 [B+1] on the query device")
        batch = boundaries[0].numel() - 1
        if any(boundary.numel() != batch + 1 for boundary in boundaries):
            raise ValueError("cu_seqlens tensors must have the same number of elements")
        if any(tensor.ndim != 3 or not 0 < tensor.shape[0] <= 2**31 - 1 for tensor in inputs[:3]):
            raise ValueError("Variable-length TND requires nonempty rank-3 Q and KV tensors with int32 totals")
        prefixes = tuple((tensor.shape[0],) for tensor in (q, inputs[1], inputs[2], q, q, q, inputs[1], inputs[2]))
    elif q.ndim == 4:
        batch, rows = q.shape[:2]
        if rows != SEQ_LEN:
            raise ValueError("BSND requires 16384 tokens per sequence")
        prefixes = ((batch, rows),) * len(inputs)
    elif q.ndim == 3:
        batch, remainder = divmod(q.shape[0], SEQ_LEN)
        if remainder:
            raise ValueError("TND requires concatenated sequences of 16384 tokens")
        prefixes = ((q.shape[0],),) * len(inputs)
    else:
        raise ValueError("Sparse Flash MLA CSA requires BSND or TND query layout")
    if batch < 1:
        raise ValueError("Sparse Flash MLA CSA requires a positive batch size")
    if not varlen and batch * SEQ_LEN > 2**31 - 1:
        raise ValueError("Sparse Flash MLA CSA requires token totals representable as int32")
    for name, tensor, dimensions, dtype, prefix in zip(INPUTS, inputs, TOKEN_SHAPES, INPUT_DTYPES, prefixes):
        shape = prefix + dimensions
        if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError(f"{name} requires contiguous {dtype} with shape {shape}")
        if tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous storage on the query device")
    if layouts is not None and any(layout != "ND" for layout in layouts.values()):
        raise ValueError("Sparse Flash MLA CSA requires contiguous ND storage")
    sinks = arguments["sinks"]
    if sinks is not None and (
        tuple(sinks.shape) != (64,)
        or str(sinks.dtype).removeprefix("torch.") != "float32"
        or sinks.device != q.device
        or not sinks.is_contiguous()
    ):
        raise ValueError("sinks requires contiguous float32 [64] on the query device")
    mode, ratio, scale = (arguments[name] for name in ("cmp_mask_mode", "cmp_ratio", "softmax_scale"))
    if mode != 3 or ratio != 1:
        raise ValueError("Sparse Flash MLA CSA requires cmp_mask_mode=3 and cmp_ratio=1")
    if not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite and representable as float32")
    want_lse = arguments["return_softmax_lse"]
    lse_shape = ((batch, 1, SEQ_LEN, 64) if q.ndim == 4 else (1, q.shape[0], 64)) if want_lse else (0,)
    return Invocation(
        (*inputs, sinks, *boundaries) if varlen else (*inputs, sinks),
        (OutputSpec(tuple(q.shape), "bfloat16", q.device), OutputSpec(lse_shape, "float32", q.device)),
        {"softmax_scale": scale, "return_softmax_lse": want_lse},
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            causal=True,
            auxiliary_outputs=("softmax_lse",) if want_lse else (),
        ),
    )


OPERATOR = OperatorDefinition(
    name="sparse_flash_mla_csa",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    schema=(
        "(Tensor q, Tensor ori_kv, Tensor cmp_kv, Tensor cmp_sparse_indices, Tensor cmp_topk_length, "
        "Tensor q_rope, Tensor ori_kv_rope, Tensor cmp_kv_rope, *, int cmp_mask_mode=3, "
        "int cmp_ratio=1, float softmax_scale=0.041666666666666664, "
        "Tensor? sinks=None, bool return_softmax_lse=False, Tensor? cu_seqlens_q=None, "
        "Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None) -> (Tensor, Tensor)"
    ),
    output_names=("attention_out", "softmax_lse"),
    infer=infer,
    description="BF16 compressed sparse MLA with 16K fixed-length and variable-length TND inputs.",
)
