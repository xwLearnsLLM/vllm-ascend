# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Backend-independent logical contract for attention.sparse_flash_attention_grad."""

from flashinfer.operators.models.glm_v5._sparse_grad_validation import validate_scale, validate_sequence_lengths
from flashinfer.operators.definition import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "glm_v5.sparse_flash_attention_grad"
INT64_MAX = (1 << 63) - 1
INPUT_NAMES = (
    "query",
    "key",
    "value",
    "sparse_indices",
    "d_out",
    "attn_out",
    "softmax_max",
    "softmax_sum",
    "query_rope",
    "key_rope",
    "sinks",
    "actual_seq_qlen",
    "actual_seq_kvlen",
)
OUTPUT_NAMES = ("dq", "dk", "dv", "dq_rope", "dk_rope", "d_sinks")
ATTR_NAMES = (
    "scale_value",
    "sparse_block_size",
    "layout",
    "sparse_mode",
    "win_left",
    "win_right",
    "attention_mode",
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _check_int(value, name):
    if type(value) is not int:
        raise ValueError(f"{name} must be int")


def infer(arguments, layouts):
    q = arguments["query"]
    k = arguments["key"]
    v = arguments["value"]
    idx = arguments["sparse_indices"]
    d_out = arguments["d_out"]
    attn_out = arguments["attn_out"]
    smax = arguments["softmax_max"]
    ssum = arguments["softmax_sum"]
    qr = arguments["query_rope"]
    kr = arguments["key_rope"]

    attrs = {name: arguments[name] for name in ATTR_NAMES}
    layout = attrs["layout"]
    if layout != "BSND":
        raise ValueError("sparse_flash_attention_grad requires BSND layout")

    dtype = _dtype(q)
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("sparse_flash_attention_grad requires float16 or bfloat16 query/key/value")
    for name, tensor in (("key", k), ("value", v), ("d_out", d_out), ("attn_out", attn_out)):
        if _dtype(tensor) != dtype:
            raise ValueError(f"{name} dtype must match query dtype {dtype}")
    if _dtype(idx) != "int32":
        raise ValueError("sparse_indices must have dtype int32")
    if _dtype(smax) != "float32" or _dtype(ssum) != "float32":
        raise ValueError("softmax_max and softmax_sum must have dtype float32")

    if (qr is None) != (kr is None):
        raise ValueError("query_rope and key_rope must be supplied together or both omitted")
    if qr is not None and (_dtype(qr) != dtype or _dtype(kr) != dtype):
        raise ValueError("query_rope and key_rope must match query dtype")

    for unsupported in ("sinks", "actual_seq_qlen", "actual_seq_kvlen"):
        if arguments[unsupported] is not None:
            raise ValueError(f"sparse_flash_attention_grad does not support {unsupported}")

    if len(q.shape) != 4 or len(k.shape) != 4 or tuple(v.shape) != tuple(k.shape):
        raise ValueError("BSND sparse_flash_attention_grad expects 4D query/key/value with matching key/value shape")
    batch, s1, heads, dim = q.shape
    kb, s2, kv_heads, kdim = k.shape
    if tuple(d_out.shape) != tuple(q.shape):
        raise ValueError("d_out shape must match query")
    if tuple(attn_out.shape) not in (tuple(q.shape), (batch * s1, heads, dim)):
        raise ValueError("BSND attn_out shape must match query or (B*S1, N1, 512)")
    if kb != batch:
        raise ValueError("query and key batch sizes must match")
    if not (1 <= batch <= 4096):
        raise ValueError("batch size must be in [1, 4096]")
    validate_sequence_lengths(s1, s2)
    if len(idx.shape) != 4 or tuple(idx.shape[:3]) != (batch, s1, 1):
        raise ValueError("BSND sparse_indices must have shape (B, S1, 1, TopK)")
    topk = idx.shape[3]
    if tuple(smax.shape) != (batch, 1, s1, heads) or tuple(ssum.shape) != (batch, 1, s1, heads):
        raise ValueError("BSND softmax_max and softmax_sum must have shape (B, 1, S1, N1)")

    if heads != 64 or kv_heads != 1 or dim != 512 or kdim != 512:
        raise ValueError("sparse_flash_attention_grad requires N1=64, N2=1, D=512")
    if topk < 1024 or topk > 8192 or topk % 1024 != 0:
        raise ValueError("sparse_flash_attention_grad requires TopK in {1024, 2048, ..., 8192}")
    if qr is not None:
        if tuple(qr.shape) != tuple(q.shape[:-1]) + (64,) or tuple(kr.shape) != tuple(k.shape[:-1]) + (64,):
            raise ValueError("query_rope and key_rope must have trailing head dim 64 matching query/key")

    validate_scale("scale_value", attrs["scale_value"])
    for name in ("sparse_block_size", "sparse_mode", "win_left", "win_right", "attention_mode"):
        _check_int(attrs[name], name)
    if attrs["sparse_block_size"] != 1:
        raise ValueError("sparse_block_size must be 1")
    if attrs["sparse_mode"] != 3:
        raise ValueError("sparse_mode must be 3 (rightDownCausal)")
    if attrs["win_left"] != INT64_MAX or attrs["win_right"] != INT64_MAX:
        raise ValueError("win_left and win_right must be INT64_MAX")
    if attrs["attention_mode"] != 0:
        raise ValueError("attention_mode must be 0")

    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("sparse_flash_attention_grad requires contiguous ND tensors")

    rope_q_shape = tuple(qr.shape) if qr is not None else (0,)
    rope_k_shape = tuple(kr.shape) if kr is not None else (0,)
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(tuple(q.shape), dtype, q.device),
            OutputSpec(tuple(k.shape), dtype, q.device),
            OutputSpec(tuple(v.shape), dtype, q.device),
            OutputSpec(rope_q_shape, dtype, q.device),
            OutputSpec(rope_k_shape, dtype, q.device),
            OutputSpec((0,), "float32", q.device),
        ),
        attrs,
        InferenceSpec(
            compute_dtype=dtype,
            accumulator_dtype="float32",
            attention_variant="mla",
            sparse_format="block_sparse",
            causal=True,
            kv_cache_type="dense",
        ),
    )


OPERATOR = OperatorDefinition(
    name="sparse_flash_attention_grad",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    schema=(
        "(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, Tensor d_out, Tensor attn_out, "
        "Tensor softmax_max, Tensor softmax_sum, float scale_value, int sparse_block_size, *, "
        "Tensor? query_rope=None, Tensor? key_rope=None, Tensor? sinks=None, "
        "Tensor? actual_seq_qlen=None, Tensor? actual_seq_kvlen=None, str layout='BSND', "
        "int sparse_mode=3, int win_left=9223372036854775807, int win_right=9223372036854775807, "
        "int attention_mode=0) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=OUTPUT_NAMES,
    infer=infer,
    description=(
        "MLA sparse flash attention backward with optional paired RoPE and the BSND layout. "
        "Returns (dq, dk, dv, dq_rope, dk_rope, d_sinks); unused optional gradients are empty (0,) tensors. "
        "Not graph capturable."
    ),
)
