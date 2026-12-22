# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Backend-independent logical contract for attention.sparse_flash_mla_grad."""

from flashinfer.operators.models.glm_v5._sparse_grad_validation import validate_scale, validate_sequence_lengths
from flashinfer.operators.definition import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "glm_v5.sparse_flash_mla_grad"
INPUT_NAMES = (
    "q",
    "dout",
    "attn_out",
    "softmax_lse",
    "ori_kv",
    "cmp_kv",
    "cmp_sparse_indices",
    "ori_sparse_indices",
    "cu_seqlens_q",
    "cu_seqlens_ori_kv",
    "cu_seqlens_cmp_kv",
    "seqused_q",
    "seqused_ori_kv",
    "seqused_cmp_kv",
    "cmp_residual_kv",
    "ori_topk_length",
    "cmp_topk_length",
    "sinks",
    "metadata",
    "query_rope",
    "ori_key_rope",
    "cmp_key_rope",
)
OUTPUT_NAMES = (
    "dq",
    "dori_kv",
    "dcmp_kv",
    "dsinks",
    "ori_softmax_l1_norm",
    "cmp_softmax_l1_norm",
    "dq_rope",
    "dori_key_rope",
    "dcmp_key_rope",
)
ATTR_NAMES = (
    "softmax_scale",
    "cmp_ratio",
    "ori_mask_mode",
    "cmp_mask_mode",
    "ori_win_left",
    "ori_win_right",
    "layout_q",
    "layout_kv",
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    q = arguments["q"]
    dout = arguments["dout"]
    attn_out = arguments["attn_out"]
    lse = arguments["softmax_lse"]
    ori_kv = arguments["ori_kv"]
    cmp_kv = arguments["cmp_kv"]
    indices = arguments["cmp_sparse_indices"]
    seq_q = arguments["seqused_q"]
    seq_ori = arguments["seqused_ori_kv"]
    seq_cmp = arguments["seqused_cmp_kv"]
    cmp_res = arguments["cmp_residual_kv"]
    cmp_topk_len = arguments["cmp_topk_length"]
    qr = arguments["query_rope"]
    okr = arguments["ori_key_rope"]
    ckr = arguments["cmp_key_rope"]

    for unsupported in (
        "ori_sparse_indices",
        "cu_seqlens_q",
        "cu_seqlens_ori_kv",
        "cu_seqlens_cmp_kv",
        "ori_topk_length",
        "sinks",
    ):
        if arguments[unsupported] is not None:
            raise ValueError(f"sparse_flash_mla_grad does not support {unsupported}")

    attrs = {name: arguments[name] for name in ATTR_NAMES}
    lq = attrs["layout_q"]
    lk = attrs["layout_kv"]
    if lq != "BSND" or lk != "BSND":
        raise ValueError("sparse_flash_mla_grad requires BSND for both layouts")

    dtype = _dtype(q)
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("sparse_flash_mla_grad requires float16 or bfloat16 q/dout/attn_out/ori_kv/cmp_kv")
    for name, tensor in (("dout", dout), ("attn_out", attn_out), ("ori_kv", ori_kv), ("cmp_kv", cmp_kv)):
        if _dtype(tensor) != dtype:
            raise ValueError(f"{name} dtype must match q dtype {dtype}")
    if _dtype(lse) != "float32":
        raise ValueError("softmax_lse must have dtype float32")
    if _dtype(indices) != "int32":
        raise ValueError("cmp_sparse_indices must have dtype int32")

    ropes = (qr, okr, ckr)
    if any(t is not None for t in ropes) and not all(t is not None for t in ropes):
        raise ValueError("query_rope, ori_key_rope and cmp_key_rope must be supplied together or all omitted")
    if qr is not None and any(_dtype(t) != dtype for t in ropes):
        raise ValueError("RoPE tensors must match q dtype")

    if len(q.shape) != 4 or len(ori_kv.shape) != 4 or len(cmp_kv.shape) != 4:
        raise ValueError("BSND sparse_flash_mla_grad expects 4D q, ori_kv and cmp_kv")
    if tuple(dout.shape) != tuple(q.shape) or tuple(attn_out.shape) != tuple(q.shape):
        raise ValueError("dout and attn_out shapes must match q")
    batch, s1, heads, dim = q.shape
    ob, s2_ori, on2, odim = ori_kv.shape
    cb, s2_cmp, cn2, cdim = cmp_kv.shape
    if ob != batch or cb != batch:
        raise ValueError("q, ori_kv and cmp_kv batch sizes must match")
    if not (1 <= batch <= 4096):
        raise ValueError("batch size must be in [1, 4096]")
    validate_sequence_lengths(s1, s2_ori, s2_cmp)
    if tuple(lse.shape) != (batch, 1, s1, heads):
        raise ValueError("BSND softmax_lse must have shape (B, 1, S1, N1)")
    if len(indices.shape) != 4 or tuple(indices.shape[:3]) != (batch, s1, 1):
        raise ValueError("BSND cmp_sparse_indices must have shape (B, S1, 1, TopK)")
    topk = indices.shape[3]
    expected_topk_len_shape = (batch, s1, 1)

    for name, tensor in (
        ("seqused_q", seq_q),
        ("seqused_ori_kv", seq_ori),
        ("seqused_cmp_kv", seq_cmp),
        ("cmp_residual_kv", cmp_res),
    ):
        if tensor is not None and (_dtype(tensor) != "int32" or tuple(tensor.shape) != (batch,)):
            raise ValueError(f"{name} must be 1D int32 with shape ({batch},)")
    if cmp_topk_len is not None and (
        _dtype(cmp_topk_len) != "int32" or tuple(cmp_topk_len.shape) != expected_topk_len_shape
    ):
        raise ValueError(f"cmp_topk_length must be int32 with shape {expected_topk_len_shape}")

    if heads != 64 or on2 != 1 or cn2 != 1 or dim != 512 or odim != 512 or cdim != 512:
        raise ValueError("sparse_flash_mla_grad requires N1=64, N2=1, D=512")
    if topk < 128 or topk > 8192 or topk % 128 != 0:
        raise ValueError("sparse_flash_mla_grad requires TopK in [128, 8192] as a multiple of 128")
    if qr is not None:
        if (
            tuple(qr.shape) != tuple(q.shape[:-1]) + (64,)
            or tuple(okr.shape) != tuple(ori_kv.shape[:-1]) + (64,)
            or tuple(ckr.shape) != tuple(cmp_kv.shape[:-1]) + (64,)
        ):
            raise ValueError("RoPE tensors must have trailing head dim 64 matching q/ori_kv/cmp_kv")

    validate_scale("softmax_scale", attrs["softmax_scale"])
    for name in ("cmp_ratio", "ori_mask_mode", "cmp_mask_mode", "ori_win_left", "ori_win_right"):
        if type(attrs[name]) is not int:
            raise ValueError(f"{name} must be int")
    if attrs["cmp_ratio"] not in (1, 4):
        raise ValueError("cmp_ratio must be in {1, 4}")
    if attrs["cmp_ratio"] == 4 and cmp_res is None:
        raise ValueError("cmp_residual_kv is required for compressed causal attention with ratio 4")
    if attrs["ori_mask_mode"] != 4:
        raise ValueError("ori_mask_mode must be 4 (sliding window)")
    if attrs["cmp_mask_mode"] != 3:
        raise ValueError("cmp_mask_mode must be 3 (causal)")
    if attrs["ori_win_left"] != 127 or attrs["ori_win_right"] != 0:
        raise ValueError("ori_win_left must be 127 and ori_win_right must be 0")

    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("sparse_flash_mla_grad requires contiguous ND tensors")

    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(tuple(q.shape), dtype, q.device),
            OutputSpec(tuple(ori_kv.shape), dtype, q.device),
            OutputSpec(tuple(cmp_kv.shape), dtype, q.device),
            OutputSpec((0,), "float32", q.device),
            OutputSpec((0,), "float32", q.device),
            OutputSpec(tuple(indices.shape), "float32", q.device),
            OutputSpec(tuple(qr.shape) if qr is not None else (0,), dtype, q.device),
            OutputSpec(tuple(okr.shape) if okr is not None else (0,), dtype, q.device),
            OutputSpec(tuple(ckr.shape) if ckr is not None else (0,), dtype, q.device),
        ),
        attrs,
        InferenceSpec(
            compute_dtype=dtype,
            accumulator_dtype="float32",
            attention_variant="mla",
            sparse_format="block_sparse",
            causal=True,
            sliding_window=True,
            kv_cache_type="dense",
            auxiliary_outputs=("cmp_softmax_l1_norm",),
        ),
    )


def validate_values(arguments):
    """Validate effective lengths and compression residuals in eager mode."""
    for name, tensor, limit in (
        ("seqused_q", arguments["seqused_q"], arguments["q"].shape[1]),
        ("seqused_ori_kv", arguments["seqused_ori_kv"], arguments["ori_kv"].shape[1]),
        ("seqused_cmp_kv", arguments["seqused_cmp_kv"], arguments["cmp_kv"].shape[1]),
    ):
        if tensor is None:
            continue
        vals = [int(x) for x in tensor.cpu().tolist()]
        if any(v < 0 or v > limit for v in vals):
            raise ValueError(f"BSND {name} values must be in [0, {limit}]")
    res = arguments["cmp_residual_kv"]
    if res is not None:
        vals = [int(x) for x in res.cpu().tolist()]
        if any(v < 0 for v in vals):
            raise ValueError("cmp_residual_kv values must be non-negative")


OPERATOR = OperatorDefinition(
    name="sparse_flash_mla_grad",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    schema=(
        "(Tensor q, Tensor dout, Tensor attn_out, Tensor softmax_lse, Tensor ori_kv, Tensor cmp_kv, "
        "Tensor cmp_sparse_indices, float softmax_scale, int cmp_ratio, *, "
        "Tensor? ori_sparse_indices=None, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
        "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, "
        "Tensor? seqused_cmp_kv=None, Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, "
        "Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? metadata=None, "
        "int ori_mask_mode=4, int cmp_mask_mode=3, int ori_win_left=127, int ori_win_right=0, "
        "str layout_q='BSND', str layout_kv='BSND', Tensor? query_rope=None, "
        "Tensor? ori_key_rope=None, Tensor? cmp_key_rope=None) -> "
        "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    description=(
        "Dual-bank MLA sparse attention backward (sliding-window ori_kv + sparse cmp_kv) with optional "
        "3-way RoPE and the BSND layout. Always returns a 9-tuple; unused optional outputs are empty (0,) tensors. "
        "Not graph capturable."
    ),
)
