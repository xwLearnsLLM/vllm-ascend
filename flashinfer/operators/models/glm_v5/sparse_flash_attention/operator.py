# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""GLM V5 SFA with shared latent KV, separate RoPE and right-aligned causal indices."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec
from .validated import validate_values

INPUT_NAMES = (
    "query",
    "key",
    "value",
    "sparse_indices",
    "block_table",
    "actual_seq_lengths_kv",
    "query_rope",
    "key_rope",
)
ATTRIBUTE_NAMES = (
    "scale_value",
    "sparse_block_size",
    "layout_query",
    "layout_kv",
    "sparse_mode",
    "attention_mode",
    "return_softmax_lse",
)


def _check_tensor(name, tensor, shape, dtype):
    if tensor is None or tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
        raise ValueError(f"{name} requires {dtype} with shape {shape}")


def _check_kv(arguments, batch, seq):
    key = arguments["key"]
    table, lengths = arguments["block_table"], arguments["actual_seq_lengths_kv"]
    if arguments["layout_kv"] == "BSND":
        if (batch, seq) != (1, 16384) or not arguments["return_softmax_lse"]:
            raise ValueError("BSND requires B=1, S1=S2=16384 and return_softmax_lse=True")
        if table is not None or lengths is not None:
            raise ValueError("BSND does not use block_table or actual_seq_lengths_kv")
        return (batch, seq, 1, 512)
    if arguments["layout_kv"] != "PA_BSND" or arguments["return_softmax_lse"]:
        raise ValueError("paged KV requires PA_BSND and return_softmax_lse=False")
    if table is None or len(table.shape) != 2 or table.shape[1] <= 0:
        raise ValueError("PA_BSND requires a nonempty block_table [B,P]")
    pages = table.shape[1]
    _check_tensor("block_table", table, (batch, pages), "int32")
    _check_tensor("actual_seq_lengths_kv", lengths, (batch,), "int32")
    if len(key.shape) != 4 or key.shape[0] <= 0:
        raise ValueError("PA_BSND requires a nonempty KV pool [M,128,1,512]")
    if max(key.shape[0] * 128, pages * 128, batch * pages, batch * seq * 2048) > 2**31 - 1:
        raise ValueError("paged KV addressing exceeds the int32 range")
    return (key.shape[0], 128, 1, 512)


def _shared_kv(k, v):
    return k is v or (k.stride() == v.stride() and k.data_ptr() == v.data_ptr())


def _model_case(q, k, v, paged):
    # Keep storage and device access out of fake/meta calls.
    if q.device.type != "npu" or not _shared_kv(k, v):
        return None
    import torch

    if not torch.npu.get_device_name(q.device).replace(" ", "").startswith(("Ascend950DT", "Ascend950PR")):
        return None
    return "paged" if paged else "training"


def infer(arguments, layouts):
    q, k, v = (arguments[name] for name in ("query", "key", "value"))
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}
    if attrs["layout_query"] != "BSND" or len(q.shape) != 4 or min(q.shape[:2]) <= 0:
        raise ValueError("query requires BSND with positive batch and sequence lengths")
    if layouts is not None and any(layout != "ND" for layout in layouts.values()):
        raise ValueError("GLM V5 SparseFlashAttention requires contiguous ND tensors")
    for name, required in (("sparse_block_size", 1), ("sparse_mode", 3), ("attention_mode", 2)):
        if type(attrs[name]) is not int or attrs[name] != required:
            raise ValueError(f"{name} must be {required}")
    if type(attrs["return_softmax_lse"]) is not bool:
        raise ValueError("return_softmax_lse must be bool")
    scale = attrs["scale_value"]
    if type(scale) not in (float, int) or not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("scale_value must be finite and representable as float32")
    batch, seq = q.shape[:2]
    _check_tensor("query", q, (batch, seq, 64, 512), "bfloat16")
    _check_tensor("sparse_indices", arguments["sparse_indices"], (batch, seq, 1, 2048), "int32")
    kv_shape = _check_kv(arguments, batch, seq)
    _check_tensor("key", k, kv_shape, "bfloat16")
    _check_tensor("value", v, kv_shape, "bfloat16")
    _check_tensor("query_rope", arguments["query_rope"], (batch, seq, 64, 64), "bfloat16")
    _check_tensor("key_rope", arguments["key_rope"], (*kv_shape[:-1], 64), "bfloat16")
    paged = attrs["layout_kv"] == "PA_BSND"
    case = _model_case(q, k, v, paged) if layouts is not None else None
    aux = (0,) if paged else (batch, 1, seq, 64)
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(tuple(q.shape), "bfloat16", q.device),
            OutputSpec(aux, "float32", q.device),
            OutputSpec(aux, "float32", q.device),
        ),
        attrs,
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            sparse_format="block_sparse",
            causal=True,
            kv_cache_type="paged" if paged else "dense",
            auxiliary_outputs=() if paged else ("softmax_max", "softmax_sum"),
        ),
        specializations=(("sfa_model_case", case),) if case else (),
    )


OPERATOR = OperatorDefinition(
    name="sparse_flash_attention",
    domain="glm_v5",
    model="glm_v5",
    op="glm_v5.sparse_flash_attention",
    schema=(
        "(Tensor query, Tensor key, Tensor value, Tensor sparse_indices, float scale_value, *, "
        "Tensor? block_table=None, Tensor? actual_seq_lengths_kv=None, Tensor? query_rope=None, "
        "Tensor? key_rope=None, int sparse_block_size=1, str layout_query='BSND', str layout_kv='BSND', "
        "int sparse_mode=3, int attention_mode=2, bool return_softmax_lse=False) -> (Tensor, Tensor, Tensor)"
    ),
    output_names=("attention_out", "softmax_max", "softmax_sum"),
    infer=infer,
    validate_values=validate_values,
    fastpath_guard=lambda args: _shared_kv(args["key"], args["value"]),
    description=(
        "GLM V5 sparse attention on Ascend 950 with shared latent KV and separate RoPE. "
        "Returns attention_out, softmax_max and softmax_sum. The last two are empty for paged KV."
    ),
)
