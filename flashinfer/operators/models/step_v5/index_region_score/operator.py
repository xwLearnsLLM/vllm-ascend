# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Weighted head scores and request-local region selection."""

import math
from functools import partial

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "step_v5.index_region_score"
INPUT_NAMES = ("query", "weights", "key_summary", "actual_kv_lengths", "block_table", "cu_seq_lens")
ATTRIBUTE_NAMES = (
    "mask_mode",
    "head_scale",
    "cache_mode",
    "max_region_len",
    "region_size",
    "top_k",
    "sort_mode",
    "return_score",
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    q, weights, key, lengths, table, cu = (arguments[name] for name in INPUT_NAMES)
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}
    for name in ("mask_mode", "cache_mode", "max_region_len", "region_size", "top_k", "sort_mode"):
        if type(attrs[name]) is not int:
            raise ValueError(name + " must be an integer")
    if not 1 <= attrs["top_k"] <= 4096:
        raise ValueError("top_k must be in [1,4096]")
    if attrs["sort_mode"] != 0:
        raise ValueError("sort_mode must be 0 (ascending region ID)")
    if not 1 <= attrs["region_size"] <= 2**31 - 1:
        raise ValueError("region_size must be in [1,2147483647]")
    scale = attrs["head_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("head_scale must be finite and representable as float32")
    if type(attrs["return_score"]) is not bool:
        raise ValueError("return_score must be bool")
    if len(q.shape) != 4 or any(int(d) <= 0 for d in q.shape):
        raise ValueError("query requires positive [T,G,H,D] dimensions")
    tokens, groups, heads, dim = q.shape
    if tokens > 2**31 - 1 or groups > 2**32 - 1 or (groups != 1 and groups % 4):
        raise ValueError("T must fit int32 and G must be 1 or a multiple of 4 fitting uint32")
    dtype = _dtype(q)
    if (attrs["cache_mode"], attrs["mask_mode"]) != (1, 3):
        raise ValueError("IRS requires paged causal inputs")
    if lengths is None or table is None or cu is None:
        raise ValueError("IRS requires actual_kv_lengths, block_table and cu_seq_lens")
    if not 4 <= heads <= 128 or heads % 4 or dim not in (128, 256):
        raise ValueError("H must be a multiple of 4 in [4,128] and D must be 128 or 256")
    if dtype not in ("float8_e4m3fn", "float16", "bfloat16") or _dtype(key) != dtype:
        raise ValueError("query and key_summary must share float8_e4m3fn, float16 or bfloat16 dtype")
    if dim == 128 and dtype == "float8_e4m3fn":
        raise ValueError("D128 requires float16 or bfloat16 inputs")
    if tuple(weights.shape) != (tokens, groups, heads) or _dtype(weights) not in ("float16", "bfloat16", "float32"):
        raise ValueError("weights requires [T,G,H] and float16, bfloat16 or float32 dtype")
    if len(key.shape) != 4 or key.shape[2:] != (1, dim) or any(int(d) <= 0 for d in key.shape):
        raise ValueError("paged key_summary requires positive [num_blocks,block_size,1,D] dimensions")
    if key.shape[1] > 1024:
        raise ValueError("paged block_size (regions per block) must be in [1,1024]")
    if len(table.shape) != 2 or min(table.shape) <= 0 or _dtype(table) != "int32":
        raise ValueError("paged mode requires int32 block_table[N,C]")
    requests = table.shape[0]
    if tuple(cu.shape) != (requests + 1,) or _dtype(cu) != "int32":
        raise ValueError("paged mode requires int32 cu_seq_lens[N+1]")
    regions = attrs["max_region_len"]
    if not 0 <= regions <= min(table.shape[1] * key.shape[1], 2**31 - 1):
        raise ValueError("max_num_regions must fit block-table capacity and int32")
    if tuple(lengths.shape) != (requests,) or _dtype(lengths) != "int32":
        raise ValueError("actual_kv_lengths requires causal mode and int32 [N]")
    if regions > 16777216 or tokens * groups > 2**32 - 1:
        raise ValueError("dimensions exceed selector address limits")
    score_shape = (groups, tokens, regions) if attrs["return_score"] else (0,)
    width = (attrs["top_k"] + 8) // 8 * 8
    gbsa_shape = (groups, tokens, width)
    counts_shape = (groups, tokens)
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(score_shape, "float32", q.device),
            OutputSpec(gbsa_shape, "int32", q.device),
            OutputSpec(counts_shape, "int32", q.device),
        ),
        attrs,
        InferenceSpec(compute_dtype=dtype, accumulator_dtype="float32", causal=True, kv_cache_type="paged"),
    )


_TORCH_SCHEMA = (
    "(Tensor query, Tensor weights, Tensor key_summary, Tensor actual_kv_lengths, "
    "Tensor block_table, Tensor cu_seq_lens, *, int max_num_regions, float head_scale=1.0, "
    "int region_size=8, int top_k=512, "
    "bool return_score=False) -> (Tensor?, Tensor, Tensor)"
)


def _torch_call(
    query,
    weights,
    key_summary,
    actual_kv_lengths,
    block_table,
    cu_seq_lens,
    *,
    max_num_regions,
    head_scale=1.0,
    region_size=8,
    top_k=512,
    return_score=False,
    metadata_only=False,
):
    arguments = locals().copy()
    arguments.pop("metadata_only")
    arguments["max_region_len"] = arguments.pop("max_num_regions")
    arguments.update(mask_mode=3, cache_mode=1, sort_mode=0)
    from flashinfer.operators.runtime import execute, fake

    score, idx, counts = (fake if metadata_only else execute)(OP, arguments)
    return score if return_score else None, idx, counts


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::step_v5_index_region_score",
            _TORCH_SCHEMA,
            _torch_call,
            partial(_torch_call, metadata_only=True),
        ),
    )


OPERATOR = OperatorDefinition(
    name="index_region_score",
    domain="step_v5",
    model="step_v5",
    op=OP,
    public_entry="flashinfer.operators.models.step_v5.index_region_score.api:index_region_score",
    torch_declarations=torch_declarations,
    output_names=("score", "idx", "counts"),
    infer=infer,
    tensor_shapes=(("T", "G", "H", "D"), ("T", "G", "H")),
    description=(
        "Sum weighted ReLU query-key products over heads, then select request-local regions. "
        "The only supported sort_mode is 0, which returns selected IDs in ascending region ID order. "
        "IDs are padded with -1. Score values are defined only for visible regions "
        "within the logical region extent. Values outside that range are unspecified. "
        "return_score=False returns no public Score and uses bounded workspace."
        " Returns (idx,counts), or (score,idx,counts) when requested, with the current region appended "
        "and idx capacity aligned to eight int32 elements."
    ),
)
