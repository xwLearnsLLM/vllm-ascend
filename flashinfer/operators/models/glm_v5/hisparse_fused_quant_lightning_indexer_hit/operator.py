"""Score quantized index keys, classify causal TopK and build one shared copy plan per request."""

import torch

from flashinfer.operators import OperatorDefinition

NAME = "hisparse_fused_quant_lightning_indexer_hit"
OP = "glm_v5." + NAME
INT32_MAX = 2**31 - 1
TORCH_SCHEMA = (
    "(Tensor index_weights, Tensor query_dequant_scale, Tensor query, Tensor "
    "index_key_dequant_scale, Tensor index_key_cache, Tensor index_block_table, Tensor query_ends, "
    "Tensor seq_lens, Tensor num_valid_rows, Tensor cache_slot, Tensor empty_slots, Tensor "
    "slot_meta, Tensor(a!) score_keys, Tensor(b!) topk_src_ids, Tensor(c!) topk_dst_slots, "
    "Tensor(d!) topk_miss_counts, Tensor(e!) miss_src_ids, Tensor(f!) miss_dst_slots, Tensor(g!) "
    "miss_counts, int max_query_rows=14) -> ()"
)
MUTATES_ARGS = (
    "score_keys",
    "topk_src_ids",
    "topk_dst_slots",
    "topk_miss_counts",
    "miss_src_ids",
    "miss_dst_slots",
    "miss_counts",
)
INPUT_NAMES = (
    "index_weights",
    "query_dequant_scale",
    "query",
    "index_key_dequant_scale",
    "index_key_cache",
    "index_block_table",
    "query_ends",
    "seq_lens",
    "num_valid_rows",
    "cache_slot",
    "empty_slots",
    "slot_meta",
    "score_keys",
    "topk_src_ids",
    "topk_dst_slots",
    "topk_miss_counts",
    "miss_src_ids",
    "miss_dst_slots",
    "miss_counts",
)


def _axis(tensor, axis):
    if tensor.ndim <= axis:
        raise ValueError("Missing tensor axis")
    return tensor.size(axis)


def find_arguments(
    index_weights,
    query_dequant_scale,
    query,
    index_key_dequant_scale,
    index_key_cache,
    index_block_table,
    query_ends,
    seq_lens,
    num_valid_rows,
    cache_slot,
    empty_slots,
    slot_meta,
    score_keys,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    max_query_rows=14,
):
    """Check metadata without reading device data and pack the ACLNN arguments."""
    t, h = _axis(query, 0), _axis(query, 1)
    b, w = _axis(index_block_table, 0), _axis(index_block_table, 1)
    k, r = _axis(index_key_cache, 0), max_query_rows
    s, e = _axis(cache_slot, 1), _axis(empty_slots, 1)
    if not (
        1 <= b <= INT32_MAX // 14
        and 1 <= w <= 16384
        and 1 <= k <= INT32_MAX
        and 1 <= h <= 64
        and type(r) is int
        and 4 <= r <= 14
        and 1 <= t <= b * r
    ):
        raise ValueError("Invalid LIH batch, heads, index pages or max_query_rows")
    if not 128 <= s <= 2**21 or not 128 <= e <= 32768 or s % 128 or e % 128:
        raise ValueError("cache_slot and empty_slots require 128-aligned rows")
    if query.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("Expected INT8 or FP8 E4M3FN query")
    scale = torch.float16 if query.dtype == torch.int8 else torch.float32
    attributes = {
        "key_stride": index_key_cache.stride(0),
        "scale_stride": index_key_dequant_scale.stride(0),
        "weight_stride": index_weights.stride(0),
        "max_query_rows": r,
    }
    specs = (
        (index_weights, torch.bfloat16, (t, h)),
        (query_dequant_scale, scale, (t, h)),
        (query, query.dtype, (t, h, 128)),
        (index_key_dequant_scale, scale, (k, 128, 1)),
        (index_key_cache, query.dtype, (k, 128, 1, 128)),
        (index_block_table, torch.int32, (b, w)),
        (query_ends, torch.int32, (b,)),
        (seq_lens, torch.int32, (b,)),
        (num_valid_rows, torch.int32, (1,)),
        (cache_slot, torch.int16, (b, s)),
        (empty_slots, torch.int32, (b, e)),
        (slot_meta, torch.int32, (b, 6)),
        (score_keys, torch.uint16, (b, w * 128)),
        (topk_src_ids, torch.int32, (t, 1, 2048)),
        (topk_dst_slots, torch.int32, (t, 1, 2048)),
        (topk_miss_counts, torch.int32, (t,)),
        (miss_src_ids, torch.int32, (b, 32768)),
        (miss_dst_slots, torch.int32, (b, 32768)),
        (miss_counts, torch.int32, (b,)),
    )
    device = index_weights.device
    if device.type not in ("meta", torch._C._get_privateuse1_backend_name()):
        raise ValueError("Expected NPU or Meta tensors")
    for name, (tensor, dtype, shape) in zip(INPUT_NAMES, specs):
        if tensor.device != device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {dtype} {shape} on {device}")
        if name in ("index_weights", "index_key_cache", "index_key_dequant_scale"):
            pitch = shape[1] * 128 if name == "index_key_cache" else shape[1]
            if (
                not pitch <= tensor.stride(0) < 2**32
                or tensor.stride(1) != (128 if name == "index_key_cache" else 1)
                or (name == "index_key_cache" and tensor.stride(3) != 1)
            ):
                raise ValueError(f"Invalid row stride for {name}")
            continue
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    tensors = tuple(spec[0] for spec in specs)
    # The generated ACLNN signature takes storage owners before attributes and outputs.
    tensors += tensors[12:]
    return tensors, attributes


def _dispatch(
    index_weights,
    query_dequant_scale,
    query,
    index_key_dequant_scale,
    index_key_cache,
    index_block_table,
    query_ends,
    seq_lens,
    num_valid_rows,
    cache_slot,
    empty_slots,
    slot_meta,
    score_keys,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    max_query_rows=14,
):
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    tensors, attributes = find_arguments(
        index_weights,
        query_dequant_scale,
        query,
        index_key_dequant_scale,
        index_key_cache,
        index_block_table,
        query_ends,
        seq_lens,
        num_valid_rows,
        cache_slot,
        empty_slots,
        slot_meta,
        score_keys,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        miss_src_ids,
        miss_dst_slots,
        miss_counts,
        max_query_rows,
    )
    decision = dispatch(build_signature(OP, tensors), current_hardware())
    run_selected(decision.kernel_id, *tensors, **attributes)


def _meta(
    index_weights,
    query_dequant_scale,
    query,
    index_key_dequant_scale,
    index_key_cache,
    index_block_table,
    query_ends,
    seq_lens,
    num_valid_rows,
    cache_slot,
    empty_slots,
    slot_meta,
    score_keys,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    max_query_rows=14,
):
    find_arguments(
        index_weights,
        query_dequant_scale,
        query,
        index_key_dequant_scale,
        index_key_cache,
        index_block_table,
        query_ends,
        seq_lens,
        num_valid_rows,
        cache_slot,
        empty_slots,
        slot_meta,
        score_keys,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        miss_src_ids,
        miss_dst_slots,
        miss_counts,
        max_query_rows,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (AscendCOp("flashinfer::" + NAME, TORCH_SCHEMA, _dispatch, _meta, MUTATES_ARGS),)


OPERATOR = OperatorDefinition(
    name=NAME,
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    public_entry="flashinfer.operators.models.glm_v5." + NAME + ".interface:" + NAME,
    torch_declarations=torch_declarations,
    description="Score quantized index keys, classify causal TopK and build one shared copy plan per request.",
)
