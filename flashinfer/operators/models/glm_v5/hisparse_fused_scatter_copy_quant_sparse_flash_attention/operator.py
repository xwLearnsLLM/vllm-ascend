"""HiSparse fused scatter-copy-quant sparse flash attention (Copy-SFA).

``hisparse_fused_scatter_copy_quant_sparse_flash_attention`` keeps the argument list of the
vllm-ascend operator: fifteen required tensors, an optional RoPE view and one fresh output. The packed HBM KV cache
``hbm_kv_bytes`` receives the copied pages in place, so it carries the ``Tensor(a!)`` mutation
mark; ``attention_out`` is allocated by the operator and returned.
"""

import math
from dataclasses import replace

import torch

from flashinfer.operators import OperatorDefinition, OutputSpec

OP = "glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention"

TORCH_SCHEMA = (
    "(Tensor query, Tensor(a!) hbm_kv_bytes, Tensor dram_kv_bytes, Tensor source_block_table, "
    "Tensor resident_block_table, Tensor hot_block_table, Tensor actual_seq_lengths_query, "
    "Tensor actual_seq_lengths_key, Tensor is_first_fill, Tensor topk_src_ids, Tensor topk_dst_slots, "
    "Tensor topk_miss_counts, Tensor copy_src_ids, Tensor copy_dst_slots, Tensor copy_counts, "
    "Tensor? query_rope=None, *, float scale_value, int resident_block_null_value) -> (Tensor)"
)
MUTATES_ARGS = ("hbm_kv_bytes",)
INPUT_NAMES = (
    "query",
    "hbm_kv_bytes",
    "dram_kv_bytes",
    "source_block_table",
    "resident_block_table",
    "hot_block_table",
    "actual_seq_lengths_query",
    "actual_seq_lengths_key",
    "is_first_fill",
    "topk_src_ids",
    "topk_dst_slots",
    "topk_miss_counts",
    "copy_src_ids",
    "copy_dst_slots",
    "copy_counts",
)
OUTPUT_NAMES = ("attention_out",)
ATTRIBUTE_NAMES = (
    "scale_value",
    "hbm_page_stride",
    "dram_page_stride",
    "source_table_stride",
    "resident_table_stride",
    "hot_table_stride",
    "resident_block_null_value",
    "query_token_stride",
    "query_head_stride",
    "rope_token_stride",
    "rope_head_stride",
)

QUERY_DIM = 576
ATTENTION_OUTPUT_DIM = 512
PACKED_KV_ROW_BYTES = 656
TOPK_CAPACITY = 2048
COPY_CAPACITY = 32768
MAX_QUERY_COUNT = 16
MAX_KV_BLOCK_SIZE = 4096
MAX_HEAD_COUNT = 128
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
UINT32_MAX = 2**32 - 1
INT64_MAX = 2**63 - 1
FLOAT32_MAX = 3.4028234663852886e38
QUERY_DTYPES = (torch.bfloat16, torch.float16)
_SPELLING = {torch.bfloat16: "BFloat16", torch.float16: "Half", torch.int8: "Char", torch.int32: "Int"}
_NAME = {torch.bfloat16: "bfloat16", torch.float16: "float16"}


def _check_dense(tensor, device, name, dtype, shape):
    """Contiguous tensor of the given shape, dtype and device."""
    if (
        tensor.device != device
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tuple(tensor.shape) != tuple(shape)
    ):
        raise ValueError(f"{name} must be contiguous {_SPELLING[dtype]} {list(shape)} on {device}.")


def find_arguments(
    query,
    hbm_kv_bytes,
    dram_kv_bytes,
    source_block_table,
    resident_block_table,
    hot_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    is_first_fill,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    copy_src_ids,
    copy_dst_slots,
    copy_counts,
    scale_value,
    resident_block_null_value,
    query_rope=None,
):
    """Check all input metadata without reading device data."""
    if query.dim() != 3 or actual_seq_lengths_query.dim() != 1:
        raise ValueError("query must be rank three and actual_seq_lengths_query must be rank one.")
    device = query.device
    tokens, heads = query.shape[0], query.shape[1]
    batch = actual_seq_lengths_query.shape[0]
    if device.type not in (torch._C._get_privateuse1_backend_name(), "meta"):
        raise ValueError("Copy-SFA requires NPU or Meta tensors.")
    if not (
        query.shape[2] == (QUERY_DIM if query_rope is None else ATTENTION_OUTPUT_DIM)
        and 1 <= heads <= MAX_HEAD_COUNT
        and (heads & (heads - 1)) == 0
        and 1 <= batch <= INT32_MAX // MAX_QUERY_COUNT
        and 1 <= tokens <= MAX_QUERY_COUNT * batch
    ):
        raise ValueError(
            "query must be [T, H, 576] or [T, H, 512] with query_rope, H a power of two in 1..128 and 0 < T <= 16 * B."
        )
    if query.dtype not in QUERY_DTYPES:
        raise ValueError("query requires BFloat16 or Half.")
    if type(resident_block_null_value) is not int or not INT32_MIN <= resident_block_null_value <= INT32_MAX:
        raise ValueError("resident_block_null_value must fit int32.")
    scale = float(scale_value)
    if not math.isfinite(scale) or abs(scale) > FLOAT32_MAX:
        raise ValueError("scale_value must be finite float32.")

    for name, kv in (("hbm_kv_bytes", hbm_kv_bytes), ("dram_kv_bytes", dram_kv_bytes)):
        if kv.dim() != 4:
            raise ValueError(f"{name} must be int8 [blocks, P, 1, 656] on {device}.")
        blocks, page = kv.shape[0], kv.shape[1]
        # Dense token rows; the page pitch (stride 0) may be padded.
        if (
            not 1 <= blocks <= UINT32_MAX
            or not 1 <= page <= MAX_KV_BLOCK_SIZE
            or page & (page - 1)
            or kv.shape[2] != 1
            or kv.shape[3] != PACKED_KV_ROW_BYTES
            or kv.dtype != torch.int8
            or kv.stride(3) != 1
            or kv.stride(1) != PACKED_KV_ROW_BYTES
            or not page * PACKED_KV_ROW_BYTES <= kv.stride(0) <= INT64_MAX // blocks
            or kv.device != device
        ):
            raise ValueError(
                f"{name} must be int8 [blocks, P, 1, 656] with P a power of two in 1..4096, dense token rows "
                f"and a page pitch of at least P * 656 bytes on {device}."
            )
    if hbm_kv_bytes.shape[1] != dram_kv_bytes.shape[1]:
        raise ValueError("hbm_kv_bytes and dram_kv_bytes require the same block size.")

    # Row strides of the tables and of the KV pages become ACLNN attributes.
    strides = {}
    for name, table in (
        ("source_block_table", source_block_table),
        ("resident_block_table", resident_block_table),
        ("hot_block_table", hot_block_table),
    ):
        if (
            table.dim() != 2
            or table.shape[0] != batch
            or not 1 <= table.shape[1] <= INT32_MAX
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or table.stride(0) < table.shape[1]
            or table.device != device
        ):
            raise ValueError(
                f"{name} must be int32 [B, W] with dense columns and a row stride of at least W on {device}."
            )
        strides[name] = table.stride(0)
    if query_rope is None:
        _check_dense(query, device, "query", query.dtype, (tokens, heads, QUERY_DIM))
    elif (
        query_rope.device != device
        or query_rope.dtype != query.dtype
        or tuple(query_rope.shape) != (tokens, heads, QUERY_DIM - ATTENTION_OUTPUT_DIM)
    ):
        raise ValueError("query_rope must be [T, H, 64] with the query dtype and device.")
    for name, vector in (
        ("actual_seq_lengths_query", actual_seq_lengths_query),
        ("actual_seq_lengths_key", actual_seq_lengths_key),
        ("is_first_fill", is_first_fill),
        ("copy_counts", copy_counts),
    ):
        _check_dense(vector, device, name, torch.int32, (batch,))
    _check_dense(topk_miss_counts, device, "topk_miss_counts", torch.int32, (tokens,))
    for name, matrix in (("topk_src_ids", topk_src_ids), ("topk_dst_slots", topk_dst_slots)):
        _check_dense(matrix, device, name, torch.int32, (tokens, 1, TOPK_CAPACITY))
    for name, matrix in (("copy_src_ids", copy_src_ids), ("copy_dst_slots", copy_dst_slots)):
        _check_dense(matrix, device, name, torch.int32, (batch, 1, COPY_CAPACITY))

    tensors = (
        query,
        hbm_kv_bytes,
        dram_kv_bytes,
        source_block_table,
        resident_block_table,
        hot_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        is_first_fill,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        copy_src_ids,
        copy_dst_slots,
        copy_counts,
        query_rope,
    )
    attributes = {
        "scale_value": scale,
        "hbm_page_stride": hbm_kv_bytes.stride(0),
        "dram_page_stride": dram_kv_bytes.stride(0),
        "source_table_stride": strides["source_block_table"],
        "resident_table_stride": strides["resident_block_table"],
        "hot_table_stride": strides["hot_block_table"],
        "resident_block_null_value": resident_block_null_value,
        "query_token_stride": query.stride(0) if query_rope is not None else 0,
        "query_head_stride": query.stride(1) if query_rope is not None else 0,
        "rope_token_stride": query_rope.stride(0) if query_rope is not None else 0,
        "rope_head_stride": query_rope.stride(1) if query_rope is not None else 0,
    }
    return tensors, attributes


def _output(query):
    return (query.shape[0], query.shape[1], ATTENTION_OUTPUT_DIM)


def _direct_split(hardware, tensors, scale):
    """Mirror the A5 tiling limits for split views. Packed queries need no Python routing."""
    query, hbm, _, _, resident, hot, ends = tensors[:7]
    return (
        hardware.soc_model == "Ascend950"
        and (not hardware.aicore_count or hardware.aicore_count >= 32)
        and query.dtype == torch.bfloat16
        and scale >= 1e-45  # must remain positive in float32
        and ends.numel() <= 128
        and query.shape[0] <= 2048
        and max(resident.shape[1], hot.shape[1]) <= 8192
        and hbm.stride(0) % PACKED_KV_ROW_BYTES == 0
        and hbm.stride(0) // PACKED_KV_ROW_BYTES <= INT32_MAX // hbm.shape[0]
        and all(t.stride(2) == 1 and t.size(2) <= t.stride(1) <= INT32_MAX // 2 for t in (query, tensors[-1]))
    )


def _dispatch(
    query,
    hbm_kv_bytes,
    dram_kv_bytes,
    source_block_table,
    resident_block_table,
    hot_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    is_first_fill,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    copy_src_ids,
    copy_dst_slots,
    copy_counts,
    query_rope=None,
    *,
    scale_value,
    resident_block_null_value,
):
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    tensors, attributes = find_arguments(
        query,
        hbm_kv_bytes,
        dram_kv_bytes,
        source_block_table,
        resident_block_table,
        hot_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        is_first_fill,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        copy_src_ids,
        copy_dst_slots,
        copy_counts,
        scale_value,
        resident_block_null_value,
        query_rope,
    )
    attention_out = allocate_output(OutputSpec(_output(query), _NAME[query.dtype], query.device))
    hardware = current_hardware()
    if query_rope is not None and not _direct_split(hardware, tensors, attributes["scale_value"]):
        tensors = (torch.cat((query, query_rope), dim=-1), *tensors[1:-1], None)
        attributes.update(query_token_stride=0, query_head_stride=0, rope_token_stride=0, rope_head_stride=0)
    signature = build_signature(OP, tensors + (attention_out,))
    if tensors[-1] is None:
        # Match the optional-input dtype used by the generic operator runtime.
        signature = replace(signature, dtypes=signature.dtypes[:-2] + ("none", signature.dtypes[-1]))
    decision = dispatch(signature, hardware)
    run_selected(decision.kernel_id, *tensors, attention_out, **attributes)
    return attention_out


def _meta(
    query,
    hbm_kv_bytes,
    dram_kv_bytes,
    source_block_table,
    resident_block_table,
    hot_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    is_first_fill,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    copy_src_ids,
    copy_dst_slots,
    copy_counts,
    query_rope=None,
    *,
    scale_value,
    resident_block_null_value,
):
    find_arguments(
        query,
        hbm_kv_bytes,
        dram_kv_bytes,
        source_block_table,
        resident_block_table,
        hot_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        is_first_fill,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        copy_src_ids,
        copy_dst_slots,
        copy_counts,
        scale_value,
        resident_block_null_value,
        query_rope,
    )
    return torch.empty(_output(query), dtype=query.dtype, device=query.device)


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::hisparse_fused_scatter_copy_quant_sparse_flash_attention",
            TORCH_SCHEMA,
            _dispatch,
            _meta,
            MUTATES_ARGS,
        ),
    )


OPERATOR = OperatorDefinition(
    name="hisparse_fused_scatter_copy_quant_sparse_flash_attention",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    public_entry=(
        "flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention"
        ".interface:hisparse_fused_scatter_copy_quant_sparse_flash_attention"
    ),
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    description=(
        "HiSparse Copy-SFA: copies the planned offloaded KV pages into the packed HBM cache in place, "
        "and computes the sparse MLA attention of every query."
    ),
)
