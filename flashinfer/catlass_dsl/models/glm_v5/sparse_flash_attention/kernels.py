# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Ascend 950 CATLASS kernels for dense and paged GLM sparse attention."""

from collections import OrderedDict
from threading import Lock

import torch
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from .layout import _row_mode
from .sfa64 import (
    DIM_QK,
    NPU_ARCH,
    PIPELINE_SLOT_COUNT,
    TILE_S2,
    _SparseFlashAttentionKernel,
    _calculate_core_partition,
    _tla_tensor,
)
from .sfa_row_order import order_sfa_rows
from .training_suffix import launch_full_suffix

if hasattr(tla.arch, "warp_reduce_sync"):
    from .map_compact import map_sfa_rows_compact
    from .row_buckets import bucket_rows
else:
    from .block_scan import map_sfa_rows_compact, bucket_rows


_EXECUTORS = OrderedDict()
_COMPILE_LOCK = Lock()


def _cached_compile(key, kernel, arguments, constants):
    with _COMPILE_LOCK:
        executor = _EXECUTORS.get(key)
        if executor is None:
            executor = tla.compile(kernel, *arguments, *constants, options=NPU_ARCH)
            _EXECUTORS[key] = executor
            if len(_EXECUTORS) > 64:
                _EXECUTORS.popitem(last=False)
        _EXECUTORS.move_to_end(key)
        return executor


@tla.kernel
def sfa64_paged(
    output: tla.Tensor,
    query: tla.Tensor,
    key: tla.Tensor,
    indices: tla.Tensor,
    qr: tla.Tensor,
    kr: tla.Tensor,
    workspace: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    scale: tla.Float32,
    group_queries: tla.Constexpr[int],
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
    physical: tla.Constexpr[bool],
    stride: tla.Constexpr[int],
    tick_limit: tla.Constexpr[int],
):
    layout = "PHYSICAL" if physical else "PA_BSND"
    kernel = _SparseFlashAttentionKernel(
        64,
        2048,
        1,
        group_queries,
        tla.BFloat16,
        False,
        64,
        batch * seq,
        layout,
        seq,
        128,
        pages,
        pages * 128,
        True,
        stride,
        tick_limit,
    )
    # With return_lse=False the two statistics operands are never accessed.
    kernel(output, query, key, indices, qr, kr, output, output, workspace, table, used, scale)


def _query_schedule(batch, seq, capacity, group_queries):
    groups = (batch * seq + group_queries - 1) // group_queries
    stride = groups if capacity < seq + 2048 else 1
    ticks = 0
    if stride > 1 and seq % stride == 0:
        # The last lane has the most visible tokens in each query stripe.
        for end in range(stride, seq + 1, stride):
            visible = min(2048, max(0, capacity - seq + end))
            ticks += max(1, (visible + TILE_S2 - 1) // TILE_S2)
        ticks *= batch
    return stride, ticks


@tla.kernel
def sfa64_bsnd(
    output: tla.Tensor,
    query: tla.Tensor,
    key: tla.Tensor,
    indices: tla.Tensor,
    qr: tla.Tensor,
    kr: tla.Tensor,
    maxima: tla.Tensor,
    sums: tla.Tensor,
    workspace: tla.Tensor,
    scale: tla.Float32,
    group_queries: tla.Constexpr[int],
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    kv_seq: tla.Constexpr[int],
    stride: tla.Constexpr[int],
    ticks: tla.Constexpr[int],
):
    kernel = _SparseFlashAttentionKernel(
        64,
        2048,
        1,
        group_queries,
        tla.BFloat16,
        True,
        64,
        batch * seq,
        "BSND",
        seq,
        kv_seq,
        1,
        kv_seq,
        False,
        stride,
        ticks,
    )
    # Dense KV has no page table or length vector. Their accesses compile out.
    kernel(output, query, key, indices, qr, kr, maxima, sums, workspace, indices, indices, scale)


def run_bsnd_training(query, key, indices, query_rope, key_rope, scale_value):
    batch, seq, heads, _ = query.shape
    output = torch.empty_like(query)
    maxima = query.new_empty((batch * seq * 2, 32), dtype=torch.float32)
    sums = torch.empty_like(maxima)
    run_bsnd_into(query, key, indices, query_rope, key_rope, scale_value, output, maxima, sums)
    return output, maxima.view(batch, 1, seq, heads), sums.view(batch, 1, seq, heads)


def run_bsnd_into(query, key, indices, query_rope, key_rope, scale_value, output, maxima, sums):
    batch, seq, heads, _ = query.shape
    with torch.npu.device(query.device):
        stream = torch.npu.current_stream(query.device)
        for tensor in (query, key, indices, query_rope, key_rope, output, maxima, sums):
            tensor.record_stream(stream)
        cores = torch.npu.get_device_properties(query.device).cube_core_num
        # Each AIV writes its own 32 heads; expose BSND statistics as [B,1,S,64].
        maxima = maxima.view(batch * seq * 2, 32)
        sums = sums.view_as(maxima)
        prefix = launch_full_suffix(query, key, indices, query_rope, key_rope, output, maxima, sums, scale_value, cores)
        # Equal-length causal attention: rows in the prefix see only prefix KV.
        _, group_queries, blocks = _calculate_core_partition(prefix, heads, cores)
        stride, ticks = _query_schedule(batch, prefix, prefix, group_queries)
        workspace = query.new_empty((blocks * PIPELINE_SLOT_COUNT * TILE_S2, DIM_QK))
        args = tuple(
            _tla_tensor(x)
            for x in (
                output[:, :prefix],
                query[:, :prefix],
                key[:, :prefix],
                indices[:, :prefix],
                query_rope[:, :prefix],
                key_rope[:, :prefix],
                maxima[: 2 * prefix],
                sums[: 2 * prefix],
                workspace,
            )
        )
        args += (tla.Float32(float(scale_value)),)
        constants = (group_queries, batch, prefix, prefix, stride, ticks)
        executor = _cached_compile(("bsnd", query.device, constants), sfa64_bsnd, args, constants)
        executor(*args, block_num=blocks)


def _physical_rows(indices, table, used, mode, cores):
    batch, seq = indices.shape[:2]
    rows = indices.view(-1, 2048)
    if mode == "input":
        return rows
    kernel = {"mapped": map_sfa_rows_compact, "bucketed": bucket_rows, "physical": order_sfa_rows}[mode]
    ordered = torch.empty_like(rows)
    args = tuple(
        from_dlpack(x, layout_tag=tla.arch.RowMajor, origin_shape=tuple(x.shape))
        for x in (ordered, rows, table, used.view(-1, 1))
    )
    constants = (batch, seq, table.shape[1])
    executor = _cached_compile(("order", mode, indices.device, constants), kernel, args, constants)
    executor(*args, block_num=min(batch * seq, 2 * cores))
    return ordered


def run_paged(query, key, indices, table, used, query_rope, key_rope, scale_value):
    output = torch.empty_like(query)
    run_paged_into(query, key, indices, table, used, query_rope, key_rope, scale_value, output)
    empty = query.new_empty((0,), dtype=torch.float32)
    return output, empty, empty


def run_paged_into(query, key, indices, table, used, query_rope, key_rope, scale_value, output):
    """Cache compiled code only. Read the current index and page buffers on every call."""
    batch, seq, heads, _ = query.shape
    pages = table.shape[1]
    with torch.npu.device(query.device):
        stream = torch.npu.current_stream(query.device)
        for tensor in (query, key, indices, table, used, query_rope, key_rope, output):
            tensor.record_stream(stream)
        cores = torch.npu.get_device_properties(query.device).cube_core_num
        _, group_queries, blocks = _calculate_core_partition(batch * seq, heads, cores)
        mode = _row_mode(pages, key.shape[0])
        rows = _physical_rows(indices, table, used, mode, cores)
        workspace = query.new_empty((blocks * PIPELINE_SLOT_COUNT * TILE_S2, DIM_QK))
        args = tuple(
            _tla_tensor(t) for t in (output, query, key, rows, query_rope, key_rope, workspace, table, used)
        ) + (tla.Float32(float(scale_value)),)
        stride, ticks = _query_schedule(batch, seq, pages * 128, group_queries)
        constants = (group_queries, batch, seq, pages, mode != "input", stride, ticks)
        executor = _cached_compile(("paged", query.device, key.shape[0], constants), sfa64_paged, args, constants)
        executor(*args, block_num=blocks)
