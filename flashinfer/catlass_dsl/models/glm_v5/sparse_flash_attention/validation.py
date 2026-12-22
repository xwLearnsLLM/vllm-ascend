# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Device-side admission for the two Ascend950 CATLASS SFA kernels."""

import catlass.tla as tla
import torch
from catlass.tla.runtime import from_dlpack

from .kernels import _cached_compile


@tla.kernel
def _check_rows(
    status: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    lengths: tla.Tensor,
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
    pool: tla.Constexpr[int],
):
    block, blocks = tla.arch.block_idx(), tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            error = tla.Int32(0)
            # Larger codes take precedence: lengths first, then the earliest
            # batch, then range, padding, causal prefix and physical page.
            if tla.const_expr(pages > 0):
                for tile in tla.range(block, (batch * pages + 1023) // 1024, blocks):
                    index = tile * 1024 + lane
                    if index < batch * pages:
                        b = index // pages
                        p = index % pages
                        used = lengths[b, 0]
                        if used < 0 or used > pages * 128:
                            error = tla.Int32(4 * batch + 1)
                        elif p * 128 < used:
                            physical = table[b, p]
                            if physical < 0 or physical >= pool:
                                page_error = (batch - b) * 4 - 3
                                error = page_error if page_error > error else error

            # Never use an unchecked index as an address. Once padding is a
            # suffix, limiting the last valid column also bounds the row count.
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                limit = tla.Int32(seq)
                if tla.const_expr(pages > 0):
                    limit = lengths[b, 0]
                    if limit < 0 or limit > pages * 128:
                        limit = tla.Int32(0)
                visible = limit - seq + row % seq + 1
                priority = (batch - b) * 4
                for half in tla.range_constexpr(2):
                    pos = lane + half * 1024
                    logical = ids[row, pos]
                    code = tla.Int32(0)
                    if logical < -1 or logical >= limit:
                        code = priority
                    elif logical >= 0:
                        if logical >= visible or pos >= visible:
                            code = priority - 2
                        if pos > 0:
                            if ids[row, pos - 1] == -1:
                                code = priority - 1
                    error = code if code > error else error
            status[block, lane] = error
        tla.pipe_barrier(tla.pipes.ALL)


_ERRORS = (
    "sparse_indices contains an out-of-range KV block",
    "sparse_indices must place all -1 padding after valid indices",
    "Ascend950 CATLASS SFA needs a prefix of at most the visible length, containing only visible KV indices",
    "block_table contains an out-of-range physical KV block",
)


def validate_indices(arguments):
    """Check the current contents on the caller's stream before launching attention."""
    ids = arguments["sparse_indices"]
    batch, seq = ids.shape[:2]
    table = arguments["block_table"]
    lengths = arguments["actual_seq_lengths_kv"]
    pages = table.shape[1] if table is not None else 0
    pool = arguments["key"].shape[0] if pages else 0
    constants = (batch, seq, pages, pool)
    with torch.npu.device(ids.device):
        cores = torch.npu.get_device_properties(ids.device).cube_core_num
        blocks = min(2 * cores, max(batch * seq, (batch * pages + 1023) // 1024))
        status = ids.new_empty((blocks, 1024))
        # Dense calls have neither lengths nor a page table. All their reads
        # are removed at compile time when pages == 0.
        rows = ids.view(batch * seq, 2048)
        inputs = (status, rows, table, lengths.view(batch, 1)) if pages else (status, rows, rows, rows)
        args = tuple(from_dlpack(t, layout_tag=tla.arch.RowMajor, origin_shape=tuple(t.shape)) for t in inputs)
        executor = _cached_compile(("sfa_validate", ids.device, constants), _check_rows, args, constants)
        executor(*args, block_num=blocks)
        code = status.amax().item()
    if code == 4 * batch + 1:
        raise ValueError("actual_seq_lengths_kv values exceed the storage capacity")
    if code:
        raise ValueError(_ERRORS[(-code) % 4])
