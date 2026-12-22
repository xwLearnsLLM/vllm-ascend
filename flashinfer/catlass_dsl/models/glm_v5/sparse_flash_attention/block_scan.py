# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Stable physical-row preparation using block-local scans without warp reductions."""

import catlass.tla as tla
from .map_compact import _address


@tla.jit
def _inclusive_scan(shared, lane, value):
    shared[lane] = value
    tla.arch.sync_threads()
    for stage in tla.range_constexpr(10):
        distance = 1 << stage
        carry = tla.Int32(0)
        if lane >= distance:
            carry = shared[lane - distance]
        tla.arch.sync_threads()
        value = value + carry
        shared[lane] = value
        tla.arch.sync_threads()
    return value


@tla.kernel
def map_sfa_rows_compact(
    dst: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
):
    scratch = tla.allocate(1024, tla.Int32, tla.AddressSpace.ub, 256)
    shared = tla.make_tensor(scratch, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    block, blocks = tla.arch.block_idx(), tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                visible = used[b, 0] - seq + row % seq + 1
                pos = lane * 2
                x = _address(ids, table, b, row, pos, visible, pages)
                y = _address(ids, table, b, row, pos + 1, visible, pages)
                nx = tla.Int32(1) if x != 2147483647 else tla.Int32(0)
                ny = tla.Int32(1) if y != 2147483647 else tla.Int32(0)
                end = _inclusive_scan(shared, lane, nx + ny)
                total = shared[1023]
                if nx != 0:
                    dst[row, end - nx - ny] = x
                if ny != 0:
                    dst[row, end - ny] = y
                if pos >= total:
                    dst[row, pos] = tla.Int32(-1)
                if pos + 1 >= total:
                    dst[row, pos + 1] = tla.Int32(-1)
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def bucket_rows(
    dst: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
):
    # First 1024 entries hold inclusive counts in (bin, group) order;
    # each of the 64 input groups owns 32 consecutive token positions.
    scratch = tla.allocate(3072, tla.Int32, tla.AddressSpace.ub, 256)
    shared = tla.make_tensor(scratch, tla.make_layout(tla.make_shape(3072), tla.make_stride(1)))
    block, blocks = tla.arch.block_idx(), tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                visible = used[b, 0] - seq + row % seq + 1
                x = _address(ids, table, b, row, lane, visible, pages)
                y = _address(ids, table, b, row, lane + 1024, visible, pages)
                dx, dy = x >> 20, y >> 20
                shared[1024 + lane] = dx
                shared[2048 + lane] = dy
                tla.arch.sync_threads()
                bucket, group = lane // 64, lane % 64
                count = tla.Int32(0)
                for i in tla.range(32):
                    if shared[1024 + group * 32 + i] == bucket:
                        count = count + 1
                _inclusive_scan(shared, lane, count)
                total = shared[1023]
                x_rank = tla.Int32(0)
                y_rank = tla.Int32(0)
                first = (lane // 32) * 32
                for offset in tla.range(lane % 32):
                    if shared[1024 + first + offset] == dx:
                        x_rank = x_rank + 1
                    if shared[2048 + first + offset] == dy:
                        y_rank = y_rank + 1
                if x != 2147483647:
                    cell = dx * 64 + lane // 32
                    if cell > 0:
                        x_rank = x_rank + shared[cell - 1]
                    dst[row, x_rank] = x
                if y != 2147483647:
                    cell_y = dy * 64 + 32 + lane // 32
                    dst[row, y_rank + shared[cell_y - 1]] = y
                if lane >= total:
                    dst[row, lane] = tla.Int32(-1)
                if lane + 1024 >= total:
                    dst[row, lane + 1024] = tla.Int32(-1)
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
