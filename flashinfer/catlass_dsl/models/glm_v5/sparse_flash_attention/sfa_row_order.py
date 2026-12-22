# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""CATLASS TLA AIV prepass: map logical KV tokens and sort each 2048-entry row."""

import catlass.tla as tla


@tla.kernel
def order_sfa_rows(
    dst: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
):
    ptr = tla.allocate(2048, tla.Int32, tla.AddressSpace.ub, 256)
    local = tla.make_tensor(ptr, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                visible = used[b, 0] - seq + row % seq + 1
                for p in tla.range(lane, 2048, 1024):
                    logical = ids[row, p]
                    addr = tla.Int32(2147483647)
                    if logical >= 0 and logical < visible and logical < pages * 128:
                        page = table[b, logical // 128]
                        if page >= 0:
                            addr = page * 128 + logical % 128
                    local[p] = addr
                tla.arch.sync_threads()
                for level in tla.range_constexpr(1, 12):
                    width = 1 << level
                    for phase in tla.range_constexpr(level):
                        gap = 1 << (level - 1 - phase)
                        for pair in tla.range(lane, 1024, 1024):
                            lo = (pair // gap) * (2 * gap) + pair % gap
                            hi = lo + gap
                            left = local[lo]
                            right = local[hi]
                            ascending = (lo & width) == 0
                            if (ascending and left > right) or ((not ascending) and left < right):
                                local[lo] = right
                                local[hi] = left
                        tla.arch.sync_threads()
                for out_pos in tla.range(lane, 2048, 1024):
                    val = local[out_pos]
                    if val == 2147483647:
                        val = tla.Int32(-1)
                    dst[row, out_pos] = val
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
