# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Stable one-pass grouping into 1M-row physical windows, plus a padding bin."""

import catlass.tla as tla
from .map_compact import _address, _pop


@tla.jit
def _members(digit, m0, m1, m2, m3, valid):
    a = m0 if (digit & 1) != 0 else ~m0
    b = m1 if (digit & 2) != 0 else ~m1
    c = m2 if (digit & 4) != 0 else ~m2
    d = m3 if (digit & 8) != 0 else ~m3
    members = a & b & c & d & valid
    if digit == 16:
        members = ~valid
    return members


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
    # Seventeen bins (including padding) times 32 warps, plus 17 bin offsets.
    ptr = tla.allocate(561, tla.Int32, tla.AddressSpace.ub, 256)
    shared = tla.make_tensor(ptr, tla.make_layout(tla.make_shape(561), tla.make_stride(1)))
    block = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            warp = lane // 32
            sub = lane % 32
            px = warp * 64 + sub
            py = px + 32
            prior = (tla.UInt32(1) << sub.to(tla.UInt32)) - tla.UInt32(1)
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                visible = used[b, 0] - seq + row % seq + 1
                x = _address(ids, table, b, row, px, visible, pages)
                y = _address(ids, table, b, row, py, visible, pages)
                shift = 20
                dx = (x >> shift) & 15
                dy = (y >> shift) & 15
                vx = tla.arch.vote_ballot_sync(x != 2147483647)
                vy = tla.arch.vote_ballot_sync(y != 2147483647)
                x0 = tla.arch.vote_ballot_sync((dx & 1) != 0)
                x1 = tla.arch.vote_ballot_sync((dx & 2) != 0)
                x2 = tla.arch.vote_ballot_sync((dx & 4) != 0)
                x3 = tla.arch.vote_ballot_sync((dx & 8) != 0)
                y0 = tla.arch.vote_ballot_sync((dy & 1) != 0)
                y1 = tla.arch.vote_ballot_sync((dy & 2) != 0)
                y2 = tla.arch.vote_ballot_sync((dy & 4) != 0)
                y3 = tla.arch.vote_ballot_sync((dy & 8) != 0)
                if sub < 17:
                    count_x = _pop(_members(sub, x0, x1, x2, x3, vx))
                    count_y = _pop(_members(sub, y0, y1, y2, y3, vy))
                    shared[sub * 32 + warp] = count_x + count_y
                tla.arch.sync_threads()
                if warp < 17:
                    index = warp * 32 + sub
                    count = shared[index]
                    prefix = count
                    for level in tla.range_constexpr(5):
                        offset = 1 << level
                        peer = tla.arch.shuffle_sync_up(prefix, offset)
                        if sub >= offset:
                            prefix = prefix + peer
                    shared[index] = prefix - count
                    if sub == 31:
                        shared[544 + warp] = prefix
                tla.arch.sync_threads()
                if warp == 0:
                    bin_count = tla.Int32(0)
                    if sub < 17:
                        bin_count = shared[544 + sub]
                    bin_prefix = bin_count
                    for bin_level in tla.range_constexpr(5):
                        bin_offset = 1 << bin_level
                        bin_peer = tla.arch.shuffle_sync_up(bin_prefix, bin_offset)
                        if sub >= bin_offset:
                            bin_prefix = bin_prefix + bin_peer
                    if sub < 17:
                        shared[544 + sub] = bin_prefix - bin_count
                tla.arch.sync_threads()
                if x == 2147483647:
                    dx = tla.Int32(16)
                if y == 2147483647:
                    dy = tla.Int32(16)
                xmask = _members(dx, x0, x1, x2, x3, vx)
                ymask = _members(dy, y0, y1, y2, y3, vy)
                x_for_y = _members(dy, x0, x1, x2, x3, vx)
                ox = shared[544 + dx] + shared[dx * 32 + warp] + _pop(xmask & prior)
                oy = shared[544 + dy] + shared[dy * 32 + warp] + _pop(x_for_y) + _pop(ymask & prior)
                dst[row, ox] = tla.Int32(-1) if x == 2147483647 else x
                dst[row, oy] = tla.Int32(-1) if y == 2147483647 else y
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
