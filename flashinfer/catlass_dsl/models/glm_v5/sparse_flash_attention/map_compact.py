# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Translate and compact valid physical rows while preserving their input order."""

import catlass.tla as tla


@tla.jit
def _address(ids, table, batch, row, pos, visible, pages):
    logical = ids[row, pos]
    addr = tla.Int32(2147483647)
    if logical >= 0 and logical < visible and logical < pages * 128:
        page = table[batch, logical // 128]
        if page >= 0:
            addr = page * 128 + logical % 128
    return addr


@tla.jit
def _pop(v):
    v = v - ((v >> tla.UInt32(1)) & tla.UInt32(0x55555555))
    v = (v & tla.UInt32(0x33333333)) + ((v >> tla.UInt32(2)) & tla.UInt32(0x33333333))
    v = (v + (v >> tla.UInt32(4))) & tla.UInt32(0x0F0F0F0F)
    return ((v * tla.UInt32(0x01010101)) >> tla.UInt32(24)).to(tla.Int32)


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
    ptr = tla.allocate(65, tla.Int32, tla.AddressSpace.ub, 256)
    shared = tla.make_tensor(ptr, tla.make_layout(tla.make_shape(65), tla.make_stride(1)))
    block, blocks = tla.arch.block_idx(), tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane, _, _ = tla.arch.thread_idx()
            for row in tla.range(block, batch * seq, blocks):
                b = row // seq
                visible = used[b, 0] - seq + row % seq + 1
                x = _address(ids, table, b, row, lane, visible, pages)
                y = _address(ids, table, b, row, lane + 1024, visible, pages)
                warp = lane // 32
                within = lane % 32
                nx = tla.arch.warp_reduce_sync(tla.Int32(1) if x != 2147483647 else tla.Int32(0))
                ny = tla.arch.warp_reduce_sync(tla.Int32(1) if y != 2147483647 else tla.Int32(0))
                mx = tla.arch.vote_ballot_sync(x != 2147483647)
                my = tla.arch.vote_ballot_sync(y != 2147483647)
                prior = (tla.UInt32(1) << within.to(tla.UInt32)) - tla.UInt32(1)
                rx = _pop(mx & prior)
                ry = _pop(my & prior)
                if within == 0:
                    shared[warp] = nx
                    shared[32 + warp] = ny
                tla.arch.sync_threads()
                if lane < 32:
                    nx = shared[lane]
                    ny = shared[lane + 32]
                    sx = nx
                    sy = ny
                    for shift in tla.range_constexpr(5):
                        distance = 1 << shift
                        ax = tla.arch.shuffle_sync_up(sx, distance)
                        ay = tla.arch.shuffle_sync_up(sy, distance)
                        if lane >= distance:
                            sx = sx + ax
                            sy = sy + ay
                    first_half = tla.arch.shuffle_sync(sx, 31)
                    shared[lane] = sx - nx
                    shared[lane + 32] = first_half + sy - ny
                    if lane == 31:
                        shared[64] = first_half + sy
                tla.arch.sync_threads()
                prefix_x = shared[warp]
                prefix_y = shared[32 + warp]
                total = shared[64]
                if x != 2147483647:
                    dst[row, prefix_x + rx] = x
                if y != 2147483647:
                    dst[row, prefix_y + ry] = y
                if lane >= total:
                    dst[row, lane] = tla.Int32(-1)
                if lane + 1024 >= total:
                    dst[row, lane + 1024] = tla.Int32(-1)
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
