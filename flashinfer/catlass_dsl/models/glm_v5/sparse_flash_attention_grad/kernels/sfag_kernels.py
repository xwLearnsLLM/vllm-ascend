# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""SFAG Cube/Vector kernels for separate RoPE and indexed K/V gradients."""

import catlass.tla as tla

from ._attention_grad_pipeline import _grad_store_kv_pair


@tla.kernel
def _gather_sfag(source: tla.Tensor, indices: tla.Tensor, dest: tla.Tensor):
    width = source.origin_shape[1]
    rows = indices.origin_shape[0]
    group = 64
    shape = tla.make_shape(1, width)
    buffer = tla.allocate(group * width, source.ptr.dtype, tla.AddressSpace.ub, 256)
    tile = tla.make_tensor(buffer, tla.make_layout(tla.make_shape(group, width), tla.make_stride(width, 1)))
    loaded = tla.flag("indexed_loaded", tla.pipes.MTE2, tla.pipes.MTE3)
    stored = tla.flag("indexed_stored", tla.pipes.MTE3, tla.pipes.MTE2)
    index_shape = tla.make_shape(group)
    index_layout = tla.make_layout(index_shape, tla.make_stride(1))
    index_ub = tla.make_tensor(tla.allocate(group, tla.Int32, tla.AddressSpace.ub, 256), index_layout)
    with tla.vector():
        begin = tla.arch.block_idx() * group
        step = tla.arch.block_num() * group
        for base in tla.range(begin, rows, step):
            idx = tla.tile_view(indices, index_shape, tla.make_coord(base // group))
            tla.copy(index_ub, idx)
            tla.pipe_barrier(tla.pipes.ALL)
            for lane in tla.range(group):
                source_row = index_ub[lane]
                start = tla.tile_view(source, shape, tla.make_coord(source_row, 0))
                tmp = tla.tile_view(tile, shape, tla.make_coord(lane, 0))
                tla.copy(tmp, start)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            group_shape = tla.make_shape(group, width)
            target = tla.tile_view(dest, group_shape, tla.make_coord(base // group, 0))
            tla.copy(target, tile)
            tla.set_flag(stored)
            tla.wait_flag(stored)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _row_dot(dy: tla.Tensor, out: tla.Tensor, dot: tla.Tensor):
    rows = dy.origin_shape[0]
    width = 512
    group = 16
    input_shape = tla.make_shape(group, width)
    input_layout = tla.make_layout(input_shape, tla.make_stride(width, 1))
    in_dtype = dy.ptr.dtype
    dy_ub = tla.make_tensor(tla.allocate(group * width, in_dtype, tla.AddressSpace.ub, 256), input_layout)
    out_ub = tla.make_tensor(tla.allocate(group * width, in_dtype, tla.AddressSpace.ub, 256), input_layout)
    dot_shape = tla.make_shape(group)
    dot_ub = tla.make_tensor(
        tla.allocate(group, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(dot_shape, tla.make_stride(1)),
    )
    widen0 = tla.params.CastParams()
    widen1 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
    with tla.vector():
        for tile in tla.range(tla.arch.block_idx(), rows // group, tla.arch.block_num()):
            coord = tla.make_coord(tile, 0)
            tla.copy(dy_ub, tla.tile_view(dy, input_shape, coord))
            tla.copy(out_ub, tla.tile_view(out, input_shape, coord))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simd"):
                f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=in_dtype)
                frag = tla.make_shape(1, 128)
                for row in tla.range(group):
                    sum0 = tla.full(0.0, dtype=tla.Float32)
                    sum1 = tla.full(0.0, dtype=tla.Float32)
                    for segment in range(4):
                        a = tla.tile_view(dy_ub, frag, tla.make_coord(row, segment)).load()
                        b = tla.tile_view(out_ub, frag, tla.make_coord(row, segment)).load()
                        a0 = a.to(tla.Float32, widen0, mask=b16)
                        a1 = a.to(tla.Float32, widen1, mask=b16)
                        b0 = b.to(tla.Float32, widen0, mask=b16)
                        b1 = b.to(tla.Float32, widen1, mask=b16)
                        sum0 = tla.add(sum0, tla.mul(a0, b0, mask=f32), mask=f32)
                        sum1 = tla.add(sum1, tla.mul(a1, b1, mask=f32), mask=f32)
                    result = tla.add(sum0, sum1, mask=f32).reduce(tla.ReductionOp.ADD, mask=f32)
                    tla.tile_view(dot_ub, tla.make_shape(1), tla.make_coord(row)).store(
                        tla.full(result, dtype=tla.Float32), params=tla.params.UnalignStoreParams()
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.tile_view(dot, dot_shape, tla.make_coord(tile)), dot_ub)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _score_gradient_tiles(
    q: tla.Tensor,
    kbuf: tla.Tensor,
    qr: tla.Tensor,
    kr: tla.Tensor,
    dy: tla.Tensor,
    vbuf: tla.Tensor,
    row_max: tla.Tensor,
    row_sum: tla.Tensor,
    dot: tla.Tensor,
    p: tla.Tensor,
    ds: tla.Tensor,
    norms: tla.Tensor,
    scale: tla.Float32,
    mla: tla.Constexpr[bool],
    has_rope: tla.Constexpr[bool] = True,
):
    bm, bn, bk, half = 64, 128, 64, 32
    in_dtype = q.ptr.dtype
    n = p.origin_shape[1]
    batches = p.origin_shape[0] // bm
    nt = n // bn
    exchange = tla.cross_flag("score_exchange")
    a_tile_shape = tla.make_shape(bm, bk)
    b_tile_shape = tla.make_shape(bk, bn)
    c_tile_shape = tla.make_shape(bm, bn)
    a1_ptr = tla.allocate(bm * bk, in_dtype, tla.AddressSpace.l1, 512)
    b1_ptr = tla.allocate(bk * bn, in_dtype, tla.AddressSpace.l1, 512)
    a0_ptr = tla.allocate(bm * bk, in_dtype, tla.AddressSpace.l0a, 512)
    b0_ptr = tla.allocate(bk * bn, in_dtype, tla.AddressSpace.l0b, 512)
    c0_ptr = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    a1_lock = tla.mutex("a1", id=0)
    b1_lock = tla.mutex("b1", id=1)
    a0_lock = tla.mutex("a0", id=2)
    b0_lock = tla.mutex("b0", id=3)
    c0_lock = tla.mutex("c0", id=4)

    # Split-M gives each Vector sub-core half the Cube rows in its own UB.
    fp_shape = tla.make_shape(half, bn)
    ub_layout = tla.make_layout(fp_shape, tla.make_stride(bn, 1))
    score_ub = tla.make_tensor(tla.allocate(half * bn, tla.Float32, tla.AddressSpace.ub, 256), ub_layout)
    dp_ub = tla.make_tensor(tla.allocate(half * bn, tla.Float32, tla.AddressSpace.ub, 256), ub_layout)
    if tla.const_expr(mla or not has_rope):
        score_tiles = (score_ub, dp_ub)
    else:
        rope_ub = tla.make_tensor(tla.allocate(half * bn, tla.Float32, tla.AddressSpace.ub, 256), ub_layout)
        score_tiles = (score_ub, rope_ub, dp_ub)
    p_ub = tla.make_tensor(tla.allocate(half * bn, in_dtype, tla.AddressSpace.ub, 256), ub_layout)
    ds_ub = tla.make_tensor(tla.allocate(half * bn, in_dtype, tla.AddressSpace.ub, 256), ub_layout)
    stats_layout = tla.make_layout(tla.make_shape(half), tla.make_stride(1))
    max_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    norm_shape = tla.make_shape(bn)
    norm_layout = tla.make_layout(norm_shape, tla.make_stride(1))
    if tla.const_expr(mla):
        norm_ub = tla.make_tensor(tla.allocate(bn, tla.Float32, tla.AddressSpace.ub, 256), norm_layout)
    else:
        sum_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    dot_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    target = tla.make_tensor(p.ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1)))

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), batches * nt, tla.arch.block_num()):
            batch, ni = task // nt, task % nt
            tla.cross_core_wait_flag(exchange, tla.pipes.FIX)
            for phase in tla.range_constexpr(2 if (mla or not has_rope) else 3):
                a = (q, dy)[phase] if (mla or not has_rope) else (q, qr, dy)[phase]
                b = kbuf if mla else ((kbuf, vbuf)[phase] if not has_rope else (kbuf, kr, vbuf)[phase])
                width = a.origin_shape[1]
                a_layout = tla.make_layout(
                    tla.make_shape(bm, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor
                )
                b_layout = tla.make_layout(
                    tla.make_shape(width, n), tla.make_stride(1, width), layoutTag=tla.arch.ColumnMajor
                )
                ag = tla.make_tensor(a.ptr + batch * bm * width, a_layout)
                bg = tla.make_tensor(b.ptr + batch * n * width, b_layout)
                mi = 0
                accum = tla.make_tensor_like(c0_ptr, target)
                c0_lock.lock(pipe=tla.pipes.CUBE)
                for ki in tla.range(width // bk):
                    source_a = tla.tile_view(ag, a_tile_shape, tla.make_coord(mi, ki))
                    source_b = tla.tile_view(bg, b_tile_shape, tla.make_coord(ki, ni))
                    a1 = tla.make_tensor_like(a1_ptr, source_a)
                    b1 = tla.make_tensor_like(b1_ptr, source_b)
                    a0 = tla.make_tensor_like(a0_ptr, a1)
                    b0 = tla.make_tensor_like(b0_ptr, b1)
                    a1_lock.lock(pipe=tla.pipes.MTE2)
                    b1_lock.lock(pipe=tla.pipes.MTE2)
                    tla.copy(a1, source_a)
                    tla.copy(b1, source_b)
                    a1_lock.unlock(pipe=tla.pipes.MTE2)
                    b1_lock.unlock(pipe=tla.pipes.MTE2)
                    a1_lock.lock(pipe=tla.pipes.MTE1)
                    b1_lock.lock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.MTE1)
                    b0_lock.lock(pipe=tla.pipes.MTE1)
                    tla.copy(a0, a1)
                    tla.copy(b0, b1)
                    a0_lock.unlock(pipe=tla.pipes.MTE1)
                    b0_lock.unlock(pipe=tla.pipes.MTE1)
                    a1_lock.unlock(pipe=tla.pipes.MTE1)
                    b1_lock.unlock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.CUBE)
                    b0_lock.lock(pipe=tla.pipes.CUBE)
                    tla.mmad(
                        accum,
                        a0,
                        b0,
                        init_c=ki == 0,
                        unit_flag=0b11 if ki == width // bk - 1 else 0b10,
                    )
                    a0_lock.unlock(pipe=tla.pipes.CUBE)
                    b0_lock.unlock(pipe=tla.pipes.CUBE)
                c0_lock.unlock(pipe=tla.pipes.CUBE)
                c0_lock.lock(pipe=tla.pipes.FIX)
                ub_fix = tla.make_tensor(score_tiles[phase].ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1)))
                tla.copy(
                    ub_fix,
                    accum,
                    tla.params.CopyL0C2DstParams(
                        unit_flag=3,
                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                    ),
                )
                c0_lock.unlock(pipe=tla.pipes.FIX)
            tla.cross_core_set_flag(exchange, tla.pipes.FIX)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        convert = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_ROUND,
        )
        tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
        for task in tla.range(tla.arch.block_idx(), batches * nt, tla.arch.block_num()):
            batch, ni = task // nt, task % nt
            row0 = batch * bm + sub * half
            tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
            with tla.vec.func(mode="simt", thread_block_dim=half):
                row, _, _ = tla.arch.thread_idx()
                max_ub[row] = row_max[row0 + row]
                if tla.const_expr(not mla):
                    sum_ub[row] = row_sum[row0 + row]  # pylint: disable=possibly-used-before-assignment
                dot_ub[row] = dot[row0 + row]
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simd"):
                lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                packed_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=in_dtype)
                for col in tla.range(2):
                    norm = tla.full(0.0, tla.Float32)
                    for row in tla.range(half):
                        r = tla.make_coord(row)
                        one = tla.make_shape(1)
                        max_row = tla.tile_view(max_ub, one, r).load(params=broadcast)
                        dot_row = tla.tile_view(dot_ub, one, r).load(params=broadcast)
                        coord = tla.make_coord(row, col)
                        shape = tla.make_shape(1, 64)
                        score = tla.tile_view(score_tiles[0], shape, coord).load()
                        dp = tla.tile_view(score_tiles[1 if (mla or not has_rope) else 2], shape, coord).load()
                        if tla.const_expr(not mla and has_rope):
                            rope = tla.tile_view(score_tiles[1], shape, coord).load()
                            score = tla.add(score, rope, mask=lanes)
                        logits = tla.sub(tla.mul(score, scale, mask=lanes), max_row, mask=lanes)
                        prob = tla.exp(logits, mask=lanes)
                        if tla.const_expr(mla):
                            norm = tla.add(norm, prob, mask=lanes)
                        else:
                            denom = tla.tile_view(sum_ub, one, r).load(params=broadcast)
                            prob = tla.div(prob, denom, mask=lanes)
                        grad = tla.mul(prob, tla.sub(dp, dot_row, mask=lanes), mask=lanes)
                        tla.tile_view(p_ub, shape, coord).store(
                            prob.to(in_dtype, convert, lanes), pack, mask=packed_lanes
                        )
                        tla.tile_view(ds_ub, shape, coord).store(
                            grad.to(in_dtype, convert, lanes), pack, mask=packed_lanes
                        )
                    if tla.const_expr(mla):
                        frag = tla.tile_view(norm_ub, tla.make_shape(64), tla.make_coord(col))
                        frag.store(tla.mul(norm, 1.0 / 64.0, mask=lanes), mask=lanes)
            tla.pipe_barrier(tla.pipes.ALL)
            offset = row0 * n + ni * bn
            out_layout = tla.make_layout(fp_shape, tla.make_stride(n, 1))
            tla.copy(tla.make_tensor(p.ptr + offset, out_layout), p_ub)
            tla.copy(tla.make_tensor(ds.ptr + offset, out_layout), ds_ub)
            if tla.const_expr(mla):
                if ni > 0:
                    norm_offset = (sub * batches + batch) * (n - bn) + (ni - 1) * bn
                    tla.copy(tla.make_tensor(norms.ptr + norm_offset, norm_layout), norm_ub)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)


@tla.kernel
def _sfag_grad_scatter_tiles(
    ds: tla.Tensor,
    p: tla.Tensor,
    q: tla.Tensor,
    dy: tla.Tensor,
    indices: tla.Tensor,
    dk: tla.Tensor,
    dv: tla.Tensor,
    separate_value: tla.Constexpr[bool],
):
    bm, bk, half = 64, 64, 32
    bn = q.origin_shape[1]
    k = bk
    positions = p.origin_shape[1]
    mt = positions // bm
    batches = indices.origin_shape[0]
    exchange = tla.cross_flag("sfag_grad_scatter_exchange")
    in_dtype = ds.ptr.dtype
    a_tile_shape = tla.make_shape(bm, bk)
    b_tile_shape = tla.make_shape(bk, bn)
    c_tile_shape = tla.make_shape(bm, bn)
    a1_ptr = tla.allocate(bm * bk, in_dtype, tla.AddressSpace.l1, 512)
    b1_ptr = tla.allocate(bk * bn, in_dtype, tla.AddressSpace.l1, 512)
    a0_ptr = tla.allocate(bm * bk, in_dtype, tla.AddressSpace.l0a, 512)
    b0_ptr = tla.allocate(bk * bn, in_dtype, tla.AddressSpace.l0b, 512)
    c0_ptr = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    a1_lock = tla.mutex("a1", id=0)
    b1_lock = tla.mutex("b1", id=1)
    a0_lock = tla.mutex("a0", id=2)
    b0_lock = tla.mutex("b0", id=3)
    c0_lock = tla.mutex("c0", id=4)

    # Keep the FP32 Cube outputs in UB until indexed writeback.
    ub_shape = tla.make_shape(half, bn)
    ub_layout = tla.make_layout(ub_shape, tla.make_stride(bn, 1))
    dk_ub = tla.make_tensor(tla.allocate(half * bn, tla.Float32, tla.AddressSpace.ub, 256), ub_layout)
    dv_ub = tla.make_tensor(tla.allocate(half * bn, tla.Float32, tla.AddressSpace.ub, 256), ub_layout)
    target = tla.make_tensor(p.ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1)))
    a_layout = tla.make_layout(
        tla.make_shape(positions, bk), tla.make_stride(1, positions), layoutTag=tla.arch.ColumnMajor
    )
    b_layout = tla.make_layout(tla.make_shape(bk, bn), tla.make_stride(bn, 1), layoutTag=tla.arch.RowMajor)

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), batches * mt, tla.arch.block_num()):
            batch, mi = task // mt, task % mt
            ni = 0
            tla.cross_core_wait_flag(exchange, tla.pipes.FIX)
            for phase in tla.range_constexpr(2 if separate_value else 1):
                a, b = (ds, p)[phase], (q, dy)[phase]
                ag = tla.make_tensor(a.ptr + batch * positions * bk, a_layout)
                bg = tla.make_tensor(b.ptr + batch * bk * bn, b_layout)
                accum = tla.make_tensor_like(c0_ptr, target)
                c0_lock.lock(pipe=tla.pipes.CUBE)
                for ki in tla.range(k // bk):
                    source_a = tla.tile_view(ag, a_tile_shape, tla.make_coord(mi, ki))
                    source_b = tla.tile_view(bg, b_tile_shape, tla.make_coord(ki, ni))
                    a1 = tla.make_tensor_like(a1_ptr, source_a)
                    b1 = tla.make_tensor_like(b1_ptr, source_b)
                    a0 = tla.make_tensor_like(a0_ptr, a1)
                    b0 = tla.make_tensor_like(b0_ptr, b1)
                    a1_lock.lock(pipe=tla.pipes.MTE2)
                    b1_lock.lock(pipe=tla.pipes.MTE2)
                    tla.copy(a1, source_a)
                    tla.copy(b1, source_b)
                    a1_lock.unlock(pipe=tla.pipes.MTE2)
                    b1_lock.unlock(pipe=tla.pipes.MTE2)
                    a1_lock.lock(pipe=tla.pipes.MTE1)
                    b1_lock.lock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.MTE1)
                    b0_lock.lock(pipe=tla.pipes.MTE1)
                    tla.copy(a0, a1)
                    tla.copy(b0, b1)
                    a0_lock.unlock(pipe=tla.pipes.MTE1)
                    b0_lock.unlock(pipe=tla.pipes.MTE1)
                    a1_lock.unlock(pipe=tla.pipes.MTE1)
                    b1_lock.unlock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.CUBE)
                    b0_lock.lock(pipe=tla.pipes.CUBE)
                    tla.mmad(
                        accum,
                        a0,
                        b0,
                        init_c=ki == 0,
                        unit_flag=0b11 if ki == k // bk - 1 else 0b10,
                    )
                    a0_lock.unlock(pipe=tla.pipes.CUBE)
                    b0_lock.unlock(pipe=tla.pipes.CUBE)
                c0_lock.unlock(pipe=tla.pipes.CUBE)
                c0_lock.lock(pipe=tla.pipes.FIX)
                ub_fix = tla.make_tensor(
                    (dk_ub, dv_ub)[phase].ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1))
                )
                tla.copy(
                    ub_fix,
                    accum,
                    tla.params.CopyL0C2DstParams(
                        unit_flag=3,
                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                    ),
                )
                c0_lock.unlock(pipe=tla.pipes.FIX)
            tla.cross_core_set_flag(exchange, tla.pipes.FIX)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
        for task in tla.range(tla.arch.block_idx(), batches * mt, tla.arch.block_num()):
            batch, mi = task // mt, task % mt
            slot0 = mi * bm + sub * half
            tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            row_shape = tla.make_shape(1, bn)
            for row in tla.range(half):
                token = indices[batch, slot0 + row]
                dk_target = tla.tile_view(dk, row_shape, tla.make_coord(token, 0))
                key_row = tla.tile_view(dk_ub, row_shape, tla.make_coord(row, 0))
                atomic = tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD)
                tla.copy(dk_target, key_row, atomic)
                if tla.const_expr(separate_value):
                    dv_target = tla.tile_view(dv, row_shape, tla.make_coord(token, 0))
                    value_row = tla.tile_view(dv_ub, row_shape, tla.make_coord(row, 0))
                    tla.copy(dv_target, value_row, atomic)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)


_KV_WRITEBACK_ROWS = 32


@tla.kernel
def _convert_kv_pair(source: tla.Tensor, dk: tla.Tensor, dv: tla.Tensor, scale: tla.Float32):
    group = _KV_WRITEBACK_ROWS
    out_dtype = dk.ptr.dtype
    sources = tla.allocate(2 * group * 512, tla.Float32, tla.AddressSpace.ub, 256)
    targets = tla.allocate(2 * group * 512, out_dtype, tla.AddressSpace.ub, 256)
    with tla.vector():
        _grad_store_kv_pair(
            source.ptr,
            dk.ptr,
            dv.ptr,
            scale,
            sources,
            targets,
            tla.arch.block_idx(),
            tla.arch.block_num(),
            source.origin_shape[0],
            group,
        )
