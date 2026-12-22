# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Shared Cube/Vector stages, epilogue and cached launch for attention backward."""

from threading import Lock

import catlass.tla as tla
import torch_npu  # noqa: F401 -- registers the NPU backend.
from catlass.tla.runtime import from_dlpack


from ._attention_device import attention_device

_COMPILE_LOCK = Lock()
_ARTIFACTS = {}


@tla.kernel
def _matmul(
    a: tla.Tensor,
    b: tla.Tensor,
    c: tla.Tensor,
    batches: tla.Constexpr[int],
    m: tla.Constexpr[int],
    n: tla.Constexpr[int],
    k: tla.Constexpr[int],
    transpose_a: tla.Constexpr[bool],
    transpose_b: tla.Constexpr[bool],
):
    bm = 64
    bn = 128 if n % 128 == 0 else 64
    bk = 128 if k % 128 == 0 else 64
    mt, nt = m // bm, n // bn
    a_stride = tla.make_stride(1, m) if transpose_a else tla.make_stride(k, 1)
    b_stride = tla.make_stride(1, k) if transpose_b else tla.make_stride(n, 1)
    a_tag = tla.arch.ColumnMajor if transpose_a else tla.arch.RowMajor
    b_tag = tla.arch.ColumnMajor if transpose_b else tla.arch.RowMajor
    a_layout = tla.make_layout(tla.make_shape(m, k), a_stride, layoutTag=a_tag)
    b_layout = tla.make_layout(tla.make_shape(k, n), b_stride, layoutTag=b_tag)
    c_layout = tla.make_layout(tla.make_shape(m, n), tla.make_stride(n, 1))
    a_tile_shape = tla.make_shape(bm, bk)
    b_tile_shape = tla.make_shape(bk, bn)
    c_tile_shape = tla.make_shape(bm, bn)
    dtype = a.ptr.dtype
    a1_ptr = tla.allocate(bm * bk, dtype, tla.AddressSpace.l1, 512)
    b1_ptr = tla.allocate(bk * bn, dtype, tla.AddressSpace.l1, 512)
    a0_ptr = tla.allocate(bm * bk, dtype, tla.AddressSpace.l0a, 512)
    b0_ptr = tla.allocate(bk * bn, dtype, tla.AddressSpace.l0b, 512)
    c0_ptr = tla.allocate(bm * bn, tla.Float32, tla.AddressSpace.l0c, 1024)
    a1_lock = tla.mutex("a1", id=0)
    b1_lock = tla.mutex("b1", id=1)
    a0_lock = tla.mutex("a0", id=2)
    b0_lock = tla.mutex("b0", id=3)
    c0_lock = tla.mutex("c0", id=4)

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), batches * mt * nt, tla.arch.block_num()):
            batch = task // (mt * nt)
            mi = task // nt % mt
            ni = task % nt
            ag = tla.make_tensor(a.ptr + batch * m * k, a_layout)
            bg = tla.make_tensor(b.ptr + batch * k * n, b_layout)
            cg = tla.make_tensor(c.ptr + batch * m * n, c_layout)
            target = tla.tile_view(cg, c_tile_shape, tla.make_coord(mi, ni))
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
            tla.copy(target, accum, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            c0_lock.unlock(pipe=tla.pipes.FIX)


@tla.kernel
def _cast_scale(source: tla.Tensor, dest: tla.Tensor, scale: tla.Float32):
    size = source.origin_shape[0]
    tile, vl = 8192, 64
    shape = tla.make_shape(tile)
    fragment = tla.make_shape(vl)
    out_dtype = dest.ptr.dtype
    a = tla.allocate(tile, tla.Float32, tla.AddressSpace.ub, 256)
    b = tla.allocate(tile, out_dtype, tla.AddressSpace.ub, 256)
    loaded = tla.flag("cast_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    converted = tla.flag("cast_converted", tla.pipes.VECTOR, tla.pipes.MTE3)
    stored = tla.flag("cast_stored", tla.pipes.MTE3, tla.pipes.MTE2)
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
    convert = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_ROUND
    )
    with tla.vector():
        for section in tla.range(tla.arch.block_idx(), (size + tile - 1) // tile, tla.arch.block_num()):
            source_slice = tla.tile_view(source, shape, tla.make_coord(section))
            dest_slice = tla.tile_view(dest, shape, tla.make_coord(section))
            x = tla.make_tensor_like(a, source_slice, tla.arch.RowMajor)
            y = tla.make_tensor_like(b, dest_slice, tla.arch.RowMajor)
            tla.copy(x, source_slice)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                packed = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
                for offset in tla.range(source_slice.origin_shape[0] // vl):
                    coord = tla.make_coord(offset)
                    data = tla.tile_view(x, fragment, coord).load()
                    result = tla.mul(data, scale, mask=lanes).to(out_dtype, convert, lanes)
                    tla.tile_view(y, fragment, coord).store(result, pack, mask=packed)
            tla.set_flag(converted)
            tla.wait_flag(converted)
            tla.copy(dest_slice, y)
            tla.set_flag(stored)
            tla.wait_flag(stored)
        tla.pipe_barrier(tla.pipes.ALL)


def _stage(kernel, tensors, scalars=(), constants=(), *, blocks=None):
    from contextlib import nullcontext
    import torch
    from flashinfer import config

    if config.jit_disabled():
        raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
    device = tensors[0].device
    capabilities = attention_device(device)
    if blocks is None:
        blocks = capabilities.vector_cores
    tensors = tuple(tensors)
    key = (id(kernel), device, tuple((t.shape, t.stride(), t.dtype) for t in tensors), constants)
    on_npu = device.type in ("npu", "privateuseone")
    dev_ctx = torch.npu.device(device) if on_npu else nullcontext()
    with dev_ctx:
        buffers = tuple(from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in tensors)
        with _COMPILE_LOCK:
            entry = _ARTIFACTS.get(key)
            if entry is None:
                artifact = tla.compile(kernel, *buffers, *scalars, *constants, options=capabilities.compile_options)
                launch = None
                if on_npu and hasattr(artifact, "jit_module"):
                    from flashinfer.catlass_dsl._launcher import PreparedLaunch

                    launch = PreparedLaunch(artifact)
                entry = (artifact, launch)
                _ARTIFACTS[key] = entry
        artifact, launch = entry
        if launch is not None:
            launch((*buffers, *scalars), tensors, block_num=blocks)
        else:
            artifact(*tensors, *scalars, block_num=blocks)


def _gemm(a, b, result, dims, transpose_a=False, transpose_b=False):
    _stage(
        _matmul,
        (a, b, result),
        constants=(*dims, transpose_a, transpose_b),
        blocks=attention_device(a.device).cube_cores,
    )


def _convert(source, dest, scale):
    _stage(_cast_scale, (source.flatten(), dest.flatten()), (tla.Float32(scale),))


@tla.jit
def _grad_copy_pair(
    gm,
    ub,
    row,
    first,
    second,
    width: tla.Constexpr[int],
    scatter: tla.Constexpr[bool],
    row_pitch: tla.Constexpr[int] = 0,
):
    """Move a token pair between strided GM rows and contiguous UB rows."""
    pitch = row_pitch if row_pitch else width
    if (second > first) & (second - first < 32768):
        shape = tla.make_shape(2, width)
        gm_layout = tla.make_layout(shape, tla.make_stride((second - first) * pitch, 1))
        ub_layout = tla.make_layout(shape, tla.make_stride(pitch, 1))
        gm_pair = tla.make_tensor(gm.ptr + tla.Int64(first) * tla.Int64(pitch), gm_layout)
        ub_pair = tla.make_tensor(ub.ptr + row * pitch, ub_layout)
        if tla.const_expr(scatter):
            tla.copy(gm_pair, ub_pair, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
        else:
            tla.copy(ub_pair, gm_pair)
    else:
        # Keep token order for descending, duplicate and widely separated indices.
        fragment = tla.make_shape(1, width)
        for lane in tla.range_constexpr(2):
            pos = first if lane == 0 else second
            gm_row = tla.tile_view(gm, fragment, tla.make_coord(pos, 0))
            ub_row = tla.tile_view(ub, fragment, tla.make_coord(row + lane, 0))
            if tla.const_expr(scatter):
                tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
            else:
                tla.copy(ub_row, gm_row)


@tla.jit
def _grad_gather_pairs(source, dest, index_ptr, layout, rows: tla.Constexpr[int], width: tla.Constexpr[int]):
    indices = tla.make_tensor(index_ptr, layout)
    if tla.const_expr(rows % 4 == 0):
        for quad in tla.range(rows // 4):
            row = quad * 4
            p0 = indices[row]
            p1 = indices[row + 1]
            p2 = indices[row + 2]
            p3 = indices[row + 3]
            _grad_copy_pair(source, dest, row, p0, p1, width, False)
            _grad_copy_pair(source, dest, row + 2, p2, p3, width, False)
    else:
        for pair in tla.range(rows // 2):
            row = pair * 2
            _grad_copy_pair(source, dest, row, indices[row], indices[row + 1], width, False)


@tla.jit
def _grad_pack_rows(source, scratch, rows: tla.Constexpr[int], padding: tla.Constexpr[int]):
    """Repack BF16 rows into 16-element NZ blocks for the Cube."""
    width, block_width, vector_width = 512, 16, 128
    pitch = rows + padding
    # Consecutive vector lanes write eight 32-byte blocks. One extra block row
    # between columns avoids sending those stores to the same UB bank.
    physical_stride = pitch * block_width
    packed_layout = tla.make_layout(
        tla.make_shape((rows, 1), (block_width, width // block_width)),
        tla.make_stride((block_width, physical_stride), (1, physical_stride)),
        layoutTag=tla.arch.zNUnAlign,
    )
    packed = tla.make_tensor(scratch, packed_layout)
    block_layout = tla.make_layout(
        tla.make_shape(pitch * (width // block_width), vector_width),
        tla.make_stride(block_width, 1),
    )
    blocks = tla.make_tensor(scratch, block_layout)
    with tla.vec.func(mode="simd"):
        for row in tla.range(rows):
            for col in tla.range(width // vector_width):
                fragment = tla.make_shape(1, vector_width)
                vector = tla.tile_view(source, fragment, tla.make_coord(row, col)).load()
                block = row + col * (vector_width // block_width) * pitch
                dest = tla.tile_view(blocks, fragment, tla.make_coord(block, 0))
                dest.store(vector, params=tla.params.BlockStoreParams(block_stride=pitch))
    return packed


@tla.jit
def _grad_pack_kv(source, scratch, l1_tile, rows: tla.Constexpr[int], padding: tla.Constexpr[int]):
    packed = _grad_pack_rows(source, scratch, rows, padding)
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(l1_tile, packed)


@tla.jit
def _grad_copy_kv_packets(prefetch, pack_buffer, l1_tile, sub, rows: tla.Constexpr[int], packet_ready):
    """Pack the upper rows first so MTE3 can copy them while Vector packs the lower rows."""
    dim = 512
    shape = tla.make_shape(rows, dim)
    for packet in tla.range_constexpr(2):
        part = 1 - packet
        scratch = (pack_buffer, prefetch.ptr + rows * dim)[packet]
        raw = tla.tile_view(prefetch, shape, tla.make_coord(part, 0))
        dest = tla.tile_view(l1_tile, shape, tla.make_coord(sub * 2 + part, 0))
        packed = _grad_pack_rows(raw, scratch, rows, 1)
        tla.set_flag(packet_ready)
        tla.wait_flag(packet_ready)
        tla.copy(dest, packed)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_mmad_column(left_l0, right_l1, right_l0, result, right_lock, result_lock):
    """Load one dKV column tile and hand its accumulator from Cube to FIX."""
    right_lock.lock(pipe=tla.pipes.MTE1)
    tla.copy(right_l0, right_l1)
    right_lock.unlock(pipe=tla.pipes.MTE1)
    right_lock.lock(pipe=tla.pipes.CUBE)
    result_lock.lock(pipe=tla.pipes.CUBE)
    tla.mmad(result, left_l0, right_l0, init_c=True, unit_flag=3)
    right_lock.unlock(pipe=tla.pipes.CUBE)
    result_lock.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _grad_query_column(dq_a, l1_kv, rhs_ptr, rhs_lock, dq_ptr, result_ref, col, ni, nt, width: tla.Constexpr[int]):
    bm, bn = 64, 128
    rhs = tla.tile_view(l1_kv, tla.make_shape(bn, width), tla.make_coord(0, col))
    rhs_l0 = tla.make_tensor_like(rhs_ptr, rhs, tla.arch.nZ)
    rhs_lock.lock(pipe=tla.pipes.MTE1)
    tla.copy(rhs_l0, rhs)
    rhs_lock.unlock(pipe=tla.pipes.MTE1)
    rhs_lock.lock(pipe=tla.pipes.CUBE)
    acc = tla.make_tensor_like(dq_ptr + col * bm * width, result_ref, tla.arch.L0Clayout)
    tla.mmad(acc, dq_a, rhs_l0, init_c=ni == 0, unit_flag=3 if ni == nt - 1 else 2)
    rhs_lock.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _grad_accumulate_query(
    pds_ready,
    a0_lock,
    b0_lock,
    dq_a,
    ds_l1,
    l1_kv,
    b0_ptr,
    dq_ptr,
    dq_ref,
    ni,
    nt,
    rhs_pong,
    double_buffer: tla.Constexpr[bool],
    interleaved_heads: tla.Constexpr[bool],
    preload_rhs: tla.Constexpr[bool] = False,
):
    # Hold A0 through the caller's optional RoPE product; accumulate dQ across KV tiles.
    if tla.const_expr(preload_rhs):
        # Start the first dQ column while Vector is still producing dS.
        first_rhs = tla.tile_view(l1_kv, tla.make_shape(128, 256), tla.make_coord(0, 0))
        first_l0 = tla.make_tensor_like(b0_ptr, first_rhs, tla.arch.nZ)
        b0_lock.lock(pipe=tla.pipes.MTE1)
        tla.copy(first_l0, first_rhs)
        b0_lock.unlock(pipe=tla.pipes.MTE1)
    tla.cross_core_wait_flag(pds_ready, tla.pipes.MTE1)
    a0_lock.lock(pipe=tla.pipes.MTE1)
    if tla.const_expr(interleaved_heads):
        head_shape = tla.make_shape(32, 128)
        for group in tla.range_constexpr(2):
            source = tla.tile_view(ds_l1, head_shape, tla.make_coord(group * 2, 0))
            dest = tla.tile_view(dq_a, head_shape, tla.make_coord(group, 0))
            tla.copy(dest, source)
    else:
        tla.copy(dq_a, ds_l1)
    a0_lock.unlock(pipe=tla.pipes.MTE1)
    a0_lock.lock(pipe=tla.pipes.CUBE)
    if tla.const_expr(double_buffer):
        half_ref = tla.tile_view(dq_ref, tla.make_shape(64, 128), tla.make_coord(0, 0))
        for col in tla.range_constexpr(4):
            bank = col % 2
            rhs_ptr = b0_ptr + bank * 128 * 128
            _grad_query_column(dq_a, l1_kv, rhs_ptr, (b0_lock, rhs_pong)[bank], dq_ptr, half_ref, col, ni, nt, 128)
    elif tla.const_expr(preload_rhs):
        b0_lock.lock(pipe=tla.pipes.CUBE)
        acc = tla.make_tensor_like(dq_ptr, dq_ref, tla.arch.L0Clayout)
        tla.mmad(acc, dq_a, first_l0, init_c=ni == 0, unit_flag=3 if ni == nt - 1 else 2)
        b0_lock.unlock(pipe=tla.pipes.CUBE)
        _grad_query_column(dq_a, l1_kv, b0_ptr, b0_lock, dq_ptr, dq_ref, 1, ni, nt, 256)
    else:
        for col in tla.range(2):
            _grad_query_column(dq_a, l1_kv, b0_ptr, b0_lock, dq_ptr, dq_ref, col, ni, nt, 256)


@tla.jit
def _grad_row_offset(row, width: tla.Constexpr[int], rows: tla.Constexpr[int]):
    """Use wide GM offsets when a physical tensor exceeds signed 32-bit indexing."""
    if tla.const_expr(rows * width > 1 << 31):
        return tla.Int64(row) * tla.Int64(width)
    else:
        return row * width


@tla.jit
def _grad_row_dot(dy, saved_out, row0, dy_for_dot, output_for_dot, dot_ub):
    half, dim = 32, 512
    input_layout = tla.make_layout(tla.make_shape(half, dim), tla.make_stride(dim, 1))
    widen_even = tla.params.CastParams()
    widen_odd = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
    # The first score is running on Cube while Vector forms <dO, O>.
    tla.copy(dy_for_dot, tla.make_tensor(dy.ptr + _grad_row_offset(row0, dim, dy.origin_shape[0]), input_layout))
    tla.copy(
        output_for_dot,
        tla.make_tensor(saved_out.ptr + _grad_row_offset(row0, dim, saved_out.origin_shape[0]), input_layout),
    )
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simd"):
        in_dtype = dy.ptr.dtype
        dot_fp = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        dot_bf = tla.create_mask(pattern=tla.mask.ALL, dtype=in_dtype)
        fragment = tla.make_shape(1, 128)
        for dot_row in tla.range(half):
            sum_even = tla.full(0.0, dtype=tla.Float32)
            sum_odd = tla.full(0.0, dtype=tla.Float32)
            for segment in tla.range(dim // 128):
                dot_coord = tla.make_coord(dot_row, segment)
                a = tla.tile_view(dy_for_dot, fragment, dot_coord).load()
                b = tla.tile_view(output_for_dot, fragment, dot_coord).load()
                a0 = a.to(tla.Float32, widen_even, mask=dot_bf)
                a1 = a.to(tla.Float32, widen_odd, mask=dot_bf)
                b0 = b.to(tla.Float32, widen_even, mask=dot_bf)
                b1 = b.to(tla.Float32, widen_odd, mask=dot_bf)
                sum_even = tla.add(sum_even, tla.mul(a0, b0, mask=dot_fp), mask=dot_fp)
                sum_odd = tla.add(sum_odd, tla.mul(a1, b1, mask=dot_fp), mask=dot_fp)
            total = tla.add(sum_even, sum_odd, mask=dot_fp).reduce(tla.ReductionOp.ADD, mask=dot_fp)
            result = tla.tile_view(dot_ub, tla.make_shape(1), tla.make_coord(dot_row))
            result.store(tla.full(total, dtype=tla.Float32), params=tla.params.UnalignStoreParams())
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_probability_mask(bound, column):
    width = bound - column
    width = width if width > 0 else tla.as_numeric(0)
    mask, _ = tla.update_mask(width, dtype=tla.Float32)
    return mask


@tla.jit
def _causal_tile_count(visible, max_tiles: tla.Constexpr[int]):
    """Use the same causal tile count on Cube and Vector."""
    count = (visible + 127) // 128
    return count if count < max_tiles else tla.as_numeric(max_tiles)


@tla.jit
def _grad_probability_stage(
    score_ub,
    dp_ub,
    dot_ub,
    stats,
    denominator,
    norm_ub,
    p_packed,
    ds_packed,
    scale,
    exchange,
    mla: tla.Constexpr[bool],
    token_tile=0,
    valid_start=0,
    valid_end=0,
    prefix: tla.Constexpr[bool] = False,
):
    half, bn = 32, 128
    broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
    convert = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_ROUND
    )
    tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        norm_left = tla.full(0.0, tla.Float32)
        norm_right = tla.full(0.0, tla.Float32)
        stride = p_packed.stride[1][1] // p_packed.shape[1][0]
        write_blocks = tla.params.BlockStoreParams(block_stride=stride)
        block_shape = tla.make_shape(1, bn)
        half_shape = tla.make_shape(1, 64)
        if tla.const_expr(prefix):
            column = token_tile * bn
            start_mask = (_grad_probability_mask(valid_start, column), _grad_probability_mask(valid_start, column + 64))
            stop_mask = (_grad_probability_mask(valid_end, column), _grad_probability_mask(valid_end, column + 64))
            zero = tla.full(0.0, tla.Float32)
        out_dtype = p_packed.ptr.dtype
        for row in tla.range(half):
            r = tla.make_coord(row)
            lse_row = tla.tile_view(stats, tla.make_shape(1), r).load(params=broadcast)
            dot_row = tla.tile_view(dot_ub, tla.make_shape(1), r).load(params=broadcast)
            p_left = tla.full(0.0, out_dtype)
            ds_left = tla.full(0.0, out_dtype)
            for col in tla.range_constexpr(2):
                coord = tla.make_coord(row, col)
                score = tla.tile_view(score_ub, half_shape, coord).load()
                dp = tla.tile_view(dp_ub, half_shape, coord).load()
                prob = tla.exp(tla.sub(tla.mul(score, scale, mask=lanes), lse_row, mask=lanes), mask=lanes)
                if tla.const_expr(prefix):
                    prob = tla.where(start_mask[col], zero, prob)
                    prob = tla.where(stop_mask[col], prob, zero)
                if tla.const_expr(mla):
                    if tla.const_expr(col == 0):
                        norm_left = tla.add(norm_left, prob, mask=lanes)
                    else:
                        norm_right = tla.add(norm_right, prob, mask=lanes)
                else:
                    denom = tla.tile_view(denominator, tla.make_shape(1), r).load(params=broadcast)
                    prob = tla.div(prob, denom, mask=lanes)
                grad = tla.mul(prob, tla.sub(dp, dot_row, mask=lanes), mask=lanes)
                if tla.const_expr(mla):
                    grad = tla.mul(grad, scale, mask=lanes)
                p_cast = prob.to(out_dtype, convert, lanes)
                ds_cast = grad.to(out_dtype, convert, lanes)
                if tla.const_expr(col == 0):
                    p_left = p_cast
                    ds_left = ds_cast
                else:
                    # Cast writes alternating BF16 lanes. Combine the two columns directly in NZ format.
                    p_row, p_unused = tla.deinterleave(p_left, p_cast)
                    ds_row, ds_unused = tla.deinterleave(ds_left, ds_cast)
                    packed_coord = tla.make_coord(row, 0)
                    tla.tile_view(p_packed, block_shape, packed_coord).store(p_row, params=write_blocks)
                    tla.tile_view(ds_packed, block_shape, packed_coord).store(ds_row, params=write_blocks)
        if tla.const_expr(mla):
            left_out = tla.tile_view(norm_ub, tla.make_shape(64), tla.make_coord(0))
            left_out.store(tla.mul(norm_left, 1.0 / 64, mask=lanes), mask=lanes)
            right_out = tla.tile_view(norm_ub, tla.make_shape(64), tla.make_coord(1))
            right_out.store(tla.mul(norm_right, 1.0 / 64, mask=lanes), mask=lanes)
    # SFAG gathers RoPE into the score buffer after Vector has finished reading it.
    if tla.const_expr(not mla):
        consumed = tla.flag("scores_consumed", tla.pipes.VECTOR, tla.pipes.MTE2)
        tla.set_flag(consumed)
        tla.wait_flag(consumed)
    packed_ready = tla.flag("probability_packed", tla.pipes.VECTOR, tla.pipes.MTE3)
    tla.set_flag(packed_ready)
    tla.wait_flag(packed_ready)


@tla.jit
def _grad_zero(gm, scratch, size: tla.Constexpr[int], worker, workers):
    """Distribute zero stores over Vector sub-cores, including partial final tiles."""
    tile = 32768
    dtype = gm.dtype
    buf = tla.recast_ptr(scratch, dtype=dtype)
    layout = tla.make_layout(tla.make_shape(tile), tla.make_stride(1))
    zeros = tla.make_tensor(buf, layout)
    with tla.vec.func(mode="simd"):
        lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype)
        width = 64 if (dtype == tla.Float32 or dtype == tla.Int32) else 128
        for segment in tla.range(tile // width):
            tla.tile_view(zeros, tla.make_shape(width), tla.make_coord(segment)).store(tla.full(0, dtype), mask=lanes)
    tla.pipe_barrier(tla.pipes.ALL)
    for block in tla.range(worker, size // tile, workers):
        tla.copy(tla.make_tensor(gm + tla.Int64(block) * tla.Int64(tile), layout), zeros)
    if tla.const_expr(size % tile):
        tail_layout = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        for tail in tla.range(worker, (size % tile) // 64, workers):
            tla.copy(
                tla.make_tensor(gm + (size // tile) * tile + tail * 64, tail_layout), tla.make_tensor(buf, tail_layout)
            )
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_check_indices(raw, status, scratch, count: tla.Constexpr[int], limit):
    """Record an invalid row for boundary dispatch and make every speculative address safe."""
    ilayout = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
    ids = tla.make_tensor(raw, ilayout)
    one = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    word = tla.make_tensor(tla.recast_ptr(scratch, dtype=tla.Int32), one)
    word[0] = limit - 1
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
        top = word.load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
        zero = tla.full(0, tla.Int32)
        margin = tla.full(0, tla.Int32)
        for col in tla.range(count // 64):
            part = tla.tile_view(ids, tla.make_shape(64), tla.make_coord(col))
            val = part.load()
            nonnegative = tla.max(val, zero, mask=mask)
            margin = tla.min(margin, tla.min(val, tla.sub(top, nonnegative, mask=mask), mask=mask), mask=mask)
            part.store(tla.min(nonnegative, top, mask=mask), mask=mask)
        lowest = margin.reduce(tla.ReductionOp.MIN, mask=mask)
        word.store(tla.full(lowest, dtype=tla.Int32), params=tla.params.UnalignStoreParams())
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(tla.make_tensor(status, one), word)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_causal_indices(raw, status, scratch, count: tla.Constexpr[int], limit, sentinel: tla.Constexpr[bool]):
    """Mask inactive slots and return the valid prefix length of this query."""
    ids = tla.make_tensor(raw, tla.make_layout(tla.make_shape(count), tla.make_stride(1)))
    one = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    ints = tla.recast_ptr(scratch, dtype=tla.Int32)
    word = tla.make_tensor(ints, one)
    top_word = tla.make_tensor(ints + 1, one)
    broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
    active = limit
    if active > count:
        active = tla.as_numeric(count)
    word[0] = active
    top_word[0] = limit - 1
    tla.pipe_barrier(tla.pipes.ALL)
    if tla.const_expr(sentinel):
        with tla.vec.func(mode="simd"):
            lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            end = word.load(params=broadcast)
            first = end
            zero = tla.full(0, tla.Int32)
            for group in tla.range(count // 64):
                positions = tla.arange(group * 64, dtype=tla.Int32)
                values = tla.tile_view(ids, tla.make_shape(64), tla.make_coord(group)).load()
                candidate = tla.where(tla.cmp(values, zero, "lt", mask=lanes), positions, end)
                first = tla.min(first, candidate, mask=lanes)
            earliest = first.reduce(tla.ReductionOp.MIN, mask=lanes)
            word.store(tla.full(earliest, tla.Int32), params=tla.params.UnalignStoreParams())
        tla.pipe_barrier(tla.pipes.ALL)
        active = word[0]
    with tla.vec.func(mode="simd"):
        lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
        zero = tla.full(0, tla.Int32)
        top = top_word.load(params=broadcast)
        end = word.load(params=broadcast)
        margin = zero
        for group in tla.range(count // 64):
            positions = tla.arange(group * 64, dtype=tla.Int32)
            valid = tla.cmp(positions, end, "lt", mask=lanes)
            tile = tla.tile_view(ids, tla.make_shape(64), tla.make_coord(group))
            value = tile.load()
            nonnegative = tla.max(value, zero, mask=lanes)
            edge = tla.min(value, tla.sub(top, nonnegative, mask=lanes), mask=lanes)
            margin = tla.min(margin, tla.where(valid, edge, zero), mask=lanes)
            safe = tla.min(nonnegative, top, mask=lanes)
            # Masked slots use distinct in-bounds rows to avoid zero-update contention.
            tile.store(tla.where(valid, safe, positions), mask=lanes)
        lowest = margin.reduce(tla.ReductionOp.MIN, mask=lanes)
        word.store(tla.full(lowest, tla.Int32), params=tla.params.UnalignStoreParams())
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(tla.make_tensor(status, one), word)
    tla.pipe_barrier(tla.pipes.ALL)
    return active


@tla.kernel
def _prepare_causal_indices(
    indices: tla.Tensor, safe: tla.Tensor, counts: tla.Tensor, status: tla.Tensor, first_visible: tla.Int32
):
    """Prepare full-row prefixes for a pipeline with per-subcore index buffers."""
    rows, width = indices.origin_shape
    layout = tla.make_layout(tla.make_shape(width), tla.make_stride(1))
    scalar = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    raw = tla.make_tensor(tla.allocate(width, tla.Int32, tla.AddressSpace.ub, 256), layout)
    scratch = tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256)
    stamp = tla.make_tensor(scratch, scalar)
    with tla.vector():
        worker = tla.arch.block_idx()
        workers = tla.arch.block_num()
        for row in tla.range(worker, rows, workers):
            offset = _grad_row_offset(row, width, rows)
            tla.copy(raw, tla.make_tensor(indices.ptr + offset, layout))
            tla.pipe_barrier(tla.pipes.ALL)
            count = _grad_causal_indices(raw.ptr, status.ptr + row, scratch, width, first_visible + row, True)
            stamp[0] = count
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(counts.ptr + row, scalar), stamp)
            tla.copy(tla.make_tensor(safe.ptr + offset, layout), raw)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_store_rows(
    src,
    dst,
    scratch,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    pitch: tla.Constexpr[int],
    group: tla.Constexpr[int],
    worker,
    workers,
    scale,
):
    """Cast completed FP32 accumulators directly into their public output rows."""
    shape = tla.make_shape(group, width)
    src_layout = tla.make_layout(shape, tla.make_stride(pitch, 1))
    local_layout = tla.make_layout(shape, tla.make_stride(width, 1))
    out_dtype = dst.dtype
    x = tla.make_tensor(tla.recast_ptr(scratch, dtype=tla.Float32), local_layout)
    y = tla.make_tensor(tla.recast_ptr(x.ptr + group * width, dtype=out_dtype), local_layout)
    flat = tla.make_layout(tla.make_shape(group * width), tla.make_stride(1))
    xv = tla.make_tensor(x.ptr, flat)
    yv = tla.make_tensor(y.ptr, flat)
    cvt = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_ROUND
    )
    load_lock = tla.mutex("writeback_source", id=0)
    store_lock = tla.mutex("writeback_output", id=1)
    for block in tla.range(worker, rows // group, workers):
        base = tla.Int64(block) * tla.Int64(group)
        load_lock.lock(pipe=tla.pipes.MTE2)
        tla.copy(x, tla.make_tensor(src + base * tla.Int64(pitch), src_layout))
        load_lock.unlock(pipe=tla.pipes.MTE2)
        load_lock.lock(pipe=tla.pipes.VECTOR)
        store_lock.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            packed = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
            for pair in tla.range(group * width // 128):
                frag = tla.make_shape(64)
                lo = tla.tile_view(xv, frag, tla.make_coord(2 * pair)).load()
                hi = tla.tile_view(xv, frag, tla.make_coord(2 * pair + 1)).load()
                lo = tla.mul(lo, scale, mask=lanes)
                hi = tla.mul(hi, scale, mask=lanes)
                joined, unused = tla.deinterleave(lo.to(out_dtype, cvt, lanes), hi.to(out_dtype, cvt, lanes))
                tla.tile_view(yv, tla.make_shape(128), tla.make_coord(pair)).store(joined, mask=packed)
            if tla.const_expr(group * width % 128 == 64):
                tail = tla.make_shape(64)
                at = tla.make_coord(group * width // 64 - 1)
                half_lanes, _ = tla.update_mask(64, dtype=out_dtype)
                value = tla.mul(tla.tile_view(xv, tail, at).load(), scale, mask=lanes)
                half_val = value.to(out_dtype, cvt, lanes)
                contiguous, unused_tail = tla.deinterleave(half_val, half_val)
                tla.tile_view(yv, tail, at).store(contiguous, mask=half_lanes)
        load_lock.unlock(pipe=tla.pipes.VECTOR)
        store_lock.unlock(pipe=tla.pipes.VECTOR)
        store_lock.lock(pipe=tla.pipes.MTE3)
        tla.copy(tla.make_tensor(dst + base * tla.Int64(width), local_layout), y)
        store_lock.unlock(pipe=tla.pipes.MTE3)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_store_kv_pair(
    source, dk, dv, scale, sources, targets, worker, workers, rows: tla.Constexpr[int], group: tla.Constexpr[int]
):
    """Overlap deinterleaving and conversion of the two FP32 accumulators with DMA."""
    width = 512
    gm_layout = tla.make_layout(tla.make_shape(group, width), tla.make_stride(2 * width, 1))
    flat_layout = tla.make_layout(tla.make_shape(group * width), tla.make_stride(1))
    tile_layout = tla.make_layout(tla.make_shape(group, width), tla.make_stride(width, 1))
    src0 = tla.mutex("read_key", id=0)
    src1 = tla.mutex("read_value", id=1)
    dst0 = tla.mutex("write_key", id=2)
    dst1 = tla.mutex("write_value", id=3)
    narrow = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_ROUND
    )
    for block in tla.range(worker, rows // group, workers):
        row_start = tla.Int64(block * group)
        # K and V have independent DMA and conversion buffers.
        for part in tla.range_constexpr(2):
            src_lock = (src0, src1)[part]
            dst_lock = (dst0, dst1)[part]
            src_ptr = sources + part * group * width
            dst_ptr = targets + part * group * width
            remote = tla.make_tensor(source + row_start * tla.Int64(2 * width) + tla.Int64(part * width), gm_layout)
            local = tla.make_tensor(src_ptr, tile_layout)
            src_lock.lock(pipe=tla.pipes.MTE2)
            tla.copy(local, remote)
            src_lock.unlock(pipe=tla.pipes.MTE2)
            src_lock.lock(pipe=tla.pipes.VECTOR)
            dst_lock.lock(pipe=tla.pipes.VECTOR)
            src = tla.make_tensor(src_ptr, flat_layout)
            dst = tla.make_tensor(dst_ptr, flat_layout)
            out_dtype = dk.dtype
            with tla.vec.func(mode="simd"):
                vf = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                bf = tla.create_mask(pattern=tla.mask.ALL, dtype=out_dtype)
                for pair in tla.range(group * width // 128):
                    frag = tla.make_shape(64)
                    lo = tla.tile_view(src, frag, tla.make_coord(pair * 2)).load()
                    hi = tla.tile_view(src, frag, tla.make_coord(pair * 2 + 1)).load()
                    if tla.const_expr(part == 0):
                        lo = tla.mul(lo, scale, mask=vf)
                        hi = tla.mul(hi, scale, mask=vf)
                    out_lo = lo.to(out_dtype, narrow, vf)
                    out_hi = hi.to(out_dtype, narrow, vf)
                    joined, _ = tla.deinterleave(out_lo, out_hi)
                    output_pair = tla.tile_view(dst, tla.make_shape(128), tla.make_coord(pair))
                    output_pair.store(joined, mask=bf)
            src_lock.unlock(pipe=tla.pipes.VECTOR)
            dst_lock.unlock(pipe=tla.pipes.VECTOR)
            dst_lock.lock(pipe=tla.pipes.MTE3)
            tla.copy(
                tla.make_tensor((dk, dv)[part] + row_start * tla.Int64(width), tile_layout),
                tla.make_tensor(dst_ptr, tile_layout),
            )
            dst_lock.unlock(pipe=tla.pipes.MTE3)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _grad_store_norms(norms, norm_out, kv_ub, count: tla.Constexpr[int], batches: tla.Constexpr[int], worker, workers):
    """Sum the two Vector sub-core contributions for every compressed token."""
    row_layout = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
    first = tla.make_tensor(tla.recast_ptr(kv_ub.ptr, dtype=tla.Float32), row_layout)
    second = tla.make_tensor(first.ptr + count, row_layout)
    for row in tla.range(worker, batches, workers):
        tla.copy(first, tla.make_tensor(norms.ptr + _grad_row_offset(row, count, 2 * batches), row_layout))
        tla.copy(second, tla.make_tensor(norms.ptr + _grad_row_offset(row + batches, count, 2 * batches), row_layout))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for col in tla.range(count // 64):
                part = tla.tile_view(first, tla.make_shape(64), tla.make_coord(col))
                other = tla.tile_view(second, tla.make_shape(64), tla.make_coord(col))
                part.store(tla.add(part.load(), other.load(), mask=lanes), mask=lanes)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(tla.make_tensor(norm_out.ptr + _grad_row_offset(row, count, batches), row_layout), first)
        tla.pipe_barrier(tla.pipes.ALL)
