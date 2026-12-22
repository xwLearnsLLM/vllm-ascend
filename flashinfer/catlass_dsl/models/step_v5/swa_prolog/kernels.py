# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CATLASS Python SWA prologue.

Ported from stepfun-ai/step-kernel PR 32 (a0512b0).
See THIRD_PARTY_NOTICES.md at the repository root.
The Cube pipeline is derived from CATLASS's matmul_exp_scale_ub example.
The Vector region consumes head-aligned Fixpipe tiles and writes the public
Q and gate outputs and the in-place KV cache.
"""

from dataclasses import dataclass

import catlass.tla as tla

from ._cache_kernel import FP8CacheLayout, fp8_tile_buffers, quantize_fp8_rows, store_fp8_row
from ._rope_kernel import copy_adjacent_rope


@dataclass(frozen=True)
class PrologueTiling:
    bm: tla.Constexpr[int] = 80
    bk: tla.Constexpr[int] = 128
    sk: tla.Constexpr[int] = 32
    spread: tla.Constexpr[bool] = True
    bulk_query_store: tla.Constexpr[bool] = False
    split_kv: tla.Constexpr[bool] = True
    query_heads_per_tile: tla.Constexpr[int] = 1
    burst_rope: tla.Constexpr[bool] = False


@tla.kernel
def swa_prolog(
    x: tla.Tensor,
    weight: tla.Tensor,
    q_weight: tla.Tensor,
    k_weight: tla.Tensor,
    cos: tla.Tensor,
    sin: tla.Tensor,
    positions: tla.Tensor,
    slots: tla.Tensor,
    q_out: tla.Tensor,
    gate_out: tla.Tensor,
    fp8_k: tla.Tensor,
    fp8_v: tla.Tensor,
    k_scale: tla.Tensor,
    v_scale: tla.Tensor,
    eps: tla.Constexpr[float],
    norm_weight_bias: tla.Constexpr[float],
    tiling: tla.Constexpr[PrologueTiling],
    weight_nz: tla.Constexpr[bool],
    fp8_layout: tla.Constexpr[FP8CacheLayout],
):
    bm = tiling.bm
    q_bk = tiling.bk
    q_sk = tiling.sk
    kv_bk = min(q_bk, 128)
    kv_sk = min(q_sk, 32)
    head = 192
    q_heads = 16
    q_width = q_heads * head
    q_group = tiling.query_heads_per_tile
    q_columns = head * q_group
    q_tiles = q_heads // q_group
    kv_gate_width = 2 * head + 16
    hidden = x.origin_shape[1]
    input_rows = x.origin_shape[0]
    token_count = q_out.origin_shape[0]
    # Use the compact UB layout for long inputs.
    prefill = token_count > 128 or q_group > 1
    pairs = cos.origin_shape[1]
    bfloat = x.ptr.dtype
    angle_dtype = cos.ptr.dtype
    num_full = input_rows // bm
    m_tail = input_rows - num_full * bm
    tail_m = max(16, (m_tail + 15) // 16 * 16)
    tail_jobs = (m_tail + tail_m - 1) // tail_m
    full_q_tasks = num_full * q_tiles
    tail_q_tasks = tail_jobs * q_tiles
    q_tasks = full_q_tasks + tail_q_tasks
    kv_tasks = num_full + tail_jobs
    query_passes = (
        (full_q_tasks, q_tiles, 0, bm, q_columns, 0),
        (tail_q_tasks, q_tiles, num_full * bm, tail_m, q_columns, 0),
    )
    if tla.const_expr(tiling.split_kv):
        passes = query_passes + (
            (num_full, 1, 0, bm, head, 2),
            (tail_jobs, 1, num_full * bm, tail_m, head, 2),
            (num_full, 1, 0, bm, head + 16, 3),
            (tail_jobs, 1, num_full * bm, tail_m, head + 16, 3),
        )
        shifts = (0, full_q_tasks, q_tasks, q_tasks + num_full, q_tasks + kv_tasks, q_tasks + kv_tasks + num_full)
        max_columns = head + 16
    else:
        passes = query_passes + (
            (num_full, 1, 0, bm, kv_gate_width, 1),
            (tail_jobs, 1, num_full * bm, tail_m, kv_gate_width, 1),
        )
        shifts = (0, full_q_tasks, q_tasks, q_tasks + num_full)
        max_columns = kv_gate_width
    max_columns = max(max_columns, q_columns)
    exchange = tla.cross_flag("projection_tile")
    mutex_l1a0 = tla.mutex("l1a0", id=0)
    mutex_l1b0 = tla.mutex("l1b0", id=1)
    mutex_l1a1 = tla.mutex("l1a1", id=2)
    mutex_l1b1 = tla.mutex("l1b1", id=3)
    mutex_l0a0 = tla.mutex("l0a0", id=4)
    mutex_l0b0 = tla.mutex("l0b0", id=5)
    mutex_l0a1 = tla.mutex("l0a1", id=6)
    mutex_l0b1 = tla.mutex("l0b1", id=7)
    mutex_l0c = tla.mutex("l0c", id=8)
    l1a0_ptr = tla.allocate(bm * q_bk, bfloat, tla.AddressSpace.l1, 512)
    l1a1_ptr = tla.allocate(bm * q_bk, bfloat, tla.AddressSpace.l1, 512)
    l1b_elems = max(q_bk * q_columns, kv_bk * (head + 16 if tiling.split_kv else kv_gate_width))
    l1b0_ptr = tla.allocate(l1b_elems, bfloat, tla.AddressSpace.l1, 512)
    l1b1_ptr = tla.allocate(l1b_elems, bfloat, tla.AddressSpace.l1, 512)
    l0a0_ptr = tla.allocate(bm * q_sk, bfloat, tla.AddressSpace.l0a, 512)
    l0a1_ptr = tla.allocate(bm * q_sk, bfloat, tla.AddressSpace.l0a, 512)
    l0b_elems = max(q_sk * q_columns, kv_sk * (head + 16 if tiling.split_kv else kv_gate_width))
    l0b0_ptr = tla.allocate(l0b_elems, bfloat, tla.AddressSpace.l0b, 512)
    l0b1_ptr = tla.allocate(l0b_elems, bfloat, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(bm * max_columns, tla.Float32, tla.AddressSpace.l0c, 1024)
    ubc_ptr = tla.allocate(bm // 2 * max_columns, tla.Float32, tla.AddressSpace.ub, 256)

    c0 = 0
    c1 = 1
    with tla.cube():
        for p in tla.range_constexpr(0, len(passes)):
            tasks, tiles_per_row, row_offset, rows, columns, kind = passes[p]
            is_kv = kind != 0
            if tla.const_expr(tasks > 0):
                bk = kv_bk if is_kv else q_bk
                sk = kv_sk if is_kv else q_sk
                k_tiles = hidden // bk
                sub_k = bk // sk
                block = tla.arch.block_idx()
                blocks = tla.arch.block_num()
                if tla.const_expr(tiling.spread):
                    block = (block + blocks - tla.Int32(shifts[p]) % blocks) % blocks
                # Each projection has a full-M pass followed by its optional tail.
                copy_rows = m_tail if p % 2 else rows
                a_layout = tla.make_layout(tla.make_shape(copy_rows, bk), tla.make_stride(hidden, 1))
                a_cube_layout = tla.make_layout_with_tag((rows, bk), bfloat, tla.arch.zN)
                b_layout = tla.make_layout(
                    tla.make_shape(bk, columns), tla.make_stride(1, hidden), layoutTag=tla.arch.ColumnMajor
                )
                if tla.const_expr(weight_nz):
                    weight_width = q_width + kv_gate_width
                    b_load_layout = tla.make_layout(
                        tla.make_shape((16, bk // 16), (16, columns // 16)),
                        tla.make_stride((1, weight_width * 16), (16, 256)),
                        origin_shape=tla.make_shape(bk, columns),
                        layoutTag=tla.arch.nZ,
                    )
                    b_k_stride, b_n_stride = weight_width, 16
                else:
                    b_load_layout = b_layout
                    b_k_stride, b_n_stride = 1, hidden
                ub_layout = tla.make_layout(tla.make_shape(rows, columns), tla.make_stride(columns, 1))
                for task in tla.range(block, tasks, blocks):
                    mt = task // tiles_per_row
                    nt = task % tiles_per_row
                    row0 = row_offset + mt * rows
                    a_base = x.ptr + row0.to(tla.Int64) * tla.Int64(hidden)
                    if tla.const_expr(kind == 3):
                        b_base = weight.ptr + (q_width + head) * b_n_stride
                    elif tla.const_expr(is_kv):
                        b_base = weight.ptr + q_width * b_n_stride
                    else:
                        b_base = weight.ptr + nt.to(tla.Int64) * tla.Int64(q_columns * b_n_stride)
                    ub_c_fix = tla.make_tensor(ubc_ptr, ub_layout)
                    l0_c = tla.make_tensor_like(l0c_ptr, ub_c_fix, tla.arch.L0Clayout)
                    gm_a_p = tla.make_tensor(a_base, a_layout)
                    gm_b_p = tla.make_tensor(b_base, b_load_layout)
                    l1_a_p = tla.make_tensor_like(l1a0_ptr, gm_a_p, tla.arch.zN)
                    l1_b_p = tla.make_tensor_like(l1b0_ptr, gm_b_p, tla.arch.nZ)
                    mutex_l1a0.lock(pipe=tla.pipes.MTE2)
                    mutex_l1b0.lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_a_p, gm_a_p)
                    tla.copy(l1_b_p, gm_b_p)
                    mutex_l1a0.unlock(pipe=tla.pipes.MTE2)
                    mutex_l1b0.unlock(pipe=tla.pipes.MTE2)

                    # L0C is free only after the previous tile's fixpipe has consumed it.
                    mutex_l0c.lock(pipe=tla.pipes.CUBE)

                    buf = tla.as_numeric(c0)
                    for kt in tla.range(c0, k_tiles, c1):
                        if buf == c0:
                            mutex_l1a0.lock(pipe=tla.pipes.MTE1)
                            mutex_l1b0.lock(pipe=tla.pipes.MTE1)
                        else:
                            mutex_l1a1.lock(pipe=tla.pipes.MTE1)
                            mutex_l1b1.lock(pipe=tla.pipes.MTE1)

                        # Prefetch the next K tile into the other stage.
                        if kt + c1 < k_tiles:
                            k_next = (kt + c1) * bk
                            gm_a_n = tla.make_tensor(a_base + k_next, a_layout)
                            gm_b_n = tla.make_tensor(b_base + k_next * b_k_stride, b_load_layout)
                            next_a_ptr = l1a1_ptr if buf == c0 else l1a0_ptr
                            next_b_ptr = l1b1_ptr if buf == c0 else l1b0_ptr
                            l1_a_n = tla.make_tensor_like(next_a_ptr, gm_a_n, tla.arch.zN)
                            l1_b_n = tla.make_tensor_like(next_b_ptr, gm_b_n, tla.arch.nZ)
                            if buf == c0:
                                mutex_l1a1.lock(pipe=tla.pipes.MTE2)
                                mutex_l1b1.lock(pipe=tla.pipes.MTE2)
                            else:
                                mutex_l1a0.lock(pipe=tla.pipes.MTE2)
                                mutex_l1b0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(l1_a_n, gm_a_n)
                            tla.copy(l1_b_n, gm_b_n)
                            if buf == c0:
                                mutex_l1a1.unlock(pipe=tla.pipes.MTE2)
                                mutex_l1b1.unlock(pipe=tla.pipes.MTE2)
                            else:
                                mutex_l1a0.unlock(pipe=tla.pipes.MTE2)
                                mutex_l1b0.unlock(pipe=tla.pipes.MTE2)

                        cur_a_ptr = l1a0_ptr if buf == c0 else l1a1_ptr
                        cur_b_ptr = l1b0_ptr if buf == c0 else l1b1_ptr
                        gm_b_c = tla.make_tensor(b_base, b_layout)
                        # ND2NZ loads only valid GM rows. Cube reads whole fractals;
                        # extra rows are independent and cannot reach GM writeback.
                        l1_a = tla.make_tensor(cur_a_ptr, a_cube_layout)
                        l1_b = tla.make_tensor_like(cur_b_ptr, gm_b_c, tla.arch.nZ)

                        # Two L0 stages so the MTE1 copy of the next sk chunk overlaps the
                        # current MAC.
                        l1_a_p0 = tla.tile_view(l1_a, tla.make_shape(rows, sk), tla.make_coord(c0, c0))
                        l1_b_p0 = tla.tile_view(l1_b, tla.make_shape(sk, columns), tla.make_coord(c0, c0))
                        l0_a_p = tla.make_tensor_like(l0a0_ptr, l1_a_p0, tla.arch.zN)
                        l0_b_p = tla.make_tensor_like(l0b0_ptr, l1_b_p0, tla.arch.nZ)
                        mutex_l0a0.lock(pipe=tla.pipes.MTE1)
                        mutex_l0b0.lock(pipe=tla.pipes.MTE1)
                        tla.copy(l0_a_p, l1_a_p0)
                        tla.copy(l0_b_p, l1_b_p0)
                        mutex_l0a0.unlock(pipe=tla.pipes.MTE1)
                        mutex_l0b0.unlock(pipe=tla.pipes.MTE1)

                        lbuf = tla.as_numeric(c0)
                        for step_k in tla.range(c0, sub_k, c1):
                            if lbuf == c0:
                                mutex_l0a0.lock(pipe=tla.pipes.CUBE)
                                mutex_l0b0.lock(pipe=tla.pipes.CUBE)
                            else:
                                mutex_l0a1.lock(pipe=tla.pipes.CUBE)
                                mutex_l0b1.lock(pipe=tla.pipes.CUBE)

                            # Next-chunk views are pure metadata and built unconditionally;
                            # only the guarded copy below touches them.
                            l1_a_q = tla.tile_view(
                                l1_a,
                                tla.make_shape(rows, sk),
                                tla.make_coord(c0, step_k + c1),
                            )
                            l1_b_q = tla.tile_view(
                                l1_b,
                                tla.make_shape(sk, columns),
                                tla.make_coord(step_k + c1, c0),
                            )
                            nxt_a_ptr = l0a1_ptr if lbuf == c0 else l0a0_ptr
                            nxt_b_ptr = l0b1_ptr if lbuf == c0 else l0b0_ptr
                            l0_a_n = tla.make_tensor_like(nxt_a_ptr, l1_a_q, tla.arch.zN)
                            l0_b_n = tla.make_tensor_like(nxt_b_ptr, l1_b_q, tla.arch.nZ)
                            if step_k + c1 < sub_k:
                                if lbuf == c0:
                                    mutex_l0a1.lock(pipe=tla.pipes.MTE1)
                                    mutex_l0b1.lock(pipe=tla.pipes.MTE1)
                                else:
                                    mutex_l0a0.lock(pipe=tla.pipes.MTE1)
                                    mutex_l0b0.lock(pipe=tla.pipes.MTE1)
                                tla.copy(l0_a_n, l1_a_q)
                                tla.copy(l0_b_n, l1_b_q)
                                if lbuf == c0:
                                    mutex_l0a1.unlock(pipe=tla.pipes.MTE1)
                                    mutex_l0b1.unlock(pipe=tla.pipes.MTE1)
                                else:
                                    mutex_l0a0.unlock(pipe=tla.pipes.MTE1)
                                    mutex_l0b0.unlock(pipe=tla.pipes.MTE1)

                            cur_l0a_ptr = l0a0_ptr if lbuf == c0 else l0a1_ptr
                            cur_l0b_ptr = l0b0_ptr if lbuf == c0 else l0b1_ptr
                            l1_a_k = tla.tile_view(l1_a, tla.make_shape(rows, sk), tla.make_coord(c0, step_k))
                            l1_b_k = tla.tile_view(l1_b, tla.make_shape(sk, columns), tla.make_coord(step_k, c0))
                            l0_a = tla.make_tensor_like(cur_l0a_ptr, l1_a_k, tla.arch.zN)
                            l0_b = tla.make_tensor_like(cur_l0b_ptr, l1_b_k, tla.arch.nZ)

                            # The first fragment initialises the accumulator; the last
                            # one closes the MMAD chain for the fixpipe (unit_flag bit 0).
                            init_c = kt == c0 and step_k == c0
                            unit_flag = 0b11 if (kt + c1 >= k_tiles) and (step_k + c1 >= sub_k) else 0b10
                            tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)

                            if lbuf == c0:
                                mutex_l0a0.unlock(pipe=tla.pipes.CUBE)
                                mutex_l0b0.unlock(pipe=tla.pipes.CUBE)
                            else:
                                mutex_l0a1.unlock(pipe=tla.pipes.CUBE)
                                mutex_l0b1.unlock(pipe=tla.pipes.CUBE)
                            lbuf = c1 - lbuf

                        if buf == c0:
                            mutex_l1a0.unlock(pipe=tla.pipes.MTE1)
                            mutex_l1b0.unlock(pipe=tla.pipes.MTE1)
                        else:
                            mutex_l1a1.unlock(pipe=tla.pipes.MTE1)
                            mutex_l1b1.unlock(pipe=tla.pipes.MTE1)
                        buf = c1 - buf

                    # Hand the fp32 tile to the two AIV halves.  unit_flag=3 closes the
                    # accumulation chain so the fixpipe observes a complete tile.
                    mutex_l0c.unlock(pipe=tla.pipes.CUBE)
                    mutex_l0c.lock(pipe=tla.pipes.FIX)
                    tla.cross_core_wait_flag(exchange, tla.pipes.FIX)
                    tla.copy(
                        ub_c_fix,
                        l0_c,
                        tla.params.CopyL0C2DstParams(
                            unit_flag=3,
                            l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                        ),
                    )
                    tla.cross_core_set_flag(exchange, tla.pipes.FIX)
                    mutex_l0c.unlock(pipe=tla.pipes.FIX)

    out_width = 448
    angle_pitch = 128
    angle_elems = bm // 2 * angle_pitch
    if tla.const_expr(prefill):
        out_width = (max_columns + 63) // 64 * 64
        angle_pitch = (pairs + 31) // 32 * 32
        # Reserve space for the final SIMD load at the end of a packed table.
        angle_elems = bm // 2 * angle_pitch + 128
    out_ptr = tla.allocate(bm // 2 * out_width, tla.BFloat16, tla.AddressSpace.ub, 256)
    q_weights_ptr = tla.allocate(head, q_weight.ptr.dtype, tla.AddressSpace.ub, 256)
    k_weights_ptr = q_weights_ptr
    if tla.const_expr(q_weight.ptr.dtype != k_weight.ptr.dtype):
        k_weights_ptr = tla.allocate(head, k_weight.ptr.dtype, tla.AddressSpace.ub, 256)
    if tla.const_expr(tiling.burst_rope):
        cos_ptr = tla.allocate(angle_elems * 2, angle_dtype, tla.AddressSpace.ub, 256)
        sin_ptr = cos_ptr + pairs
    else:
        cos_ptr = tla.allocate(angle_elems, angle_dtype, tla.AddressSpace.ub, 256)
        sin_ptr = tla.allocate(angle_elems, angle_dtype, tla.AddressSpace.ub, 256)
    if tla.const_expr(not prefill):
        norm_ptr = tla.allocate(bm // 2 * head, tla.Float32, tla.AddressSpace.ub, 256)
    mutex_out = tla.mutex("output_ub", id=9)
    mutex_metadata = tla.mutex("metadata_ub", id=10)
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
        cast_bf = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        cast_f32 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        masked_load = tla.params.BlockLoadParams(block_stride=1)
        unpack_bf = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        for p in tla.range_constexpr(0, len(passes)):
            tasks, tiles_per_row, row_offset, rows, columns, kind = passes[p]
            is_kv = kind != 0
            if tla.const_expr(tasks > 0):
                weights_ptr = k_weights_ptr if is_kv else q_weights_ptr
                w_local = tla.make_tensor(
                    weights_ptr, tla.make_layout(tla.make_shape(1, head), tla.make_stride(head, 1))
                )
                vec_block = tla.arch.block_idx()
                vec_blocks = tla.arch.block_num()
                if tla.const_expr(tiling.spread):
                    vec_block = (vec_block + vec_blocks - tla.Int32(shifts[p]) % vec_blocks) % vec_blocks
                half = rows // 2
                padded_width = (columns + 63) // 64 * 64
                slab = tla.make_tensor(
                    ubc_ptr, tla.make_layout(tla.make_shape(half, columns), tla.make_stride(columns, 1))
                )
                out = tla.make_tensor(
                    out_ptr, tla.make_layout(tla.make_shape(half, padded_width), tla.make_stride(padded_width, 1))
                )
                epi_heads = 1 if is_kv else q_group
                if tla.const_expr(epi_heads > 1):
                    flat_layout = tla.make_layout(tla.make_shape(half * epi_heads, head), tla.make_stride(head, 1))
                    slab_norm = tla.make_tensor(ubc_ptr, flat_layout)
                    out_norm = tla.make_tensor(out_ptr, flat_layout)
                else:
                    slab_norm, out_norm = slab, out
                if tla.const_expr(not prefill):
                    normalized = tla.make_tensor(
                        norm_ptr, tla.make_layout(tla.make_shape(half, head), tla.make_stride(head, 1))
                    )
                else:
                    normalized = out_norm
                if tla.const_expr(is_kv):
                    fp8, scales = fp8_tile_buffers(ubc_ptr, half, 2 if kind == 1 else 1)
                if tla.const_expr(tiling.burst_rope):
                    angle_layout = tla.make_layout(tla.make_shape(half, pairs), tla.make_stride(2 * angle_pitch, 1))
                    cos_local = tla.make_tensor(cos_ptr, angle_layout)
                    sin_local = tla.make_tensor(sin_ptr, angle_layout)
                    angle_gm = tla.make_tensor(
                        cos.ptr,
                        tla.make_layout(
                            tla.make_shape(cos.origin_shape[0], 2 * pairs), tla.make_stride(cos.stride[0], 1)
                        ),
                    )
                    angle_ub = tla.make_tensor(
                        cos_ptr, tla.make_layout(tla.make_shape(half, 2 * pairs), tla.make_stride(2 * angle_pitch, 1))
                    )
                else:
                    cos_local = tla.make_tensor(
                        cos_ptr, tla.make_layout(tla.make_shape(half, angle_pitch), tla.make_stride(angle_pitch, 1))
                    )
                    sin_local = tla.make_tensor(
                        sin_ptr, tla.make_layout(tla.make_shape(half, angle_pitch), tla.make_stride(angle_pitch, 1))
                    )
                for task in tla.range(vec_block, tasks, vec_blocks):
                    mt = task // tiles_per_row
                    nt = task % tiles_per_row
                    row0 = row_offset + mt * rows + sub * half
                    tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
                    mutex_out.lock(pipe=tla.pipes.VECTOR)
                    if tla.const_expr(kind != 3):
                        mutex_metadata.lock(pipe=tla.pipes.MTE2)
                        if tla.const_expr(is_kv):
                            tla.copy(w_local, k_weight)
                        else:
                            tla.copy(w_local, q_weight)
                        if tla.const_expr(tiling.burst_rope):
                            copy_adjacent_rope(angle_gm, angle_ub, positions, row0, token_count, half, pairs)
                        else:
                            for angle_row_index in tla.range(half):
                                angle_row_index_token = row0 + angle_row_index
                                if angle_row_index_token < token_count:
                                    position = positions[angle_row_index_token].to(tla.Int32)
                                    angle_shape = tla.make_shape(1, pairs)
                                    angle_dst = tla.make_coord(angle_row_index, 0)
                                    angle_src = tla.make_coord(position, 0)
                                    tla.copy(
                                        tla.get_tile(cos_local, angle_dst, angle_shape),
                                        tla.get_tile(cos, angle_src, angle_shape),
                                    )
                                    tla.copy(
                                        tla.get_tile(sin_local, angle_dst, angle_shape),
                                        tla.get_tile(sin, angle_src, angle_shape),
                                    )
                        mutex_metadata.unlock(pipe=tla.pipes.MTE2)
                        mutex_metadata.lock(pipe=tla.pipes.VECTOR)

                        with tla.vec.func(mode="simd"):
                            lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                            ones = tla.full(1.0, dtype=tla.Float32)
                            for norm_row_index in tla.range(half * epi_heads):
                                row_tile = tla.make_shape(1, 64)
                                x0 = (
                                    tla.tile_view(slab_norm, row_tile, tla.make_coord(norm_row_index, 0))
                                    .load()
                                    .to(tla.BFloat16, cast_bf)
                                    .to(tla.Float32, cast_f32)
                                )
                                x1 = (
                                    tla.tile_view(slab_norm, row_tile, tla.make_coord(norm_row_index, 1))
                                    .load()
                                    .to(tla.BFloat16, cast_bf)
                                    .to(tla.Float32, cast_f32)
                                )
                                x2 = (
                                    tla.tile_view(slab_norm, row_tile, tla.make_coord(norm_row_index, 2))
                                    .load()
                                    .to(tla.BFloat16, cast_bf)
                                    .to(tla.Float32, cast_f32)
                                )
                                squares = tla.add(tla.add(tla.mul(x0, x0), tla.mul(x1, x1)), tla.mul(x2, x2))
                                total = tla.full(squares.reduce(tla.ReductionOp.ADD, mask=lanes), dtype=tla.Float32)
                                inv = tla.div(ones, tla.sqrt(tla.add(tla.mul(total, 1.0 / head), eps)))
                                for chunk in tla.range_constexpr(0, 3):
                                    value = (x0, x1, x2)[chunk]
                                    w_tile = tla.tile_view(w_local, row_tile, tla.make_coord(0, chunk))
                                    if tla.const_expr(weights_ptr.dtype == tla.BFloat16):
                                        w = w_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                    else:
                                        w = w_tile.load()
                                    y = tla.mul(tla.mul(value, inv), tla.add(w, norm_weight_bias)).to(
                                        tla.BFloat16, cast_bf
                                    )
                                    coord = tla.make_coord(norm_row_index, chunk)
                                    if tla.const_expr(prefill):
                                        # Round to BF16 at the same boundary before applying RoPE in place.
                                        tla.tile_view(normalized, row_tile, coord).store(y, pack)
                                    else:
                                        tla.tile_view(normalized, row_tile, coord).store(y.to(tla.Float32, cast_f32))
                        tla.pipe_barrier(tla.pipes.ALL)

                    with tla.vec.func(mode="simd"):
                        fp32_lanes, _ = tla.update_mask(32, dtype=tla.Float32)
                        fp32_gate_lanes, _ = tla.update_mask(16, dtype=tla.Float32)
                        pack_lanes, _ = tla.update_mask(64, dtype=tla.BFloat16)
                        all_pack = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
                        for rope_row_index in tla.range(half * epi_heads):
                            pair_tile = tla.make_shape(1, 32)
                            if tla.const_expr(kind != 3):
                                for chunk in tla.range_constexpr(0, pairs // 32):
                                    lo = tla.make_coord(rope_row_index, chunk)
                                    hi = tla.make_coord(rope_row_index, chunk + pairs // 32)
                                    if tla.const_expr(prefill):
                                        a = (
                                            tla.tile_view(normalized, pair_tile, lo)
                                            .load(unpack_bf)
                                            .to(tla.Float32, cast_f32)
                                        )
                                        b = (
                                            tla.tile_view(normalized, pair_tile, hi)
                                            .load(unpack_bf)
                                            .to(tla.Float32, cast_f32)
                                        )
                                    else:
                                        a = tla.tile_view(normalized, pair_tile, lo).load(masked_load, mask=fp32_lanes)
                                        b = tla.tile_view(normalized, pair_tile, hi).load(masked_load, mask=fp32_lanes)
                                    angle_coord = tla.make_coord(rope_row_index // epi_heads, chunk)
                                    cos_tile = tla.tile_view(cos_local, pair_tile, angle_coord)
                                    sin_tile = tla.tile_view(sin_local, pair_tile, angle_coord)
                                    if tla.const_expr(angle_dtype == tla.BFloat16):
                                        c = cos_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                        d = sin_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                    else:
                                        c = cos_tile.load(masked_load, mask=fp32_lanes)
                                        d = sin_tile.load(masked_load, mask=fp32_lanes)
                                    y0 = tla.sub(tla.mul(a, c), tla.mul(b, d))
                                    y1 = tla.add(tla.mul(a, d), tla.mul(b, c))
                                    tla.tile_view(out_norm, pair_tile, lo).store(
                                        y0.to(tla.BFloat16, cast_bf), pack, mask=pack_lanes
                                    )
                                    tla.tile_view(out_norm, pair_tile, hi).store(
                                        y1.to(tla.BFloat16, cast_bf), pack, mask=pack_lanes
                                    )
                                if tla.const_expr(not prefill):
                                    for chunk in tla.range_constexpr(2 * pairs // 32, 6):
                                        coord = tla.make_coord(rope_row_index, chunk)
                                        val = tla.tile_view(normalized, pair_tile, coord).load(
                                            masked_load, mask=fp32_lanes
                                        )
                                        tla.tile_view(out_norm, pair_tile, coord).store(
                                            val.to(tla.BFloat16, cast_bf), pack, mask=pack_lanes
                                        )
                            if tla.const_expr(kind == 1 or kind == 3):
                                raw_first_chunk = 3 if kind == 1 else 0
                                raw_last_chunk = raw_first_chunk + 3
                                for chunk in tla.range_constexpr(raw_first_chunk, raw_last_chunk + 1):
                                    coord = tla.make_coord(rope_row_index, chunk)
                                    if tla.const_expr(chunk == raw_last_chunk):
                                        val = tla.tile_view(slab, tla.make_shape(1, 64), coord).load(
                                            masked_load, mask=fp32_gate_lanes
                                        )
                                    else:
                                        val = tla.tile_view(slab, tla.make_shape(1, 64), coord).load()
                                    tla.tile_view(out, tla.make_shape(1, 64), coord).store(
                                        val.to(tla.BFloat16, cast_bf), pack, mask=all_pack
                                    )
                    if tla.const_expr(kind != 3):
                        mutex_metadata.unlock(pipe=tla.pipes.VECTOR)
                    if tla.const_expr(is_kv):
                        tla.pipe_barrier(tla.pipes.ALL)
                        quantize_fp8_rows(out, fp8, scales, half, 0, 0)
                        if tla.const_expr(kind == 1):
                            quantize_fp8_rows(out, fp8, scales, half, head, 8)
                    mutex_out.unlock(pipe=tla.pipes.VECTOR)
                    mutex_out.lock(pipe=tla.pipes.MTE3)
                    if tla.const_expr(tiling.bulk_query_store and not is_kv):
                        if row0 < token_count:
                            q_group_shape = tla.make_shape(half, columns)
                            q_destination = tla.get_tile(q_out, tla.make_coord(row0, nt * columns), q_group_shape)
                            tla.copy(q_destination, out)
                    for store_row_index in tla.range(half):
                        store_row_index_token = row0 + store_row_index
                        if store_row_index_token < token_count:
                            if tla.const_expr(is_kv):
                                if tla.const_expr(kind == 1 or kind == 3):
                                    gate_row = tla.make_shape(1, 16)
                                    gate_offset = 2 * head if kind == 1 else head
                                    tla.copy(
                                        tla.get_tile(gate_out, tla.make_coord(store_row_index_token, 0), gate_row),
                                        tla.get_tile(out, tla.make_coord(store_row_index, gate_offset), gate_row),
                                    )
                                v_offset = head if kind == 1 else 0
                                fp8_slot = slots[store_row_index_token].to(tla.Int64)
                                valid = fp8_slot >= tla.Int64(0)
                                capacity = tla.Int64(fp8_layout.capacity)
                                if valid and fp8_slot < capacity:
                                    if tla.const_expr(kind == 1 or kind == 2):
                                        store_fp8_row(
                                            fp8_k,
                                            k_scale,
                                            fp8_slot,
                                            fp8,
                                            scales,
                                            store_row_index,
                                            0,
                                            0,
                                            fp8_layout.page_size,
                                            fp8_layout.k_stride,
                                            fp8_layout.ks_stride,
                                        )
                                    if tla.const_expr(kind == 1 or kind == 3):
                                        store_fp8_row(
                                            fp8_v,
                                            v_scale,
                                            fp8_slot,
                                            fp8,
                                            scales,
                                            store_row_index,
                                            v_offset,
                                            8 if kind == 1 else 0,
                                            fp8_layout.page_size,
                                            fp8_layout.v_stride,
                                            fp8_layout.vs_stride,
                                        )
                            elif tla.const_expr(not tiling.bulk_query_store):
                                q_row = tla.make_shape(1, columns)
                                q_dst = tla.get_tile(q_out, tla.make_coord(store_row_index_token, nt * columns), q_row)
                                tla.copy(q_dst, tla.get_tile(out, tla.make_coord(store_row_index, 0), q_row))
                    mutex_out.unlock(pipe=tla.pipes.MTE3)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
