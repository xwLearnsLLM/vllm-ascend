# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Step5 GBSA prologue in CATLASS Python.

Ported from step-kernel atten_prologue sparse_step5. The Cube pipeline keeps
the dual L1 and dual L0 staging of the dense prologue. The seven N sections
have independent vector epilogues. Main K/V are written only as paged E4M3.
"""

from dataclasses import dataclass
from functools import lru_cache

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from ._cache_kernel import FP8CacheLayout, bind_fp8_buffers, fp8_tile_buffers, quantize_fp8_rows, store_fp8_row


@dataclass(frozen=True)
class PrologueTiling:
    bm: tla.Constexpr[int] = 80
    bk: tla.Constexpr[int] = 256
    sk: tla.Constexpr[int] = 32
    spread: tla.Constexpr[bool] = True
    bulk_query: tla.Constexpr[bool] = False
    unroll_ring: tla.Constexpr[bool] = True
    score_in_l1: tla.Constexpr[bool] = True


@dataclass(frozen=True)
class CacheLayout:
    block_size: tla.Constexpr[int]
    block_stride: tla.Constexpr[int]
    slot_stride: tla.Constexpr[int]


@tla.jit
def cache_row(cache, slot, geometry: tla.Constexpr[CacheLayout]):
    if tla.const_expr(geometry.block_stride == geometry.block_size * geometry.slot_stride):
        offset = slot.to(tla.Int64) * tla.Int64(geometry.slot_stride)
    else:
        offset = (slot // geometry.block_size).to(tla.Int64) * tla.Int64(geometry.block_stride)
        offset = offset + (slot % geometry.block_size).to(tla.Int64) * tla.Int64(geometry.slot_stride)
    layout = tla.make_layout(tla.make_shape(1, 192), tla.make_stride(192, 1))
    return tla.make_tensor(cache.ptr + offset, layout)


@tla.kernel(core_ratio=tla.arch.C1V2)
def sparse_projection(
    x: tla.Tensor,
    weight: tla.Tensor,
    score_weight: tla.Tensor,
    q_gamma: tla.Tensor,
    k_gamma: tla.Tensor,
    iq_gamma: tla.Tensor,
    ik_gamma: tla.Tensor,
    ik_beta: tla.Tensor,
    cos: tla.Tensor,
    sin: tla.Tensor,
    index_cos: tla.Tensor,
    index_sin: tla.Tensor,
    positions: tla.Tensor,
    slots: tla.Tensor,
    query_start: tla.Tensor,
    seq_lens: tla.Tensor,
    ring_base: tla.Tensor,
    q_out: tla.Tensor,
    gate_out: tla.Tensor,
    iq_out: tla.Tensor,
    scores_out: tla.Tensor,
    k_cache: tla.Tensor,
    v_cache: tla.Tensor,
    kz: tla.Tensor,
    summary: tla.Tensor,
    ring: tla.Tensor,
    summary_slots: tla.Tensor,
    fp8_k: tla.Tensor,
    fp8_v: tla.Tensor,
    k_scale: tla.Tensor,
    v_scale: tla.Tensor,
    k_layout: tla.Constexpr[CacheLayout],
    v_layout: tla.Constexpr[CacheLayout],
    capacity: tla.Constexpr[int],
    summary_regions: tla.Constexpr[int],
    eps: tla.Constexpr[float],
    index_eps: tla.Constexpr[float],
    score_scale: tla.Constexpr[float],
    tiling: tla.Constexpr[PrologueTiling],
    merged: tla.Constexpr[bool],
    weight_nz: tla.Constexpr[bool],
    score_nz: tla.Constexpr[bool],
    model_outputs: tla.Constexpr[bool],
    main_bias: tla.Constexpr[float],
    index_q_bias: tla.Constexpr[float],
    fp8_layout: tla.Constexpr[FP8CacheLayout],
    store_bf16: tla.Constexpr[bool],
):
    bm, q_bk, q_sk = tiling.bm, tiling.bk, tiling.sk
    hidden = 4096
    input_rows = x.origin_shape[0]
    token_count = q_out.origin_shape[0]
    # Keep prefill-sized tiles within UB in both output modes.
    prefill = token_count > 128
    bfloat = x.ptr.dtype
    num_full = input_rows // bm
    m_tail = input_rows - num_full * bm
    tail_m = max(16, (m_tail + 15) // 16 * 16)
    tail_jobs = (m_tail + tail_m - 1) // tail_m
    # (heads in the section, N per task, first column in the packed projection).
    sections = (
        (16, 192, 0),
        (1, 192, 3072),
        (1, 192, 3264),
        (4, 256, 3456),
        (1, 256, 4480),
        (1, 272, 4736),
        (1, 16, 0),
    )
    heads_before = (0, 16, 17, 18, 22, 23, 24)
    max_columns = 272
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
    l1b_elems = q_bk * max_columns
    l1b0_ptr = tla.allocate(l1b_elems, bfloat, tla.AddressSpace.l1, 512)
    l1b1_ptr = tla.allocate(l1b_elems, bfloat, tla.AddressSpace.l1, 512)
    l0a0_ptr = tla.allocate(bm * q_sk, bfloat, tla.AddressSpace.l0a, 512)
    l0a1_ptr = tla.allocate(bm * q_sk, bfloat, tla.AddressSpace.l0a, 512)
    l0b_elems = q_sk * max_columns
    l0b0_ptr = tla.allocate(l0b_elems, bfloat, tla.AddressSpace.l0b, 512)
    l0b1_ptr = tla.allocate(l0b_elems, bfloat, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(bm * max_columns, tla.Float32, tla.AddressSpace.l0c, 1024)
    ubc_ptr = tla.allocate(bm // 2 * max_columns, tla.Float32, tla.AddressSpace.ub, 256)

    c0 = 0
    c1 = 1
    with tla.cube():
        for p in tla.range_constexpr(0, 14):
            kind, tail = p // 2, p % 2
            tiles_per_row, columns, first_column = sections[kind]
            rows, m_tiles, row_offset = (bm, num_full, 0) if tail == 0 else (tail_m, tail_jobs, num_full * bm)
            tasks = m_tiles * tiles_per_row
            shift = heads_before[kind] * (num_full + tail_jobs) + tail * num_full * tiles_per_row
            if tla.const_expr(tasks > 0):
                bk = q_bk
                sk = q_sk
                k_tiles = hidden // bk
                sub_k = bk // sk
                block = tla.arch.block_idx()
                blocks = tla.arch.block_num()
                if tla.const_expr(tiling.spread):
                    block = (block + blocks - tla.Int32(shift) % blocks) % blocks
                copy_rows = m_tail if tail else rows
                a_layout = tla.make_layout(tla.make_shape(copy_rows, bk), tla.make_stride(hidden, 1))
                a_cube_layout = tla.make_layout_with_tag((rows, bk), bfloat, tla.arch.zN)
                b_layout = tla.make_layout(
                    tla.make_shape(bk, columns), tla.make_stride(1, hidden), layoutTag=tla.arch.ColumnMajor
                )
                packed_b = score_nz if kind == 6 else weight_nz
                if tla.const_expr(packed_b):
                    weight_width = 16 if kind == 6 else 5008
                    b_load_layout = tla.make_layout(
                        tla.make_shape((16, bk // 16), (16, columns // 16)),
                        tla.make_stride((1, weight_width * 16), (16, 256)),
                        origin_shape=tla.make_shape(bk, columns),
                        layoutTag=tla.arch.nZ,
                    )
                    b_k_stride, b_n_stride = weight_width, 16
                else:
                    load_columns = 4 if kind == 6 and tiling.score_in_l1 else columns
                    b_load_layout = tla.make_layout(
                        tla.make_shape(bk, load_columns),
                        tla.make_stride(1, hidden),
                        layoutTag=tla.arch.ColumnMajor,
                    )
                    b_k_stride, b_n_stride = 1, hidden
                ub_layout = tla.make_layout(tla.make_shape(rows, columns), tla.make_stride(columns, 1))
                for task in tla.range(block, tasks, blocks):
                    mt = task // tiles_per_row
                    nt = task % tiles_per_row
                    row0 = row_offset + mt * rows
                    a_base = x.ptr + row0.to(tla.Int64) * tla.Int64(hidden)
                    if tla.const_expr(kind == 6):
                        b_base = score_weight.ptr
                    else:
                        b_base = weight.ptr + (first_column + nt * columns).to(tla.Int64) * tla.Int64(b_n_stride)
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
        if tla.const_expr(merged):
            tla.sync_all()

    half_max = bm // 2
    bf_out_ptr = tla.allocate(half_max * 320, bfloat, tla.AddressSpace.ub, 256)
    if tla.const_expr(prefill):
        # Reuse the Cube slab after index-Q normalization. Scale score rows in place.
        fp8_ptr = tla.recast_ptr(ubc_ptr, dtype=tla.Float8E4M3FN)
        score_ptr = ubc_ptr
        angle_pitch = 32
        angle_elems = half_max * angle_pitch + 128
    else:
        fp8_ptr = tla.allocate(half_max * 256, tla.Float8E4M3FN, tla.AddressSpace.ub, 256)
        score_ptr = tla.allocate(half_max * 16, tla.Float32, tla.AddressSpace.ub, 256)
        angle_pitch = 64
        angle_elems = half_max * angle_pitch
    main_gamma_ptr = tla.allocate(192, q_gamma.ptr.dtype, tla.AddressSpace.ub, 256)
    index_gamma_ptr = tla.allocate(256, iq_gamma.ptr.dtype, tla.AddressSpace.ub, 256)
    main_k_gamma_ptr = main_gamma_ptr
    if tla.const_expr(q_gamma.ptr.dtype != k_gamma.ptr.dtype):
        main_k_gamma_ptr = tla.allocate(192, k_gamma.ptr.dtype, tla.AddressSpace.ub, 256)
    index_k_gamma_ptr = index_gamma_ptr
    if tla.const_expr(iq_gamma.ptr.dtype != ik_gamma.ptr.dtype):
        index_k_gamma_ptr = tla.allocate(256, ik_gamma.ptr.dtype, tla.AddressSpace.ub, 256)
    beta_ptr = tla.allocate(256, ik_beta.ptr.dtype, tla.AddressSpace.ub, 256)
    cos_ptr = tla.allocate(angle_elems, cos.ptr.dtype, tla.AddressSpace.ub, 256)
    sin_ptr = tla.allocate(angle_elems, sin.ptr.dtype, tla.AddressSpace.ub, 256)
    # Main-head and indexer passes consume the metadata at different times.
    index_cos_ptr, index_sin_ptr = cos_ptr, sin_ptr
    if tla.const_expr(not prefill or index_cos.ptr.dtype != cos.ptr.dtype):
        index_cos_ptr = tla.allocate(angle_elems, index_cos.ptr.dtype, tla.AddressSpace.ub, 256)
        index_sin_ptr = tla.allocate(angle_elems, index_sin.ptr.dtype, tla.AddressSpace.ub, 256)
    mutex_out = tla.mutex('output_ub', id=9)
    mutex_metadata = tla.mutex('metadata_ub', id=10)
    with tla.vector():
        vec_sub = tla.arch.sub_block_idx()
        tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
        cast_bf = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        cast_f32 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
        cast_fp8 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        pack_bf = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        pack_fp8 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32)
        masked_load = tla.params.BlockLoadParams(block_stride=1)
        unpack_bf = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        for p in tla.range_constexpr(0, 14):
            kind, tail = p // 2, p % 2
            tiles_per_row, columns, first_column = sections[kind]
            rows, m_tiles, row_offset = (bm, num_full, 0) if tail == 0 else (tail_m, tail_jobs, num_full * bm)
            tasks = m_tiles * tiles_per_row
            shift = heads_before[kind] * (num_full + tail_jobs) + tail * num_full * tiles_per_row
            if tla.const_expr(tasks > 0):
                vec_block = tla.arch.block_idx()
                vec_blocks = tla.arch.block_num()
                if tla.const_expr(tiling.spread):
                    vec_block = (vec_block + vec_blocks - tla.Int32(shift) % vec_blocks) % vec_blocks
                half = rows // 2
                pad_w = (columns + 63) // 64 * 64
                slab = tla.make_tensor(
                    ubc_ptr, tla.make_layout(tla.make_shape(half, columns), tla.make_stride(columns, 1))
                )
                out = tla.make_tensor(
                    bf_out_ptr, tla.make_layout(tla.make_shape(half, pad_w), tla.make_stride(pad_w, 1))
                )
                fp8 = tla.make_tensor(fp8_ptr, tla.make_layout(tla.make_shape(half, 256), tla.make_stride(256, 1)))
                if tla.const_expr(kind in (1, 2) and fp8_layout.capacity > 0):
                    fp8_kv, kv_scales = fp8_tile_buffers(ubc_ptr, half, 1)
                score_tile = tla.make_tensor(
                    score_ptr, tla.make_layout(tla.make_shape(half, 16), tla.make_stride(16, 1))
                )
                norm_head = columns if kind in (0, 1, 3, 4) else 0
                if tla.const_expr(norm_head != 0):
                    is_indexer = kind in (3, 4)
                    pairs = 16 if is_indexer else 32
                    shape_gamma = tla.make_shape(1, norm_head)
                    gamma_src = (q_gamma, k_gamma, iq_gamma, ik_gamma)[(0, 1, 0, 2, 3)[kind]]
                    gamma_loc = (main_gamma_ptr, main_k_gamma_ptr, main_gamma_ptr, index_gamma_ptr, index_k_gamma_ptr)[
                        kind
                    ]
                    gamma_ub = tla.make_tensor(gamma_loc, tla.make_layout(shape_gamma, tla.make_stride(norm_head, 1)))
                    beta_ub = tla.make_tensor(beta_ptr, tla.make_layout(shape_gamma, tla.make_stride(norm_head, 1)))
                    cos_src, sin_src = (index_cos, index_sin) if is_indexer else (cos, sin)
                    c_ptr, s_ptr = (index_cos_ptr, index_sin_ptr) if is_indexer else (cos_ptr, sin_ptr)
                    angle_layout = tla.make_layout(tla.make_shape(half, angle_pitch), tla.make_stride(angle_pitch, 1))
                    c_ub = tla.make_tensor(c_ptr, angle_layout)
                    s_ub = tla.make_tensor(s_ptr, angle_layout)
                    norm_eps = index_eps if is_indexer else eps
                    gamma_bias = 0.0 if kind == 4 else (index_q_bias if is_indexer else main_bias)
                for task in tla.range(vec_block, tasks, vec_blocks):
                    mt = task // tiles_per_row
                    nt = task % tiles_per_row
                    row0 = row_offset + mt * rows + vec_sub * half
                    tla.cross_core_wait_flag(exchange, tla.pipes.VECTOR)
                    mutex_out.lock(pipe=tla.pipes.VECTOR)
                    if tla.const_expr(norm_head != 0):
                        mutex_metadata.lock(pipe=tla.pipes.MTE2)
                        tla.copy(gamma_ub, gamma_src)
                        if tla.const_expr(kind == 4):
                            tla.copy(beta_ub, ik_beta)
                        for angle_row in tla.range(half):
                            if row0 + angle_row < token_count:
                                angle_position = positions[row0 + angle_row].to(tla.Int32)
                                angle_shape = tla.make_shape(1, pairs)
                                angle_src = tla.make_coord(angle_position, 0)
                                angle_dst = tla.make_coord(angle_row, 0)
                                tla.copy(
                                    tla.get_tile(c_ub, angle_dst, angle_shape),
                                    tla.get_tile(cos_src, angle_src, angle_shape),
                                )
                                tla.copy(
                                    tla.get_tile(s_ub, angle_dst, angle_shape),
                                    tla.get_tile(sin_src, angle_src, angle_shape),
                                )
                        mutex_metadata.unlock(pipe=tla.pipes.MTE2)
                        mutex_metadata.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode='simd'):
                            fmask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                            shape = tla.make_shape(1, 64)
                            ones = tla.full(1.0, dtype=tla.Float32)
                            for norm_row in tla.range(half):
                                norm_squares = tla.full(0.0, dtype=tla.Float32)
                                norm_values = tla.full(0.0, dtype=tla.Float32)
                                for chunk in tla.range_constexpr(0, norm_head // 64):
                                    norm_data = tla.tile_view(slab, shape, tla.make_coord(norm_row, chunk)).load()
                                    norm_val = norm_data.to(tla.BFloat16, cast_bf).to(tla.Float32, cast_f32)
                                    norm_squares = tla.add(norm_squares, tla.mul(norm_val, norm_val))
                                    if tla.const_expr(kind == 4):
                                        norm_values = tla.add(norm_values, norm_val)
                                norm_variance = tla.mul(
                                    tla.full(norm_squares.reduce(tla.ReductionOp.ADD, mask=fmask), dtype=tla.Float32),
                                    1.0 / norm_head,
                                )
                                if tla.const_expr(kind == 4):
                                    norm_mean = tla.mul(
                                        tla.full(
                                            norm_values.reduce(tla.ReductionOp.ADD, mask=fmask), dtype=tla.Float32
                                        ),
                                        1.0 / norm_head,
                                    )
                                    norm_variance = tla.sub(norm_variance, tla.mul(norm_mean, norm_mean))
                                norm_inv = tla.div(ones, tla.sqrt(tla.add(norm_variance, norm_eps)))
                                for chunk in tla.range_constexpr(0, norm_head // 64):
                                    norm_coord = tla.make_coord(norm_row, chunk)
                                    norm_data = tla.tile_view(slab, shape, norm_coord).load()
                                    norm_val = norm_data.to(tla.BFloat16, cast_bf).to(tla.Float32, cast_f32)
                                    norm_gamma_tile = tla.tile_view(gamma_ub, shape, tla.make_coord(0, chunk))
                                    if tla.const_expr(gamma_loc.dtype == tla.BFloat16):
                                        norm_gamma = norm_gamma_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                    else:
                                        norm_gamma = norm_gamma_tile.load()
                                    if tla.const_expr(kind == 4):
                                        norm_val = tla.sub(norm_val, norm_mean)
                                    norm_normalized = tla.mul(
                                        tla.mul(norm_val, norm_inv), tla.add(norm_gamma, gamma_bias)
                                    )
                                    if tla.const_expr(kind == 4):
                                        norm_beta_tile = tla.tile_view(beta_ub, shape, tla.make_coord(0, chunk))
                                        if tla.const_expr(beta_ptr.dtype == tla.BFloat16):
                                            norm_beta = norm_beta_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                        else:
                                            norm_beta = norm_beta_tile.load()
                                        norm_normalized = tla.add(norm_normalized, norm_beta)
                                    tla.tile_view(out, shape, norm_coord).store(
                                        norm_normalized.to(tla.BFloat16, cast_bf), pack_bf
                                    )
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode='simd'):
                            pair_shape = tla.make_shape(1, pairs)
                            fmask, _ = tla.update_mask(pairs, dtype=tla.Float32)
                            bfmask, _ = tla.update_mask(2 * pairs, dtype=tla.BFloat16)
                            for rope_row in tla.range(half):
                                rope_low, rope_high = tla.make_coord(rope_row, 0), tla.make_coord(rope_row, 1)
                                rope_first = tla.tile_view(out, pair_shape, rope_low)
                                rope_second = tla.tile_view(out, pair_shape, rope_high)
                                rope_real = rope_first.load(unpack_bf).to(tla.Float32, cast_f32)
                                rope_imag = rope_second.load(unpack_bf).to(tla.Float32, cast_f32)
                                rope_c_tile = tla.tile_view(c_ub, pair_shape, rope_low)
                                rope_s_tile = tla.tile_view(s_ub, pair_shape, rope_low)
                                if tla.const_expr(c_ptr.dtype == tla.BFloat16):
                                    rope_c = rope_c_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                    rope_s = rope_s_tile.load(unpack_bf).to(tla.Float32, cast_f32)
                                else:
                                    rope_c = rope_c_tile.load(masked_load, mask=fmask)
                                    rope_s = rope_s_tile.load(masked_load, mask=fmask)
                                rope_left = tla.sub(tla.mul(rope_real, rope_c), tla.mul(rope_imag, rope_s))
                                rope_right = tla.add(tla.mul(rope_real, rope_s), tla.mul(rope_imag, rope_c))
                                rope_first.store(rope_left.to(tla.BFloat16, cast_bf), pack_bf, mask=bfmask)
                                rope_second.store(rope_right.to(tla.BFloat16, cast_bf), pack_bf, mask=bfmask)
                        mutex_metadata.unlock(pipe=tla.pipes.VECTOR)
                    if tla.const_expr(kind == 3):
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode='simd'):
                            shape = tla.make_shape(1, 64)
                            for fp8_row in tla.range(half):
                                for chunk in tla.range_constexpr(0, 4):
                                    fp8_coord = tla.make_coord(fp8_row, chunk)
                                    fp8_val = (
                                        tla.tile_view(out, shape, fp8_coord).load(unpack_bf).to(tla.Float32, cast_f32)
                                    )
                                    tla.tile_view(fp8, shape, fp8_coord).store(
                                        fp8_val.to(tla.Float8E4M3FN, cast_fp8), pack_fp8
                                    )
                    if tla.const_expr(kind in (2, 5)):
                        with tla.vec.func(mode='simd'):
                            short_mask, _ = tla.update_mask(16, dtype=tla.Float32)
                            shape = tla.make_shape(1, 64)
                            for raw_row in tla.range(half):
                                for chunk in tla.range_constexpr(0, (columns + 63) // 64):
                                    raw_coord = tla.make_coord(raw_row, chunk)
                                    raw_src = tla.tile_view(slab, shape, raw_coord)
                                    if tla.const_expr(kind == 5 and chunk == 4):
                                        raw_val = raw_src.load(masked_load, mask=short_mask)
                                    else:
                                        raw_val = raw_src.load()
                                    tla.tile_view(out, shape, raw_coord).store(
                                        raw_val.to(tla.BFloat16, cast_bf), pack_bf
                                    )
                    if tla.const_expr(kind == 6):
                        with tla.vec.func(mode='simd'):
                            fmask, _ = tla.update_mask(16, dtype=tla.Float32)
                            shape = tla.make_shape(1, 16)
                            for score_row in tla.range(half):
                                score_coord = tla.make_coord(score_row, 0)
                                score_value = tla.tile_view(slab, shape, score_coord).load(masked_load, mask=fmask)
                                score_bf = score_value.to(tla.BFloat16, cast_bf).to(tla.Float32, cast_f32)
                                tla.tile_view(score_tile, shape, score_coord).store(
                                    tla.mul(score_bf, score_scale), mask=fmask
                                )
                    if tla.const_expr(kind in (1, 2) and fp8_layout.capacity > 0):
                        tla.pipe_barrier(tla.pipes.ALL)
                        quantize_fp8_rows(out, fp8_kv, kv_scales, half, 0, 0)
                    mutex_out.unlock(pipe=tla.pipes.VECTOR)
                    mutex_out.lock(pipe=tla.pipes.MTE3)
                    for store_row in tla.range(half):
                        token = row0 + store_row
                        if token < token_count:
                            row192 = tla.make_shape(1, 192)
                            row256 = tla.make_shape(1, 256)
                            if tla.const_expr(kind == 0):
                                tla.copy(
                                    tla.get_tile(q_out, tla.make_coord(token, nt * 192), row192),
                                    tla.get_tile(out, tla.make_coord(store_row, 0), row192),
                                )
                            elif tla.const_expr(kind in (1, 2)):
                                if tla.const_expr(store_bf16):
                                    slot = token if tla.const_expr(model_outputs) else slots[token]
                                    if slot >= 0:
                                        if tla.const_expr(kind == 1):
                                            destination = cache_row(k_cache, slot, k_layout)
                                        else:
                                            destination = cache_row(v_cache, slot, v_layout)
                                        tla.copy(destination, tla.get_tile(out, tla.make_coord(store_row, 0), row192))
                                if tla.const_expr(fp8_layout.capacity > 0):
                                    fp8_slot = slots[token].to(tla.Int64)
                                    valid = fp8_slot >= tla.Int64(0)
                                    kv_capacity = tla.Int64(fp8_layout.capacity)
                                    if valid and fp8_slot < kv_capacity:
                                        if tla.const_expr(kind == 1):
                                            store_fp8_row(
                                                fp8_k,
                                                k_scale,
                                                fp8_slot,
                                                fp8_kv,
                                                kv_scales,
                                                store_row,
                                                0,
                                                0,
                                                fp8_layout.page_size,
                                                fp8_layout.k_stride,
                                                fp8_layout.ks_stride,
                                            )
                                        else:
                                            store_fp8_row(
                                                fp8_v,
                                                v_scale,
                                                fp8_slot,
                                                fp8_kv,
                                                kv_scales,
                                                store_row,
                                                0,
                                                0,
                                                fp8_layout.page_size,
                                                fp8_layout.v_stride,
                                                fp8_layout.vs_stride,
                                            )
                            elif tla.const_expr(kind == 3):
                                tla.copy(
                                    tla.get_tile(iq_out, tla.make_coord(token, nt * 256), row256),
                                    tla.get_tile(fp8, tla.make_coord(store_row, 0), row256),
                                )
                            elif tla.const_expr(kind == 4):
                                tla.copy(
                                    tla.get_tile(kz, tla.make_coord(token, 0), row256),
                                    tla.get_tile(out, tla.make_coord(store_row, 0), row256),
                                )
                            elif tla.const_expr(kind == 5):
                                z_coord = (
                                    tla.make_coord(token + token_count, 0)
                                    if tla.const_expr(model_outputs and not merged)
                                    else tla.make_coord(token, 256)
                                )
                                tla.copy(
                                    tla.get_tile(kz, z_coord, row256),
                                    tla.get_tile(out, tla.make_coord(store_row, 0), row256),
                                )
                                row16 = tla.make_shape(1, 16)
                                tla.copy(
                                    tla.get_tile(gate_out, tla.make_coord(token, 0), row16),
                                    tla.get_tile(out, tla.make_coord(store_row, 256), row16),
                                )
                            else:
                                row4 = tla.make_shape(1, 4)
                                tla.copy(
                                    tla.get_tile(scores_out, tla.make_coord(token, 0), row4),
                                    tla.get_tile(score_tile, tla.make_coord(store_row, 0), row4),
                                )
                    mutex_out.unlock(pipe=tla.pipes.MTE3)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.cross_core_set_flag(exchange, tla.pipes.VECTOR)
        if tla.const_expr(merged):
            tla.pipe_barrier(tla.pipes.ALL)
            tla.sync_all()
            update_requests(
                kz,
                summary_slots,
                query_start,
                seq_lens,
                ring_base,
                summary,
                ring,
                capacity,
                summary_regions,
                tiling.unroll_ring,
                True,
            )


@tla.jit
def update_requests(
    kz,
    slots,
    query_start,
    seq_lens,
    ring_base,
    summary,
    ring,
    capacity: tla.Constexpr[int],
    regions: tla.Constexpr[int],
    unroll_ring: tla.Constexpr[bool],
    mixed: tla.Constexpr[bool],
):
    bf16 = tla.BFloat16
    fp8_type = tla.Float8E4M3FN
    row512 = tla.make_shape(1, 512)
    row256 = tla.make_shape(1, 256)
    row64 = tla.make_shape(1, 64)
    ring_row_layout = tla.make_layout(row512, tla.make_stride(512, 1))
    summary_row_layout = tla.make_layout(row256, tla.make_stride(256, 1))
    stage = tla.make_tensor(
        tla.allocate(512, bf16, tla.AddressSpace.ub, 256), tla.make_layout(row512, tla.make_stride(512, 1))
    )
    window = tla.make_tensor(
        tla.allocate(4096, bf16, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(8, 512), tla.make_stride(512, 1)),
    )
    reduced = tla.make_tensor(
        tla.allocate(256, fp8_type, tla.AddressSpace.ub, 256), tla.make_layout(row256, tla.make_stride(256, 1))
    )
    write_row = tla.mutex('ring_row', id=11)
    replay_buf = tla.mutex('replay', id=12)
    result_buf = tla.mutex('summary_out', id=13)
    unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32)
    widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
    narrow = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT
    )
    pid = tla.arch.block_idx()
    blocks = tla.arch.block_num()
    if tla.const_expr(mixed):
        pid = pid * 2 + tla.arch.sub_block_idx()
        blocks = blocks * 2
    for request in tla.range(pid, seq_lens.origin_shape[0], blocks):
        start = query_start[request].to(tla.Int32)
        end = query_start[request + 1].to(tla.Int32)
        if start < end:
            base = ring_base[start].to(tla.Int64)
            if base >= tla.Int64(0):
                seq = seq_lens[request].to(tla.Int32)
                for token in tla.range(start, end):
                    slot = slots[token].to(tla.Int64)
                    if slot >= tla.Int64(0):
                        position = seq - end + token
                        row = (base + (position % capacity).to(tla.Int64)).to(tla.Int64)
                        write_row.lock(pipe=tla.pipes.MTE2)
                        tla.copy(stage, tla.get_tile(kz, tla.make_coord(token, 0), row512))
                        write_row.unlock(pipe=tla.pipes.MTE2)
                        write_row.lock(pipe=tla.pipes.MTE3)
                        ring_dst = tla.make_tensor(ring.ptr + row * tla.Int64(512), ring_row_layout)
                        tla.copy(ring_dst, stage)
                        write_row.unlock(pipe=tla.pipes.MTE3)
                        page = slot // tla.Int64(regions * 8)
                        if position % 8 == 7:
                            if page < tla.Int64(summary.origin_shape[0]):
                                # The closing row must be globally visible before replay reads it.
                                tla.pipe_barrier(tla.pipes.ALL)
                                replay_buf.lock(pipe=tla.pipes.MTE2)
                                for replay_index in tla.range(8):
                                    replay_source = base + ((position - 7 + replay_index) % capacity).to(tla.Int64)
                                    ring_src = tla.make_tensor(
                                        ring.ptr + replay_source * tla.Int64(512), ring_row_layout
                                    )
                                    tla.copy(tla.get_tile(window, tla.make_coord(replay_index, 0), row512), ring_src)
                                replay_buf.unlock(pipe=tla.pipes.MTE2)
                                replay_buf.lock(pipe=tla.pipes.VECTOR)
                                result_buf.lock(pipe=tla.pipes.VECTOR)
                                with tla.vec.func(mode='simd'):
                                    fmask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                    lane_max = tla.full(float('-inf'), dtype=tla.Float32)
                                    for max_index in tla.range(8):
                                        for max_chunk in tla.range_constexpr(0, 4):
                                            max_zz = (
                                                tla.tile_view(window, row64, tla.make_coord(max_index, max_chunk + 4))
                                                .load(unpack)
                                                .to(tla.Float32, widen)
                                            )
                                            lane_max = tla.max(lane_max, max_zz)
                                    maximum = tla.full(
                                        lane_max.reduce(tla.ReductionOp.MAX, mask=fmask), dtype=tla.Float32
                                    )
                                    for chunk in tla.range_constexpr(0, 4):
                                        numerator = tla.full(0.0, dtype=tla.Float32)
                                        denominator = tla.full(0.0, dtype=tla.Float32)
                                        for weight_index in tla.range(8):
                                            weight_kk = (
                                                tla.tile_view(window, row64, tla.make_coord(weight_index, chunk))
                                                .load(unpack)
                                                .to(tla.Float32, widen)
                                            )
                                            weight_zz = (
                                                tla.tile_view(window, row64, tla.make_coord(weight_index, chunk + 4))
                                                .load(unpack)
                                                .to(tla.Float32, widen)
                                            )
                                            weight_weight = tla.exp(tla.sub(weight_zz, maximum))
                                            numerator = tla.add(numerator, tla.mul(weight_weight, weight_kk))
                                            denominator = tla.add(denominator, weight_weight)
                                        average = tla.div(numerator, tla.max(denominator, 1e-20))
                                        bf = average.to(bf16, narrow).to(tla.Float32, widen)
                                        output = tla.tile_view(reduced, row64, tla.make_coord(0, chunk))
                                        output.store(bf.to(fp8_type, narrow), pack)
                                result_buf.unlock(pipe=tla.pipes.VECTOR)
                                replay_buf.unlock(pipe=tla.pipes.VECTOR)
                                result_buf.lock(pipe=tla.pipes.MTE3)
                                region = slot % tla.Int64(regions * 8) // tla.Int64(8)
                                summary_offset = page * tla.Int64(summary.stride[0]) + region * tla.Int64(256)
                                summary_dst = tla.make_tensor(summary.ptr + summary_offset, summary_row_layout)
                                tla.copy(summary_dst, reduced)
                                result_buf.unlock(pipe=tla.pipes.MTE3)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def sparse_tailring(
    kz: tla.Tensor,
    slots: tla.Tensor,
    query_start: tla.Tensor,
    seq_lens: tla.Tensor,
    ring_base: tla.Tensor,
    summary: tla.Tensor,
    ring: tla.Tensor,
    capacity: tla.Constexpr[int],
    regions: tla.Constexpr[int],
    unroll_ring: tla.Constexpr[bool],
):
    with tla.vector():
        update_requests(
            kz, slots, query_start, seq_lens, ring_base, summary, ring, capacity, regions, unroll_ring, False
        )


_ARTIFACTS = {}


def _layout(cache):
    if cache.ndim != 4 or cache.shape[2:] != (1, 192) or cache.stride(-1) != 1:
        raise ValueError('KV cache requires BSND [B,BS,1,192] with a contiguous head')
    block, row = cache.stride()[:2]
    if row < 192 or block < (cache.shape[1] - 1) * row + 192 or block % 16 or row % 16 or cache.data_ptr() % 32:
        raise ValueError('KV cache pages and rows must be disjoint and aligned to 32 bytes')
    return CacheLayout(cache.shape[1], block, row)


def _bind(tensor, dtype, shape, stride):
    pointer = tla.make_ptr(dtype, tensor.data_ptr(), tla.AddressSpace.gm)
    layout = tla.make_layout(tla.make_shape(*shape), tla.make_stride(*stride), layoutTag=tla.arch.RowMajor)
    return tla.make_tensor(pointer, layout)


@lru_cache(maxsize=16)
def _core_counts(device_index):
    import torch

    props = torch.npu.get_device_properties(device_index)
    return int(props.cube_core_num), int(props.vector_core_num)


_FRACTAL_NZ = 29


def pack_weight_nz(weight):
    """Pack a fixed BF16 [N,K] weight once, on the weight's NPU."""
    import torch
    import torch_npu

    if weight.ndim != 2 or weight.device.type != "npu" or weight.dtype != torch.bfloat16 or weight.shape[1] % 16:
        raise ValueError("WeightNZ requires a BF16 [N,K] weight on NPU with K divisible by 16")
    return torch_npu.npu_format_cast(weight.detach(), _FRACTAL_NZ)


def _weight_is_nz(weight, width, x):
    import torch
    import torch_npu

    if torch_npu.get_npu_format(weight) not in (_FRACTAL_NZ, "FRACTAL_NZ"):
        return False
    if (
        tuple(weight.shape) != (width, x.shape[1])
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or not weight.is_contiguous()
        or weight.storage_offset() != 0
        or weight._base is not None
        or weight.data_ptr() % 32
    ):
        raise ValueError("WeightNZ requires an aligned BF16 FRACTAL_NZ allocation root on x.device")
    return True


def prepare(
    x,
    weight,
    score_weight,
    q_gamma,
    k_gamma,
    iq_gamma,
    ik_gamma,
    ik_beta,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start,
    seq_lens,
    ring_base,
    k_cache,
    v_cache,
    summary,
    ring,
    ring_capacity,
    eps,
    index_eps,
    score_scale,
    *,
    tiling=None,
    merged=True,
    model_outputs=False,
    main_bias=1.0,
    index_q_bias=1.0,
    summary_slots=None,
    fp8_buffers=None,
    store_bf16=True,
):
    """Compile a layout and bind this call's tensors, keeping ownership with the caller."""
    import torch

    tiling = tiling or PrologueTiling()
    tokens = x.shape[0]
    weight_nz = _weight_is_nz(weight, 5008, x)
    score_nz = _weight_is_nz(score_weight, 4, x)
    k_geometry = v_geometry = CacheLayout(1, 192, 192)
    if store_bf16:
        k_geometry, v_geometry = _layout(k_cache), _layout(v_cache)
    if model_outputs and not merged:
        regions = 0
        query_start = seq_lens = ring_base = summary = ring = summary_slots = positions
    else:
        regions = summary.shape[1]
        if summary.shape[2] != 256 or summary.stride()[1:] != (256, 1):
            raise ValueError('summary requires a contiguous [regions,256] byte view in each page')
        if not model_outputs and not k_geometry.block_size == v_geometry.block_size == regions * 8:
            raise ValueError('KV and summary caches must describe the same page size')
        if summary_slots is None:
            summary_slots = slots
    if model_outputs and fp8_buffers is None:
        slots = positions
    if tuple(cos.shape[1:]) != (32,) or tuple(index_cos.shape[1:]) != (16,):
        raise ValueError('main and indexer rotary tables require 32 and 16 pairs')
    padded_x = x if model_outputs or tokens % 16 == 0 else torch.nn.functional.pad(x, (0, 0, 0, -tokens % 16))
    padded_scores = (
        score_weight if tiling.score_in_l1 or score_nz else torch.nn.functional.pad(score_weight, (0, 0, 0, 12))
    )
    query = x.new_empty((tokens, 3072))
    gate = x.new_empty((tokens, 16))
    iq = torch.empty((tokens, 1024), dtype=torch.float8_e4m3fn, device=x.device)
    scores = torch.empty((tokens, 4), dtype=torch.float32, device=x.device)
    kz = x.new_empty((2 * tokens, 256) if model_outputs and not merged else (tokens, 512))
    fp8_tensors, fp8_views, fp8_layout = bind_fp8_buffers(fp8_buffers, positions)
    parameters = (
        k_geometry,
        v_geometry,
        int(ring_capacity),
        regions,
        float(eps),
        float(index_eps),
        float(score_scale),
        tiling,
        merged,
        weight_nz,
        score_nz,
        model_outputs,
        float(main_bias),
        float(index_q_bias),
        fp8_layout,
        store_bf16,
    )
    iq_heads = iq.view(tokens, 1, 4, 256)
    head_weights = scores.view(tokens, 1, 4)
    if model_outputs:
        if merged:
            index_k = kz[:, :256].view(tokens, 1, 256)
            index_z = kz[:, 256:].view(tokens, 1, 256)
        else:
            index_k, index_z = kz.view(2, tokens, 1, 256).unbind(0)
        key, value = (k_cache.view(tokens, 192), v_cache.view(tokens, 192)) if store_bf16 else (None, None)
        output = (query.view(tokens, 16, 192), key, value, iq_heads, index_k, index_z, head_weights, gate)
    else:
        output = (query, gate, iq_heads, head_weights, k_cache, v_cache, summary, ring)
    tensors = (
        padded_x,
        weight,
        padded_scores,
        q_gamma.view(1, 192),
        k_gamma.view(1, 192),
        iq_gamma.view(1, 256),
        ik_gamma.view(1, 256),
        ik_beta.view(1, 256),
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start,
        seq_lens,
        ring_base,
        query,
        gate,
        iq,
        scores,
        k_cache,
        v_cache,
        kz,
        summary,
        ring,
        summary_slots,
    )
    views = []
    for index, tensor in enumerate(tensors):
        if index in (8, 9, 10, 11):
            dtype = tla.BFloat16 if tensor.dtype == torch.bfloat16 else tla.Float32
            view = _bind(tensor, dtype, tensor.shape, tensor.stride())
        elif (index == 1 and weight_nz) or (index == 2 and score_nz):
            # The Cube code interprets the native NZ allocation using its nZ pitch.
            view = _bind(tensor, tla.BFloat16, (1, 16), (16, 1))
        elif index == 19:
            view = _bind(tensor, tla.Float8E4M3FN, tensor.shape, tensor.stride())
        elif index in (21, 22):
            view = _bind(tensor, tla.BFloat16, (1, 192), (192, 1))
        elif index == 24 and (merged or not model_outputs):
            view = _bind(tensor, tla.Float8E4M3FN, (tensor.shape[0], regions * 256), (tensor.stride(0), 1))
        else:
            tag = tla.arch.ColumnMajor if index in (1, 2) else tla.arch.RowMajor
            view = from_dlpack(tensor, layout_tag=tag)
        views.append(view)
    tensors += fp8_tensors
    views.extend(fp8_views)
    signature = (x.device.index, parameters, tuple((tuple(t.shape), t.stride(), t.dtype) for t in tensors))
    artifacts = _ARTIFACTS.get(signature)
    if artifacts is None:
        proj = tla.compile(sparse_projection, *views, *parameters, options='--npu-arch 3510')
        tail = None
        if not merged and not model_outputs:
            tail = tla.compile(
                sparse_tailring,
                views[23],
                views[26],
                *views[14:17],
                *views[24:26],
                int(ring_capacity),
                regions,
                tiling.unroll_ring,
                options='--npu-arch 3510',
            )
        artifacts = _ARTIFACTS[signature] = (proj, tail)
    return artifacts, views, tensors, output


def run(
    x,
    weight,
    score_weight,
    q_gamma,
    k_gamma,
    iq_gamma,
    ik_gamma,
    ik_beta,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start,
    seq_lens,
    ring_base,
    k_cache,
    v_cache,
    summary,
    ring,
    ring_capacity,
    eps,
    index_eps,
    score_scale,
    *,
    tiling=None,
    merged=True,
):
    import torch

    if x.shape[0] == 0:
        return (
            x.new_empty((0, 3072)),
            x.new_empty((0, 16)),
            torch.empty((0, 1, 4, 256), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0, 1, 4), device=x.device, dtype=torch.float32),
            k_cache,
            v_cache,
            summary,
            ring,
        )
    (project, tail), views, keepalive, output = prepare(
        x,
        weight,
        score_weight,
        q_gamma,
        k_gamma,
        iq_gamma,
        ik_gamma,
        ik_beta,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start,
        seq_lens,
        ring_base,
        k_cache,
        v_cache,
        summary,
        ring,
        ring_capacity,
        eps,
        index_eps,
        score_scale,
        tiling=tiling,
        merged=merged,
    )
    cube_cores, vector_cores = _core_counts(x.device.index)
    stream = torch.npu.current_stream(x.device)
    project(*views, block_num=cube_cores, stream=stream.npu_stream)
    if tail is not None:
        tail(
            views[23],
            views[26],
            *views[14:17],
            *views[24:26],
            block_num=min(vector_cores, max(1, seq_lens.numel())),
            stream=stream.npu_stream,
        )
    for index in (0, 1, 2, 8, 9, 10, 11, 19, 21, 22, 23, 24):
        keepalive[index].record_stream(stream)
    return output


def project_for_step5(
    x,
    weight,
    score_weight,
    q_gamma,
    k_gamma,
    iq_gamma,
    ik_gamma,
    ik_beta,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    eps,
    index_eps,
    main_bias,
    index_q_bias,
):
    """Projection-only launch for the vLLM DSA consumer. All outputs use token order."""
    import torch

    tokens = x.shape[0]
    if tokens == 0:
        bf = x.new_empty
        return (
            bf((0, 16, 192)),
            bf((0, 192)),
            bf((0, 192)),
            bf((0, 1, 4, 256), dtype=torch.float8_e4m3fn),
            bf((0, 1, 256)),
            bf((0, 1, 256)),
            bf((0, 1, 4), dtype=torch.float32),
            bf((0, 16)),
        )
    key = x.new_empty((1, tokens, 1, 192))
    value = torch.empty_like(key)
    (kernel, _), views, tensors, output = prepare(
        x,
        weight,
        score_weight,
        q_gamma,
        k_gamma,
        iq_gamma,
        ik_gamma,
        ik_beta,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        None,
        None,
        None,
        None,
        key,
        value,
        None,
        None,
        0,
        eps,
        index_eps,
        4**-0.5,
        merged=False,
        model_outputs=True,
        main_bias=main_bias,
        index_q_bias=index_q_bias,
    )
    stream = torch.npu.current_stream(x.device)
    kernel(*views, block_num=_core_counts(x.device.index)[0], stream=stream.npu_stream)
    for tensor in tensors:
        tensor.record_stream(stream)
    return output
