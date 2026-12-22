"""Single-kernel score, select and exact repair for the validated 4K windows."""

# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin
from threading import local

import torch
import catlass.tla as tla

from .kernels import (
    _BAND,
    _BAND_MAX,
    _artifact,
    _li_band_scan,
    _li_collect,
    _li_find_inclusive_bin,
    _li_hist_row,
    _li_hist_row_inclusive,
    _li_radix_byte,
    _li_refine_medium_row,
    _li_scan,
    _li_thr_from_bytes,
    _row_metadata,
    li_emit_medium,
    li_exact_medium_range,
    li_fma,
    li_native_window,
    li_tight_medium,
)


@tla.jit
def _li_mixed_score(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    tile_work: tla.Tensor,  # i32 [ntiles] original tile ids that need scoring
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    arena,
    shared: tla.Constexpr[bool],
) -> None:
    dtype = q.ptr.dtype
    tile_m = tile_rows * n_head
    half_m = tile_m // 2
    rows_per_aiv = tile_rows // 2
    kblock = 128

    l1_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    if tla.const_expr(shared):
        raw_ub = (tla.recast_ptr(arena, dtype=tla.Float32), tla.recast_ptr(arena + 16384, dtype=tla.Float32))
        score_ub = (tla.recast_ptr(arena + 32768, dtype=tla.Float32), tla.recast_ptr(arena + 33280, dtype=tla.Float32))
        w_ub = tla.recast_ptr(arena + 33792, dtype=tla.Float32)
        w_input = tla.recast_ptr(arena + 34048, dtype=w.ptr.dtype)
        mm_ub = tla.recast_ptr(arena + 34304, dtype=tla.Float32)
    else:
        raw_ub = (
            tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
            tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
        )
        score_ub = (
            tla.allocate(rows_per_aiv * kblock, tla.Float32, tla.AddressSpace.ub, 256),
            tla.allocate(rows_per_aiv * kblock, tla.Float32, tla.AddressSpace.ub, 256),
        )
        w_ub = tla.allocate(tile_m, tla.Float32, tla.AddressSpace.ub, 256)
        if tla.const_expr(w.ptr.dtype == tla.Float32):
            w_input = w_ub
        else:
            w_input = tla.allocate(tile_m, w.ptr.dtype, tla.AddressSpace.ub, 256)
        mm_ub = tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 256)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))
    if tla.const_expr(shared):
        ub_min = tla.make_tensor(
            tla.recast_ptr(arena + 51840, dtype=tla.Float32),
            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
        )
        ub_max = tla.make_tensor(
            tla.recast_ptr(arena + 51904, dtype=tla.Float32),
            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
        )

    m_l1q = tla.mutex(resource="li_l1q", id=0)
    m_l1k = (
        tla.mutex(resource="li_l1k0", id=1),
        tla.mutex(resource="li_l1k1", id=2),
    )
    m_l0q = tla.mutex(resource="li_l0q", id=3)
    m_l0k = (
        tla.mutex(resource="li_l0k0", id=4),
        tla.mutex(resource="li_l0k1", id=5),
    )
    m_l0c = (
        tla.mutex(resource="li_l0c0", id=6),
        tla.mutex(resource="li_l0c1", id=10),
    )
    m_w = tla.mutex(resource="li_w", id=7)
    m_score = (
        tla.mutex(resource="li_score0", id=8),
        tla.mutex(resource="li_score1", id=9),
    )

    ready = (
        tla.cross_flag("li_ready_0", mode=4),
        tla.cross_flag("li_ready_1", mode=4),
    )
    free = (
        tla.cross_flag("li_free_0", mode=4),
        tla.cross_flag("li_free_1", mode=4),
    )

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock),
        tla.make_stride(kblock, 1),
        layoutTag=tla.arch.RowMajor,
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        for wid in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_work[wid]
            vis = tile_vis[task]
            koff = tile_koff[task]
            gm_q = tla.make_tensor(
                q.ptr + task * tile_m * head_dim,
                tla.make_layout(
                    tla.make_shape(tile_m, head_dim),
                    tla.make_stride(head_dim, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_q_t, gm_q)
            m_l1q.unlock(pipe=tla.pipes.MTE2)
            l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE1)
            m_l0q.lock(pipe=tla.pipes.MTE1)
            tla.copy(l0_q_t, l1_q_t)
            m_l0q.unlock(pipe=tla.pipes.MTE1)
            m_l1q.unlock(pipe=tla.pipes.MTE1)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    gm_k = tla.make_tensor(
                        k.ptr + (koff + kb * kblock) * head_dim,
                        tla.make_layout(
                            tla.make_shape(head_dim, kblock),
                            tla.make_stride(1, head_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_k_t, gm_k)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE2)

                    l0_k_t = tla.make_tensor_like(l0_k[slot], l1_k_t, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                    m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_k_t, l1_k_t)
                    m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE1)

                    m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                    m_l0q.lock(pipe=tla.pipes.CUBE)
                    m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                    tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=True)
                    m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                    m_l0q.unlock(pipe=tla.pipes.CUBE)
                    m_l0c[slot].unlock(pipe=tla.pipes.CUBE)

                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=1)
                    raw_t = tla.make_tensor(raw_ub[slot], raw_layout)
                    m_l0c[slot].lock(pipe=tla.pipes.FIX)
                    tla.copy(
                        raw_t,
                        c_t[slot],
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                    )
                    m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        for wid in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_work[wid]
            vis = tile_vis[task]
            gm_w = tla.make_tensor(
                w.ptr + task * tile_m,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            w_t = tla.make_tensor(
                w_input,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                ),
            )
            m_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_t, gm_w)
            m_w.unlock(pipe=tla.pipes.MTE2)
            w_2d = tla.make_tensor(
                w_ub,
                tla.make_layout(
                    tla.make_shape(tile_rows, n_head),
                    tla.make_stride(n_head, 1),
                ),
            )
            with tla.vec.func(mode="simd"):
                pinf = tla.full(float("inf"), tla.Float32)
                ninf = tla.full(float("-inf"), tla.Float32)
                for rm in tla.range_constexpr(0, rows_per_aiv, 1):
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2)).store(pinf)
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2 + 1)).store(ninf)
            tla.pipe_barrier(tla.pipes.ALL)
            m_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(w.ptr.dtype != tla.Float32):
                cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    lane_w = tla.arch.thread_idx()[0]
                    for weight_pos in tla.range(lane_w, tile_m, 256):
                        cooked[weight_pos] = w_t[weight_pos].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                    raw_view = tla.make_tensor(
                        raw_ub[slot],
                        tla.make_layout(
                            tla.make_shape(half_m, kblock),
                            tla.make_stride(kblock, 1),
                            origin_shape=tla.make_shape(half_m, kblock),
                        ),
                    )
                    score_view = tla.make_tensor(
                        score_ub[slot],
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(kblock, 1),
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        half_h = n_head // 2
                        for r in tla.range_constexpr(0, rows_per_aiv, 1):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                            accb0 = tla.full(0.0, tla.Float32)
                            accb1 = tla.full(0.0, tla.Float32)
                            # two runtime head loops keep the epilogue body small.
                            for head in tla.range(0, half_h, 1):
                                w_reg = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0 = tla.tile_view(
                                    raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head, 0)
                                )
                                qk0 = tla.max(h0.load(), zero_f, mask=mask64)
                                acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                h1 = tla.tile_view(
                                    raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head, 1)
                                )
                                qk1 = tla.max(h1.load(), zero_f, mask=mask64)
                                acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                            for head2 in tla.range(half_h, n_head, 1):
                                w_regb = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0b = tla.tile_view(
                                    raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head2, 0)
                                )
                                qk0b = tla.max(h0b.load(), zero_f, mask=mask64)
                                accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                h1b = tla.tile_view(
                                    raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head2, 1)
                                )
                                qk1b = tla.max(h1b.load(), zero_f, mask=mask64)
                                accb1 = tla.add(accb1, tla.mul(qk1b, w_regb, mask=mask64), mask=mask64)
                            acc0 = tla.add(acc0, accb0, mask=mask64)
                            acc1 = tla.add(acc1, accb1, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 0),
                            ).store(acc0, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 1),
                            ).store(acc1, mask=mask64)
                            bmin = tla.min(acc0, acc1, mask=mask64)
                            bmax = tla.max(acc0, acc1, mask=mask64)
                            pmax = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).load()
                            pmin = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).load()
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).store(
                                tla.min(bmin, pmin, mask=mask64)
                            )
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).store(
                                tla.max(bmax, pmax, mask=mask64)
                            )
                    m_score[slot].unlock(pipe=tla.pipes.VECTOR)
                    tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                    gm_score = tla.make_tensor(
                        scores.ptr
                        + (task * tile_rows + sub_id * rows_per_aiv).to(tla.Int64) * tla.Int64(max_k_pad)
                        + kb * kblock,
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(max_k_pad, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.MTE3)
                    tla.copy(gm_score, score_view)
                    m_score[slot].unlock(pipe=tla.pipes.MTE3)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mred, _ = tla.update_mask(64, tla.Float32)
                for rm3 in tla.range_constexpr(0, rows_per_aiv, 1):
                    mnv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).load()
                    mxv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).load()
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).store(
                        tla.full(mnv.reduce(tla.ReductionOp.MIN, mask=mred), tla.Float32)
                    )
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).store(
                        tla.full(mxv.reduce(tla.ReductionOp.MAX, mask=mred), tla.Float32)
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            tile_slot = (wid // tla.arch.block_num()) * rows_per_aiv
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        mn_val = mm_t[rm2 * 128]
                        mx_val = mm_t[rm2 * 128 + 64]
                        if tla.const_expr(shared):
                            ub_min[tile_slot + rm2] = mn_val
                            ub_max[tile_slot + rm2] = mx_val
                        else:
                            row_range[rr2, 0] = mn_val
                            row_range[rr2, 1] = mx_val
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_topk(
    scores: tla.Tensor,  # fp32 [rows, max_k_pad]
    row_vis: tla.Tensor,  # i32 [rows]
    row_range: tla.Tensor,  # fp32 [rows, 2] = (min, max) over visible keys
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # fp32 [rows, topk]
    thr: tla.Tensor,  # fp32 [rows] resolved k-th value (NaN = no band pass)
    dirty: tla.Tensor,  # i32 [rows] 1 = li_exact changed a boundary decision
    work_ids: tla.Tensor,
    work_n: tla.Tensor,
    max_k_pad: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    range_pad: tla.Constexpr[float],
    check_dirty: tla.Constexpr[int],
    arena,
    shared: tla.Constexpr[bool],
) -> None:
    """Exact per-row TopK (topk largest visible scores, ties by ascending index).

    1 linear-bin histogram read -> 1 candidate collect read -> in-UB 4-level key
    radix for the exact k-th value -> SIMT compaction. O(vis) vector work with no
    per-element scalar scan; the only scalar work is O(candidates).
    """
    SEG = 4096
    MB = max(4096, topk)
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32

    if tla.const_expr(shared):
        seg_ub = tla.recast_ptr(arena + 0, dtype=f32)
    else:
        seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        hist16 = tla.recast_ptr(arena + 8192, dtype=tla.Int16)
    else:
        hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        hist32 = tla.recast_ptr(arena + 8320, dtype=i32)
    else:
        hist32 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        sh = tla.recast_ptr(arena + 8576, dtype=i32)
    else:
        sh = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        sh2 = tla.recast_ptr(arena + 8832, dtype=i32)
    else:
        sh2 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        cand_v = tla.recast_ptr(arena + 9088, dtype=f32)
    else:
        cand_v = tla.allocate(MB, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        cand_i = tla.recast_ptr(arena + 13184, dtype=i32)
    else:
        cand_i = tla.allocate(MB, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        stage_v = tla.recast_ptr(arena + 17280, dtype=f32)
    else:
        stage_v = tla.allocate(topk + 64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        stage_i = tla.recast_ptr(arena + 19392, dtype=i32)
    else:
        stage_i = tla.allocate(topk + 64, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        cnt = tla.recast_ptr(arena + 21504, dtype=i32)
    else:
        cnt = tla.allocate(1024, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        kf = tla.recast_ptr(arena + 22592, dtype=f32)
    else:
        kf = tla.allocate(64, f32, tla.AddressSpace.ub, 256)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh_t = tla.make_tensor(sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh2_t = tla.make_tensor(sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cand_v_t = tla.make_tensor(cand_v, tla.make_layout(tla.make_shape(MB), tla.make_stride(1)))
    cand_i_t = tla.make_tensor(cand_i, tla.make_layout(tla.make_shape(MB), tla.make_stride(1)))
    stage_v_t = tla.make_tensor(stage_v, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    stage_i_t = tla.make_tensor(stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    kf_t = tla.make_tensor(kf, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    thr_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    dirty_t = tla.make_tensor(dirty.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    if tla.const_expr(shared):
        ub_thr = tla.make_tensor(
            tla.recast_ptr(arena + 51712, dtype=f32), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        )
        ub_dirty = tla.make_tensor(arena + 51776, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ub_min = tla.make_tensor(
            tla.recast_ptr(arena + 51840, dtype=f32), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        )
        ub_max = tla.make_tensor(
            tla.recast_ptr(arena + 51904, dtype=f32), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        )
        ub_work_it = tla.make_tensor(arena + 51968, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ub_work_ids = tla.make_tensor(arena + 52032, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ub_work_n = tla.make_tensor(arena + 52096, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))

    with tla.vector():
        block = 2 * tla.arch.block_idx() + tla.arch.sub_block_idx() if shared else tla.arch.block_idx()
        nwork_local = tla.Int32(0)
        if tla.const_expr(shared):
            nwork_local = ub_work_n[0]
        else:
            nwork_local = work_n[block, 0]
        for work in tla.range(0, nwork_local, 1):
            r = tla.Int32(0)
            if tla.const_expr(shared):
                r = ub_work_ids[work]
            else:
                r = work_ids[block, work]
            dt = tla.Int32(1)
            if tla.const_expr(check_dirty == 1):
                if tla.const_expr(shared):
                    dt = ub_dirty[work]
                else:
                    dt = dirty_t[r]
            if dt != 0:
                vis = row_vis[r]
                lo_v = tla.Float32(0.0)
                hi_v = tla.Float32(0.0)
                if tla.const_expr(shared):
                    wit = ub_work_it[work]
                    lo_v = ub_min[wit] - range_pad
                    hi_v = ub_max[wit] + range_pad
                else:
                    lo_v = row_range[r, 0] - range_pad
                    hi_v = row_range[r, 1] + range_pad
                row_t = tla.make_tensor(
                    scores.ptr + r.to(tla.Int64) * tla.Int64(max_k_pad),
                    tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
                )
                with tla.vec.func(mode="simd"):
                    pad_i = tla.full(-1, tla.Int32)
                    pad_f = tla.full(float("-inf"), tla.Float32)
                    for p in tla.range_constexpr(0, (topk + 63) // 64, 1):
                        tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(pad_i)
                        tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(pad_f)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tz = tla.arch.thread_idx()[0]
                    if tz == 0:
                        if tla.const_expr(shared):
                            ub_thr[work] = tla.Float32(float("nan"))
                        else:
                            thr_t[r] = tla.Float32(float("nan"))
                tla.pipe_barrier(tla.pipes.ALL)

                span = hi_v - lo_v
                if vis <= topk:
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tg = tla.arch.thread_idx()[0]
                        for j in tla.range(tg, vis, SIMT):
                            stage_i_t[j] = j
                            stage_v_t[j] = row_t[j]
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    if span <= 0.0:
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            tv = tla.arch.thread_idx()[0]
                            if tv == 0:
                                if tla.const_expr(shared):
                                    ub_thr[work] = lo_v
                                else:
                                    thr_t[r] = lo_v
                            for jc in tla.range(tv, topk, SIMT):
                                stage_i_t[jc] = jc
                                stage_v_t[jc] = lo_v
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        sc_a = 255.0 / span
                        d_v = span / 255.0
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            ti0 = tla.arch.thread_idx()[0]
                            if ti0 == 0:
                                sc_t[20] = topk
                                sc_t[9] = topk
                                sc_t[8] = topk
                        tla.pipe_barrier(tla.pipes.ALL)
                        _li_hist_row(seg_t, row_t, hist16_t, hist32_t, vis, lo_v, sc_a, SEG)
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            ts = tla.arch.thread_idx()[0]
                            if ts == 0:
                                sc_t[1] = topk
                            tla.arch.sync_threads()
                            _li_scan(hist32_t, sh_t, sh2_t, sc_t)
                        tla.pipe_barrier(tla.pipes.ALL)
                        thr0 = lo_v + (sc_t[0].to(tla.Float32) - 0.5) * d_v
                        _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, thr0, SEG, SIMT, MB)
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            tm = tla.arch.thread_idx()[0]
                            if tm == 0:
                                sc_t[1] = topk
                                sc_t[9] = sc_t[20]
                        tla.pipe_barrier(tla.pipes.ALL)
                        if sc_t[20] > MB:
                            radix_seg_t = tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0))
                            for level1 in tla.range_constexpr(0, 4, 1):
                                _li_radix_byte(
                                    cand_v_t,
                                    radix_seg_t,
                                    row_t,
                                    hist16_t,
                                    hist32_t,
                                    sh_t,
                                    sh2_t,
                                    sc_t,
                                    vis,
                                    level1,
                                    SEG,
                                    True,
                                )
                            _li_thr_from_bytes(sc_t, kf_t)
                            _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, kf_t[0], SEG, SIMT, topk, 1)
                            _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, kf_t[0], SEG, SIMT, topk, 2)
                            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                                if tla.arch.thread_idx()[0] == 0:
                                    sc_t[20] = topk
                            tla.pipe_barrier(tla.pipes.ALL)
                        else:
                            for level2 in tla.range_constexpr(0, 4, 1):
                                _li_radix_byte(
                                    cand_v_t,
                                    cand_v_t,
                                    row_t,
                                    hist16_t,
                                    hist32_t,
                                    sh_t,
                                    sh2_t,
                                    sc_t,
                                    vis,
                                    level2,
                                    MB,
                                    False,
                                )
                            _li_thr_from_bytes(sc_t, kf_t)
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            tk2 = tla.arch.thread_idx()[0]
                            if tk2 == 0:
                                if tla.const_expr(shared):
                                    ub_thr[work] = kf_t[0]
                                else:
                                    thr_t[r] = kf_t[0]
                        tla.pipe_barrier(tla.pipes.ALL)
                        # compact winners into the staging buffers in index order
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            te = tla.arch.thread_idx()[0]
                            nc = sc_t[20]
                            if nc > MB:
                                nc = MB
                            per = (nc + SIMT - 1) // SIMT
                            b0 = te * per
                            e0 = b0 + per
                            if e0 > nc:
                                e0 = nc
                            thr_v = kf_t[0]
                            g1 = tla.Int32(0)
                            g2 = tla.Int32(0)
                            g3 = tla.Int32(0)
                            for ie in tla.range(b0, e0, 1):
                                xve = cand_v_t[ie]
                                if xve > thr_v:
                                    g1 = g1 + 1
                                if xve == thr_v:
                                    g2 = g2 + 1
                                if xve - thr_v <= 1.0e-3:
                                    if xve - thr_v >= -1.0e-3:
                                        g3 = g3 + 1
                            cnt_t[te] = g1
                            cnt_t[300 + te] = g2
                            cnt_t[600 + te] = g3
                            tla.arch.sync_threads()
                            for st in tla.range_constexpr(0, 8, 1):
                                step = 1 << st
                                v1 = tla.Int32(0)
                                v2 = tla.Int32(0)
                                if te >= step:
                                    v1 = cnt_t[te - step]
                                    v2 = cnt_t[300 + te - step]
                                v3 = tla.Int32(0)
                                if te >= step:
                                    v3 = cnt_t[600 + te - step]
                                tla.arch.sync_threads()
                                cnt_t[te] = cnt_t[te] + v1
                                cnt_t[300 + te] = cnt_t[300 + te] + v2
                                cnt_t[600 + te] = cnt_t[600 + te] + v3
                                tla.arch.sync_threads()
                            tot_gt = cnt_t[SIMT - 1]
                            if te == 0:
                                # k-th value isolated by more than 1e-3? then no
                                # fp32 tie can flip the set: skip the exact pass.
                                if cnt_t[600 + SIMT - 1] <= 1:
                                    if tla.const_expr(shared):
                                        ub_thr[work] = tla.Float32(float("nan"))
                                    else:
                                        thr_t[r] = tla.Float32(float("nan"))
                            need = topk - tot_gt
                            qbase = cnt_t[300 + te] - g2
                            quota = need - qbase
                            if quota < 0:
                                quota = 0
                            if quota > g2:
                                quota = g2
                            p = cnt_t[te] - g1
                            q = tot_gt + qbase
                            for iw in tla.range(b0, e0, 1):
                                xvw = cand_v_t[iw]
                                if xvw > thr_v:
                                    stage_v_t[p] = xvw
                                    stage_i_t[p] = cand_i_t[iw]
                                    p = p + 1
                                else:
                                    if xvw == thr_v:
                                        if quota > 0:
                                            stage_v_t[q] = xvw
                                            stage_i_t[q] = cand_i_t[iw]
                                            q = q + 1
                                            quota = quota - 1
                        tla.pipe_barrier(tla.pipes.ALL)

                out_i = tla.make_tensor(
                    out_idx.ptr + r * topk,
                    tla.make_layout(tla.make_shape(topk), tla.make_stride(1)),
                )
                tla.copy(
                    tla.tile_view(out_i, tla.make_shape(topk), tla.make_coord(0)),
                    tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)),
                )
                tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_exact(
    q: tla.Tensor,  # [rows*n_head, head_dim] input dtype
    w: tla.Tensor,  # [rows, n_head] fp32
    key: tla.Tensor,  # [nkeys, head_dim] input dtype (padded layouts)
    scores: tla.Tensor,  # [rows, max_k_pad] fp32 (band values overwritten)
    row_vis: tla.Tensor,  # [rows] i32
    thr: tla.Tensor,  # [rows] fp32 k-th value (>= 1e38 -> no band)
    tko: tla.Tensor,  # [ntiles] i32 key base per tile
    blen: tla.Tensor,  # [rows] i32 band length (diagnostic)
    dirty: tla.Tensor,  # [rows] i32 1 = an exact value crossed thr
    work_ids: tla.Tensor,
    work_n: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    arena,
    shared: tla.Constexpr[bool],
) -> None:
    SEG = band_max  # one scan window per band capacity keeps every match refinable
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32

    if tla.const_expr(shared):
        seg_ub = tla.recast_ptr(arena + 0, dtype=f32)
    else:
        seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        q64 = tla.recast_ptr(arena + 2048, dtype=f32)
    else:
        q64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        k64 = tla.recast_ptr(arena + 10240, dtype=f32)
    else:
        k64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        acc_ub = tla.recast_ptr(arena + 18432, dtype=f32)
    else:
        acc_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        wv_ub = tla.recast_ptr(arena + 18496, dtype=f32)
    else:
        wv_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        prod_ub = tla.recast_ptr(arena + 18560, dtype=f32)
    else:
        prod_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        band_i = tla.recast_ptr(arena + 18624, dtype=i32)
    else:
        band_i = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        band_v = tla.recast_ptr(arena + 19648, dtype=f32)
    else:
        band_v = tla.allocate(band_max, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        cnt = tla.recast_ptr(arena + 20672, dtype=i32)
    else:
        cnt = tla.allocate(600, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        hist16 = tla.recast_ptr(arena + 21376, dtype=tla.Int16)
    else:
        hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        hist32 = tla.recast_ptr(arena + 21504, dtype=i32)
    else:
        hist32 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    k64_t = tla.make_tensor(k64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    acc_t = tla.make_tensor(acc_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    band_i_t = tla.make_tensor(band_i, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    band_v_t = tla.make_tensor(band_v, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(600), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    qf = tla.make_tensor(q.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    kf = tla.make_tensor(key.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    blen_t = tla.make_tensor(blen.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    dirty_t = tla.make_tensor(dirty.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    if tla.const_expr(shared):
        ub_thr = tla.make_tensor(
            tla.recast_ptr(arena + 51712, dtype=f32), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        )
        ub_dirty = tla.make_tensor(arena + 51776, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ub_work_ids = tla.make_tensor(arena + 52032, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ub_work_n = tla.make_tensor(arena + 52096, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))

    with tla.vector():
        block = 2 * tla.arch.block_idx() + tla.arch.sub_block_idx() if shared else tla.arch.block_idx()
        nwork_local = tla.Int32(0)
        if tla.const_expr(shared):
            nwork_local = ub_work_n[0]
        else:
            nwork_local = work_n[block, 0]
        for work in tla.range(0, nwork_local, 1):
            r = tla.Int32(0)
            if tla.const_expr(shared):
                r = ub_work_ids[work]
            else:
                r = work_ids[block, work]
            vis = row_vis[r]
            t = tla.Float32(0.0)
            if tla.const_expr(shared):
                t = ub_thr[work]
            else:
                t = thr[r]
            row_t = tla.make_tensor(
                scores.ptr + r.to(tla.Int64) * tla.Int64(max_k_pad),
                tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
            )
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                ti = tla.arch.thread_idx()[0]
                if ti == 0:
                    if tla.const_expr(shared):
                        ub_dirty[work] = 0
                    else:
                        blen_t[r] = 0
                        dirty_t[r] = 0
            tla.pipe_barrier(tla.pipes.ALL)
            if t < 1.0e38:
                if vis > 0:
                    kbase = tko_t[r // tile_rows]
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tw = tla.arch.thread_idx()[0]
                        if tw < 64:
                            vw = tla.Float32(0.0)
                            if tw < n_head:
                                vw = wf[r * n_head + tw].to(f32)
                            wv_t[tw] = vw
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tb = tla.arch.thread_idx()[0]
                        if tb < 64:
                            for d in tla.range(0, head_dim, 1):
                                v = tla.Float32(0.0)
                                if tb < n_head:
                                    v = qf[(r * n_head + tb) * head_dim + d].to(f32)
                                q64_t[d * 64 + tb] = v
                    tla.pipe_barrier(tla.pipes.ALL)

                    for seg in tla.range(0, (vis + SEG - 1) // SEG, 1):
                        _li_band_scan(
                            seg_t,
                            row_t,
                            band_i_t,
                            band_v_t,
                            cnt_t,
                            sc_t,
                            hist16_t,
                            hist32_t,
                            vis,
                            t,
                            seg,
                            SEG,
                            SIMT,
                            band_max,
                            delta,
                        )
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                            tn = tla.arch.thread_idx()[0]
                            if tn == 0:
                                if tla.const_expr(not shared):
                                    blen_t[r] = blen_t[r] + sc_t[20]
                                nb = sc_t[20]
                                if nb > band_max:
                                    nb = band_max
                                sc_t[9] = nb
                        tla.pipe_barrier(tla.pipes.ALL)
                        for jb in tla.range(0, sc_t[9], 1):
                            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                                tk = tla.arch.thread_idx()[0]
                                if tk < 64:
                                    for d2 in tla.range(0, head_dim, 1):
                                        v2 = tla.Float32(0.0)
                                        if tk < n_head:
                                            v2 = kf[(kbase + band_i_t[jb]) * head_dim + d2].to(f32)
                                        k64_t[d2 * 64 + tk] = v2
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simd"):
                                acc = tla.full(0.0, f32)
                                for d3 in tla.range(0, head_dim, 1):
                                    a = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                                    b = tla.tile_view(k64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                                    acc = li_fma(a, b, acc)
                                tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(0)).store(acc)
                            tla.pipe_barrier(tla.pipes.ALL)
                            # relu and x w in SIMD so the multiply rounds exactly once
                            # (a scalar mul+add would be contracted into an FMA and
                            # would not reproduce the golden's separate rounding).
                            with tla.vec.func(mode="simd"):
                                zero_f = tla.full(0.0, f32)
                                m64, _ = tla.update_mask(64, f32)
                                a64 = tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(0)).load()
                                r64 = tla.max(a64, zero_f, mask=m64)
                                w64 = tla.tile_view(wv_t, tla.make_shape(64), tla.make_coord(0)).load()
                                p64 = tla.mul(r64, w64, mask=m64)
                                tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(p64)
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                                tr = tla.arch.thread_idx()[0]
                                if tr == 0:
                                    a0 = tla.Float32(0.0)
                                    a1 = tla.Float32(0.0)
                                    for h in tla.range(0, n_head // 2, 1):
                                        a0 = a0 + prod_t[h]
                                    for h2 in tla.range(n_head // 2, n_head, 1):
                                        a1 = a1 + prod_t[h2]
                                    ex = a0 + a1
                                    row_t[band_i_t[jb]] = ex
                                    ac = tla.Int32(0)
                                    if band_v_t[jb] > t:
                                        ac = tla.Int32(2)
                                    if band_v_t[jb] == t:
                                        ac = tla.Int32(1)
                                    ec = tla.Int32(0)
                                    if ex > t:
                                        ec = tla.Int32(2)
                                    if ex == t:
                                        ec = tla.Int32(1)
                                    if ac != ec:
                                        if tla.const_expr(shared):
                                            ub_dirty[work] = tla.Int32(1)
                                        else:
                                            dirty_t[r] = tla.Int32(1)
                            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_select_linear_medium(
    scores: tla.Tensor,
    row_vis: tla.Tensor,
    ranges: tla.Tensor,
    indices: tla.Tensor,
    flags: tla.Tensor,
    band_i: tla.Tensor,
    band_n: tla.Tensor,
    strict_n: tla.Tensor,
    query: tla.Tensor,
    weights: tla.Tensor,
    key: tla.Tensor,
    tile_koff: tla.Tensor,
    rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    sample_range: tla.Constexpr[bool],
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    inline_refine: tla.Constexpr[bool],
    zero_rows: tla.Constexpr[bool],
    arena,
    shared: tla.Constexpr[bool],
) -> None:
    """Locate a conservative FP32 cutoff interval in two linear histogram passes."""
    SEG = max_k_pad
    i32, f32 = tla.Int32, tla.Float32
    if tla.const_expr(shared):
        values = tla.recast_ptr(arena + 0, dtype=f32)
    else:
        values = tla.allocate(SEG, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        strict = tla.recast_ptr(arena + 16384, dtype=i32)
    else:
        strict = tla.allocate(max(SEG, 16384) if inline_refine else SEG, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        band = tla.recast_ptr(arena + 32768, dtype=i32)
    else:
        band = tla.allocate(SEG, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        h16 = tla.recast_ptr(arena + 49152, dtype=tla.Int16)
    else:
        h16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    state = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    counter = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        kth_buf = tla.recast_ptr(arena + 49408, dtype=f32)
    else:
        kth_buf = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        proposal_v = tla.recast_ptr(arena + 49472, dtype=f32)
    else:
        proposal_v = tla.allocate(256, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        proposal_i = tla.recast_ptr(arena + 49728, dtype=i32)
    else:
        proposal_i = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        sort_work = tla.recast_ptr(arena + 49984, dtype=f32)
    else:
        sort_work = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        sort_mid = tla.recast_ptr(arena + 50496, dtype=f32)
    else:
        sort_mid = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
    if tla.const_expr(shared):
        sort_out = tla.recast_ptr(arena + 51008, dtype=f32)
    else:
        sort_out = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
    seg_l = tla.make_layout(tla.make_shape(SEG), tla.make_stride(1))
    bin_l = tla.make_layout(tla.make_shape(256), tla.make_stride(1))
    small_l = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    short_l = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    band_l = tla.make_layout(tla.make_shape(band_max), tla.make_stride(1))
    val_t = tla.make_tensor(values, seg_l)
    strict_t = tla.make_tensor(strict, seg_l)
    band_t = tla.make_tensor(band, seg_l)
    h16_t = tla.make_tensor(h16, bin_l)
    st_t = tla.make_tensor(state, small_l)
    counter_t = tla.make_tensor(counter, small_l)
    kth_t = tla.make_tensor(kth_buf, small_l)
    rr = tla.make_tensor(ranges.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    if tla.const_expr(shared):
        ub_flags = tla.make_tensor(arena + 51648, small_l)
        ub_min = tla.make_tensor(tla.recast_ptr(arena + 51840, dtype=f32), small_l)
        ub_max = tla.make_tensor(tla.recast_ptr(arena + 51904, dtype=f32), small_l)

    if tla.const_expr(sample_range):
        if tla.const_expr(shared):
            exact_bounds = tla.recast_ptr(arena + 51520, dtype=f32)
        else:
            exact_bounds = tla.allocate(128, f32, tla.AddressSpace.ub, 256)
        exact_range = tla.make_tensor(exact_bounds, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))

    if tla.const_expr(inline_refine):
        dtype = key.ptr.dtype
        # Only the first topk strict slots remain live during exact refinement.
        refine_scratch = strict + 4096
        q_local = tla.recast_ptr(refine_scratch, dtype=dtype)
        k_local = tla.recast_ptr(refine_scratch + n_head * head_dim // 2, dtype=dtype)
        k_wide = tla.recast_ptr(refine_scratch + (n_head + 1) * head_dim // 2, dtype=f32)
        q_wide = k_wide + head_dim
        ws = q_wide + head_dim * 64
        products = ws + 64
        exact = products + 64
        q_l = tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1))
        k_l = tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1))
        q_t = tla.make_tensor(q_local, q_l)
        k_t = tla.make_tensor(k_local, k_l)
        kw_t = tla.make_tensor(k_wide, k_l)
        kw2d = tla.make_tensor(k_wide, tla.make_layout(tla.make_shape(1, head_dim), tla.make_stride(head_dim, 1)))
        q64_t = tla.make_tensor(q_wide, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
        ws_t = tla.make_tensor(ws, small_l)
        prod_t = tla.make_tensor(products, small_l)
        exact_t = tla.make_tensor(exact, band_l)
        wf = tla.make_tensor(weights.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
        oi_t = tla.make_tensor(indices.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    with tla.vector():
        const_slot = 0
        if tla.const_expr(not inline_refine and zero_rows and 2 * topk <= max_k_pad):
            const_slot = 1
            with tla.vec.func(mode="simd"):
                neg1 = tla.full(-1, i32)
                for group in tla.range(0, topk // 64, 1):
                    tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(topk // 64 + group)).store(neg1)
            tla.pipe_barrier(tla.pipes.ALL)
        for it in tla.range(
            0, rows // 64 if shared else ((rows - 1 - tla.arch.block_idx()) // tla.arch.block_num() + 1), 1
        ):
            if tla.const_expr(shared):
                rp = tile_rows // 2
                row = (
                    (it // rp * tla.arch.block_num() + tla.arch.block_idx()) * tile_rows
                    + tla.arch.sub_block_idx() * rp
                    + it % rp
                )
            else:
                row = tla.arch.block_idx() + it * tla.arch.block_num()
            vis = row_vis[row]
            out = tla.make_tensor(indices.ptr + row * topk, short_l)
            if vis <= topk:
                if tla.const_expr(shared):
                    ub_flags[it] = 0
                if tla.const_expr(const_slot == 0):
                    with tla.vec.func(mode="simd"):
                        bottom = tla.full(-1, i32)
                        end = tla.full(vis, i32)
                        for group in tla.range(0, topk // 64, 1):
                            x = tla.arange(group * 64, dtype=i32)
                            y = tla.where(tla.cmp(x, end, "lt"), x, bottom)
                            tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(group)).store(y)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    if vis > 0:
                        with tla.vec.func(mode="simd"):
                            bottom = tla.full(-1, i32)
                            end = tla.full(vis, i32)
                            for group in tla.range(0, topk // 64, 1):
                                x = tla.arange(group * 64, dtype=i32)
                                y = tla.where(tla.cmp(x, end, "lt"), x, bottom)
                                tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(group)).store(y)
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(const_slot)))
            else:
                rmin = tla.Float32(0.0)
                rmax = tla.Float32(0.0)
                if tla.const_expr(shared):
                    rmin = ub_min[it]
                    rmax = ub_max[it]
                else:
                    rmin = rr[row, 0]
                    rmax = rr[row, 1]
                lower = rmin - delta
                span = rmax + delta - lower
                if span > 0.0:
                    source = tla.make_tensor(scores.ptr + row.to(tla.Int64) * tla.Int64(SEG), seg_l)
                    # Only the visible prefix [0, vis) is ever read by the
                    # histogram/emit passes.  Copy it in fixed CHUNK tiles
                    # instead of the whole padded row (max_k_pad can be 4x
                    # larger than vis for small sequences), which cuts the
                    # selector's HBM read volume.
                    CHUNK = 1024
                    chunks = (vis + CHUNK - 1) // CHUNK
                    for ch in tla.range(0, chunks, 1):
                        tla.copy(
                            tla.tile_view(val_t, tla.make_shape(CHUNK), tla.make_coord(ch)),
                            tla.tile_view(source, tla.make_shape(CHUNK), tla.make_coord(ch)),
                        )
                    tla.pipe_barrier(tla.pipes.ALL)
                    use_native_window = False
                    width = span / 255.0
                    above_lo = lower
                    if shared or vis % 256 == 0:
                        li_native_window(
                            values,
                            tla.recast_ptr(h16, dtype=tla.UInt16),
                            state,
                            kth_buf,
                            vis.to(i32),
                            tla.Int32(topk),
                            rmin.to(f32),
                            rmax.to(f32),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        if st_t[0] > 0:
                            width = kth_t[1] - kth_t[0]
                            above_lo = kth_t[0] - delta * 0.25
                            use_native_window = True
                    if not use_native_window:
                        if tla.const_expr(sample_range):
                            li_exact_medium_range(exact_bounds, values, vis.to(i32))
                            tla.pipe_barrier(tla.pipes.ALL)
                            lower = exact_range[0] - delta
                            span = exact_range[64] + delta - lower
                            width = span / 255.0
                        _li_hist_row_inclusive(val_t, source, h16_t, vis, lower, 255.0 / span, SEG, True)
                        _li_find_inclusive_bin(h16_t, st_t, vis - topk + 1)
                        above_lo = lower + st_t[0].to(f32) * width - delta * 0.25
                    li_emit_medium(
                        values, strict, band, counter, vis.to(i32), above_lo - delta, above_lo + width + 1.5 * delta
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    proposal_strict = counter_t[0]
                    proposal_band = counter_t[1]
                    if proposal_strict < topk and proposal_strict + proposal_band >= topk and proposal_band <= 256:
                        li_tight_medium(
                            values,
                            strict,
                            band,
                            counter,
                            proposal_v,
                            proposal_i,
                            sort_work,
                            sort_mid,
                            sort_out,
                            tla.Int32(topk),
                            tla.Float32(delta),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        fine_span = width + delta * 0.5
                        _li_hist_row_inclusive(val_t, source, h16_t, vis, above_lo, 255.0 / fine_span, SEG, True)
                        _li_find_inclusive_bin(h16_t, st_t, vis - topk + 1)
                        fine_width = fine_span / 255.0
                        cut_lo = above_lo + st_t[0].to(f32) * fine_width - 1.125 * delta
                        cut_hi = cut_lo + fine_width + 2.25 * delta
                        li_emit_medium(values, strict, band, counter, vis.to(i32), cut_lo.to(f32), cut_hi.to(f32))
                        tla.pipe_barrier(tla.pipes.ALL)
                        coarse_strict = counter_t[0]
                        coarse_band = counter_t[1]
                        if coarse_strict < topk and coarse_strict + coarse_band > topk and coarse_band <= 16:
                            with tla.vec.func(mode="simt", thread_block_dim=256):
                                tid_cut = tla.arch.thread_idx()[0]
                                if tid_cut < coarse_band:
                                    candidate_idx = band_t[tid_cut]
                                    candidate_value = val_t[candidate_idx]
                                    local_rank = tla.Int32(0)
                                    for probe in tla.range(0, coarse_band, 1):
                                        other_idx = band_t[probe]
                                        other_value = val_t[other_idx]
                                        if other_value > candidate_value:
                                            local_rank = local_rank + 1
                                        else:
                                            if other_value == candidate_value and other_idx < candidate_idx:
                                                local_rank = local_rank + 1
                                    if local_rank == topk - coarse_strict - 1:
                                        kth_t[0] = candidate_value
                                tla.arch.sync_threads()
                                if tid_cut == 0:
                                    approximate_kth = kth_t[0]
                                    keep_strict = coarse_strict
                                    keep_band = tla.Int32(0)
                                    for lane in tla.range(0, coarse_band, 1):
                                        key_idx = band_t[lane]
                                        deviation = val_t[key_idx] - approximate_kth
                                        if deviation > delta:
                                            strict_t[keep_strict] = key_idx
                                            keep_strict = keep_strict + 1
                                        else:
                                            if deviation >= -delta:
                                                band_t[keep_band] = key_idx
                                                keep_band = keep_band + 1
                                    counter_t[0] = keep_strict
                                    counter_t[1] = keep_band
                            tla.pipe_barrier(tla.pipes.ALL)
                    ns, nb = counter_t[0], counter_t[1]
                    if ns <= topk and ns + nb >= topk and nb <= band_max:
                        covered = ns + nb == topk
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            tid = tla.arch.thread_idx()[0]
                            if tid == 0:
                                if tla.const_expr(shared):
                                    ub_flags[it] = 0
                                else:
                                    flags[row] = 0
                                    band_n[row] = 0 if covered else nb
                                    strict_n[row] = ns
                            if covered:
                                for pat in tla.range(tid, nb, 256):
                                    strict_t[ns + pat] = band_t[pat]
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
                        if not covered:
                            if tla.const_expr(inline_refine):
                                gq = tla.make_tensor(query.ptr + row.to(tla.Int64) * tla.Int64(n_head * head_dim), q_l)
                                tla.copy(q_t, gq)
                                tla.pipe_barrier(tla.pipes.ALL)
                                _li_refine_medium_row(
                                    q_t,
                                    k_t,
                                    k_local,
                                    kw_t,
                                    k_wide,
                                    kw2d,
                                    q64_t,
                                    ws_t,
                                    prod_t,
                                    exact_t,
                                    band_t,
                                    wf,
                                    key,
                                    oi_t,
                                    oi_t,
                                    row,
                                    nb,
                                    ns,
                                    tile_koff[row // tile_rows],
                                    n_head,
                                    head_dim,
                                    topk,
                                    True,
                                    False,
                                )
                            else:
                                band_dst = band_i.ptr + row * band_max
                                if nb <= 64:
                                    bo_first = tla.make_tensor(
                                        band_dst, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                                    )
                                    tla.copy(bo_first, tla.tile_view(band_t, tla.make_shape(64), tla.make_coord(0)))
                                else:
                                    bo = tla.make_tensor(band_dst, band_l)
                                    tla.copy(bo, tla.tile_view(band_t, tla.make_shape(band_max), tla.make_coord(0)))
                    else:
                        if tla.const_expr(sample_range):
                            li_exact_medium_range(exact_bounds, values, vis.to(i32))
                            tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            if tla.arch.thread_idx()[0] == 0:
                                if tla.const_expr(shared):
                                    if tla.const_expr(sample_range):
                                        ub_min[it] = exact_range[0]
                                        ub_max[it] = exact_range[64]
                                    ub_flags[it] = 4
                                else:
                                    if tla.const_expr(sample_range):
                                        rr[row, 0] = exact_range[0]
                                        rr[row, 1] = exact_range[64]
                                    flags[row] = 4
                                    band_n[row] = 0
                                    strict_n[row] = 0
                else:
                    if tla.const_expr(sample_range):
                        source = tla.make_tensor(scores.ptr + row.to(tla.Int64) * tla.Int64(SEG), seg_l)
                        tla.copy(val_t, source)
                        tla.pipe_barrier(tla.pipes.ALL)
                        li_exact_medium_range(exact_bounds, values, vis.to(i32))
                        tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        if tla.arch.thread_idx()[0] == 0:
                            if tla.const_expr(shared):
                                if tla.const_expr(sample_range):
                                    ub_min[it] = exact_range[0]
                                    ub_max[it] = exact_range[64]
                                ub_flags[it] = 4
                            else:
                                if tla.const_expr(sample_range):
                                    rr[row, 0] = exact_range[0]
                                    rr[row, 1] = exact_range[64]
                                flags[row] = 4
                                band_n[row] = 0
                                strict_n[row] = 0
                tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def li_short_repair(
    q: tla.Tensor,
    w: tla.Tensor,
    k: tla.Tensor,
    scores: tla.Tensor,
    vis: tla.Tensor,
    ranges: tla.Tensor,
    out: tla.Tensor,
    values: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    tko: tla.Tensor,
    blen: tla.Tensor,
    ids: tla.Tensor,
    counts: tla.Tensor,
    flags: tla.Tensor,
    band_ids: tla.Tensor,
    band_n: tla.Tensor,
    strict_n: tla.Tensor,
    native_w: tla.Tensor,
    sampled_range: tla.Constexpr[bool],
    zero_rows: tla.Constexpr[bool],
    heads: tla.Constexpr[int],
    dim: tla.Constexpr[int],
    tile: tla.Constexpr[int],
    stride: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    arena,
):
    _li_select_linear_medium(
        scores,
        vis,
        ranges,
        out,
        flags,
        band_ids,
        band_n,
        strict_n,
        q,
        native_w,
        k,
        tko,
        rows,
        stride,
        topk,
        capacity,
        delta,
        sampled_range,
        heads,
        dim,
        tile,
        True,
        zero_rows,
        arena,
        True,
    )
    ub_l = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    ub_flags = tla.make_tensor(arena + 51648, ub_l)
    ub_work_it = tla.make_tensor(arena + 51968, ub_l)
    ub_work_ids = tla.make_tensor(arena + 52032, ub_l)
    ub_work_n = tla.make_tensor(arena + 52096, ub_l)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
        misses = tla.Int32(0)
        for it in tla.range(0, rows // 64, 1):
            rp = tile // 2
            row = (
                (it // rp * tla.arch.block_num() + tla.arch.block_idx()) * tile
                + tla.arch.sub_block_idx() * rp
                + it % rp
            )
            if ub_flags[it] != 0:
                ub_work_ids[misses] = row
                ub_work_it[misses] = it
                misses = misses + 1
        ub_work_n[0] = misses
        tla.pipe_barrier(tla.pipes.ALL)
    _li_topk(scores, vis, ranges, out, values, thr, dirty, ids, counts, stride, topk, rows, 0.0, 0, arena, True)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
    _li_exact(
        q,
        w,
        k,
        scores,
        vis,
        thr,
        tko,
        blen,
        dirty,
        ids,
        counts,
        heads,
        dim,
        tile,
        stride,
        rows,
        capacity,
        delta,
        arena,
        True,
    )
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
    _li_topk(scores, vis, ranges, out, values, thr, dirty, ids, counts, stride, topk, rows, delta, 1, arena, True)


@tla.kernel
def li_short_select(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    tko: tla.Tensor,
    scores: tla.Tensor,
    ranges: tla.Tensor,
    vis: tla.Tensor,
    out: tla.Tensor,
    values: tla.Tensor,
    state: tla.Tensor,
    tvi: tla.Tensor,
    work: tla.Tensor,
    nwork: tla.Constexpr[int],
    sampled: tla.Constexpr[bool],
    zero_rows: tla.Constexpr[bool],
    heads: tla.Constexpr[int],
    dim: tla.Constexpr[int],
    tile: tla.Constexpr[int],
    stride: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    delta: tla.Constexpr[float],
):
    arena = tla.allocate(52160, tla.Int32, tla.AddressSpace.ub, 256)
    _li_mixed_score(q, k, w, tko, tvi, scores, ranges, work, heads, dim, tile, stride, nwork, topk, arena, True)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
    one = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
    flags = tla.make_tensor(state.ptr, one)
    band_n = tla.make_tensor(state.ptr + rows, one)
    strict_n = tla.make_tensor(state.ptr + 2 * rows, one)
    dirty = tla.make_tensor(state.ptr + 3 * rows, one)
    thr = tla.make_tensor(tla.recast_ptr(state.ptr + 4 * rows, dtype=tla.Float32), one)
    blen = tla.make_tensor(state.ptr + 5 * rows, one)
    per_block = (rows + 63) // 64
    ids = tla.make_tensor(
        state.ptr + 6 * rows, tla.make_layout(tla.make_shape(64, per_block), tla.make_stride(per_block, 1))
    )
    counts = tla.make_tensor(
        state.ptr + 6 * rows + 64 * per_block, tla.make_layout(tla.make_shape(64, 16), tla.make_stride(16, 1))
    )
    li_short_repair(
        q,
        w,
        k,
        scores,
        vis,
        ranges,
        out,
        values,
        thr,
        dirty,
        tko,
        blen,
        ids,
        counts,
        flags,
        flags,
        band_n,
        strict_n,
        w,
        sampled,
        zero_rows,
        heads,
        dim,
        tile,
        stride,
        rows,
        topk,
        capacity,
        delta,
        arena,
    )


_plan = local()


def run_short(query, key, weights, output):
    rows, keys = query.shape[-3], key.shape[-3]
    device = query.device
    if output is None or not output.is_contiguous():
        output = torch.empty((*query.shape[:-2], 1, 2048), dtype=torch.int32, device=device)
    if keys == 4096:
        return _run_square(query, key, weights, output)
    stream = torch.npu.current_stream(device)
    identity = (device, stream, query.dtype, keys)
    entry = getattr(_plan, "entry", None)
    if entry is None or entry[0] != identity:
        row_vis, offsets, tile_vis, work, tiles, nwork, _, _, has_zero = _row_metadata(
            device, stream, 0, 3, rows, 8, (rows,), (keys,), (0,), 2048
        )
        # Caller-owned operands are rebound at each launch. Scratch belongs to
        # this host thread and stream, with at most one plan retained per thread.
        scores = torch.empty((rows, keys), dtype=torch.float32, device=device)
        ranges = torch.empty((rows, 2), dtype=torch.float32, device=device)
        values = ranges
        state = torch.zeros(7 * rows + 64 * 16, dtype=torch.int32, device=device)
        scratch = (offsets, scores, ranges, row_vis, values, state, tile_vis, work)
        buffers = (
            query.reshape(-1, 128),
            key.reshape(-1, 128),
            weights.reshape(rows, 32),
            *scratch[:4],
            output.reshape(rows, 2048),
            *scratch[4:],
        )
        tag = tla.arch.RowMajor
        args = [(v, tag) for v in buffers]
        args.extend((nwork, False, has_zero, 32, 128, 8, keys, rows, 2048, _BAND_MAX, _BAND))
        launch = _artifact(("short-fused", query.dtype, keys, tiles), li_short_select, args)
        entry = (identity, launch, scratch)
        _plan.entry = entry
    _, launch, scratch = entry
    buffers = (query, key, weights, *scratch[:4], output, *scratch[4:])
    launch(*((v, tla.arch.RowMajor) for v in buffers), block_num=32)
    return output


def _run_square(query, key, weights, output):
    from .kernels import li_visible_indices

    tag = tla.arch.RowMajor
    out = output.reshape(4096, 2048)
    raw = out.reshape(-1)
    q = query.reshape(4096, 32, 128)
    w = weights.reshape(4096, 32)
    # The last quarter uses all 16 MiB of the implicit causal prefix for
    # scores. Its metadata fits in the still unwritten middle quarter.
    # The middle quarter then needs only 3072 score columns, leaving room
    # for its metadata inside the same prefix.
    for start, stride in ((3072, 4096), (2048, 3072)):
        scores = raw[: 1024 * stride].view(torch.float32).view(1024, stride)
        scratch = raw[1024 * stride :]
        offsets = scratch[:128]
        tiles = scratch[128:256]
        work = scratch[256:384]
        visibility = scratch[384:1408]
        ranges = scratch[1408:3456].view(torch.float32).view(1024, 2)
        state = scratch[3456:11648]
        offsets.zero_()
        torch.arange(start + 1, start + 1025, out=visibility)
        torch.arange(start + 8, start + 1032, 8, out=tiles)
        torch.arange(128, out=work)
        buffers = (
            q[start : start + 1024].reshape(-1, 128),
            key.reshape(-1, 128),
            w[start : start + 1024],
            offsets,
            scores,
            ranges,
            visibility,
            out[start : start + 1024],
            ranges,
            state,
            tiles,
            work,
        )
        args = [(v, tag) for v in buffers]
        select = _artifact(
            ("square-output-only", query.dtype, stride),
            li_short_select,
            args + [128, False, False, 32, 128, 8, stride, 1024, 2048, _BAND_MAX, _BAND],
        )
        select(*args, block_num=32)
    args = [(raw, tag), (out, tag)]
    fill = _artifact(("square-causal-prefix",), li_visible_indices, args + [2048, 2048, True])
    fill(*args, block_num=64)
    return output
