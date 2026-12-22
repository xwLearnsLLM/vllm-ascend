"""Base CATLASS-DSL kernels for LightningIndexer on Ascend 950DT."""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

import catlass.tla as tla


@tla.kernel
def li_scores(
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
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_scores_medium_sampled(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    sample_range: tla.Constexpr[bool],
    first_tile: tla.Constexpr[int],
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
        for task in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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

        for task in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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
                            tla.make_shape(half_m * kblock),
                            tla.make_stride(1),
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
                            # Interleave independent half-head accumulators.
                            for head in tla.range(0, half_h, 1):
                                w_reg = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 0)
                                )
                                qk0 = tla.max(h0.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc0 = li_fma(qk0, w_reg, acc0)
                                else:
                                    acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                h1 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 1)
                                )
                                qk1 = tla.max(h1.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc1 = li_fma(qk1, w_reg, acc1)
                                else:
                                    acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                                head2 = head + half_h
                                w_regb = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 0)
                                )
                                qk0b = tla.max(h0b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb0 = li_fma(qk0b, w_regb, accb0)
                                else:
                                    accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                h1b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 1)
                                )
                                qk1b = tla.max(h1b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb1 = li_fma(qk1b, w_regb, accb1)
                                else:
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
                            if not sample_range or kb % 8 == 0:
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
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_hist_zero(hist32_t):
    with tla.vec.func(mode="simd"):
        zero_i = tla.full(0, tla.Int32)
        for p in tla.range_constexpr(0, 4, 1):
            tla.tile_view(hist32_t, tla.make_shape(64), tla.make_coord(p)).store(zero_i)


@tla.jit
def _li_scan(hist32_t, sh_t, sh2_t, sc_t):
    """Find the unique bin straddling rank using a warp-local suffix scan."""
    tid = tla.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    count = hist32_t[tid]
    local_suffix = count
    for distance in (1, 2, 4, 8, 16):
        other = tla.arch.shuffle_sync_down(local_suffix, distance, 32)
        if lane + distance < 32:
            local_suffix = local_suffix + other
    if lane == 0:
        sh_t[warp] = local_suffix
    if tid == 0:
        sc_t[0] = -1
        sc_t[2] = 0
        sc_t[3] = 0
    tla.arch.sync_threads()

    # Every eight-lane group scans the eight warp totals. This gives
    # each warp its strictly higher bins without another shared scan.
    coarse_lane = lane % 8
    coarse_suffix = sh_t[coarse_lane]
    for step in (1, 2, 4):
        coarse_other = tla.arch.shuffle_sync_down(coarse_suffix, step, 8)
        if coarse_lane + step < 8:
            coarse_suffix = coarse_suffix + coarse_other
    higher_warps = tla.arch.shuffle_sync(coarse_suffix, (warp + 1) % 8, 8)
    if warp == 7:
        higher_warps = 0
    suffix = local_suffix + higher_warps
    next_suffix = tla.arch.shuffle_sync_down(suffix, 1, 32)
    if lane == 31:
        next_suffix = higher_warps
    rank = sc_t[1]
    if suffix >= rank and (tid == 255 or next_suffix < rank):
        sc_t[0] = tid
        sc_t[2] = next_suffix
        sc_t[3] = count
    tla.arch.sync_threads()


@tla.jit
def _li_scan_short(hist32_t, sh_t, sh2_t, sc_t):
    """Locate the requested rank with a two-level descending histogram scan."""
    tid = tla.arch.thread_idx()[0]
    if tid < 16:
        subtotal = tla.Int32(0)
        for offset in tla.range_constexpr(0, 16, 1):
            subtotal = subtotal + hist32_t[tid * 16 + offset]
        sh_t[tid] = subtotal
    tla.arch.sync_threads()
    if tid == 0:
        rank = sc_t[1]
        above = tla.Int32(0)
        group = tla.Int32(-1)
        for reverse_group in tla.range(0, 16, 1):
            current = 15 - reverse_group
            if group < 0:
                next_count = above + sh_t[current]
                if next_count >= rank:
                    group = current
                else:
                    above = next_count
        sc_t[0] = -1
        sc_t[2] = 0
        sc_t[3] = 0
        if group >= 0:
            for reverse_bin in tla.range(0, 16, 1):
                current_bin = group * 16 + 15 - reverse_bin
                if sc_t[0] < 0:
                    in_bin = hist32_t[current_bin]
                    if above + in_bin >= rank:
                        sc_t[0] = current_bin
                        sc_t[2] = above
                        sc_t[3] = in_bin
                    else:
                        above = above + in_bin


@tla.jit
def _li_hist_row(seg_t, row_t, hist16_t, hist32_t, vis, lo_v, sc_v, SEG: tla.Constexpr[int]):
    """256-bin linear histogram of row_t[0:vis] -> hist32_t."""
    nseg = (vis + SEG - 1) // SEG
    _li_hist_zero(hist32_t)
    tla.pipe_barrier(tla.pipes.ALL)
    for seg in tla.range(0, nseg, 1):
        tla.copy(
            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(seg % 2)),
            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
        )
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            hist_lo = tla.full(0, tla.Int16)
            hist_hi = tla.full(0, tla.Int16)
            zero_i = tla.full(0, tla.Int32)
            c255 = tla.full(255, tla.Int32)
            trunc = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_TRUNC,
            )
            m_h_16 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt16)
            m_h_8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
            for g in tla.range(0, SEG // 256, 1):
                base = seg * SEG + g * 256
                c0 = (seg % 2) * (SEG // 64) + g * 4
                b0 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(
                                tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0)).load(),
                                lo_v,
                            ),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b1 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(
                                tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 1)).load(),
                                lo_v,
                            ),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b2 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(
                                tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 2)).load(),
                                lo_v,
                            ),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b3 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(
                                tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 3)).load(),
                                lo_v,
                            ),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                k0 = tla.cmp(tla.arange(base + 0, dtype=tla.Int32), vis, "lt")
                k1 = tla.cmp(tla.arange(base + 64, dtype=tla.Int32), vis, "lt")
                k2 = tla.cmp(tla.arange(base + 128, dtype=tla.Int32), vis, "lt")
                k3 = tla.cmp(tla.arange(base + 192, dtype=tla.Int32), vis, "lt")
                u16ab = tla.where(
                    m_h_16,
                    tla.pack(b0, part=tla.RegPart.LOW),
                    tla.pack(b1, part=tla.RegPart.HIGH),
                )
                u16cd = tla.where(
                    m_h_16,
                    tla.pack(b2, part=tla.RegPart.LOW),
                    tla.pack(b3, part=tla.RegPart.HIGH),
                )
                uv = tla.where(
                    m_h_8,
                    tla.pack(u16ab, part=tla.RegPart.LOW),
                    tla.pack(u16cd, part=tla.RegPart.HIGH),
                )
                k01 = tla.bitwise_or(
                    tla.pack(k0, part=tla.RegPart.LOW),
                    tla.pack(k1, part=tla.RegPart.HIGH),
                )
                k23 = tla.bitwise_or(
                    tla.pack(k2, part=tla.RegPart.LOW),
                    tla.pack(k3, part=tla.RegPart.HIGH),
                )
                k_all = tla.bitwise_or(
                    tla.pack(k01, part=tla.RegPart.LOW),
                    tla.pack(k23, part=tla.RegPart.HIGH),
                )
                hist_lo = tla.histograms(
                    uv,
                    hist_lo,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN0,
                        type=tla.params.HistogramsType.FREQUENCY,
                    ),
                    mask=k_all,
                )
                hist_hi = tla.histograms(
                    uv,
                    hist_hi,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN1,
                        type=tla.params.HistogramsType.FREQUENCY,
                    ),
                    mask=k_all,
                )
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=256):
            tt = tla.arch.thread_idx()[0]
            hist32_t[tt] = hist32_t[tt] + hist16_t[tt].to(tla.Int32)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_hist_row_stride(
    seg_t,
    row_t,
    hist16_t,
    hist32_t,
    vis,
    lo_v,
    sc_v,
    SEG: tla.Constexpr[int],
    STRIDE: tla.Constexpr[int],
    PRELOADED: tla.Constexpr[bool] = False,
    skip0=False,
):
    """256-bin linear histogram of row_t[0:vis], reading every STRIDE-th segment."""
    nseg = (vis + SEG - 1) // SEG
    _li_hist_zero(hist32_t)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simd"):
        z16 = tla.full(0, tla.Int16)
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(z16)
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(z16)
    tla.pipe_barrier(tla.pipes.ALL)
    nsamp = (nseg + STRIDE - 1) // STRIDE
    GRP = SEG // 64
    hm0 = tla.mutex(resource="li_hist0", id=12)
    hm1 = tla.mutex(resource="li_hist1", id=13)
    if tla.const_expr(not PRELOADED):
        do_first = tla.Int32(1)
        if skip0 != 0:
            do_first = tla.Int32(0)
        if do_first != 0:
            hm0.lock(pipe=tla.pipes.MTE2)
            tla.copy(
                tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(0)),
            )
            hm0.unlock(pipe=tla.pipes.MTE2)
    for k in tla.range(0, nsamp, 1):
        seg = k * STRIDE
        b = k % 2
        nb = 1 - b
        if k + 1 < nsamp:
            seg2 = (k + 1) * STRIDE
            if nb == 0:
                hm0.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg2)),
                )
                hm0.unlock(pipe=tla.pipes.MTE2)
            else:
                hm1.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(1)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg2)),
                )
                hm1.unlock(pipe=tla.pipes.MTE2)
        groups = (vis - seg * SEG + 255) // 256
        if groups > SEG // 256:
            groups = SEG // 256
        if b == 0:
            hm0.lock(pipe=tla.pipes.VECTOR)
        else:
            hm1.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            hist_lo = tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).load()
            hist_hi = tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).load()
            zero_i = tla.full(0, tla.Int32)
            c255 = tla.full(255, tla.Int32)
            trunc = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_TRUNC,
            )
            m_h_16 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt16)
            m_h_8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
            for g in tla.range(0, groups, 1):
                base = seg * SEG + g * 256
                c0 = b * GRP + g * 4
                b0 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b1 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 1)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b2 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 2)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b3 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 3)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                k0 = tla.cmp(tla.arange(base + 0, dtype=tla.Int32), vis, "lt")
                k1 = tla.cmp(tla.arange(base + 64, dtype=tla.Int32), vis, "lt")
                k2 = tla.cmp(tla.arange(base + 128, dtype=tla.Int32), vis, "lt")
                k3 = tla.cmp(tla.arange(base + 192, dtype=tla.Int32), vis, "lt")
                u16ab = tla.where(
                    m_h_16,
                    tla.pack(b0, part=tla.RegPart.LOW),
                    tla.pack(b1, part=tla.RegPart.HIGH),
                )
                u16cd = tla.where(
                    m_h_16,
                    tla.pack(b2, part=tla.RegPart.LOW),
                    tla.pack(b3, part=tla.RegPart.HIGH),
                )
                uv = tla.where(
                    m_h_8,
                    tla.pack(u16ab, part=tla.RegPart.LOW),
                    tla.pack(u16cd, part=tla.RegPart.HIGH),
                )
                k01 = tla.bitwise_or(
                    tla.pack(k0, part=tla.RegPart.LOW),
                    tla.pack(k1, part=tla.RegPart.HIGH),
                )
                k23 = tla.bitwise_or(
                    tla.pack(k2, part=tla.RegPart.LOW),
                    tla.pack(k3, part=tla.RegPart.HIGH),
                )
                k_all = tla.bitwise_or(
                    tla.pack(k01, part=tla.RegPart.LOW),
                    tla.pack(k23, part=tla.RegPart.HIGH),
                )
                hist_lo = tla.histograms(
                    uv,
                    hist_lo,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN0,
                        type=tla.params.HistogramsType.FREQUENCY,
                    ),
                    mask=k_all,
                )
                hist_hi = tla.histograms(
                    uv,
                    hist_hi,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN1,
                        type=tla.params.HistogramsType.FREQUENCY,
                    ),
                    mask=k_all,
                )
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
        if b == 0:
            hm0.unlock(pipe=tla.pipes.VECTOR)
        else:
            hm1.unlock(pipe=tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        tt = tla.arch.thread_idx()[0]
        hist32_t[tt] = hist32_t[tt] + hist16_t[tt].to(tla.Int32)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_collect_simd(
    seg_t,
    row_t,
    cand_v_t,
    cand_i_t,
    base_t,
    sc_t,
    vis,
    thr_v,
    SEG: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    preloaded=False,
):
    """SIMD compaction of row_t[0:vis] elements > thr_v into cand_v/cand_i.

    The segment buffer holds two SEG-sized halves.  Each iteration prefetches
    the next segment into the free half (MTE2) while the current half is
    compared, squeezed and scattered (VECTOR); the two halves are owned through
    one mutex each, so the copy and the compaction overlap instead of being
    separated by a full ``pipe_barrier``.

    Per 64-lane chunk: mask -> squeeze compacts the kept lanes to the front,
    the compaction is written at base+lane under a lane < n mask, and base
    advances by the chunk's kept count.  ``sc_t[20]`` receives the total count
    (which may exceed CAP; the list itself keeps the first CAP entries).
    """
    GRP = SEG // 64
    m_seg0 = tla.mutex(resource="li_col_seg0", id=14)
    m_seg1 = tla.mutex(resource="li_col_seg1", id=15)
    with tla.vec.func(mode="simd"):
        tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(tla.full(0, tla.Int32))
    tla.pipe_barrier(tla.pipes.ALL)
    nseg = (vis + SEG - 1) // SEG
    # Prime buffer 0 with the first segment unless the caller already staged it
    # (the histogram pass reads the same first segment and shares the copy).
    if preloaded == 0:
        m_seg0.lock(pipe=tla.pipes.MTE2)
        tla.copy(
            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(0)),
        )
        m_seg0.unlock(pipe=tla.pipes.MTE2)
    for seg in tla.range(0, nseg, 1):
        b = seg % 2
        nb = 1 - b
        if seg + 1 < nseg:
            if nb == 0:
                m_seg0.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg + 1)),
                )
                m_seg0.unlock(pipe=tla.pipes.MTE2)
            else:
                m_seg1.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(1)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg + 1)),
                )
                m_seg1.unlock(pipe=tla.pipes.MTE2)
        groups = (vis - seg * SEG + 63) // 64
        if groups > GRP:
            groups = GRP
        if b == 0:
            m_seg0.lock(pipe=tla.pipes.VECTOR)
        else:
            m_seg1.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            base = tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).load()
            lane = tla.arange(0, dtype=tla.Int32)
            zi = tla.full(0, tla.Int32)
            one = tla.full(1, tla.Int32)
            m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            # Full 64-lane groups need no idx<vis guard: the tail group (at
            # most one per segment) is the only one that can cross vis.
            nfull = (vis - seg * SEG) // 64
            if nfull > groups:
                nfull = groups
            for g in tla.range(0, nfull, 1):
                i0 = seg * SEG + g * 64
                x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(b * GRP + g)).load()
                idx = tla.arange(i0, dtype=tla.Int32)
                m = tla.cmp(x, thr_v, "gt")
                pv = tla.squeeze(x, m)
                pi = tla.squeeze(idx, m)
                ones = tla.add(zi, one, mask=m)
                cnt = ones.reduce(tla.ReductionOp.ADD, mask=m_all)
                nv = tla.full(cnt, tla.Int32)
                pos = tla.add(base, lane)
                keep = tla.bitwise_and(tla.cmp(lane, nv, "lt"), tla.cmp(pos, CAP, "lt"))
                tla.scatter(cand_v_t, pv, pos.bitcast(tla.UInt32), mask=keep)
                tla.scatter(cand_i_t, pi, pos.bitcast(tla.UInt32), mask=keep)
                base = tla.add(base, nv)
            for g_tail in tla.range(nfull, groups, 1):
                i0_tail = seg * SEG + g_tail * 64
                x_tail = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(b * GRP + g_tail)).load()
                idx_tail = tla.arange(i0_tail, dtype=tla.Int32)
                m_tail = tla.bitwise_and(tla.cmp(x_tail, thr_v, "gt"), tla.cmp(idx_tail, vis, "lt"))
                pv_tail = tla.squeeze(x_tail, m_tail)
                pi_tail = tla.squeeze(idx_tail, m_tail)
                ones_tail = tla.add(zi, one, mask=m_tail)
                cnt_tail = ones_tail.reduce(tla.ReductionOp.ADD, mask=m_all)
                nv_tail = tla.full(cnt_tail, tla.Int32)
                pos_tail = tla.add(base, lane)
                keep_tail = tla.bitwise_and(tla.cmp(lane, nv_tail, "lt"), tla.cmp(pos_tail, CAP, "lt"))
                tla.scatter(cand_v_t, pv_tail, pos_tail.bitcast(tla.UInt32), mask=keep_tail)
                tla.scatter(cand_i_t, pi_tail, pos_tail.bitcast(tla.UInt32), mask=keep_tail)
                base = tla.add(base, nv_tail)
            tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(base)
        if b == 0:
            m_seg0.unlock(pipe=tla.pipes.VECTOR)
        else:
            m_seg1.unlock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        if tla.arch.thread_idx()[0] == 0:
            sc_t[20] = base_t[0]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_collect(
    seg_t,
    row_t,
    cand_v_t,
    cand_i_t,
    cnt_t,
    sc_t,
    vis,
    thr_v,
    SEG: tla.Constexpr[int],
    SIMT: tla.Constexpr[int],
    MB: tla.Constexpr[int],
    MODE: tla.Constexpr[int] = 0,
):
    """Count all qualifying keys and store the bounded prefix in row order."""
    PER = SEG // SIMT
    nseg = (vis + SEG - 1) // SEG
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        t0 = tla.arch.thread_idx()[0]
        if t0 == 0:
            if tla.const_expr(MODE == 2):
                sc_t[16] = sc_t[20]
            else:
                sc_t[16] = 0
    tla.pipe_barrier(tla.pipes.ALL)
    for seg in tla.range(0, nseg, 1):
        tla.copy(
            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(seg % 2)),
            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
        )
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tid = tla.arch.thread_idx()[0]
            c = tla.Int32(0)
            for j in tla.range(0, PER, 1):
                i = seg * SEG + tid * PER + j
                if i < vis:
                    x = seg_t[(seg % 2) * SEG + tid * PER + j]
                    if tla.const_expr(MODE == 0):
                        keep = x >= thr_v
                    elif tla.const_expr(MODE == 1):
                        keep = x > thr_v
                    else:
                        keep = x == thr_v
                    if keep:
                        c = c + 1
            cnt_t[tid] = c
            tla.arch.sync_threads()
            cnt_t[256 + tid] = c
            tla.arch.sync_threads()
            for st in tla.range_constexpr(0, 8, 1):
                step = 1 << st
                v = tla.Int32(0)
                if tid >= step:
                    v = cnt_t[tid - step]
                tla.arch.sync_threads()
                cnt_t[tid] = cnt_t[tid] + v
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tid = tla.arch.thread_idx()[0]
            pos = sc_t[16] + cnt_t[tid] - cnt_t[256 + tid]
            for j2 in tla.range(0, PER, 1):
                i2 = seg * SEG + tid * PER + j2
                if i2 < vis:
                    x2 = seg_t[(seg % 2) * SEG + tid * PER + j2]
                    if tla.const_expr(MODE == 0):
                        keep = x2 >= thr_v
                    if tla.const_expr(MODE == 1):
                        keep = x2 > thr_v
                    if tla.const_expr(MODE == 2):
                        keep = x2 == thr_v
                    if keep:
                        if pos < MB:
                            cand_v_t[pos] = x2
                            cand_i_t[pos] = i2
                        pos = pos + 1
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            t1 = tla.arch.thread_idx()[0]
            if t1 == 0:
                sc_t[16] = sc_t[16] + cnt_t[SIMT - 1]
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        t2 = tla.arch.thread_idx()[0]
        if t2 == 0:
            sc_t[20] = sc_t[16]


@tla.jit
def _li_radix_accum(window_t, hist16_t, hist32_t, sc_t, valid, level: tla.Constexpr[int], CAP: tla.Constexpr[int]):
    """Accumulate one bounded value window into the int32 histogram."""
    ng = (valid + 255) // 256
    if ng > CAP // 256:
        ng = CAP // 256
    prefix0 = tla.Int32(0)
    if tla.const_expr(level > 0):
        prefix0 = sc_t[4]
    prefix1 = tla.Int32(0)
    if tla.const_expr(level > 1):
        prefix1 = sc_t[5]
    prefix2 = tla.Int32(0)
    if tla.const_expr(level > 2):
        prefix2 = sc_t[6]
    with tla.vec.func(mode="simd"):
        hist_lo = tla.full(0, tla.Int16)
        hist_hi = tla.full(0, tla.Int16)
        sign_i = tla.full(-2147483648, tla.Int32)  # 0x80000000
        ones_i = tla.full(-1, tla.Int32)  # 0xffffffff
        u255 = tla.full(255, tla.Int32)
        zero_f = tla.full(0.0, tla.Float32)
        m_h_16 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt16)
        m_h_8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        for g in tla.range(0, ng, 1):
            base = g * 256
            x0 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 0)).load()
            x1 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 1)).load()
            x2 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 2)).load()
            x3 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 3)).load()
            u0 = x0.bitcast(tla.Int32)
            u1 = x1.bitcast(tla.Int32)
            u2 = x2.bitcast(tla.Int32)
            u3 = x3.bitcast(tla.Int32)
            # Unsigned-monotone fp32 key: negatives -> ~u, non-negatives -> u | 0x80000000.
            # Bin order then equals float order at every radix level (the previous
            # signed-int32 key put all negative values above positive ones in the
            # 256-bin byte histogram, so any row whose k-th score was negative --
            # or whose candidate set mixed signs -- resolved a too-high threshold).
            k0 = tla.where(
                tla.cmp(x0, zero_f, "eq"),
                sign_i,
                tla.where(tla.cmp(x0, zero_f, "lt"), tla.bitwise_xor(u0, ones_i), tla.bitwise_or(u0, sign_i)),
            )
            k1 = tla.where(
                tla.cmp(x1, zero_f, "eq"),
                sign_i,
                tla.where(tla.cmp(x1, zero_f, "lt"), tla.bitwise_xor(u1, ones_i), tla.bitwise_or(u1, sign_i)),
            )
            k2 = tla.where(
                tla.cmp(x2, zero_f, "eq"),
                sign_i,
                tla.where(tla.cmp(x2, zero_f, "lt"), tla.bitwise_xor(u2, ones_i), tla.bitwise_or(u2, sign_i)),
            )
            k3 = tla.where(
                tla.cmp(x3, zero_f, "eq"),
                sign_i,
                tla.where(tla.cmp(x3, zero_f, "lt"), tla.bitwise_xor(u3, ones_i), tla.bitwise_or(u3, sign_i)),
            )
            t0 = tla.cmp(tla.arange(base + 0, dtype=tla.Int32), valid, "lt")
            t1 = tla.cmp(tla.arange(base + 64, dtype=tla.Int32), valid, "lt")
            t2 = tla.cmp(tla.arange(base + 128, dtype=tla.Int32), valid, "lt")
            t3 = tla.cmp(tla.arange(base + 192, dtype=tla.Int32), valid, "lt")
            if tla.const_expr(level == 0):
                kk0 = t0
                kk1 = t1
                kk2 = t2
                kk3 = t3
            elif tla.const_expr(level == 1):
                kk0 = tla.bitwise_and(t0, tla.cmp(tla.bitwise_and(tla.shift_right(k0, 24), u255), prefix0, "eq"))
                kk1 = tla.bitwise_and(t1, tla.cmp(tla.bitwise_and(tla.shift_right(k1, 24), u255), prefix0, "eq"))
                kk2 = tla.bitwise_and(t2, tla.cmp(tla.bitwise_and(tla.shift_right(k2, 24), u255), prefix0, "eq"))
                kk3 = tla.bitwise_and(t3, tla.cmp(tla.bitwise_and(tla.shift_right(k3, 24), u255), prefix0, "eq"))
            elif tla.const_expr(level == 2):
                e0 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k0, 24), u255), prefix0, "eq"),
                    tla.cmp(tla.bitwise_and(tla.shift_right(k0, 16), u255), prefix1, "eq"),
                )
                e1 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k1, 24), u255), prefix0, "eq"),
                    tla.cmp(tla.bitwise_and(tla.shift_right(k1, 16), u255), prefix1, "eq"),
                )
                e2 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k2, 24), u255), prefix0, "eq"),
                    tla.cmp(tla.bitwise_and(tla.shift_right(k2, 16), u255), prefix1, "eq"),
                )
                e3 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k3, 24), u255), prefix0, "eq"),
                    tla.cmp(tla.bitwise_and(tla.shift_right(k3, 16), u255), prefix1, "eq"),
                )
                kk0 = tla.bitwise_and(t0, e0)
                kk1 = tla.bitwise_and(t1, e1)
                kk2 = tla.bitwise_and(t2, e2)
                kk3 = tla.bitwise_and(t3, e3)
            else:
                e0 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k0, 24), u255), prefix0, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k0, 16), u255), prefix1, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k0, 8), u255), prefix2, "eq"),
                    ),
                )
                e1 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k1, 24), u255), prefix0, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k1, 16), u255), prefix1, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k1, 8), u255), prefix2, "eq"),
                    ),
                )
                e2 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k2, 24), u255), prefix0, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k2, 16), u255), prefix1, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k2, 8), u255), prefix2, "eq"),
                    ),
                )
                e3 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k3, 24), u255), prefix0, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k3, 16), u255), prefix1, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k3, 8), u255), prefix2, "eq"),
                    ),
                )
                kk0 = tla.bitwise_and(t0, e0)
                kk1 = tla.bitwise_and(t1, e1)
                kk2 = tla.bitwise_and(t2, e2)
                kk3 = tla.bitwise_and(t3, e3)
            shf = 24
            if tla.const_expr(level == 1):
                shf = 16
            if tla.const_expr(level == 2):
                shf = 8
            if tla.const_expr(level == 3):
                shf = 0
            uv = tla.where(
                m_h_8,
                tla.pack(
                    tla.where(
                        m_h_16,
                        tla.pack(tla.bitwise_and(tla.shift_right(k0, shf), u255), part=tla.RegPart.LOW),
                        tla.pack(tla.bitwise_and(tla.shift_right(k1, shf), u255), part=tla.RegPart.HIGH),
                    ),
                    part=tla.RegPart.LOW,
                ),
                tla.pack(
                    tla.where(
                        m_h_16,
                        tla.pack(tla.bitwise_and(tla.shift_right(k2, shf), u255), part=tla.RegPart.LOW),
                        tla.pack(tla.bitwise_and(tla.shift_right(k3, shf), u255), part=tla.RegPart.HIGH),
                    ),
                    part=tla.RegPart.HIGH,
                ),
            )
            k01 = tla.bitwise_or(tla.pack(kk0, part=tla.RegPart.LOW), tla.pack(kk1, part=tla.RegPart.HIGH))
            k23 = tla.bitwise_or(tla.pack(kk2, part=tla.RegPart.LOW), tla.pack(kk3, part=tla.RegPart.HIGH))
            k_all = tla.bitwise_or(tla.pack(k01, part=tla.RegPart.LOW), tla.pack(k23, part=tla.RegPart.HIGH))
            hist_lo = tla.histograms(
                uv,
                hist_lo,
                tla.params.HistogramsParams(
                    mode=tla.params.HistogramsBinType.BIN0,
                    type=tla.params.HistogramsType.FREQUENCY,
                ),
                mask=k_all,
            )
            hist_hi = tla.histograms(
                uv,
                hist_hi,
                tla.params.HistogramsParams(
                    mode=tla.params.HistogramsBinType.BIN1,
                    type=tla.params.HistogramsType.FREQUENCY,
                ),
                mask=k_all,
            )
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        tt = tla.arch.thread_idx()[0]
        hist32_t[tt] = hist32_t[tt] + hist16_t[tt].to(tla.Int32)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_radix_byte(
    window_t,
    seg_t,
    row_t,
    hist16_t,
    hist32_t,
    sh_t,
    sh2_t,
    sc_t,
    vis,
    level: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    STREAM: tla.Constexpr[bool],
    SHORT_SCAN: tla.Constexpr[bool] = False,
):
    """Select one byte over the complete candidate set."""
    _li_hist_zero(hist32_t)
    tla.pipe_barrier(tla.pipes.ALL)
    if tla.const_expr(STREAM):
        for seg in tla.range(0, (vis + CAP - 1) // CAP, 1):
            tla.copy(seg_t, tla.tile_view(row_t, tla.make_shape(CAP), tla.make_coord(seg)))
            tla.pipe_barrier(tla.pipes.ALL)
            valid = vis - seg * CAP
            if valid > CAP:
                valid = CAP
            _li_radix_accum(seg_t, hist16_t, hist32_t, sc_t, valid, level, CAP)
    else:
        _li_radix_accum(window_t, hist16_t, hist32_t, sc_t, sc_t[9], level, CAP)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        tt = tla.arch.thread_idx()[0]
        if tla.const_expr(SHORT_SCAN):
            _li_scan_short(hist32_t, sh_t, sh2_t, sc_t)
        else:
            _li_scan(hist32_t, sh_t, sh2_t, sc_t)
        tla.arch.sync_threads()
        if tt == 0:
            if level == 0:
                sc_t[4] = sc_t[0]
            if level == 1:
                sc_t[5] = sc_t[0]
            if level == 2:
                sc_t[6] = sc_t[0]
            if level == 3:
                sc_t[7] = sc_t[0]
            sc_t[1] = sc_t[1] - sc_t[2]
            sc_t[8] = sc_t[3]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_thr_from_bytes(sc_t, kf_t, prefix_bytes: tla.Constexpr[int] = 4):
    """Recombine the four key bytes into the threshold float (monotone-key inverse)."""
    with tla.vec.func(mode="simd"):
        b0r = tla.tile_view(sc_t, tla.make_shape(1), tla.make_coord(4)).load(
            params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        )
        b1r = tla.tile_view(sc_t, tla.make_shape(1), tla.make_coord(5)).load(
            params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        )
        b2r = tla.tile_view(sc_t, tla.make_shape(1), tla.make_coord(6)).load(
            params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        )
        b3r = tla.full(0, tla.Int32)
        if tla.const_expr(prefix_bytes == 4):
            b3r = tla.tile_view(sc_t, tla.make_shape(1), tla.make_coord(7)).load(
                params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            )
        kb = tla.bitwise_or(
            tla.bitwise_or(tla.shift_left(b0r, 24), tla.shift_left(b1r, 16)),
            tla.bitwise_or(tla.shift_left(b2r, 8), b3r),
        )
        # Inverse of the unsigned-monotone key: sign bit set -> non-negative value
        # (u = key & 0x7fffffff), otherwise negative value (u = ~key).
        ones_i = tla.full(-1, tla.Int32)
        mag_i = tla.full(2147483647, tla.Int32)
        zero_i = tla.full(0, tla.Int32)
        ub = tla.where(
            tla.cmp(kb, zero_i, "lt"),
            tla.bitwise_and(kb, mag_i),
            tla.bitwise_xor(kb, ones_i),
        )
        tla.tile_view(kf_t, tla.make_shape(64), tla.make_coord(0)).store(ub.bitcast(tla.Float32))
        if tla.const_expr(prefix_bytes == 3):
            upper_key = tla.bitwise_or(kb, tla.full(255, tla.Int32))
            upper_bits = tla.where(
                tla.cmp(upper_key, zero_i, "lt"),
                tla.bitwise_and(upper_key, mag_i),
                tla.bitwise_xor(upper_key, ones_i),
            )
            tla.tile_view(kf_t, tla.make_shape(64), tla.make_coord(1)).store(upper_bits.bitcast(tla.Float32))
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_row_queues(
    flags: tla.Tensor,
    band_n: tla.Tensor,
    failed: tla.Tensor,
    active: tla.Tensor,
    counts: tla.Tensor,
    rows: tla.Constexpr[int],
    need_active: tla.Constexpr[bool],
):
    """One fixed-capacity queue per vector block; no host-visible row counts."""
    with tla.vector():
        block = tla.arch.block_idx()
        nf = tla.Int32(0)
        na = tla.Int32(0)
        for row in tla.range(block, rows, tla.arch.block_num()):
            if flags[row] != 0:
                failed[block, nf] = row
                nf = nf + 1
            elif tla.const_expr(need_active):
                if band_n[row] > 0:
                    active[block, na] = row
                    na = na + 1
        counts[block, 0] = nf
        counts[block, 1] = na


@tla.kernel
def li_topk(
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

    seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    hist32 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh2 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    cand_v = tla.allocate(MB, f32, tla.AddressSpace.ub, 256)
    cand_i = tla.allocate(MB, i32, tla.AddressSpace.ub, 256)
    stage_v = tla.allocate(topk + 64, f32, tla.AddressSpace.ub, 256)
    stage_i = tla.allocate(topk + 64, i32, tla.AddressSpace.ub, 256)
    cnt = tla.allocate(1024, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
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

    with tla.vector():
        block = tla.arch.block_idx()
        for work in tla.range(0, work_n[block, 0], 1):
            r = work_ids[block, work]
            dt = tla.Int32(1)
            if tla.const_expr(check_dirty == 1):
                dt = dirty_t[r]
            if dt != 0:
                vis = row_vis[r]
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
                out_v = tla.make_tensor(
                    out_val.ptr + r * topk,
                    tla.make_layout(tla.make_shape(topk), tla.make_stride(1)),
                )
                tla.copy(
                    tla.tile_view(out_i, tla.make_shape(topk), tla.make_coord(0)),
                    tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)),
                )
                tla.copy(
                    tla.tile_view(out_v, tla.make_shape(topk), tla.make_coord(0)),
                    tla.tile_view(stage_v_t, tla.make_shape(topk), tla.make_coord(0)),
                )
                tla.pipe_barrier(tla.pipes.ALL)


# --- exact boundary refinement ------------------------------------------------
# The CPU golden's QK matmul is a sequential fp32 FMA chain per dot product
# (verified on the real GEMM shape and data, tools/qk_shape_check.py), while the
# cube MMAD reduces in a different order.  The two differ by 1-2 ulp, which flips
# TopK membership only for keys whose scores sit within a few ulp of the k-th
# value.  `li_exact` recomputes exactly those keys with the golden's order, so the
# second `li_topk` pass selects the golden's set.

_EPILOGUE_SOURCE = r"""
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
vector_float li_fma(vector_float a, vector_float b, vector_float c) {
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    return asc_fma(a, b, c, m);
}
"""


@tla.extern(source=_EPILOGUE_SOURCE)
def li_fma(
    a: tla.VectorSSA[tla.Float32],
    b: tla.VectorSSA[tla.Float32],
    c: tla.VectorSSA[tla.Float32],
) -> tla.VectorSSA[tla.Float32]: ...


@tla.jit
def _li_band_scan(
    seg_t,
    row_t,
    band_i_t,
    band_v_t,
    cnt_t,
    sc_t,
    hist16_t,
    hist32_t,
    vis,
    thr_v,
    seg,
    SEG: tla.Constexpr[int],
    SIMT: tla.Constexpr[int],
    BAND_MAX: tla.Constexpr[int],
    DELTA: tla.Constexpr[float],
):
    """Collect boundary keys in one aligned window."""
    PER = SEG // SIMT
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        t0 = tla.arch.thread_idx()[0]
        if t0 == 0:
            sc_t[16] = 0
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(
        tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(seg % 2)),
        tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
    )
    tla.pipe_barrier(tla.pipes.ALL)

    # SIMD zero-hit prefilter: count |x - thr| <= DELTA in this window with the
    # histograms unit, and only run the per-element scalar compaction when the
    # window actually holds matches (the band is a handful of keys per row).
    with tla.vec.func(mode="simd"):
        u8z = tla.full(0, tla.Int8).bitcast(tla.UInt8)
        hist_lo = tla.full(0, tla.Int16)
        for g in tla.range(0, SEG // 256, 1):
            c0 = (seg % 2) * (SEG // 64) + g * 4
            b0 = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 0)).load()
            b1 = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 1)).load()
            b2 = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 2)).load()
            b3 = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 3)).load()
            d0 = tla.sub(b0, thr_v)
            d1 = tla.sub(b1, thr_v)
            d2 = tla.sub(b2, thr_v)
            d3 = tla.sub(b3, thr_v)
            k0 = tla.bitwise_and(tla.cmp(d0, DELTA, "le"), tla.cmp(d0, 0.0 - DELTA, "ge"))
            k1 = tla.bitwise_and(tla.cmp(d1, DELTA, "le"), tla.cmp(d1, 0.0 - DELTA, "ge"))
            k2 = tla.bitwise_and(tla.cmp(d2, DELTA, "le"), tla.cmp(d2, 0.0 - DELTA, "ge"))
            k3 = tla.bitwise_and(tla.cmp(d3, DELTA, "le"), tla.cmp(d3, 0.0 - DELTA, "ge"))
            i0 = tla.arange(seg * SEG + g * 256 + 0, dtype=tla.Int32)
            i1 = tla.arange(seg * SEG + g * 256 + 64, dtype=tla.Int32)
            i2 = tla.arange(seg * SEG + g * 256 + 128, dtype=tla.Int32)
            i3 = tla.arange(seg * SEG + g * 256 + 192, dtype=tla.Int32)
            k0 = tla.bitwise_and(k0, tla.cmp(i0, vis, "lt"))
            k1 = tla.bitwise_and(k1, tla.cmp(i1, vis, "lt"))
            k2 = tla.bitwise_and(k2, tla.cmp(i2, vis, "lt"))
            k3 = tla.bitwise_and(k3, tla.cmp(i3, vis, "lt"))
            k01 = tla.bitwise_or(tla.pack(k0, part=tla.RegPart.LOW), tla.pack(k1, part=tla.RegPart.HIGH))
            k23 = tla.bitwise_or(tla.pack(k2, part=tla.RegPart.LOW), tla.pack(k3, part=tla.RegPart.HIGH))
            k_all = tla.bitwise_or(tla.pack(k01, part=tla.RegPart.LOW), tla.pack(k23, part=tla.RegPart.HIGH))
            hist_lo = tla.histograms(
                u8z,
                hist_lo,
                tla.params.HistogramsParams(
                    mode=tla.params.HistogramsBinType.BIN0,
                    type=tla.params.HistogramsType.FREQUENCY,
                ),
                mask=k_all,
            )
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        th = tla.arch.thread_idx()[0]
        if th == 0:
            sc_t[20] = hist16_t[0].to(tla.Int32)
    tla.pipe_barrier(tla.pipes.ALL)
    if sc_t[20] != 0:
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tid = tla.arch.thread_idx()[0]
            c = tla.Int32(0)
            for j in tla.range(0, PER, 1):
                i = seg * SEG + tid * PER + j
                if i < vis:
                    x = seg_t[(seg % 2) * SEG + tid * PER + j]
                    if x - thr_v <= DELTA:
                        if x - thr_v >= -DELTA:
                            c = c + 1
            cnt_t[tid] = c
            tla.arch.sync_threads()
            cnt_t[256 + tid] = c
            tla.arch.sync_threads()
            for st in tla.range_constexpr(0, 8, 1):
                step = 1 << st
                v = tla.Int32(0)
                if tid >= step:
                    v = cnt_t[tid - step]
                tla.arch.sync_threads()
                cnt_t[tid] = cnt_t[tid] + v
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tid = tla.arch.thread_idx()[0]
            pos = sc_t[16] + cnt_t[tid] - cnt_t[256 + tid]
            for j2 in tla.range(0, PER, 1):
                i2 = seg * SEG + tid * PER + j2
                if i2 < vis:
                    x2 = seg_t[(seg % 2) * SEG + tid * PER + j2]
                    if x2 - thr_v <= DELTA:
                        if x2 - thr_v >= -DELTA:
                            if pos < BAND_MAX:
                                band_v_t[pos] = x2
                                band_i_t[pos] = i2
                            pos = pos + 1
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            t1 = tla.arch.thread_idx()[0]
            if t1 == 0:
                sc_t[16] = sc_t[16] + cnt_t[SIMT - 1]
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            t2 = tla.arch.thread_idx()[0]
            if t2 == 0:
                sc_t[20] = sc_t[16]


@tla.kernel
def li_exact(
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
) -> None:
    SEG = band_max  # one scan window per band capacity keeps every match refinable
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    q64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    k64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    acc_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    wv_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    prod_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    band_i = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    band_v = tla.allocate(band_max, f32, tla.AddressSpace.ub, 256)
    cnt = tla.allocate(600, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
    hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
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

    with tla.vector():
        block = tla.arch.block_idx()
        for work in tla.range(0, work_n[block, 0], 1):
            r = work_ids[block, work]
            vis = row_vis[r]
            t = thr[r]
            row_t = tla.make_tensor(
                scores.ptr + r.to(tla.Int64) * tla.Int64(max_k_pad),
                tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
            )
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                ti = tla.arch.thread_idx()[0]
                if ti == 0:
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
                                vw = wf[r * n_head + tw]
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
                                        dirty_t[r] = tla.Int32(1)
                            tla.pipe_barrier(tla.pipes.ALL)


# --- bounded selection + exact boundary finish ------------------------------
# One pass over the score row picks the candidate bin (linear 256-bin
# histogram), a SIMD squeeze/scatter pass compacts the candidates into a
# bounded UB list, a 4-level byte radix selects the exact k-th among them, and
# the strict winners plus the (+/- delta) boundary band are emitted.  Rows whose
# candidate list or band would be truncated are flagged for the lossless
# full-row fallback (host dispatch).


@tla.kernel
def li_sel(
    scores: tla.Tensor,  # fp32 [rows, max_k_pad]
    row_vis: tla.Tensor,  # i32 [rows]
    row_range: tla.Tensor,  # f32 [rows, 2]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    thr: tla.Tensor,  # f32 [rows]
    flags: tla.Tensor,  # i32 [rows]
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capc: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    segn: tla.Constexpr[int],
    phase: tla.Constexpr[int] = 3,
    write_values: tla.Constexpr[bool] = True,
) -> None:
    SEG = segn
    SHORT_SCAN = topk <= 256 and SEG <= 4096
    HIST_SEG = min(SEG, 4096) if max_k_pad == 16384 and topk >= 512 else SEG
    HIST_STRIDE = 16
    SIMT = 256
    NPAD = (topk + 63) // 64
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    cand_v = tla.allocate(capc, f32, tla.AddressSpace.ub, 256)
    cand_i = tla.allocate(capc, i32, tla.AddressSpace.ub, 256)
    base_ub = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    stage_v = tla.allocate(topk + 64 if write_values else 64, f32, tla.AddressSpace.ub, 256)
    stage_i = tla.allocate(topk + 64, i32, tla.AddressSpace.ub, 256)
    bandi_ub = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    hist32 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh2 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    cnt = tla.allocate(128, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
    kf = tla.allocate(128, f32, tla.AddressSpace.ub, 256)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    cand_v_t = tla.make_tensor(cand_v, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    cand_i_t = tla.make_tensor(cand_i, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    base_t = tla.make_tensor(base_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    stage_v_t = tla.make_tensor(
        stage_v, tla.make_layout(tla.make_shape(topk + 64 if write_values else 64), tla.make_stride(1))
    )
    stage_i_t = tla.make_tensor(stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    bandi_t = tla.make_tensor(bandi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh_t = tla.make_tensor(sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh2_t = tla.make_tensor(sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    kf_t = tla.make_tensor(kf, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    vis_t = tla.make_tensor(row_vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    rr_t = tla.make_tensor(row_range.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    thr_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    fl_t = tla.make_tensor(flags.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))

    with tla.vector():
        for r in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            vis = vis_t[r]
            lo_v = rr_t[r, 0] - delta
            hi_v = rr_t[r, 1] + delta
            span = hi_v - lo_v
            row_t = tla.make_tensor(
                scores.ptr + r.to(tla.Int64) * tla.Int64(max_k_pad),
                tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
            )
            gm_oi = tla.make_tensor(out_idx.ptr + r * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
            gm_ov = tla.make_tensor(out_val.ptr + r * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
            gm_bi = tla.make_tensor(
                band_i.ptr + r.to(tla.Int64) * tla.Int64(band_max),
                tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)),
            )
            if vis <= topk:
                with tla.vec.func(mode="simd"):
                    neg1 = tla.full(-1, tla.Int32)
                    ninf = tla.full(float("-inf"), tla.Float32)
                    for p in tla.range_constexpr(0, NPAD, 1):
                        tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(neg1)
                        if tla.const_expr(write_values):
                            tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(ninf)
                tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    fl_t[r] = 0
                    bn_t[r] = 0
                    sn_t[r] = 0
                    thr_t[r] = tla.Float32(float("nan"))
            tla.pipe_barrier(tla.pipes.ALL)
            if vis <= topk:
                if vis > 0:
                    nseg = (vis + SEG - 1) // SEG
                    for seg in tla.range(0, nseg, 1):
                        tla.copy(
                            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simd"):
                            for g in tla.range_constexpr(0, NPAD, 1):
                                i0 = seg * SEG + g * 64
                                x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(g)).load()
                                idx = tla.arange(i0, dtype=tla.Int32)
                                m = tla.cmp(idx, vis, "lt")
                                if tla.const_expr(write_values):
                                    tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(g)).store(x, mask=m)
                                tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(g)).store(idx, mask=m)
                        tla.pipe_barrier(tla.pipes.ALL)
            else:
                if span <= 0.0:
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        if tla.arch.thread_idx()[0] == 0:
                            fl_t[r] = 3
                    tla.pipe_barrier(tla.pipes.ALL)
                sc_a = 255.0 / span
                d_v = span / 255.0
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    ti0 = tla.arch.thread_idx()[0]
                    if ti0 == 0:
                        sc_t[20] = topk
                        sc_t[9] = topk
                        sc_t[8] = topk
                nseg_h = (vis + HIST_SEG - 1) // HIST_SEG
                nsamp = (nseg_h + HIST_STRIDE - 1) // HIST_STRIDE
                visible_tail = vis - (nsamp - 1) * HIST_STRIDE * HIST_SEG
                if visible_tail > HIST_SEG:
                    visible_tail = HIST_SEG
                sample_n = (nsamp - 1) * HIST_SEG + visible_tail
                numerator = sample_n.to(tla.Int64) * tla.Int64(topk * 5)
                denominator = vis.to(tla.Int64) * tla.Int64(4)
                rank_s = (numerator // denominator).to(tla.Int32)
                if rank_s < 1:
                    rank_s = 1
                if rank_s > sample_n:
                    rank_s = sample_n
                tla.pipe_barrier(tla.pipes.ALL)
                # When the histogram samples exactly one segment, stage that
                # segment once and let both the histogram and the compaction
                # consume it (the collect's first segment is the same buffer).
                share_i = tla.Int32(0)
                if nseg_h <= HIST_STRIDE:
                    share_i = tla.Int32(1)
                if share_i != 0:
                    tla.copy(
                        tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                        tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                _li_hist_row_stride(
                    seg_t, row_t, hist16_t, hist32_t, vis, lo_v, sc_a, HIST_SEG, HIST_STRIDE, False, share_i
                )
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    ts = tla.arch.thread_idx()[0]
                    if ts == 0:
                        sc_t[1] = rank_s
                    tla.arch.sync_threads()
                    if tla.const_expr(SHORT_SCAN):
                        _li_scan_short(hist32_t, sh_t, sh2_t, sc_t)
                    else:
                        _li_scan(hist32_t, sh_t, sh2_t, sc_t)
                tla.pipe_barrier(tla.pipes.ALL)
                thr0 = lo_v + (sc_t[0].to(tla.Float32) - 0.5) * d_v
                if tla.const_expr(max_k_pad <= 16384 and topk > 64):
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        if tla.arch.thread_idx()[0] == 0:
                            sc_t[20] = 0
                    tla.pipe_barrier(tla.pipes.ALL)
                    for seg in tla.range(0, (vis + SEG - 1) // SEG, 1):
                        start = seg * SEG
                        take = vis - start
                        if take > SEG:
                            take = SEG
                        tla.copy(
                            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        li_compact_extent(
                            cand_v, cand_i, seg_ub, sc + 20, take.to(i32), tla.Int32(capc), start.to(i32), thr0.to(f32)
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                else:
                    _li_collect_simd(seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc, share_i)
                nc = sc_t[20]
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tf = tla.arch.thread_idx()[0]
                    if tf == 0:
                        if nc > capc:
                            fl_t[r] = 1
                        if nc < topk:
                            fl_t[r] = 4
                        sc_t[9] = nc
                        if sc_t[9] > capc:
                            sc_t[9] = capc
                        sc_t[8] = sc_t[9]
                        sc_t[1] = topk
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(phase >= 3):
                    for level1 in tla.range_constexpr(0, 3, 1):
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
                            level1,
                            capc,
                            False,
                            SHORT_SCAN,
                        )
                    _li_thr_from_bytes(sc_t, kf_t, 3)
                kth_lower = kf_t[0]
                kth_upper = kf_t[64]
                ncl = sc_t[9]
                with tla.vec.func(mode="simd"):
                    lane = tla.arange(0, dtype=i32)
                    zero = tla.full(0, i32)
                    one = tla.full(1, i32)
                    live = tla.full(ncl, i32)
                    m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=f32)
                    strict_base = tla.full(0, i32)
                    band_base = tla.full(0, i32)
                    for group in tla.range(0, (ncl + 63) // 64, 1):
                        x = tla.tile_view(cand_v_t, tla.make_shape(64), tla.make_coord(group)).load()
                        i = tla.tile_view(cand_i_t, tla.make_shape(64), tla.make_coord(group)).load()
                        valid = tla.cmp(tla.add(lane, group * 64), live, "lt")
                        upper_difference = tla.sub(x, kth_upper)
                        lower_difference = tla.sub(x, kth_lower)
                        strict = tla.bitwise_and(valid, tla.cmp(upper_difference, delta, "gt"))
                        band = tla.bitwise_and(
                            valid,
                            tla.bitwise_and(
                                tla.cmp(upper_difference, delta, "le"), tla.cmp(lower_difference, -delta, "ge")
                            ),
                        )
                        strict_count = tla.full(
                            tla.add(zero, one, mask=strict).reduce(tla.ReductionOp.ADD, mask=m_all), i32
                        )
                        band_count = tla.full(
                            tla.add(zero, one, mask=band).reduce(tla.ReductionOp.ADD, mask=m_all), i32
                        )
                        strict_pos = tla.add(strict_base, lane)
                        band_pos = tla.add(band_base, lane)
                        keep_strict = tla.bitwise_and(
                            tla.cmp(lane, strict_count, "lt"), tla.cmp(strict_pos, topk, "lt")
                        )
                        keep_band = tla.bitwise_and(tla.cmp(lane, band_count, "lt"), tla.cmp(band_pos, band_max, "lt"))
                        if tla.const_expr(write_values):
                            tla.scatter(
                                stage_v_t, tla.squeeze(x, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict
                            )
                        tla.scatter(stage_i_t, tla.squeeze(i, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                        tla.scatter(bandi_t, tla.squeeze(i, band), band_pos.bitcast(tla.UInt32), mask=keep_band)
                        strict_base = tla.add(strict_base, strict_count)
                        band_base = tla.add(band_base, band_count)
                    tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(0)).store(strict_base)
                    tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(1)).store(band_base)
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    if tla.arch.thread_idx()[0] == 0:
                        nstrict = cnt_t[0]
                        nband = cnt_t[64]
                        sn_t[r] = nstrict
                        bn_t[r] = nband
                        thr_t[r] = kth_lower
                        if kth_lower - thr0 <= delta:
                            fl_t[r] = 5
                        if nband > band_max:
                            fl_t[r] = 2
                        if nstrict + nband < topk:
                            fl_t[r] = 4
                tla.pipe_barrier(tla.pipes.ALL)
                inline_band = False
                if tla.const_expr(not write_values):
                    inline_band = cnt_t[0] + cnt_t[64] == topk and fl_t[r] == 0
                if inline_band:
                    # The full band fits exactly. Its order cannot change the
                    # TopK set and there is no requested score to recompute.
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        lead = tla.arch.thread_idx()[0]
                        nstrict_emit = cnt_t[0]
                        nband_emit = cnt_t[64]
                        for out_item in tla.range(lead, nband_emit, SIMT):
                            stage_i_t[nstrict_emit + out_item] = bandi_t[out_item]
                        if lead == 0:
                            bn_t[r] = 0
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    tla.copy(gm_bi, bandi_t)
            tla.copy(gm_oi, tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)))
            if tla.const_expr(write_values):
                tla.copy(gm_ov, tla.tile_view(stage_v_t, tla.make_shape(topk), tla.make_coord(0)))
            tla.pipe_barrier(tla.pipes.ALL)


_REFINE_KEY_CAST = r"""
#include "kernel_operator.h"
namespace Reg = AscendC::MicroAPI;
constexpr Reg::CastTrait key_widen = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

template <class T>
__simd_vf__ inline void li_widen_key(__ubuf__ float *output, __ubuf__ T *input) {
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (int32_t chunk = 0; chunk < 2; ++chunk) {
        Reg::RegTensor<T> key;
        Reg::RegTensor<float> wide;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(key, input + 64 * chunk);
        Reg::Cast<float, T, key_widen>(wide, key, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(output + 64 * chunk, wide, all);
    }
}

extern "C" __aicore__ __attribute__((always_inline))
void li_widen_key_bf16(__ubuf__ float *output, __ubuf__ bfloat16_t *input) {
    li_widen_key(output, input);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_widen_key_fp16(__ubuf__ float *output, __ubuf__ half *input) {
    li_widen_key(output, input);
}
"""


@tla.extern(source=_REFINE_KEY_CAST)
def li_widen_key_bf16(
    output: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    key: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(source=_REFINE_KEY_CAST)
def li_widen_key_fp16(
    output: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    key: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _li_refine_medium_row(
    q_t,
    k_t,
    k_ub,
    k32_t,
    k32_ub,
    k32_2d,
    q64_t,
    wv_t,
    prod_t,
    ex_t,
    bi_t,
    wf,
    key,
    oi_t,
    ov_t,
    r,
    nb,
    sn,
    kbase,
    n_head,
    head_dim,
    topk,
    compact_refine,
    write_values,
    local_output: tla.Constexpr[bool] = False,
):
    SIMT = 256
    f32 = tla.Float32
    dtype = key.ptr.dtype
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        tw = tla.arch.thread_idx()[0]
        if tla.const_expr(compact_refine):
            for ld in tla.range(tw, head_dim * n_head, SIMT):
                h = ld % n_head
                d = ld // n_head
                q64_t[d * 64 + h] = q_t[h * head_dim + d].to(f32)
        else:
            for ld in tla.range(tw, head_dim * 64, SIMT):
                h = ld % 64
                d = ld // 64
                x = tla.Float32(0.0)
                if h < n_head:
                    x = q_t[h * head_dim + d].to(f32)
                q64_t[ld] = x
        if tw < 64:
            vw = tla.Float32(0.0)
            if tw < n_head:
                vw = wf[r * n_head + tw].to(f32)
            wv_t[tw] = vw
    tla.pipe_barrier(tla.pipes.ALL)
    for jb in tla.range(0, nb, 1):
        kg = tla.make_tensor(
            key.ptr + (kbase + bi_t[jb]).to(tla.Int64) * tla.Int64(head_dim),
            tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)),
        )
        tla.copy(k_t, kg)
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(compact_refine and dtype == tla.BFloat16):
            li_widen_key_bf16(k32_ub, k_ub)
        elif tla.const_expr(compact_refine and dtype == tla.Float16):
            li_widen_key_fp16(k32_ub, k_ub)
        else:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tk = tla.arch.thread_idx()[0]
                for d2 in tla.range(tk, head_dim, SIMT):
                    k32_t[d2] = k_t[d2].to(f32)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            acc = tla.full(0.0, f32)
            for d3 in tla.range(0, head_dim, 1):
                av = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                bv = tla.tile_view(k32_2d, tla.make_shape(1, 1), tla.make_coord(0, d3)).load(
                    params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                )
                acc = li_fma(av, bv, acc)
            zero_f = tla.full(0.0, f32)
            m64, _ = tla.update_mask(64, f32)
            r64 = tla.max(acc, zero_f, mask=m64)
            w64 = tla.tile_view(wv_t, tla.make_shape(64), tla.make_coord(0)).load()
            p64 = tla.mul(r64, w64, mask=m64)
            tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(p64)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tr = tla.arch.thread_idx()[0]
            if tr == 0:
                a0 = tla.Float32(0.0)
                a1 = tla.Float32(0.0)
                if tla.const_expr(compact_refine):
                    for h in tla.range_constexpr(0, n_head // 2, 1):
                        a0 = a0 + prod_t[h]
                    for h2 in tla.range_constexpr(n_head // 2, n_head, 1):
                        a1 = a1 + prod_t[h2]
                else:
                    for h in tla.range(0, n_head // 2, 1):
                        a0 = a0 + prod_t[h]
                    for h2 in tla.range(n_head // 2, n_head, 1):
                        a1 = a1 + prod_t[h2]
                ex_t[jb] = a0 + a1
        tla.pipe_barrier(tla.pipes.ALL)
    # exact ranking of the band (value desc, index asc)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        ti = tla.arch.thread_idx()[0]
        for i in tla.range(ti, nb, SIMT):
            vi = ex_t[i]
            ii = bi_t[i]
            rk = tla.Int32(0)
            for j in tla.range(0, nb, 1):
                vj = ex_t[j]
                if vj > vi:
                    rk = rk + 1
                else:
                    if vj == vi:
                        if bi_t[j] < ii:
                            rk = rk + 1
            if sn + rk < topk:
                oi_t[(0 if local_output else r * topk) + sn + rk] = ii
                if tla.const_expr(write_values):
                    ov_t[r * topk + sn + rk] = vi
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_refine(
    q: tla.Tensor,  # input dtype [rows, n_head, head_dim]
    w: tla.Tensor,  # fp32 [rows, n_head]
    key: tla.Tensor,  # input dtype [krows, head_dim]  (single key head)
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    tko: tla.Tensor,  # i32 [ntiles]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    flags: tla.Tensor,
    work_ids: tla.Tensor,  # i32 [rows] compacted active rows (band_n>0, flags==0)
    work_n: tla.Tensor,  # i32 [1] active row count
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    write_values: tla.Constexpr[bool],
) -> None:
    """Recompute the boundary band with the golden's FMA order and rank it.

    The key has a single head, so the per-dim key value broadcasts to every
    head lane; the query row is transposed once per row with a strided gather.
    """
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32
    dtype = key.ptr.dtype

    q_ub = tla.allocate(n_head * head_dim, dtype, tla.AddressSpace.ub, 256)
    k_ub = tla.allocate(head_dim, dtype, tla.AddressSpace.ub, 256)
    k32_ub = tla.allocate(head_dim, f32, tla.AddressSpace.ub, 256)
    q64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    wv_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    prod_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    ex_ub = tla.allocate(band_max, f32, tla.AddressSpace.ub, 256)
    bi_ub = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    q_t = tla.make_tensor(q_ub, tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)))
    k_t = tla.make_tensor(k_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_t = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_2d = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(1, head_dim), tla.make_stride(head_dim, 1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ex_t = tla.make_tensor(ex_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    bi_t = tla.make_tensor(bi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    oi_t = tla.make_tensor(out_idx.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    ov_t = tla.make_tensor(out_val.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    with tla.vector():
        block = tla.arch.block_idx()
        for wi in tla.range(0, work_n[block, 1], 1):
            r = work_ids[block, wi]
            nb = bn_t[r]
            if nb > 0 and flags[r] == 0:
                sn = sn_t[r]
                kbase = tko_t[r // tile_rows]
                band_input = band_i.ptr + r.to(tla.Int64) * tla.Int64(band_max)
                if nb <= 64:
                    first_chunk = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
                    tla.copy(tla.tile_view(bi_t, tla.make_shape(64), tla.make_coord(0)), first_chunk)
                else:
                    gm_bi = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
                    tla.copy(bi_t, gm_bi)
                gm_q = tla.make_tensor(
                    q.ptr + r.to(tla.Int64) * tla.Int64(n_head * head_dim),
                    tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)),
                )
                tla.copy(q_t, gm_q)
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tw = tla.arch.thread_idx()[0]
                    for ld in tla.range(tw, head_dim * 64, SIMT):
                        h = ld % 64
                        d = ld // 64
                        x = tla.Float32(0.0)
                        if h < n_head:
                            x = q_t[h * head_dim + d].to(f32)
                        q64_t[ld] = x
                    if tw < 64:
                        vw = tla.Float32(0.0)
                        if tw < n_head:
                            vw = wf[r * n_head + tw].to(f32)
                        wv_t[tw] = vw
                tla.pipe_barrier(tla.pipes.ALL)
                for jb in tla.range(0, nb, 1):
                    kg = tla.make_tensor(
                        key.ptr + (kbase + bi_t[jb]).to(tla.Int64) * tla.Int64(head_dim),
                        tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)),
                    )
                    tla.copy(k_t, kg)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tk = tla.arch.thread_idx()[0]
                        for d2 in tla.range(tk, head_dim, SIMT):
                            k32_t[d2] = k_t[d2].to(f32)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        acc = tla.full(0.0, f32)
                        for d3 in tla.range(0, head_dim, 1):
                            av = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                            bv = tla.tile_view(k32_2d, tla.make_shape(1, 1), tla.make_coord(0, d3)).load(
                                params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                            )
                            acc = li_fma(av, bv, acc)
                        zero_f = tla.full(0.0, f32)
                        m64, _ = tla.update_mask(64, f32)
                        r64 = tla.max(acc, zero_f, mask=m64)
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
                            ex_t[jb] = a0 + a1
                    tla.pipe_barrier(tla.pipes.ALL)
                # exact ranking of the band (value desc, index asc)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    ti = tla.arch.thread_idx()[0]
                    for i in tla.range(ti, nb, SIMT):
                        vi = ex_t[i]
                        ii = bi_t[i]
                        rk = tla.Int32(0)
                        for j in tla.range(0, nb, 1):
                            vj = ex_t[j]
                            if vj > vi:
                                rk = rk + 1
                            else:
                                if vj == vi:
                                    if bi_t[j] < ii:
                                        rk = rk + 1
                        if sn + rk < topk:
                            oi_t[r * topk + sn + rk] = ii
                            if tla.const_expr(write_values):
                                ov_t[r * topk + sn + rk] = vi
                tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_refine_short_row(
    q_t,
    k_ub,
    k_t,
    k32_t,
    k32_2d,
    q64_t,
    wv_t,
    prod_t,
    ex_t,
    bi_t,
    wf,
    key,
    oi_t,
    ov_t,
    weight_base,
    out_base,
    nb,
    sn,
    kbase,
    n_head,
    head_dim,
    topk,
    write_values,
):
    SIMT = 256
    PACK = 2
    ACTIVE = min(64, PACK * n_head)
    f32 = tla.Float32
    i32 = tla.Int32
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        tw = tla.arch.thread_idx()[0]
        for ld in tla.range(tw, head_dim * ACTIVE, SIMT):
            h = ld % ACTIVE
            d = ld // ACTIVE
            q64_t[d * 64 + h] = q_t[(h % n_head) * head_dim + d].to(f32)
        if tw < 64:
            vw = tla.Float32(0.0)
            if tw < ACTIVE:
                vw = wf[weight_base + tw % n_head].to(f32)
            wv_t[tw] = vw
    tla.pipe_barrier(tla.pipes.ALL)
    for group in tla.range(0, (nb + PACK - 1) // PACK, 1):
        for slot in tla.range_constexpr(0, PACK, 1):
            jb = group * PACK + slot
            if jb < nb:
                tile = tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1))
                src = tla.make_tensor(key.ptr + (kbase + bi_t[jb]).to(tla.Int64) * tla.Int64(head_dim), tile)
                dst = tla.make_tensor(k_ub + slot * head_dim, tile)
                tla.copy(dst, src)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tk = tla.arch.thread_idx()[0]
            for kd in tla.range(tk, PACK * head_dim, SIMT):
                kvalue = tla.Float32(0.0)
                if group * PACK + kd // head_dim < nb:
                    kvalue = k_t[kd].to(f32)
                k32_t[kd] = kvalue
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            zero_f = tla.full(0.0, f32)
            acc = zero_f
            lanes = tla.arange(0, dtype=i32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            for dim in tla.range(0, head_dim, 1):
                av = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(dim)).load()
                bv = tla.tile_view(k32_2d, tla.make_shape(1, 1), tla.make_coord(0, dim)).load(params=brc)
                for pk in tla.range_constexpr(1, PACK, 1):
                    next_k = tla.tile_view(k32_2d, tla.make_shape(1, 1), tla.make_coord(pk, dim)).load(params=brc)
                    bv = tla.where(tla.cmp(lanes, pk * n_head, "ge"), next_k, bv)
                acc = li_fma(av, bv, acc)
            m64, _ = tla.update_mask(64, f32)
            relu = tla.max(acc, zero_f, mask=m64)
            w64 = tla.tile_view(wv_t, tla.make_shape(64), tla.make_coord(0)).load()
            product = tla.mul(relu, w64, mask=m64)
            tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(product)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            output_slot = tla.arch.thread_idx()[0]
            output_key = group * PACK + output_slot
            if output_slot < PACK and output_key < nb:
                head = output_slot * n_head
                total0 = tla.Float32(0.0)
                total1 = tla.Float32(0.0)
                for low_head in tla.range(0, n_head // 2, 1):
                    total0 = total0 + prod_t[head + low_head]
                for high_head in tla.range(n_head // 2, n_head, 1):
                    total1 = total1 + prod_t[head + high_head]
                ex_t[output_key] = total0 + total1
        tla.pipe_barrier(tla.pipes.ALL)
    # exact ranking of the band (value desc, index asc)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        ti = tla.arch.thread_idx()[0]
        for i in tla.range(ti, nb, SIMT):
            vi = ex_t[i]
            ii = bi_t[i]
            rk = tla.Int32(0)
            for j in tla.range(0, nb, 1):
                vj = ex_t[j]
                if vj > vi:
                    rk = rk + 1
                else:
                    if vj == vi:
                        if bi_t[j] < ii:
                            rk = rk + 1
            if sn + rk < topk:
                oi_t[out_base + sn + rk] = ii
                if tla.const_expr(write_values):
                    ov_t[out_base + sn + rk] = vi
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_refine_short_pair(
    q: tla.Tensor,  # input dtype [rows, n_head, head_dim]
    w: tla.Tensor,  # fp32 [rows, n_head]
    key: tla.Tensor,  # input dtype [krows, head_dim]  (single key head)
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    tko: tla.Tensor,  # i32 [ntiles]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    flags: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    write_values: tla.Constexpr[bool],
) -> None:
    """Recompute the boundary band with the golden's FMA order and rank it.

    The key has a single head, so the per-dim key value broadcasts to every
    head lane; the query row is transposed once per row with a strided gather.
    """
    PACK = 2
    f32 = tla.Float32
    i32 = tla.Int32
    dtype = key.ptr.dtype

    q_ub = tla.allocate(n_head * head_dim, dtype, tla.AddressSpace.ub, 256)
    k_ub = tla.allocate(PACK * head_dim, dtype, tla.AddressSpace.ub, 256)
    k32_ub = tla.allocate(PACK * head_dim, f32, tla.AddressSpace.ub, 256)
    q64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    wv_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    prod_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    ex_ub = tla.allocate(band_max, f32, tla.AddressSpace.ub, 256)
    bi_ub = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    q_t = tla.make_tensor(q_ub, tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)))
    k_t = tla.make_tensor(k_ub, tla.make_layout(tla.make_shape(PACK * head_dim), tla.make_stride(1)))
    k32_t = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(PACK * head_dim), tla.make_stride(1)))
    k32_2d = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(PACK, head_dim), tla.make_stride(head_dim, 1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ex_t = tla.make_tensor(ex_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    bi_t = tla.make_tensor(bi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    oi_t = tla.make_tensor(out_idx.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    ov_t = tla.make_tensor(out_val.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    with tla.vector():
        for r in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            nb = bn_t[r]
            if nb > 0 and flags[r] == 0:
                sn = sn_t[r]
                kbase = tko_t[r // tile_rows]
                band_input = band_i.ptr + r.to(tla.Int64) * tla.Int64(band_max)
                if nb <= 64:
                    first_chunk = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
                    tla.copy(tla.tile_view(bi_t, tla.make_shape(64), tla.make_coord(0)), first_chunk)
                else:
                    gm_bi = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
                    tla.copy(bi_t, gm_bi)
                gm_q = tla.make_tensor(
                    q.ptr + r.to(tla.Int64) * tla.Int64(n_head * head_dim),
                    tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)),
                )
                tla.copy(q_t, gm_q)
                tla.pipe_barrier(tla.pipes.ALL)
                _li_refine_short_row(
                    q_t,
                    k_ub,
                    k_t,
                    k32_t,
                    k32_2d,
                    q64_t,
                    wv_t,
                    prod_t,
                    ex_t,
                    bi_t,
                    wf,
                    key,
                    oi_t,
                    ov_t,
                    r * n_head,
                    r * topk,
                    nb,
                    sn,
                    kbase,
                    n_head,
                    head_dim,
                    topk,
                    write_values,
                )


@tla.kernel
def li_visible_indices(
    row_vis: tla.Tensor,
    out: tla.Tensor,
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    consecutive: tla.Constexpr[bool] = False,
) -> None:
    """Emit every visible index in ascending order and fill unused slots."""
    i32 = tla.Int32
    tile = tla.allocate(topk, i32, tla.AddressSpace.ub, 256)
    layout = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    tile_t = tla.make_tensor(tile, layout)
    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            vis = row + 1 if consecutive else row_vis[row]
            with tla.vec.func(mode="simd"):
                pad = tla.full(-1, i32)
                lim = tla.full(vis, i32)
                for group in tla.range(0, topk // 64, 1):
                    idx = tla.arange(group * 64, dtype=i32)
                    valid = tla.cmp(idx, lim, "lt")
                    tla.tile_view(tile_t, tla.make_shape(64), tla.make_coord(group)).store(tla.where(valid, idx, pad))
            tla.pipe_barrier(tla.pipes.ALL)
            dst = tla.make_tensor(out.ptr + row.to(tla.Int64) * tla.Int64(topk), layout)
            tla.copy(dst, tile_t)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_drop_unique_min(
    scores: tla.Tensor, indices: tla.Tensor, status: tla.Tensor, topk: tla.Constexpr[int], delta: tla.Constexpr[float]
) -> None:
    """Select all except a safely separated minimum for an index-only tail row."""
    scale = (topk + 64) // 64 * 64
    f32 = tla.Float32
    i32 = tla.Int32
    block = tla.allocate(scale, f32, tla.AddressSpace.ub, 256)
    result = tla.allocate(topk, i32, tla.AddressSpace.ub, 256)
    count_ub = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    in_layout = tla.make_layout(tla.make_shape(scale), tla.make_stride(1))
    out_layout = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    block_t = tla.make_tensor(block, in_layout)
    out_t = tla.make_tensor(result, out_layout)
    count_t = tla.make_tensor(count_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    with tla.vector():
        tla.copy(block_t, tla.make_tensor(scores.ptr, in_layout))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            inf = tla.full(float("inf"), f32)
            minima = inf
            upper = tla.full(topk + 1, i32)
            zero = tla.full(0, i32)
            one = tla.full(1, i32)
            neg = tla.full(-1, i32)
            all32 = tla.create_mask(pattern=tla.mask.ALL, dtype=f32)
            for tile in tla.range(0, scale // 64, 1):
                idx_a = tla.arange(tile * 64, dtype=i32)
                val_a = tla.tile_view(block_t, tla.make_shape(64), tla.make_coord(tile)).load()
                va = tla.where(tla.cmp(idx_a, upper, "lt"), val_a, inf)
                minima = tla.min(minima, va)
            minimum = tla.full(minima.reduce(tla.ReductionOp.MIN, mask=all32), f32)

            counts = zero
            located = neg
            for group in tla.range(0, scale // 64, 1):
                idx_b = tla.arange(group * 64, dtype=i32)
                val_b = tla.tile_view(block_t, tla.make_shape(64), tla.make_coord(group)).load()
                near = tla.bitwise_and(tla.cmp(idx_b, upper, "lt"), tla.cmp(tla.sub(val_b, minimum), delta * 2.0, "le"))
                located = tla.max(located, tla.where(near, idx_b, neg))
                counts = tla.add(counts, tla.add(zero, one, mask=near))
            count32 = tla.full(counts.reduce(tla.ReductionOp.ADD, mask=all32), i32)
            reject = tla.full(located.reduce(tla.ReductionOp.MAX, mask=all32), i32)
            tla.tile_view(count_t, tla.make_shape(64), tla.make_coord(0)).store(count32)
            for out_group in tla.range(0, topk // 64, 1):
                idx_out = tla.arange(out_group * 64, dtype=i32)
                actual = tla.where(tla.cmp(idx_out, reject, "ge"), tla.add(idx_out, one), idx_out)
                tla.tile_view(out_t, tla.make_shape(64), tla.make_coord(out_group)).store(actual)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(tla.make_tensor(indices.ptr, out_layout), out_t)
        with tla.vec.func(mode="simt", thread_block_dim=256):
            if tla.arch.thread_idx()[0] == 0:
                status[0] = count_t[0]
        tla.pipe_barrier(tla.pipes.ALL)


_NATIVE_COMPACTION = r"""
#include "kernel_operator.h"

namespace Reg = AscendC::MicroAPI;
using AscendC::CMPMODE;

template <typename Out>
__simd_vf__ inline void li_pack_vf(__ubuf__ Out *output, __ubuf__ float *input,
                                  uint32_t valid, int32_t groups, int32_t first_index,
                                  float cutoff) {
    Reg::RegTensor<float> threshold;
    Reg::Duplicate(threshold, cutoff);
    Reg::UnalignRegForStore out_align;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<float> score;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(valid);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(score, input + 64 * group);
        Reg::Compare<float, CMPMODE::GT>(keep, score, threshold, live);
        Reg::RegTensor<Out> packed;
        if constexpr (__is_same(Out, float)) {
            Reg::Squeeze<float, Reg::GatherMaskMode::STORE_REG>(packed, score, keep);
        } else {
            Reg::RegTensor<int32_t> positions;
            Reg::Arange(positions, first_index + 64 * group);
            Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, positions, keep);
        }
        Reg::StoreUnAlign<Out, Reg::PostLiteral::POST_MODE_UPDATE>(output, packed, out_align);
    }
    Reg::StoreUnAlignPost(output, out_align);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_compact_extent(__ubuf__ float *out_values, __ubuf__ int32_t *out_indices,
                       __ubuf__ float *source, __ubuf__ int32_t *count,
                       int32_t elements, int32_t capacity, int32_t first_index,
                       float cutoff) {
    int32_t offset = 0;
    int32_t written = count[0];
    while (offset < elements && written <= capacity) {
        int32_t take = elements - offset;
        int32_t room = capacity - written;
        if (take > room) {
            take = room / 64 * 64;
            if (take == 0) {
                // The exact fallback handles a list that may no longer fit.
                count[0] = capacity + 1;
                return;
            }
        }
        li_pack_vf(out_values + written, source + offset,
                   static_cast<uint32_t>(take), (take + 63) / 64,
                   first_index + offset, cutoff);
        pipe_barrier(PIPE_ALL);
        int32_t added = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(float);
        li_pack_vf(out_indices + written, source + offset,
                   static_cast<uint32_t>(take), (take + 63) / 64,
                   first_index + offset, cutoff);
        pipe_barrier(PIPE_ALL);
        written += added;
        offset += take;
    }
    count[0] = written;
}
"""


@tla.extern(source=_NATIVE_COMPACTION)
def li_compact_extent(
    out_values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out_indices: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    source: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    elements: tla.Int32,
    capacity: tla.Int32,
    first_index: tla.Int32,
    cutoff: tla.Float32,
) -> None: ...


_NATIVE_SHORT_SELECT = (
    _NATIVE_COMPACTION
    + r"""
#include "c_api/asc_simd.h"
#include "c_api/vector_compute/compute/vector_sort.h"

__simd_vf__ inline void li_copy_sort_words(__ubuf__ int32_t *output,
                                           __ubuf__ int32_t *input,
                                           uint32_t valid, int32_t groups) {
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<int32_t> words;
        Reg::MaskReg live = Reg::UpdateMask<int32_t>(valid);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(words, input + 64 * group);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(output + 64 * group, words, live);
    }
}

static __aicore__ inline __ubuf__ float *merge_prefix(
    __ubuf__ int32_t *a, __ubuf__ int32_t *b, __ubuf__ float *values,
    __ubuf__ int32_t *ids, int32_t span, int32_t &tail, int32_t &parity) {
    auto *first = reinterpret_cast<__ubuf__ float *>(a);
    auto *second = reinterpret_cast<__ubuf__ float *>(b);
    int32_t groups = span / 32;
    int32_t width = 32;
    tail = 32;
    parity = 0;
    asc_bitsort(first, values, reinterpret_cast<__ubuf__ uint32_t *>(ids), groups);
    pipe_barrier(PIPE_ALL);
    while (groups > 1) {
        int32_t keep = width < 96 ? width : 96;
        int32_t new_stride = 4 * keep;
        int32_t next_groups = (groups + 3) / 4;
        int32_t next_tail = 0;
        auto *source = parity == 0 ? first : second;
        auto *target = parity == 0 ? second : first;
        for (int32_t p = 0; p < next_groups; ++p) {
            __ubuf__ float *parts[4] = {source, source, source, source};
            uint16_t length[4] = {0, 0, 0, 0};
            uint8_t active = 0;
            int32_t output_count = 0;
            for (int32_t slot = 0; slot < 4; ++slot) {
                int32_t child = p * 4 + slot;
                if (child < groups) {
                    parts[slot] = source + 2 * child * width;
                    length[slot] = (child == groups - 1 && tail < keep) ? tail : keep;
                    active |= static_cast<uint8_t>(1u << slot);
                    output_count += length[slot];
                }
            }
            auto *out = target + 2 * p * new_stride;
            if (active == 1) {
                auto *out_words = reinterpret_cast<__ubuf__ int32_t *>(out);
                auto *in_words = reinterpret_cast<__ubuf__ int32_t *>(parts[0]);
                uint32_t words = 2 * output_count;
                li_copy_sort_words(out_words, in_words, words, (words + 63) / 64);
            } else {
                asc_mrgsort4(out, parts, 1, length[0], length[1], length[2], length[3],
                             false, active);
            }
            next_tail = output_count;
        }
        pipe_barrier(PIPE_ALL);
        groups = next_groups;
        width = new_stride;
        tail = next_tail;
        parity ^= 1;
    }
    return parity == 0 ? first : second;
}

__simd_vf__ inline void li_gather_short(__ubuf__ float *out,
                                       __ubuf__ float *scores,
                                       __ubuf__ uint32_t *indices,
                                       uint32_t valid) {
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t full_groups = valid / 64;
    for (uint32_t group = 0; group < full_groups; ++group) {
        Reg::RegTensor<uint32_t> positions;
        Reg::RegTensor<float> selected;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(positions, indices + 64 * group);
        Reg::Gather(selected, scores, positions, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(out + 64 * group, selected, all);
    }
    uint32_t trailing = valid % 64;
    if (trailing != 0) {
        Reg::RegTensor<uint32_t> positions, zero;
        Reg::RegTensor<float> selected, bottom;
        Reg::Duplicate(zero, 0);
        Reg::Duplicate(bottom, -__builtin_inff());
        Reg::MaskReg live = Reg::UpdateMask<float>(trailing);
        auto *tail_indices = indices + 64 * full_groups;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(positions, tail_indices);
        Reg::Gather(selected, scores, positions, live);
        Reg::Select(selected, selected, bottom, live);
        Reg::Select(positions, positions, zero, live);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(out + 64 * full_groups, selected, all);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM>(tail_indices, positions, all);
    }
}

__simd_vf__ inline void li_seed_short_sort(__ubuf__ float *values, __ubuf__ int32_t *indices,
                                          uint32_t actual, int32_t groups) {
    Reg::MaskReg lanes = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<int32_t> seq;
        Reg::Arange(seq, 64 * group);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(indices + 64 * group, seq, lanes);
    }
    uint32_t trailing = actual % 64;
    if (trailing) {
        Reg::RegTensor<float> vals;
        Reg::RegTensor<float> pad;
        Reg::RegTensor<float> safe_values;
        auto *last = values + 64 * (groups - 1);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(vals, last);
        Reg::Duplicate(pad, -__builtin_inff());
        Reg::MaskReg valid = Reg::UpdateMask<float>(trailing);
        Reg::Select(safe_values, vals, pad, valid);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(last, safe_values, lanes);
    }
}

__simd_vf__ inline void li_propose_short_groups(__ubuf__ float *output, __ubuf__ float *scores,
                                                 uint32_t group_width) {
    Reg::RegTensor<float> proposal;
    Reg::Duplicate(proposal, __builtin_inff());
    uint32_t take = group_width;
    uint32_t scalar = 1;
    Reg::MaskReg group_mask = Reg::UpdateMask<float>(take);
    Reg::MaskReg one = Reg::UpdateMask<float>(scalar);
    for (int32_t group = 0; group < 8; ++group) {
        Reg::RegTensor<float> values, maximum;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(values, scores + group * group_width);
        Reg::Reduce<Reg::ReduceType::MAX, float, float>(maximum, values, group_mask);
        Reg::Min(proposal, proposal, maximum, one);
    }
    Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(output, proposal, one);
}

__simd_vf__ inline void li_export_short_indices(__ubuf__ int32_t *output,
                                                 __ubuf__ int32_t *pairs,
                                                 uint32_t count) {
    Reg::RegTensor<int32_t> values, positions;
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_DINTLV_B32>(values, positions, pairs);
    Reg::MaskReg live = Reg::UpdateMask<int32_t>(count);
    Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(output, positions, live);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_merge_short(__ubuf__ int32_t *a, __ubuf__ int32_t *b,
                    __ubuf__ float *values, __ubuf__ int32_t *ids,
                    __ubuf__ float *compact_values,
                    __ubuf__ int32_t *meta, int32_t span, int32_t valid, int32_t k,
                    float delta, float range_low, float range_high) {
    int32_t tail = 0;
    int32_t parity = 0;
    __ubuf__ float *result = nullptr;
    if (valid >= 768) {
        constexpr int32_t sample = 128;
        constexpr int32_t compact_capacity = 512;
        const bool has_range = range_high > range_low;
        const bool rank_proposal = k == 64 && !has_range;
        float quick = range_low + 0.66f * (range_high - range_low);
        float retry_cutoff = quick;
        if (rank_proposal) {
            li_seed_short_sort(values, ids, sample, sample / 64);
            pipe_barrier(PIPE_ALL);
            auto *sample_ranked = merge_prefix(a, b, values, ids, sample, tail, parity);
            int32_t rank = (2 * k * sample + valid - 1) / valid;
            int32_t retry_rank = rank * 2 < sample ? rank * 2 : sample;
            quick = sample_ranked[2 * (rank - 1)];
            // The initial compaction and merge overwrite a/b.
            retry_cutoff = sample_ranked[2 * (retry_rank - 1)];
        } else if (!has_range) {
            auto *proposal_out = reinterpret_cast<__ubuf__ float *>(meta) + 8;
            li_propose_short_groups(proposal_out, values, valid < 1280 ? 16 : 24);
            pipe_barrier(PIPE_ALL);
            quick = *proposal_out;
        }
        for (int32_t attempt = 0; attempt < 2 && result == nullptr; ++attempt) {
            float proposal = quick;
            if (attempt != 0) {
                if (rank_proposal) {
                    proposal = retry_cutoff;
                } else {
                    li_seed_short_sort(values, ids, sample, sample / 64);
                    pipe_barrier(PIPE_ALL);
                    auto *sample_ranked = merge_prefix(a, b, values, ids, sample, tail, parity);
                    int32_t rank = (2 * k * sample + valid - 1) / valid;
                    proposal = sample_ranked[2 * (rank - 1)];
                }
            }
            li_pack_vf<int32_t>(b, values, static_cast<uint32_t>(valid),
                                (valid + 63) / 64, 0, proposal);
            pipe_barrier(PIPE_ALL);
            int32_t selected = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
            if (selected > k && selected <= compact_capacity) {
                int32_t groups = (selected + 63) / 64;
                int32_t padded = groups * 64;
                li_gather_short(compact_values, values, reinterpret_cast<__ubuf__ uint32_t *>(b),
                                static_cast<uint32_t>(selected));
                pipe_barrier(PIPE_ALL);
                auto *candidate = merge_prefix(a, b, compact_values, b, padded, tail, parity);
                if (candidate[2 * (k - 1)] - proposal > 2.0f * delta) {
                    result = candidate;
                    valid = selected;
                }
            }
        }
    }
    if (result == nullptr) {
        li_seed_short_sort(values, ids, valid, span / 64);
        pipe_barrier(PIPE_ALL);
        result = merge_prefix(a, b, values, ids, span, tail, parity);
    }
    meta[0] = parity;
    float threshold = result[2 * (k - 1)];
    if (tail > k && threshold - result[2 * k] > 2.0f * delta) {
        meta[1] = 0;
        meta[2] = k;
        meta[3] = 0;
        li_export_short_indices(ids, reinterpret_cast<__ubuf__ int32_t *>(result), k);
        pipe_barrier(PIPE_ALL);
        return;
    }
    int32_t prefix = tail;
    if (prefix > 96) prefix = 96;
    if (prefix > valid) prefix = valid;
    int32_t strict = 0;
    int32_t strict_limit = k;
    while (strict < strict_limit) {
        int32_t mid = (strict + strict_limit) / 2;
        if (result[2 * mid] - threshold > delta) strict = mid + 1;
        else strict_limit = mid;
    }
    int32_t end = k < prefix ? k : prefix;
    int32_t end_limit = prefix;
    while (end < end_limit) {
        int32_t mid = (end + end_limit) / 2;
        if (result[2 * mid] - threshold >= -delta) end = mid + 1;
        else end_limit = mid;
    }
    if (end < k || (end == prefix && prefix < valid)) {
        meta[1] = 4;
        meta[2] = 0;
        meta[3] = 0;
    } else if (end == k) {
        meta[1] = 0;
        meta[2] = k;
        meta[3] = 0;
        li_export_short_indices(ids, reinterpret_cast<__ubuf__ int32_t *>(result), k);
        pipe_barrier(PIPE_ALL);
    } else {
        meta[1] = 1;
        meta[2] = strict;
        meta[3] = end - strict;
    }
}
"""
)


@tla.extern(source=_NATIVE_SHORT_SELECT)
def li_merge_short(
    a: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    b: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    compact_values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    meta: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    span: tla.Int32,
    valid: tla.Int32,
    k: tla.Int32,
    delta: tla.Float32,
    range_low: tla.Float32,
    range_high: tla.Float32,
) -> None: ...


@tla.kernel
def li_sel_short_native(
    scores: tla.Tensor,
    row_vis: tla.Tensor,
    indices: tla.Tensor,
    ranges: tla.Tensor,
    flags: tla.Tensor,
    band_i: tla.Tensor,
    band_n: tla.Tensor,
    strict_n: tla.Tensor,
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    span: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
) -> None:
    """Short TopK using CANN score/index primitives with exact fallback on a close cutoff."""
    i32 = tla.Int32
    f32 = tla.Float32
    pairs = 2 * (span + 512)
    values = tla.allocate(span, f32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(span, i32, tla.AddressSpace.ub, 256)
    work_a = tla.allocate(pairs, i32, tla.AddressSpace.ub, 256)
    work_b = tla.allocate(pairs, i32, tla.AddressSpace.ub, 256)
    shortlisted_values = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
    metadata = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    row_layout = tla.make_layout(tla.make_shape(span), tla.make_stride(1))
    pair_layout = tla.make_layout(tla.make_shape(pairs), tla.make_stride(1))
    val_t = tla.make_tensor(values, row_layout)
    ids_t = tla.make_tensor(ids, row_layout)
    pair_a = tla.make_tensor(work_a, pair_layout)
    pair_b = tla.make_tensor(work_b, pair_layout)
    dense_l = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    dense_ids = tla.make_tensor(ids, dense_l)
    meta_t = tla.make_tensor(metadata, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    output = tla.make_tensor(indices.ptr, tla.make_layout(tla.make_shape(rows * topk), tla.make_stride(1)))
    bounds = tla.make_tensor(ranges.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    band_out = tla.make_tensor(
        band_i.ptr, tla.make_layout(tla.make_shape(rows, band_max), tla.make_stride(band_max, 1))
    )
    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            valid = row_vis[row]
            if valid <= topk:
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tid0 = tla.arch.thread_idx()[0]
                    if tid0 == 0:
                        flags[row] = 0
                        band_n[row] = 0
                        strict_n[row] = 0
                    for slot0 in tla.range(tid0, topk, 256):
                        value = tla.Int32(-1)
                        if slot0 < valid:
                            value = slot0
                        output[row * topk + slot0] = value
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                src = tla.make_tensor(scores.ptr + row.to(tla.Int64) * tla.Int64(max_k_pad), row_layout)
                tla.copy(val_t, src)
                tla.pipe_barrier(tla.pipes.ALL)
                groups = (valid + 63) // 64
                with tla.vec.func(mode="simd"):
                    invalid = tla.full(float("-inf"), f32)
                    valid_vec = tla.full(valid, i32)
                    for part in tla.range(0, groups, 1):
                        seq = tla.arange(part * 64, dtype=i32)
                        tile = tla.tile_view(val_t, tla.make_shape(64), tla.make_coord(part))
                        x = tile.load()
                        tile.store(tla.where(tla.cmp(seq, valid_vec, "lt"), x, invalid))
                        tla.tile_view(ids_t, tla.make_shape(64), tla.make_coord(part)).store(seq)
                tla.pipe_barrier(tla.pipes.ALL)
                li_merge_short(
                    work_a,
                    work_b,
                    values,
                    ids,
                    shortlisted_values,
                    metadata,
                    (groups * 64).to(i32),
                    valid.to(i32),
                    tla.Int32(topk),
                    tla.Float32(delta),
                    bounds[row, 0],
                    bounds[row, 1],
                )
                tla.pipe_barrier(tla.pipes.ALL)
                direct = meta_t[1] == 0 and meta_t[2] == topk and meta_t[3] == 0
                if direct:
                    dst_dense = tla.make_tensor(indices.ptr + row * topk, dense_l)
                    tla.copy(dst_dense, dense_ids)
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tid1 = tla.arch.thread_idx()[0]
                    mode = meta_t[1]
                    ns = meta_t[2]
                    nb = meta_t[3]
                    if tid1 == 0:
                        flags[row] = 0 if mode < 4 else mode
                        band_n[row] = nb
                        strict_n[row] = ns
                    if mode < 4 and not direct:
                        for slot1 in tla.range(tid1, ns + nb, 256):
                            pair_index = 2 * slot1 + 1
                            idx = pair_a[pair_index]
                            if meta_t[0] != 0:
                                idx = pair_b[pair_index]
                            if slot1 < ns:
                                output[row * topk + slot1] = idx
                            else:
                                band_out[row, slot1 - ns] = idx
                tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_scores_short_fused(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    row_vis: tla.Tensor,
    indices: tla.Tensor,
    flags: tla.Tensor,
    band_i: tla.Tensor,
    band_n: tla.Tensor,
    strict_n: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    span: tla.Constexpr[int],
    key_extent: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    fuse_refine: tla.Constexpr[bool],
) -> None:
    dtype = q.ptr.dtype
    tile_m = tile_rows * n_head
    half_m = tile_m // 2
    rows_per_aiv = tile_rows // 2
    kblock = 128
    tail_extent = key_extent % kblock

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
    reuse_raw_for_sort = tile_m > 128
    raw_ub = (
        tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
    )
    pair_size = 2 * (span + 512)
    row_store = tla.allocate(rows_per_aiv * span, tla.Float32, tla.AddressSpace.ub, 256)
    if tla.const_expr(tail_extent > 0):
        tail_ub = tla.allocate(rows_per_aiv * tail_extent, tla.Float32, tla.AddressSpace.ub, 256)
        tail_t = tla.make_tensor(
            tail_ub, tla.make_layout(tla.make_shape(rows_per_aiv * tail_extent), tla.make_stride(1))
        )
        row_linear = tla.make_tensor(
            row_store, tla.make_layout(tla.make_shape(rows_per_aiv * span), tla.make_stride(1))
        )
    if tla.const_expr(reuse_raw_for_sort):
        ids = tla.recast_ptr(raw_ub[1], dtype=tla.Int32)
    else:
        ids = tla.allocate(span, tla.Int32, tla.AddressSpace.ub, 256)
    if tla.const_expr(reuse_raw_for_sort):
        work_a = tla.recast_ptr(raw_ub[0], dtype=tla.Int32)
        work_b = tla.recast_ptr(raw_ub[0] + pair_size, dtype=tla.Int32)
    else:
        work_a = tla.allocate(pair_size, tla.Int32, tla.AddressSpace.ub, 256)
        work_b = tla.allocate(pair_size, tla.Int32, tla.AddressSpace.ub, 256)
    short_v = tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 256)
    meta = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    flat_layout = tla.make_layout(tla.make_shape(span), tla.make_stride(1))
    pairs_layout = tla.make_layout(tla.make_shape(pair_size), tla.make_stride(1))
    a_t = tla.make_tensor(work_a, pairs_layout)
    b_t = tla.make_tensor(work_b, pairs_layout)
    dense_l = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    dense_ids = tla.make_tensor(ids, dense_l)
    meta_t = tla.make_tensor(meta, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    w_ub = tla.allocate(tile_m, tla.Float32, tla.AddressSpace.ub, 256)
    if tla.const_expr(w.ptr.dtype == tla.Float32):
        w_input = w_ub
    else:
        w_input = tla.allocate(tile_m, w.ptr.dtype, tla.AddressSpace.ub, 256)
    summary_extent = 128
    mm_ub = tla.allocate(summary_extent, tla.Float32, tla.AddressSpace.ub, 256)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(summary_extent), tla.make_stride(1)))

    if tla.const_expr(fuse_refine):
        flag_stage = tla.allocate(rows_per_aiv, tla.Int32, tla.AddressSpace.ub, 256)
        band_stage = tla.allocate(rows_per_aiv, tla.Int32, tla.AddressSpace.ub, 256)
        stage_layout = tla.make_layout(tla.make_shape(rows_per_aiv), tla.make_stride(1))
        stage_flags = tla.make_tensor(flag_stage, stage_layout)
        stage_bands = tla.make_tensor(band_stage, stage_layout)
        vis_stage = tla.allocate(rows_per_aiv, tla.Int32, tla.AddressSpace.ub, 256)
        stage_vis = tla.make_tensor(vis_stage, stage_layout)
        # Sorting owns only the first span indices in raw slot 1.
        # The cross-core release of the slot is deferred until all rows finish.
        base = raw_ub[1] + ((span + 63) // 64) * 64
        q_local = tla.recast_ptr(base, dtype=dtype)
        k_local = tla.recast_ptr(base + (n_head * head_dim) // 2, dtype=dtype)
        cast_keys = base + (n_head + 2) * head_dim // 2
        q_vectors = cast_keys + 2 * head_dim
        weight_vector = q_vectors + head_dim * 64
        products = weight_vector + 64
        exact_scores = products + 64
        exact_ids = tla.recast_ptr(exact_scores + 128, dtype=tla.Int32)
        eq = tla.make_tensor(q_local, tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)))
        ek = tla.make_tensor(k_local, tla.make_layout(tla.make_shape(2 * head_dim), tla.make_stride(1)))
        ek32 = tla.make_tensor(cast_keys, tla.make_layout(tla.make_shape(2 * head_dim), tla.make_stride(1)))
        ek2d = tla.make_tensor(cast_keys, tla.make_layout(tla.make_shape(2, head_dim), tla.make_stride(head_dim, 1)))
        eq64 = tla.make_tensor(q_vectors, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
        ew = tla.make_tensor(weight_vector, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ep = tla.make_tensor(products, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        es = tla.make_tensor(exact_scores, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
        ei = tla.make_tensor(exact_ids, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
        wf_exact = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))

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
        for work in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = work
            block_count = tla.arch.block_num()
            stripe = work // block_count
            # Pair early and late causal tiles on the same core.
            if stripe % 2 != 0:
                start = stripe * block_count
                end = start + block_count
                if end > ntiles:
                    end = ntiles
                task = start + end - 1 - work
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
                    if kb < nkb:
                        key_start = kb * kblock
                        if tla.const_expr(tail_extent > 0):
                            if key_start + kblock > key_extent:
                                key_start = key_extent - kblock
                        gm_k = tla.make_tensor(
                            k.ptr + (koff + key_start) * head_dim,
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

        for work in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = work
            block_count = tla.arch.block_num()
            stripe = work // block_count
            # Pair early and late causal tiles on the same core.
            if stripe % 2 != 0:
                start = stripe * block_count
                end = start + block_count
                if end > ntiles:
                    end = ntiles
                task = start + end - 1 - work
            vis = tile_vis[task]
            if tla.const_expr(fuse_refine):
                row_start = task * tile_rows + sub_id * rows_per_aiv
                tla.copy(stage_vis, tla.make_tensor(row_vis.ptr + row_start, stage_layout))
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
            m_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(w.ptr.dtype != tla.Float32):
                cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    lane = tla.arch.thread_idx()[0]
                    for weight_pos in tla.range(lane, tile_m, 256):
                        cooked[weight_pos] = w_t[weight_pos].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb < nkb:
                        tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                        raw_view = tla.make_tensor(
                            raw_ub[slot],
                            tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                        )
                        score_view = tla.make_tensor(
                            row_store + kb * kblock,
                            tla.make_layout(tla.make_shape(rows_per_aiv, kblock), tla.make_stride(span, 1)),
                        )
                        with tla.vec.func(mode="simd"):
                            zero_f = tla.full(0.0, tla.Float32)
                            mask64, _ = tla.update_mask(64, tla.Float32)
                            half_h = n_head // 2
                            for r in tla.range_constexpr(0, rows_per_aiv, 1):
                                acc0 = tla.full(0.0, tla.Float32)
                                acc1 = tla.full(0.0, tla.Float32)
                                accb0 = tla.full(0.0, tla.Float32)
                                accb1 = tla.full(0.0, tla.Float32)
                                # Interleave independent half-head accumulators.
                                for head in tla.range(0, half_h, 1):
                                    w_reg = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0 = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 0)
                                    )
                                    qk0 = tla.max(h0.load(), zero_f)
                                    acc0 = li_fma(qk0, w_reg, acc0)
                                    h1 = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 1)
                                    )
                                    qk1 = tla.max(h1.load(), zero_f)
                                    acc1 = li_fma(qk1, w_reg, acc1)
                                    head2 = head + half_h
                                    w_regb = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0b = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 0)
                                    )
                                    qk0b = tla.max(h0b.load(), zero_f)
                                    accb0 = li_fma(qk0b, w_regb, accb0)
                                    h1b = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 1)
                                    )
                                    qk1b = tla.max(h1b.load(), zero_f)
                                    accb1 = li_fma(qk1b, w_regb, accb1)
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
                        if tla.const_expr(tail_extent > 0):
                            if (kb + 1) * kblock > key_extent:
                                tla.pipe_barrier(tla.pipes.ALL)
                                with tla.vec.func(mode="simt", thread_block_dim=128):
                                    tail_lane = tla.arch.thread_idx()[0]
                                    if tail_lane < tail_extent:
                                        for tail_row in tla.range_constexpr(0, rows_per_aiv, 1):
                                            src_off = tail_row * span + kb * kblock + kblock - tail_extent
                                            tail_t[tail_row * tail_extent + tail_lane] = row_linear[src_off + tail_lane]
                                    tla.arch.sync_threads()
                                    if tail_lane < tail_extent:
                                        for tail_out_row in tla.range_constexpr(0, rows_per_aiv, 1):
                                            dst_off = tail_out_row * span + kb * kblock
                                            row_linear[dst_off + tail_lane] = tail_t[
                                                tail_out_row * tail_extent + tail_lane
                                            ]
                                tla.pipe_barrier(tla.pipes.ALL)
                        if tla.const_expr(reuse_raw_for_sort):
                            if kb + 2 < nkb:
                                tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                        else:
                            tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            for local_row in tla.range_constexpr(0, rows_per_aiv, 1):
                output_row = task * tile_rows + sub_id * rows_per_aiv + local_row
                if tla.const_expr(fuse_refine):
                    valid = stage_vis[local_row]
                else:
                    valid = row_vis[output_row]
                if valid <= topk:
                    if tla.const_expr(fuse_refine):
                        stage_flags[local_row] = 0
                        stage_bands[local_row] = 0
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        emit = tla.arch.thread_idx()[0]
                        if tla.const_expr(not fuse_refine):
                            if emit == 0:
                                flags[output_row] = 0
                                band_n[output_row] = 0
                                strict_n[output_row] = 0
                        for padded_slot in tla.range(emit, topk, 256):
                            item = tla.Int32(-1)
                            if padded_slot < valid:
                                item = padded_slot
                            indices[output_row, padded_slot] = item
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    src_ptr = row_store + local_row * span
                    src = tla.make_tensor(src_ptr, flat_layout)
                    groups = (valid + 63) // 64
                    li_merge_short(
                        work_a,
                        work_b,
                        src_ptr,
                        ids,
                        short_v,
                        meta,
                        (groups * 64).to(tla.Int32),
                        valid.to(tla.Int32),
                        tla.Int32(topk),
                        tla.Float32(delta),
                        tla.Float32(0.0),
                        tla.Float32(0.0),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    direct = meta_t[1] == 0 and meta_t[2] == topk and meta_t[3] == 0
                    if direct:
                        dst_dense = tla.make_tensor(indices.ptr + output_row * topk, dense_l)
                        tla.copy(dst_dense, dense_ids)
                    if tla.const_expr(fuse_refine):
                        mode_value = meta_t[1]
                        stage_flags[local_row] = 0 if mode_value < 4 else mode_value
                        stage_bands[local_row] = meta_t[3]
                    if not direct or not fuse_refine:
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            emit2 = tla.arch.thread_idx()[0]
                            mode = meta_t[1]
                            ns = meta_t[2]
                            nb = meta_t[3]
                            if tla.const_expr(not fuse_refine):
                                if emit2 == 0:
                                    flags[output_row] = 0 if mode < 4 else mode
                                    band_n[output_row] = nb
                                    strict_n[output_row] = ns
                            if mode < 4 and not direct:
                                for order in tla.range(emit2, ns + nb, 256):
                                    pos = 2 * order + 1
                                    c = a_t[pos]
                                    if meta_t[0] != 0:
                                        c = b_t[pos]
                                    if order < ns:
                                        if tla.const_expr(fuse_refine):
                                            dense_ids[order] = c
                                        else:
                                            indices[output_row, order] = c
                                    else:
                                        if tla.const_expr(fuse_refine):
                                            ei[order - ns] = c
                                        else:
                                            band_i[output_row, order - ns] = c
                    tla.pipe_barrier(tla.pipes.ALL)
                    if tla.const_expr(fuse_refine):
                        if meta_t[1] == 1:
                            gm_q_exact = tla.make_tensor(
                                q.ptr + output_row.to(tla.Int64) * tla.Int64(n_head * head_dim),
                                tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)),
                            )
                            tla.copy(eq, gm_q_exact)
                            tla.pipe_barrier(tla.pipes.ALL)
                            _li_refine_short_row(
                                eq,
                                k_local,
                                ek,
                                ek32,
                                ek2d,
                                eq64,
                                ew,
                                ep,
                                es,
                                ei,
                                wf_exact,
                                k,
                                dense_ids,
                                dense_ids,
                                (sub_id * rows_per_aiv + local_row) * n_head,
                                tla.Int32(0),
                                meta_t[3],
                                meta_t[2],
                                tile_koff[task],
                                n_head,
                                head_dim,
                                topk,
                                False,
                            )
                            dst_exact = tla.make_tensor(indices.ptr + output_row * topk, dense_l)
                            tla.copy(dst_exact, dense_ids)
                            tla.pipe_barrier(tla.pipes.ALL)
                    if meta_t[1] >= 4:
                        with tla.vec.func(mode="simd"):
                            range_count = tla.full(valid, tla.Int32)
                            plus_inf = tla.full(float("inf"), tla.Float32)
                            minus_inf = tla.full(float("-inf"), tla.Float32)
                            row_min = plus_inf
                            row_max = minus_inf
                            for range_group in tla.range(0, groups, 1):
                                range_coords = tla.arange(range_group * 64, dtype=tla.Int32)
                                range_live = tla.cmp(range_coords, range_count, "lt")
                                range_val = tla.tile_view(src, tla.make_shape(64), tla.make_coord(range_group)).load()
                                row_min = tla.min(row_min, tla.where(range_live, range_val, plus_inf))
                                row_max = tla.max(row_max, tla.where(range_live, range_val, minus_inf))
                            range_mask, _ = tla.update_mask(64, tla.Float32)
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(0)).store(
                                tla.full(row_min.reduce(tla.ReductionOp.MIN, mask=range_mask), tla.Float32)
                            )
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(1)).store(
                                tla.full(row_max.reduce(tla.ReductionOp.MAX, mask=range_mask), tla.Float32)
                            )
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            if tla.arch.thread_idx()[0] == 0:
                                row_range[output_row, 0] = mm_t[0]
                                row_range[output_row, 1] = mm_t[64]
                        tla.pipe_barrier(tla.pipes.ALL)
                        dst = tla.make_tensor(
                            scores.ptr + output_row.to(tla.Int64) * tla.Int64(max_k_pad),
                            flat_layout,
                        )
                        tla.copy(dst, src)
                        tla.pipe_barrier(tla.pipes.ALL)
            if tla.const_expr(fuse_refine):
                row_start = task * tile_rows + sub_id * rows_per_aiv
                tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(tla.make_tensor(flags.ptr + row_start, stage_layout), stage_flags)
                tla.copy(tla.make_tensor(band_n.ptr + row_start, stage_layout), stage_bands)
            if tla.const_expr(reuse_raw_for_sort):
                tla.pipe_barrier(tla.pipes.ALL)
                if nkb > 0:
                    tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=1)
                if nkb > 1:
                    tla.cross_core_set_flag(free[1], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free[1], tla.pipes.VECTOR, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_hist_row_inclusive(
    seg_t, row_t, hist16_t, vis, lo_v, sc_v, SEG: tla.Constexpr[int], PRELOADED: tla.Constexpr[bool] = False
):
    """256-bin linear histogram of row_t[0:vis], reading every STRIDE-th segment."""
    nseg = (vis + SEG - 1) // SEG
    for seg in tla.range(0, nseg, 1):
        groups = (vis - seg * SEG + 255) // 256
        if groups > SEG // 256:
            groups = SEG // 256
        if tla.const_expr(not PRELOADED):
            tla.copy(
                tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
            )
            tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            hist_lo = tla.full(0, tla.Int16)
            hist_hi = tla.full(0, tla.Int16)
            zero_i = tla.full(0, tla.Int32)
            c255 = tla.full(255, tla.Int32)
            trunc = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_TRUNC,
            )
            m_h_16 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt16)
            m_h_8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
            for g in tla.range(0, groups, 1):
                base = seg * SEG + g * 256
                c0 = g * 4
                b0 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b1 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 1)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b2 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 2)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                b3 = tla.min(
                    tla.max(
                        tla.mul(
                            tla.sub(tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(c0 + 3)).load(), lo_v),
                            sc_v,
                        ).to(tla.Int32, trunc),
                        zero_i,
                    ),
                    c255,
                )
                k0 = tla.cmp(tla.arange(base + 0, dtype=tla.Int32), vis, "lt")
                k1 = tla.cmp(tla.arange(base + 64, dtype=tla.Int32), vis, "lt")
                k2 = tla.cmp(tla.arange(base + 128, dtype=tla.Int32), vis, "lt")
                k3 = tla.cmp(tla.arange(base + 192, dtype=tla.Int32), vis, "lt")
                u16ab = tla.where(
                    m_h_16,
                    tla.pack(b0, part=tla.RegPart.LOW),
                    tla.pack(b1, part=tla.RegPart.HIGH),
                )
                u16cd = tla.where(
                    m_h_16,
                    tla.pack(b2, part=tla.RegPart.LOW),
                    tla.pack(b3, part=tla.RegPart.HIGH),
                )
                uv = tla.where(
                    m_h_8,
                    tla.pack(u16ab, part=tla.RegPart.LOW),
                    tla.pack(u16cd, part=tla.RegPart.HIGH),
                )
                k01 = tla.bitwise_or(
                    tla.pack(k0, part=tla.RegPart.LOW),
                    tla.pack(k1, part=tla.RegPart.HIGH),
                )
                k23 = tla.bitwise_or(
                    tla.pack(k2, part=tla.RegPart.LOW),
                    tla.pack(k3, part=tla.RegPart.HIGH),
                )
                k_all = tla.bitwise_or(
                    tla.pack(k01, part=tla.RegPart.LOW),
                    tla.pack(k23, part=tla.RegPart.HIGH),
                )
                hist_lo = tla.histograms(
                    uv,
                    hist_lo,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN0,
                        type=tla.params.HistogramsType.ACCUMULATE,
                    ),
                    mask=k_all,
                )
                hist_hi = tla.histograms(
                    uv,
                    hist_hi,
                    tla.params.HistogramsParams(
                        mode=tla.params.HistogramsBinType.BIN1,
                        type=tla.params.HistogramsType.ACCUMULATE,
                    ),
                    mask=k_all,
                )
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
            tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_find_inclusive_bin(hist16_t, state, bottom_rank):
    with tla.vec.func(mode="simt", thread_block_dim=256):
        tid = tla.arch.thread_idx()[0]
        before = tla.Int32(0)
        if tid > 0:
            before = hist16_t[tid - 1].to(tla.Int32)
        current = hist16_t[tid].to(tla.Int32)
        if before < bottom_rank and current >= bottom_rank:
            state[0] = tid
    tla.pipe_barrier(tla.pipes.ALL)


_MEDIUM_INTERVAL_SELECT = r"""
#include "kernel_operator.h"

namespace Reg = AscendC::MicroAPI;
using AscendC::CMPMODE;

template <bool Band>
__simd_vf__ inline void li_pack_interval(__ubuf__ int32_t *output, __ubuf__ float *input,
                                        uint32_t valid, int32_t groups, float lower,
                                        float upper) {
    Reg::RegTensor<float> lo;
    Reg::RegTensor<float> hi;
    Reg::Duplicate(lo, lower);
    Reg::Duplicate(hi, upper);
    Reg::UnalignRegForStore output_alignment;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<float> score;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(valid);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(score, input + 64 * group);
        if constexpr (Band) {
            Reg::MaskReg above;
            Reg::MaskReg below;
            Reg::Compare<float, CMPMODE::GE>(above, score, lo, live);
            Reg::Compare<float, CMPMODE::LE>(below, score, hi, live);
            Reg::MaskAnd(keep, above, below, live);
        } else {
            Reg::Compare<float, CMPMODE::GT>(keep, score, hi, live);
        }
        Reg::RegTensor<int32_t> idx;
        Reg::RegTensor<int32_t> packed;
        Reg::Arange(idx, 64 * group);
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, idx, keep);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(
            output, packed, output_alignment);
    }
    Reg::StoreUnAlignPost(output, output_alignment);
}

__simd_vf__ inline void li_pack_medium_ge(__ubuf__ int32_t *output, __ubuf__ float *input,
                                         uint32_t valid, int32_t groups, float lower) {
    Reg::RegTensor<float> cutoff;
    Reg::Duplicate(cutoff, lower);
    Reg::UnalignRegForStore alignment;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<float> score;
        Reg::RegTensor<int32_t> positions;
        Reg::RegTensor<int32_t> packed;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(valid);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(score, input + 64 * group);
        Reg::Compare<float, CMPMODE::GE>(keep, score, cutoff, live);
        Reg::Arange(positions, 64 * group);
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, positions, keep);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(
            output, packed, alignment);
    }
    Reg::StoreUnAlignPost(output, alignment);
}

template <bool Band>
__simd_vf__ inline void li_classify_medium(__ubuf__ uint32_t *output, __ubuf__ uint32_t *input,
                                           __ubuf__ float *scores, uint32_t count,
                                           int32_t groups, float upper) {
    Reg::RegTensor<float> cutoff;
    Reg::Duplicate(cutoff, upper);
    Reg::UnalignRegForStore alignment;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<uint32_t> positions;
        Reg::RegTensor<uint32_t> packed;
        Reg::RegTensor<float> score;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(count);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(positions, input + 64 * group);
        Reg::Gather(score, scores, positions, live);
        if constexpr (Band) {
            Reg::Compare<float, CMPMODE::LE>(keep, score, cutoff, live);
        } else {
            Reg::Compare<float, CMPMODE::GT>(keep, score, cutoff, live);
        }
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, positions, keep);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(
            output, packed, alignment);
    }
    Reg::StoreUnAlignPost(output, alignment);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_emit_medium(__ubuf__ float *input, __ubuf__ int32_t *strict,
                    __ubuf__ int32_t *band, __ubuf__ int32_t *count,
                    int32_t valid, float lower, float upper) {
    int32_t groups = (valid + 63) / 64;
    auto *packed = reinterpret_cast<__ubuf__ uint32_t *>(band);
    li_pack_medium_ge(band, input, valid, groups, lower);
    pipe_barrier(PIPE_ALL);
    uint32_t candidates = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
    if (candidates == 0) {
        count[0] = 0;
        count[1] = 0;
        return;
    }
    if (candidates <= static_cast<uint32_t>(valid / 2)) {
        int32_t compact_groups = (candidates + 63) / 64;
        li_classify_medium<false>(reinterpret_cast<__ubuf__ uint32_t *>(strict), packed,
                                  input, candidates, compact_groups, upper);
        pipe_barrier(PIPE_ALL);
        count[0] = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
        li_classify_medium<true>(packed, packed, input, candidates, compact_groups, upper);
        pipe_barrier(PIPE_ALL);
        count[1] = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
    } else {
        li_pack_interval<false>(strict, input, valid, groups, lower, upper);
        pipe_barrier(PIPE_ALL);
        count[0] = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
        li_pack_interval<true>(band, input, valid, groups, lower, upper);
        pipe_barrier(PIPE_ALL);
        count[1] = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
    }
}
"""


@tla.extern(source=_MEDIUM_INTERVAL_SELECT)
def li_emit_medium(
    input: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    strict: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    count: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    valid: tla.Int32,
    lower: tla.Float32,
    upper: tla.Float32,
) -> None: ...


_MEDIUM_BAND_SORT = r"""
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "c_api/vector_compute/compute/vector_sort.h"

extern "C" __aicore__ __attribute__((always_inline))
void li_sort_medium(__ubuf__ float *values, __ubuf__ int32_t *ids,
                    __ubuf__ float *first, __ubuf__ float *mid,
                    __ubuf__ float *sorted, int32_t count) {
    int32_t groups = count <= 128 ? 4 : 8;
    asc_bitsort(first, values, reinterpret_cast<__ubuf__ uint32_t *>(ids), groups);
    pipe_barrier(PIPE_ALL);
    __ubuf__ float *segments[4] = {first, first + 64, first + 128, first + 192};
    if (groups == 4) {
        asc_mrgsort4(sorted, segments, 1, 32, 32, 32, 32, false, 15);
    } else {
        asc_mrgsort4(mid, segments, 1, 32, 32, 32, 32, false, 15);
        __ubuf__ float *tail[4] = {first + 256, first + 320, first + 384, first + 448};
        asc_mrgsort4(mid + 256, tail, 1, 32, 32, 32, 32, false, 15);
        pipe_barrier(PIPE_ALL);
        __ubuf__ float *pair[4] = {mid, mid + 256, mid, mid};
        asc_mrgsort4(sorted, pair, 1, 128, 128, 0, 0, false, 3);
    }
    pipe_barrier(PIPE_ALL);
}
namespace Reg = AscendC::MicroAPI;
__simd_vf__ inline void li_medium_proposal_values(__ubuf__ float *out_scores,
                                                  __ubuf__ int32_t *out_ids,
                                                  __ubuf__ float *scores,
                                                  __ubuf__ uint32_t *indices,
                                                  uint32_t count,
                                                  int32_t groups) {
    Reg::RegTensor<uint32_t> none;
    Reg::RegTensor<float> floor;
    Reg::Duplicate(none, 0);
    Reg::Duplicate(floor, -__builtin_inff());
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (int32_t group = 0; group < groups; ++group) {
        Reg::RegTensor<uint32_t> index, padded_index;
        Reg::RegTensor<float> score, padded_score;
        Reg::MaskReg live = Reg::UpdateMask<float>(count);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(index, indices + 64 * group);
        Reg::Gather(score, scores, index, live);
        Reg::Select(padded_index, index, none, live);
        Reg::Select(padded_score, score, floor, live);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(out_scores + 64 * group, padded_score, all);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM>(
            reinterpret_cast<__ubuf__ uint32_t *>(out_ids) + 64 * group, padded_index, all);
    }
}

template <bool Strict>
static __aicore__ inline int32_t li_medium_sorted_prefix(__ubuf__ float *sorted,
                                                         int32_t first, int32_t count,
                                                         float kth, float offset) {
    int32_t right = count;
    while (first < right) {
        int32_t mid = (first + right) / 2;
        float diff = sorted[2 * mid] - kth;
        bool accepted = Strict ? diff > offset : diff >= offset;
        if (accepted) first = mid + 1;
        else right = mid;
    }
    return first;
}

extern "C" __aicore__ __attribute__((always_inline))
void li_tight_medium(__ubuf__ float *scores, __ubuf__ int32_t *strict,
                     __ubuf__ int32_t *band, __ubuf__ int32_t *counter,
                     __ubuf__ float *proposal_scores, __ubuf__ int32_t *proposal_indices,
                     __ubuf__ float *first, __ubuf__ float *mid, __ubuf__ float *sorted,
                     int32_t topk, float delta) {
    int32_t strict_count = counter[0];
    int32_t band_count = counter[1];
    li_medium_proposal_values(proposal_scores, proposal_indices, scores,
                              reinterpret_cast<__ubuf__ uint32_t *>(band), band_count,
                              band_count <= 128 ? 2 : 4);
    pipe_barrier(PIPE_ALL);
    li_sort_medium(proposal_scores, proposal_indices, first, mid, sorted, band_count);
    float kth = sorted[2 * (topk - strict_count - 1)];
    int32_t above = li_medium_sorted_prefix<true>(sorted, 0, band_count, kth, delta);
    int32_t end = li_medium_sorted_prefix<false>(sorted, above, band_count, kth, -delta);
    auto *words = reinterpret_cast<__ubuf__ int32_t *>(sorted);
    for (int32_t pos = 0; pos < above; ++pos) {
        strict[strict_count + pos] = words[2 * pos + 1];
    }
    for (int32_t pos = above; pos < end; ++pos) {
        band[pos - above] = words[2 * pos + 1];
    }
    counter[0] = strict_count + above;
    counter[1] = end - above;
}

"""


@tla.extern(source=_MEDIUM_BAND_SORT)
def li_tight_medium(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    strict: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    counter: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    proposal_scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    proposal_indices: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    first: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    mid: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sorted_values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    topk: tla.Int32,
    delta: tla.Float32,
) -> None: ...


_NATIVE_IEEE_WINDOW = r"""
#include "kernel_operator.h"
namespace Reg = AscendC::MicroAPI;
using AscendC::CMPMODE;

__simd_callee__ inline void li_window_codes(Reg::RegTensor<uint16_t> &halfwords,
                                             Reg::RegTensor<uint16_t> &sign_bit,
                                             Reg::RegTensor<uint16_t> &window_lo,
                                             Reg::RegTensor<uint16_t> &window_hi,
                                             Reg::MaskReg &all) {
    Reg::RegTensor<uint16_t> negative, positive, ordered;
    Reg::MaskReg signed_mask;
    Reg::Compare<uint16_t, CMPMODE::GE>(signed_mask, halfwords, sign_bit, all);
    Reg::Not(negative, halfwords, all);
    Reg::Xor(positive, halfwords, sign_bit, all);
    Reg::Select(ordered, negative, positive, signed_mask);
    Reg::ShiftRights(ordered, ordered, static_cast<int16_t>(1), all);
    Reg::Max(ordered, ordered, window_lo, all);
    Reg::Min(ordered, ordered, window_hi, all);
    Reg::Sub(halfwords, ordered, window_lo, all);
}

template <bool Positive>
__simd_vf__ inline void li_window_histogram(__ubuf__ uint16_t *hist,
                                             __ubuf__ uint32_t *score_bits,
                                             int32_t valid, uint16_t origin) {
    Reg::RegTensor<uint16_t> lo, hi, sign_bit, window_lo, window_hi;
    Reg::Duplicate(lo, 0);
    Reg::Duplicate(hi, 0);
    Reg::RegTensor<int16_t> positive_lo, positive_hi;
    if constexpr (Positive) {
        Reg::Duplicate(positive_lo, static_cast<int16_t>(origin - 0x4000));
        Reg::Duplicate(positive_hi, static_cast<int16_t>(origin + 255 - 0x4000));
    } else {
        Reg::Duplicate(sign_bit, static_cast<uint16_t>(0x8000));
        Reg::Duplicate(window_lo, origin);
        Reg::Duplicate(window_hi, static_cast<uint16_t>(origin + 255));
    }
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t remaining = static_cast<uint32_t>(valid);
    for (int32_t group = 0; group < (valid + 255) / 256; ++group) {
        Reg::MaskReg all8 = Reg::UpdateMask<uint8_t>(remaining);
        Reg::RegTensor<uint32_t> unused_a, high_a, unused_b, high_b;
        auto *input = score_bits + 256 * group;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_a, high_a, input);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_b, high_b, input + 128);
        if constexpr (Positive) {
            auto &a = (Reg::RegTensor<int16_t>&)high_a;
            auto &b = (Reg::RegTensor<int16_t>&)high_b;
            Reg::ShiftRights(a, a, static_cast<int16_t>(1), all16);
            Reg::ShiftRights(b, b, static_cast<int16_t>(1), all16);
            Reg::Max(a, a, positive_lo, all16);
            Reg::Max(b, b, positive_lo, all16);
            Reg::Min(a, a, positive_hi, all16);
            Reg::Min(b, b, positive_hi, all16);
            Reg::Sub(a, a, positive_lo, all16);
            Reg::Sub(b, b, positive_lo, all16);
        } else {
            li_window_codes((Reg::RegTensor<uint16_t>&)high_a, sign_bit, window_lo, window_hi, all16);
            li_window_codes((Reg::RegTensor<uint16_t>&)high_b, sign_bit, window_lo, window_hi, all16);
        }
        Reg::RegTensor<uint8_t> buckets, unused;
        Reg::DeInterleave(buckets, unused, (Reg::RegTensor<uint8_t>&)high_a,
                          (Reg::RegTensor<uint8_t>&)high_b);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0,
                        Reg::HistogramsType::ACCUMULATE>(lo, buckets, all8);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1,
                        Reg::HistogramsType::ACCUMULATE>(hi, buckets, all8);
    }
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist, lo, all16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist + 128, hi, all16);
}


__simd_vf__ inline void li_exact_medium_range_vf(__ubuf__ float *bounds,
                                               __ubuf__ float *scores,
                                               uint32_t valid) {
    Reg::RegTensor<float> low, high, positive_inf, negative_inf;
    Reg::Duplicate(positive_inf, __builtin_inff());
    Reg::Duplicate(negative_inf, -__builtin_inff());
    Reg::Duplicate(low, __builtin_inff());
    Reg::Duplicate(high, -__builtin_inff());
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    int32_t groups = (valid + 63) / 64;
    for (int32_t i = 0; i < groups; ++i) {
        Reg::RegTensor<float> data, lower, upper;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(data, scores + 64 * i);
        Reg::MaskReg live = Reg::UpdateMask<float>(valid);
        Reg::Select(lower, data, positive_inf, live);
        Reg::Select(upper, data, negative_inf, live);
        Reg::Min(low, low, lower, all);
        Reg::Max(high, high, upper, all);
    }
    Reg::RegTensor<float> minimum, maximum;
    Reg::Reduce<Reg::ReduceType::MIN, float, float>(minimum, low, all);
    Reg::Reduce<Reg::ReduceType::MAX, float, float>(maximum, high, all);
    uint32_t lane = 1;
    Reg::MaskReg scalar = Reg::UpdateMask<float>(lane);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(bounds, minimum, scalar);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(bounds + 64, maximum, scalar);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_exact_medium_range(__ubuf__ float *bounds, __ubuf__ float *values, int32_t valid) {
    li_exact_medium_range_vf(bounds, values, static_cast<uint32_t>(valid));
}

static __aicore__ inline float li_window_code_floor(uint32_t code) {
    uint32_t word = code << 17;
    word = word & 0x80000000u ? word ^ 0x80000000u : ~word;
    return __builtin_bit_cast(float, word);
}

extern "C" __aicore__ __attribute__((always_inline))
void li_native_window(__ubuf__ float *values, __ubuf__ uint16_t *hist, __ubuf__ int32_t *state,
                      __ubuf__ float *bounds, int32_t valid, int32_t topk,
                      float lowest, float highest) {
    state[0] = -1;
    float fraction = static_cast<float>(topk) / static_cast<float>(valid);
    float expected = lowest + (0.74f - 0.4f * fraction) * (highest - lowest);
    uint32_t bits = __builtin_bit_cast(uint32_t, expected);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return;
    }
    uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    int32_t origin = static_cast<int32_t>(ordered >> 17) - 128;
    if (origin <= 0 || origin + 255 >= 32767) {
        return;
    }
    auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(values);
    if (origin >= 0x4000) {
        li_window_histogram<true>(hist, score_words, valid, static_cast<uint16_t>(origin));
    } else {
        li_window_histogram<false>(hist, score_words, valid, static_cast<uint16_t>(origin));
    }
    pipe_barrier(PIPE_ALL);
    int32_t rank = valid - topk + 1;
    int32_t first = 0;
    int32_t limit = 255;
    while (first < limit) {
        int32_t mid = (first + limit) / 2;
        if (hist[mid] >= rank) limit = mid;
        else first = mid + 1;
    }
    if (first > 0 && first < 255) {
        state[0] = first;
        bounds[0] = li_window_code_floor(origin + first);
        bounds[1] = li_window_code_floor(origin + first + 1);
    }
}
"""


@tla.extern(source=_NATIVE_IEEE_WINDOW)
def li_native_window(
    values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    state: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    bounds: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    valid: tla.Int32,
    topk: tla.Int32,
    lo: tla.Float32,
    hi: tla.Float32,
) -> None: ...


@tla.extern(source=_NATIVE_IEEE_WINDOW)
def li_exact_medium_range(
    bounds: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    values: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    valid: tla.Int32,
) -> None: ...


@tla.kernel
def li_select_linear_medium(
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
) -> None:
    """Locate a conservative FP32 cutoff interval in two linear histogram passes."""
    SEG = max_k_pad
    i32, f32 = tla.Int32, tla.Float32
    values = tla.allocate(SEG, f32, tla.AddressSpace.ub, 256)
    strict = tla.allocate(SEG, i32, tla.AddressSpace.ub, 256)
    band = tla.allocate(SEG, i32, tla.AddressSpace.ub, 256)
    h16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    state = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    counter = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    kth_buf = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    proposal_v = tla.allocate(256, f32, tla.AddressSpace.ub, 256)
    proposal_i = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sort_work = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
    sort_mid = tla.allocate(512, f32, tla.AddressSpace.ub, 256)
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

    if tla.const_expr(sample_range):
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
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            vis = row_vis[row]
            out = tla.make_tensor(indices.ptr + row * topk, short_l)
            if vis <= topk:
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
                lower = rr[row, 0] - delta
                span = rr[row, 1] + delta - lower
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
                    if vis % 256 == 0:
                        li_native_window(
                            values,
                            tla.recast_ptr(h16, dtype=tla.UInt16),
                            state,
                            kth_buf,
                            vis.to(i32),
                            tla.Int32(topk),
                            rr[row, 0].to(f32),
                            rr[row, 1].to(f32),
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
                            if tla.const_expr(sample_range):
                                rr[row, 0] = exact_range[0]
                                rr[row, 1] = exact_range[64]
                            flags[row] = 4
                            band_n[row] = 0
                            strict_n[row] = 0
                tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


# --- fused-path row selection (shared body, used by li_scores_sel) ------------
@tla.jit
def _li_select_row(
    r,
    vis,
    lo_v,
    hi_v,
    span,
    row_t,
    gm_oi,
    gm_ov,
    gm_bi,
    bn_t,
    sn_t,
    thr_t,
    fl_t,
    seg_t,
    cand_v_t,
    cand_i_t,
    base_t,
    stage_v_t,
    stage_i_t,
    bandi_t,
    hist16_t,
    hist32_t,
    sh_t,
    sh2_t,
    cnt_t,
    sc_t,
    kf_t,
    cand_v,
    cand_i,
    seg_ub,
    sc,
    max_k_pad: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capc: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    SEGN: tla.Constexpr[int],
    SIMT: tla.Constexpr[int],
    WRITE_VALUES: tla.Constexpr[bool],
):
    SEG = SEGN
    SHORT_SCAN = topk <= 256 and SEG <= 4096
    HIST_SEG = min(SEG, 4096) if max_k_pad == 16384 and topk >= 512 else SEG
    HIST_STRIDE = 8
    NPAD = (topk + 63) // 64
    f32 = tla.Float32
    i32 = tla.Int32

    if vis <= topk:
        with tla.vec.func(mode="simd"):
            neg1 = tla.full(-1, tla.Int32)
            ninf = tla.full(float("-inf"), tla.Float32)
            for p in tla.range_constexpr(0, NPAD, 1):
                tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(neg1)
                if tla.const_expr(WRITE_VALUES):
                    tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(ninf)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        if tla.arch.thread_idx()[0] == 0:
            fl_t[r] = 0
            bn_t[r] = 0
            sn_t[r] = 0
            thr_t[r] = tla.Float32(float("nan"))
    tla.pipe_barrier(tla.pipes.ALL)
    if vis <= topk:
        if vis > 0:
            nseg = (vis + SEG - 1) // SEG
            for seg in tla.range(0, nseg, 1):
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for g in tla.range_constexpr(0, NPAD, 1):
                        i0 = seg * SEG + g * 64
                        x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(g)).load()
                        idx = tla.arange(i0, dtype=tla.Int32)
                        m = tla.cmp(idx, vis, "lt")
                        if tla.const_expr(WRITE_VALUES):
                            tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(g)).store(x, mask=m)
                        tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(g)).store(idx, mask=m)
                tla.pipe_barrier(tla.pipes.ALL)
    else:
        if span <= 0.0:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    fl_t[r] = 3
            tla.pipe_barrier(tla.pipes.ALL)
        sc_a = 255.0 / span
        d_v = span / 255.0
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            ti0 = tla.arch.thread_idx()[0]
            if ti0 == 0:
                sc_t[20] = topk
                sc_t[9] = topk
                sc_t[8] = topk
        nseg_h = (vis + HIST_SEG - 1) // HIST_SEG
        nsamp = (nseg_h + HIST_STRIDE - 1) // HIST_STRIDE
        visible_tail = vis - (nsamp - 1) * HIST_STRIDE * HIST_SEG
        if visible_tail > HIST_SEG:
            visible_tail = HIST_SEG
        sample_n = (nsamp - 1) * HIST_SEG + visible_tail
        numerator = sample_n.to(tla.Int64) * tla.Int64(topk * 5)
        denominator = vis.to(tla.Int64) * tla.Int64(4)
        rank_s = (numerator // denominator).to(tla.Int32)
        if rank_s < 1:
            rank_s = 1
        if rank_s > sample_n:
            rank_s = sample_n
        tla.pipe_barrier(tla.pipes.ALL)
        _li_hist_row_stride(seg_t, row_t, hist16_t, hist32_t, vis, lo_v, sc_a, HIST_SEG, HIST_STRIDE)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            ts = tla.arch.thread_idx()[0]
            if ts == 0:
                sc_t[1] = rank_s
            tla.arch.sync_threads()
            if tla.const_expr(SHORT_SCAN):
                _li_scan_short(hist32_t, sh_t, sh2_t, sc_t)
            else:
                _li_scan(hist32_t, sh_t, sh2_t, sc_t)
        tla.pipe_barrier(tla.pipes.ALL)
        thr0 = lo_v + (sc_t[0].to(tla.Float32) - 0.5) * d_v
        if tla.const_expr(max_k_pad <= 16384 and topk > 64):
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    sc_t[20] = 0
            tla.pipe_barrier(tla.pipes.ALL)
            for seg in tla.range(0, (vis + SEG - 1) // SEG, 1):
                start = seg * SEG
                take = vis - start
                if take > SEG:
                    take = SEG
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                li_compact_extent(
                    cand_v,
                    cand_i,
                    seg_ub,
                    sc + 20,
                    take.to(tla.Int32),
                    tla.Int32(capc),
                    start.to(tla.Int32),
                    thr0.to(f32),
                )
                tla.pipe_barrier(tla.pipes.ALL)
        else:
            _li_collect_simd(seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc)
        nc = sc_t[20]
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tf = tla.arch.thread_idx()[0]
            if tf == 0:
                if nc > capc:
                    fl_t[r] = 1
                if nc < topk:
                    fl_t[r] = 4
                sc_t[9] = nc
                if sc_t[9] > capc:
                    sc_t[9] = capc
                sc_t[8] = sc_t[9]
                sc_t[1] = topk
        tla.pipe_barrier(tla.pipes.ALL)
        for level1 in tla.range_constexpr(0, 3, 1):
            _li_radix_byte(
                cand_v_t, cand_v_t, row_t, hist16_t, hist32_t, sh_t, sh2_t, sc_t, vis, level1, capc, False, SHORT_SCAN
            )
        _li_thr_from_bytes(sc_t, kf_t, 3)
        kth_lower = kf_t[0]
        kth_upper = kf_t[64]
        ncl = sc_t[9]
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=i32)
            zero = tla.full(0, i32)
            one = tla.full(1, i32)
            live = tla.full(ncl, i32)
            m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=f32)
            strict_base = tla.full(0, i32)
            band_base = tla.full(0, i32)
            for group in tla.range(0, (ncl + 63) // 64, 1):
                x = tla.tile_view(cand_v_t, tla.make_shape(64), tla.make_coord(group)).load()
                i = tla.tile_view(cand_i_t, tla.make_shape(64), tla.make_coord(group)).load()
                valid = tla.cmp(tla.add(lane, group * 64), live, "lt")
                upper_difference = tla.sub(x, kth_upper)
                lower_difference = tla.sub(x, kth_lower)
                strict = tla.bitwise_and(valid, tla.cmp(upper_difference, delta, "gt"))
                band = tla.bitwise_and(
                    valid,
                    tla.bitwise_and(tla.cmp(upper_difference, delta, "le"), tla.cmp(lower_difference, -delta, "ge")),
                )
                strict_count = tla.full(tla.add(zero, one, mask=strict).reduce(tla.ReductionOp.ADD, mask=m_all), i32)
                band_count = tla.full(tla.add(zero, one, mask=band).reduce(tla.ReductionOp.ADD, mask=m_all), i32)
                strict_pos = tla.add(strict_base, lane)
                band_pos = tla.add(band_base, lane)
                keep_strict = tla.bitwise_and(tla.cmp(lane, strict_count, "lt"), tla.cmp(strict_pos, topk, "lt"))
                keep_band = tla.bitwise_and(tla.cmp(lane, band_count, "lt"), tla.cmp(band_pos, band_max, "lt"))
                if tla.const_expr(WRITE_VALUES):
                    tla.scatter(stage_v_t, tla.squeeze(x, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                tla.scatter(stage_i_t, tla.squeeze(i, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                tla.scatter(bandi_t, tla.squeeze(i, band), band_pos.bitcast(tla.UInt32), mask=keep_band)
                strict_base = tla.add(strict_base, strict_count)
                band_base = tla.add(band_base, band_count)
            tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(0)).store(strict_base)
            tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(1)).store(band_base)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            if tla.arch.thread_idx()[0] == 0:
                nstrict = cnt_t[0]
                nband = cnt_t[64]
                sn_t[r] = nstrict
                bn_t[r] = nband
                thr_t[r] = kth_lower
                if kth_lower - thr0 <= delta:
                    fl_t[r] = 5
                if nband > band_max:
                    fl_t[r] = 2
                if nstrict + nband < topk:
                    fl_t[r] = 4
        tla.pipe_barrier(tla.pipes.ALL)
        inline_band = False
        if tla.const_expr(not WRITE_VALUES):
            inline_band = cnt_t[0] + cnt_t[64] == topk and fl_t[r] == 0
        if inline_band:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                lead = tla.arch.thread_idx()[0]
                nstrict_emit = cnt_t[0]
                nband_emit = cnt_t[64]
                for out_item in tla.range(lead, nband_emit, SIMT):
                    stage_i_t[nstrict_emit + out_item] = bandi_t[out_item]
                if lead == 0:
                    bn_t[r] = 0
            tla.pipe_barrier(tla.pipes.ALL)
        else:
            tla.copy(gm_bi, bandi_t)
    tla.copy(gm_oi, tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)))
    if tla.const_expr(WRITE_VALUES):
        tla.copy(gm_ov, tla.tile_view(stage_v_t, tla.make_shape(topk), tla.make_coord(0)))
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_scores_sel(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    row_vis: tla.Tensor,
    out_idx: tla.Tensor,
    out_val: tla.Tensor,
    band_i: tla.Tensor,
    band_n: tla.Tensor,
    strict_n: tla.Tensor,
    thr: tla.Tensor,
    flags: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    candidate_cap: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    selector_seg: tla.Constexpr[int],
    write_values: tla.Constexpr[bool] = True,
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
    raw_ub = (
        tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(half_m * kblock, tla.Float32, tla.AddressSpace.ub, 256),
    )
    score_ub = (
        tla.allocate(rows_per_aiv * kblock, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(rows_per_aiv * kblock, tla.Float32, tla.AddressSpace.ub, 256),
    )
    w_ub = tla.allocate(tile_m, tla.Float32, tla.AddressSpace.ub, 256)
    mm_ub = tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 256)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))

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

    # --- fused per-AIV selection state ---
    sel_seg = tla.allocate(2 * selector_seg, tla.Float32, tla.AddressSpace.ub, 256)
    sel_cand_v = tla.allocate(candidate_cap, tla.Float32, tla.AddressSpace.ub, 256)
    sel_cand_i = tla.allocate(candidate_cap, tla.Int32, tla.AddressSpace.ub, 256)
    sel_base = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    sel_stage_v = tla.allocate(topk + 64 if write_values else 64, tla.Float32, tla.AddressSpace.ub, 256)
    sel_stage_i = tla.allocate(topk + 64, tla.Int32, tla.AddressSpace.ub, 256)
    sel_bandi = tla.allocate(band_max, tla.Int32, tla.AddressSpace.ub, 256)
    sel_hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    sel_hist32 = tla.allocate(256, tla.Int32, tla.AddressSpace.ub, 256)
    sel_sh = tla.allocate(256, tla.Int32, tla.AddressSpace.ub, 256)
    sel_sh2 = tla.allocate(256, tla.Int32, tla.AddressSpace.ub, 256)
    sel_cnt = tla.allocate(128, tla.Int32, tla.AddressSpace.ub, 256)
    sel_sc = tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 256)
    sel_kf = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
    sel_seg_t = tla.make_tensor(sel_seg, tla.make_layout(tla.make_shape(2 * selector_seg), tla.make_stride(1)))
    sel_cand_v_t = tla.make_tensor(sel_cand_v, tla.make_layout(tla.make_shape(candidate_cap), tla.make_stride(1)))
    sel_cand_i_t = tla.make_tensor(sel_cand_i, tla.make_layout(tla.make_shape(candidate_cap), tla.make_stride(1)))
    sel_base_t = tla.make_tensor(sel_base, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    sel_stage_v_t = tla.make_tensor(
        sel_stage_v, tla.make_layout(tla.make_shape(topk + 64 if write_values else 64), tla.make_stride(1))
    )
    sel_stage_i_t = tla.make_tensor(sel_stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    sel_bandi_t = tla.make_tensor(sel_bandi, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    sel_hist16_t = tla.make_tensor(sel_hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sel_hist32_t = tla.make_tensor(sel_hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sel_sh_t = tla.make_tensor(sel_sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sel_sh2_t = tla.make_tensor(sel_sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sel_cnt_t = tla.make_tensor(sel_cnt, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    sel_sc_t = tla.make_tensor(sel_sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    sel_kf_t = tla.make_tensor(sel_kf, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    vis_all_t = tla.make_tensor(row_vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    rr_all_t = tla.make_tensor(row_range.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    bn_all_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_all_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    thr_all_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    fl_all_t = tla.make_tensor(flags.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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

        for task in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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
                w_ub,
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
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
            # fused row selection for this task (serial placement)
            for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                row_t = tla.make_tensor(
                    scores.ptr + rr2.to(tla.Int64) * tla.Int64(max_k_pad),
                    tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
                )
                gm_oi = tla.make_tensor(
                    out_idx.ptr + rr2 * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
                )
                gm_ov = tla.make_tensor(
                    out_val.ptr + rr2 * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
                )
                gm_bi = tla.make_tensor(
                    band_i.ptr + rr2.to(tla.Int64) * tla.Int64(band_max),
                    tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)),
                )
                _li_select_row(
                    rr2,
                    vis_all_t[rr2],
                    rr_all_t[rr2, 0] - delta,
                    rr_all_t[rr2, 1] + delta,
                    (rr_all_t[rr2, 1] + delta) - (rr_all_t[rr2, 0] - delta),
                    row_t,
                    gm_oi,
                    gm_ov,
                    gm_bi,
                    bn_all_t,
                    sn_all_t,
                    thr_all_t,
                    fl_all_t,
                    sel_seg_t,
                    sel_cand_v_t,
                    sel_cand_i_t,
                    sel_base_t,
                    sel_stage_v_t,
                    sel_stage_i_t,
                    sel_bandi_t,
                    sel_hist16_t,
                    sel_hist32_t,
                    sel_sh_t,
                    sel_sh2_t,
                    sel_cnt_t,
                    sel_sc_t,
                    sel_kf_t,
                    sel_cand_v,
                    sel_cand_i,
                    sel_seg,
                    sel_sc,
                    max_k_pad,
                    topk,
                    candidate_cap,
                    band_max,
                    delta,
                    selector_seg,
                    256,
                    write_values,
                )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _packed_li_scan(hist32_t, sh_t, sh2_t, sc_t):
    """Find the unique bin straddling rank using a warp-local suffix scan."""
    tid = tla.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    count = hist32_t[tid].to(tla.Int32)
    local_suffix = count
    for distance in (1, 2, 4, 8, 16):
        other = tla.arch.shuffle_sync_down(local_suffix, distance, 32)
        if lane + distance < 32:
            local_suffix = local_suffix + other
    if lane == 0:
        sh_t[warp] = local_suffix
    if tid == 0:
        sc_t[0] = -1
        sc_t[2] = 0
        sc_t[3] = 0
    tla.arch.sync_threads()

    # Every eight-lane group scans the eight warp totals. This gives
    # each warp its strictly higher bins without another shared scan.
    coarse_lane = lane % 8
    coarse_suffix = sh_t[coarse_lane]
    for step in (1, 2, 4):
        coarse_other = tla.arch.shuffle_sync_down(coarse_suffix, step, 8)
        if coarse_lane + step < 8:
            coarse_suffix = coarse_suffix + coarse_other
    higher_warps = tla.arch.shuffle_sync(coarse_suffix, (warp + 1) % 8, 8)
    if warp == 7:
        higher_warps = 0
    suffix = local_suffix + higher_warps
    next_suffix = tla.arch.shuffle_sync_down(suffix, 1, 32)
    if lane == 31:
        next_suffix = higher_warps
    rank = sc_t[1]
    if suffix >= rank and (tid == 255 or next_suffix < rank):
        sc_t[0] = tid
        sc_t[2] = next_suffix
        sc_t[3] = count
    tla.arch.sync_threads()


@tla.jit
def _packed_li_collect_simd(
    seg_t,
    row_t,
    cand_v_t,
    cand_i_t,
    base_t,
    sc_t,
    vis,
    thr_v,
    SEG: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    preloaded=False,
    initial_count=0,
    index_offset: tla.Constexpr[int] = 0,
):
    """SIMD compaction of row_t[0:vis] elements > thr_v into cand_v/cand_i.

    The segment buffer holds two SEG-sized halves.  Each iteration prefetches
    the next segment into the free half (MTE2) while the current half is
    compared, squeezed and scattered (VECTOR); the two halves are owned through
    one mutex each, so the copy and the compaction overlap instead of being
    separated by a full ``pipe_barrier``.

    Per 64-lane chunk: mask -> squeeze compacts the kept lanes to the front,
    the compaction is written at base+lane under a lane < n mask, and base
    advances by the chunk's kept count.  ``sc_t[20]`` receives the total count
    (which may exceed CAP; the list itself keeps the first CAP entries).
    """
    GRP = SEG // 64
    m_seg0 = tla.mutex(resource="li_col_seg0", id=14)
    m_seg1 = tla.mutex(resource="li_col_seg1", id=15)
    with tla.vec.func(mode="simd"):
        tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(tla.full(initial_count, tla.Int32))
    tla.pipe_barrier(tla.pipes.ALL)
    nseg = (vis + SEG - 1) // SEG
    # Prime buffer 0 with the first segment unless the caller already staged it
    # (the histogram pass reads the same first segment and shares the copy).
    if preloaded == 0:
        m_seg0.lock(pipe=tla.pipes.MTE2)
        tla.copy(
            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(0)),
        )
        m_seg0.unlock(pipe=tla.pipes.MTE2)
    for seg in tla.range(0, nseg, 1):
        b = seg % 2
        nb = 1 - b
        if seg + 1 < nseg:
            if nb == 0:
                m_seg0.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg + 1)),
                )
                m_seg0.unlock(pipe=tla.pipes.MTE2)
            else:
                m_seg1.lock(pipe=tla.pipes.MTE2)
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(1)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg + 1)),
                )
                m_seg1.unlock(pipe=tla.pipes.MTE2)
        groups = (vis - seg * SEG + 63) // 64
        if groups > GRP:
            groups = GRP
        if b == 0:
            m_seg0.lock(pipe=tla.pipes.VECTOR)
        else:
            m_seg1.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            base = tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).load()
            lane = tla.arange(0, dtype=tla.Int32)
            zi = tla.full(0, tla.Int32)
            one = tla.full(1, tla.Int32)
            m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            # Full 64-lane groups need no idx<vis guard: the tail group (at
            # most one per segment) is the only one that can cross vis.
            nfull = (vis - seg * SEG) // 64
            if nfull > groups:
                nfull = groups
            for g in tla.range(0, nfull, 1):
                i0 = seg * SEG + g * 64
                x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(b * GRP + g)).load()
                idx = tla.arange(i0, dtype=tla.Int32)
                m = tla.cmp(x, thr_v, "gt")
                pv = tla.squeeze(x, m)
                pi = tla.squeeze(tla.add(idx, index_offset), m)
                ones = tla.add(zi, one, mask=m)
                cnt = ones.reduce(tla.ReductionOp.ADD, mask=m_all)
                nv = tla.full(cnt, tla.Int32)
                pos = tla.add(base, lane)
                keep = tla.bitwise_and(tla.cmp(lane, nv, "lt"), tla.cmp(pos, CAP, "lt"))
                tla.scatter(cand_v_t, pv, pos.bitcast(tla.UInt32), mask=keep)
                tla.scatter(cand_i_t, pi, pos.bitcast(tla.UInt32), mask=keep)
                base = tla.add(base, nv)
            for g_tail in tla.range(nfull, groups, 1):
                i0_tail = seg * SEG + g_tail * 64
                x_tail = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(b * GRP + g_tail)).load()
                idx_tail = tla.arange(i0_tail, dtype=tla.Int32)
                m_tail = tla.bitwise_and(tla.cmp(x_tail, thr_v, "gt"), tla.cmp(idx_tail, vis, "lt"))
                pv_tail = tla.squeeze(x_tail, m_tail)
                pi_tail = tla.squeeze(tla.add(idx_tail, index_offset), m_tail)
                ones_tail = tla.add(zi, one, mask=m_tail)
                cnt_tail = ones_tail.reduce(tla.ReductionOp.ADD, mask=m_all)
                nv_tail = tla.full(cnt_tail, tla.Int32)
                pos_tail = tla.add(base, lane)
                keep_tail = tla.bitwise_and(tla.cmp(lane, nv_tail, "lt"), tla.cmp(pos_tail, CAP, "lt"))
                tla.scatter(cand_v_t, pv_tail, pos_tail.bitcast(tla.UInt32), mask=keep_tail)
                tla.scatter(cand_i_t, pi_tail, pos_tail.bitcast(tla.UInt32), mask=keep_tail)
                base = tla.add(base, nv_tail)
            tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(base)
        if b == 0:
            m_seg0.unlock(pipe=tla.pipes.VECTOR)
        else:
            m_seg1.unlock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        if tla.arch.thread_idx()[0] == 0:
            sc_t[20] = base_t[0]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _packed_li_radix_accum(
    window_t,
    hist16_t,
    hist32_t,
    sc_t,
    valid,
    level: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    accumulate: tla.Constexpr[bool] = True,
):
    """Accumulate one bounded value window into the int32 histogram."""
    ng = (valid + 255) // 256
    if ng > CAP // 256:
        ng = CAP // 256
    rp4 = tla.Int32(0)
    if tla.const_expr(level >= 1):
        rp4 = sc_t[4]
    rp5 = tla.Int32(0)
    if tla.const_expr(level >= 2):
        rp5 = sc_t[5]
    rp6 = tla.Int32(0)
    if tla.const_expr(level == 3):
        rp6 = sc_t[6]
    rp21 = tla.Int32(0)
    if tla.const_expr(level == -1):
        rp21 = sc_t[21]
    with tla.vec.func(mode="simd"):
        hist_lo = tla.full(0, tla.Int16)
        hist_hi = tla.full(0, tla.Int16)
        sign_i = tla.full(-2147483648, tla.Int32)  # 0x80000000
        ones_i = tla.full(-1, tla.Int32)  # 0xffffffff
        u255 = tla.full(255, tla.Int32)
        zero_f = tla.full(0.0, tla.Float32)
        zero_i = tla.full(0, tla.Int32)
        m_h_16 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt16)
        m_h_8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        for g in tla.range(0, ng, 1):
            base = g * 256
            x0 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 0)).load()
            x1 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 1)).load()
            x2 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 2)).load()
            x3 = tla.tile_view(window_t, tla.make_shape(64), tla.make_coord(g * 4 + 3)).load()
            u0 = x0.bitcast(tla.Int32)
            u1 = x1.bitcast(tla.Int32)
            u2 = x2.bitcast(tla.Int32)
            u3 = x3.bitcast(tla.Int32)
            # Unsigned-monotone fp32 key: negatives -> ~u, non-negatives -> u | 0x80000000.
            # Bin order then equals float order at every radix level (the previous
            # signed-int32 key put all negative values above positive ones in the
            # 256-bin byte histogram, so any row whose k-th score was negative --
            # or whose candidate set mixed signs -- resolved a too-high threshold).
            k0 = tla.where(tla.cmp(x0, zero_f, "lt"), tla.bitwise_xor(u0, ones_i), tla.bitwise_or(u0, sign_i))
            k1 = tla.where(tla.cmp(x1, zero_f, "lt"), tla.bitwise_xor(u1, ones_i), tla.bitwise_or(u1, sign_i))
            k2 = tla.where(tla.cmp(x2, zero_f, "lt"), tla.bitwise_xor(u2, ones_i), tla.bitwise_or(u2, sign_i))
            k3 = tla.where(tla.cmp(x3, zero_f, "lt"), tla.bitwise_xor(u3, ones_i), tla.bitwise_or(u3, sign_i))
            t0 = tla.cmp(tla.arange(base + 0, dtype=tla.Int32), valid, "lt")
            t1 = tla.cmp(tla.arange(base + 64, dtype=tla.Int32), valid, "lt")
            t2 = tla.cmp(tla.arange(base + 128, dtype=tla.Int32), valid, "lt")
            t3 = tla.cmp(tla.arange(base + 192, dtype=tla.Int32), valid, "lt")
            if tla.const_expr(level <= 0):
                kk0 = t0
                kk1 = t1
                kk2 = t2
                kk3 = t3
            elif tla.const_expr(level == 1):
                kk0 = tla.bitwise_and(t0, tla.cmp(tla.bitwise_and(tla.shift_right(k0, 24), u255), rp4, "eq"))
                kk1 = tla.bitwise_and(t1, tla.cmp(tla.bitwise_and(tla.shift_right(k1, 24), u255), rp4, "eq"))
                kk2 = tla.bitwise_and(t2, tla.cmp(tla.bitwise_and(tla.shift_right(k2, 24), u255), rp4, "eq"))
                kk3 = tla.bitwise_and(t3, tla.cmp(tla.bitwise_and(tla.shift_right(k3, 24), u255), rp4, "eq"))
            elif tla.const_expr(level == 2):
                key16 = rp4 * 256 + rp5
                e0 = tla.cmp(tla.bitwise_and(tla.shift_right(k0, 16), tla.full(65535, tla.Int32)), key16, "eq")
                e1 = tla.cmp(tla.bitwise_and(tla.shift_right(k1, 16), tla.full(65535, tla.Int32)), key16, "eq")
                e2 = tla.cmp(tla.bitwise_and(tla.shift_right(k2, 16), tla.full(65535, tla.Int32)), key16, "eq")
                e3 = tla.cmp(tla.bitwise_and(tla.shift_right(k3, 16), tla.full(65535, tla.Int32)), key16, "eq")
                kk0 = tla.bitwise_and(t0, e0)
                kk1 = tla.bitwise_and(t1, e1)
                kk2 = tla.bitwise_and(t2, e2)
                kk3 = tla.bitwise_and(t3, e3)
            else:
                e0 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k0, 24), u255), rp4, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k0, 16), u255), rp5, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k0, 8), u255), rp6, "eq"),
                    ),
                )
                e1 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k1, 24), u255), rp4, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k1, 16), u255), rp5, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k1, 8), u255), rp6, "eq"),
                    ),
                )
                e2 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k2, 24), u255), rp4, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k2, 16), u255), rp5, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k2, 8), u255), rp6, "eq"),
                    ),
                )
                e3 = tla.bitwise_and(
                    tla.cmp(tla.bitwise_and(tla.shift_right(k3, 24), u255), rp4, "eq"),
                    tla.bitwise_and(
                        tla.cmp(tla.bitwise_and(tla.shift_right(k3, 16), u255), rp5, "eq"),
                        tla.cmp(tla.bitwise_and(tla.shift_right(k3, 8), u255), rp6, "eq"),
                    ),
                )
                kk0 = tla.bitwise_and(t0, e0)
                kk1 = tla.bitwise_and(t1, e1)
                kk2 = tla.bitwise_and(t2, e2)
                kk3 = tla.bitwise_and(t3, e3)
            shf = 24
            if tla.const_expr(level == 1):
                shf = 16
            if tla.const_expr(level == 2):
                shf = 8
            if tla.const_expr(level == 3):
                shf = 0
            if tla.const_expr(level == -1):
                shf = 0
                radix_base = rp21
                k0 = tla.min(
                    u255,
                    tla.max(
                        zero_i,
                        tla.sub(tla.bitwise_and(tla.shift_right(k0, 16), tla.full(65535, tla.Int32)), radix_base),
                    ),
                )
                k1 = tla.min(
                    u255,
                    tla.max(
                        zero_i,
                        tla.sub(tla.bitwise_and(tla.shift_right(k1, 16), tla.full(65535, tla.Int32)), radix_base),
                    ),
                )
                k2 = tla.min(
                    u255,
                    tla.max(
                        zero_i,
                        tla.sub(tla.bitwise_and(tla.shift_right(k2, 16), tla.full(65535, tla.Int32)), radix_base),
                    ),
                )
                k3 = tla.min(
                    u255,
                    tla.max(
                        zero_i,
                        tla.sub(tla.bitwise_and(tla.shift_right(k3, 16), tla.full(65535, tla.Int32)), radix_base),
                    ),
                )
            uv = tla.where(
                m_h_8,
                tla.pack(
                    tla.where(
                        m_h_16,
                        tla.pack(tla.bitwise_and(tla.shift_right(k0, shf), u255), part=tla.RegPart.LOW),
                        tla.pack(tla.bitwise_and(tla.shift_right(k1, shf), u255), part=tla.RegPart.HIGH),
                    ),
                    part=tla.RegPart.LOW,
                ),
                tla.pack(
                    tla.where(
                        m_h_16,
                        tla.pack(tla.bitwise_and(tla.shift_right(k2, shf), u255), part=tla.RegPart.LOW),
                        tla.pack(tla.bitwise_and(tla.shift_right(k3, shf), u255), part=tla.RegPart.HIGH),
                    ),
                    part=tla.RegPart.HIGH,
                ),
            )
            k01 = tla.bitwise_or(tla.pack(kk0, part=tla.RegPart.LOW), tla.pack(kk1, part=tla.RegPart.HIGH))
            k23 = tla.bitwise_or(tla.pack(kk2, part=tla.RegPart.LOW), tla.pack(kk3, part=tla.RegPart.HIGH))
            k_all = tla.bitwise_or(tla.pack(k01, part=tla.RegPart.LOW), tla.pack(k23, part=tla.RegPart.HIGH))
            hist_lo = tla.histograms(
                uv,
                hist_lo,
                tla.params.HistogramsParams(
                    mode=tla.params.HistogramsBinType.BIN0,
                    type=tla.params.HistogramsType.FREQUENCY,
                ),
                mask=k_all,
            )
            hist_hi = tla.histograms(
                uv,
                hist_hi,
                tla.params.HistogramsParams(
                    mode=tla.params.HistogramsBinType.BIN1,
                    type=tla.params.HistogramsType.FREQUENCY,
                ),
                mask=k_all,
            )
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
        tla.tile_view(hist16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
    tla.pipe_barrier(tla.pipes.ALL)
    if tla.const_expr(accumulate):
        with tla.vec.func(mode="simt", thread_block_dim=256):
            tt = tla.arch.thread_idx()[0]
            hist32_t[tt] = hist32_t[tt] + hist16_t[tt].to(tla.Int32)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _packed_li_radix_byte(
    window_t,
    seg_t,
    row_t,
    hist16_t,
    hist32_t,
    sh_t,
    sh2_t,
    sc_t,
    vis,
    level: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    STREAM: tla.Constexpr[bool],
    SHORT_SCAN: tla.Constexpr[bool] = False,
):
    """Select one byte over the complete candidate set."""
    if tla.const_expr(STREAM):
        _li_hist_zero(hist32_t)
        tla.pipe_barrier(tla.pipes.ALL)
        for seg in tla.range(0, (vis + CAP - 1) // CAP, 1):
            tla.copy(seg_t, tla.tile_view(row_t, tla.make_shape(CAP), tla.make_coord(seg)))
            tla.pipe_barrier(tla.pipes.ALL)
            valid = vis - seg * CAP
            if valid > CAP:
                valid = CAP
            _packed_li_radix_accum(seg_t, hist16_t, hist32_t, sc_t, valid, level, CAP)
    else:
        _packed_li_radix_accum(window_t, hist16_t, hist32_t, sc_t, sc_t[9], level, CAP, False)
    with tla.vec.func(mode="simt", thread_block_dim=256):
        tt = tla.arch.thread_idx()[0]
        if tla.const_expr(SHORT_SCAN):
            if tla.const_expr(STREAM):
                _li_scan_short(hist32_t, sh_t, sh2_t, sc_t)
            else:
                _li_scan_short(hist16_t, sh_t, sh2_t, sc_t)
        else:
            if tla.const_expr(STREAM):
                _packed_li_scan(hist32_t, sh_t, sh2_t, sc_t)
            else:
                _packed_li_scan(hist16_t, sh_t, sh2_t, sc_t)
        tla.arch.sync_threads()
        if tt == 0:
            if level == 0:
                sc_t[4] = sc_t[0]
            if level == 1:
                sc_t[5] = sc_t[0]
            if level == 2:
                sc_t[6] = sc_t[0]
            if level == 3:
                sc_t[7] = sc_t[0]
            sc_t[1] = sc_t[1] - sc_t[2]
            sc_t[8] = sc_t[3]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_scores_packed(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    cuts: tla.Tensor,
    packed_values: tla.Tensor,
    packed_indices: tla.Tensor,
    overflow: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    CUT_SLOPE: tla.Constexpr[float] = 0.015625,
) -> None:
    # The first eight key blocks retain their 1024 uncompressed pilot scores.
    pack_width = 32 if max_k_pad <= 49152 else 16
    pack_prefix = 1024 - 8 * pack_width
    pack_stride = (max_k_pad // 128) * pack_width + pack_prefix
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

    pack_layout = tla.make_layout(tla.make_shape(rows_per_aiv, pack_width), tla.make_stride(pack_width, 1))
    pvp = (
        tla.allocate(rows_per_aiv * pack_width, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(rows_per_aiv * pack_width, tla.Float32, tla.AddressSpace.ub, 256),
    )
    ov_t = tla.make_tensor(
        tla.allocate(rows_per_aiv * 64, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(rows_per_aiv * 64), tla.make_stride(1)),
    )
    cut_t = tla.make_tensor(
        tla.allocate(rows_per_aiv * 64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(rows_per_aiv * 64), tla.make_stride(1)),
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
        for task in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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

        for task in tla.range(tla.arch.block_idx(), ntiles, tla.arch.block_num()):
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
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tx = tla.arch.thread_idx()[0]
                for ro in tla.range_constexpr(0, rows_per_aiv, 1):
                    cut_t[ro * 64 + tx] = float("inf")
                    ov_t[ro * 64 + tx] = 0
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
                if pair == 4:
                    # Each running maximum covers sixteen sampled keys in its lane.
                    # Their mean is a cheap provisional cutoff; the selector certifies the rank.
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        lm, _ = tla.update_mask(64, tla.Float32)
                        for pp in tla.range_constexpr(0, rows_per_aiv, 1):
                            lane_max = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(pp * 2 + 1)).load()
                            upper_mean = tla.mul(
                                tla.full(lane_max.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 64
                            )
                            lane_min = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(pp * 2)).load()
                            lower_mean = tla.mul(
                                tla.full(lane_min.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 64
                            )
                            estimate = tla.add(upper_mean, tla.mul(tla.sub(upper_mean, lower_mean), CUT_SLOPE))
                            tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(pp)).store(estimate)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        pr = tla.arch.thread_idx()[0]
                        if pr < rows_per_aiv:
                            cuts[task * tile_rows + sub_id * rows_per_aiv + pr] = cut_t[pr * 64]
                    tla.pipe_barrier(tla.pipes.ALL)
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
                    packed_vt = tla.make_tensor(pvp[slot], pack_layout)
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
                            cutoff = tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(r)).load()
                            ovreg = tla.tile_view(ov_t, tla.make_shape(64), tla.make_coord(r)).load()
                            lanes = tla.arange(0, dtype=tla.Int32)
                            keep0 = tla.cmp(acc0, cutoff, "gt")
                            keep1 = tla.cmp(acc1, cutoff, "gt")
                            zero_i = tla.full(0, tla.Int32)
                            one_i = tla.full(1, tla.Int32)
                            n0 = tla.full(
                                tla.add(zero_i, one_i, mask=keep0).reduce(tla.ReductionOp.ADD, mask=mask64), tla.Int32
                            )
                            n1 = tla.full(
                                tla.add(zero_i, one_i, mask=keep1).reduce(tla.ReductionOp.ADD, mask=mask64), tla.Int32
                            )
                            ovreg = tla.max(ovreg, tla.add(n0, n1))
                            bits0 = tla.bitwise_or(
                                tla.bitwise_and(acc0.bitcast(tla.Int32), tla.full(-128, tla.Int32)), lanes
                            )
                            bits1 = tla.bitwise_or(
                                tla.bitwise_and(acc1.bitcast(tla.Int32), tla.full(-128, tla.Int32)), tla.add(lanes, 64)
                            )
                            v0 = tla.where(
                                tla.cmp(lanes, n0, "lt"),
                                tla.squeeze(bits0.bitcast(tla.Float32), keep0),
                                tla.full(float("-inf"), tla.Float32),
                            )
                            v1 = tla.squeeze(bits1.bitcast(tla.Float32), keep1)
                            lo = tla.sub(tla.full(pack_width, tla.Int32), tla.min(n1, tla.full(pack_width, tla.Int32)))
                            row_dst = tla.tile_view(packed_vt, tla.make_shape(1, pack_width), tla.make_coord(r, 0))
                            row_dst.store(v0, mask=tla.cmp(lanes, lo, "lt"))
                            hi_mask = tla.bitwise_and(tla.cmp(lanes, n1, "lt"), tla.cmp(lanes, pack_width, "lt"))
                            dest = tla.sub(tla.full(pack_width - 1, tla.Int32), lanes)
                            tla.scatter(row_dst, v1, dest.bitcast(tla.UInt32), mask=hi_mask)
                            tla.tile_view(ov_t, tla.make_shape(64), tla.make_coord(r)).store(ovreg)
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
                    row_start = (task * tile_rows + sub_id * rows_per_aiv).to(tla.Int64) * tla.Int64(pack_stride)
                    if pair < 4:
                        sample_dst = tla.make_layout(
                            tla.make_shape(rows_per_aiv, 128),
                            tla.make_stride(pack_stride, 1),
                            layoutTag=tla.arch.RowMajor,
                        )
                        tla.copy(
                            tla.make_tensor(
                                packed_values.ptr + row_start + kb.to(tla.Int64) * tla.Int64(128), sample_dst
                            ),
                            score_view,
                        )
                    else:
                        pack_off = row_start + tla.Int64(pack_prefix) + kb.to(tla.Int64) * tla.Int64(pack_width)
                        pl = tla.make_layout(
                            tla.make_shape(rows_per_aiv, pack_width),
                            tla.make_stride(pack_stride, 1),
                            layoutTag=tla.arch.RowMajor,
                        )
                        tla.copy(tla.make_tensor(packed_values.ptr + pack_off, pl), packed_vt)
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
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        overflow[rr2] = ov_t[rm2 * 64]
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_sel_packed(
    scores: tla.Tensor,  # fp32 [rows, max_k_pad]
    row_vis: tla.Tensor,  # i32 [rows]
    row_range: tla.Tensor,  # f32 [rows, 2]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    thr: tla.Tensor,  # f32 [rows]
    flags: tla.Tensor,  # i32 [rows]
    cuts: tla.Tensor,
    packed_values: tla.Tensor,
    packed_indices: tla.Tensor,
    overflow: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capc: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    segn: tla.Constexpr[int],
    phase: tla.Constexpr[int] = 3,
    write_values: tla.Constexpr[bool] = True,
) -> None:
    radix_start_t = tla.make_tensor(
        tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    )
    # The first eight key blocks retain their 1024 uncompressed pilot scores.
    pack_width = 32 if max_k_pad <= 49152 else 16
    pack_prefix = 1024 - 8 * pack_width
    pack_stride = (max_k_pad // 128) * pack_width + pack_prefix
    pack_shift = 5 if max_k_pad <= 49152 else 4
    SEG = segn
    SHORT_SCAN = topk <= 256 and SEG <= 4096
    SIMT = 256
    NPAD = (topk + 63) // 64
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.allocate(2 * SEG, f32, tla.AddressSpace.ub, 256)
    cand_v = tla.allocate(capc, f32, tla.AddressSpace.ub, 256)
    cand_i = tla.allocate(capc, i32, tla.AddressSpace.ub, 256)
    base_ub = tla.allocate(64, i32, tla.AddressSpace.ub, 256)
    stage_v = tla.allocate(topk + 64 if write_values else 64, f32, tla.AddressSpace.ub, 256)
    stage_i = tla.allocate(topk + 64, i32, tla.AddressSpace.ub, 256)
    bandi_ub = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    hist16 = tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256)
    hist32 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    sh2 = tla.allocate(256, i32, tla.AddressSpace.ub, 256)
    cnt = tla.allocate(128, i32, tla.AddressSpace.ub, 256)
    sc = tla.allocate(32, i32, tla.AddressSpace.ub, 256)
    kf = tla.allocate(128, f32, tla.AddressSpace.ub, 256)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    cand_v_t = tla.make_tensor(cand_v, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    cand_i_t = tla.make_tensor(cand_i, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    base_t = tla.make_tensor(base_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    stage_v_t = tla.make_tensor(
        stage_v, tla.make_layout(tla.make_shape(topk + 64 if write_values else 64), tla.make_stride(1))
    )
    stage_i_t = tla.make_tensor(stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    bandi_t = tla.make_tensor(bandi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh_t = tla.make_tensor(sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh2_t = tla.make_tensor(sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    kf_t = tla.make_tensor(kf, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    vis_t = tla.make_tensor(row_vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    rr_t = tla.make_tensor(row_range.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    thr_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    fl_t = tla.make_tensor(flags.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))

    with tla.vector():
        for r in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            vis = vis_t[r]
            lo_v = rr_t[r, 0] - delta
            hi_v = rr_t[r, 1] + delta
            span = hi_v - lo_v
            row_t = tla.make_tensor(
                scores.ptr + r.to(tla.Int64) * tla.Int64(max_k_pad),
                tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
            )
            gm_oi = tla.make_tensor(out_idx.ptr + r * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
            gm_ov = tla.make_tensor(out_val.ptr + r * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
            gm_bi = tla.make_tensor(
                band_i.ptr + r.to(tla.Int64) * tla.Int64(band_max),
                tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)),
            )
            if vis <= topk:
                with tla.vec.func(mode="simd"):
                    neg1 = tla.full(-1, tla.Int32)
                    ninf = tla.full(float("-inf"), tla.Float32)
                    for p in tla.range_constexpr(0, NPAD, 1):
                        tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(neg1)
                        if tla.const_expr(write_values):
                            tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(ninf)
                tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    fl_t[r] = 0
                    bn_t[r] = 0
                    sn_t[r] = 0
                    thr_t[r] = tla.Float32(float("nan"))
            tla.pipe_barrier(tla.pipes.ALL)
            if vis <= topk:
                if vis > 0:
                    nseg = (vis + SEG - 1) // SEG
                    for seg in tla.range(0, nseg, 1):
                        tla.copy(
                            tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                            tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simd"):
                            for g in tla.range_constexpr(0, NPAD, 1):
                                i0 = seg * SEG + g * 64
                                x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(g)).load()
                                idx = tla.arange(i0, dtype=tla.Int32)
                                m = tla.cmp(idx, vis, "lt")
                                if tla.const_expr(write_values):
                                    tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(g)).store(x, mask=m)
                                tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(g)).store(idx, mask=m)
                        tla.pipe_barrier(tla.pipes.ALL)
            else:
                if span <= 0.0:
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        if tla.arch.thread_idx()[0] == 0:
                            fl_t[r] = 3
                    tla.pipe_barrier(tla.pipes.ALL)
                thr0 = cuts[r]
                pack_row = tla.make_tensor(
                    packed_values.ptr + r.to(tla.Int64) * tla.Int64(pack_stride),
                    tla.make_layout(tla.make_shape(pack_stride), tla.make_stride(1)),
                )
                plen = ((vis + 127) // 128) * pack_width + pack_prefix
                mag = hi_v
                if -lo_v > mag:
                    mag = -lo_v
                # The lane tag can move the encoded FP32 by up to 127 ULP.
                pack_cut = thr0 - 0.00002 * mag - 1e-12
                if overflow[r] > pack_width:
                    _packed_li_collect_simd(
                        seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc, tla.Int32(0)
                    )
                else:
                    _packed_li_collect_simd(
                        seg_t, pack_row, cand_v_t, cand_i_t, base_t, sc_t, plen, pack_cut, SEG, capc, tla.Int32(0)
                    )
                    # Only candidates from the last 128-key block can cross this row's causal end.
                    # Compaction preserves block order and each block contributes at most pack_width entries.
                    ntail = sc_t[20]
                    if ntail > capc:
                        ntail = capc
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        tail_thread = tla.arch.thread_idx()[0]
                        tail_pos = ntail - 1 - tail_thread
                        if tail_thread < pack_width and tail_pos >= 0:
                            packed_tail = cand_i_t[tail_pos]
                            if packed_tail >= 1024:
                                tail_bits = cand_v_t[tail_pos].bitcast(tla.Int32)
                                tail_key = ((packed_tail - pack_prefix) // pack_width) * 128 + (tail_bits & 127)
                                if tail_key >= vis:
                                    cand_v_t[tail_pos] = float("-inf")
                    tla.pipe_barrier(tla.pipes.ALL)
                dense_repair = tla.Int32(0)
                if sc_t[20] < topk:
                    thr0 = thr0 - (hi_v - lo_v) * 0.04
                    _packed_li_collect_simd(
                        seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc, tla.Int32(0)
                    )
                    dense_repair = tla.Int32(1)
                nc = sc_t[20]
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tf = tla.arch.thread_idx()[0]
                    if tf == 0:
                        if nc > capc:
                            fl_t[r] = 1
                        if nc < topk:
                            fl_t[r] = 4
                        sc_t[9] = nc
                        if sc_t[9] > capc:
                            sc_t[9] = capc
                        sc_t[8] = sc_t[9]
                        sc_t[1] = topk
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(phase >= 3):
                    with tla.vec.func(mode="simd"):
                        rf = tla.full(thr0, tla.Float32)
                        rb = rf.bitcast(tla.Int32)
                        rk = tla.where(
                            tla.cmp(rf, tla.full(0.0, tla.Float32), "lt"),
                            tla.bitwise_xor(rb, tla.full(-1, tla.Int32)),
                            tla.bitwise_or(rb, tla.full(-2147483648, tla.Int32)),
                        )
                        window_start = tla.sub(tla.bitwise_and(tla.shift_right(rk, 16), tla.full(65535, tla.Int32)), 1)
                        tla.tile_view(radix_start_t, tla.make_shape(64), tla.make_coord(0)).store(window_start)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        if tla.arch.thread_idx()[0] == 0:
                            sc_t[21] = radix_start_t[0]
                    tla.pipe_barrier(tla.pipes.ALL)
                    _packed_li_radix_byte(
                        cand_v_t,
                        cand_v_t,
                        row_t,
                        hist16_t,
                        hist32_t,
                        sh_t,
                        sh2_t,
                        sc_t,
                        vis,
                        -1,
                        capc,
                        False,
                        SHORT_SCAN,
                    )
                    if sc_t[0] > 0 and sc_t[0] < 255:
                        with tla.vec.func(mode="simt", thread_block_dim=64):
                            if tla.arch.thread_idx()[0] == 0:
                                key16 = sc_t[21] + sc_t[0]
                                sc_t[4] = key16 // 256
                                sc_t[5] = key16 % 256
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        with tla.vec.func(mode="simt", thread_block_dim=64):
                            if tla.arch.thread_idx()[0] == 0:
                                sc_t[1] = topk
                                sc_t[8] = sc_t[9]
                        tla.pipe_barrier(tla.pipes.ALL)
                        for lv in tla.range_constexpr(0, 2, 1):
                            _packed_li_radix_byte(
                                cand_v_t,
                                cand_v_t,
                                row_t,
                                hist16_t,
                                hist32_t,
                                sh_t,
                                sh2_t,
                                sc_t,
                                vis,
                                lv,
                                capc,
                                False,
                                SHORT_SCAN,
                            )
                    _packed_li_radix_byte(
                        cand_v_t,
                        cand_v_t,
                        row_t,
                        hist16_t,
                        hist32_t,
                        sh_t,
                        sh2_t,
                        sc_t,
                        vis,
                        2,
                        capc,
                        False,
                        SHORT_SCAN,
                    )
                    _li_thr_from_bytes(sc_t, kf_t, 3)
                kth_lower = kf_t[0]
                kth_upper = kf_t[64]
                ncl = sc_t[9]
                decode_flag = tla.Int32(0)
                if overflow[r] <= pack_width and dense_repair == 0:
                    decode_flag = tla.Int32(1)
                with tla.vec.func(mode="simd"):
                    lane = tla.arange(0, dtype=i32)
                    zero = tla.full(0, i32)
                    one = tla.full(1, i32)
                    live = tla.full(ncl, i32)
                    m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=f32)
                    strict_base = tla.full(0, i32)
                    band_base = tla.full(0, i32)
                    for group in tla.range(0, (ncl + 63) // 64, 1):
                        x = tla.tile_view(cand_v_t, tla.make_shape(64), tla.make_coord(group)).load()
                        i = tla.tile_view(cand_i_t, tla.make_shape(64), tla.make_coord(group)).load()
                        packed_i = i
                        mapped = tla.add(
                            tla.shift_left(tla.shift_right(tla.sub(packed_i, pack_prefix), pack_shift), 7),
                            tla.bitwise_and(x.bitcast(tla.Int32), tla.full(127, tla.Int32)),
                        )
                        is_encoded = tla.bitwise_and(
                            tla.cmp(tla.full(decode_flag, i32), zero, "gt"), tla.cmp(packed_i, 1024, "ge")
                        )
                        i = tla.where(is_encoded, mapped, packed_i)
                        valid = tla.cmp(tla.add(lane, group * 64), live, "lt")
                        # Every original score shares its high 25 interval_bits with the stored score.
                        # Radix examines only the high 24 interval_bits, so the kth interval is unchanged.
                        interval_bits = x.bitcast(tla.Int32)
                        endpoint_a = tla.bitwise_and(interval_bits, tla.full(-128, tla.Int32)).bitcast(tla.Float32)
                        endpoint_b = tla.bitwise_or(interval_bits, tla.full(127, tla.Int32)).bitcast(tla.Float32)
                        least = tla.min(endpoint_a, endpoint_b)
                        most = tla.max(endpoint_a, endpoint_b)
                        definitely_above = tla.sub(least, kth_upper)
                        possibly_above = tla.sub(most, kth_lower)
                        strict = tla.bitwise_and(valid, tla.cmp(definitely_above, delta, "gt"))
                        band = tla.bitwise_and(
                            valid,
                            tla.bitwise_and(
                                tla.cmp(definitely_above, delta, "le"), tla.cmp(possibly_above, -delta, "ge")
                            ),
                        )
                        strict_count = tla.full(
                            tla.add(zero, one, mask=strict).reduce(tla.ReductionOp.ADD, mask=m_all), i32
                        )
                        band_count = tla.full(
                            tla.add(zero, one, mask=band).reduce(tla.ReductionOp.ADD, mask=m_all), i32
                        )
                        strict_pos = tla.add(strict_base, lane)
                        band_pos = tla.add(band_base, lane)
                        keep_strict = tla.bitwise_and(
                            tla.cmp(lane, strict_count, "lt"), tla.cmp(strict_pos, topk, "lt")
                        )
                        keep_band = tla.bitwise_and(tla.cmp(lane, band_count, "lt"), tla.cmp(band_pos, band_max, "lt"))
                        if tla.const_expr(write_values):
                            tla.scatter(
                                stage_v_t, tla.squeeze(x, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict
                            )
                        tla.scatter(stage_i_t, tla.squeeze(i, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                        tla.scatter(bandi_t, tla.squeeze(i, band), band_pos.bitcast(tla.UInt32), mask=keep_band)
                        strict_base = tla.add(strict_base, strict_count)
                        band_base = tla.add(band_base, band_count)
                    tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(0)).store(strict_base)
                    tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(1)).store(band_base)
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    if tla.arch.thread_idx()[0] == 0:
                        nstrict = cnt_t[0]
                        nband = cnt_t[64]
                        sn_t[r] = nstrict
                        bn_t[r] = nband
                        thr_t[r] = kth_lower
                        if kth_lower - thr0 <= delta:
                            fl_t[r] = 5
                        if nband > band_max:
                            fl_t[r] = 2
                        if nstrict + nband < topk:
                            fl_t[r] = 4
                tla.pipe_barrier(tla.pipes.ALL)
                inline_band = False
                if tla.const_expr(not write_values):
                    inline_band = cnt_t[0] + cnt_t[64] == topk and fl_t[r] == 0
                if inline_band:
                    # The full band fits exactly. Its order cannot change the
                    # TopK set and there is no requested score to recompute.
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        lead = tla.arch.thread_idx()[0]
                        nstrict_emit = cnt_t[0]
                        nband_emit = cnt_t[64]
                        for out_item in tla.range(lead, nband_emit, SIMT):
                            stage_i_t[nstrict_emit + out_item] = bandi_t[out_item]
                        if lead == 0:
                            bn_t[r] = 0
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    band_len = cnt_t[64]
                    remaining = topk - cnt_t[0]
                    if band_len <= 8 and remaining > 0 and remaining < band_len and fl_t[r] == 0:
                        # Certify a gap in the full FP32 scores before spending exact FMA work.
                        with tla.vec.func(mode="simt", thread_block_dim=32):
                            lane_b = tla.arch.thread_idx()[0]
                            v_b = tla.Float32(float("-inf"))
                            id_b = tla.Int32(0)
                            if lane_b < band_len:
                                id_b = bandi_t[lane_b]
                                v_b = row_t[id_b]
                            rank_b = tla.Int32(0)
                            for bi in tla.range_constexpr(0, 8, 1):
                                oth = tla.arch.shuffle_sync(v_b, bi, 32)
                                if bi < band_len:
                                    if oth > v_b or (oth == v_b and bi < lane_b):
                                        rank_b = rank_b + 1
                            if lane_b < band_len:
                                if rank_b == remaining - 1:
                                    kf_t[0] = v_b
                                if rank_b == remaining:
                                    kf_t[64] = v_b
                            tla.arch.sync_threads()
                            if kf_t[0] - kf_t[64] > 2.0 * delta:
                                if lane_b < band_len and rank_b < remaining:
                                    stage_i_t[cnt_t[0] + rank_b] = id_b
                                if lane_b == 0:
                                    bn_t[r] = 0
                        tla.pipe_barrier(tla.pipes.ALL)
                    if band_len <= 64:
                        tla.copy(
                            tla.tile_view(gm_bi, tla.make_shape(64), tla.make_coord(0)),
                            tla.tile_view(bandi_t, tla.make_shape(64), tla.make_coord(0)),
                        )
                    else:
                        tla.copy(gm_bi, bandi_t)
            tla.copy(gm_oi, tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)))
            if tla.const_expr(write_values):
                tla.copy(gm_ov, tla.tile_view(stage_v_t, tla.make_shape(topk), tla.make_coord(0)))
            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_medium_row_unrolled(
    q_t,
    k_t,
    k_ub,
    k32_t,
    k32_ub,
    k32_2d,
    q64_t,
    wv_t,
    prod_t,
    ex_t,
    bi_t,
    wf,
    key,
    oi_t,
    ov_t,
    r,
    nb,
    sn,
    kbase,
    n_head,
    head_dim,
    topk,
    compact_refine,
    write_values,
    local_output: tla.Constexpr[bool] = False,
):
    SIMT = 256
    f32 = tla.Float32
    dtype = key.ptr.dtype
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        tw = tla.arch.thread_idx()[0]
        if tla.const_expr(compact_refine):
            for ld in tla.range(tw, head_dim * n_head, SIMT):
                h = (ld // 4) % n_head
                d = (ld // (4 * n_head)) * 4 + ld % 4
                q64_t[d * 64 + h] = q_t[h * head_dim + d].to(f32)
        else:
            for ld in tla.range(tw, head_dim * 64, SIMT):
                h = ld % 64
                d = ld // 64
                x = tla.Float32(0.0)
                if h < n_head:
                    x = q_t[h * head_dim + d].to(f32)
                q64_t[ld] = x
        if tw < 64:
            vw = tla.Float32(0.0)
            if tw < n_head:
                vw = wf[r * n_head + tw].to(f32)
            wv_t[tw] = vw
    tla.pipe_barrier(tla.pipes.ALL)
    for jb in tla.range(0, nb, 1):
        kg = tla.make_tensor(
            key.ptr + (kbase + bi_t[jb]).to(tla.Int64) * tla.Int64(head_dim),
            tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)),
        )
        tla.copy(k_t, kg)
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(compact_refine and dtype == tla.BFloat16):
            li_widen_key_bf16(k32_ub, k_ub)
        elif tla.const_expr(compact_refine and dtype == tla.Float16):
            li_widen_key_fp16(k32_ub, k_ub)
        else:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tk = tla.arch.thread_idx()[0]
                for d2 in tla.range(tk, head_dim, SIMT):
                    k32_t[d2] = k_t[d2].to(f32)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            acc = tla.full(0.0, f32)
            for dgroup in tla.range(0, head_dim // 8, 1):
                for doff in tla.range_constexpr(0, 8, 1):
                    d3 = dgroup * 8 + doff
                    av = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                    bv = tla.tile_view(k32_2d, tla.make_shape(1, 1), tla.make_coord(0, d3)).load(
                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    acc = li_fma(av, bv, acc)
            zero_f = tla.full(0.0, f32)
            m64, _ = tla.update_mask(64, f32)
            r64 = tla.max(acc, zero_f, mask=m64)
            w64 = tla.tile_view(wv_t, tla.make_shape(64), tla.make_coord(0)).load()
            p64 = tla.mul(r64, w64, mask=m64)
            tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(p64)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tr = tla.arch.thread_idx()[0]
            if tr == 0:
                a0 = tla.Float32(0.0)
                a1 = tla.Float32(0.0)
                if tla.const_expr(compact_refine):
                    for h in tla.range_constexpr(0, n_head // 2, 1):
                        a0 = a0 + prod_t[h]
                    for h2 in tla.range_constexpr(n_head // 2, n_head, 1):
                        a1 = a1 + prod_t[h2]
                else:
                    for h in tla.range(0, n_head // 2, 1):
                        a0 = a0 + prod_t[h]
                    for h2 in tla.range(n_head // 2, n_head, 1):
                        a1 = a1 + prod_t[h2]
                ex_t[jb] = a0 + a1
        tla.pipe_barrier(tla.pipes.ALL)
    # exact ranking of the band (value desc, index asc)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        ti = tla.arch.thread_idx()[0]
        for i in tla.range(ti, nb, SIMT):
            vi = ex_t[i]
            ii = bi_t[i]
            rk = tla.Int32(0)
            for j in tla.range(0, nb, 1):
                vj = ex_t[j]
                if vj > vi:
                    rk = rk + 1
                else:
                    if vj == vi:
                        if bi_t[j] < ii:
                            rk = rk + 1
            if sn + rk < topk:
                oi_t[(0 if local_output else r * topk) + sn + rk] = ii
                if tla.const_expr(write_values):
                    ov_t[r * topk + sn + rk] = vi
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_refine_compact_work(
    q: tla.Tensor,  # input dtype [rows, n_head, head_dim]
    w: tla.Tensor,  # fp32 [rows, n_head]
    key: tla.Tensor,  # input dtype [krows, head_dim]  (single key head)
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    tko: tla.Tensor,  # i32 [ntiles]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    flags: tla.Tensor,
    work_ids: tla.Tensor,  # i32 [rows] compacted active rows (band_n>0, flags==0)
    work_n: tla.Tensor,  # i32 [1] active row count
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    write_values: tla.Constexpr[bool],
) -> None:
    """Recompute the boundary band with the golden's FMA order and rank it.

    The key has a single head, so the per-dim key value broadcasts to every
    head lane; the query row is transposed once per row with a strided gather.
    """
    f32 = tla.Float32
    i32 = tla.Int32
    dtype = key.ptr.dtype

    q_ub = tla.allocate(n_head * head_dim, dtype, tla.AddressSpace.ub, 256)
    k_ub = tla.allocate(head_dim, dtype, tla.AddressSpace.ub, 256)
    k32_ub = tla.allocate(head_dim, f32, tla.AddressSpace.ub, 256)
    q64 = tla.allocate(head_dim * 64, f32, tla.AddressSpace.ub, 256)
    wv_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    prod_ub = tla.allocate(64, f32, tla.AddressSpace.ub, 256)
    ex_ub = tla.allocate(band_max, f32, tla.AddressSpace.ub, 256)
    bi_ub = tla.allocate(band_max, i32, tla.AddressSpace.ub, 256)
    q_t = tla.make_tensor(q_ub, tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)))
    k_t = tla.make_tensor(k_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_t = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_2d = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(1, head_dim), tla.make_stride(head_dim, 1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ex_t = tla.make_tensor(ex_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    bi_t = tla.make_tensor(bi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    oi_t = tla.make_tensor(out_idx.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    ov_t = tla.make_tensor(out_val.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    with tla.vector():
        block = tla.arch.block_idx()
        for wi in tla.range(0, work_n[block, 1], 1):
            r = work_ids[block, wi]
            nb = bn_t[r]
            if nb > 0 and flags[r] == 0:
                sn = sn_t[r]
                kbase = tko_t[r // tile_rows]
                band_input = band_i.ptr + r.to(tla.Int64) * tla.Int64(band_max)
                if nb <= 64:
                    first_chunk = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
                    tla.copy(tla.tile_view(bi_t, tla.make_shape(64), tla.make_coord(0)), first_chunk)
                else:
                    gm_bi = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
                    tla.copy(bi_t, gm_bi)
                gm_q = tla.make_tensor(
                    q.ptr + r.to(tla.Int64) * tla.Int64(n_head * head_dim),
                    tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)),
                )
                tla.copy(q_t, gm_q)
                tla.pipe_barrier(tla.pipes.ALL)
                _li_medium_row_unrolled(
                    q_t,
                    k_t,
                    k_ub,
                    k32_t,
                    k32_ub,
                    k32_2d,
                    q64_t,
                    wv_t,
                    prod_t,
                    ex_t,
                    bi_t,
                    wf,
                    key,
                    oi_t,
                    ov_t,
                    r,
                    nb,
                    sn,
                    kbase,
                    n_head,
                    head_dim,
                    topk,
                    True,
                    write_values,
                )
