"""Generalized CATLASS-DSL Cube+Vector kernel for LightningIndexer sparse_values (return_value=True)."""

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

_VALUES_CACHE = {}
_KBLOCK = 128


@tla.kernel
def li_gather_values(
    q: tla.Tensor,  # [rows * n_head, head_dim] row-major, fp16/bf16
    k: tla.Tensor,  # [krows, head_dim] row-major, fp16/bf16
    w: tla.Tensor,  # [rows * n_head] row-major, fp16/bf16
    idx: tla.Tensor,  # [rows * topk] row-major, i32
    out_val: tla.Tensor,  # [rows * topk] row-major, fp16/bf16
    k_scratch: tla.Tensor,  # [blocks * 2 * 128 * head_dim] row-major, fp16/bf16
    rows: tla.Int32,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    topk: tla.Constexpr[int],
) -> None:
    """Compute exact FP32-accumulated ReLU(QK)*w scores for the selected TopK indices.

    Supports n_head in {16, 32, 64, 128}, head_dim in {64, 128, 256}, and arbitrary topk in [1, 8192].
    """
    dtype = q.ptr.dtype
    kblock = 128
    hc_heads = 64 if n_head > 64 else n_head
    head_chunks = n_head // hc_heads
    d_step = 128 if head_dim > 128 else head_dim
    d_chunks = head_dim // d_step
    n_pairs = (topk + 255) // 256
    half_hc = hc_heads // 2

    l1_q = tla.allocate(head_chunks * d_chunks * hc_heads * d_step, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(hc_heads * d_step, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(hc_heads * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(hc_heads * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    raw_ub = tla.allocate(hc_heads * kblock, tla.Float32, tla.AddressSpace.ub, 256)
    k_ub = tla.allocate(kblock * head_dim, dtype, tla.AddressSpace.ub, 256)
    idx_ub = tla.allocate(kblock, tla.Int32, tla.AddressSpace.ub, 256)
    w_in_ub = tla.allocate(n_head, dtype, tla.AddressSpace.ub, 256)
    w_f32_ub = tla.allocate(n_head, tla.Float32, tla.AddressSpace.ub, 256)
    out_f32_ub = tla.allocate(kblock, tla.Float32, tla.AddressSpace.ub, 256)
    out_lp_ub = tla.allocate(kblock, dtype, tla.AddressSpace.ub, 256)

    m_l1q = tla.mutex(resource="gv_l1q", id=0)
    m_l1k = (tla.mutex(resource="gv_l1k0", id=1), tla.mutex(resource="gv_l1k1", id=2))
    m_l0q = tla.mutex(resource="gv_l0q", id=3)
    m_l0k = (tla.mutex(resource="gv_l0k0", id=4), tla.mutex(resource="gv_l0k1", id=5))
    m_l0c = (tla.mutex(resource="gv_l0c0", id=6), tla.mutex(resource="gv_l0c1", id=7))

    k_ready = (tla.cross_flag("gv_kr0", mode=4), tla.cross_flag("gv_kr1", mode=4))
    k_free = (tla.cross_flag("gv_kf0", mode=4), tla.cross_flag("gv_kf1", mode=4))
    c_ready = (tla.cross_flag("gv_cr0", mode=4), tla.cross_flag("gv_cr1", mode=4))
    c_free = (tla.cross_flag("gv_cf0", mode=4), tla.cross_flag("gv_cf1", mode=4))

    raw_layout = tla.make_layout(
        tla.make_shape(hc_heads, kblock),
        tla.make_stride(kblock, 1),
        layoutTag=tla.arch.RowMajor,
    )
    c_ref = tla.make_tensor(raw_ub, raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        bid = tla.arch.block_idx()
        tla.cross_core_set_flag(k_free[0], tla.pipes.MTE2, aiv_id=0)
        tla.cross_core_set_flag(k_free[1], tla.pipes.MTE2, aiv_id=1)

        gm_q_l = tla.make_layout(
            tla.make_shape(hc_heads, d_step),
            tla.make_stride(head_dim, 1),
            layoutTag=tla.arch.RowMajor,
        )
        gm_k_l = tla.make_layout(
            tla.make_shape(d_step, kblock),
            tla.make_stride(1, head_dim),
            layoutTag=tla.arch.ColumnMajor,
        )
        q_ref = tla.make_tensor(
            q.ptr,
            tla.make_layout(
                tla.make_shape(hc_heads, d_step),
                tla.make_stride(d_step, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )

        for r in tla.range(bid, rows, tla.arch.block_num()):
            m_l1q.lock(pipe=tla.pipes.MTE2)
            for hc_l in tla.range_constexpr(0, head_chunks, 1):
                for dc_l in tla.range_constexpr(0, d_chunks, 1):
                    q_off = (hc_l * d_chunks + dc_l) * hc_heads * d_step
                    gm_q = tla.make_tensor(
                        q.ptr
                        + r.to(tla.Int64) * tla.Int64(n_head * head_dim)
                        + tla.Int64(hc_l * hc_heads * head_dim + dc_l * d_step),
                        gm_q_l,
                    )
                    l1_q_t = tla.make_tensor_like(l1_q + q_off, gm_q, tla.arch.zN)
                    tla.copy(l1_q_t, gm_q)
            m_l1q.unlock(pipe=tla.pipes.MTE2)

            for _ in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    tla.cross_core_wait_flag(k_ready[slot], tla.pipes.MTE2, aiv_id=slot)
                    for hc_c in tla.range_constexpr(0, head_chunks, 1):
                        m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                        for dc_c in tla.range_constexpr(0, d_chunks, 1):
                            q_off_c = (hc_c * d_chunks + dc_c) * hc_heads * d_step
                            l1_q_src = tla.make_tensor_like(l1_q + q_off_c, q_ref, tla.arch.zN)
                            l0_q_t = tla.make_tensor_like(l0_q, l1_q_src, tla.arch.zN)
                            m_l1q.lock(pipe=tla.pipes.MTE1)
                            m_l0q.lock(pipe=tla.pipes.MTE1)
                            tla.copy(l0_q_t, l1_q_src)
                            m_l0q.unlock(pipe=tla.pipes.MTE1)
                            m_l1q.unlock(pipe=tla.pipes.MTE1)

                            gm_k = tla.make_tensor(
                                k_scratch.ptr
                                + (bid * 2 + slot).to(tla.Int64) * tla.Int64(kblock * head_dim)
                                + tla.Int64(dc_c * d_step),
                                gm_k_l,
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

                            m_l0q.lock(pipe=tla.pipes.CUBE)
                            m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                            tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=(dc_c == 0))
                            m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                            m_l0q.unlock(pipe=tla.pipes.CUBE)
                        m_l0c[slot].unlock(pipe=tla.pipes.CUBE)

                        tla.cross_core_wait_flag(c_free[slot], tla.pipes.FIX, aiv_id=slot)
                        raw_t = tla.make_tensor(raw_ub, raw_layout)
                        m_l0c[slot].lock(pipe=tla.pipes.FIX)
                        mode = (
                            tla.params.L0C2UBMode.NO_SPLIT_VEC_0 if slot == 0 else tla.params.L0C2UBMode.NO_SPLIT_VEC_1
                        )
                        tla.copy(raw_t, c_t[slot], tla.params.CopyL0C2DstParams(l0c2ub_mode=mode))
                        m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                        tla.cross_core_set_flag(c_ready[slot], tla.pipes.FIX, aiv_id=slot)
                    tla.cross_core_set_flag(k_free[slot], tla.pipes.MTE2, aiv_id=slot)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        bid = tla.arch.block_idx()
        sub_id = tla.arch.sub_block_idx()
        if sub_id == 0:
            tla.cross_core_set_flag(c_free[0], tla.pipes.VECTOR, aiv_id=0)
        else:
            tla.cross_core_set_flag(c_free[1], tla.pipes.VECTOR, aiv_id=1)

        w_in_t = tla.make_tensor(w_in_ub, tla.make_layout(tla.make_shape(n_head), tla.make_stride(1)))
        w_f32_t = tla.make_tensor(w_f32_ub, tla.make_layout(tla.make_shape(1, n_head), tla.make_stride(n_head, 1)))
        w_f32_1d = tla.make_tensor(w_f32_ub, tla.make_layout(tla.make_shape(n_head), tla.make_stride(1)))
        out_f32_t = tla.make_tensor(out_f32_ub, tla.make_layout(tla.make_shape(kblock), tla.make_stride(1)))
        out_lp_t = tla.make_tensor(out_lp_ub, tla.make_layout(tla.make_shape(kblock), tla.make_stride(1)))
        it = tla.make_tensor(idx_ub, tla.make_layout(tla.make_shape(kblock), tla.make_stride(1)))
        ub_ks = tla.make_tensor(k_ub, tla.make_layout(tla.make_shape(kblock * head_dim), tla.make_stride(1)))
        raw_view = tla.make_tensor(
            raw_ub,
            tla.make_layout(
                tla.make_shape(hc_heads, kblock),
                tla.make_stride(kblock, 1),
                origin_shape=tla.make_shape(hc_heads, kblock),
            ),
        )

        for r in tla.range(bid, rows, tla.arch.block_num()):
            gm_w = tla.make_tensor(
                w.ptr + r.to(tla.Int64) * tla.Int64(n_head),
                tla.make_layout(tla.make_shape(n_head), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
            )
            tla.copy(w_in_t, gm_w)
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=128):
                tw = tla.arch.thread_idx()[0]
                if tw < n_head:
                    w_f32_1d[tw] = w_in_t[tw].to(tla.Float32)
            tla.pipe_barrier(tla.pipes.ALL)

            for pair in tla.range(0, n_pairs, 1):
                kb = pair * 2 + sub_id
                col_base = kb * kblock
                valid_cols = topk - col_base
                if valid_cols < 0:
                    valid_cols = tla.Int32(0)
                if valid_cols > kblock:
                    valid_cols = tla.Int32(kblock)

                if valid_cols == kblock and tla.const_expr(topk % 8 == 0):
                    gm_idx = tla.make_tensor(
                        idx.ptr + r.to(tla.Int64) * tla.Int64(topk) + col_base,
                        tla.make_layout(tla.make_shape(kblock), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                    )
                    tla.copy(it, gm_idx)
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    gm_idx_row = tla.make_tensor(
                        idx.ptr + r.to(tla.Int64) * tla.Int64(topk),
                        tla.make_layout(tla.make_shape(topk), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                    )
                    with tla.vec.func(mode="simt", thread_block_dim=128):
                        ti = tla.arch.thread_idx()[0]
                        if ti < kblock:
                            it[ti] = gm_idx_row[col_base + ti] if ti < valid_cols else tla.Int32(-1)
                    tla.pipe_barrier(tla.pipes.ALL)

                for j in tla.range(0, kblock, 1):
                    ki = it[j]
                    if ki < 0:
                        ki = tla.Int32(0)
                    gm_krow = tla.make_tensor(
                        k.ptr + ki.to(tla.Int64) * tla.Int64(head_dim),
                        tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                    )
                    ub_krow = tla.make_tensor(
                        k_ub + j * head_dim,
                        tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)),
                    )
                    tla.copy(ub_krow, gm_krow)
                tla.pipe_barrier(tla.pipes.ALL)
                if sub_id == 0:
                    tla.cross_core_wait_flag(k_free[0], tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(k_free[1], tla.pipes.MTE3, aiv_id=1)
                gm_ks = tla.make_tensor(
                    k_scratch.ptr + (bid * 2 + sub_id).to(tla.Int64) * tla.Int64(kblock * head_dim),
                    tla.make_layout(tla.make_shape(kblock * head_dim), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                )
                tla.copy(gm_ks, ub_ks)
                tla.pipe_barrier(tla.pipes.ALL)
                if sub_id == 0:
                    tla.cross_core_set_flag(k_ready[0], tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_set_flag(k_ready[1], tla.pipes.MTE3, aiv_id=1)

                for hc_v in tla.range_constexpr(0, head_chunks, 1):
                    if sub_id == 0:
                        tla.cross_core_wait_flag(c_ready[0], tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(c_ready[1], tla.pipes.VECTOR, aiv_id=1)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        if tla.const_expr(hc_v == 0):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                        else:
                            acc0 = tla.tile_view(out_f32_t, tla.make_shape(64), tla.make_coord(0)).load()
                            acc1 = tla.tile_view(out_f32_t, tla.make_shape(64), tla.make_coord(1)).load()
                        accb0 = tla.full(0.0, tla.Float32)
                        accb1 = tla.full(0.0, tla.Float32)
                        for head in tla.range(0, half_hc, 1):
                            w_reg = tla.tile_view(
                                w_f32_t, tla.make_shape(1, 1), tla.make_coord(0, hc_v * hc_heads + head)
                            ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                            qk0 = tla.max(
                                tla.tile_view(raw_view, tla.make_shape(1, 64), tla.make_coord(head, 0)).load(),
                                zero_f,
                                mask=mask64,
                            )
                            acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                            qk1 = tla.max(
                                tla.tile_view(raw_view, tla.make_shape(1, 64), tla.make_coord(head, 1)).load(),
                                zero_f,
                                mask=mask64,
                            )
                            acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                        for head2 in tla.range(half_hc, hc_heads, 1):
                            w_reg2 = tla.tile_view(
                                w_f32_t, tla.make_shape(1, 1), tla.make_coord(0, hc_v * hc_heads + head2)
                            ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                            qk0b = tla.max(
                                tla.tile_view(raw_view, tla.make_shape(1, 64), tla.make_coord(head2, 0)).load(),
                                zero_f,
                                mask=mask64,
                            )
                            accb0 = tla.add(accb0, tla.mul(qk0b, w_reg2, mask=mask64), mask=mask64)
                            qk1b = tla.max(
                                tla.tile_view(raw_view, tla.make_shape(1, 64), tla.make_coord(head2, 1)).load(),
                                zero_f,
                                mask=mask64,
                            )
                            accb1 = tla.add(accb1, tla.mul(qk1b, w_reg2, mask=mask64), mask=mask64)
                        acc0 = tla.add(acc0, accb0, mask=mask64)
                        acc1 = tla.add(acc1, accb1, mask=mask64)
                        tla.tile_view(out_f32_t, tla.make_shape(64), tla.make_coord(0)).store(acc0, mask=mask64)
                        tla.tile_view(out_f32_t, tla.make_shape(64), tla.make_coord(1)).store(acc1, mask=mask64)
                    tla.pipe_barrier(tla.pipes.ALL)
                    if sub_id == 0:
                        tla.cross_core_set_flag(c_free[0], tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(c_free[1], tla.pipes.VECTOR, aiv_id=1)

                if valid_cols > 0:
                    with tla.vec.func(mode="simt", thread_block_dim=128):
                        tj = tla.arch.thread_idx()[0]
                        if tj < kblock:
                            val_f = out_f32_t[tj]
                            if it[tj] < 0:
                                val_f = tla.Float32(float("-inf"))
                            out_lp_t[tj] = val_f.to(dtype)
                    tla.pipe_barrier(tla.pipes.ALL)
                    if valid_cols == kblock and tla.const_expr(topk % 8 == 0):
                        gm_out = tla.make_tensor(
                            out_val.ptr + r.to(tla.Int64) * tla.Int64(topk) + col_base,
                            tla.make_layout(tla.make_shape(kblock), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                        )
                        tla.copy(gm_out, out_lp_t)
                    else:
                        gm_out_row = tla.make_tensor(
                            out_val.ptr + r.to(tla.Int64) * tla.Int64(topk),
                            tla.make_layout(tla.make_shape(topk), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                        )
                        with tla.vec.func(mode="simt", thread_block_dim=128):
                            tw_o = tla.arch.thread_idx()[0]
                            if tw_o < valid_cols:
                                gm_out_row[col_base + tw_o] = out_lp_t[tw_o]
                    tla.pipe_barrier(tla.pipes.ALL)


def _pad_n_head(n_head):
    if n_head <= 16:
        return 16
    if n_head <= 32:
        return 32
    if n_head <= 64:
        return 64
    return 128


def _pad_head_dim(head_dim):
    if head_dim <= 64:
        return 64
    if head_dim <= 128:
        return 128
    return 256


def _get_launcher(q_buf, k_buf, w_buf, idx_buf, out_buf, k_scratch, rows, n_pad, d_pad, topk):
    key = (torch.npu.current_device(), q_buf.dtype, n_pad, d_pad, topk)
    prepared = _VALUES_CACHE.get(key)
    if prepared is None:
        tag = tla.arch.RowMajor
        compiled = tla.compile(
            li_gather_values,
            from_dlpack(q_buf, layout_tag=tag),
            from_dlpack(k_buf, layout_tag=tag),
            from_dlpack(w_buf, layout_tag=tag),
            from_dlpack(idx_buf, layout_tag=tag),
            from_dlpack(out_buf, layout_tag=tag),
            from_dlpack(k_scratch, layout_tag=tag),
            tla.Int32(rows),
            int(n_pad),
            int(d_pad),
            int(topk),
            options="--npu-arch 3510",
        )
        prepared = PreparedLaunch(compiled)
        _VALUES_CACHE[key] = prepared
    return prepared


def _run_segment(q_seg, k_seg, w_seg, idx_seg, out_seg, k_scratch, cube_cores):
    rows, n_head, head_dim = q_seg.shape
    topk = idx_seg.shape[-1]
    if rows <= 0:
        return
    if k_seg.shape[0] <= 0:
        out_seg.fill_(float("-inf"))
        return
    n_pad = _pad_n_head(n_head)
    d_pad = _pad_head_dim(head_dim)
    if head_dim == d_pad:
        k_buf = k_seg.contiguous().reshape(-1, d_pad)
    else:
        k_buf = torch.zeros((k_seg.shape[0], d_pad), dtype=k_seg.dtype, device=k_seg.device)
        k_buf[:, :head_dim].copy_(k_seg)

    direct = out_seg.is_contiguous()
    if n_head == n_pad and head_dim == d_pad:
        q_buf = q_seg.contiguous().reshape(-1, d_pad)
        w_buf = w_seg.contiguous().reshape(-1)
        i_buf = idx_seg.contiguous().reshape(-1)
        target = (
            out_seg.reshape(-1) if direct else torch.empty(out_seg.numel(), dtype=out_seg.dtype, device=out_seg.device)
        )
        prepared = _get_launcher(q_buf, k_buf, w_buf, i_buf, target, k_scratch, rows, n_pad, d_pad, topk)
        owners = (q_buf, k_buf, w_buf, i_buf, target, k_scratch)
        prepared((*owners, int(rows)), owners, block_num=min(cube_cores, rows))
        if not direct:
            out_seg.copy_(target.view_as(out_seg))
        return

    # Bound padded Q/W memory by slabbing when padding non-native N1 or D on huge S1.
    slab = max(cube_cores * 4, 4096)
    for r0 in range(0, rows, slab):
        r1 = min(r0 + slab, rows)
        sr = r1 - r0
        q_buf = torch.zeros((sr, n_pad, d_pad), dtype=q_seg.dtype, device=q_seg.device)
        q_buf[:, :n_head, :head_dim].copy_(q_seg[r0:r1])
        w_buf = torch.zeros((sr, n_pad), dtype=w_seg.dtype, device=w_seg.device)
        w_buf[:, :n_head].copy_(w_seg[r0:r1])
        q_flat = q_buf.reshape(-1, d_pad)
        w_flat = w_buf.reshape(-1)
        i_buf = idx_seg[r0:r1].contiguous().reshape(-1)
        seg_out = out_seg[r0:r1]
        seg_direct = seg_out.is_contiguous()
        target = (
            seg_out.reshape(-1)
            if seg_direct
            else torch.empty(seg_out.numel(), dtype=seg_out.dtype, device=seg_out.device)
        )
        prepared = _get_launcher(q_flat, k_buf, w_flat, i_buf, target, k_scratch, sr, n_pad, d_pad, topk)
        owners = (q_flat, k_buf, w_flat, i_buf, target, k_scratch)
        prepared((*owners, int(sr)), owners, block_num=min(cube_cores, sr))
        if not seg_direct:
            seg_out.copy_(target.view_as(seg_out))


def compute_sparse_values(
    query,
    key,
    weights,
    sparse_indices,
    sparse_values,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
):
    """Fill sparse_values in-place for BSND (any B>=1) or TND (single or multi-segment)."""
    cube_cores, _, _ = device_topology(query.device)
    d_pad = _pad_head_dim(query.shape[-1])
    k_scratch = torch.empty((cube_cores * 2 * _KBLOCK * d_pad,), dtype=query.dtype, device=query.device)
    if query.ndim == 4:
        for batch_idx in range(query.shape[0]):
            _run_segment(
                query[batch_idx],
                key[batch_idx, :, 0, :],
                weights[batch_idx],
                sparse_indices[batch_idx, :, 0, :],
                sparse_values[batch_idx, :, 0, :],
                k_scratch,
                cube_cores,
            )
        return
    q_ends = (query.shape[0],) if actual_seq_lengths_query is None else actual_seq_lengths_query
    k_ends = (key.shape[0],) if actual_seq_lengths_key is None else actual_seq_lengths_key
    q_start = k_start = 0
    for q_end, k_end in zip(q_ends, k_ends):
        _run_segment(
            query[q_start:q_end],
            key[k_start:k_end, 0, :],
            weights[q_start:q_end],
            sparse_indices[q_start:q_end, 0, :],
            sparse_values[q_start:q_end, 0, :],
            k_scratch,
            cube_cores,
        )
        q_start, k_start = q_end, k_end
