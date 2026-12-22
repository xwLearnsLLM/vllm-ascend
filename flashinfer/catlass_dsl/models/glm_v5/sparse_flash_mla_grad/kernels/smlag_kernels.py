# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""SMLAG Cube/Vector kernel for LSE, contiguous SWA and compressed KV."""

import catlass.tla as tla

from ._attention_grad_pipeline import (
    _causal_tile_count,
    _grad_store_norms,
    _grad_accumulate_query,
    _grad_copy_pair,
    _grad_gather_pairs,
    _grad_mmad_column,
    _grad_pack_rows,
    _grad_probability_stage,
    _grad_row_dot,
    _grad_row_offset,
    _grad_check_indices,
    _grad_store_rows,
    _grad_zero,
)


@tla.kernel
def _smlag_cvc(
    q: tla.Tensor,
    dy: tla.Tensor,
    original: tla.Tensor,
    compressed: tla.Tensor,
    indices: tla.Tensor,
    dq: tla.Tensor,
    dkv: tla.Tensor,
    lse: tla.Tensor,
    saved_out: tla.Tensor,
    norms: tla.Tensor,
    ori_out: tla.Tensor,
    cmp_out: tla.Tensor,
    norm_out: tla.Tensor,
    status: tla.Tensor,
    prefix_counts: tla.Tensor,
    work_indices: tla.Tensor,
    first_visible: tla.Int32,
    scale: tla.Float32,
    first_row: tla.Int32,
    query_rows: tla.Int32,
    l2_bytes: tla.Constexpr[int],
    prefix: tla.Constexpr[bool],
    window_pad: tla.Constexpr[int],
):
    bm, bn, bk, half = 64, 128, 128, 32
    dim = 512
    in_dtype = q.ptr.dtype
    half_kv = bn // 2
    n = indices.origin_shape[1] + bn
    batches = indices.origin_shape[0]
    max_tiles = n // bn
    exchange = tla.cross_flag("gather_score_exchange")
    pds_ready = tla.cross_flag("pds_l1_ready")
    kvgrad_ready = tla.cross_flag("kv_outputs_ready")
    kvgrad_free = tla.cross_flag("kv_outputs_free")
    gather_ready = tla.cross_flag("gather_l1_ready")
    b_tile_shape = tla.make_shape(bk, bn)
    c_tile_shape = tla.make_shape(bm, bn)
    b1_ptr = tla.allocate(2 * dim * bn, in_dtype, tla.AddressSpace.l1, 512)
    a0_ptr = tla.allocate(4 * bm * bk, in_dtype, tla.AddressSpace.l0a, 512)
    b0_ptr = tla.allocate(bm * dim, in_dtype, tla.AddressSpace.l0b, 512)
    c0_ptr = tla.allocate(bm * dim, tla.Float32, tla.AddressSpace.l0c, 1024)
    a0_lock = tla.mutex("a0", id=2)
    b0_lock = tla.mutex("b0", id=3)
    rhs_lock = tla.mutex("rhs", id=1)
    qdy_ptr = tla.allocate(2 * bm * dim, in_dtype, tla.AddressSpace.l1, 512)
    dq_ptr = tla.allocate(bm * dim, tla.Float32, tla.AddressSpace.l0c, 1024)
    dq_lock = tla.mutex("dq", id=5)
    ps_ptr = tla.allocate(4 * bm * bn, in_dtype, tla.AddressSpace.l1, 512)
    c0_lock = tla.mutex("c0", id=4)

    # Split-M gives each Vector sub-core half the Cube rows in its own UB.
    fp_shape = tla.make_shape(half, bn)
    ub_layout = tla.make_layout(fp_shape, tla.make_stride(bn, 1))
    # The packet packer reuses this buffer with one extra 16-bit row of padding.
    exchange_ptr = tla.allocate(2 * half * bn + dim // 2, tla.Float32, tla.AddressSpace.ub, 256)
    score_ub = tla.make_tensor(exchange_ptr, ub_layout)
    dp_ub = tla.make_tensor(exchange_ptr + half * bn, ub_layout)
    stats_layout = tla.make_layout(tla.make_shape(half), tla.make_stride(1))
    lse_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    norm_shape = tla.make_shape(bn)
    norm_layout = tla.make_layout(norm_shape, tla.make_stride(1))
    norm_ub = tla.make_tensor(tla.allocate(bn, tla.Float32, tla.AddressSpace.ub, 256), norm_layout)
    dot_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    kv_shape = tla.make_shape(half_kv, dim)
    kv_layout = tla.make_layout(kv_shape, tla.make_stride(dim, 1))
    kv_ub = tla.make_tensor(tla.allocate(2 * half_kv * dim, in_dtype, tla.AddressSpace.ub, 256), kv_layout)
    # The compressed 16-bit keys and their FP32 gradients share the cache.
    fits_cache = compressed.origin_shape[0] * dim * 6 <= l2_bytes
    prefetch = tla.make_tensor(
        tla.allocate(half_kv * dim, in_dtype, tla.AddressSpace.ub, 256),
        kv_layout,
    )
    index_shape = tla.make_shape(half_kv)
    index_layout = tla.make_layout(index_shape, tla.make_stride(1))
    l1_view = tla.make_tensor(
        q.ptr,
        tla.make_layout(
            tla.make_shape(bn, dim),
            tla.make_stride(dim, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_transpose = tla.make_tensor(
        q.ptr,
        tla.make_layout(
            tla.make_shape(dim, bn),
            tla.make_stride(1, dim),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )

    # Match each 32-head group of dS and P with its group of Q and dY for the dKV GEMM.
    ps_shape = tla.make_shape(2 * bm, bn)
    ps_ref = tla.make_tensor(q.ptr, tla.make_layout(ps_shape, tla.make_stride(bn, 1)))
    ps_l1 = tla.make_tensor_like(ps_ptr, ps_ref, tla.arch.zN)
    ds_l1 = tla.tile_view(ps_l1, c_tile_shape, tla.make_coord(0, 0))
    ps_t_shape = tla.make_shape(bn, 2 * bm)
    ps_t_layout = tla.make_layout(ps_t_shape, tla.make_stride(1, bn), layoutTag=tla.arch.ColumnMajor)
    ps_t_ref = tla.make_tensor(q.ptr, ps_t_layout)
    # Each Vector sub-core packs dS followed by P, then transfers both in one MTE3 copy.
    probability_buffer = tla.allocate(bm * bn, in_dtype, tla.AddressSpace.ub, 256)
    paired_ref = tla.make_tensor(q.ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1)))
    paired_prob = tla.make_tensor_like(probability_buffer, paired_ref, tla.arch.zNUnAlign)
    ds_packed = tla.tile_view(paired_prob, fp_shape, tla.make_coord(0, 0))
    p_packed = tla.tile_view(paired_prob, fp_shape, tla.make_coord(1, 0))

    grad_shape = tla.make_shape(bm, dim)
    grad_full_layout = tla.make_layout(grad_shape, tla.make_stride(dim, 1))
    # Reuse the row-dot scratch for FP32 dKV. P and dS can be packed during scatter.
    dk_fp_ub = tla.make_tensor(tla.recast_ptr(kv_ub.ptr, dtype=tla.Float32), kv_layout)
    dq_shape = tla.make_shape(bm, dim // 2)
    dq_layout = tla.make_layout(dq_shape, tla.make_stride(dim, 1))
    dq_a = tla.make_tensor_like(a0_ptr, ds_l1, tla.arch.zN)
    qdy_shape = tla.make_shape(2 * bm, dim)
    qdy_view = tla.make_tensor(q.ptr, tla.make_layout(qdy_shape, tla.make_stride(dim, 1)))
    qdy_l1 = tla.make_tensor_like(qdy_ptr, qdy_view, tla.arch.zN)
    dq_ref = tla.make_tensor(dq.ptr, dq_layout)
    dkv_copy = tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    direct_copy = tla.params.CopyL0C2DstParams(unit_flag=3, atomic_mode=tla.params.AtomicMode.ADD)
    dq_copy = tla.params.CopyL0C2DstParams(unit_flag=3)

    # A Cube core owns one query row at a time and retains its dQ in L0C.
    combined_a_shape = tla.make_shape(2 * bm, bk)
    combined_a_ref = tla.make_tensor(
        q.ptr,
        tla.make_layout(
            combined_a_shape,
            tla.make_stride(bk, 1),
        ),
    )
    combined_shape = tla.make_shape(2 * bm, bn)
    combined_target = tla.make_tensor(
        dq.ptr,
        tla.make_layout(
            combined_shape,
            tla.make_stride(bn, 1),
        ),
    )
    score_and_dp = tla.make_tensor_like(c0_ptr, combined_target, tla.arch.L0Clayout)

    score_ping = tla.mutex("score_ping", id=6)
    score_pong = tla.mutex("score_pong", id=7)
    # CUBE/FIX and MTE1/CUBE use independent event channels.
    grad_pong = tla.mutex("grad_pong", id=7)
    with tla.cube():
        for batch in tla.range(tla.arch.block_idx(), batches, tla.arch.block_num()):
            nt = max_tiles
            if tla.const_expr(prefix):
                nt = _causal_tile_count(first_visible + batch + bn, max_tiles)
            rhs_lock.lock(pipe=tla.pipes.MTE2)
            q_row_tile = tla.make_tensor(q.ptr + _grad_row_offset(batch * bm, dim, batches * bm), grad_full_layout)
            dy_row_tile = tla.make_tensor(dy.ptr + _grad_row_offset(batch * bm, dim, batches * bm), grad_full_layout)
            for lane in tla.range_constexpr(2):
                subshape = tla.make_shape(half, dim)
                qdst = tla.tile_view(qdy_l1, subshape, tla.make_coord(2 * lane, 0))
                dydst = tla.tile_view(qdy_l1, subshape, tla.make_coord(2 * lane + 1, 0))
                tla.copy(qdst, tla.tile_view(q_row_tile, subshape, tla.make_coord(lane, 0)))
                tla.copy(dydst, tla.tile_view(dy_row_tile, subshape, tla.make_coord(lane, 0)))
            original_start = original.origin_shape[0] - query_rows + first_row + batch - 127
            swa_layout = tla.make_layout(tla.make_shape(bn, dim), tla.make_stride(dim, 1))
            swa_tile = tla.make_tensor(original.ptr + tla.Int64(original_start) * tla.Int64(dim), swa_layout)
            tla.copy(tla.make_tensor_like(b1_ptr, l1_view, tla.arch.zN), swa_tile)
            rhs_lock.unlock(pipe=tla.pipes.MTE2)
            rhs_lock.lock(pipe=tla.pipes.MTE1)
            dq_lock.lock(pipe=tla.pipes.CUBE)
            # Score tile i, retire dKV for tile i - 1, then consume dS for tile i.
            # The extra iteration drains the final dKV without reading a new KV tile.
            for ni in tla.range(nt + 1):
                if ni < nt:
                    l1_slot_ptr = b1_ptr + (ni % 2) * dim * bn
                    l1_rhs = tla.make_tensor_like(l1_slot_ptr, l1_transpose, tla.arch.nZ)
                    if ni > 0:
                        tla.cross_core_wait_flag(gather_ready, tla.pipes.MTE1)
                    c0_lock.lock(pipe=tla.pipes.CUBE)
                    a0_lock.lock(pipe=tla.pipes.MTE1)
                    b0_lock.lock(pipe=tla.pipes.MTE1)
                    for issue in tla.range_constexpr(dim // bk):
                        # dQ and dKV use the lower L0A bank. Start the next score on
                        # the Q/dY panel left in the upper bank by the previous tile.
                        ki = (1 + ni % 2, 0, 2 - ni % 2, 3)[issue]
                        panel_bank = 1 - issue % 2
                        score_lock = (score_ping, score_pong)[panel_bank]
                        score_a_ptr = a0_ptr + panel_bank * 2 * bm * bk
                        score_b_ptr = b0_ptr + panel_bank * bn * bk
                        b1 = tla.tile_view(l1_rhs, b_tile_shape, tla.make_coord(ki, 0))
                        qdy_tile = tla.make_tensor_like(score_a_ptr, combined_a_ref, tla.arch.zN)
                        b0 = tla.make_tensor_like(score_b_ptr, b1)
                        score_lock.lock(pipe=tla.pipes.MTE1)
                        qdy1 = tla.tile_view(qdy_l1, combined_a_shape, tla.make_coord(0, ki))
                        if tla.const_expr(issue == 0):
                            if ni == 0:
                                tla.copy(qdy_tile, qdy1)
                        else:
                            tla.copy(qdy_tile, qdy1)
                        tla.copy(b0, b1)
                        score_lock.unlock(pipe=tla.pipes.MTE1)
                        score_lock.lock(pipe=tla.pipes.CUBE)
                        last_k = 3 if issue == dim // bk - 1 else 2
                        tla.mmad(score_and_dp, qdy_tile, b0, init_c=issue == 0, unit_flag=last_k)
                        score_lock.unlock(pipe=tla.pipes.CUBE)
                    a0_lock.unlock(pipe=tla.pipes.MTE1)
                    b0_lock.unlock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.CUBE)
                    b0_lock.lock(pipe=tla.pipes.CUBE)
                    b0_lock.unlock(pipe=tla.pipes.CUBE)
                    a0_lock.unlock(pipe=tla.pipes.CUBE)
                    c0_lock.unlock(pipe=tla.pipes.CUBE)
                    c0_lock.lock(pipe=tla.pipes.FIX)
                    fix_layout = tla.make_layout(combined_shape, tla.make_stride(bn, 1))
                    score_copy = tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
                    tla.copy(tla.make_tensor(exchange_ptr, fix_layout), score_and_dp, score_copy)
                    c0_lock.unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(exchange, tla.pipes.FIX)

                if ni > 0:
                    # Keep the left operand in L0A while MTE1 and FIX alternate column banks.
                    old_ps = tla.make_tensor_like(ps_ptr + ((ni - 1) % 2) * 2 * bm * bn, ps_t_ref, tla.arch.nZ)
                    left0 = tla.make_tensor_like(a0_ptr, old_ps, tla.arch.zN)
                    a0_lock.lock(pipe=tla.pipes.MTE1)
                    tla.copy(left0, old_ps)
                    a0_lock.unlock(pipe=tla.pipes.MTE1)
                    a0_lock.lock(pipe=tla.pipes.CUBE)
                    for col_chunk in tla.range_constexpr(4):
                        bank = col_chunk % 2
                        right_lock = (b0_lock, score_ping)[bank]
                        accum_lock = (c0_lock, grad_pong)[bank]
                        wide_shape = tla.make_shape(bn, dim // 4)
                        wide_layout = tla.make_layout(wide_shape, tla.make_stride(dim, 1))
                        wide_out = tla.make_tensor(dq.ptr, wide_layout)
                        wide_acc = tla.make_tensor_like(c0_ptr + bank * bn * (dim // 4), wide_out, tla.arch.L0Clayout)
                        right = tla.tile_view(qdy_l1, tla.make_shape(2 * bm, dim // 4), tla.make_coord(0, col_chunk))
                        right0 = tla.make_tensor_like(b0_ptr + bank * 2 * bm * (dim // 4), right, tla.arch.nZ)
                        _grad_mmad_column(left0, right, right0, wide_acc, right_lock, accum_lock)
                        accum_lock.lock(pipe=tla.pipes.FIX)
                        if ni == 1:
                            ptr = dkv.ptr + (first_row + batch) * dim + col_chunk * (dim // 4)
                            tla.copy(tla.make_tensor(ptr, wide_layout), wide_acc, direct_copy)
                        else:
                            if col_chunk == 0:
                                tla.cross_core_wait_flag(kvgrad_free, tla.pipes.FIX)
                            part_dest = tla.make_tensor(dk_fp_ub.ptr + col_chunk * (dim // 4), wide_layout)
                            tla.copy(part_dest, wide_acc, dkv_copy)
                        accum_lock.unlock(pipe=tla.pipes.FIX)
                    a0_lock.unlock(pipe=tla.pipes.CUBE)
                    if ni != 1:
                        tla.cross_core_set_flag(kvgrad_ready, tla.pipes.FIX)

                if ni < nt:
                    phase_ps = tla.make_tensor_like(ps_ptr + (ni % 2) * 2 * bm * bn, ps_ref, tla.arch.zN)
                    grad_kv = tla.make_tensor_like(b1_ptr + (ni % 2) * dim * bn, l1_view, tla.arch.zN)
                    _grad_accumulate_query(
                        pds_ready,
                        a0_lock,
                        b0_lock,
                        dq_a,
                        phase_ps,
                        grad_kv,
                        b0_ptr,
                        dq_ptr,
                        dq_ref,
                        ni,
                        nt,
                        score_ping,
                        True,
                        True,
                    )
                    a0_lock.unlock(pipe=tla.pipes.CUBE)

            dq_lock.unlock(pipe=tla.pipes.CUBE)
            rhs_lock.unlock(pipe=tla.pipes.MTE1)
            dq_lock.lock(pipe=tla.pipes.FIX)
            for output_col in tla.range(2):
                q_result = tla.make_tensor_like(dq_ptr + output_col * bm * (dim // 2), dq_ref, tla.arch.L0Clayout)
                q_offset = _grad_row_offset(batch * bm, dim, batches * bm)
                q_output = tla.make_tensor(dq.ptr + q_offset + output_col * (dim // 2), dq_layout)
                tla.copy(q_output, q_result, dq_copy)
            dq_lock.unlock(pipe=tla.pipes.FIX)

    probability_stored = tla.flag("probability_stored", tla.pipes.MTE3, tla.pipes.VECTOR)
    prefetch_loaded = tla.flag("prefetch_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    packet_ready = tla.flag("packet_packed", tla.pipes.VECTOR, tla.pipes.MTE3)
    phase = tla.cross_flag("all_vector_workers", mode=0)
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        dot_input_shape = tla.make_shape(half, dim)
        dot_input_layout = tla.make_layout(dot_input_shape, tla.make_stride(dim, 1))
        dy_for_dot = tla.make_tensor(kv_ub.ptr, dot_input_layout)
        output_for_dot = tla.make_tensor(kv_ub.ptr + half * dim, dot_input_layout)
        # Each sub-core gathers and scatters the same half of every sparse tile.
        selected_shape = tla.make_shape(max_tiles - 1, half_kv)
        local_layout = tla.make_layout(selected_shape, tla.make_stride(half_kv, 1))
        source_layout = tla.make_layout(selected_shape, tla.make_stride(bn, 1))
        index_count = (max_tiles - 1) * half_kv
        in_ub_indices = index_count <= 1024
        flat_idx_layout = tla.make_layout(tla.make_shape(index_count), tla.make_stride(1))
        scalar = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
        worker = 2 * tla.arch.block_idx() + sub
        workers = 2 * tla.arch.block_num()
        if tla.const_expr(in_ub_indices):
            all_indices = tla.make_tensor(tla.allocate(index_count, tla.Int32, tla.AddressSpace.ub, 256), local_layout)
        else:
            ring_ptr = tla.allocate(4 * half_kv, tla.Int32, tla.AddressSpace.ub, 256)
            worker_gm_ptr = work_indices.ptr + tla.Int64(worker) * tla.Int64(index_count)
        original_rows = original.origin_shape[0]
        compressed_rows = compressed.origin_shape[0]
        swa_rows = batches + 127
        _grad_zero(dkv.ptr, kv_ub.ptr, (swa_rows + compressed_rows) * dim, worker, workers)
        _grad_zero(ori_out.ptr, kv_ub.ptr, (original_rows - swa_rows) * dim, worker, workers)
        if tla.const_expr(prefix):
            _grad_zero(norms.ptr, kv_ub.ptr, 2 * batches * (n - bn), worker, workers)
        tla.cross_core_set_flag(phase, tla.pipes.MTE3)
        tla.cross_core_wait_flag(phase, tla.pipes.MTE3)
        for batch in tla.range(tla.arch.block_idx(), batches, tla.arch.block_num()):
            nt = max_tiles
            if tla.const_expr(prefix):
                nt = _causal_tile_count(first_visible + batch + bn, max_tiles)
            # Group nearby cores for L2 reuse and spread groups over a large KV table.
            tile_start = 0
            if tla.const_expr(not fits_cache):
                tile_start = (batch // 4) % (nt - 1)
            index_row = indices.ptr + _grad_row_offset(batch, n - bn, batches)
            query_indices = tla.make_tensor(index_row + sub * half_kv, source_layout)
            if tla.const_expr(in_ub_indices):
                row_buf = all_indices
                check_scratch = kv_ub.ptr
            else:
                row_buf = tla.make_tensor(tla.recast_ptr(kv_ub.ptr, dtype=tla.Int32), local_layout)
                check_scratch = prefetch.ptr
            tla.copy(row_buf, query_indices)
            valid_count = tla.as_numeric(n - bn)
            window_start = tla.as_numeric(0)
            if tla.const_expr(prefix):
                count = tla.make_tensor(tla.recast_ptr(check_scratch, dtype=tla.Int32), scalar)
                tla.copy(count, tla.make_tensor(prefix_counts.ptr + batch, scalar))
                tla.pipe_barrier(tla.pipes.ALL)
                valid_count = count[0]
                if batch < window_pad:
                    window_start = window_pad - batch
            else:
                tla.pipe_barrier(tla.pipes.ALL)
                _grad_check_indices(
                    row_buf.ptr, status.ptr + 2 * batch + sub, check_scratch, index_count, (first_visible + batch) // 4
                )
            if tla.const_expr(not in_ub_indices):
                tla.copy(
                    tla.make_tensor(worker_gm_ptr, flat_idx_layout),  # pylint: disable=possibly-used-before-assignment
                    tla.make_tensor(row_buf.ptr, flat_idx_layout),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(
                    tla.make_tensor(ring_ptr, index_layout),  # pylint: disable=possibly-used-before-assignment
                    tla.make_tensor(worker_gm_ptr + tile_start * half_kv, index_layout),
                )
                tla.pipe_barrier(tla.pipes.ALL)
            row0 = batch * bm + sub * half
            tla.copy(lse_ub, tla.make_tensor(lse.ptr + row0, stats_layout))
            init_ids = all_indices.ptr + tile_start * half_kv if in_ub_indices else ring_ptr
            _grad_gather_pairs(compressed, prefetch, init_ids, index_layout, half_kv, dim)
            _grad_row_dot(dy, saved_out, row0, dy_for_dot, output_for_dot, dot_ub)
            tla.cross_core_set_flag(kvgrad_free, tla.pipes.MTE3)
            for ni in tla.range(nt + 1):
                if ni < nt:
                    phase_ps = tla.make_tensor_like(ps_ptr + (ni % 2) * 2 * bm * bn, ps_ref, tla.arch.zN)
                    phase_pair = tla.tile_view(phase_ps, c_tile_shape, tla.make_coord(sub, 0))
                    if ni > 0:
                        tla.wait_flag(probability_stored)
                    token_tile = tla.as_numeric(0)
                    start, end = window_start, tla.as_numeric(bn)
                    if tla.const_expr(prefix):
                        if ni > 0:
                            token_tile = 1 + (tile_start + ni - 1) % (nt - 1)
                            start, end = tla.as_numeric(0), bn + valid_count
                    _grad_probability_stage(
                        score_ub,
                        dp_ub,
                        dot_ub,
                        lse_ub,
                        lse_ub,
                        norm_ub,
                        p_packed,
                        ds_packed,
                        scale,
                        exchange,
                        True,
                        token_tile,
                        start,
                        end,
                        prefix,
                    )
                    tla.copy(phase_pair, paired_prob)
                    tla.cross_core_set_flag(pds_ready, tla.pipes.MTE3)
                    if ni > 0:
                        # Each Vector sub-core writes its own half-head reduction.
                        norm_tile = ni - 1
                        if tla.const_expr(not fits_cache):
                            norm_tile = (tile_start + norm_tile) % (nt - 1)
                        norm_row = _grad_row_offset(sub * batches + batch, n - bn, 2 * batches)
                        norm_ptr = norms.ptr + norm_row + norm_tile * bn
                        tla.copy(tla.make_tensor(norm_ptr, norm_layout), norm_ub)
                    if ni + 1 < nt:
                        tla.set_flag(probability_stored)
                        # Transfer the prefetched tile before reusing its UB storage.
                        tla.set_flag(prefetch_loaded)
                        tla.wait_flag(prefetch_loaded)
                        if tla.const_expr(not in_ub_indices):
                            if ni + 2 < nt:
                                next_ring_tile = (tile_start + ni + 1) % (nt - 1) if not fits_cache else ni + 1
                                tla.copy(
                                    tla.make_tensor(ring_ptr + ((ni + 1) % 4) * half_kv, index_layout),
                                    tla.make_tensor(worker_gm_ptr + next_ring_tile * half_kv, index_layout),
                                )
                                tla.pipe_barrier(tla.pipes.ALL)
                        next_l1_ptr = b1_ptr + ((ni + 1) % 2) * dim * bn
                        next_l1 = tla.make_tensor_like(next_l1_ptr, l1_view, tla.arch.zN)
                        pack_buffer = tla.recast_ptr(exchange_ptr, dtype=in_dtype)
                        # Release the raw rows once Vector consumes the final packet.
                        # MTE3 may still be reading the separate packed buffer at that point.
                        packet_rows = 16
                        packet_count = half_kv // packet_rows
                        packet_shape = tla.make_shape(packet_rows, dim)
                        packed_stored = tla.flag("packed_stored", tla.pipes.MTE3, tla.pipes.VECTOR)
                        raw_consumed = tla.flag("raw_consumed", tla.pipes.VECTOR, tla.pipes.MTE2)
                        for packet in tla.range_constexpr(packet_count):
                            if packet > 0:
                                tla.wait_flag(packed_stored)
                            raw = tla.tile_view(prefetch, packet_shape, tla.make_coord(packet, 0))
                            dest_coord = tla.make_coord(sub * packet_count + packet, 0)
                            dest = tla.tile_view(next_l1, packet_shape, dest_coord)
                            packed = _grad_pack_rows(raw, pack_buffer, packet_rows, 1)
                            if tla.const_expr(fits_cache):
                                if packet == packet_count - 1:
                                    tla.set_flag(raw_consumed)
                            tla.set_flag(packet_ready)
                            tla.wait_flag(packet_ready)
                            tla.copy(dest, packed)
                            if packet < packet_count - 1:
                                tla.set_flag(packed_stored)
                            if tla.const_expr(not fits_cache):
                                if ni + 2 < nt:
                                    # MTE2 can refill each raw packet after Vector packs it.
                                    tla.set_flag(raw_consumed)
                                    tla.wait_flag(raw_consumed)
                                    offset = packet * packet_rows
                                    future_tile = (tile_start + ni + 1) % (nt - 1)
                                    future_ids = (
                                        all_indices.ptr + future_tile * half_kv + offset
                                        if in_ub_indices
                                        else ring_ptr + ((ni + 1) % 4) * half_kv + offset
                                    )
                                    raw_dest = tla.make_tensor(prefetch.ptr + offset * dim, kv_layout)
                                    _grad_gather_pairs(compressed, raw_dest, future_ids, index_layout, packet_rows, dim)
                        if tla.const_expr(fits_cache):
                            tla.wait_flag(raw_consumed)
                        tla.cross_core_set_flag(gather_ready, tla.pipes.MTE3)
                        if tla.const_expr(fits_cache):
                            if ni + 2 < nt:
                                next_ids = (
                                    all_indices.ptr + (ni + 1) * half_kv
                                    if in_ub_indices
                                    else ring_ptr + ((ni + 1) % 4) * half_kv
                                )
                                _grad_gather_pairs(compressed, prefetch, next_ids, index_layout, half_kv, dim)
                if ni > 1:
                    output_tile = ni - 2
                    if tla.const_expr(not fits_cache):
                        output_tile = (tile_start + output_tile) % (nt - 1)
                    slot_offset = output_tile * half_kv
                    scatter_ptr = (
                        all_indices.ptr + slot_offset if in_ub_indices else ring_ptr + ((ni - 2) % 4) * half_kv
                    )
                    scatter_row_ids = tla.make_tensor(scatter_ptr, index_layout)
                    tla.cross_core_wait_flag(kvgrad_ready, tla.pipes.MTE3)
                    for out_pair in tla.range(half_kv // 2):
                        key1 = query_rows + 127 + scatter_row_ids[out_pair * 2]
                        key2 = query_rows + 127 + scatter_row_ids[out_pair * 2 + 1]
                        _grad_copy_pair(dkv, dk_fp_ub, out_pair * 2, key1, key2, dim, True)
                    if ni < nt:
                        tla.cross_core_set_flag(kvgrad_free, tla.pipes.MTE3)
            tla.pipe_barrier(tla.pipes.ALL)
        # All scatter writes must retire before any worker casts a shared gradient or combines norms.
        tla.cross_core_set_flag(phase, tla.pipes.MTE3)
        tla.cross_core_wait_flag(phase, tla.pipes.MTE2)
        _grad_store_rows(
            dkv.ptr + swa_rows * dim, cmp_out.ptr, kv_ub.ptr, compressed_rows, dim, dim, 16, worker, workers, 1.0
        )
        ori_start = ori_out.ptr + (original_rows - swa_rows) * dim
        _grad_store_rows(dkv.ptr, ori_start, kv_ub.ptr, swa_rows, dim, dim, 16, worker, workers, 1.0)
        if tla.const_expr(swa_rows % 16):
            tail_offset = (swa_rows // 16) * 16 * dim
            _grad_store_rows(
                dkv.ptr + tail_offset,
                ori_start + tail_offset,
                kv_ub.ptr,
                swa_rows % 16,
                dim,
                dim,
                1,
                worker,
                workers,
                1.0,
            )
        if tla.const_expr(compressed_rows % 16):
            tail_offset = (compressed_rows // 16) * 16 * dim
            _grad_store_rows(
                dkv.ptr + swa_rows * dim + tail_offset,
                cmp_out.ptr + tail_offset,
                kv_ub.ptr,
                compressed_rows % 16,
                dim,
                dim,
                1,
                worker,
                workers,
                1.0,
            )
        _grad_store_norms(norms, norm_out, kv_ub, n - bn, batches, worker, workers)
