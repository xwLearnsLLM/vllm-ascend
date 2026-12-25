# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_online_pipeline.py.
# Preserve the upstream CATLASS DSL control flow and temporary bindings.
# ruff: noqa: SIM102
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Single-pass online softmax in the three-slot 950 attention pipeline."""

from catlass import tla

from .qsfa_page_translation import CONTROL_WORDS, _TILE_BITS, _finish_indices, _start_indices
from .qsfa_phys64 import (
    _MODE2_GATHER_ROWS,
    _MODE2_QUERY_DIM,
    _MODE2_RECORD_BYTES,
    _MODE2_TOPK,
    _MODE2_UB_RECORD_BYTES,
    D_CHUNK,
    HEAD_DIM,
    KV_BLOCK,
    KV_SLOTS,
    Q_ROWS,
    V_SEGS,
    VL,
    _dm,
    _k_slot_ptr,
    _matrix_tensor,
    _matrix_tile,
    _matrix_view,
    _max,
    _mode2_finish_values,
    _mode2_guard_empty_rows,
    _mode2_load_prob,
    _mode2_pack_records,
    _mode2_fetch_query,
    _mode2_qk,
    _mode2_install_query,
    _mode2_query_prefix,
    _mode2_read_records,
    _mode2_copy_records,
    _mode2_tile_weights,
    _set_both_aiv,
    _signal_pipe,
    _single_query_insert_nz,
    _stats,
    _sum,
    _ub_p,
    _vector_layout,
    _vector_tensor,
    _vector_view,
    _wait_both_aiv,
    alloc_buffers,
    declare_sync,
    init_sync,
    l1_p_tensor,
    l1_v_seg_tensor,
    static_range,
    vec_init_from_sinks,
)


@tla.jit
def _pipeline_buffers():
    dt = tla.BFloat16
    bufs = alloc_buffers(dt)
    sync = declare_sync()
    resolved = tla.allocate(_MODE2_TOPK + KV_BLOCK + CONTROL_WORDS, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((Q_ROWS, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN))
    prob_l0_free = tla.flag('mode2_prob_l0_free', tla.pipes.CUBE, tla.pipes.MTE1, id=6)
    init_sync(sync)
    with tla.cube():
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
        for _ in static_range(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    return sync, bufs, resolved, weights, q_l1, prob_l0_free


@tla.jit
def _read32(kv, desc, raw, lock, window: tla.Constexpr[bool] = False, dense=None):
    lock.lock(pipe=tla.pipes.MTE2)
    if tla.const_expr(window and len(kv.stride) == 1):
        # The right-aligned window is contiguous within a page. A masked start
        # (0xffffffff) has lane 127 and always goes through the normal gather.
        ids = _vector_tensor(tla.recast_ptr(desc, dtype=tla.Int32), 32, 1)
        start = ids[0].to(tla.Int64) & tla.Int64(0xFFFFFFFF)
        if start % tla.Int64(128) <= tla.Int64(96):
            _mode2_copy_records(
                raw,
                kv.ptr + start * tla.Int64(_MODE2_RECORD_BYTES),
                32,
                _MODE2_RECORD_BYTES,
                tla.params.CachePolicy.NORMAL,
            )
        else:
            _mode2_read_records(raw, kv, desc, tla.Int32(32))
    else:
        _mode2_read_records(raw, kv, desc, tla.Int32(32), dense)
    lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _pack_prefetched(sync, bufs, kv, desc, weights, slot, another, dense, next_dense):
    # Keep both 32-record banks separate from the PV tile.
    rows = _MODE2_GATHER_ROWS
    start = tla.arch.sub_block_idx() * 64
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = bufs.ub_kv0 + 32 * _MODE2_UB_RECORD_BYTES
    dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, 576), dtype=tla.UInt16)
    for chunk in static_range(4):
        lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
        raw_bank = raw_a if chunk < 2 else raw_b
        raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
        pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
        packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
        row = start + chunk * rows
        lock.lock(pipe=tla.pipes.VECTOR)
        pack_lock.lock(pipe=tla.pipes.VECTOR)
        if dense:
            _mode2_pack_records(raw, packed, None)
        else:
            _mode2_pack_records(raw, packed, weights + row)
        pack_lock.unlock(pipe=tla.pipes.VECTOR)
        lock.unlock(pipe=tla.pipes.VECTOR)
        pack_lock.lock(pipe=tla.pipes.MTE3)
        if tla.const_expr(chunk == 0):
            _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 576)
        pack_lock.unlock(pipe=tla.pipes.MTE3)
        if tla.const_expr(chunk % 2 == 1):
            if another:
                # Issue the UB -> L1 copy before walking the next 32 sparse addresses.
                next_ids = desc + KV_BLOCK + start + (chunk // 2) * 32
                _read32(kv, next_ids, raw_bank, lock, dense=next_dense)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _online_tile_probabilities(scores, probs, max_read, sum_read, max_write, sum_write, decay, weights, scale):
    # Read and write slots are distinct. Compute the row maxima before publishing P.
    rows = Q_ROWS // 2
    scores = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read, rows, 1)
    sum_read = _vector_tensor(sum_read, rows, 1)
    max_write = _vector_tensor(max_write, rows, 1)
    sum_write = _vector_tensor(sum_write, rows, 1)
    decay = _vector_tensor(decay, rows, 1)
    if tla.const_expr(weights is not None):
        weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        if tla.const_expr(weights is not None):
            weight0 = _vector_view(weights, 0, VL).load()
            weight1 = _vector_view(weights, 1, VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        stat_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        max_out = _vector_view(max_write, 0, 1)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        for row in tla.range(rows):
            logits0 = tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale)
            logits1 = tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale)
            if tla.const_expr(weights is not None):
                logits0 = tla.add(logits0, weight0)
                logits1 = tla.add(logits1, weight1)
            maximum = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            max_out = max_out.store(maximum, params=stat_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        previous = max_read.load()
        peak = tla.max(max_write.load(), previous, mask=active)
        ratio = tla.exp(tla.sub(previous, peak, mask=active), mask=active)
        max_write.store(peak, mask=active)
        decay.store(ratio, mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sum_out = _vector_view(sum_write, 0, 1)
        for rp in tla.range(rows):
            center = _vector_view(max_write, rp, 1).load(params=brc)
            scaled0 = tla.mul(_matrix_tile(scores, rp, 0, 1, VL).load(), scale)
            scaled1 = tla.mul(_matrix_tile(scores, rp, VL, 1, VL).load(), scale)
            if tla.const_expr(weights is not None):
                scaled0 = tla.add(scaled0, weight0)
                scaled1 = tla.add(scaled1, weight1)
            a = tla.exp(tla.sub(scaled0, center))
            b = tla.exp(tla.sub(scaled1, center))
            total = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            sum_out = sum_out.store(total, params=stat_store)
            lo = a.to(tla.BFloat16, bf16_cast, mask=full)
            hi = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(lo, hi)
            _matrix_tile(packed, rp, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sum_write.store(
            tla.add(sum_write.load(), tla.mul(sum_read.load(), ratio, mask=active), mask=active), mask=active
        )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _publish_prob(sync, bufs, weights, scale, slot, last, zero_lse: tla.Constexpr[bool]):
    rows = Q_ROWS // 2
    peak = _max(bufs, rows, slot).ptr
    total = _sum(bufs, rows, slot).ptr
    prob = _ub_p(bufs, rows)
    _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
    sync.m_p.lock(pipe=tla.pipes.VECTOR)
    _online_tile_probabilities(
        bufs.ub_s,
        prob.ptr,
        _max(bufs, rows, 1 - slot).ptr,
        _sum(bufs, rows, 1 - slot).ptr,
        peak,
        total,
        _dm(bufs, rows, slot).ptr,
        weights,
        scale,
    )
    if last:
        _mode2_guard_empty_rows(total, peak, zero_lse)
    _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
    sync.m_p.unlock(pipe=tla.pipes.VECTOR)
    sync.m_p.lock(pipe=tla.pipes.MTE3)
    _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
    p_l1 = l1_p_tensor(bufs.l1_p, tla.BFloat16, Q_ROWS)
    tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), prob)
    sync.m_p.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _online_fix_half(sync, bufs, tile_first, part: tla.Constexpr[int]):
    m = Q_ROWS
    width = HEAD_DIM // 2
    src = tla.make_tensor(
        bufs.l0c_o + part * m * width,
        tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
    )
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(sync.o_free, tla.pipes.FIX)
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    if tile_first:
        dst = _matrix_tensor(bufs.ub_o + part * width, m, width, HEAD_DIM, 1, tla.arch.RowMajor)
        tla.copy(dst, src, params)
    else:
        dst = _matrix_tensor(
            bufs.ub_otmp_full + part * (Q_ROWS // 2) * (HEAD_DIM // 2), m, width, width, 1, tla.arch.RowMajor
        )
        tla.copy(dst, src, params)
    if tla.const_expr(part == 1):
        # The next PV may reuse L0C only after both halves reach UB.
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(sync.o_ready, tla.pipes.FIX)


@tla.jit
def _stream_value_tiles(
    sync,
    bufs,
    k_slot,
    first,
    swap_l0: tla.Constexpr[bool],
    prob_l0_free,
    preload,
    tile_first,
):
    dtype = tla.BFloat16
    m = Q_ROWS
    p_l0 = tla.make_tensor(
        bufs.l0a1 + m * D_CHUNK,
        tla.make_layout_with_tag((m, KV_BLOCK), dtype, tla.arch.zN),
    )
    if first:
        tla.wait_flag(sync.o_fix_done0)
    v_base = _k_slot_ptr(bufs, k_slot, _MODE2_QUERY_DIM)
    for seg in static_range(V_SEGS):
        bank = (seg + int(swap_l0)) % 2
        b = bufs.l0b0 if bank == 0 else bufs.l0b1
        free = sync.ab_free0 if bank == 0 else sync.ab_free1
        ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
        values = l1_v_seg_tensor(v_base + seg * KV_BLOCK * D_CHUNK, dtype)
        v_l0 = tla.make_tensor_like(b, values)
        output = tla.make_tensor(
            bufs.l0c_o + seg * m * D_CHUNK,
            tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
        )
        tla.wait_flag(free)
        tla.copy(v_l0, values)
        if tla.const_expr(seg == 0):
            if preload:
                _mode2_load_prob(sync, bufs, prob_l0_free)
        _signal_pipe(ready)
        tla.mmad(output, p_l0, v_l0, init_c=first)
        tla.set_flag(free)
        if tla.const_expr(seg == 1):
            _online_fix_half(sync, bufs, tile_first, 0)
        elif tla.const_expr(seg == 3):
            _online_fix_half(sync, bufs, tile_first, 1)
    tla.set_flag(prob_l0_free)


@tla.jit
def _unmasked(tile, dense_end, csa: tla.Constexpr[bool]):
    # CSA tile 0 is ORI, not part of the sparse prefix. It may be left-padded.
    return tile > 0 and tile < dense_end if tla.const_expr(csa) else tile < dense_end


@tla.jit
def _prime_row(sync, bufs, first_bank, resolved, csa: tla.Constexpr[bool]):
    # Only CSA tile zero reads ORI. Its successors always gather from the sparse bank.
    ids = resolved + tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    _read32(first_bank, ids, bufs.ub_kv0, sync.m_dq_rec0, csa)
    _read32(first_bank, ids + 32, bufs.ub_kv0 + 32 * _MODE2_UB_RECORD_BYTES, sync.m_dq_rec1, csa)


@tla.jit
def _stage_tile(sync, bufs, kv, resolved, weights, tile, tiles, dense_end, slot, csa: tla.Constexpr[bool]):
    desc = resolved + tile * KV_BLOCK
    mask = weights + (tile % 2) * KV_BLOCK
    dense = _unmasked(tile, dense_end, csa)
    if not dense:
        _mode2_tile_weights(desc, mask)
    _pack_prefetched(sync, bufs, kv, desc, mask, slot, tile + 1 < tiles, dense, tile + 1 < dense_end)


@tla.jit
def _cube_rows(sync, bufs, q_l1, q, control, total_tasks, prob_l0_free):
    # Q fetch overlaps the vector-side page walk. Keep the L1 ring across rows.
    origin = tla.as_numeric(0)
    for task in tla.range(tla.arch.block_idx(), total_tasks, tla.arch.block_num()):
        prefix = _mode2_query_prefix(bufs, (origin + 2) % KV_SLOTS, True)
        _mode2_fetch_query(sync, q_l1, prefix, q, task)
        _mode2_install_query(sync, bufs, prefix)
        _wait_both_aiv(sync.count_ready, tla.pipes.SCALAR)
        # Do not read a cached neighbor's count: different cores publish adjacent
        # words asynchronously, and graph replay can change the number of tiles.
        encoded = tla.arch.load_bypass_dcache(control.ptr + task.to(tla.Int64) * tla.Int64(CONTROL_WORDS))
        tiles = encoded & tla.Int32((1 << _TILE_BITS) - 1)
        for step in tla.range(tiles + 1):
            if step < tiles:
                # QK[i] also installs the probabilities for PV[i-1].
                _mode2_qk(sync, bufs, q_l1, (origin + step) % KV_SLOTS, False, prob_l0_free, step >= 1)
            if step >= 1:
                _stream_value_tiles(
                    sync, bufs, (origin + step - 1) % KV_SLOTS, True, True, prob_l0_free, step == tiles, step == 1
                )
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
        origin = (origin + tiles) % KV_SLOTS
        tla.set_flag(sync.q_l0a_free)


@tla.jit
def _online_tiles(
    sync,
    bufs,
    kv,
    resolved,
    weights,
    out,
    lse,
    sinks,
    scale,
    task,
    tiles,
    dense_end,
    has_sinks: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    first_bank,
    csa: tla.Constexpr[bool],
    pages,
    control,
    total_tasks,
    origin,
    visible,
    causal: tla.Constexpr[bool],
    has_topk: tla.Constexpr[bool],
):
    rows = Q_ROWS // 2
    if task == tla.arch.block_idx():
        _prime_row(sync, bufs, first_bank, resolved, csa)
    if tla.const_expr(has_sinks and want_lse):
        # A genuinely empty span has LSE=-inf even with sinks. This is not
        # the same as a nonempty span whose sparse slots all happen to be holes.
        if visible > 0:
            vec_init_from_sinks(sync, bufs, sinks, True)
        else:
            vec_init_from_sinks(sync, bufs, sinks, False)
    else:
        vec_init_from_sinks(sync, bufs, sinks, has_sinks)
    output_lock = sync.m_o16
    pack_lock = sync.m_dq_out0
    after = task + tla.arch.block_num()
    following = tla.as_numeric(0)
    next_visible = tla.as_numeric(0)
    next_window = tla.as_numeric(0)
    next_kept = tla.as_numeric(0)
    next_tiles = tla.as_numeric(0)
    next_full = tla.as_numeric(0)
    # At step i: stage KV[i], QK/softmax[i-1], PV[i-2], update O[i-3].
    for step in tla.range(tiles + 3):
        if step < tiles and (task == tla.arch.block_idx() or step >= 2):
            _stage_tile(sync, bufs, kv, resolved, weights, step, tiles, dense_end, (origin + step) % KV_SLOTS, csa)
        # The last pack frees both raw banks and the row's resolved IDs. Keep
        # the two live softmax masks intact while preparing the next row.
        if step == tiles - 1 and after < total_tasks:
            _signal_pipe(sync.bc_v2m)
            next_visible, next_window, next_kept = _start_indices(bufs.ub_kv0, pages, after, csa, causal)
        # Leave a step for index DMA to overlap the previous row's PV and softmax.
        if step == tiles and after < total_tasks:
            following = _finish_indices(
                sync, bufs.ub_kv0, resolved, pages, control, after, next_visible, next_window, next_kept, csa, has_topk
            )
            next_tiles = following & tla.Int32((1 << _TILE_BITS) - 1)
            next_full = following // (1 << _TILE_BITS)
            _prime_row(sync, bufs, first_bank, resolved, csa)
        if step >= 3:
            tile = step - 3
            last = tile + 1 == tiles
            for part in static_range(2):
                _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
                if last:
                    if tla.const_expr(part == 0):
                        output_lock.lock(pipe=tla.pipes.VECTOR)
                        pack_lock.lock(pipe=tla.pipes.VECTOR)
                    if tile == 0:
                        _mode2_finish_values(
                            bufs.ub_o,
                            bufs.ub_o,
                            bufs.ub_o16,
                            _dm(bufs, rows, tile % 2).ptr,
                            _sum(bufs, rows, tile % 2).ptr,
                            _max(bufs, rows, tile % 2).ptr,
                            bufs.ub_pv_stats,
                            part,
                            256,
                            False,
                            True,
                            want_lse,
                        )
                    else:
                        _mode2_finish_values(
                            bufs.ub_o,
                            bufs.ub_otmp_full + part * (Q_ROWS // 2) * (HEAD_DIM // 2),
                            bufs.ub_o16,
                            _dm(bufs, rows, tile % 2).ptr,
                            _sum(bufs, rows, tile % 2).ptr,
                            _max(bufs, rows, tile % 2).ptr,
                            bufs.ub_pv_stats,
                            part,
                            256,
                            True,
                            True,
                            want_lse,
                        )
                    if tla.const_expr(part == 1):
                        output_lock.unlock(pipe=tla.pipes.VECTOR)
                        pack_lock.unlock(pipe=tla.pipes.VECTOR)
                elif tile != 0:
                    _mode2_finish_values(
                        bufs.ub_o,
                        bufs.ub_otmp_full + part * (Q_ROWS // 2) * (HEAD_DIM // 2),
                        bufs.ub_o16,
                        _dm(bufs, rows, tile % 2).ptr,
                        _sum(bufs, rows, tile % 2).ptr,
                        _max(bufs, rows, tile % 2).ptr,
                        bufs.ub_pv_stats,
                        part,
                        256,
                        True,
                        False,
                        False,
                    )
                _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
            if last:
                row = task.to(tla.Int64) * tla.Int64(Q_ROWS) + (tla.arch.sub_block_idx() * rows).to(tla.Int64)
                layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
                output_lock.lock(pipe=tla.pipes.MTE3)
                pack_lock.lock(pipe=tla.pipes.MTE3)
                tla.copy(
                    tla.make_tensor(out.ptr + row * tla.Int64(HEAD_DIM), layout),
                    tla.make_tensor(bufs.ub_o16, layout),
                )
                if tla.const_expr(want_lse):
                    tla.copy(
                        tla.make_tensor(lse.ptr + row, _vector_layout(rows, 1)), _stats(bufs.ub_pv_stats + VL, rows)
                    )
                output_lock.unlock(pipe=tla.pipes.MTE3)
                pack_lock.unlock(pipe=tla.pipes.MTE3)
        if step >= 1 and step <= tiles:
            prev = step - 1
            if _unmasked(prev, dense_end, csa):
                _publish_prob(sync, bufs, None, scale, prev % 2, step == tiles, csa)
            else:
                _publish_prob(sync, bufs, weights + (prev % 2) * KV_BLOCK, scale, prev % 2, step == tiles, csa)
        if after < total_tasks and step >= tiles and step < tiles + 2 and step < tiles + next_tiles:
            front = step - tiles
            # Use the two drain steps only after publishing the last P, so the
            # next row can overwrite both masks. Never prime a nonexistent tile.
            _stage_tile(
                sync, bufs, kv, resolved, weights, front, next_tiles, next_full, (origin + step) % KV_SLOTS, csa
            )
    return following, next_visible


@tla.jit
def online_attention(
    q,
    ori,
    history,
    pages,
    control,
    sinks,
    out,
    lse,
    scale,
    rows,
    csa: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    has_topk: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
):
    sync, bufs, resolved, weights, q_l1, free = _pipeline_buffers()
    with tla.cube():
        _cube_rows(sync, bufs, q_l1, q, control, rows, free)
    with tla.vector():
        origin = tla.as_numeric(0)
        first = tla.arch.block_idx()
        visible, window, kept = _start_indices(bufs.ub_kv0, pages, first, csa, causal)
        encoded = _finish_indices(
            sync, bufs.ub_kv0, resolved, pages, control, first, visible, window, kept, csa, has_topk
        )
        for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            tiles = encoded & tla.Int32((1 << _TILE_BITS) - 1)
            dense_end = encoded // (1 << _TILE_BITS)
            encoded, visible = _online_tiles(
                sync,
                bufs,
                history,
                resolved,
                weights,
                out,
                lse,
                sinks,
                scale,
                task,
                tiles,
                dense_end,
                has_sinks,
                want_lse,
                ori,
                csa,
                pages,
                control,
                rows,
                origin,
                visible,
                causal,
                has_topk,
            )
            origin = (origin + tiles) % KV_SLOTS
            if tla.const_expr(has_sinks):
                _signal_pipe(sync.bc_v2m)
        tla.wait_flag(sync.count_free)
