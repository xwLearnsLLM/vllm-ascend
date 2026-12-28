# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------
"""Kimi QSFA device code: shared tiles, sparse gather, small-head and 96-head attention."""

import builtins
from dataclasses import dataclass

import catlass.tla as tla


# Tensor views and pipeline flags


def _vector_layout(count, stride):
    return tla.make_layout(tla.make_shape(count), tla.make_stride(stride))


def _matrix_layout(rows, cols, row_stride, col_stride, tag=None):
    shape = tla.make_shape(rows, cols)
    stride = tla.make_stride(row_stride, col_stride)
    if tag is None:
        return tla.make_layout(shape, stride)
    return tla.make_layout(shape, stride, layoutTag=tag)


def _vector_tensor(ptr, count, stride):
    return tla.make_tensor(ptr, _vector_layout(count, stride))


def _matrix_tensor(ptr, rows, cols, row_stride, col_stride, tag=None):
    return tla.make_tensor(ptr, _matrix_layout(rows, cols, row_stride, col_stride, tag))


def _vector_view(tensor, start, count):
    return tla.tile_view(tensor, tla.make_shape(count), tla.make_coord(start))


def _matrix_view(tensor, row, col, rows, cols):
    return tla.tile_view(tensor, tla.make_shape(rows, cols), tla.make_coord(row, col))


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _clamp_row_count(count, limit):
    if count < 0:
        count = tla.as_numeric(0)
    if count > limit:
        count = tla.as_numeric(limit)
    return count


@tla.jit
def _wait_both_aiv(flag, pipe):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _set_both_aiv(flag, pipe):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _signal_pipe(flag):
    tla.set_flag(flag)
    tla.wait_flag(flag)


@tla.jit
def _mode2_finish_values(
    previous,
    current,
    output,
    decay,
    sums,
    scratch,
    part,
    width: tla.Constexpr[int],
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    rows=None,
    compact_store: tla.Constexpr[bool] = False,
    live_heads: tla.Constexpr[int] = 0,
    tail_query=None,
):
    if tla.const_expr(rows is None):
        rows = Q_ROWS // 2
    column = part * width
    tag = tla.arch.RowMajor
    previous_tile = _matrix_tensor(previous + column, rows, width, HEAD_DIM, 1, tag)
    pitch = width if add_previous else HEAD_DIM
    first_col = 0 if add_previous else column
    value_tile = _matrix_tensor(current + first_col, rows, width, pitch, 1, tag)
    out_tile = _matrix_tensor(
        output if compact_store else output + column, rows, width, width if compact_store else HEAD_DIM, 1, tag
    )
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    inverse_tile = _vector_tensor(scratch, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        bf16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        if tla.const_expr(write_output and part == 0):
            denom = sum_tile.load()
            inverse = tla.div(tla.full(1.0, dtype=tla.Float32), denom, mask=active)
            inverse_tile.store(inverse, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        row_start = (rows - live_heads) if (tla.const_expr(live_heads > 0) and tail_query) else tla.Int32(0)
        row_count = live_heads if tla.const_expr(live_heads > 0) else rows
        for r_idx in tla.range(row_count):
            row = row_start + r_idx
            if tla.const_expr(add_previous):
                factor = _vector_view(decay_tile, row, 1).load(params=brc)
            if tla.const_expr(write_output):
                inv = _vector_view(inverse_tile, row, 1).load(params=brc)
            for group in static_range(width // VL):
                col = group * VL
                src = _matrix_tile(value_tile, row, col, 1, VL)
                value = src.load()
                if tla.const_expr(add_previous):
                    prev = _matrix_tile(previous_tile, row, col, 1, VL).load()
                    value = tla.add(value, tla.mul(prev, factor))
                if tla.const_expr(write_output):
                    value = tla.mul(value, inv)
                    result = value.to(tla.BFloat16, bf16_cast, mask=full)
                    _matrix_tile(out_tile, row, col, 1, VL).store(result, params=pack, mask=bf16)
                else:
                    _matrix_tile(previous_tile, row, col, 1, VL).store(value)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


def static_range(start, stop=None):
    if stop is None:
        return tuple(builtins.range(int(start)))
    return tuple(builtins.range(int(start), int(stop)))


# On-chip buffers and synchronization

HEAD_DIM = 512
Q_ROWS = 64
KV_BLOCK = 128
D_CHUNK = 128
NUM_D_CHUNKS = 4
V_SEGS = 4
Q_HALF = 256
KV_SLOTS = 3
KV_UNIT = 16
IDX_RING_SLOTS = 2
IDX_RING_STRIDE = 72
INIT_POP_ELE = 512


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    q_vector_ready: object
    q_vector_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_second_free: object
    q_second_ready: object
    q_l0a_free: object
    k_l1_ready0: object
    k_l1_ready1: object
    k_l1_ready2: object
    s_mm_ready: object
    s_mm_ready1: object
    s_fix_done: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    p_data_ready: object
    lse_v_mte3: object
    lse_mte3_v: object
    kv_mte2_mte3_0: object
    kv_mte2_mte3_1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    init_mte3_v: object
    init_v_mte3: object
    phy_m2v: object
    phy_s2v: object
    phy_v_mte3: object
    phy_m3v: object
    phy_m3s: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    m_dq_out1: object
    idx_m2s0: object
    idx_m2s1: object
    idx_s2m0: object
    idx_s2m1: object
    bc_m3m2: object
    bc_m3v: object
    bc_m2v: object
    bc_v2m: object
    bc_v3m: object
    p_free: object
    m_l0a0: object
    m_l0a1: object
    m_l0b0: object
    m_l0b1: object
    m_o16: object
    m_p: object
    m_sink: object
    m_l0c_o0: object
    m_l0c_o1: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object
    s2_mte2: object
    s2_rendezvous: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
    l1_ori: object
    l0a0: object
    l0a1: object
    l0b0: object
    l0b1: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_otmp_full: object
    ub_o: object
    ub_o16: object
    ub_sink: object
    ub_max: object
    ub_sum: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    ub_init: object
    ub_pv_stats: object
    ub_init_lse: object
    ub_phy_idx: object
    ub_phy_bt: object
    ub_phy_addr: object
    ub_idx_ring: object
    ub_bc_prev: object
    ub_bc_max: object
    ub_bc_sum: object
    ub_bc_w: object


@tla.jit
def declare_sync(
    need_rendezvous: bool = False,
    need_idx_ring: bool = False,
    need_lse_war: bool = False,
    need_fused_dequant: bool = False,
    two_q_slots: bool = False,
    direct_kv: bool = False,
    vector_query: bool = False,
) -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free") if direct_kv else None,
        q_vector_ready=cross("smla_q_vector_ready") if vector_query else None,
        q_vector_free=cross("smla_q_vector_free") if vector_query else None,
        s2_rendezvous=cross("smla_s2_rendezvous", mode=0) if need_rendezvous else None,
        q_second_free=tla.flag("q_second_free", tla.arch.MTE1, tla.arch.MTE2, id=4) if two_q_slots else None,
        q_second_ready=tla.flag("q_second_ready", tla.arch.MTE2, tla.arch.MTE1, id=6) if two_q_slots else None,
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.arch.MTE2, tla.arch.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.arch.MTE1, tla.arch.MTE2, id=0),
        k_l1_ready0=tla.flag("smla_k_l1_ready0", tla.arch.MTE2, tla.arch.MTE1, id=1),
        k_l1_ready1=tla.flag("smla_k_l1_ready1", tla.arch.MTE2, tla.arch.MTE1, id=2),
        k_l1_ready2=tla.flag("smla_k_l1_ready2", tla.arch.MTE2, tla.arch.MTE1, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.arch.CUBE, tla.arch.FIX, id=0),
        s_mm_ready1=tla.flag("smla_s_mm_ready1", tla.arch.CUBE, tla.arch.FIX, id=3),
        s_fix_done=tla.flag("smla_s_fix_done", tla.arch.FIX, tla.arch.CUBE, id=0),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.arch.CUBE, tla.arch.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.arch.CUBE, tla.arch.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.arch.FIX, tla.arch.CUBE, id=1),
        p_data_ready=tla.flag("smla_p_data_ready", tla.arch.VECTOR, tla.arch.MTE3, id=2),
        lse_v_mte3=tla.flag("smla_lse_v_mte3", tla.arch.VECTOR, tla.arch.MTE3, id=3),
        lse_mte3_v=tla.flag("smla_lse_mte3_v", tla.arch.MTE3, tla.arch.VECTOR, id=6) if need_lse_war else None,
        kv_mte2_mte3_0=tla.flag("smla_kv_m2m3_0", tla.arch.MTE2, tla.arch.MTE3, id=0),
        kv_mte2_mte3_1=tla.flag("smla_kv_m2m3_1", tla.arch.MTE2, tla.arch.MTE3, id=1),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.arch.MTE3, tla.arch.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.arch.MTE3, tla.arch.MTE2, id=5),
        init_mte3_v=tla.flag("smla_init_mte3_v", tla.arch.MTE3, tla.arch.VECTOR, id=0),
        init_v_mte3=tla.flag("smla_init_v_mte3", tla.arch.VECTOR, tla.arch.MTE3, id=4),
        phy_m2v=tla.flag("smla_phy_m2v", tla.arch.MTE2, tla.arch.VECTOR, id=1),
        phy_s2v=tla.flag("smla_phy_s2v", tla.arch.SCALAR, tla.arch.VECTOR, id=2),
        phy_v_mte3=tla.flag("smla_phy_v_mte3", tla.arch.VECTOR, tla.arch.MTE3, id=5),
        phy_m3v=tla.flag("smla_phy_m3v", tla.arch.MTE3, tla.arch.VECTOR, id=4),
        phy_m3s=tla.flag("smla_phy_m3s", tla.arch.MTE3, tla.arch.SCALAR, id=0),
        phy_vs=tla.flag("smla_phy_vs", tla.arch.VECTOR, tla.arch.SCALAR, id=1),
        idx_m2s0=tla.flag("smla_idx_m2s0", tla.arch.MTE2, tla.arch.SCALAR, id=2) if need_idx_ring else None,
        idx_m2s1=tla.flag("smla_idx_m2s1", tla.arch.MTE2, tla.arch.SCALAR, id=3) if need_idx_ring else None,
        idx_s2m0=tla.flag("smla_idx_s2m0", tla.arch.SCALAR, tla.arch.MTE2, id=6) if need_idx_ring else None,
        idx_s2m1=tla.flag("smla_idx_s2m1", tla.arch.SCALAR, tla.arch.MTE2, id=7) if need_idx_ring else None,
        bc_m3m2=tla.flag("smla_bc_m3m2", tla.arch.MTE3, tla.arch.MTE2, id=6),
        bc_m3v=tla.flag("smla_bc_m3v", tla.arch.MTE3, tla.arch.VECTOR, id=5),
        bc_m2v=tla.flag("smla_bc_m2v", tla.arch.MTE2, tla.arch.VECTOR, id=3),
        bc_v2m=tla.flag("smla_bc_v2m", tla.arch.VECTOR, tla.arch.MTE2, id=7),
        p_free=cross("smla_p_free"),
        bc_v3m=tla.flag("smla_bc_v3m", tla.arch.VECTOR, tla.arch.MTE3, id=6),
        ab_ready0=tla.flag("smla_ab_ready0", tla.arch.MTE1, tla.arch.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.arch.MTE1, tla.arch.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.arch.CUBE, tla.arch.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.arch.CUBE, tla.arch.MTE1, id=5),
        s2_mte2=cross("smla_s2_mte2", mode=0),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9) if need_fused_dequant else None,
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10) if need_fused_dequant else None,
        m_dq_out0=tla.mutex("smla_dq_out0", id=11) if need_fused_dequant else None,
        m_dq_out1=tla.mutex("smla_dq_out1", id=12) if need_fused_dequant else None,
        m_l0a0=tla.mutex("smla_l0a0", id=0),
        m_l0a1=tla.mutex("smla_l0a1", id=1),
        m_l0b0=tla.mutex("smla_l0b0", id=2),
        m_l0b1=tla.mutex("smla_l0b1", id=3),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
        m_l0c_o0=tla.mutex("smla_l0c_o0", id=7),
        m_l0c_o1=tla.mutex("smla_l0c_o1", id=8),
    )


@tla.jit
def init_sync(
    sync: Sync,
    staged: tla.Constexpr[bool],
    pre_phy_vs: bool = False,
    pre_bc: bool = False,
    pre_l0c2: bool = False,
    pre_idx_ring: bool = False,
) -> None:
    with tla.cube():
        tla.set_flag(sync.q_l0a_free)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        tla.set_flag(sync.s_fix_done)
        tla.set_flag(sync.o_fix_done0)
    with tla.vector():
        if tla.const_expr(staged):
            tla.set_flag(sync.kv_mte3_mte2_0)
            tla.set_flag(sync.kv_mte3_mte2_1)
        if pre_phy_vs:
            tla.set_flag(sync.phy_vs)
        if pre_idx_ring:
            tla.set_flag(sync.idx_s2m0)
            tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.s_free, tla.arch.VECTOR)
        _set_both_aiv(sync.o_free, tla.arch.VECTOR)


@tla.jit
def _drain_sync(sync, prob_free, staged: tla.Constexpr[bool]):
    # Each reuse loop returns one credit, including the initial credit on idle cores.
    with tla.cube():
        tla.wait_flag(sync.q_l0a_free)
        tla.wait_flag(sync.ab_free0)
        tla.wait_flag(sync.ab_free1)
        tla.wait_flag(sync.s_fix_done)
        tla.wait_flag(sync.o_fix_done0)
        tla.wait_flag(prob_free)
    if tla.const_expr(staged):
        with tla.vector():
            tla.wait_flag(sync.kv_mte3_mte2_0)
            tla.wait_flag(sync.kv_mte3_mte2_1)


def _take_ub(arena, count, dtype, alignment):
    if arena is None:
        return tla.allocate(count, dtype, tla.AddressSpace.ub, alignment)
    return arena.take(count, dtype, alignment)


@tla.jit
def alloc_buffers(
    dtype_in,
    row_cap=None,
    sink_cap=None,
    phy=0,
    phy_bt=0,
    bc=0,
    preload=False,
    idx_ring=False,
    rolling=False,
    kv_pad=0,
    kv_raw_pad=0,
    stat_pad=0,
    keep_q=False,
    gather32=False,
    cache_ori: tla.Constexpr[bool] = False,
    ub_arena=None,
    reuse_initial_window: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    split_decode_k: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    alias_query: tla.Constexpr[bool] = False,
    query_columns: tla.Constexpr[int] = 0,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
) -> Bufs:
    l1_p = tla.allocate(Q_ROWS * KV_BLOCK * (1 if single_p_l1 else 2), dtype_in, tla.AddressSpace.l1, 512)
    q_columns = query_columns or (D_CHUNK if alias_query else (2 if cache_ori else 4 if rolling else 3) * Q_HALF)
    l1_q = tla.allocate(Q_ROWS * q_columns, dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate((2 if rolling else KV_SLOTS) * key_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l1_ori = tla.allocate(cached_ori_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512) if cache_ori else None
    l0a_size = Q_ROWS * D_CHUNK * (2 if keep_q else 1)
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(Q_ROWS * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(Q_ROWS * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    half = Q_ROWS // 2 if row_cap is None else row_cap
    ub_s = _take_ub(ub_arena, half * KV_BLOCK * (1 if one_ub_score else 2), tla.Float32, 256)
    ub_p = _take_ub(ub_arena, half * KV_BLOCK, dtype_in, 256)
    output_elements = half * HEAD_DIM
    if tla.const_expr(reuse_initial_window):
        # Retain one Vector subblock's padded half of the initial KV window.
        output_elements = (KV_BLOCK // 2 + 1) * HEAD_DIM // 2
    # The resident-PV pass holds raw KV across the whole allocation. Replay uses
    # the front for PV and the tail for one raw-record chunk.
    raw_tail_words = _DECODE_RAW_ROWS * HEAD_DIM // 2 if split_decode_k else 0
    ub_otmp_full = _take_ub(ub_arena, output_elements + raw_tail_words, tla.Float32, 256)
    ub_o = _take_ub(ub_arena, half * HEAD_DIM, tla.Float32, 256)
    # Adjacent packed buffers use odd row strides.
    pack_rows = 2 * half + 1 if split_decode_k else half
    ub_o16 = _take_ub(ub_arena, pack_rows * HEAD_DIM, dtype_in, 256)
    sink_len = half if sink_cap is None else sink_cap
    ub_sink = _take_ub(ub_arena, sink_len, tla.Float32, 256)
    ub_max = _take_ub(ub_arena, half * 2 + stat_pad, tla.Float32, 256)
    sum_pad = VL if cache_ori else stat_pad
    ub_sum = _take_ub(ub_arena, half * 2 + sum_pad, tla.Float32, 256)
    ub_dm = _take_ub(ub_arena, half * 2, tla.Float32, 256)
    raw_rows = 2 * KV_UNIT if gather32 else KV_UNIT + kv_raw_pad
    if tla.const_expr(split_decode_k):
        ub_kv0 = tla.recast_ptr(ub_otmp_full + output_elements, dtype=dtype_in)
        ub_kv1 = ub_o16 + half * HEAD_DIM
    else:
        ub_kv0 = _take_ub(ub_arena, raw_rows * HEAD_DIM, dtype_in, 256)
        ub_kv1 = ub_o16 if gather32 else _take_ub(ub_arena, (KV_UNIT + kv_pad) * HEAD_DIM, dtype_in, 256)
    ub_init = _take_ub(ub_arena, INIT_POP_ELE, dtype_in, 256)
    ub_init_lse = _take_ub(ub_arena, INIT_POP_ELE, tla.Float32, 256)
    ub_pv_stats = _take_ub(ub_arena, 128, tla.Float32, 256) if stat_pad else None
    phy_cap = phy if phy > 0 else 1
    bt_cap = phy_bt if phy_bt > 0 else 1
    bt_cap = (bt_cap + 63) // 64 * 64
    ub_phy_idx = _take_ub(ub_arena, phy_cap, tla.Int32, 256)
    ub_phy_bt = _take_ub(ub_arena, bt_cap, tla.Int32, 256)
    ub_phy_addr = _take_ub(ub_arena, phy_cap * 2, tla.Int32, 256)
    ub_idx_ring = _take_ub(ub_arena, IDX_RING_SLOTS * IDX_RING_STRIDE, tla.Int32, 32) if idx_ring else None
    bc_cap = 1
    bc_cap8 = 1
    ub_bc_prev = _take_ub(ub_arena, bc_cap * D_CHUNK, tla.Float32, 256)
    ub_bc_max = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_sum = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_w = _take_ub(ub_arena, bc_cap8 * 2, tla.Float32, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
        l1_ori=l1_ori,
        l0a0=l0a0,
        l0a1=l0a1,
        l0b0=l0b0,
        l0b1=l0b1,
        l0c_s=l0c_s,
        l0c_o=l0c_o,
        ub_s=ub_s,
        ub_p=ub_p,
        ub_otmp_full=ub_otmp_full,
        ub_o=ub_o,
        ub_o16=ub_o16,
        ub_sink=ub_sink,
        ub_max=ub_max,
        ub_sum=ub_sum,
        ub_dm=ub_dm,
        ub_kv0=ub_kv0,
        ub_kv1=ub_kv1,
        ub_init=ub_init,
        ub_init_lse=ub_init_lse,
        ub_pv_stats=ub_pv_stats,
        ub_phy_idx=ub_phy_idx,
        ub_phy_bt=ub_phy_bt,
        ub_phy_addr=ub_phy_addr,
        ub_idx_ring=ub_idx_ring,
        ub_bc_prev=ub_bc_prev,
        ub_bc_max=ub_bc_max,
        ub_bc_sum=ub_bc_sum,
        ub_bc_w=ub_bc_w,
    )


ROPE_DIM = 64
REC_BYTES = 608


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


VL = 64


@tla.jit
def _ub_p(bufs, rows):
    ub_rm = _matrix_tensor(bufs.ub_p, rows, KV_BLOCK, KV_BLOCK, 1)
    return tla.make_tensor_like(bufs.ub_p, ub_rm, tla.arch.zN)


@tla.jit
def _dm(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_dm + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _sum(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_sum + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _max(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_max + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _stats(ptr, rows):
    return _vector_tensor(ptr, rows, 1)


@tla.jit
def vec_init_from_sinks(
    sync,
    bufs,
    sinks,
    task,
    m,
    rows,
    dtype_in,
    sink_off=0,
    has_sinks=1,
    sink_cap=0,
    slot_sum=0,
    slot_max=0,
    clear_o: tla.Constexpr[int] = 1,
    omit_sink: tla.Constexpr[bool] = False,
):
    _c0 = 0
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        sink_len = sink_cap if sink_cap > 0 else rows
        ub_sink = _stats(bufs.ub_sink, sink_len)
        gm_sink_all = _vector_tensor(sinks.ptr, sink_len, 1)
        if has_sinks == 1:
            sync.m_sink.lock(pipe=tla.arch.MTE2)
            if sink_cap == 0:
                s_off = sink_off + sub * rows
                if sub * rows >= m:
                    s_off = sink_off
                gm_sink = _vector_tensor(sinks.ptr + s_off, rows, 1)
                tla.copy(ub_sink, gm_sink)
            else:
                tla.copy(ub_sink, gm_sink_all)
            sync.m_sink.unlock(pipe=tla.arch.MTE2)
        sync.m_sink.lock(pipe=tla.arch.VECTOR)
        ub_max = _max(bufs, rows, slot_max)
        ub_sum = _sum(bufs, rows, slot_sum)
        _ub_o = _matrix_tensor(bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1)
        with tla.vec.func(mode="simd"):
            _preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(ub_sink_r.load(params=brc), params=tla.params.UnalignStoreParams(), mask=one_mask)
                    ub_sum_r.store(one, params=tla.params.UnalignStoreParams(), mask=one_mask)
                elif tla.const_expr(omit_sink):
                    # A finite initial maximum also handles leading fully masked tiles.
                    floor = tla.full(-3.40282347e38, dtype=tla.Float32)
                    ub_max_r.store(floor, params=tla.params.UnalignStoreParams(), mask=one_mask)
                    ub_sum_r.store(zero, params=tla.params.UnalignStoreParams(), mask=one_mask)
                else:
                    # The V2 Torch entry supplies a zero-logit, zero-value sink.
                    ub_max_r.store(zero, params=tla.params.UnalignStoreParams(), mask=one_mask)
                    ub_sum_r.store(one, params=tla.params.UnalignStoreParams(), mask=one_mask)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.arch.VECTOR)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


@tla.jit
def _single_query_insert_nz(dst, src, rows, dst_rows, src_rows, cols):
    c0 = 16
    width = cols // c0
    origin = tla.make_shape(rows, cols)
    src_stride = src_rows * c0
    src_layout = tla.make_layout(
        tla.make_shape((src_rows, 1), (c0, width)),
        tla.make_stride((c0, src_stride), (1, src_stride)),
        origin_shape=origin,
        layoutTag=tla.arch.zNUnAlign,
    )
    dst_layout = tla.make_layout(
        tla.make_shape((c0, dst_rows // c0), (c0, width)),
        tla.make_stride((c0, c0 * c0), (1, dst_rows * c0)),
        origin_shape=origin,
        layoutTag=tla.arch.zN,
    )
    source = tla.make_tensor(tla.recast_ptr(src, dtype=tla.BFloat16), src_layout)
    target = tla.make_tensor(tla.recast_ptr(dst, dtype=tla.BFloat16), dst_layout)
    tla.copy(target, source)


_DECODE_CHUNK_ROWS = 16
_DECODE_RAW_ROWS = (2 * _DECODE_CHUNK_ROWS * REC_BYTES + 2 * HEAD_DIM - 1) // (2 * HEAD_DIM)

# Paged KV record layout and indexing

_MODE2_QUERY_DIM = HEAD_DIM + ROPE_DIM
_MODE2_RECORD_BYTES = HEAD_DIM + 2 * ROPE_DIM + 4 * 4
_MODE2_TOPK = 2048
_MODE2_PAGE_SIZE = 128
_MODE2_MAX_PAGES_PER_SEQ = 1024
_MODE2_GATHER_ROWS = 16
_MODE2_FP8_GROUP = 128
_MODE2_SCALE_OFFSET = HEAD_DIM + 2 * ROPE_DIM
_MODE2_INVALID_ROW = -1
_MODE2_PAIR_TAG = 1 << 31
_MODE2_PAIR_MAX_DELTA = 1 << 27
_MODE2_UB_RECORD_BYTES = 672


@tla.jit
def _mode2_resolve_records(
    ids, table, resolved, weights, count, visible, pages, width, pair_descriptors, hole_flag=None
):
    table_length = (visible + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
    block_table = _vector_tensor(table, table_length, 1)
    logical_ids = _vector_tensor(ids, width, 1)
    descriptors = _vector_tensor(resolved, width, 1)
    if tla.const_expr(hole_flag is not None):
        status = _vector_tensor(hole_flag, VL, 1)
    if tla.const_expr(weights is not None):
        tile_weights = _vector_tensor(weights, width, 1)
    with tla.vec.func(mode="simd"):
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        page_limit = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32)
        page_mask = tla.full(_MODE2_PAGE_SIZE - 1, dtype=tla.Int32)
        if tla.const_expr(weights is not None):
            zero = tla.full(0.0, dtype=tla.Float32)
            masked = tla.full(float("-inf"), dtype=tla.Float32)
        if tla.const_expr(pair_descriptors):
            lanes = tla.arange(dtype=tla.Int32)
            one = tla.full(1, dtype=tla.Int32)
            zero_i = tla.full(0, dtype=tla.Int32)
            peer_lanes = tla.bitwise_xor(lanes, one)
            odd_lanes = tla.cmp(tla.bitwise_and(lanes, one), zero_i, mode="ne")
            pair_tag = tla.full(-_MODE2_PAIR_TAG, dtype=tla.Int32)
            max_delta = tla.full(_MODE2_PAIR_MAX_DELTA, dtype=tla.Int32).bitcast(tla.UInt32)
        if tla.const_expr(hole_flag is not None):
            good = tla.full(0, dtype=tla.Int32)
            missing = tla.full(1, dtype=tla.Int32)
            holes = good
        lanes = tla.arange(dtype=tla.Int32)
        remaining = count if tla.const_expr(count is not None) else tla.as_numeric(0)
        requested = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt32)
        # A full tile uses all lanes. A supplied TopK count bounds the final tile.
        for chunk in tla.range(width // VL):
            if tla.const_expr(count is not None):
                requested = tla.cmp(lanes, remaining, mode="lt")
                remaining = remaining - VL
            logical = _vector_view(logical_ids, chunk, VL).load()
            live = tla.cmp(logical.bitcast(tla.UInt32), limit, mode="lt", mask=requested)
            logical_page = tla.shift_right(logical, 7)
            physical_page = tla.gather(block_table, logical_page, mask=live)
            valid = tla.cmp(physical_page.bitcast(tla.UInt32), page_limit, mode="lt", mask=live)
            if tla.const_expr(hole_flag is not None):
                holes = tla.max(holes, tla.where(requested, tla.where(valid, good, missing), good))
            in_page = tla.bitwise_and(logical, page_mask)
            row = in_page + tla.shift_left(physical_page, 7)
            if tla.const_expr(pair_descriptors):
                row = tla.mul(row, _MODE2_RECORD_BYTES // 16)
            row = tla.where(valid, row, invalid)
            if tla.const_expr(pair_descriptors):
                peer = tla.gather(row, peer_lanes)
                row_u = row.bitcast(tla.UInt32)
                peer_u = peer.bitcast(tla.UInt32)
                low = tla.min(row_u, peer_u).bitcast(tla.Int32)
                high = tla.max(row_u, peer_u).bitcast(tla.Int32)
                delta = high - low
                both = tla.cmp(high, zero_i, mode="ge")
                near = tla.cmp(delta.bitcast(tla.UInt32), max_delta, mode="lt", mask=both)
                pair = tla.cmp(delta, zero_i, mode="ne", mask=near)
                # Even lanes contain the lower address, odd lanes contain the tagged distance.
                pair_entry = tla.where(odd_lanes, tla.bitwise_or(delta, pair_tag), low)
                row = tla.where(pair, pair_entry, row)
            _vector_view(descriptors, chunk, VL).store(row.bitcast(tla.UInt32))
            if tla.const_expr(weights is not None):
                _vector_view(tile_weights, chunk, VL).store(tla.where(valid, zero, masked))

        if tla.const_expr(hole_flag is not None):
            active = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            status.store(holes.reduce(tla.ReductionOp.MAX, mask=active))


@tla.jit
def _mode2_tile_weights(resolved, weights):
    descriptors = _vector_tensor(resolved, KV_BLOCK, 1)
    tile_weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32).bitcast(tla.UInt32)
        zero = tla.full(0.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        for chunk in tla.range(KV_BLOCK // VL):
            descriptor = _vector_view(descriptors, chunk, VL).load()
            live = tla.cmp(descriptor, invalid, mode="ne")
            _vector_view(tile_weights, chunk, VL).store(tla.where(live, zero, masked))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


# FP8 dequantization and packing


def _mode2_fp8_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.UNKNOWN,
        round_mode=tla.params.RoundMode.CAST_NONE,
    )


def _mode2_bf16_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )


@tla.jit
def _mode2_unpack_group(fp8, row, column, scale, byte_mask, cast_mask, interleaved: tla.Constexpr[bool]):
    slot0 = tla.params.RegSlot.ZERO
    slot1 = tla.params.RegSlot.ONE
    expand0 = _mode2_fp8_cast(slot0)
    narrow0 = _mode2_bf16_cast(slot0)
    if tla.const_expr(interleaved):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        values = _matrix_tile(fp8, row, column // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
        lo = values.to(tla.Float32, expand0, mask=byte_mask)
        hi = values.to(tla.Float32, _mode2_fp8_cast(slot1), mask=byte_mask)
        even = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        odd = tla.mul(hi, scale).to(tla.BFloat16, _mode2_bf16_cast(slot1), mask=cast_mask)
        packed = tla.bitwise_or(even.bitcast(tla.UInt16), odd.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
    else:
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8)
        src0 = _matrix_tile(fp8, row, column, 1, VL).load(params=unpack)
        src1 = _matrix_tile(fp8, row, column + VL, 1, VL).load(params=unpack)
        lo = src0.to(tla.Float32, expand0, mask=byte_mask)
        hi = src1.to(tla.Float32, expand0, mask=byte_mask)
        lo_bf = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        hi_bf = tla.mul(hi, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        packed, _ = tla.deinterleave(lo_bf, hi_bf)
    return packed


@tla.jit
def _mode2_pack_records(
    raw,
    out,
    weights,
    interleaved: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    suffix=None,
):
    rows = _MODE2_GATHER_ROWS if suffix is None else KV_BLOCK // 2
    pitch = rows + 1
    tag = tla.arch.RowMajor
    if tla.const_expr(interleaved):
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag
        )
    else:
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.Float8E4M3FN), rows, HEAD_DIM, _MODE2_UB_RECORD_BYTES, 1, tag
        )
    scales = _matrix_tensor(
        tla.recast_ptr(raw + _MODE2_SCALE_OFFSET, dtype=tla.Float32), rows, 4, _MODE2_UB_RECORD_BYTES // 4, 1, tag
    )
    rope = _matrix_tensor(
        tla.recast_ptr(raw + HEAD_DIM, dtype=tla.BFloat16), rows, ROPE_DIM, _MODE2_UB_RECORD_BYTES // 2, 1, tag
    )
    weights_i32 = _vector_tensor(tla.recast_ptr(weights, dtype=tla.Int32), rows, 1)
    weight_high = _matrix_tensor(tla.recast_ptr(weights, dtype=tla.UInt16), rows, 2, 2, 1, tag)
    # Each row starts inside one C0 block. The block store advances by pitch blocks.
    out_cols = _MODE2_QUERY_DIM if suffix is None else _MODE2_FP8_GROUP
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, out_cols * pitch, 16, 1, tag)
    suffix_tile = out_tile
    if tla.const_expr(suffix is not None):
        suffix_tile = _matrix_tensor(
            tla.recast_ptr(suffix, dtype=tla.BFloat16),
            rows,
            (_MODE2_QUERY_DIM - _MODE2_FP8_GROUP) * pitch,
            16,
            1,
            tag,
        )
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        zero = tla.full(0, dtype=tla.BFloat16)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        invalid16 = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int16).bitcast(tla.UInt16)
        cmp_mode = "ne" if descriptor_mask else "eq"
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        for row in tla.range(rows):
            wt16 = _matrix_tile(weight_high, row, 1, 1, 1).load(params=brc16)
            live16 = tla.cmp(wt16, invalid16, mode=cmp_mode)
            if tla.const_expr(interleaved or masked_cast):
                wt = _vector_view(weights_i32, row, 1).load(params=brc32)
                live32 = tla.cmp(wt, invalid, mode=cmp_mode)
            else:
                live32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for group in static_range(HEAD_DIM // _MODE2_FP8_GROUP):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc32)
                values = _mode2_unpack_group(fp8, row, group * _MODE2_FP8_GROUP, scale, fp8_mask, live32, interleaved)
                if tla.const_expr(not interleaved and not masked_cast):
                    values = tla.where(live16, values, zero)
                if tla.const_expr(suffix is not None and group > 0):
                    start = (group - 1) * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(suffix_tile, row, start, 1, _MODE2_FP8_GROUP)
                else:
                    start = group * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(out_tile, row, start, 1, _MODE2_FP8_GROUP)
                output.store(values, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            if tla.const_expr(suffix is not None):
                out_rope = _matrix_tile(suffix_tile, row, (HEAD_DIM - _MODE2_FP8_GROUP) * pitch, 1, ROPE_DIM)
            else:
                out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(tla.where(live16, rope_data, zero), params=block_store, mask=rope_mask)


@tla.jit
def _mode2_pack_records_for_cache(raw, packed, weights, cache_mode, descriptor_mask: tla.Constexpr[bool]):
    if cache_mode >= 4:
        _mode2_pack_records(raw, packed, weights, True, descriptor_mask=descriptor_mask)
    else:
        _mode2_pack_records(raw, packed, weights, False, descriptor_mask=descriptor_mask)


@tla.jit
def _finalize_lse(sums, maxima, rows: tla.Constexpr[int]):
    # The last tile no longer needs its running maximum. Reuse that slot for
    # natural-log LSE; PV still needs a nonzero denominator for empty rows.
    sum_tensor = _vector_tensor(sums, VL, 1)
    max_tensor = _vector_tensor(maxima, VL, 1)
    with tla.vec.func(mode="simd"):
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        total = sum_tensor.load()
        peak = max_tensor.load()
        nonempty = tla.cmp(total, 0.0, mode="gt", mask=active)
        one = tla.full(1.0, dtype=tla.Float32)
        safe_total = tla.where(nonempty, total, one)
        lse = tla.add(peak, tla.log(safe_total, mask=active), mask=active)
        sum_tensor.store(safe_total, mask=active)
        max_tensor.store(tla.where(nonempty, lse, tla.full(float("inf"), dtype=tla.Float32)), mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_load_prob(sync, bufs, prob_l0_free, m: tla.Constexpr[int] = Q_ROWS):
    tla.wait_flag(prob_l0_free)
    _wait_both_aiv(sync.p_ready, tla.arch.MTE1)
    probs = l1_p_tensor(bufs.l1_p, tla.BFloat16, m)
    p_l0 = tla.make_tensor(
        bufs.l0a1 + Q_ROWS * D_CHUNK,
        tla.make_layout_with_tag((m, KV_BLOCK), tla.BFloat16, tla.arch.zN),
    )
    tla.copy(p_l0, probs)
    _set_both_aiv(sync.p_free, tla.arch.MTE1)


@tla.jit
def _mode2_qk(
    sync,
    bufs,
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    prob_l0_free=None,
    has_value=False,
    first_depth_ready=None,
    m: tla.Constexpr[int] = Q_ROWS,
):
    with tla.cube():
        dt = tla.BFloat16
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag((m, KV_BLOCK), tla.Float32, tla.arch.L0Clayout),
        )
        score_layout = _matrix_layout(m, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.s_fix_done)
        for panel in static_range(NUM_D_CHUNKS + 1):
            depth = ROPE_DIM if panel == NUM_D_CHUNKS else D_CHUNK
            ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM) + panel * D_CHUNK * KV_BLOCK
            k_panel = tla.make_tensor(ptr, tla.make_layout_with_tag((depth, KV_BLOCK), dt, tla.arch.nZ))
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            if panel == 0:
                q_ptr = bufs.l0a0 + Q_ROWS * D_CHUNK
            a = tla.make_tensor(q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN))
            b = tla.make_tensor_like(bufs.l0b0 if bank == 0 else bufs.l0b1, k_panel)
            tla.wait_flag(free)
            if panel != 0:
                tla.copy(a, _matrix_tile(q_l1, 0, (panel - 1) * D_CHUNK, m, depth))
            if panel == 0:
                _wait_both_aiv(
                    sync.kv_stage_ready if first_depth_ready is None else first_depth_ready,
                    tla.arch.MTE1,
                )
            if tla.const_expr(panel == 1 and first_depth_ready is not None):
                _wait_both_aiv(sync.kv_stage_ready, tla.arch.MTE1)
            tla.copy(b, k_panel)
            _signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
            if tla.const_expr(prob_l0_free is not None and panel == 3):
                if has_value:
                    _mode2_load_prob(sync, bufs, prob_l0_free, m)
        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.arch.FIX)
        dst = tla.make_tensor(bufs.ub_s, score_layout)
        if tla.const_expr(m == 16):
            # Both vector cores need the same softmax statistics for their disjoint PV columns.
            tla.copy(dst, scores, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
            tla.copy(dst, scores, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
        else:
            tla.copy(dst, scores, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _mode2_resolve_query(
    sync,
    input_banks,
    indices,
    table,
    resolved,
    first,
    count,
    tiles,
    visible,
    pages,
    pair_descriptors: tla.Constexpr[bool],
    compact: tla.Constexpr[bool] = False,
):
    with tla.vector():
        raw = tla.recast_ptr(input_banks[0], dtype=tla.Int32)
        record_lock = sync.m_dq_rec0
        width = tiles * KV_BLOCK
        layout = _vector_layout(width, 1)
        record_lock.lock(pipe=tla.arch.MTE2)
        tla.copy(tla.make_tensor(raw, layout), tla.make_tensor(indices.ptr + first, layout))
        record_lock.unlock(pipe=tla.arch.MTE2)
        record_lock.lock(pipe=tla.arch.VECTOR)
        # The first 2048 words hold the logical indices. A separate aligned word
        # in the same raw bank records whether the prefix contains a masked slot.
        hole_flag = raw + _MODE2_TOPK if compact else None
        _mode2_resolve_records(raw, table, resolved, None, count, visible, pages, width, pair_descriptors, hole_flag)
        _signal_pipe(sync.phy_vs)
        if tla.const_expr(compact):
            status = _vector_tensor(hole_flag, VL, 1)
            if status[0] != 0:
                # The reference quantizes softmax in groups of 128 retained indices.
                # Compact only holes inside the requested prefix, preserving order and duplicates.
                physical = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), width, 1)
                write = tla.Int32(0)
                for read in tla.range(width):
                    entry = physical[read]
                    if entry != _MODE2_INVALID_ROW:
                        physical[write] = entry
                        write = write + 1
                for tail in tla.range(write, width):
                    physical[tail] = tla.Int32(_MODE2_INVALID_ROW)
            # The raw slot also contains the Scalar-consumed status word.
            # Return its MTE2 credit only after both consumers have finished,
            # including the all-valid status==0 path.
            _signal_pipe(sync.phy_s2v)
        record_lock.unlock(pipe=tla.arch.VECTOR)


# Physical record transfers


@tla.jit
def _mode2_copy_records(dst, src, rows, gm_pitch, cache_policy):
    dst_words = tla.recast_ptr(dst, dtype=tla.UInt32)
    src_words = tla.recast_ptr(src, dtype=tla.UInt32)
    width = _MODE2_RECORD_BYTES // 4
    ub_pitch = _MODE2_UB_RECORD_BYTES // 4
    if tla.const_expr(isinstance(gm_pitch, int)):
        gm_stride = gm_pitch // 4
    else:
        gm_stride = gm_pitch.to(tla.Int64) // tla.Int64(4)
    dst_rows = _matrix_tensor(dst_words, rows, width, ub_pitch, 1, tla.arch.RowMajor)
    src_rows = _matrix_tensor(src_words, rows, width, gm_stride, 1, tla.arch.RowMajor)
    tla.copy(dst_rows, src_rows, cache_policy=cache_policy)


@tla.jit
def _mode2_copy_singles(dst, src, a, b, offset_a, offset_b, cache_policy):
    if a != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst, src + offset_a, 1, _MODE2_RECORD_BYTES, cache_policy)
    if b != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst + _MODE2_UB_RECORD_BYTES, src + offset_b, 1, _MODE2_RECORD_BYTES, cache_policy)


@tla.jit
def _mode2_gather(dst, src, resolved, rows, pair_descriptors, cache_policy):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    invalid = tla.Int32(_MODE2_INVALID_ROW)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    full_word = tla.Int64(0xFFFFFFFF)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        if tla.const_expr(pair_descriptors):
            offset_a = a.to(tla.Int64) * tla.Int64(16)
            if b < tla.Int32(_MODE2_PAIR_MAX_DELTA - _MODE2_PAIR_TAG):
                stride = (b - tla.Int32(-_MODE2_PAIR_TAG)) * 16
                _mode2_copy_records(output, src + offset_a, 2, stride, cache_policy)
            else:
                offset_b = b.to(tla.Int64) * tla.Int64(16)
                _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)
        else:
            offset_a = (a.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
            offset_b = (b.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
            low = offset_a if offset_a < offset_b else offset_b
            high = offset_b if offset_a < offset_b else offset_a
            delta = high - low
            if a != invalid and b != invalid and delta > zero and delta < max_delta:
                _mode2_copy_records(output, src + low, 2, delta, cache_policy)
            else:
                _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)


# Only the small-head pipeline selects this mode. Keep the same 128-entry
# softmax tiles and the order within each pair used by the compact KV path.
_PAIR_DIRECT = 7
_MAX_DMA_ROW_DELTA = ((1 << 31) - 1) // _MODE2_RECORD_BYTES


@tla.jit
def _gather_physical_pairs(dst, src, resolved, rows):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    policy = tla.params.CachePolicy.DISABLE
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        out = dst + row * _MODE2_UB_RECORD_BYTES
        # A valid prefix can end on an odd row. Never move padding to the
        # first lane: the mask is derived from the original descriptors.
        if a >= 0 and b >= 0:
            lo = a if a < b else b
            hi = b if a < b else a
            delta = hi - lo
            low = lo.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            if delta > 0 and delta <= _MAX_DMA_ROW_DELTA:
                _mode2_copy_records(out, src + low, 2, delta * _MODE2_RECORD_BYTES, policy)
            else:
                # The DMA stride is signed 32-bit. Two independent 64-bit
                # addresses still preserve physical order for distant pages.
                high = hi.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
                _mode2_copy_singles(out, src, lo, hi, low, high, policy)
        elif a >= 0:
            address = src + a.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            _mode2_copy_records(out, address, 1, _MODE2_RECORD_BYTES, policy)


@tla.jit
def _mode2_read_records(dst, src, resolved, rows, cache_mode, pair_descriptors: tla.Constexpr[bool]):
    if cache_mode == _PAIR_DIRECT:
        _gather_physical_pairs(dst, src, resolved, rows)
    elif cache_mode == 6:
        _mode2_gather_padded(dst, src, resolved, rows)
    elif cache_mode == 5:
        _mode2_gather_admitted(dst, src, resolved, rows)
    elif cache_mode == 4:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.DISABLE)
    else:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.NORMAL)


# Query bounds and staging


@tla.jit
def _mode2_query_bounds(
    task,
    cu_q,
    used_kv,
    batch,
    q_span,
    table_width,
    causal: tla.Constexpr[bool],
):
    seq = tla.as_numeric(0)
    if q_span > 0:
        seq = task // q_span
    else:
        # The first cumulative end greater than task owns this query.
        for b in tla.range(1, batch):
            if task >= cu_q[b - 1]:
                seq = b
    visible = used_kv[seq]
    if causal:
        end = (seq + 1) * q_span if q_span > 0 else cu_q[seq]
        visible = visible - (end - task - 1)
    visible = _clamp_row_count(visible, table_width * _MODE2_PAGE_SIZE)
    return seq, visible


@tla.jit
def _mode2_load_table(table, block_table, seq, table_width):
    with tla.vector():
        layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(table, layout), tla.make_tensor(block_table.ptr + seq * table_width, layout))


@tla.jit
def _mode2_query_prefix(bufs, slot, reuse_rope, m: tla.Constexpr[int] = Q_ROWS):
    dtype = tla.BFloat16
    ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM)
    if reuse_rope:
        ptr = ptr + HEAD_DIM * KV_BLOCK
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def _mode2_fetch_query(sync, q_l1, prefix, q, task, m: tla.Constexpr[int] = Q_ROWS, head_base=None):
    with tla.cube():
        first = task.to(tla.Int64) * tla.Int64(m) if tla.const_expr(head_base is None) else head_base.to(tla.Int64)
        gm = _matrix_tensor(
            q.ptr + first * tla.Int64(_MODE2_QUERY_DIM),
            m,
            _MODE2_QUERY_DIM,
            _MODE2_QUERY_DIM,
            1,
            tla.arch.RowMajor,
        )
        tla.wait_flag(sync.q_l0a_free)
        tla.copy(prefix, _matrix_tile(gm, 0, 0, m, D_CHUNK))
        tla.copy(q_l1, _matrix_tile(gm, 0, D_CHUNK, m, _MODE2_QUERY_DIM - D_CHUNK))
        tla.set_flag(sync.q_l1_ready)


@tla.jit
def _mode2_install_query(sync, bufs, prefix):
    with tla.cube():
        resident = tla.make_tensor_like(bufs.l0a0 + Q_ROWS * D_CHUNK, prefix)
        tla.wait_flag(sync.q_l1_ready)
        tla.copy(resident, prefix)


_CONTEXT_STRIPE_MASK = 7 << 14


@tla.jit
def _mode2_copy_admitted_row(dst, src, row):
    # Keep one 16K-token stripe out of eight. Invalid descriptors issue no read.
    if row >= 0:
        address = src + row.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
        if (row & tla.Int32(_CONTEXT_STRIPE_MASK)) == 0:
            _mode2_copy_records(dst, address, 1, _MODE2_RECORD_BYTES, tla.params.CachePolicy.NORMAL)
        else:
            _mode2_copy_records(dst, address, 1, _MODE2_RECORD_BYTES, tla.params.CachePolicy.DISABLE)


@tla.jit
def _mode2_gather_admitted(dst, src, resolved, rows):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        out = dst + row * _MODE2_UB_RECORD_BYTES
        lo = a if a < b else b
        hi = b if a < b else a
        delta = hi - lo
        # Match the existing two-row DMA order, even when the rows use different policies.
        if lo >= 0 and delta > 0 and delta <= _MAX_DMA_ROW_DELTA:
            low_hot = (lo & tla.Int32(_CONTEXT_STRIPE_MASK)) == 0
            high_hot = (hi & tla.Int32(_CONTEXT_STRIPE_MASK)) == 0
            if low_hot == high_hot:
                address = src + lo.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
                if low_hot:
                    _mode2_copy_records(out, address, 2, delta * _MODE2_RECORD_BYTES, tla.params.CachePolicy.NORMAL)
                else:
                    _mode2_copy_records(out, address, 2, delta * _MODE2_RECORD_BYTES, tla.params.CachePolicy.DISABLE)
            else:
                _mode2_copy_admitted_row(out, src, lo)
                _mode2_copy_admitted_row(out + _MODE2_UB_RECORD_BYTES, src, hi)
        else:
            _mode2_copy_admitted_row(out, src, a)
            _mode2_copy_admitted_row(out + _MODE2_UB_RECORD_BYTES, src, b)


@tla.jit
def _mode2_gather_padded(dst, src, resolved, rows):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    policy = tla.params.CachePolicy.DISABLE
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        low = a if a < b else b
        high = b if a < b else a
        delta = high - low
        out = dst + row * _MODE2_UB_RECORD_BYTES
        if low >= 0 and delta > 0 and delta <= (2147483647 // 896):
            _mode2_copy_records(out, src + low.to(tla.Int64) * tla.Int64(896), 2, delta * 896, policy)
        elif low >= 0 and delta > 0 and delta <= _MAX_DMA_ROW_DELTA:
            # Retain the unpadded pair order when the padded DMA stride is too large.
            _mode2_copy_records(out, src + low.to(tla.Int64) * tla.Int64(896), 1, 896, policy)
            _mode2_copy_records(out + _MODE2_UB_RECORD_BYTES, src + high.to(tla.Int64) * tla.Int64(896), 1, 896, policy)
        else:
            if a >= 0:
                _mode2_copy_records(out, src + a.to(tla.Int64) * tla.Int64(896), 1, 896, policy)
            if b >= 0:
                _mode2_copy_records(
                    out + _MODE2_UB_RECORD_BYTES, src + b.to(tla.Int64) * tla.Int64(896), 1, 896, policy
                )


@tla.jit
def store_empty(
    sync,
    bufs,
    out,
    stats,
    token,
    heads: tla.Constexpr[int],
    live_heads: tla.Constexpr[int] = 0,
    total_heads: tla.Constexpr[int] = 0,
    head_off=0,
):
    # Both AIVs own disjoint head rows and preserve the existing pipeline credits.
    rows = heads if heads == 16 and live_heads else heads // 2
    with tla.vector():
        lock = sync.m_o16
        lock.lock(pipe=tla.arch.VECTOR)
        zeros = _vector_tensor(bufs.ub_o16, 8 * 512, 1)
        lse = _vector_tensor(bufs.ub_pv_stats, rows, 1)
        with tla.vec.func(mode="simd"):
            zero = tla.full(0.0, dtype=tla.BFloat16)
            for chunk in tla.range(32):
                _vector_view(zeros, chunk, 128).store(zero)
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            lse.store(tla.full(float("inf"), dtype=tla.Float32), mask=active)
        lock.unlock(pipe=tla.arch.VECTOR)
        lock.lock(pipe=tla.arch.MTE3)
        if tla.const_expr(live_heads):
            if tla.arch.sub_block_idx() == 0:
                row = token * live_heads
                for chunk in static_range((live_heads + 7) // 8):
                    length = 8 if (chunk + 1) * 8 <= live_heads else live_heads - chunk * 8
                    ld = _vector_layout(length * 512, 1)
                    tla.copy(
                        tla.make_tensor(out.ptr + (row + chunk * 8).to(tla.Int64) * tla.Int64(512), ld),
                        tla.make_tensor(bufs.ub_o16, ld),
                    )
                ld = _vector_layout(live_heads, 1)
                tla.copy(tla.make_tensor(stats.ptr + row, ld), tla.make_tensor(bufs.ub_pv_stats, ld))
        else:
            stride_h = total_heads if tla.const_expr(total_heads > 0) else heads
            row = token * stride_h + head_off + tla.arch.sub_block_idx() * rows
            for chunk in static_range(rows // 8):
                tla.copy(_vector_tensor(out.ptr + (row + chunk * 8).to(tla.Int64) * tla.Int64(512), 8 * 512, 1), zeros)
            tla.copy(tla.make_tensor(stats.ptr + row, _vector_layout(rows, 1)), lse)
        _signal_pipe(sync.phy_m3v)
        lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _prefix_length(indices, row, width: tla.Constexpr[int]):
    # Read the original logical row, never the reordered physical keys.
    # With 2048 slots a padded row has at most 2047 valid entries.
    base = row * width
    count = tla.Int32(width)
    if indices[base + width - 1] < 0:
        count = tla.Int32(0)
        for step in static_range(11):
            probe = count + (1024 >> step)
            if indices[base + probe - 1] >= 0:
                count = probe
    return count


# Large pools: physical keys, ranked DMA and fused sorting.


@tla.kernel
def kimi_physical_keys_kernel(
    indices: tla.Tensor,
    table: tla.Tensor,
    offsets: tla.Tensor,
    lengths: tla.Tensor,
    prefix_ids: tla.Tensor,
    keys: tla.Tensor,
    tokens: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Constexpr[int],
    width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    compact_slots: tla.Constexpr[bool] = False,
):
    with tla.vector():
        u = tla.AddressSpace.ub
        ids = tla.allocate(width, tla.Int32, u, 256)
        lookup = tla.allocate(table_width, tla.Int32, u, 256)
        result = tla.allocate(width, tla.UInt32, u, 256)
        holes = tla.allocate(64, tla.Int32, u, 256)
        load = tla.flag('keys_input_ready', tla.arch.MTE2, tla.arch.VECTOR, id=0)
        input_free = tla.flag('keys_input_free', tla.arch.VECTOR, tla.arch.MTE2, id=0)
        store = tla.flag('keys_output_ready', tla.arch.VECTOR, tla.arch.MTE3, id=0)
        output_free = tla.flag('keys_output_free', tla.arch.MTE3, tla.arch.VECTOR, id=0)
        if tla.const_expr(compact_slots):
            checked = tla.flag('keys_checked', tla.arch.VECTOR, tla.arch.SCALAR, id=0)
            moved = tla.flag('keys_moved', tla.arch.SCALAR, tla.arch.VECTOR, id=0)
        tla.set_flag(input_free)
        tla.set_flag(output_free)
        slots = _vector_layout(width, 1)
        page_layout = _vector_layout(table_width, 1)
        for row in tla.range(tla.arch.block_idx(), tokens, tla.arch.block_num()):
            seq, visible = _mode2_query_bounds(row, offsets, lengths, batch, span, table_width, causal)
            count = _prefix_length(prefix_ids, row, width) if mask_prefix else None
            tla.wait_flag(input_free)
            tla.copy(tla.make_tensor(ids, slots), tla.make_tensor(indices.ptr + row * width, slots))
            tla.copy(tla.make_tensor(lookup, page_layout), tla.make_tensor(table.ptr + seq * table_width, page_layout))
            tla.set_flag(load)
            tla.wait_flag(load)
            tla.wait_flag(output_free)
            _mode2_resolve_records(ids, lookup, result, None, count, visible, pages, width, False, holes)
            tla.set_flag(input_free)
            if tla.const_expr(compact_slots):
                tla.set_flag(checked)
                tla.wait_flag(checked)
                if _vector_tensor(holes, 64, 1)[0] != 0:
                    physical = _vector_tensor(tla.recast_ptr(result, dtype=tla.Int32), width, 1)
                    write = tla.Int32(0)
                    for read in tla.range(width):
                        entry = physical[read]
                        if entry != -1:
                            physical[write] = entry
                            write = write + 1
                    for tail in tla.range(write, width):
                        physical[tail] = tla.Int32(-1)
                    tla.set_flag(moved)
                    tla.wait_flag(moved)
            tla.set_flag(store)
            tla.wait_flag(store)
            signed = tla.recast_ptr(result, dtype=tla.Int32)
            tla.copy(tla.make_tensor(keys.ptr + row * width, slots), tla.make_tensor(signed, slots))
            tla.set_flag(output_free)
        tla.wait_flag(input_free)
        tla.wait_flag(output_free)


@tla.kernel
def kimi_ranked_dma_kernel(
    kv: tla.Tensor,
    addresses: tla.Tensor,
    order: tla.Tensor,
    records: tla.Tensor,
    inverse: tla.Tensor,
    pages: tla.Tensor,
    length: tla.Tensor,
    slots: tla.Constexpr[int],
    width: tla.Constexpr[int],
    emit_metadata: tla.Constexpr[bool] = True,
):
    with tla.vector():
        ids = tla.allocate(128, tla.Int32, tla.AddressSpace.ub, 256)
        banks = tla.allocate(2 * 32 * 672, tla.UInt8, tla.AddressSpace.ub, 256)
        ids_free = tla.flag("sorted_ids_free", tla.arch.SCALAR, tla.arch.MTE2, id=2)
        ready0 = tla.flag("gather_ready0", tla.arch.MTE2, tla.arch.MTE3, id=0)
        ready1 = tla.flag("gather_ready1", tla.arch.MTE2, tla.arch.MTE3, id=1)
        free0 = tla.flag("gather_free0", tla.arch.MTE3, tla.arch.MTE2, id=4)
        free1 = tla.flag("gather_free1", tla.arch.MTE3, tla.arch.MTE2, id=5)
        tla.set_flag(ids_free)
        tla.set_flag(free0)
        tla.set_flag(free1)
        layout = _vector_layout(128, 1)
        ids_v = _vector_tensor(ids, 128, 1)
        physical = _vector_tensor(addresses.ptr, slots, 1)
        perm = _vector_tensor(order.ptr, slots * 2, 1)
        ranks = _vector_tensor(inverse.ptr, slots, 1)
        table = _vector_tensor(pages.ptr, slots // 128, 1)
        total = _vector_tensor(length.ptr, 1, 1)
        ids_vready = tla.flag("rank_ids_vready", tla.arch.MTE2, tla.arch.VECTOR, id=1)
        ids_sready = tla.flag("rank_ids_sready", tla.arch.VECTOR, tla.arch.SCALAR, id=1)
        for tile in tla.range(tla.arch.block_idx(), slots // 128, tla.arch.block_num()):
            row = tile * 128
            tla.wait_flag(ids_free)
            tla.copy(tla.make_tensor(ids, layout), tla.make_tensor(addresses.ptr + row, layout))
            with tla.vec.func(mode="simt", thread_block_dim=128):
                lane, _, _ = tla.arch.thread_idx()
                rank = row + lane
                original = (rank // width) * width + perm[rank * 2]
                ranks[original] = rank if physical[rank] >= 0 else tla.Int32(-1)
                if tla.const_expr(emit_metadata):
                    if lane == 0:
                        table[tile] = tile
                        if tile == 0:
                            total[0] = tla.Int32(slots)
            tla.set_flag(ids_vready)
            tla.wait_flag(ids_vready)
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.Int32)
                for chunk in static_range(2):
                    segment = _vector_view(ids_v, chunk, 64)
                    segment.store(tla.max(segment.load(), zero))
            tla.set_flag(ids_sready)
            tla.wait_flag(ids_sready)
            for stage in static_range(5):
                if tla.const_expr(stage < 4):
                    even = stage % 2 == 0
                    read_bank = banks + (stage % 2) * 32 * 672
                    tla.wait_flag(free0 if even else free1)
                    _mode2_gather(
                        read_bank, kv.ptr, ids + stage * 32, tla.Int32(32), False, tla.params.CachePolicy.DISABLE
                    )
                    tla.set_flag(ready0 if even else ready1)
                if tla.const_expr(stage > 0):
                    prev = stage - 1
                    even_prev = prev % 2 == 0
                    write_bank = banks + (prev % 2) * 32 * 672
                    tla.wait_flag(ready0 if even_prev else ready1)
                    src = _matrix_tensor(
                        tla.recast_ptr(write_bank, dtype=tla.UInt32), 32, 164, 168, 1, tla.arch.RowMajor
                    )
                    dst = _matrix_tensor(
                        tla.recast_ptr(records.ptr, dtype=tla.UInt32) + (row + prev * 32) * 164,
                        32,
                        164,
                        164,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(dst, src)
                    tla.set_flag(free0 if even_prev else free1)
            tla.set_flag(ids_free)
        tla.wait_flag(ids_free)
        tla.wait_flag(free0)
        tla.wait_flag(free1)


# Online attention for 6 and 12 heads.


@tla.jit
def _read_decoded(raw, source, descriptors, lock):
    lock.lock(pipe=tla.arch.MTE2)
    ids = _vector_tensor(tla.recast_ptr(descriptors, dtype=tla.Int32), 16, 1)
    gm = tla.recast_ptr(source, dtype=tla.BFloat16)
    ub = tla.recast_ptr(raw, dtype=tla.BFloat16)
    layout = tla.arch.RowMajor
    for group in tla.range(4):
        for pair in static_range(2):
            row = group * 4 + pair * 2
            a = ids[row]
            b = ids[row + 1]
            low = a if a < b else b
            high = b if a < b else a
            dest = ub + row * 576
            # Both operands move together. Each pair of live tokens can change order.
            if low >= 0 and high > low:
                src = gm + low.to(tla.Int64) * tla.Int64(576)
                tla.copy(
                    _matrix_tensor(dest, 2, 576, 576, 1, layout),
                    _matrix_tensor(src, 2, 576, (high - low).to(tla.Int64) * tla.Int64(576), 1, layout),
                )
            else:
                if a >= 0:
                    tla.copy(
                        _matrix_tensor(dest, 1, 576, 576, 1, layout),
                        _matrix_tensor(gm + a.to(tla.Int64) * tla.Int64(576), 1, 576, 576, 1, layout),
                    )
                if b >= 0:
                    tla.copy(
                        _matrix_tensor(dest + 576, 1, 576, 576, 1, layout),
                        _matrix_tensor(gm + b.to(tla.Int64) * tla.Int64(576), 1, 576, 576, 1, layout),
                    )
    lock.unlock(pipe=tla.arch.MTE2)


@tla.jit
def _decoded_nz(raw, packed, desc):
    layout = tla.arch.RowMajor
    values = _matrix_tensor(tla.recast_ptr(raw, dtype=tla.BFloat16), 16, 576, 576, 1, layout)
    mask_words = _matrix_tensor(tla.recast_ptr(desc, dtype=tla.UInt16), 16, 2, 2, 1, layout)
    out = _matrix_tensor(tla.recast_ptr(packed, dtype=tla.BFloat16), 16, 576 * 17, 16, 1, layout)
    with tla.vec.func(mode='simd'):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        store = tla.params.BlockStoreParams(block_stride=17)
        invalid = tla.full(-1, dtype=tla.Int16).bitcast(tla.UInt16)
        zero = tla.full(0, dtype=tla.BFloat16)
        mask, _ = tla.update_mask(64, dtype=tla.BFloat16)
        for row in tla.range(16):
            live = tla.cmp(_matrix_tile(mask_words, row, 1, 1, 1).load(params=brc), invalid, mode='ne')
            for group in static_range(4):
                v = _matrix_tile(values, row, group * 128, 1, 128).load()
                _matrix_tile(out, row, group * 128 * 17, 1, 128).store(tla.where(live, v, zero), params=store)
            r = _matrix_tile(values, row, 512, 1, 64).load()
            _matrix_tile(out, row, 512 * 17, 1, 64).store(tla.where(live, r, zero), params=store, mask=mask)


@tla.jit
def _pipeline_buffers(m: tla.Constexpr[int], staged: tla.Constexpr[bool]):
    dt = tla.BFloat16
    bufs = alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=_MODE2_QUERY_DIM - D_CHUNK,
        key_columns=_MODE2_QUERY_DIM,
    )
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    table = tla.allocate(_MODE2_MAX_PAGES_PER_SEQ, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(_MODE2_TOPK, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((m, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN))
    prob_l0_free = tla.flag('mode2_prob_l0_free', tla.arch.CUBE, tla.arch.MTE1, id=6)
    table_right = tla.mutex('mode2_resolve_right', id=13)
    init_sync(sync, staged)
    with tla.cube():
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.p_free, tla.arch.MTE1)
        for _ in static_range(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
    return sync, bufs, table, resolved, weights, q_l1, prob_l0_free, table_right


@tla.jit
def _read32(
    kv,
    desc,
    raw,
    lock,
    cache_mode,
    paired: tla.Constexpr[bool],
    no_holes=None,
    disable_cache: tla.Constexpr[bool] = False,
):
    lock.lock(pipe=tla.arch.MTE2)
    if tla.const_expr(not paired) and (no_holes is not None):
        if no_holes == 0:
            _gather32_no_holes(raw, kv.ptr, desc, disable_cache, False)
        else:
            _mode2_read_records(raw, kv.ptr, desc, tla.Int32(32), cache_mode, paired)
    else:
        _mode2_read_records(raw, kv.ptr, desc, tla.Int32(32), cache_mode, paired)
    lock.unlock(pipe=tla.arch.MTE2)


@tla.jit
def _pack_prefetched(
    sync,
    bufs,
    kv,
    desc,
    weights,
    slot,
    another,
    cache_mode,
    paired: tla.Constexpr[bool],
    raw_offset: tla.Constexpr[int] = 8192,
    rope_ptr=None,
    rope_free=None,
    disable_cache: tla.Constexpr[bool] = False,
):
    # Two 32-record banks share UB with one 32-by-256 FP32 PV slice.
    rows = _MODE2_GATHER_ROWS
    with tla.vector():
        ch = _tile_has_holes(desc, False) if tla.const_expr(not paired) else None
        nh = (
            (_tile_has_holes(desc + KV_BLOCK, False) if another else tla.Int32(0))
            if tla.const_expr(not paired)
            else None
        )
        start = tla.arch.sub_block_idx() * 64
        raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_b = tla.recast_ptr(bufs.ub_otmp_full + raw_offset, dtype=tla.UInt8)
        dst = tla.recast_ptr(
            _k_slot_ptr(bufs, slot, 512 if tla.const_expr(rope_ptr is not None) else 576), dtype=tla.UInt16
        )
        for chunk in static_range(4):
            lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
            raw_bank = raw_a if chunk < 2 else raw_b
            raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
            pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
            packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
            row = start + chunk * rows
            lock.lock(pipe=tla.arch.VECTOR)
            pack_lock.lock(pipe=tla.arch.VECTOR)
            if tla.const_expr(not paired):
                if ch == 0:
                    _pack_records_no_holes(raw, packed)
                else:
                    _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, False)
            else:
                _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, False)
            pack_lock.unlock(pipe=tla.arch.VECTOR)
            lock.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(chunk % 2 == 1):
                if another:
                    _read32(
                        kv,
                        desc + 128 + start + (chunk // 2) * 32,
                        raw_bank,
                        lock,
                        cache_mode,
                        paired,
                        nh,
                        disable_cache,
                    )
            pack_lock.lock(pipe=tla.arch.MTE3)
            if tla.const_expr(chunk == 0):
                _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
            if tla.const_expr(rope_ptr is not None):
                if tla.const_expr(chunk == 0):
                    _wait_both_aiv(rope_free, tla.arch.MTE3)
                _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 512)
                rope = tla.recast_ptr(rope_ptr, dtype=tla.UInt16)
                _single_query_insert_nz(rope + row * 16, packed + 512 * 17, rows, 128, 17, 64)
            else:
                _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 576)
            pack_lock.unlock(pipe=tla.arch.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


@tla.jit
def _pack_short_pool(sync, bufs, kv, desc, slot, another):
    with tla.vector():
        start = tla.arch.sub_block_idx() * 64
        dest = tla.recast_ptr(_k_slot_ptr(bufs, slot, 576), dtype=tla.UInt16)
        for chunk in static_range(4):
            even = chunk % 2 == 0
            lock = sync.m_dq_rec0 if even else sync.m_dq_rec1
            pack = sync.m_dq_out0 if even else sync.m_o16
            raw = tla.recast_ptr(bufs.ub_kv0 if even else bufs.ub_otmp_full + 8192, dtype=tla.UInt8)
            nz = tla.recast_ptr(bufs.ub_kv1 if even else bufs.ub_o16, dtype=tla.UInt16)
            row = start + 16 * chunk
            lock.lock(pipe=tla.arch.VECTOR)
            pack.lock(pipe=tla.arch.VECTOR)
            _decoded_nz(raw, nz, desc + row)
            pack.unlock(pipe=tla.arch.VECTOR)
            lock.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(chunk < 2):
                _read_decoded(raw, kv.ptr, desc + row + 32, lock)
            elif another:
                _read_decoded(raw, kv.ptr, desc + (96 + row), lock)
            pack.lock(pipe=tla.arch.MTE3)
            if tla.const_expr(chunk == 0):
                _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
            _single_query_insert_nz(dest + row * 16, nz, 16, 128, 17, 576)
            pack.unlock(pipe=tla.arch.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


@tla.jit
def _online_tile_probabilities(
    scores,
    probs,
    max_read,
    sum_read,
    max_write,
    sum_write,
    decay,
    weights,
    scale,
    m: tla.Constexpr[int] = Q_ROWS,
    live_heads: tla.Constexpr[int] = 0,
    tail_query=None,
    write_prob: tla.Constexpr[bool] = True,
    no_holes: tla.Constexpr[bool] = False,
):
    # Single-pass online softmax over live rows only (matching wide.py).
    rows = m if m == 16 else m // 2
    scores = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read, rows, 1)
    sum_read = _vector_tensor(sum_read, rows, 1)
    row_start = (rows - live_heads) if (tla.const_expr(live_heads > 0 and m == 16) and tail_query) else tla.Int32(0)
    row_count = live_heads if tla.const_expr(live_heads > 0 and m == 16) else rows
    max_write_slice = _vector_tensor(max_write + row_start, row_count, 1)
    sum_write_slice = _vector_tensor(sum_write + row_start, row_count, 1)
    max_write = _vector_tensor(max_write, rows, 1)
    sum_write = _vector_tensor(sum_write, rows, 1)
    decay = _vector_tensor(decay, rows, 1)
    weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        if tla.const_expr(not no_holes):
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
        max_out = _vector_view(max_write_slice, 0, 1)
        sum_out = _vector_view(sum_write_slice, 0, 1)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        for r_idx in tla.range(row_count):
            row = row_start + r_idx
            prev_m = _vector_view(max_read, row, 1).load(params=brc)
            if tla.const_expr(not no_holes):
                logits0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
                logits1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            else:
                logits0 = tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale)
                logits1 = tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale)
            row_max = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            max_out = max_out.store(row_max, params=stat_store)
            peak = tla.max(prev_m, tla.full(row_max, dtype=tla.Float32))
            a = tla.exp(tla.sub(logits0, peak))
            b = tla.exp(tla.sub(logits1, peak))
            total = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            sum_out = sum_out.store(total, params=stat_store)
            if tla.const_expr(write_prob):
                lo = a.to(tla.BFloat16, bf16_cast, mask=full)
                hi = b.to(tla.BFloat16, bf16_cast, mask=full)
                probabilities, _ = tla.deinterleave(lo, hi)
                _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        previous = max_read.load()
        peak_v = tla.max(max_write.load(), previous, mask=active)
        ratio = tla.exp(tla.sub(previous, peak_v, mask=active), mask=active)
        max_write.store(peak_v, mask=active)
        decay.store(ratio, mask=active)
        sum_write.store(
            tla.add(sum_write.load(), tla.mul(sum_read.load(), ratio, mask=active), mask=active), mask=active
        )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _publish_prob(
    sync,
    bufs,
    weights,
    scale,
    slot,
    last,
    m: tla.Constexpr[int] = Q_ROWS,
    live_heads: tla.Constexpr[int] = 0,
    tail_query=None,
    desc=None,
    fast_no_holes: tla.Constexpr[bool] = False,
):
    rows = m if m == 16 else m // 2
    with tla.vector():
        peak = _max(bufs, rows, slot).ptr
        total = _sum(bufs, rows, slot).ptr
        prob = _ub_p(bufs, rows)
        if tla.const_expr(fast_no_holes):
            has_h = _tile_has_holes(desc, False)
            if has_h != 0:
                _mode2_tile_weights(desc, weights)
        _wait_both_aiv(sync.s_ready, tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.VECTOR)
        if tla.const_expr(m == 16):
            if tla.const_expr(fast_no_holes):
                if has_h == 0:
                    if tla.arch.sub_block_idx() == 0:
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
                            m,
                            live_heads,
                            tail_query,
                            True,
                            True,
                        )
                    else:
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
                            m,
                            live_heads,
                            tail_query,
                            False,
                            True,
                        )
                else:
                    if tla.arch.sub_block_idx() == 0:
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
                            m,
                            live_heads,
                            tail_query,
                            True,
                            False,
                        )
                    else:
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
                            m,
                            live_heads,
                            tail_query,
                            False,
                            False,
                        )
            else:
                if tla.arch.sub_block_idx() == 0:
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
                        m,
                        live_heads,
                        tail_query,
                        True,
                    )
                else:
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
                        m,
                        live_heads,
                        tail_query,
                        False,
                    )
        else:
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
                m,
                live_heads,
                tail_query,
                True,
            )
        if last:
            _finalize_lse(total, peak, rows)
        _set_both_aiv(sync.s_free, tla.arch.VECTOR)
        sync.m_p.unlock(pipe=tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.MTE3)
        _wait_both_aiv(sync.p_free, tla.arch.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, tla.BFloat16, m)
        if tla.const_expr(m == 16):
            if tla.arch.sub_block_idx() == 0:
                tla.copy(p_l1, prob)
        else:
            tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.arch.MTE3)
        _set_both_aiv(sync.p_ready, tla.arch.MTE3)


@tla.jit
def _online_fix_half(sync, bufs, tile_first, part: tla.Constexpr[int], m: tla.Constexpr[int] = Q_ROWS):
    width = HEAD_DIM // 2
    src = tla.make_tensor(
        bufs.l0c_o + part * m * width,
        tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
    )
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(sync.o_free, tla.arch.FIX)
    mode = tla.params.L0C2UBMode.SPLIT_N if m == 16 else tla.params.L0C2UBMode.SPLIT_M
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=mode)
    local_width = width // 2 if m == 16 else width
    if tile_first:
        dst = _matrix_tensor(bufs.ub_o + part * local_width, m, width, HEAD_DIM, 1, tla.arch.RowMajor)
        tla.copy(dst, src, params)
    else:
        dst = _matrix_tensor(bufs.ub_otmp_full, m, width, local_width, 1, tla.arch.RowMajor)
        tla.copy(dst, src, params)
    if tla.const_expr(part == 1):
        # The stable replay may reuse L0C only after both halves reach UB.
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(sync.o_ready, tla.arch.FIX)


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
    m: tla.Constexpr[int] = Q_ROWS,
):
    with tla.cube():
        dtype = tla.BFloat16
        p_l0 = tla.make_tensor(
            bufs.l0a1 + Q_ROWS * D_CHUNK,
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
                    _mode2_load_prob(sync, bufs, prob_l0_free, m)
            _signal_pipe(ready)
            tla.mmad(output, p_l0, v_l0, init_c=first)
            tla.set_flag(free)
            if tla.const_expr(seg == 1):
                _online_fix_half(sync, bufs, tile_first, 0, m)
            elif tla.const_expr(seg == 3):
                _online_fix_half(sync, bufs, tile_first, 1, m)
        tla.set_flag(prob_l0_free)


@tla.jit
def _online_tiles(
    sync,
    bufs,
    q_l1,
    kv,
    resolved,
    weights,
    out,
    lse,
    sinks,
    scale,
    task,
    tiles,
    cache_mode,
    prob_l0_free,
    paired: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    decoded: tla.Constexpr[bool],
    m: tla.Constexpr[int] = Q_ROWS,
    head_base=None,
    live_heads: tla.Constexpr[int] = 0,
    tail_query=None,
    disable_cache: tla.Constexpr[bool] = False,
    prev_prefetched=None,
    use_next_pref: tla.Constexpr[bool] = False,
    next_pref_fn=None,
    next_pref_args=None,
):
    rows = m if m == 16 else m // 2
    result_width = 128 if m == 16 else 256
    with tla.vector():
        raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        if tla.const_expr(decoded):
            _read_decoded(raw, kv.ptr, resolved + start, sync.m_dq_rec0)
            _read_decoded(
                tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8), kv.ptr, resolved + start + 16, sync.m_dq_rec1
            )
        else:
            if tla.const_expr(prev_prefetched is None):
                h0 = _tile_has_holes(resolved, False)
                _read32(kv, resolved + start, raw, sync.m_dq_rec0, cache_mode, paired, h0, disable_cache)
                _read32(
                    kv,
                    resolved + start + 32,
                    tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8),
                    sync.m_dq_rec1,
                    cache_mode,
                    paired,
                    h0,
                    disable_cache,
                )
            else:
                if prev_prefetched == 0:
                    h0 = _tile_has_holes(resolved, False)
                    _read32(kv, resolved + start, raw, sync.m_dq_rec0, cache_mode, paired, h0, disable_cache)
                    _read32(
                        kv,
                        resolved + start + 32,
                        tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8),
                        sync.m_dq_rec1,
                        cache_mode,
                        paired,
                        h0,
                        disable_cache,
                    )
    vec_init_from_sinks(
        sync,
        bufs,
        sinks,
        task,
        m,
        rows,
        tla.BFloat16,
        has_sinks=int(has_sinks),
        slot_sum=1,
        slot_max=1,
        omit_sink=True,
    )
    output_lock = sync.m_o16
    for step in tla.range(tiles + 2):
        if step < tiles:
            desc = resolved + step * KV_BLOCK
            mask = weights + (step % 2) * KV_BLOCK
            if tla.const_expr(decoded or paired):
                with tla.vector():
                    _mode2_tile_weights(desc, mask)
            if tla.const_expr(decoded):
                _pack_short_pool(sync, bufs, kv, desc, step % KV_SLOTS, step + 1 < tiles)
            else:
                if tla.const_expr(not paired):
                    with tla.vector():
                        if _tile_has_holes(desc, False) != 0:
                            _mode2_tile_weights(desc, mask)
                _pack_prefetched(
                    sync,
                    bufs,
                    kv,
                    desc,
                    mask,
                    step % KV_SLOTS,
                    step + 1 < tiles,
                    cache_mode,
                    paired,
                    disable_cache=disable_cache,
                )
        if step >= 1 and step <= tiles:
            prev = step - 1
            # Load P for the preceding PV while the next QK is in the Cube pipeline.
            _mode2_qk(sync, bufs, q_l1, prev % KV_SLOTS, False, prob_l0_free, step >= 2, m=m)
            _publish_prob(
                sync,
                bufs,
                weights + (prev % 2) * KV_BLOCK,
                scale,
                prev % 2,
                step == tiles,
                m=m,
                live_heads=live_heads,
                tail_query=tail_query,
                desc=resolved + prev * KV_BLOCK,
                fast_no_holes=(not paired and not decoded and m == 16),
            )
        if step >= 2:
            tile = step - 2
            last = tile + 1 == tiles
            # Each PV produces an independent FP32 tile. Vector applies its matching decay.
            _stream_value_tiles(sync, bufs, tile % KV_SLOTS, True, True, prob_l0_free, last, tile == 0, m)
            with tla.cube():
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            if tla.const_expr(use_next_pref):
                if last:
                    next_pref_fn(*next_pref_args)
            with tla.vector():
                for part in static_range(2):
                    _wait_both_aiv(sync.o_ready, tla.arch.VECTOR)
                    if last:
                        if tla.const_expr(part == 0):
                            output_lock.lock(pipe=tla.arch.VECTOR)
                        if tile == 0:
                            _mode2_finish_values(
                                bufs.ub_o,
                                bufs.ub_o,
                                bufs.ub_o16,
                                _dm(bufs, rows, tile % 2).ptr,
                                _sum(bufs, rows, tile % 2).ptr,
                                bufs.ub_pv_stats,
                                part,
                                result_width,
                                False,
                                True,
                                rows,
                                False,
                                live_heads,
                                tail_query,
                            )
                        else:
                            _mode2_finish_values(
                                bufs.ub_o,
                                bufs.ub_otmp_full,
                                bufs.ub_o16,
                                _dm(bufs, rows, tile % 2).ptr,
                                _sum(bufs, rows, tile % 2).ptr,
                                bufs.ub_pv_stats,
                                part,
                                result_width,
                                True,
                                True,
                                rows,
                                False,
                                live_heads,
                                tail_query,
                            )
                        if tla.const_expr(part == 1):
                            if tla.const_expr(live_heads):
                                shift = tla.Int32(rows - live_heads) if tail_query else tla.Int32(0)
                                row_lse = _vector_tensor(_max(bufs, rows, tile % 2).ptr, VL, 1)
                                lse_out = _vector_tensor(bufs.ub_pv_stats, VL, 1)
                                with tla.vec.func(mode="simd"):
                                    lanes = tla.bitwise_and(
                                        tla.arange(dtype=tla.Int32) + shift, tla.full(VL - 1, dtype=tla.Int32)
                                    )
                                    live, _ = tla.update_mask(live_heads, dtype=tla.Float32)
                                    lse_out.store(tla.gather(row_lse.load(), lanes), mask=live)
                            output_lock.unlock(pipe=tla.arch.VECTOR)
                    elif tile != 0:
                        _mode2_finish_values(
                            bufs.ub_o,
                            bufs.ub_otmp_full,
                            bufs.ub_o16,
                            _dm(bufs, rows, tile % 2).ptr,
                            _sum(bufs, rows, tile % 2).ptr,
                            bufs.ub_pv_stats,
                            part,
                            result_width,
                            True,
                            False,
                            rows,
                            False,
                            live_heads,
                            tail_query,
                        )
                    _set_both_aiv(sync.o_free, tla.arch.VECTOR)
                if last:
                    first = task * m if tla.const_expr(head_base is None) else head_base
                    output_lock.lock(pipe=tla.arch.MTE3)
                    if tla.const_expr(live_heads):
                        owner = tla.Int32(1) if tail_query else tla.Int32(0)
                        offset = tla.Int32(rows - live_heads) if tail_query else tla.Int32(0)
                        if tla.const_expr(m == 16):
                            sub = tla.arch.sub_block_idx()
                            for group in static_range(2):
                                col = (2 * group + sub) * result_width
                                dst = _matrix_tensor(
                                    out.ptr + first.to(tla.Int64) * tla.Int64(HEAD_DIM) + col,
                                    live_heads,
                                    result_width,
                                    HEAD_DIM,
                                    1,
                                    tla.arch.RowMajor,
                                )
                                src = _matrix_tensor(
                                    bufs.ub_o16 + offset * HEAD_DIM + group * result_width,
                                    live_heads,
                                    result_width,
                                    HEAD_DIM,
                                    1,
                                    tla.arch.RowMajor,
                                )
                                tla.copy(dst, src)
                        if tla.arch.sub_block_idx() == owner:
                            if tla.const_expr(m != 16):
                                layout = tla.make_layout_with_tag(
                                    (live_heads, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor
                                )
                                tla.copy(
                                    tla.make_tensor(out.ptr + first.to(tla.Int64) * tla.Int64(HEAD_DIM), layout),
                                    tla.make_tensor(bufs.ub_o16 + offset * HEAD_DIM, layout),
                                )
                            ld = _vector_layout(live_heads, 1)
                            tla.copy(tla.make_tensor(lse.ptr + first, ld), tla.make_tensor(bufs.ub_pv_stats, ld))
                        _signal_pipe(sync.phy_m3v)
                    else:
                        row = first + tla.arch.sub_block_idx() * rows
                        layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
                        tla.copy(
                            tla.make_tensor(out.ptr + row.to(tla.Int64) * tla.Int64(HEAD_DIM), layout),
                            tla.make_tensor(bufs.ub_o16, layout),
                        )
                        ld = _vector_layout(rows, 1)
                        tla.copy(tla.make_tensor(lse.ptr + row, ld), _max(bufs, rows, tile % 2))
                        _signal_pipe(sync.phy_m3v)
                    output_lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _kimi_query_bounds(task, cu_q, lengths, batch, span, width, causal: tla.Constexpr[bool], tokens):
    seq = tla.Int32(0)
    end = tla.Int32(0)
    if span > 0:
        seq = task // span
        end = (seq + 1) * span
    else:
        # TND permits empty sequences and arbitrary monotone offsets. Validate
        # the balanced-span estimate against this invocation's offsets.
        short = tokens // batch
        extra = tokens - short * batch
        boundary = extra * (short + 1)
        seq = tla.Int32(0)
        if task < boundary:
            seq = task // (short + 1)
        elif short > 0:
            seq = extra + (task - boundary) // short
        end = cu_q[seq]
        start = tla.Int32(0)
        if seq > 0:
            start = cu_q[seq - 1]
        if task < start or task >= end:
            seq = tla.Int32(0)
            if batch <= 64:
                for step in static_range(6):
                    probe = seq + (32 >> step)
                    if probe < batch:
                        if cu_q[probe - 1] <= task:
                            seq = probe
            else:
                for pos in tla.range(1, batch):
                    if cu_q[pos - 1] <= task:
                        seq = pos
            end = cu_q[seq]
    visible = lengths[seq]
    if causal:
        visible = visible - (end - task - 1)
    return seq, _clamp_row_count(visible, width * _MODE2_PAGE_SIZE)


# Unified 8-bucket physical-address staging for large KV pools (shared by H=6/12/96).


@tla.jit
def _rank_by_lane(physical, ordered, resolved, row, pages, chunks, write_inverse: tla.Constexpr[bool] = True):
    ids = _vector_tensor(physical, 2048, 1)
    by_rank = _vector_tensor(ordered, 2048, 1)
    if tla.const_expr(write_inverse):
        inverse = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 2048, 1)
    with tla.vec.func(mode="simd"):
        zero = tla.full(0, dtype=tla.Int32)
        one = tla.full(1, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        lanes = tla.arange(dtype=tla.Int32)
        last = tla.full(63, dtype=tla.Int32)
        limit = tla.full(pages, dtype=tla.Int32)
        small = tla.cmp(limit, tla.full(131072, dtype=tla.Int32), mode="le")
        medium = tla.cmp(limit, tla.full(262144, dtype=tla.Int32), mode="le")
        base = tla.full(row, dtype=tla.Int32)
        n0 = tla.full(0, dtype=tla.Int32)
        n1 = tla.full(0, dtype=tla.Int32)
        n2 = tla.full(0, dtype=tla.Int32)
        n3 = tla.full(0, dtype=tla.Int32)
        n4 = tla.full(0, dtype=tla.Int32)
        n5 = tla.full(0, dtype=tla.Int32)
        n6 = tla.full(0, dtype=tla.Int32)
        n7 = tla.full(0, dtype=tla.Int32)
        n8 = tla.full(0, dtype=tla.Int32)
        for chunk in tla.range(chunks):
            count_key = _vector_view(ids, chunk, 64).load()
            count_high = tla.where(medium, tla.shift_right(count_key, 22), tla.shift_right(count_key, 23))
            count_group = tla.where(small, tla.shift_right(count_key, 21), count_high)
            count_bucket = tla.where(tla.cmp(count_key, zero, mode="lt"), tla.full(8, dtype=tla.Int32), count_group)
            n0 = n0 + tla.where(tla.cmp(count_bucket, tla.full(0, dtype=tla.Int32), mode="eq"), one, zero)
            n1 = n1 + tla.where(tla.cmp(count_bucket, tla.full(1, dtype=tla.Int32), mode="eq"), one, zero)
            n2 = n2 + tla.where(tla.cmp(count_bucket, tla.full(2, dtype=tla.Int32), mode="eq"), one, zero)
            n3 = n3 + tla.where(tla.cmp(count_bucket, tla.full(3, dtype=tla.Int32), mode="eq"), one, zero)
            n4 = n4 + tla.where(tla.cmp(count_bucket, tla.full(4, dtype=tla.Int32), mode="eq"), one, zero)
            n5 = n5 + tla.where(tla.cmp(count_bucket, tla.full(5, dtype=tla.Int32), mode="eq"), one, zero)
            n6 = n6 + tla.where(tla.cmp(count_bucket, tla.full(6, dtype=tla.Int32), mode="eq"), one, zero)
            n7 = n7 + tla.where(tla.cmp(count_bucket, tla.full(7, dtype=tla.Int32), mode="eq"), one, zero)
            n8 = n8 + tla.where(tla.cmp(count_bucket, tla.full(8, dtype=tla.Int32), mode="eq"), one, zero)
        carry = zero
        scan = n0
        for lev0 in static_range(6):
            left = lanes - tla.full(1 << lev0, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end0 = scan + carry
        pos0 = end0 - n0
        carry = tla.gather(end0, last)
        scan = n1
        for lev1 in static_range(6):
            left = lanes - tla.full(1 << lev1, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end1 = scan + carry
        pos1 = end1 - n1
        carry = tla.gather(end1, last)
        scan = n2
        for lev2 in static_range(6):
            left = lanes - tla.full(1 << lev2, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end2 = scan + carry
        pos2 = end2 - n2
        carry = tla.gather(end2, last)
        scan = n3
        for lev3 in static_range(6):
            left = lanes - tla.full(1 << lev3, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end3 = scan + carry
        pos3 = end3 - n3
        carry = tla.gather(end3, last)
        scan = n4
        for lev4 in static_range(6):
            left = lanes - tla.full(1 << lev4, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end4 = scan + carry
        pos4 = end4 - n4
        carry = tla.gather(end4, last)
        scan = n5
        for lev5 in static_range(6):
            left = lanes - tla.full(1 << lev5, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end5 = scan + carry
        pos5 = end5 - n5
        carry = tla.gather(end5, last)
        scan = n6
        for lev6 in static_range(6):
            left = lanes - tla.full(1 << lev6, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end6 = scan + carry
        pos6 = end6 - n6
        carry = tla.gather(end6, last)
        scan = n7
        for lev7 in static_range(6):
            left = lanes - tla.full(1 << lev7, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end7 = scan + carry
        pos7 = end7 - n7
        carry = tla.gather(end7, last)
        scan = n8
        for lev8 in static_range(6):
            left = lanes - tla.full(1 << lev8, dtype=tla.Int32)
            other = tla.gather(scan, tla.max(left, zero))
            scan = tla.where(tla.cmp(left, zero, mode="ge"), scan + other, scan)
        end8 = scan + carry
        pos8 = end8 - n8
        carry = tla.gather(end8, last)
        for seg in tla.range(chunks):
            key = _vector_view(ids, seg, 64).load()
            high = tla.where(medium, tla.shift_right(key, 22), tla.shift_right(key, 23))
            group = tla.where(small, tla.shift_right(key, 21), high)
            bucket = tla.where(tla.cmp(key, zero, mode="lt"), tla.full(8, dtype=tla.Int32), group)
            rank = zero
            active = tla.cmp(bucket, tla.full(0, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos0, rank)
            pos0 = pos0 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(1, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos1, rank)
            pos1 = pos1 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(2, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos2, rank)
            pos2 = pos2 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(3, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos3, rank)
            pos3 = pos3 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(4, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos4, rank)
            pos4 = pos4 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(5, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos5, rank)
            pos5 = pos5 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(6, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos6, rank)
            pos6 = pos6 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(7, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos7, rank)
            pos7 = pos7 + tla.where(active, one, zero)
            active = tla.cmp(bucket, tla.full(8, dtype=tla.Int32), mode="eq")
            rank = tla.where(active, pos8, rank)
            pos8 = pos8 + tla.where(active, one, zero)
            tla.scatter(by_rank, key, rank.bitcast(tla.UInt32))
            if tla.const_expr(write_inverse):
                value = tla.where(tla.cmp(key, zero, mode="ge"), base + rank, invalid)
                _vector_view(inverse, seg, 64).store(value)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _ordered_dma(dst, src, desc, rows, cache):
    ids = _vector_tensor(desc, rows, 1)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    for r in tla.range(0, rows, 2):
        a = ids[r]
        b = ids[r + 1]
        p = a.to(tla.Int64) * tla.Int64(656)
        q = b.to(tla.Int64) * tla.Int64(656)
        delta = q - p
        target = dst + r * 672
        if delta > zero and delta < max_delta:
            _mode2_copy_records(target, src + p, 2, delta, cache)
        else:
            _mode2_copy_singles(target, src, a, b, p, q, cache)


@tla.jit
def prepare_query(
    sync,
    bufs,
    ready,
    go,
    kv,
    indices,
    table,
    offsets,
    lengths,
    records,
    resolved,
    query,
    count,
    batch,
    span,
    pages,
    tokens,
    table_width: tla.Constexpr[int],
    causal: tla.Constexpr[bool],
):
    with tla.vector():
        _signal_pipe(sync.bc_v2m)
        _signal_pipe(sync.bc_m3m2)
        logical = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
        physical = logical + 2048
        permutation = physical + 2112
        lookup = tla.recast_ptr(bufs.ub_o, dtype=tla.Int32)
        input_row = query * 2048
        row = tla.arch.block_idx() * 2048
        seq, visible = _kimi_query_bounds(query, offsets, lengths, batch, span, table_width, causal, tokens)
        n_tiles = (count + 127) // 128
        width = n_tiles * 128
        chunks = n_tiles * 2
        layout = _vector_layout(width, 1)
        page_layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(logical, layout), tla.make_tensor(indices.ptr + input_row, layout))
        tla.copy(tla.make_tensor(lookup, page_layout), tla.make_tensor(table.ptr + seq * table_width, page_layout))
        _signal_pipe(sync.phy_m2v)
        _mode2_resolve_records(logical, lookup, physical, None, count, visible, pages, width, False, physical + 2048)
        _rank_by_lane(physical, permutation, resolved, row, pages, chunks)
        first = tla.Int32(0)
        phys = _vector_tensor(permutation, 2112, 1)
        _signal_pipe(sync.phy_vs)

        part = tla.arch.sub_block_idx()
        phys[2048] = tla.Int32(-1)
        # Each AIV owns alternate tiles in this query's private GM segment.
        for tile in tla.range(part, n_tiles, 2):
            remaining = count - tile * 128
            rows = remaining if remaining < 128 else tla.Int32(128)
            for stage in static_range(5):
                if tla.const_expr(stage < 4):
                    available = rows - stage * 32
                    if available > 0:
                        n = available if available < 32 else tla.Int32(32)
                        even = stage % 2 == 0
                        bank = tla.recast_ptr(bufs.ub_kv0 if even else bufs.ub_o, dtype=tla.UInt8)
                        tla.wait_flag(sync.kv_mte3_mte2_0 if even else sync.kv_mte3_mte2_1)
                        _ordered_dma(
                            bank,
                            kv.ptr,
                            permutation + first + tile * 128 + stage * 32,
                            n,
                            tla.params.CachePolicy.DISABLE,
                        )
                        tla.set_flag(sync.kv_mte2_mte3_0 if even else sync.kv_mte2_mte3_1)
                if tla.const_expr(stage > 0):
                    previous = stage - 1
                    available = rows - previous * 32
                    if available > 0:
                        n = available if available < 32 else tla.Int32(32)
                        even = previous % 2 == 0
                        bank = tla.recast_ptr(bufs.ub_kv0 if even else bufs.ub_o, dtype=tla.UInt8)
                        tla.wait_flag(sync.kv_mte2_mte3_0 if even else sync.kv_mte2_mte3_1)
                        src = _matrix_tensor(tla.recast_ptr(bank, dtype=tla.UInt32), n, 164, 168, 1, tla.arch.RowMajor)
                        dst = _matrix_tensor(
                            tla.recast_ptr(records.ptr, dtype=tla.UInt32) + (row + tile * 128 + previous * 32) * 164,
                            n,
                            164,
                            164,
                            1,
                            tla.arch.RowMajor,
                        )
                        tla.copy(dst, src)
                        tla.set_flag(sync.kv_mte3_mte2_0 if even else sync.kv_mte3_mte2_1)

        # Scalar reads of the ranked descriptors must complete before the next vector
        # scatter can overwrite this private region.
        _signal_pipe(sync.phy_s2v)
        _signal_pipe(sync.phy_m3s)
        _set_both_aiv(ready, tla.arch.MTE3)
    with tla.cube():
        _wait_both_aiv(ready, tla.arch.MTE1)
        _set_both_aiv(go, tla.arch.MTE1)
    with tla.vector():
        _wait_both_aiv(go, tla.arch.MTE2)


@tla.jit
def _resolve_bucket_inplace(
    sync,
    bufs,
    indices,
    table,
    offsets,
    lengths,
    resolved,
    query,
    count,
    batch,
    span,
    pages,
    tokens,
    table_width: tla.Constexpr[int],
    causal: tla.Constexpr[bool],
):
    with tla.vector():
        _signal_pipe(sync.bc_v2m)
        _signal_pipe(sync.bc_m3m2)
        logical = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
        physical = logical + 2048
        lookup = tla.recast_ptr(bufs.ub_o, dtype=tla.Int32)
        seq, visible = _kimi_query_bounds(query, offsets, lengths, batch, span, table_width, causal, tokens)
        n_tiles = (count + 127) // 128
        width = n_tiles * 128
        chunks = n_tiles * 2
        layout = _vector_layout(width, 1)
        page_layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(logical, layout), tla.make_tensor(indices.ptr + query * 2048, layout))
        tla.copy(tla.make_tensor(lookup, page_layout), tla.make_tensor(table.ptr + seq * table_width, page_layout))
        _signal_pipe(sync.phy_m2v)
        _mode2_resolve_records(logical, lookup, physical, None, count, visible, pages, width, False, physical + 2048)
        _rank_by_lane(physical, tla.recast_ptr(resolved, dtype=tla.Int32), resolved, tla.Int32(0), pages, chunks, False)
        _signal_pipe(sync.phy_vs)


@tla.jit
def _dcp_resolve_query(
    sync,
    input_banks,
    indices,
    table,
    resolved,
    first,
    count,
    tiles,
    visible,
    pages,
    pair_descriptors: tla.Constexpr[bool],
    compact: tla.Constexpr[bool] = False,
):
    """Resolve the live prefix without a compaction pass."""
    with tla.vector():
        width = tiles * 128
        raw = tla.recast_ptr(input_banks[0], dtype=tla.Int32)
        lock = sync.m_dq_rec0
        lock.lock(pipe=tla.arch.MTE2)
        layout = _vector_layout(width, 1)
        tla.copy(tla.make_tensor(raw, layout), tla.make_tensor(indices.ptr + first, layout))
        lock.unlock(pipe=tla.arch.MTE2)
        lock.lock(pipe=tla.arch.VECTOR)
        source = _vector_tensor(raw, width, 1)
        destination = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), width, 1)
        page_table = _vector_tensor(table, (visible + 127) // 128, 1)
        with tla.vec.func(mode="simd"):
            lanes = tla.arange(dtype=tla.Int32)
            remaining = count
            limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
            page_limit = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
            page_mask = tla.full(127, dtype=tla.Int32)
            invalid = tla.full(-1, dtype=tla.Int32)
            for chunk in tla.range(width // 64):
                requested = tla.cmp(lanes, remaining, mode="lt")
                remaining = remaining - 64
                logical = _vector_view(source, chunk, 64).load()
                live = tla.cmp(logical.bitcast(tla.UInt32), limit, mode="lt", mask=requested)
                physical_page = tla.gather(page_table, tla.shift_right(logical, 7), mask=live)
                valid = tla.cmp(physical_page.bitcast(tla.UInt32), page_limit, mode="lt", mask=live)
                address = tla.shift_left(physical_page, 7) + tla.bitwise_and(logical, page_mask)
                _vector_view(destination, chunk, 64).store(tla.where(valid, address, invalid))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        _signal_pipe(sync.phy_vs)
        lock.unlock(pipe=tla.arch.VECTOR)


@tla.jit
def _prefetch_next_small(
    do_next_pref,
    resolved_read_done,
    sync,
    bufs,
    kv,
    page_map,
    table,
    ids,
    resolved,
    offsets,
    lengths,
    next_tok,
    next_cnt,
    next_tiles,
    batch,
    span,
    pages,
    tokens,
    cache,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
):
    if do_next_pref != 0:
        with tla.vector():
            _signal_pipe(resolved_read_done)
        n_seq, n_vis = _kimi_query_bounds(next_tok, offsets, lengths, batch, span, table_width, causal, tokens)
        raw_n = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        _mode2_load_table(page_map, table, n_seq, table_width)
        _dcp_resolve_query(
            sync,
            (raw_n,),
            ids,
            page_map,
            resolved,
            next_tok * index_width,
            next_cnt if mask_prefix else tla.as_numeric(index_width),
            next_tiles,
            n_vis,
            pages,
            False,
            compact=False,
        )
        with tla.vector():
            part_n = tla.arch.sub_block_idx() * 64
            t0_holes = _tile_has_holes(resolved, False)
            _read32(
                kv,
                resolved + part_n,
                raw_n,
                sync.m_dq_rec0,
                cache,
                False,
                t0_holes,
                table_width >= 16,
            )
            _read32(
                kv,
                resolved + part_n + 32,
                tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8),
                sync.m_dq_rec1,
                cache,
                False,
                t0_holes,
                table_width >= 16,
            )


HEAD_TILE = 16


@tla.kernel
def kimi_attention_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    offsets: tla.Tensor,
    lengths: tla.Tensor,
    prefix_ids: tla.Tensor,
    out: tla.Tensor,
    stats: tla.Tensor,
    records: tla.Tensor,
    scale: tla.Float32,
    tokens: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    live_heads: tla.Constexpr[int],
    q_window: tla.Constexpr[bool],
    staged: tla.Constexpr[bool],
    bucket_inplace: tla.Constexpr[bool] = False,
):
    head_tile = HEAD_TILE
    kv_block = 128
    max_table_pages = 1024
    sync, bufs, page_map, resolved, weights, q_l1, prob_free, _ = _pipeline_buffers(head_tile, staged)
    resolved_read_done = tla.flag("kimi_resolved_read_done", tla.arch.SCALAR, tla.arch.MTE2, id=6)
    if tla.const_expr(staged):
        ready = tla.cross_flag("kimi_small_staged_ready", mode=4)
        go = tla.cross_flag("kimi_small_staged_go", mode=4)
        read_done = tla.cross_flag("kimi_small_staged_read_done", mode=4)
        free = tla.cross_flag("kimi_small_staged_free", mode=4)
    cache = tla.Int32(4 if table_width >= 16 else 0)
    can_xpref = (not staged) and (not bucket_inplace) and (table_width <= max_table_pages)
    prev_pref = tla.Int32(0)
    bnum = tla.arch.block_num()
    for token in tla.range(tla.arch.block_idx(), tokens, bnum):
        count = (
            _prefix_length(prefix_ids, token, index_width)
            if tla.const_expr(mask_prefix)
            else tla.as_numeric(index_width)
        )
        if count == 0:
            prev_pref = tla.Int32(0)
            store_empty(sync, bufs, out, stats, token, head_tile, live_heads)
        else:
            tiles = (count + kv_block - 1) // kv_block
            tiles = tiles if tiles > 0 else tla.as_numeric(1)
            if tla.const_expr(staged):
                prepare_query(
                    sync,
                    bufs,
                    ready,
                    go,
                    kv,
                    ids,
                    table,
                    offsets,
                    lengths,
                    records,
                    resolved,
                    token,
                    count,
                    batch,
                    span,
                    pages,
                    tokens,
                    table_width,
                    causal,
                )
            elif tla.const_expr(bucket_inplace):
                _resolve_bucket_inplace(
                    sync,
                    bufs,
                    ids,
                    table,
                    offsets,
                    lengths,
                    resolved,
                    token,
                    count,
                    batch,
                    span,
                    pages,
                    tokens,
                    table_width,
                    causal,
                )
            elif tla.const_expr(can_xpref):
                if prev_pref == 0:
                    seq, visible = _kimi_query_bounds(token, offsets, lengths, batch, span, table_width, causal, tokens)
                    raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                    _mode2_load_table(page_map, table, seq, table_width)
                    _dcp_resolve_query(
                        sync,
                        (raw,),
                        ids,
                        page_map,
                        resolved,
                        token * index_width,
                        count if mask_prefix else tla.as_numeric(index_width),
                        tiles,
                        visible,
                        pages,
                        False,
                        compact=False,
                    )
            else:
                seq, visible = _kimi_query_bounds(token, offsets, lengths, batch, span, table_width, causal, tokens)
                raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                lookup = page_map
                if tla.const_expr(table_width > max_table_pages):
                    with tla.vector():
                        _signal_pipe(sync.bc_v2m)
                    lookup = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
                _mode2_load_table(lookup, table, seq, table_width)
                _dcp_resolve_query(
                    sync,
                    (raw,),
                    ids,
                    lookup,
                    resolved,
                    token * index_width,
                    count if mask_prefix else tla.as_numeric(index_width),
                    tiles,
                    visible,
                    pages,
                    False,
                    compact=False,
                )
            if tla.const_expr(q_window):
                first = token * live_heads
                tail = first + head_tile > tokens * live_heads
                first = first + live_heads - head_tile if tail else first
            else:
                first = token * head_tile
                tail = False
            prefix = _mode2_query_prefix(bufs, 2, False, head_tile)
            _mode2_fetch_query(sync, q_l1, prefix, q, 0, head_tile, first)
            _mode2_install_query(sync, bufs, prefix)

            next_tok = token + bnum
            do_next_pref = tla.Int32(0)
            next_cnt = tla.Int32(0)
            next_tiles = tla.Int32(0)
            if tla.const_expr(can_xpref):
                if next_tok < tokens:
                    next_cnt = (
                        _prefix_length(prefix_ids, next_tok, index_width)
                        if tla.const_expr(mask_prefix)
                        else tla.as_numeric(index_width)
                    )
                    if next_cnt > 0:
                        next_tiles = (next_cnt + kv_block - 1) // kv_block
                        next_tiles = next_tiles if next_tiles > 0 else tla.as_numeric(1)
                        do_next_pref = tla.Int32(1)

            _online_tiles(
                sync,
                bufs,
                q_l1,
                records if tla.const_expr(staged) else kv,
                resolved,
                weights,
                out,
                stats,
                stats,
                scale,
                0,
                tiles,
                cache,
                prob_free,
                False,
                False,
                False,
                m=head_tile,
                head_base=token * live_heads,
                live_heads=live_heads,
                tail_query=tail,
                disable_cache=(table_width >= 16),
                prev_prefetched=prev_pref if tla.const_expr(can_xpref) else None,
                use_next_pref=can_xpref,
                next_pref_fn=_prefetch_next_small,
                next_pref_args=(
                    do_next_pref,
                    resolved_read_done,
                    sync,
                    bufs,
                    kv,
                    page_map,
                    table,
                    ids,
                    resolved,
                    offsets,
                    lengths,
                    next_tok,
                    next_cnt,
                    next_tiles,
                    batch,
                    span,
                    pages,
                    tokens,
                    cache,
                    table_width,
                    index_width,
                    mask_prefix,
                    causal,
                )
                if tla.const_expr(can_xpref)
                else None,
            )
            if tla.const_expr(can_xpref):
                prev_pref = do_next_pref
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
            if tla.const_expr(staged):
                with tla.vector():
                    _signal_pipe(sync.phy_m2v)
                    _set_both_aiv(read_done, tla.arch.MTE2)
                with tla.cube():
                    _wait_both_aiv(read_done, tla.arch.MTE1)
                    _set_both_aiv(free, tla.arch.MTE1)
                with tla.vector():
                    _wait_both_aiv(free, tla.arch.MTE3)

    _drain_sync(sync, prob_free, staged)


@dataclass
class Head96Buffers:
    l1_k: object
    l1_rope: object
    l1_p: object
    ub_kv0: object
    ub_kv1: object
    ub_o16: object
    ub_otmp_full: object
    ub_o: object
    ub_p: object
    ub_s: object
    ub_sum: object
    ub_max: object
    ub_dm: object
    ub_sink: object
    ub_pv_stats: object


@tla.jit
def _allocate_buffers():
    u = tla.AddressSpace.ub
    l1_space = tla.AddressSpace.l1
    b = tla.BFloat16
    f = tla.Float32
    return Head96Buffers(
        tla.allocate(3 * 128 * 512, b, l1_space, 512),
        tla.allocate(2 * 128 * 64, b, l1_space, 512),
        tla.allocate(96 * 128, b, l1_space, 512),
        tla.allocate(32 * 672, tla.UInt8, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(6144 + 32 * 672 // 4, f, u, 256),
        tla.allocate(48 * 512, f, u, 256),
        tla.allocate(48 * 128, b, u, 256),
        tla.allocate(48 * 128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(96, f, u, 256),
        tla.allocate(48, f, u, 256),
        tla.allocate(128, f, u, 256),
    )


@tla.jit
def _copy_kv_rec(dst, src, count, stride, disable_cache: tla.Constexpr[bool]):
    if tla.const_expr(disable_cache):
        _mode2_copy_records(dst, src, count, stride, tla.params.CachePolicy.DISABLE)
    else:
        _mode2_copy_records(dst, src, count, stride, tla.params.CachePolicy.NORMAL)


@tla.jit
def _gather32_no_holes(dst, src, resolved, disable_cache: tla.Constexpr[bool], is_sorted: tla.Constexpr[bool]):
    """Compact branch-free 32-bit scalar gather for no-holes tiles."""
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 32, 1)
    max_diff = tla.Int32(3273549)
    for row in tla.range(0, 32, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        if tla.const_expr(is_sorted):
            lo = a
            hi = b
        else:
            lo = a if a < b else b
            hi = b if a < b else a
        diff = hi - lo
        offset_lo = lo.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
        if diff > 0 and diff < max_diff:
            _copy_kv_rec(output, src + offset_lo, 2, diff * _MODE2_RECORD_BYTES, disable_cache)
        else:
            offset_hi = hi.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            _copy_kv_rec(output, src + offset_lo, 1, _MODE2_RECORD_BYTES, disable_cache)
            _copy_kv_rec(output + _MODE2_UB_RECORD_BYTES, src + offset_hi, 1, _MODE2_RECORD_BYTES, disable_cache)


@tla.jit
def _gather32_safe(dst, src, resolved, disable_cache: tla.Constexpr[bool]):
    """Ultra-compact hole-safe scalar gather (skips invalid < 0 rows)."""
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 32, 1)
    for row in tla.range(32):
        idx = ids[row]
        if idx >= 0:
            off = idx.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            _copy_kv_rec(dst + row * _MODE2_UB_RECORD_BYTES, src + off, 1, _MODE2_RECORD_BYTES, disable_cache)


@tla.jit
def _tile_has_holes(desc_ptr, is_sorted: tla.Constexpr[bool]):
    """Check if a 128-row tile contains any invalid (-1) row: sorted has -1 at [0], compacted/tail has -1 at [127]."""
    v = _vector_tensor(tla.recast_ptr(desc_ptr, dtype=tla.Int32), 128, 1)
    return tla.Int32(1) if v[0 if tla.const_expr(is_sorted) else 127] < 0 else tla.Int32(0)


@tla.jit
def _read32_fast(
    kv,
    desc,
    raw,
    lock,
    disable_cache: tla.Constexpr[bool],
    has_holes,
    is_sorted: tla.Constexpr[bool],
    known_no_holes: tla.Constexpr[bool] = False,
):
    lock.lock(pipe=tla.arch.MTE2)
    if tla.const_expr(known_no_holes):
        _gather32_no_holes(raw, kv.ptr, desc, disable_cache, is_sorted)
    else:
        if has_holes != 0:
            _gather32_safe(raw, kv.ptr, desc, disable_cache)
        else:
            _gather32_no_holes(raw, kv.ptr, desc, disable_cache, is_sorted)
    lock.unlock(pipe=tla.arch.MTE2)


@tla.jit
def _store_empty_partial(sync, bufs, partial_o, partial_stats, slot, slots, tail_k_splits: tla.Constexpr[int]):
    with tla.vector():
        rows = 48
        row = slot * 96 + tla.arch.sub_block_idx() * rows
        chunk_elems = 24 * 128
        tail_idx_s = slot // tail_k_splits
        split_idx_s = slot % tail_k_splits
        h0_s = tla.arch.sub_block_idx() * 2
        h1_s = h0_s + 1
        z_ub = _matrix_tensor(bufs.ub_otmp_full, 24, 128, 128, 1, tla.arch.RowMajor)
        max_ub = _vector_tensor(bufs.ub_max, rows, 1)
        sum_ub = _vector_tensor(bufs.ub_sum, rows, 1)
        sync.m_o16.lock(pipe=tla.arch.VECTOR)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            zv = tla.full(0.0, dtype=tla.Float32)
            max_ub.store(tla.full(-2.0e38, dtype=tla.Float32), mask=active)
            sum_ub.store(zv, mask=active)
            for rz in tla.range(24):
                _matrix_tile(z_ub, rz, 0, 1, VL).store(zv)
                _matrix_tile(z_ub, rz, VL, 1, VL).store(zv)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.arch.VECTOR)
        sync.m_o16.lock(pipe=tla.arch.MTE3)
        z_vec = _vector_tensor(bufs.ub_otmp_full, chunk_elems, 1)
        for seg in tla.range(4):
            off0 = (((tail_idx_s * 4 + seg) * 4 + h0_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(
                chunk_elems
            )
            off1 = (((tail_idx_s * 4 + seg) * 4 + h1_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(
                chunk_elems
            )
            tla.copy(_vector_tensor(partial_o.ptr + off0, chunk_elems, 1), z_vec)
            tla.copy(_vector_tensor(partial_o.ptr + off1, chunk_elems, 1), z_vec)
        ld = _vector_layout(rows, 1)
        tla.copy(tla.make_tensor(partial_stats.ptr + row, ld), max_ub)
        tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + row, ld), sum_ub)
        _signal_pipe(sync.phy_m3v)
        sync.m_o16.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _compact_resolved(resolved, start_idx, width):
    physical = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), width, 1)
    write = start_idx
    for read in tla.range(start_idx, width):
        entry = physical[read]
        if entry != _MODE2_INVALID_ROW:
            physical[write] = entry
            write = write + 1
    for tail in tla.range(write, width):
        physical[tail] = tla.Int32(_MODE2_INVALID_ROW)


@tla.jit
def _resolve_and_prefetch_tile0(
    sync,
    bufs,
    kv,
    ids,
    table,
    lookup,
    resolved,
    seq,
    first,
    count,
    tiles,
    visible,
    pages,
    tile_shift,
    disable_cache: tla.Constexpr[bool],
    table_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
):
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    if tla.const_expr(pre_resolved):
        with tla.vector():
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            _signal_pipe(sync.bc_v2m)
            tla.copy(
                tla.make_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), layout),
                tla.make_tensor(ids.ptr + first, layout),
            )
            _signal_pipe(sync.phy_m2v)
            _signal_pipe(sync.phy_vs)
            h_flag = _tile_has_holes(resolved + tile_shift * 128, True)
            start = tla.arch.sub_block_idx() * 64
            _read32_fast(kv, resolved + tile_shift * 128 + start, raw_a, sync.m_dq_rec0, disable_cache, h_flag, True)
            _read32_fast(
                kv, resolved + tile_shift * 128 + start + 32, raw_b, sync.m_dq_rec1, disable_cache, h_flag, True
            )
    elif tla.const_expr(table_width <= 4096):
        with tla.vector():
            _signal_pipe(sync.bc_v2m)
        _mode2_load_table(lookup, table, seq, table_width)
        with tla.vector():
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            ids_ub = tla.recast_ptr(bufs.ub_kv1, dtype=tla.Int32)
            hole_flag0 = ids_ub + _MODE2_TOPK
            hole_flag1 = ids_ub + _MODE2_TOPK + VL
            tla.copy(tla.make_tensor(ids_ub, layout), tla.make_tensor(ids.ptr + first, layout))
            _signal_pipe(sync.phy_m2v)
            t0_count = (count if count < 128 else tla.Int32(128)) if tla.const_expr(mask_prefix) else None
            _mode2_resolve_records(ids_ub, lookup, resolved, None, t0_count, visible, pages, 128, False, hole_flag0)
            _signal_pipe(sync.phy_vs)
            status0 = _vector_tensor(hole_flag0, VL, 1)
            t0_ok = (status0[0] == 0) and (count >= 128 if tla.const_expr(mask_prefix) else True)
            start = tla.arch.sub_block_idx() * 64
            if t0_ok:
                _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(0), False, True)
                _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(0), False, True)
                if width > 128:
                    rem_count = (count - 128 if count > 128 else tla.Int32(0)) if tla.const_expr(mask_prefix) else None
                    _mode2_resolve_records(
                        ids_ub + 128,
                        lookup,
                        resolved + 128,
                        None,
                        rem_count,
                        visible,
                        pages,
                        width - 128,
                        False,
                        hole_flag1,
                    )
                    _signal_pipe(sync.phy_vs)
                    status1 = _vector_tensor(hole_flag1, VL, 1)
                    if status1[0] != 0:
                        _compact_resolved(resolved, tla.Int32(128), width)
                _signal_pipe(sync.phy_s2v)
            else:
                if width > 128:
                    rem_count = (count - 128 if count > 128 else tla.Int32(0)) if tla.const_expr(mask_prefix) else None
                    _mode2_resolve_records(
                        ids_ub + 128,
                        lookup,
                        resolved + 128,
                        None,
                        rem_count,
                        visible,
                        pages,
                        width - 128,
                        False,
                        hole_flag1,
                    )
                    _signal_pipe(sync.phy_vs)
                _compact_resolved(resolved, tla.Int32(0), width)
                _signal_pipe(sync.phy_s2v)
                _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
                _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False)
    else:
        with tla.vector():
            _signal_pipe(sync.bc_v2m)
        _mode2_load_table(lookup, table, seq, table_width)
        with tla.vector():
            record_lock = sync.m_dq_rec0
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            raw_i32 = tla.recast_ptr(raw_a, dtype=tla.Int32)
            record_lock.lock(pipe=tla.arch.MTE2)
            tla.copy(tla.make_tensor(raw_i32, layout), tla.make_tensor(ids.ptr + first, layout))
            record_lock.unlock(pipe=tla.arch.MTE2)
            record_lock.lock(pipe=tla.arch.VECTOR)
            hole_flag = raw_i32 + _MODE2_TOPK
            _mode2_resolve_records(
                raw_i32,
                lookup,
                resolved,
                None,
                count if tla.const_expr(mask_prefix) else None,
                visible,
                pages,
                width,
                False,
                hole_flag,
            )
            _signal_pipe(sync.phy_vs)
            status = _vector_tensor(hole_flag, VL, 1)
            if status[0] != 0:
                _compact_resolved(resolved, tla.Int32(0), width)
                _signal_pipe(sync.phy_s2v)
            record_lock.unlock(pipe=tla.arch.VECTOR)
            _signal_pipe(sync.phy_vs)
            start = tla.arch.sub_block_idx() * 64
            _signal_pipe(sync.bc_v2m)
            _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
            _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False)


# ---------------------------------------------------------------------------
# Fast 2-group interleaved no-holes FP32-scale KV dequantizer & packer
# ---------------------------------------------------------------------------
@tla.jit
def _pack_records_no_holes(raw, out):
    rows = _MODE2_GATHER_ROWS
    pitch = rows + 1
    tag = tla.arch.RowMajor
    fp8 = _matrix_tensor(
        tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag
    )
    scales = _matrix_tensor(
        tla.recast_ptr(raw + _MODE2_SCALE_OFFSET, dtype=tla.Float32), rows, 4, _MODE2_UB_RECORD_BYTES // 4, 1, tag
    )
    rope = _matrix_tensor(
        tla.recast_ptr(raw + HEAD_DIM, dtype=tla.BFloat16), rows, ROPE_DIM, _MODE2_UB_RECORD_BYTES // 2, 1, tag
    )
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, _MODE2_QUERY_DIM * pitch, 16, 1, tag)
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        f32_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        expand0 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.UNKNOWN,
            round_mode=tla.params.RoundMode.CAST_NONE,
        )
        expand1 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE,
            sat_mode=tla.params.SatMode.UNKNOWN,
            round_mode=tla.params.RoundMode.CAST_NONE,
        )
        narrow0 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        narrow1 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        for row in tla.range(rows):
            for gp in static_range(2):
                g0 = gp * 2
                g1 = g0 + 1
                s0 = _matrix_tile(scales, row, g0, 1, 1).load(params=brc32)
                s1 = _matrix_tile(scales, row, g1, 1, 1).load(params=brc32)
                v0 = (
                    _matrix_tile(fp8, row, (g0 * _MODE2_FP8_GROUP) // 2, 1, 64)
                    .load(params=unpack)
                    .bitcast(tla.Float8E4M3FN)
                )
                v1 = (
                    _matrix_tile(fp8, row, (g1 * _MODE2_FP8_GROUP) // 2, 1, 64)
                    .load(params=unpack)
                    .bitcast(tla.Float8E4M3FN)
                )
                lo0 = v0.to(tla.Float32, expand0, mask=fp8_mask)
                hi0 = v0.to(tla.Float32, expand1, mask=fp8_mask)
                lo1 = v1.to(tla.Float32, expand0, mask=fp8_mask)
                hi1 = v1.to(tla.Float32, expand1, mask=fp8_mask)
                e0 = tla.mul(lo0, s0).to(tla.BFloat16, narrow0, mask=f32_mask)
                o0 = tla.mul(hi0, s0).to(tla.BFloat16, narrow1, mask=f32_mask)
                e1 = tla.mul(lo1, s1).to(tla.BFloat16, narrow0, mask=f32_mask)
                o1 = tla.mul(hi1, s1).to(tla.BFloat16, narrow1, mask=f32_mask)
                p0 = tla.bitwise_or(e0.bitcast(tla.UInt16), o0.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
                p1 = tla.bitwise_or(e1.bitcast(tla.UInt16), o1.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
                _matrix_tile(out_tile, row, g0 * _MODE2_FP8_GROUP * pitch, 1, _MODE2_FP8_GROUP).store(
                    p0, params=block_store, mask=bf16_mask
                )
                _matrix_tile(out_tile, row, g1 * _MODE2_FP8_GROUP * pitch, 1, _MODE2_FP8_GROUP).store(
                    p1, params=block_store, mask=bf16_mask
                )
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(rope_data, params=block_store, mask=rope_mask)


@tla.jit
def _vec_init_fast(bufs, rows: tla.Constexpr[int]):
    """2-instruction vector init of slot-1 running max/sum (replaces 48-iter scalar loop; leaves ub_sink intact)."""
    with tla.vector():
        ub_max = _max(bufs, rows, 1)
        ub_sum = _sum(bufs, rows, 1)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            ub_max.store(tla.full(-3.40282347e38, dtype=tla.Float32), mask=active)
            ub_sum.store(tla.full(0.0, dtype=tla.Float32), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pack_chunk_fast_no_holes(
    sync,
    bufs,
    kv,
    next_desc,
    dst,
    rope,
    next_holes,
    start,
    another,
    disable_cache: tla.Constexpr[bool],
    rope_free,
    is_sorted: tla.Constexpr[bool],
    chunk: tla.Constexpr[int],
):
    """Zero-holes Pack chunk (interleaved hot path, supports next_holes=0 or 1 so tile 14 never drops out of interleaving!)."""
    rows = _MODE2_GATHER_ROWS
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
    raw_bank = raw_a if chunk < 2 else raw_b
    raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
    pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
    packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
    row = start + chunk * rows
    lock.lock(pipe=tla.arch.VECTOR)
    pack_lock.lock(pipe=tla.arch.VECTOR)
    _pack_records_no_holes(raw, packed)
    pack_lock.unlock(pipe=tla.arch.VECTOR)
    lock.unlock(pipe=tla.arch.VECTOR)
    if tla.const_expr(chunk % 2 == 1):
        if another:
            _read32_fast(
                kv, next_desc + start + (chunk // 2) * 32, raw_bank, lock, disable_cache, next_holes, is_sorted
            )
    pack_lock.lock(pipe=tla.arch.MTE3)
    if tla.const_expr(chunk == 0):
        _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
        _wait_both_aiv(rope_free, tla.arch.MTE3)
    _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 512)
    _single_query_insert_nz(rope + row * 16, packed + 512 * 17, rows, 128, 17, 64)
    pack_lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _pack_chunk_holes(
    sync,
    bufs,
    kv,
    next_desc,
    weights,
    dst,
    rope,
    next_holes,
    start,
    another,
    disable_cache: tla.Constexpr[bool],
    rope_free,
    is_sorted: tla.Constexpr[bool],
    chunk: tla.Constexpr[int],
):
    """Holes-present Pack chunk (no dead no-holes code)."""
    rows = _MODE2_GATHER_ROWS
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
    raw_bank = raw_a if chunk < 2 else raw_b
    raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
    pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
    packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
    row = start + chunk * rows
    lock.lock(pipe=tla.arch.VECTOR)
    pack_lock.lock(pipe=tla.arch.VECTOR)
    _mode2_pack_records(raw, packed, weights + row, True, descriptor_mask=False)
    pack_lock.unlock(pipe=tla.arch.VECTOR)
    lock.unlock(pipe=tla.arch.VECTOR)
    if tla.const_expr(chunk % 2 == 1):
        if another:
            lock.lock(pipe=tla.arch.MTE2)
            _gather32_safe(raw_bank, kv.ptr, next_desc + start + (chunk // 2) * 32, disable_cache)
            lock.unlock(pipe=tla.arch.MTE2)
    pack_lock.lock(pipe=tla.arch.MTE3)
    if tla.const_expr(chunk == 0):
        _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
        _wait_both_aiv(rope_free, tla.arch.MTE3)
    _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 512)
    _single_query_insert_nz(rope + row * 16, packed + 512 * 17, rows, 128, 17, 64)
    pack_lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _pack_tile_full_vec(
    sync,
    bufs,
    kv,
    cur_desc,
    next_desc,
    weights,
    slot,
    another,
    disable_cache: tla.Constexpr[bool],
    rope_ptr,
    rope_free,
    is_sorted: tla.Constexpr[bool],
    can_prefetch: tla.Constexpr[bool] = True,
):
    rows = _MODE2_GATHER_ROWS
    cur_holes = _tile_has_holes(cur_desc, is_sorted)
    next_holes = _tile_has_holes(next_desc, is_sorted) if another else tla.Int32(0)
    if cur_holes != 0:
        _mode2_tile_weights(cur_desc, weights)
    start = tla.arch.sub_block_idx() * 64
    dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, 512), dtype=tla.UInt16)
    rope = tla.recast_ptr(rope_ptr, dtype=tla.UInt16)
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    packed0 = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
    packed1 = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
    m_rec0 = sync.m_dq_rec0
    m_rec1 = sync.m_dq_rec1
    m_out0 = sync.m_dq_out0
    m_out1 = sync.m_o16
    kv_l1_free = sync.kv_l1_free
    for half in tla.range(2):
        # Compact 2-iteration loop keeps full ub_kv1/ub_o16 double buffering while halving .text size!
        is_first = half == 0
        raw_bank = raw_a if is_first else raw_b
        row0 = start + half * 32
        row1 = row0 + 16
        if is_first:
            m_rec0.lock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.lock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.VECTOR)
        if cur_holes != 0:
            _mode2_pack_records(raw_bank, packed0, weights + row0, True, descriptor_mask=False)
        else:
            _pack_records_no_holes(raw_bank, packed0)
        m_out0.unlock(pipe=tla.arch.VECTOR)
        if is_first:
            m_rec0.unlock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.unlock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.MTE3)
        if is_first:
            _wait_both_aiv(kv_l1_free, tla.arch.MTE3)
            _wait_both_aiv(rope_free, tla.arch.MTE3)
        _single_query_insert_nz(dst + row0 * 16, packed0, rows, 128, 17, 512)
        _single_query_insert_nz(rope + row0 * 16, packed0 + 512 * 17, rows, 128, 17, 64)
        m_out0.unlock(pipe=tla.arch.MTE3)

        if is_first:
            m_rec0.lock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.lock(pipe=tla.arch.VECTOR)
        m_out1.lock(pipe=tla.arch.VECTOR)
        if cur_holes != 0:
            _mode2_pack_records(
                raw_bank + rows * _MODE2_UB_RECORD_BYTES, packed1, weights + row1, True, descriptor_mask=False
            )
        else:
            _pack_records_no_holes(raw_bank + rows * _MODE2_UB_RECORD_BYTES, packed1)
        m_out1.unlock(pipe=tla.arch.VECTOR)
        if is_first:
            m_rec0.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(can_prefetch):
                if another:
                    _read32_fast(kv, next_desc + start, raw_a, m_rec0, disable_cache, next_holes, is_sorted)
        else:
            m_rec1.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(can_prefetch):
                if another:
                    _read32_fast(kv, next_desc + start + 32, raw_b, m_rec1, disable_cache, next_holes, is_sorted)
        m_out1.lock(pipe=tla.arch.MTE3)
        _single_query_insert_nz(dst + row1 * 16, packed1, rows, 128, 17, 512)
        _single_query_insert_nz(rope + row1 * 16, packed1 + 512 * 17, rows, 128, 17, 64)
        m_out1.unlock(pipe=tla.arch.MTE3)
    _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


@tla.jit
def _pack_tile_full(
    sync,
    bufs,
    kv,
    cur_desc,
    next_desc,
    weights,
    slot,
    another,
    disable_cache: tla.Constexpr[bool],
    rope_ptr,
    rope_free,
    is_sorted: tla.Constexpr[bool],
):
    with tla.vector():
        _pack_tile_full_vec(
            sync, bufs, kv, cur_desc, next_desc, weights, slot, another, disable_cache, rope_ptr, rope_free, is_sorted
        )


# ---------------------------------------------------------------------------
# Zero-Spill 1-Row In-Vector Single-Pass Online Softmax with Batched Vector Decay
# ---------------------------------------------------------------------------
@tla.jit
def _single_pass_softmax_impl(
    scores_ptr,
    probs_ptr,
    max_read_ptr,
    sum_read_ptr,
    max_write_ptr,
    sum_write_ptr,
    decay_ptr,
    weights_ptr,
    scale,
    rows: tla.Constexpr[int],
    has_holes: tla.Constexpr[bool],
):
    scores = _matrix_tensor(scores_ptr, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs_ptr, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read_ptr, rows, 1)
    sum_read = _vector_tensor(sum_read_ptr, rows, 1)
    max_write = _vector_tensor(max_write_ptr, rows, 1)
    sum_write = _vector_tensor(sum_write_ptr, rows, 1)
    decay = _vector_tensor(decay_ptr, rows, 1)
    if tla.const_expr(has_holes):
        weights = _vector_tensor(weights_ptr, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        if tla.const_expr(has_holes):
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
        sum_out = _vector_view(sum_write, 0, 1)
        for row in tla.range(rows):
            prev_m = _vector_view(max_read, row, 1).load(params=brc)
            if tla.const_expr(has_holes):
                l0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
                l1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            else:
                l0 = tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale)
                l1 = tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale)
            row_max = tla.max(l0, l1).reduce(tla.ReductionOp.MAX, mask=full)
            max_out = max_out.store(row_max, params=stat_store)
            m_brc = tla.full(row_max, dtype=tla.Float32)
            peak = tla.max(prev_m, m_brc)
            a = tla.exp(tla.sub(l0, peak))
            b = tla.exp(tla.sub(l1, peak))
            total = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            sum_out = sum_out.store(total, params=stat_store)
            lo = a.to(tla.BFloat16, bf16_cast, mask=full)
            hi = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(lo, hi)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        previous = max_read.load()
        peak_v = tla.max(max_write.load(), previous, mask=active)
        ratio = tla.exp(tla.sub(previous, peak_v, mask=active), mask=active)
        max_write.store(peak_v, mask=active)
        decay.store(ratio, mask=active)
        sum_write.store(
            tla.add(sum_write.load(), tla.mul(sum_read.load(), ratio, mask=active), mask=active), mask=active
        )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _publish_prob_fast(
    sync,
    bufs,
    desc_ptr,
    weights_sm,
    scale,
    slot,
    last: tla.Constexpr[bool],
    is_sorted: tla.Constexpr[bool],
    m: tla.Constexpr[int],
    is_tail=0,
    has_tail_split_k: tla.Constexpr[bool] = False,
    split_only: tla.Constexpr[bool] = False,
):
    rows = m // 2
    with tla.vector():
        has_holes = _tile_has_holes(desc_ptr, is_sorted)
        peak = _max(bufs, rows, slot).ptr
        total = _sum(bufs, rows, slot).ptr
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.VECTOR)
        if has_holes != 0:
            _mode2_tile_weights(desc_ptr, weights_sm)
            _single_pass_softmax_impl(
                bufs.ub_s,
                prob.ptr,
                _max(bufs, rows, 1 - slot).ptr,
                _sum(bufs, rows, 1 - slot).ptr,
                peak,
                total,
                _dm(bufs, rows, slot).ptr,
                weights_sm,
                scale,
                rows,
                True,
            )
        else:
            _single_pass_softmax_impl(
                bufs.ub_s,
                prob.ptr,
                _max(bufs, rows, 1 - slot).ptr,
                _sum(bufs, rows, 1 - slot).ptr,
                peak,
                total,
                _dm(bufs, rows, slot).ptr,
                weights_sm,
                scale,
                rows,
                False,
            )
        # A split-only launch computes LSE once in the final reduction.
        if tla.const_expr(last and not split_only):
            if tla.const_expr(has_tail_split_k):
                if is_tail == 0:
                    _finalize_lse(total, peak, rows)
            else:
                _finalize_lse(total, peak, rows)
        _set_both_aiv(sync.s_free, tla.arch.VECTOR)
        sync.m_p.unlock(pipe=tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.MTE3)
        _wait_both_aiv(sync.p_free, tla.arch.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, tla.BFloat16, m)
        tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.arch.MTE3)
        _set_both_aiv(sync.p_ready, tla.arch.MTE3)


@tla.jit
def _pv_accum_seg_rt(previous, current, decay, segment, rows: tla.Constexpr[int]):
    """Compact 1-row FP32 accumulation writing in-place to contiguous pv_scratch (stride 128)."""
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    curr_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    with tla.vec.func(mode="simd"):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for r in tla.range(rows):
            f0 = _vector_view(decay_tile, r, 1).load(params=brc)
            c0 = _matrix_tile(curr_tile, r, 0, 1, VL).load()
            c1 = _matrix_tile(curr_tile, r, VL, 1, VL).load()
            p0 = _matrix_tile(prev_tile, r, 0, 1, VL).load()
            p1 = _matrix_tile(prev_tile, r, VL, 1, VL).load()
            _matrix_tile(curr_tile, r, 0, 1, VL).store(tla.add(c0, tla.mul(p0, f0)))
            _matrix_tile(curr_tile, r, VL, 1, VL).store(tla.add(c1, tla.mul(p1, f0)))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pv_accum_fast(previous, current, decay, segment: tla.Constexpr[int], rows: tla.Constexpr[int]):
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    curr_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    with tla.vec.func(mode="simd"):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for pair in tla.range(rows // 2):
            r0 = pair * 2
            r1 = r0 + 1
            f0 = _vector_view(decay_tile, r0, 1).load(params=brc)
            f1 = _vector_view(decay_tile, r1, 1).load(params=brc)
            c00 = _matrix_tile(curr_tile, r0, 0, 1, VL).load()
            c01 = _matrix_tile(curr_tile, r0, VL, 1, VL).load()
            p00 = _matrix_tile(prev_tile, r0, 0, 1, VL).load()
            p01 = _matrix_tile(prev_tile, r0, VL, 1, VL).load()
            c10 = _matrix_tile(curr_tile, r1, 0, 1, VL).load()
            c11 = _matrix_tile(curr_tile, r1, VL, 1, VL).load()
            p10 = _matrix_tile(prev_tile, r1, 0, 1, VL).load()
            p11 = _matrix_tile(prev_tile, r1, VL, 1, VL).load()
            m00 = tla.mul(p00, f0)
            m01 = tla.mul(p01, f0)
            m10 = tla.mul(p10, f1)
            m11 = tla.mul(p11, f1)
            _matrix_tile(prev_tile, r0, 0, 1, VL).store(tla.add(c00, m00))
            _matrix_tile(prev_tile, r0, VL, 1, VL).store(tla.add(c01, m01))
            _matrix_tile(prev_tile, r1, 0, 1, VL).store(tla.add(c10, m10))
            _matrix_tile(prev_tile, r1, VL, 1, VL).store(tla.add(c11, m11))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _accum_one_seg(sync, bufs, stats_slot, first, seg: tla.Constexpr[int], rows: tla.Constexpr[int]):
    even = seg % 2 == 0
    pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
    _wait_both_aiv(sync.o_ready, tla.arch.VECTOR)
    if not first:
        _pv_accum_fast(bufs.ub_o, pv_scratch, _dm(bufs, rows, stats_slot).ptr, seg, rows)
        if tla.const_expr(even):
            _set_both_aiv(sync.o_free, tla.arch.VECTOR)
        else:
            _set_both_aiv(sync.s_free, tla.arch.VECTOR)


# ---------------------------------------------------------------------------
# Cube stages (parameterized by m = 96 or 48)
# ---------------------------------------------------------------------------
@tla.jit
def _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m: tla.Constexpr[int]):
    tla.wait_flag(prob_free)
    tla.wait_flag(q_tmp_free1)
    _wait_both_aiv(sync.p_ready, tla.arch.MTE1)
    p = tla.make_tensor(bufs.l1_p, tla.make_layout_with_tag((m, 128), tla.BFloat16, tla.arch.zN))
    tla.copy(prob, p)
    _set_both_aiv(sync.p_free, tla.arch.MTE1)


@tla.jit
def _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m: tla.Constexpr[int]):
    with tla.cube():
        _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m)


@tla.jit
def _query_key(
    sync,
    bufs,
    query,
    first_q,
    rope_q,
    tmp_q0,
    tmp_q1,
    prob,
    slot,
    rope_slot,
    l0b_even,
    l0b_odd,
    score,
    prob_free,
    q_tmp_free1,
    rope_free,
    preload_prob,
    m: tla.Constexpr[int],
):
    with tla.cube():
        dt = tla.BFloat16
        tla.wait_flag(sync.s_fix_done)
        k0 = tla.make_tensor(bufs.l1_k + (slot * 512) * 128, tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ))
        key0 = tla.make_tensor_like(l0b_even, k0)
        tla.wait_flag(sync.ab_free0)
        _wait_both_aiv(sync.kv_stage_ready, tla.arch.MTE1)
        tla.copy(key0, k0)
        _signal_pipe(sync.ab_ready0)
        tla.mmad(score, first_q, key0, init_c=True)
        tla.set_flag(sync.ab_free0)

        for sub in static_range(6):
            offset = 128 + sub * 64
            use_slot0 = sub % 2 == 0
            b_free = sync.ab_free1 if use_slot0 else sync.ab_free0
            b_ready = sync.ab_ready1 if use_slot0 else sync.ab_ready0
            l0b_ptr = l0b_odd if use_slot0 else l0b_even
            a_free = prob_free if use_slot0 else q_tmp_free1
            a_ptr = tmp_q0 if use_slot0 else tmp_q1
            k = tla.make_tensor(
                bufs.l1_k + (slot * 512 + offset) * 128, tla.make_layout_with_tag((64, 128), dt, tla.arch.nZ)
            )
            key = tla.make_tensor_like(l0b_ptr, k)
            a = tla.make_tensor(a_ptr, tla.make_layout_with_tag((m, 64), dt, tla.arch.zN))
            tla.wait_flag(b_free)
            tla.copy(key, k)
            tla.wait_flag(a_free)
            tla.copy(a, _matrix_tile(query, 0, offset - 128, m, 64))
            _signal_pipe(b_ready)
            tla.mmad(score, a, key, init_c=False)
            tla.set_flag(b_free)
            tla.set_flag(a_free)

        kr = tla.make_tensor(bufs.l1_rope + rope_slot * 64 * 128, tla.make_layout_with_tag((64, 128), dt, tla.arch.nZ))
        keyr = tla.make_tensor_like(l0b_odd, kr)
        tla.wait_flag(sync.ab_free1)
        tla.copy(keyr, kr)
        _set_both_aiv(rope_free, tla.arch.MTE1)
        _signal_pipe(sync.ab_ready1)
        tla.mmad(score, rope_q, keyr, init_c=False)
        tla.set_flag(sync.ab_free1)
        if preload_prob:
            _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m)

        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.arch.FIX)
        dst = _matrix_tensor(bufs.ub_s, m, 128, 128, 1, tla.arch.RowMajor)
        tla.copy(dst, score, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _pv_mid_cube(
    sync,
    bufs,
    pv_slot,
    prob,
    l0b_even,
    l0b_odd,
    output,
    first,
    prob_free,
    q_tmp_free1,
    m: tla.Constexpr[int],
):
    with tla.cube():
        tla.wait_flag(sync.o_fix_done0)
        for segment in static_range(4):
            even = segment % 2 == 0
            pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            v = tla.make_tensor(
                bufs.l1_k + (pv_slot * 512 + segment * 128) * 128,
                tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.zN),
            )
            value = tla.make_tensor_like(l0b_even if even else l0b_odd, v)
            acc = tla.make_tensor(
                output + segment * m * 128, tla.make_layout_with_tag((m, 128), tla.Float32, tla.arch.L0Clayout)
            )
            tla.wait_flag(free)
            tla.copy(value, v)
            if tla.const_expr(segment == 3):
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            _signal_pipe(ready)
            tla.mmad(acc, prob, value, init_c=True)
            tla.set_flag(free)
            if tla.const_expr(segment == 3):
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
            _signal_pipe(sync.o_mm_ready0)
            params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            if first:
                tla.copy(_matrix_tensor(bufs.ub_o + segment * 128, m, 128, 512, 1, tla.arch.RowMajor), acc, params)
            else:
                if tla.const_expr(even):
                    _wait_both_aiv(sync.o_free, tla.arch.FIX)
                else:
                    _wait_both_aiv(sync.s_free, tla.arch.FIX)
                tla.copy(_matrix_tensor(pv_scratch, m, 128, 128, 1, tla.arch.RowMajor), acc, params)
            if tla.const_expr(segment == 3):
                tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(sync.o_ready, tla.arch.FIX)


@tla.jit
def _interleaved_pack_and_accum_vec(
    sync,
    bufs,
    kv,
    cur_pack_desc,
    next_pack_desc,
    weights,
    pack_slot,
    stats_slot,
    first,
    do_pack,
    another_after_pack,
    disable_cache: tla.Constexpr[bool],
    rope_ptr,
    rope_free,
    is_sorted: tla.Constexpr[bool],
    m: tla.Constexpr[int],
):
    rows = m // 2
    with tla.vector():
        if do_pack:
            cur_holes = _tile_has_holes(cur_pack_desc, is_sorted)
            next_holes = _tile_has_holes(next_pack_desc, is_sorted) if another_after_pack else tla.Int32(0)
            start = tla.arch.sub_block_idx() * 64
            dst = tla.recast_ptr(_k_slot_ptr(bufs, pack_slot, 512), dtype=tla.UInt16)
            rope = tla.recast_ptr(rope_ptr, dtype=tla.UInt16)
            if cur_holes == 0:
                _pack_chunk_fast_no_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    0,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                _pack_chunk_fast_no_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    1,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                _pack_chunk_fast_no_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    2,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                _pack_chunk_fast_no_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    3,
                )
                _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)
            else:
                _mode2_tile_weights(cur_pack_desc, weights)
                _pack_chunk_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    weights,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    0,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                _pack_chunk_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    weights,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    1,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                _pack_chunk_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    weights,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    2,
                )
                _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                _pack_chunk_holes(
                    sync,
                    bufs,
                    kv,
                    next_pack_desc,
                    weights,
                    dst,
                    rope,
                    next_holes,
                    start,
                    another_after_pack,
                    disable_cache,
                    rope_free,
                    is_sorted,
                    3,
                )
                _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)
        else:
            for seg in static_range(4):
                _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)


@tla.jit
def _epilogue_accum_and_prefetch_next_vec(
    sync,
    bufs,
    kv,
    ids,
    table,
    offsets,
    lengths,
    prefix_ids,
    resolved,
    stats_slot,
    first,
    do_prefetch_next,
    next_token,
    next_start_tile,
    next_tiles_in,
    next_lcnt_in,
    next_is_tail,
    batch,
    span,
    pages,
    disable_cache: tla.Constexpr[bool],
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
    enable_prefetch: tla.Constexpr[bool],
    m: tla.Constexpr[int],
):
    rows = m // 2
    with tla.vector():
        if tla.const_expr(enable_prefetch):
            if do_prefetch_next:
                raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
                start = tla.arch.sub_block_idx() * 64
                next_first = next_token * index_width + next_start_tile * 128
                next_tiles = next_tiles_in
                next_width = next_tiles * KV_BLOCK
                next_layout = _vector_layout(next_width, 1)
                if tla.const_expr(pre_resolved):
                    next_shift = (next_token % next_tiles) if next_is_tail == 0 else tla.Int32(0)

                    _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                    _signal_pipe(sync.phy_s2v)
                    _signal_pipe(sync.bc_v2m)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), next_layout),
                        tla.make_tensor(ids.ptr + next_first, next_layout),
                    )
                    _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                    _signal_pipe(sync.phy_m2v)
                    _signal_pipe(sync.phy_vs)
                    h_flag = _tile_has_holes(resolved + next_shift * 128, True)
                    _read32_fast(
                        kv, resolved + next_shift * 128 + start, raw_a, sync.m_dq_rec0, disable_cache, h_flag, True
                    )
                    _read32_fast(
                        kv, resolved + next_shift * 128 + start + 32, raw_b, sync.m_dq_rec1, disable_cache, h_flag, True
                    )
                    _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                    _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                else:
                    next_count = next_lcnt_in
                    next_seq, next_visible = _mode2_query_bounds(
                        next_token, offsets, lengths, batch, span, table_width, causal
                    )
                    tbl_layout = _vector_layout(table_width, 1)
                    lookup_next = tla.recast_ptr(bufs.ub_kv1, dtype=tla.Int32)
                    if tla.const_expr(table_width <= 2048):
                        ids_next = lookup_next + 2048
                        hole_flag0 = lookup_next + 4096
                        hole_flag1 = lookup_next + 4096 + VL
                    else:
                        ids_next = tla.recast_ptr(bufs.ub_o16, dtype=tla.Int32)
                        hole_flag0 = ids_next + 2048
                        hole_flag1 = ids_next + 2048 + VL

                    _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                    _signal_pipe(sync.bc_m3m2)
                    _signal_pipe(sync.bc_v2m)
                    tla.copy(
                        tla.make_tensor(lookup_next, tbl_layout),
                        tla.make_tensor(table.ptr + next_seq * table_width, tbl_layout),
                    )
                    tla.copy(
                        tla.make_tensor(ids_next, next_layout),
                        tla.make_tensor(ids.ptr + next_first, next_layout),
                    )
                    _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                    _signal_pipe(sync.phy_m2v)
                    t0_count = (
                        (next_count if next_count < 128 else tla.Int32(128)) if tla.const_expr(mask_prefix) else None
                    )
                    _mode2_resolve_records(
                        ids_next, lookup_next, resolved, None, t0_count, next_visible, pages, 128, False, hole_flag0
                    )
                    _signal_pipe(sync.phy_vs)
                    status0 = _vector_tensor(hole_flag0, VL, 1)
                    t0_ok = (status0[0] == 0) and (next_count >= 128 if tla.const_expr(mask_prefix) else True)
                    if t0_ok:
                        _read32_fast(
                            kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(0), False, True
                        )
                        _read32_fast(
                            kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(0), False, True
                        )
                    _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                    if next_width > 128:
                        rem_count = (
                            (next_count - 128 if next_count > 128 else tla.Int32(0))
                            if tla.const_expr(mask_prefix)
                            else None
                        )
                        _mode2_resolve_records(
                            ids_next + 128,
                            lookup_next,
                            resolved + 128,
                            None,
                            rem_count,
                            next_visible,
                            pages,
                            next_width - 128,
                            False,
                            hole_flag1,
                        )
                        _signal_pipe(sync.phy_vs)
                    if t0_ok:
                        if next_width > 128:
                            status1 = _vector_tensor(hole_flag1, VL, 1)
                            if status1[0] != 0:
                                _compact_resolved(resolved, tla.Int32(128), next_width)
                        _signal_pipe(sync.phy_s2v)
                    else:
                        _compact_resolved(resolved, tla.Int32(0), next_width)
                        _signal_pipe(sync.phy_s2v)
                        _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
                        _read32_fast(
                            kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False
                        )
                    _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
            else:
                for seg in static_range(4):
                    _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)
        else:
            for seg in static_range(4):
                _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)


@tla.jit
def _finish_values_fast(
    previous,
    current,
    output,
    decay,
    sums,
    scratch,
    segment,
    add_previous: tla.Constexpr[bool],
    rows: tla.Constexpr[int],
):
    """Fast 256B-wide final PV normalize+cast (1 compact copy for runtime tla.range(4))."""
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    if tla.const_expr(add_previous):
        val_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    else:
        val_tile = _matrix_tensor(current + column, rows, 128, HEAD_DIM, 1, tag)
    out_tile = _matrix_tensor(output, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    inv_tile = _vector_tensor(scratch, rows, 1)
    sdec_tile = _vector_tensor(scratch + VL, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        if segment == 0:
            inv_v = tla.div(tla.full(1.0, dtype=tla.Float32), sum_tile.load(), mask=active)
            inv_tile.store(inv_v, mask=active)
            if tla.const_expr(add_previous):
                sdec_tile.store(tla.mul(decay_tile.load(), inv_v, mask=active), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        for row in tla.range(rows):
            inv = _vector_view(inv_tile, row, 1).load(params=brc)
            v0 = _matrix_tile(val_tile, row, 0, 1, VL).load()
            v1 = _matrix_tile(val_tile, row, VL, 1, VL).load()
            if tla.const_expr(add_previous):
                sdec = _vector_view(sdec_tile, row, 1).load(params=brc)
                p0 = _matrix_tile(prev_tile, row, 0, 1, VL).load()
                p1 = _matrix_tile(prev_tile, row, VL, 1, VL).load()
                r0 = tla.add(tla.mul(v0, inv), tla.mul(p0, sdec))
                r1 = tla.add(tla.mul(v1, inv), tla.mul(p1, sdec))
            else:
                r0 = tla.mul(v0, inv)
                r1 = tla.mul(v1, inv)
            lo = r0.to(tla.BFloat16, bf16_cast, mask=full)
            hi = r1.to(tla.BFloat16, bf16_cast, mask=full)
            packed, _ = tla.deinterleave(lo, hi)
            _matrix_tile(out_tile, row, 0, 1, 128).store(packed)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pv_last_finish_96(
    sync,
    bufs,
    pv_slot,
    next_slot0,
    next_rope0,
    stats_slot,
    prob,
    l0b_even,
    l0b_odd,
    output,
    out,
    stats,
    partial_o,
    partial_stats,
    token,
    tokens,
    is_tail,
    slot,
    slots,
    prob_free,
    q_tmp_free1,
    kv,
    resolved,
    next_token,
    next_tiles_in,
    next_is_tail,
    rope_free,
    do_pack_next0,
    disable_cache: tla.Constexpr[bool],
    first: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
    can_pack_next0: tla.Constexpr[bool],
    tail_k_splits: tla.Constexpr[int],
    split_only: tla.Constexpr[bool],
    head_off=0,
    m: tla.Constexpr[int] = 96,
):
    """Zero-stall 3-slot continuous cross-token PV(tiles-1) + Pack(next,0), supporting normal, Split-H & Split-K."""
    has_tail_split_k = tail_k_splits > 1
    rows = m // 2
    with tla.cube():
        tla.wait_flag(sync.o_fix_done0)
        for segment in static_range(4):
            even = segment % 2 == 0
            pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            v = tla.make_tensor(
                bufs.l1_k + (pv_slot * 512 + segment * 128) * 128,
                tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.zN),
            )
            value = tla.make_tensor_like(l0b_even if even else l0b_odd, v)
            acc = tla.make_tensor(
                output + segment * m * 128, tla.make_layout_with_tag((m, 128), tla.Float32, tla.arch.L0Clayout)
            )
            tla.wait_flag(free)
            tla.copy(value, v)
            if tla.const_expr(segment == 3):
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            _signal_pipe(ready)
            tla.mmad(acc, prob, value, init_c=True)
            tla.set_flag(free)
            if tla.const_expr(segment == 3):
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
            _signal_pipe(sync.o_mm_ready0)
            if tla.const_expr(even):
                _wait_both_aiv(sync.o_free, tla.arch.FIX)
            else:
                _wait_both_aiv(sync.s_free, tla.arch.FIX)
            params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            if tla.const_expr(first):
                tla.copy(_matrix_tensor(bufs.ub_o + segment * 128, m, 128, 512, 1, tla.arch.RowMajor), acc, params)
            else:
                tla.copy(_matrix_tensor(pv_scratch, m, 128, 128, 1, tla.arch.RowMajor), acc, params)
            if tla.const_expr(segment == 3):
                tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(sync.o_ready, tla.arch.FIX)

    with tla.vector():
        m_o16 = sync.m_o16
        phy_m3v = sync.phy_m3v
        o_ready = sync.o_ready
        o_free = sync.o_free
        s_free = sync.s_free
        ub_o = bufs.ub_o
        ub_o16 = bufs.ub_o16
        ub_otmp = bufs.ub_otmp_full
        ub_s = bufs.ub_s
        ub_pv_stats = bufs.ub_pv_stats
        row_base = token * 96 + head_off + tla.arch.sub_block_idx() * rows
        p_row_base = slot * 96 + tla.arch.sub_block_idx() * rows
        dm_ptr = _dm(bufs, rows, stats_slot).ptr
        sum_ptr = _sum(bufs, rows, stats_slot).ptr
        max_t = _max(bufs, rows, stats_slot)
        sum_t = _sum(bufs, rows, stats_slot)
        m_rec0 = sync.m_dq_rec0
        m_rec1 = sync.m_dq_rec1
        m_out0 = sync.m_dq_out0
        kv_l1_free = sync.kv_l1_free
        kv_stage_ready = sync.kv_stage_ready
        start_n = tla.arch.sub_block_idx() * 64
        raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
        packed_kv1 = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        dst_next = tla.recast_ptr(_k_slot_ptr(bufs, next_slot0, 512), dtype=tla.UInt16)
        rope_next = tla.recast_ptr(bufs.l1_rope + next_rope0 * 64 * 128, dtype=tla.UInt16)
        packed_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
        next_has_t1 = tla.Int32(0)
        nt1 = tla.Int32(0)
        fast_pack0 = tla.Int32(0)
        if tla.const_expr(can_pack_next0):
            if do_pack_next0:
                next_tiles = next_tiles_in
                if tla.const_expr(pre_resolved):
                    nt0 = (next_token % next_tiles) if next_is_tail == 0 else tla.Int32(0)
                    nt1 = (nt0 + 1) % next_tiles
                else:
                    nt0 = tla.Int32(0)
                    nt1 = tla.Int32(1)
                next_has_t1 = tla.Int32(1) if next_tiles > 1 else tla.Int32(0)
                nt0_holes = _tile_has_holes(resolved + nt0 * 128, pre_resolved)
                nt1_holes = _tile_has_holes(resolved + nt1 * 128, pre_resolved) if next_has_t1 != 0 else tla.Int32(0)
                if nt0_holes == 0:
                    if nt1_holes == 0:
                        fast_pack0 = tla.Int32(1)
        for segment in tla.range(4):
            if tla.const_expr(can_pack_next0):
                if fast_pack0 != 0:
                    is_lo = segment < 2
                    is_odd = (segment % 2) == 1
                    raw_bank = raw_a if is_lo else raw_b
                    raw_cur = raw_bank + (segment % 2) * _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
                    row_n = start_n + segment * _MODE2_GATHER_ROWS
                    if is_lo:
                        m_rec0.lock(pipe=tla.arch.VECTOR)
                    else:
                        m_rec1.lock(pipe=tla.arch.VECTOR)
                    m_out0.lock(pipe=tla.arch.VECTOR)
                    _pack_records_no_holes(raw_cur, packed_kv1)
                    m_out0.unlock(pipe=tla.arch.VECTOR)
                    if is_lo:
                        m_rec0.unlock(pipe=tla.arch.VECTOR)
                        if is_odd:
                            if next_has_t1 != 0:
                                _read32_fast(
                                    kv,
                                    resolved + nt1 * 128 + start_n,
                                    raw_a,
                                    m_rec0,
                                    disable_cache,
                                    tla.Int32(0),
                                    pre_resolved,
                                    True,
                                )
                    else:
                        m_rec1.unlock(pipe=tla.arch.VECTOR)
                        if is_odd:
                            if next_has_t1 != 0:
                                _read32_fast(
                                    kv,
                                    resolved + nt1 * 128 + start_n + 32,
                                    raw_b,
                                    m_rec1,
                                    disable_cache,
                                    tla.Int32(0),
                                    pre_resolved,
                                    True,
                                )
                    m_out0.lock(pipe=tla.arch.MTE3)
                    if segment == 0:
                        _wait_both_aiv(kv_l1_free, tla.arch.MTE3)
                        _wait_both_aiv(rope_free, tla.arch.MTE3)
                    _single_query_insert_nz(dst_next + row_n * 16, packed_kv1, _MODE2_GATHER_ROWS, 128, 17, 512)
                    _single_query_insert_nz(
                        rope_next + row_n * 16, packed_kv1 + 512 * 17, _MODE2_GATHER_ROWS, 128, 17, 64
                    )
                    m_out0.unlock(pipe=tla.arch.MTE3)
                    if segment == 3:
                        _set_both_aiv(kv_stage_ready, tla.arch.MTE3)
                        packed_flag[0] = tla.Int32(1)
            even_seg = (segment % 2) == 0
            pv_scratch = ub_otmp if even_seg else ub_s
            _wait_both_aiv(o_ready, tla.arch.VECTOR)
            if tla.const_expr(has_tail_split_k):
                if tla.const_expr(split_only) or is_tail != 0:
                    tail_idx_s = slot // tail_k_splits
                    split_idx_s = slot % tail_k_splits
                    sb_s = tla.arch.sub_block_idx()
                    h0_s = sb_s * 2
                    h1_s = h0_s + 1
                    chunk_elems = 24 * 128
                    off0 = (((tail_idx_s * 4 + segment) * 4 + h0_s) * tail_k_splits + split_idx_s).to(
                        tla.Int64
                    ) * tla.Int64(chunk_elems)
                    off1 = (((tail_idx_s * 4 + segment) * 4 + h1_s) * tail_k_splits + split_idx_s).to(
                        tla.Int64
                    ) * tla.Int64(chunk_elems)
                    if tla.const_expr(first):
                        m_o16.lock(pipe=tla.arch.VECTOR)
                        m_o16.unlock(pipe=tla.arch.VECTOR)
                        m_o16.lock(pipe=tla.arch.MTE3)
                        tla.copy(
                            _matrix_tensor(partial_o.ptr + off0, 24, 128, 128, 1, tla.arch.RowMajor),
                            _matrix_tensor(ub_o + segment * 128, 24, 128, 512, 1, tla.arch.RowMajor),
                        )
                        tla.copy(
                            _matrix_tensor(partial_o.ptr + off1, 24, 128, 128, 1, tla.arch.RowMajor),
                            _matrix_tensor(ub_o + 24 * 512 + segment * 128, 24, 128, 512, 1, tla.arch.RowMajor),
                        )
                        if segment == 3:
                            ld = _vector_layout(rows, 1)
                            tla.copy(tla.make_tensor(partial_stats.ptr + p_row_base, ld), max_t)
                            tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + p_row_base, ld), sum_t)
                            _signal_pipe(phy_m3v)
                        if even_seg:
                            _set_both_aiv(o_free, tla.arch.MTE3)
                        else:
                            _set_both_aiv(s_free, tla.arch.MTE3)
                        m_o16.unlock(pipe=tla.arch.MTE3)
                    else:
                        if even_seg:
                            m_o16.lock(pipe=tla.arch.VECTOR)
                        else:
                            m_out0.lock(pipe=tla.arch.VECTOR)
                        _pv_accum_seg_rt(ub_o, pv_scratch, dm_ptr, segment, rows)
                        if even_seg:
                            m_o16.unlock(pipe=tla.arch.VECTOR)
                            m_o16.lock(pipe=tla.arch.MTE3)
                        else:
                            m_out0.unlock(pipe=tla.arch.VECTOR)
                            m_out0.lock(pipe=tla.arch.MTE3)
                        tla.copy(
                            _vector_tensor(partial_o.ptr + off0, chunk_elems, 1),
                            _vector_tensor(pv_scratch, chunk_elems, 1),
                        )
                        tla.copy(
                            _vector_tensor(partial_o.ptr + off1, chunk_elems, 1),
                            _vector_tensor(pv_scratch + chunk_elems, chunk_elems, 1),
                        )
                        if segment == 3:
                            ld = _vector_layout(rows, 1)
                            tla.copy(tla.make_tensor(partial_stats.ptr + p_row_base, ld), max_t)
                            tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + p_row_base, ld), sum_t)
                            _signal_pipe(phy_m3v)
                        if even_seg:
                            _set_both_aiv(o_free, tla.arch.MTE3)
                            m_o16.unlock(pipe=tla.arch.MTE3)
                        else:
                            _set_both_aiv(s_free, tla.arch.MTE3)
                            m_out0.unlock(pipe=tla.arch.MTE3)
                else:
                    m_o16.lock(pipe=tla.arch.VECTOR)
                    if tla.const_expr(first):
                        _finish_values_fast(ub_o, ub_o, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, False, rows)
                    else:
                        _finish_values_fast(ub_o, pv_scratch, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, True, rows)
                    m_o16.unlock(pipe=tla.arch.VECTOR)
                    m_o16.lock(pipe=tla.arch.MTE3)
                    gm = _matrix_tensor(
                        out.ptr + row_base.to(tla.Int64) * tla.Int64(512) + segment * 128,
                        rows,
                        128,
                        512,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(gm, _matrix_tensor(ub_o16, rows, 128, 128, 1, tla.arch.RowMajor))
                    if segment == 3:
                        ld = _vector_layout(rows, 1)
                        tla.copy(tla.make_tensor(stats.ptr + row_base, ld), max_t)
                        _signal_pipe(phy_m3v)
                    m_o16.unlock(pipe=tla.arch.MTE3)
                    if even_seg:
                        _set_both_aiv(o_free, tla.arch.VECTOR)
                    else:
                        _set_both_aiv(s_free, tla.arch.VECTOR)
            else:
                m_o16.lock(pipe=tla.arch.VECTOR)
                if tla.const_expr(first):
                    _finish_values_fast(ub_o, ub_o, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, False, rows)
                else:
                    _finish_values_fast(ub_o, pv_scratch, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, True, rows)
                m_o16.unlock(pipe=tla.arch.VECTOR)
                m_o16.lock(pipe=tla.arch.MTE3)
                gm = _matrix_tensor(
                    out.ptr + row_base.to(tla.Int64) * tla.Int64(512) + segment * 128,
                    rows,
                    128,
                    512,
                    1,
                    tla.arch.RowMajor,
                )
                tla.copy(gm, _matrix_tensor(ub_o16, rows, 128, 128, 1, tla.arch.RowMajor))
                if segment == 3:
                    ld = _vector_layout(rows, 1)
                    tla.copy(tla.make_tensor(stats.ptr + row_base, ld), max_t)
                    _signal_pipe(phy_m3v)
                m_o16.unlock(pipe=tla.arch.MTE3)
                if even_seg:
                    _set_both_aiv(o_free, tla.arch.VECTOR)
                else:
                    _set_both_aiv(s_free, tla.arch.VECTOR)
        if tla.const_expr(can_pack_next0):
            if do_pack_next0:
                if fast_pack0 == 0:
                    packed_flag[0] = tla.Int32(0)


@tla.jit
def _run_token_heads(
    sync,
    bufs,
    q_l1_ptr,
    first_q_ptr,
    rope_q_ptr,
    tmp_q_ptr,
    l0b_even,
    l0b_odd,
    score_ptr,
    output_ptr,
    q,
    kv,
    ids,
    table,
    offsets,
    lengths,
    prefix_ids,
    resolved,
    weights,
    out,
    stats,
    partial_o,
    partial_stats,
    scale,
    token,
    tokens,
    batch,
    span,
    pages,
    start_tile,
    tiles_in,
    local_count_in,
    is_tail,
    slot,
    slots,
    rope_free,
    prob_free,
    q_tmp_free1,
    base_slot,
    base_rope,
    prev_prefetched,
    can_prefetch_next,
    next_token,
    next_start_tile,
    next_tiles_in,
    next_lcnt_in,
    next_is_tail,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
    disable_cache: tla.Constexpr[bool],
    tail_k_splits: tla.Constexpr[int],
    split_only: tla.Constexpr[bool],
    staged: tla.Constexpr[bool] = False,
    head_off=0,
    next_head_off=0,
    m: tla.Constexpr[int] = 96,
    bucket_inplace: tla.Constexpr[bool] = False,
):
    has_tail_split_k = tail_k_splits > 1
    dt = tla.BFloat16
    rows = m // 2
    next_base_slot = base_slot
    next_base_rope = base_rope
    did_prefetch = tla.Int32(0)
    tiles = tiles_in
    if tiles == 0:
        if tla.const_expr(has_tail_split_k):
            if is_tail != 0:
                _store_empty_partial(sync, bufs, partial_o, partial_stats, slot, slots, tail_k_splits)
            else:
                store_empty(sync, bufs, out, stats, token, m, 0, 96, head_off)
        else:
            store_empty(sync, bufs, out, stats, token, m, 0, 96, head_off)
    else:
        if tla.const_expr(pre_resolved):
            seq = tla.Int32(0)
            visible = tla.Int32(0)
            if tla.const_expr(has_tail_split_k):
                tile_shift = (token % tiles) if is_tail == 0 else tla.Int32(0)
            else:
                tile_shift = token % tiles
        else:
            seq, visible = _mode2_query_bounds(token, offsets, lengths, batch, span, table_width, causal)
            tile_shift = tla.Int32(0)

        q_l1 = tla.make_tensor(q_l1_ptr, tla.make_layout_with_tag((m, 384), dt, tla.arch.zN))
        first_layout = tla.make_layout_with_tag((m, 128), dt, tla.arch.zN)
        second_layout = tla.make_layout_with_tag((m, 64), dt, tla.arch.zN)
        first_q = tla.make_tensor(first_q_ptr, first_layout)
        rope_q = tla.make_tensor(rope_q_ptr, second_layout)
        tmp_q0 = tmp_q_ptr
        tmp_q1 = tmp_q_ptr + m * 64
        prob = tla.make_tensor(tmp_q_ptr, first_layout)
        score = tla.make_tensor(score_ptr, tla.make_layout_with_tag((m, 128), tla.Float32, tla.arch.L0Clayout))
        staging = q_l1.ptr
        a_stage = tla.make_tensor(staging, first_layout)
        b_stage = tla.make_tensor(staging + m * 128, second_layout)

        if not prev_prefetched:
            gm_query = _matrix_tensor(
                q.ptr + (token.to(tla.Int64) * tla.Int64(96) + head_off.to(tla.Int64)) * tla.Int64(576),
                m,
                576,
                576,
                1,
                tla.arch.RowMajor,
            )
            with tla.cube():
                tla.wait_flag(sync.q_l0a_free)
                tla.wait_flag(prob_free)
                tla.wait_flag(q_tmp_free1)
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
                tla.copy(a_stage, _matrix_tile(gm_query, 0, 0, m, 128))
                tla.copy(b_stage, _matrix_tile(gm_query, 0, 512, m, 64))
                _signal_pipe(sync.q_l1_ready)
                tla.copy(first_q, a_stage)
                tla.copy(rope_q, b_stage)
                _signal_pipe(sync.q_l0a_free)
                tla.copy(q_l1, _matrix_tile(gm_query, 0, 128, m, 384))
                _signal_pipe(sync.q_l1_ready)

            if tla.const_expr(staged or bucket_inplace):
                with tla.vector():
                    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
                    start = tla.arch.sub_block_idx() * 64
                    _signal_pipe(sync.bc_v2m)
                    h_b0 = _tile_has_holes(resolved, False) if tla.const_expr(bucket_inplace) else tla.Int32(1)
                    _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, h_b0, False)
                    _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, h_b0, False)
            else:
                lookup = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
                _resolve_and_prefetch_tile0(
                    sync,
                    bufs,
                    kv,
                    ids,
                    table,
                    lookup,
                    resolved,
                    seq,
                    token * index_width + start_tile * 128,
                    local_count_in if mask_prefix else None,
                    tiles,
                    visible,
                    pages,
                    tile_shift,
                    disable_cache,
                    table_width,
                    mask_prefix,
                    pre_resolved,
                )

        _vec_init_fast(bufs, rows)

        enable_prefetch = (not staged) and (not bucket_inplace) and (pre_resolved or (table_width <= 4096))
        do_pref_i = tla.Int32(0)
        if can_prefetch_next:
            if tiles >= 2:
                do_pref_i = tla.Int32(1)
        do_prefetch_next = do_pref_i != 0
        if tla.const_expr(enable_prefetch):
            if do_prefetch_next:
                did_prefetch = tla.Int32(1)
        t0 = tile_shift if tla.const_expr(pre_resolved) else tla.Int32(0)
        is_single_tile = (tiles == 1) if tla.const_expr(mask_prefix or has_tail_split_k) else False
        if is_single_tile:
            with tla.vector():
                need_t0 = True
                if prev_prefetched:
                    sink_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
                    if sink_flag[0] != 0:
                        need_t0 = False
                if need_t0:
                    _pack_tile_full_vec(
                        sync,
                        bufs,
                        kv,
                        resolved + t0 * 128,
                        resolved + t0 * 128,
                        weights,
                        base_slot,
                        False,
                        disable_cache,
                        bufs.l1_rope + base_rope * 64 * 128,
                        rope_free,
                        pre_resolved,
                        False,
                    )
            _query_key(
                sync,
                bufs,
                q_l1,
                first_q,
                rope_q,
                tmp_q0,
                tmp_q1,
                prob,
                base_slot,
                base_rope,
                l0b_even,
                l0b_odd,
                score,
                prob_free,
                q_tmp_free1,
                rope_free,
                False,
                m,
            )
            _publish_prob_fast(
                sync,
                bufs,
                resolved + t0 * 128,
                weights + 128,
                scale,
                0,
                True,
                pre_resolved,
                m,
                is_tail,
                has_tail_split_k,
                split_only,
            )
            _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m)
            _pv_last_finish_96(
                sync,
                bufs,
                base_slot,
                (base_slot + 1) % 3,
                (base_rope + 1) % 2,
                0,
                prob,
                l0b_even,
                l0b_odd,
                output_ptr,
                out,
                stats,
                partial_o,
                partial_stats,
                token,
                tokens,
                is_tail,
                slot,
                slots,
                prob_free,
                q_tmp_free1,
                kv,
                resolved,
                next_token,
                next_tiles_in,
                next_is_tail,
                rope_free,
                False,
                disable_cache,
                True,
                pre_resolved,
                False,
                tail_k_splits,
                split_only,
                head_off,
                m,
            )
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
        else:
            p_end = tla.Int32(3) if tiles > 2 else tla.Int32(2)
            for pstep in tla.range(p_end):
                pt = (tile_shift + pstep) % tiles if tla.const_expr(pre_resolved) else pstep
                pnt = (tile_shift + pstep + 1) % tiles if tla.const_expr(pre_resolved) else (pstep + 1)
                with tla.vector():
                    need_p = True
                    if pstep == 0:
                        if prev_prefetched:
                            sink_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
                            if sink_flag[0] != 0:
                                need_p = False
                    if need_p:
                        _pack_tile_full_vec(
                            sync,
                            bufs,
                            kv,
                            resolved + pt * 128,
                            resolved + pnt * 128,
                            weights,
                            (base_slot + pstep) % 3,
                            (pstep + 1) < tiles,
                            disable_cache,
                            bufs.l1_rope + ((base_rope + pstep) % 2) * 64 * 128,
                            rope_free,
                            pre_resolved,
                        )
                if pstep < 2:
                    _query_key(
                        sync,
                        bufs,
                        q_l1,
                        first_q,
                        rope_q,
                        tmp_q0,
                        tmp_q1,
                        prob,
                        (base_slot + pstep) % 3,
                        (base_rope + pstep) % 2,
                        l0b_even,
                        l0b_odd,
                        score,
                        prob_free,
                        q_tmp_free1,
                        rope_free,
                        pstep == 1,
                        m,
                    )
                if pstep == 1:
                    _publish_prob_fast(sync, bufs, resolved + t0 * 128, weights + 128, scale, 0, False, pre_resolved, m)

            for step in tla.range(2, tiles):
                t_prev = (tile_shift + step - 1) % tiles if tla.const_expr(pre_resolved) else (step - 1)
                t_next = (tile_shift + step + 1) % tiles if tla.const_expr(pre_resolved) else (step + 1)
                t_next2 = (tile_shift + step + 2) % tiles if tla.const_expr(pre_resolved) else (step + 2)

                _pv_mid_cube(
                    sync,
                    bufs,
                    (base_slot + step - 2) % 3,
                    prob,
                    l0b_even,
                    l0b_odd,
                    output_ptr,
                    step == 2,
                    prob_free,
                    q_tmp_free1,
                    m,
                )
                _query_key(
                    sync,
                    bufs,
                    q_l1,
                    first_q,
                    rope_q,
                    tmp_q0,
                    tmp_q1,
                    prob,
                    (base_slot + step) % 3,
                    (base_rope + step) % 2,
                    l0b_even,
                    l0b_odd,
                    score,
                    prob_free,
                    q_tmp_free1,
                    rope_free,
                    True,
                    m,
                )
                _publish_prob_fast(
                    sync, bufs, resolved + t_prev * 128, weights + 128, scale, (step - 1) % 2, False, pre_resolved, m
                )
                _interleaved_pack_and_accum_vec(
                    sync,
                    bufs,
                    kv,
                    resolved + t_next * 128,
                    resolved + t_next2 * 128,
                    weights,
                    (base_slot + step + 1) % 3,
                    (step - 2) % 2,
                    step == 2,
                    step + 1 < tiles,
                    step + 2 < tiles,
                    disable_cache,
                    bufs.l1_rope + ((base_rope + step + 1) % 2) * 64 * 128,
                    rope_free,
                    pre_resolved,
                    m,
                )

            t_last = (tile_shift + tiles - 1) % tiles if tla.const_expr(pre_resolved) else (tiles - 1)
            if tla.const_expr(enable_prefetch):
                if do_prefetch_next:
                    next_gm_query = _matrix_tensor(
                        q.ptr
                        + (next_token.to(tla.Int64) * tla.Int64(96) + next_head_off.to(tla.Int64)) * tla.Int64(576),
                        m,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    with tla.cube():
                        _signal_pipe(sync.q_l0a_free)
                        tla.copy(a_stage, _matrix_tile(next_gm_query, 0, 0, m, 128))
                        tla.copy(b_stage, _matrix_tile(next_gm_query, 0, 512, m, 64))
                        _signal_pipe(sync.q_l1_ready)

            _pv_mid_cube(
                sync,
                bufs,
                (base_slot + tiles - 2) % 3,
                prob,
                l0b_even,
                l0b_odd,
                output_ptr,
                tiles == 2,
                prob_free,
                q_tmp_free1,
                m,
            )
            _publish_prob_fast(
                sync,
                bufs,
                resolved + t_last * 128,
                weights + 128,
                scale,
                (tiles - 1) % 2,
                True,
                pre_resolved,
                m,
                is_tail,
                has_tail_split_k,
                split_only,
            )
            _epilogue_accum_and_prefetch_next_vec(
                sync,
                bufs,
                kv,
                ids,
                table,
                offsets,
                lengths,
                prefix_ids,
                resolved,
                (tiles - 2) % 2,
                tiles == 2,
                do_prefetch_next,
                next_token,
                next_start_tile,
                next_tiles_in,
                next_lcnt_in,
                next_is_tail,
                batch,
                span,
                pages,
                disable_cache,
                table_width,
                index_width,
                mask_prefix,
                causal,
                pre_resolved,
                enable_prefetch,
                m,
            )

            _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m)
            if tla.const_expr(enable_prefetch):
                if do_prefetch_next:
                    next_gm_query2 = _matrix_tensor(
                        q.ptr
                        + (next_token.to(tla.Int64) * tla.Int64(96) + next_head_off.to(tla.Int64)) * tla.Int64(576),
                        m,
                        576,
                        576,
                        1,
                        tla.arch.RowMajor,
                    )
                    with tla.cube():
                        tla.copy(first_q, a_stage)
                        tla.copy(rope_q, b_stage)
                        _signal_pipe(sync.q_l0a_free)
                        tla.copy(q_l1, _matrix_tile(next_gm_query2, 0, 128, m, 384))
                        _signal_pipe(sync.q_l1_ready)

            _pv_last_finish_96(
                sync,
                bufs,
                (base_slot + tiles - 1) % 3,
                (base_slot + tiles) % 3,
                (base_rope + tiles) % 2,
                (tiles - 1) % 2,
                prob,
                l0b_even,
                l0b_odd,
                output_ptr,
                out,
                stats,
                partial_o,
                partial_stats,
                token,
                tokens,
                is_tail,
                slot,
                slots,
                prob_free,
                q_tmp_free1,
                kv,
                resolved,
                next_token,
                next_tiles_in,
                next_is_tail,
                rope_free,
                do_prefetch_next,
                disable_cache,
                False,
                pre_resolved,
                enable_prefetch,
                tail_k_splits,
                split_only,
                head_off,
                m,
            )
            if tla.const_expr(enable_prefetch):
                if not do_prefetch_next:
                    with tla.cube():
                        tla.set_flag(sync.q_l0a_free)
            else:
                with tla.cube():
                    tla.set_flag(sync.q_l0a_free)
        next_base_slot = (base_slot + tiles) % 3
        next_base_rope = (base_rope + tiles) % 2
    return next_base_slot, next_base_rope, did_prefetch


@tla.jit
def _full_tok_info(
    prefix_ids,
    token,
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
):
    cnt = _prefix_length(prefix_ids, token, index_width) if tla.const_expr(mask_prefix) else tla.Int32(index_width)
    res_t = tla.Int32(0)
    if cnt > 0:
        if tla.const_expr(pre_resolved):
            res_t = tla.Int32(index_width // 128)
        else:
            t = (cnt + 127) // 128
            res_t = t if t > 0 else tla.Int32(1)
    return res_t, cnt


@tla.jit
def _fused_splitk_reduce_vec(
    sync,
    bufs,
    all_aiv_done,
    partial_o,
    partial_stats,
    out,
    stats,
    tokens,
    full_tokens,
    rem,
    slots,
    tail_k_splits: tla.Constexpr[int],
):
    """Fuse Split-K reduction across the launched Vector sub-blocks using an FFTS mode=0 barrier."""
    with tla.vector():
        m_o16 = sync.m_o16
        m_out0 = sync.m_dq_out0
        m_rec0 = sync.m_dq_rec0
        m_rec1 = sync.m_dq_rec1
        phy_s2v = sync.phy_s2v
        phy_m3v = sync.phy_m3v
        bc_v2m = sync.bc_v2m
        tla.cross_core_set_flag(all_aiv_done, tla.arch.MTE3)
        tla.cross_core_wait_flag(all_aiv_done, tla.arch.SCALAR)
        m_o16.lock(pipe=tla.arch.VECTOR)
        m_o16.unlock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.VECTOR)
        m_out0.unlock(pipe=tla.arch.VECTOR)
        _signal_pipe(phy_s2v)
        _signal_pipe(bc_v2m)

        chunk_elems = 24 * 128
        f = tla.Float32
        tag = tla.arch.RowMajor
        o_all = bufs.ub_o
        out_ub = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.BFloat16)
        m_ub = bufs.ub_otmp_full + chunk_elems // 2
        l_ub = m_ub + tail_k_splits * VL
        w_ub = l_ub + tail_k_splits * VL
        final_lse_ub = w_ub + tail_k_splits * VL

        out_t = _matrix_tensor(out_ub, 24, 128, 128, 1, tag)
        m_mat = _matrix_tensor(m_ub, tail_k_splits, VL, VL, 1, tag)
        l_mat = _matrix_tensor(l_ub, tail_k_splits, VL, VL, 1, tag)
        w_mat = _matrix_tensor(w_ub, tail_k_splits, VL, VL, 1, tag)
        final_lse_t = _vector_tensor(final_lse_ub, VL, 1)
        o_all_vec = _vector_tensor(o_all, tail_k_splits * chunk_elems, 1)
        o_all_mat = _matrix_tensor(o_all, tail_k_splits * 24, 128, 128, 1, tag)

        aiv_idx = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        aiv_num = tla.arch.block_num() * 2
        total_tasks = rem * 16
        for task in tla.range(aiv_idx, total_tasks, aiv_num):
            tail_idx = task // 16
            rem16 = task % 16
            h_chunk = rem16 // 4
            d_chunk = rem16 % 4
            h_off = h_chunk * 24
            d_off = d_chunk * 128
            token = full_tokens + tail_idx
            slot_base = tail_idx * tail_k_splits
            po_base = (((tail_idx * 4 + d_chunk) * 4 + h_chunk) * tail_k_splits).to(tla.Int64) * tla.Int64(chunk_elems)

            m_rec0.lock(pipe=tla.arch.MTE2)
            tla.copy(
                _matrix_tensor(m_ub, tail_k_splits, 24, VL, 1, tag),
                _matrix_tensor(partial_stats.ptr + slot_base * 96 + h_off, tail_k_splits, 24, 96, 1, tag),
            )
            tla.copy(
                _matrix_tensor(l_ub, tail_k_splits, 24, VL, 1, tag),
                _matrix_tensor(partial_stats.ptr + (slots + slot_base) * 96 + h_off, tail_k_splits, 24, 96, 1, tag),
            )
            m_rec0.unlock(pipe=tla.arch.MTE2)

            m_rec1.lock(pipe=tla.arch.MTE2)
            tla.copy(o_all_vec, _vector_tensor(partial_o.ptr + po_base, tail_k_splits * chunk_elems, 1))
            m_rec1.unlock(pipe=tla.arch.MTE2)

            m_rec0.lock(pipe=tla.arch.VECTOR)
            m_o16.lock(pipe=tla.arch.VECTOR)
            with tla.vec.func(mode="simd"):
                active, _ = tla.update_mask(24, dtype=f)
                neg_inf = tla.full(-2.0e38, dtype=f)
                zero_v = tla.full(0.0, dtype=f)
                one_v = tla.full(1.0, dtype=f)
                m_peak = neg_inf
                for s0 in tla.range(tail_k_splits):
                    ms0 = _matrix_tile(m_mat, s0, 0, 1, VL).load()
                    ls0 = _matrix_tile(l_mat, s0, 0, 1, VL).load()
                    ne0 = tla.cmp(ls0, 0.0, mode="gt", mask=active)
                    m_peak = tla.max(m_peak, tla.where(ne0, ms0, neg_inf), mask=active)
                l_tot = zero_v
                for s1 in tla.range(tail_k_splits):
                    ms1 = _matrix_tile(m_mat, s1, 0, 1, VL).load()
                    ls1 = _matrix_tile(l_mat, s1, 0, 1, VL).load()
                    ne1 = tla.cmp(ls1, 0.0, mode="gt", mask=active)
                    ws1 = tla.where(ne1, tla.exp(tla.sub(ms1, m_peak, mask=active), mask=active), zero_v)
                    _matrix_tile(w_mat, s1, 0, 1, VL).store(ws1, mask=active)
                    l_tot = tla.add(l_tot, tla.mul(ws1, ls1, mask=active), mask=active)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                ne_all = tla.cmp(l_tot, 0.0, mode="gt", mask=active)
                l_safe = tla.where(ne_all, l_tot, one_v)
                inv_l = tla.where(ne_all, tla.div(one_v, l_safe, mask=active), zero_v)
                for s2 in tla.range(tail_k_splits):
                    wt = _matrix_tile(w_mat, s2, 0, 1, VL)
                    wt.store(tla.mul(wt.load(), inv_l, mask=active), mask=active)
                # Empty splits carry zero weight. Apply the +inf sentinel only after merging.
                lse = tla.add(m_peak, tla.log(l_safe, mask=active), mask=active)
                final_lse_t.store(tla.where(ne_all, lse, tla.full(float("inf"), dtype=f)), mask=active)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            m_rec0.unlock(pipe=tla.arch.VECTOR)

            m_rec1.lock(pipe=tla.arch.VECTOR)
            with tla.vec.func(mode="simd"):
                full = tla.create_mask(pattern=tla.mask.ALL, dtype=f)
                brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                bf16_cast = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=tla.params.SatMode.SAT,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                zv = tla.full(0.0, dtype=f)
                for r1 in tla.range(24):
                    p0 = zv
                    p1 = zv
                    for s3 in tla.range(tail_k_splits):
                        a = _matrix_tile(w_mat, s3, r1, 1, 1).load(params=brc)
                        v0 = _matrix_tile(o_all_mat, s3 * 24 + r1, 0, 1, VL).load()
                        v1 = _matrix_tile(o_all_mat, s3 * 24 + r1, VL, 1, VL).load()
                        p0 = tla.add(p0, tla.mul(v0, a))
                        p1 = tla.add(p1, tla.mul(v1, a))
                    lo = p0.to(tla.BFloat16, bf16_cast, mask=full)
                    hi = p1.to(tla.BFloat16, bf16_cast, mask=full)
                    packed, _ = tla.deinterleave(lo, hi)
                    _matrix_tile(out_t, r1, 0, 1, 128).store(packed)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            m_rec1.unlock(pipe=tla.arch.VECTOR)
            m_o16.unlock(pipe=tla.arch.VECTOR)

            m_o16.lock(pipe=tla.arch.MTE3)
            gm_out = _matrix_tensor(
                out.ptr + (token.to(tla.Int64) * tla.Int64(96) + h_off.to(tla.Int64)) * tla.Int64(512) + d_off,
                24,
                128,
                512,
                1,
                tag,
            )
            tla.copy(gm_out, out_t)
            if d_chunk == 0:
                ld = _vector_layout(24, 1)
                tla.copy(tla.make_tensor(stats.ptr + token * 96 + h_off, ld), tla.make_tensor(final_lse_ub, ld))
                _signal_pipe(phy_m3v)
            m_o16.unlock(pipe=tla.arch.MTE3)


@tla.kernel
def kimi_attention_kernel_96(
    q: tla.Tensor,
    kv: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    offsets: tla.Tensor,
    lengths: tla.Tensor,
    prefix_ids: tla.Tensor,
    out: tla.Tensor,
    stats: tla.Tensor,
    partial_o: tla.Tensor,
    partial_stats: tla.Tensor,
    records: tla.Tensor,
    scale: tla.Float32,
    tokens: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    mask_prefix: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool],
    tail_k_splits: tla.Constexpr[int],
    group_size: tla.Constexpr[int],
    disable_cache: tla.Constexpr[bool],
    staged: tla.Constexpr[bool] = False,
    h_splits: tla.Constexpr[int] = 1,
    bucket_inplace: tla.Constexpr[bool] = False,
    split_only: tla.Constexpr[bool] = False,
):
    has_tail_split_k = tail_k_splits > 1
    h_tile = 96 // h_splits
    bufs = _allocate_buffers()
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    init_sync(sync, staged)
    dt = tla.BFloat16
    q_l1_ptr = tla.allocate(h_tile * 384, dt, tla.AddressSpace.l1, 512)
    first_q_ptr = tla.allocate(h_tile * 128, dt, tla.AddressSpace.l0a, 512)
    rope_q_ptr = tla.allocate(h_tile * 64, dt, tla.AddressSpace.l0a, 512)
    tmp_q_ptr = tla.allocate(h_tile * 128, dt, tla.AddressSpace.l0a, 512)
    rope_free = tla.cross_flag("kimi_rope_free", mode=4)
    l0b_even = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    l0b_odd = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    score_ptr = tla.allocate(h_tile * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    output_ptr = tla.allocate(h_tile * 512, tla.Float32, tla.AddressSpace.l0c, 1024)
    resolved = tla.allocate(index_width, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    prob_free = tla.flag("whole_prob_free", tla.arch.CUBE, tla.arch.MTE1, id=6)
    q_tmp_free1 = tla.flag("q_tmp_free1", tla.arch.CUBE, tla.arch.MTE1, id=7)
    if tla.const_expr(has_tail_split_k):
        all_aiv_done = tla.cross_flag("splitk_all_done", mode=0)
    if tla.const_expr(staged):
        ready = tla.cross_flag("kimi96_staged_ready", mode=4)
        go = tla.cross_flag("kimi96_staged_go", mode=4)
        read_done = tla.cross_flag("kimi96_staged_read_done", mode=4)
        free = tla.cross_flag("kimi96_staged_free", mode=4)
    with tla.cube():
        tla.set_flag(prob_free)
        tla.set_flag(q_tmp_free1)
        _set_both_aiv(sync.p_free, tla.arch.MTE1)
        for _ in static_range(2):
            _set_both_aiv(rope_free, tla.arch.MTE1)
        for _ in static_range(3):
            _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)

    blk = tla.arch.block_idx()
    bnum = tla.arch.block_num()
    zero = tla.Int32(0)

    if tla.const_expr(has_tail_split_k):
        # Match the host's device-specific group even when a tail-only
        # launch has fewer blocks. Specialize the modulus at JIT time.
        rem = tokens % group_size
        full_tokens = tokens - rem
        slots = rem * tail_k_splits
        n_full = ((full_tokens - blk + bnum - 1) // bnum) if blk < full_tokens else zero
        has_my_tail = blk < slots
        n_iters = n_full + (tla.Int32(1) if has_my_tail else zero)
        tail_tok = full_tokens + (blk // tail_k_splits)
        tail_split = blk % tail_k_splits
        tail_start = zero
        tail_tiles = zero
        tail_lcnt = zero
        tail_full_cnt = zero
        if has_my_tail:
            t_tot_tiles, t_cnt = _full_tok_info(prefix_ids, tail_tok, index_width, mask_prefix, pre_resolved)
            tail_full_cnt = t_cnt
            if t_tot_tiles > 0:
                bt = t_tot_tiles // tail_k_splits
                et = t_tot_tiles % tail_k_splits
                tail_tiles = bt + (tla.Int32(1) if tail_split < et else zero)
                tail_start = tail_split * bt + (tail_split if tail_split < et else et)
                rc = t_cnt - tail_start * 128
                mx = tail_tiles * 128
                tail_lcnt = (rc if rc < mx else mx) if rc > 0 else zero
    else:
        rem = zero
        full_tokens = tokens
        slots = zero
        total_tasks = tokens * h_splits
        n_full = ((total_tasks - blk + bnum - 1) // bnum) if blk < total_tasks else zero
        n_iters = n_full
        tail_tok = zero
        tail_start = zero
        tail_tiles = zero
        tail_lcnt = zero
        tail_full_cnt = zero

    base_slot = zero
    base_rope = zero
    prev_pref = zero
    for it in tla.range(n_iters):
        cur_tok = zero
        cur_hoff = zero
        cur_start = zero
        cur_tiles = zero
        cur_lcnt = zero
        if tla.const_expr(has_tail_split_k):
            cur_is_tail = tla.Int32(1) if it == n_full else zero
            if cur_is_tail != 0:
                cur_tok = tail_tok
                cur_start = tail_start
                cur_tiles = tail_tiles
                cur_lcnt = tail_lcnt
            else:
                cur_tok = blk + it * bnum
                cur_tiles, cur_lcnt = _full_tok_info(prefix_ids, cur_tok, index_width, mask_prefix, pre_resolved)
        else:
            cur_is_tail = zero
            task_id = blk + it * bnum
            cur_tok = task_id // h_splits if tla.const_expr(h_splits > 1) else task_id
            cur_hoff = (task_id - cur_tok * h_splits) * h_tile if tla.const_expr(h_splits > 1) else zero
            cur_tiles, cur_lcnt = _full_tok_info(prefix_ids, cur_tok, index_width, mask_prefix, pre_resolved)

        next_it = it + 1
        next_is_tail = zero
        next_tok = zero
        next_hoff = zero
        next_start = zero
        next_tiles = zero
        next_lcnt = zero
        can_pref_i = zero
        if next_it < n_iters:
            if tla.const_expr(has_tail_split_k):
                if next_it == n_full:
                    next_is_tail = tla.Int32(1)
                    next_tok = tail_tok
                    next_start = tail_start
                    next_tiles = tail_tiles
                    next_lcnt = tail_lcnt
                else:
                    next_tok = blk + next_it * bnum
                    next_tiles, next_lcnt = _full_tok_info(prefix_ids, next_tok, index_width, mask_prefix, pre_resolved)
            else:
                next_task = blk + next_it * bnum
                next_tok = next_task // h_splits if tla.const_expr(h_splits > 1) else next_task
                next_hoff = (next_task - next_tok * h_splits) * h_tile if tla.const_expr(h_splits > 1) else zero
                next_tiles, next_lcnt = _full_tok_info(prefix_ids, next_tok, index_width, mask_prefix, pre_resolved)
            if next_tiles > 0:
                can_pref_i = tla.Int32(1)

        if tla.const_expr(bucket_inplace):
            bi_cnt = tail_full_cnt if (tla.const_expr(has_tail_split_k) and cur_is_tail != 0) else cur_lcnt
            if bi_cnt > 0:
                _resolve_bucket_inplace(
                    sync,
                    bufs,
                    ids,
                    table,
                    offsets,
                    lengths,
                    resolved,
                    cur_tok,
                    bi_cnt,
                    batch,
                    span,
                    pages,
                    tokens,
                    table_width,
                    causal,
                )
        if tla.const_expr(staged):
            if cur_lcnt > 0:
                prepare_query(
                    sync,
                    bufs,
                    ready,
                    go,
                    kv,
                    ids,
                    table,
                    offsets,
                    lengths,
                    records,
                    resolved,
                    cur_tok,
                    cur_lcnt,
                    batch,
                    span,
                    pages,
                    tokens,
                    table_width,
                    causal,
                )

        base_slot, base_rope, prev_pref = _run_token_heads(
            sync,
            bufs,
            q_l1_ptr,
            first_q_ptr,
            rope_q_ptr,
            tmp_q_ptr,
            l0b_even,
            l0b_odd,
            score_ptr,
            output_ptr,
            q,
            records if tla.const_expr(staged) else kv,
            ids,
            table,
            offsets,
            lengths,
            prefix_ids,
            (resolved + cur_start * 128) if tla.const_expr(bucket_inplace and has_tail_split_k) else resolved,
            weights,
            out,
            stats,
            partial_o,
            partial_stats,
            scale,
            cur_tok,
            tokens,
            batch,
            span,
            pages,
            cur_start,
            cur_tiles,
            cur_lcnt,
            cur_is_tail,
            blk,
            slots,
            rope_free,
            prob_free,
            q_tmp_free1,
            base_slot,
            base_rope,
            prev_pref != 0,
            can_pref_i != 0,
            next_tok,
            next_start,
            next_tiles,
            next_lcnt,
            next_is_tail,
            table_width,
            index_width,
            mask_prefix,
            causal,
            pre_resolved,
            disable_cache,
            tail_k_splits,
            split_only,
            staged,
            cur_hoff,
            next_hoff,
            h_tile,
            bucket_inplace,
        )
        if tla.const_expr(staged):
            if cur_lcnt > 0:
                with tla.vector():
                    _signal_pipe(sync.phy_m2v)
                    _set_both_aiv(read_done, tla.arch.MTE2)
                with tla.cube():
                    _wait_both_aiv(read_done, tla.arch.MTE1)
                    _set_both_aiv(free, tla.arch.MTE1)
                with tla.vector():
                    _wait_both_aiv(free, tla.arch.MTE3)
    if tla.const_expr(has_tail_split_k):
        _fused_splitk_reduce_vec(
            sync,
            bufs,
            all_aiv_done,
            partial_o,
            partial_stats,
            out,
            stats,
            tokens,
            full_tokens,
            rem,
            slots,
            tail_k_splits,
        )
    _drain_sync(sync, prob_free, staged)
    with tla.cube():
        tla.wait_flag(q_tmp_free1)
