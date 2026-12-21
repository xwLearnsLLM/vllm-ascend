# pylint: disable=consider-using-min-builtin,consider-using-max-builtin
# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Ascend950 CATLASS DSL kernel for DeepSeek Compressor.

One mixed kernel (``core_ratio=C1V2``: one cube core and two vector cores per
block) implements the operator in waves of ``M_TILE * m_parts`` tokens:

* The cube side projects every token of the wave through ``wkv`` and
  ``wgate`` in one pass (``tla.mmad``): the columns of the two weight matrices
  are concatenated along N (``kv`` first, ``gate`` second), N is split across
  cores and the wave's M tiles across the rest, so no cross-core reduction is
  needed. L1 and L0 are double buffered over K (``K_L1`` then ``K_L0``
  stages). The M tile grows with the token count; the last tile of the last
  wave copies only its valid ``x`` rows into L1 (a runtime-height view of the
  zN tile) and the fixpipe writes only those rows, so the host never pads
  ``x`` and the kernel never reads past the last token. Narrow tiles take
  long K steps (``K_L1`` 512, or 1024 for the narrowest tiles when the hidden
  size allows it; ``K_L0`` as large as the double-buffered L0A/L0B hold) so
  decode issues few mmads; from 1024 tokens on the widest tiles the L0
  buffers hold are used, one per core per wave, because the projection is
  then bound by the per-core GM-to-L1 bandwidth of the tile streams. Once a
  tile's last L0 copy has released its L1 buffers, the first K chunk of the
  core's next tile is loaded into them while the current tile's mmad drains
  and its fixpipe runs.
* The projection lands in ``proj``, a ring of ``RING_ROWS`` rows: a multiple
  of ``M_TILE`` and at least ``2 * wave_rows + coff * cmp_ratio``. Tiles are
  ``M_TILE``-aligned, so no tile straddles the ring end. While the vector
  side compresses wave ``i`` (and looks back up to ``coff * cmp_ratio - 1``
  rows into wave ``i - 1`` for its first groups) the cube writes wave
  ``i + 1`` over the rows of wave ``i - 1`` that nobody reads any more. The
  ring is the only projection memory and its size does not grow with the
  token count.
* ``tla.sync_all()`` closes every wave: the cube side waits for the vector
  cores of the previous wave, the vector side for the projection of the
  current one, so the compression of wave ``i`` overlaps the projection of
  wave ``i + 1``.
* The vector side never reads ``proj`` with scalar loads. Scalar GM loads
  go through a per-core data cache that no barrier or cache maintenance
  refreshes once the cube has rewritten an address, so every access to the
  projection is an MTE2 gather GM->UB (``tla.copy``) into a staging window
  followed by scalar UB reads, ordered by a ``VECTOR <-> MTE2`` flag pair.
  A window spans exactly the rows a core's groups of the request and its
  slice of the write range need, never more than ``STAGE_ROWS`` rows:
  consecutive groups share one gather while they fit (decode gathers once
  per request and core), otherwise every group gathers its own rows, split
  where the range crosses the ring end. Groups wider than the window (large
  ``cmp_ratio``) are processed in row chunks, two resident at a time
  (``coff`` 2 gathers only the column halves a chunk reads), with the
  running softmax statistics carried in UB: inference gathers every chunk
  once (chunk max, rescale, weighted sum); the grad outputs, which need the
  final max, walk the chunks a second time. Per-request control values are loaded once by one thread per
  request and prefix-summed in UB while the cube works. ``cores_per_batch``
  vector cores share each request and take every ``cores_per_batch``-th
  group of it; when the widest request has at most half as many groups as
  there are cores (decode batches) no more cores share a request than leave
  every request of a wave its own cores. One thread owns one channel: the pooled value stays in a
  register, the row loops are expanded when the group has at most eight rows
  so every row's loads overlap (groups without a row from the cache take a
  branch-free path), and the RMS statistic is a two-level warp reduction.
  The new tokens of a request are persisted by the cores sharing it in the
  wave that projected them, each core writing its slice of the write range:
  the gate half gets ape in UB and MTE3 writes every run of rows that land
  on consecutive cache rows, from the window when it covers the slice and
  from gathered blocks otherwise; when a ring wraps inside one call, the
  rows whose slots the prefix group read are gathered again (in batches of
  ``STAGE_ROWS`` rows) and rewritten after that group's reads.
* Requests whose groups of the wave all read projected rows (``coff`` 1,
  ``head_dim`` a multiple of 64 and at least ``FAST_MIN`` groups per core;
  grad or not) take a batched path instead: every core sharing the request
  gathers the rows of its groups with one strided MTE2 (split where a block
  crosses the ring end) into the same staging buffer, compresses them with
  register vectors (``tla.vec.func(mode="simd")``, the rows of a few
  channels resident at a time) and writes the BF16 outputs with one strided
  MTE3 that also carries the zero rows of the token-aligned layout; the new
  tokens of the batch are persisted from UB, and the rows of the write window
  behind the wave's last complete group (the request's trailing tokens, or
  the rows of a group that ends in the next wave) are gathered and persisted
  by the request's first core once the batches are done. With grad the
  normalized scores and the kv values of a batch are staged in UB and written
  by two more MTE3 copies. Four flag handshakes order the MTE2, vector and
  MTE3 pipes around the buffer. The choice is made per request so that the
  SIMT persist (which deals the rows of a request across all of its cores)
  never meets the batched one.

All tensors are bound as flat one-dimensional buffers so one kernel source
covers the [B,S,H] and [T,H] layouts, strided state caches and absent optional
operands (bound to one-element dummy buffers). Flags that are uniform for a
whole launch (``cmp_ratio``, ``coff``, ``cache_mode``, the operand presence
flags and ``grad_enabled``) are ``tla.Constexpr``: the frontend folds their
branches while compiling. The remaining runtime control flow only chooses
between data-dependent values that are initialized before the branch, which
is what the TLA AST preprocessor requires of dynamic regions.

The host side allocates the workspace declared by ``workspace_spec``
(``proj`` ring and the dummy operands) with ``torch.empty`` on every call,
binds the operands through DLPack, launches, and drops everything when the
call returns: no tensor, workspace or binding outlives a call, and the host
never touches tensor data. Only the compiled kernel program is cached on the
runner, keyed by shapes and configuration.
"""

from collections import namedtuple

import catlass.tla as tla

MAX_COMPRESS_THREADS = 512
PROJECT_K_L1 = 256
PROJECT_K_L0 = 128
FAST_ROWS_BYTES = 128 * 1024
FAST_MIN_GROUPS = 4
# UB the SIMT staging window may take when the batched path does not already
# reserve its 128 KB rows buffer, and the UB budget the vector side stays
# within (a SIMT kernel programs 214 KB of the 256 KB unified buffer; the rest
# is compiler reserve and data cache).
SIMT_STAGE_BYTES = 192 * 1024
UB_BUDGET_BYTES = 212 * 1024

WorkspaceBuffer = namedtuple("WorkspaceBuffer", "name shape dtype alignment nbytes")
_DTYPE_BYTES = {"float32": 4, "int32": 4}


def workspace_spec(ring_rows, n_total):
    """GM workspace of one launch: the projection ring and the dummy operands.

    ``proj`` is ``[ring_rows, n_total]`` FP32 (see ``_ring_rows``); absent
    optional operands are bound to one-element dummies so one kernel source
    covers every configuration. Every buffer only needs the 256-byte base
    alignment the NPU allocator guarantees.
    """
    spec = []
    for name, shape, dtype in (
        ("proj", (ring_rows, n_total), "float32"),
        ("dummy_f32", (1,), "float32"),
        ("dummy_i32", (1,), "int32"),
    ):
        nbytes = _DTYPE_BYTES[dtype]
        for extent in shape:
            nbytes *= extent
        spec.append(WorkspaceBuffer(name, shape, dtype, 256, nbytes))
    return tuple(spec)


def allocate_workspace(torch, device, spec):
    """Fresh ``torch.empty`` buffers for one call; nothing is written on the host."""
    return {
        buffer.name: torch.empty(buffer.shape, dtype=getattr(torch, buffer.dtype), device=device) for buffer in spec
    }


def workspace_bytes(spec):
    return sum(buffer.nbytes for buffer in spec)


@tla.jit
def _copy_ring_range(proj, ub2, ring_rows, n_total, t0, n, ub_row0, ub_stride, col0, ncols):
    """MTE2 ``ncols`` projection columns from ``col0`` of the ``n`` token rows from ``t0``.

    The rows land at UB rows ``ub_row0 + i * ub_stride`` at the same column
    ``col0`` (the UB rows keep the projection row width ``n_total``). The
    source is split where the range crosses the ring end, so at most two
    copies are issued; the caller owns the flag handshake around them.
    """
    r0 = t0 % ring_rows
    n1 = ring_rows - r0
    if n1 > n:
        n1 = n
    src = tla.make_tensor(
        proj.ptr + r0 * n_total + col0,
        tla.make_layout(tla.make_shape(n1, ncols), tla.make_stride(n_total, 1)),
    )
    dst = tla.make_tensor(
        ub2.ptr + ub_row0 * n_total + col0,
        tla.make_layout(tla.make_shape(n1, ncols), tla.make_stride(ub_stride * n_total, 1)),
    )
    tla.copy(dst, src)
    if n1 < n:
        n2 = n - n1
        src2 = tla.make_tensor(proj.ptr + col0, tla.make_layout(tla.make_shape(n2, ncols), tla.make_stride(n_total, 1)))
        dst2 = tla.make_tensor(
            ub2.ptr + (ub_row0 + n1 * ub_stride) * n_total + col0,
            tla.make_layout(tla.make_shape(n2, ncols), tla.make_stride(ub_stride * n_total, 1)),
        )
        tla.copy(dst2, src2)


@tla.jit
def _stage_begin(rows_free, held):
    """Take the staging window: return the credit of the rows gathered before."""
    if held != 0:
        tla.set_flag(rows_free)
    tla.wait_flag(rows_free)


@tla.jit
def _stage_end(rows_ready):
    """Wait for the gathers issued since ``_stage_begin``."""
    tla.set_flag(rows_ready)
    tla.wait_flag(rows_ready)


@tla.jit
def _stage_range(proj, ub2, rows_free, rows_ready, held, ring_rows, n_total, t0, n, ub_row0, ub_stride, col0, ncols):
    """Gather projection rows into the staging window and wait for them.

    ``held`` says whether the window still owes a ``rows_free`` credit for
    data it gathered earlier; the credit is returned before the new gather.
    Returns the new ``held`` (the gathered rows must be released by the
    caller once read).
    """
    _stage_begin(rows_free, held)
    _copy_ring_range(proj, ub2, ring_rows, n_total, t0, n, ub_row0, ub_stride, col0, ncols)
    _stage_end(rows_ready)
    return 1


@tla.jit
def _gather_chunk(
    proj, ubt2, coff_c, head_dim, coff_dim, n_total, ring_rows, token_base, start, g, cmp_ratio, c0r, c1r
):
    """MTE2 the projected rows of chunk ``[c0r, c1r)`` of group ``g`` into the UB window ``ubt2``.

    Rows below ``start`` come from the state cache and are not gathered (their
    UB rows stay unused). The caller owns the ``rows_free`` / ``rows_ready``
    handshake around the copies.
    """
    if tla.const_expr(coff_c == 1):
        r_cache = start - g * cmp_ratio
        r_p = tla.Int32(c0r)
        if r_cache > r_p:
            r_p = r_cache
        n_c = c1r - r_p
        if n_c > 0:
            _copy_ring_range(
                proj, ubt2, ring_rows, n_total, token_base + g * cmp_ratio + r_p - start, n_c, r_p - c0r, 1, 0, n_total
            )
    else:
        # Odd rows are the tokens of group g, even rows those of group g-1
        # (absent for g == 0): two interleaved runs, each gathered with stride 2
        # and only the column halves they are read through.
        j_lo = tla.Int32(c0r // 2)
        j_cache = start - g * cmp_ratio
        if j_cache > j_lo:
            j_lo = j_cache
        j_hi = tla.Int32(c1r // 2)
        if j_lo < j_hi:
            t_o = token_base + g * cmp_ratio + j_lo - start
            # Own rows: second half of the kv and gate columns.
            _copy_ring_range(
                proj, ubt2, ring_rows, n_total, t_o, j_hi - j_lo, 2 * j_lo + 1 - c0r, 2, head_dim, head_dim
            )
            _copy_ring_range(
                proj, ubt2, ring_rows, n_total, t_o, j_hi - j_lo, 2 * j_lo + 1 - c0r, 2, coff_dim + head_dim, head_dim
            )
        if g > 0:
            j_lo = tla.Int32((c0r + 1) // 2)
            j_cache = start - (g - 1) * cmp_ratio
            if j_cache > j_lo:
                j_lo = j_cache
            j_hi = tla.Int32((c1r + 1) // 2)
            if j_lo < j_hi:
                t_e = token_base + (g - 1) * cmp_ratio + j_lo - start
                # Previous group's rows: first half of the columns.
                _copy_ring_range(proj, ubt2, ring_rows, n_total, t_e, j_hi - j_lo, 2 * j_lo - c0r, 2, 0, head_dim)
                _copy_ring_range(
                    proj, ubt2, ring_rows, n_total, t_e, j_hi - j_lo, 2 * j_lo - c0r, 2, coff_dim, head_dim
                )


@tla.jit
def _persist_rows(
    ub_flat,
    out_ready,
    out_done,
    state_cache,
    state_block_table,
    ape,
    t_lo,
    n,
    ub_base,
    token_base,
    start,
    used,
    write_start,
    g_start,
    b,
    coff_dim,
    n_total,
    block_size,
    cmp_ratio,
    cache_mode,
    has_ape,
    stride0,
    table_stride,
    threads,
):
    """Write the ``n`` new tokens from token row ``t_lo`` into the state cache.

    Token row ``t`` lives at UB row ``t - ub_base``. A SIMT region adds ape to
    the gate half of every safe row in UB (the row then has the cache layout
    ``[kv | gate + ape]``); one MTE3 then writes every run of consecutive safe
    rows that lands on consecutive cache rows. The ring-safety rules of the
    operator are applied per row: positions outside the write window and slots
    the prefix group still reads are left to the prefix rewrite. ``out_ready``
    (VECTOR->MTE3) orders the copies after the region, ``out_done`` (MTE3->MTE2)
    keeps the staging window valid until the copies have read it.
    """
    with tla.vec.func(mode="simt", thread_block_dim=threads):
        tid_p, _, _ = tla.arch.thread_idx()
        nthreads_p, _, _ = tla.arch.thread_block_dim()
        for r_p in tla.range(0, n, 1):
            pos_w = start + t_lo - token_base + r_p
            safe_p = tla.Int32(1)
            if tla.const_expr(cache_mode == 2):
                if pos_w < write_start:
                    safe_p = tla.Int32(0)
                if start + used > block_size:
                    if (pos_w - g_start * cmp_ratio) % block_size < start % cmp_ratio:
                        safe_p = tla.Int32(0)
            else:
                blk_idx_p = pos_w // block_size
                if blk_idx_p >= table_stride:
                    safe_p = tla.Int32(0)
                else:
                    if state_block_table[b * table_stride + blk_idx_p] == 0:
                        safe_p = tla.Int32(0)
            if safe_p != 0:
                if tla.const_expr(has_ape):
                    ws_p = (t_lo - ub_base + r_p) * n_total
                    for idx_p in tla.range(tid_p, coff_dim, nthreads_p):
                        sc_p = ub_flat[ws_p + coff_dim + idx_p]
                        ub_flat[ws_p + coff_dim + idx_p] = sc_p + ape[(pos_w % cmp_ratio) * coff_dim + idx_p]
    tla.set_flag(out_ready)
    tla.wait_flag(out_ready)
    # Runs of safe rows on consecutive cache rows: one MTE3 each.
    run_r = tla.Int32(0)
    run_n = tla.Int32(0)
    run_blk = tla.Int32(0)
    run_slot = tla.Int32(0)
    for r_p in tla.range(0, n, 1):
        pos_w = start + t_lo - token_base + r_p
        blk_w = tla.Int32(0)
        safe_w = tla.Int32(1)
        slot_w = pos_w % block_size
        if tla.const_expr(cache_mode == 2):
            blk_w = state_block_table[b]
            if pos_w < write_start:
                safe_w = tla.Int32(0)
            if start + used > block_size:
                if (pos_w - g_start * cmp_ratio) % block_size < start % cmp_ratio:
                    safe_w = tla.Int32(0)
        else:
            blk_idx_w = pos_w // block_size
            if blk_idx_w < table_stride:
                blk_w = state_block_table[b * table_stride + blk_idx_w]
            if blk_w == 0:
                safe_w = tla.Int32(0)
        extends = tla.Int32(0)
        if run_n > 0:
            if safe_w != 0:
                if blk_w == run_blk:
                    if slot_w == run_slot + run_n:
                        extends = tla.Int32(1)
        if extends != 0:
            run_n = run_n + 1
        else:
            if run_n > 0:
                tla.copy(
                    tla.make_tensor(
                        state_cache.ptr + run_blk * stride0 + run_slot * n_total,
                        tla.make_layout(tla.make_shape(run_n, n_total), tla.make_stride(n_total, 1)),
                    ),
                    tla.make_tensor(
                        ub_flat.ptr + (t_lo - ub_base + run_r) * n_total,
                        tla.make_layout(tla.make_shape(run_n, n_total), tla.make_stride(n_total, 1)),
                    ),
                )
                run_n = tla.Int32(0)
            if safe_w != 0:
                run_r = r_p
                run_n = tla.Int32(1)
                run_blk = blk_w
                run_slot = slot_w
    if run_n > 0:
        tla.copy(
            tla.make_tensor(
                state_cache.ptr + run_blk * stride0 + run_slot * n_total,
                tla.make_layout(tla.make_shape(run_n, n_total), tla.make_stride(n_total, 1)),
            ),
            tla.make_tensor(
                ub_flat.ptr + (t_lo - ub_base + run_r) * n_total,
                tla.make_layout(tla.make_shape(run_n, n_total), tla.make_stride(n_total, 1)),
            ),
        )
    tla.set_flag(out_done)
    tla.wait_flag(out_done)


@tla.jit
def _rewrite_prefix(
    proj,
    ub2,
    ub_flat,
    state_cache,
    state_block_table,
    ape,
    rows_free,
    rows_ready,
    held,
    g_start,
    start,
    token_base,
    persist_lo,
    persist_hi,
    write_start,
    b,
    coff_dim,
    n_total,
    block_size,
    cmp_ratio,
    has_ape,
    stride0,
    ring_rows,
    threads,
    stage_rows,
):
    """Ring that wraps inside the call: rewrite the prefix group's slots after its reads.

    The slots of the prefix rows that the write window reaches are written
    with the new tokens that took them. Prefix row ``i`` of the group is
    handled in batches of ``stage_rows`` rows: the new token that took its
    slot is gathered into UB row ``i - i0``, and one SIMT region per batch
    writes every such row, re-deriving the position with the same rule (the
    region reads nothing the scalar code stored: a scalar UB store is not
    ordered before a SIMT region's loads). Always releases the staging
    window afterwards.
    """
    prefix_rows = start % cmp_ratio
    window_lo = write_start
    if window_lo < start:
        window_lo = start
    ring_blk = state_block_table[b]
    for i0 in tla.range(0, prefix_rows, stage_rows):
        i1 = i0 + stage_rows
        if i1 > prefix_rows:
            i1 = prefix_rows
        if held != 0:
            tla.set_flag(rows_free)
        tla.wait_flag(rows_free)
        n_st = tla.Int32(0)
        for i_r in tla.range(i0, i1, 1):
            row_i = g_start * cmp_ratio + i_r
            slot_i = row_i % block_size
            pos_i = slot_i
            if window_lo > slot_i:
                pos_i = slot_i + ((window_lo - slot_i + block_size - 1) // block_size) * block_size
            if pos_i - start >= persist_lo:
                if pos_i - start < persist_hi:
                    _copy_ring_range(
                        proj, ub2, ring_rows, n_total, token_base + pos_i - start, 1, i_r - i0, 1, 0, n_total
                    )
                    n_st = n_st + 1
        if n_st > 0:
            tla.set_flag(rows_ready)
            tla.wait_flag(rows_ready)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tid_s, _, _ = tla.arch.thread_idx()
                nthreads_s, _, _ = tla.arch.thread_block_dim()
                for idx_s in tla.range(tid_s, (i1 - i0) * coff_dim, nthreads_s):
                    i_s = i0 + idx_s // coff_dim
                    col_s = idx_s % coff_dim
                    row_s = g_start * cmp_ratio + i_s
                    slot_s = row_s % block_size
                    pos_s = slot_s
                    if window_lo > slot_s:
                        pos_s = slot_s + ((window_lo - slot_s + block_size - 1) // block_size) * block_size
                    if pos_s - start >= persist_lo:
                        if pos_s - start < persist_hi:
                            kv_s = ub_flat[(i_s - i0) * n_total + col_s]
                            score_s = ub_flat[(i_s - i0) * n_total + coff_dim + col_s]
                            if tla.const_expr(has_ape):
                                score_s = score_s + ape[(pos_s % cmp_ratio) * coff_dim + col_s]
                            ring_off_s = ring_blk * stride0 + (pos_s % block_size) * n_total + col_s
                            state_cache[ring_off_s] = kv_s
                            state_cache[ring_off_s + coff_dim] = score_s
        tla.set_flag(rows_free)
        held = tla.as_numeric(0)
    return 0


@tla.jit
def _load_k_chunk(
    x,
    w_ptr,
    l1a0,
    l1a1,
    l1b0,
    l1b1,
    l1a0_free,
    l1a1_free,
    l1b0_free,
    l1b1_free,
    l1a0_ready,
    l1a1_ready,
    l1b0_ready,
    l1b1_ready,
    m0,
    rows_tc,
    w_col,
    k1,
    hidden,
    K_L1,
    N_TILE,
    M_TILE,
    l1_idx,
    c0,
):
    """MTE2 one K chunk (x rows [m0, m0 + rows_tc), W rows [w_col, w_col + N_TILE)) into L1 buffer ``l1_idx``.

    Waits for the buffer's free tokens and sets its ready tokens; ``k1`` is the
    K offset of the chunk.
    """
    c00 = tla.make_coord(c0, c0)
    if l1_idx == c0:
        tla.wait_flag(l1a0_free)
    else:
        tla.wait_flag(l1a1_free)
    # Only the valid rows of x are read; the stale L1 rows behind them feed
    # mmad rows that are never written.
    x_ref = tla.make_tensor(x.ptr, tla.make_layout(tla.make_shape(M_TILE, K_L1), tla.make_stride(hidden, 1)))
    x_l1_0 = tla.make_tensor_like(l1a0, x_ref, tla.arch.zN)
    x_l1_1 = tla.make_tensor_like(l1a1, x_ref, tla.arch.zN)
    x_l1 = x_l1_0 if l1_idx == c0 else x_l1_1
    x_src = tla.make_tensor(
        x.ptr + m0 * hidden + k1,
        tla.make_layout(tla.make_shape(rows_tc, K_L1), tla.make_stride(hidden, 1)),
    )
    tla.copy(
        tla.tile_view(x_l1, tla.make_shape(rows_tc, K_L1), c00),
        x_src,
    )
    if l1_idx == c0:
        tla.set_flag(l1a0_ready)
    else:
        tla.set_flag(l1a1_ready)
    if l1_idx == c0:
        tla.wait_flag(l1b0_free)
    else:
        tla.wait_flag(l1b1_free)
    w_src = tla.make_tensor(
        w_ptr + w_col * hidden + k1,
        tla.make_layout(
            tla.make_shape(K_L1, N_TILE),
            tla.make_stride(1, hidden),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    w_l1 = tla.make_tensor_like(l1b0 if l1_idx == c0 else l1b1, w_src, tla.arch.nZ)
    tla.copy(w_l1, w_src)
    if l1_idx == c0:
        tla.set_flag(l1b0_ready)
    else:
        tla.set_flag(l1b1_ready)


@tla.kernel(core_ratio=tla.arch.C1V2)
def compressor_fused(
    x: tla.Tensor,
    wkv: tla.Tensor,
    wgate: tla.Tensor,
    proj: tla.Tensor,
    state_cache: tla.Tensor,
    norm_weight: tla.Tensor,
    ape: tla.Tensor,
    state_block_table: tla.Tensor,
    cu_seqlens: tla.Tensor,
    seqused: tla.Tensor,
    start_pos: tla.Tensor,
    cmp_kv: tla.Tensor,
    softmax_score: tla.Tensor,
    kv_out: tla.Tensor,
    tokens: tla.Int32,
    hidden: tla.Int32,
    batch_size: tla.Int32,
    seq_len: tla.Int32,
    coff_dim: tla.Int32,
    n_cols: tla.Int32,
    head_dim: tla.Int32,
    block_size: tla.Int32,
    stride0: tla.Int32,
    table_stride: tla.Int32,
    M_TILE: tla.Constexpr[int],
    N_TILE: tla.Constexpr[int],
    K_L1: tla.Constexpr[int],
    K_L0: tla.Constexpr[int],
    threads: tla.Constexpr[int],
    META: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    coff: tla.Constexpr[int],
    cache_mode: tla.Constexpr[int],
    is_th: tla.Constexpr[bool],
    has_ape: tla.Constexpr[bool],
    has_seqused: tla.Constexpr[bool],
    has_startpos: tla.Constexpr[bool],
    grad_enabled: tla.Constexpr[bool],
    is_fp16: tla.Constexpr[bool],
    CHUNKS: tla.Constexpr[int],
    MAXG: tla.Constexpr[int],
    N_TOTAL: tla.Constexpr[int],
    FAST_MIN: tla.Constexpr[int],
    RING_ROWS: tla.Constexpr[int],
    STAGE_ROWS: tla.Constexpr[int],
) -> None:
    c0 = 0
    c1 = 1
    block = tla.arch.block_idx()
    nblocks = tla.arch.block_num()
    n_total = coff_dim * 2
    rows_c = coff * cmp_ratio
    # Columns [0, half) read wkv into the kv half of the projection,
    # [half, n_cols) read wgate into the gate half.
    half_cols = n_cols // 2
    n_per_col = n_total // n_cols
    m_parts = nblocks // n_cols
    m_part = block // n_cols
    in_gate = block % n_cols >= half_cols
    w_ptr = wgate.ptr if in_gate else wkv.ptr
    w_row0 = (block % half_cols) * n_per_col
    out_col0 = w_row0
    if in_gate:
        out_col0 = w_row0 + coff_dim
    n_tiles = n_per_col // N_TILE
    # A wave is M_TILE * m_parts tokens: every cube core projects one tile of
    # it, and the vector cores compress its groups while the next wave runs.
    wave_rows = M_TILE * m_parts
    n_waves = (tokens + wave_rows - 1) // wave_rows
    k_l1_count = hidden // K_L1
    k_l0_count = K_L1 // K_L0
    dtype = x.ptr.dtype
    l1a0_ready = tla.flag("l1a0_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a1_ready = tla.flag("l1a1_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b0_ready = tla.flag("l1b0_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b1_ready = tla.flag("l1b1_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a0_free = tla.flag("l1a0_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l1a1_free = tla.flag("l1a1_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b0_free = tla.flag("l1b0_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b1_free = tla.flag("l1b1_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l0a0_free = tla.flag("l0a0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    l0a1_free = tla.flag("l0a1_free", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b0_free = tla.flag("l0b0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b1_free = tla.flag("l0b1_free", tla.pipes.CUBE, tla.pipes.MTE1)
    l0_ab_ready = tla.flag("l0_ab_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    # The fixpipe of a tile must have read L0C before the next tile's first
    # mmad overwrites it; a flag between the two pipes orders that without
    # draining every pipe after each tile (the wave barrier drains them).
    l0c_free = tla.flag("l0c_free", tla.pipes.FIX, tla.pipes.CUBE)
    l1a0 = tla.allocate(M_TILE * K_L1, dtype, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(M_TILE * K_L1, dtype, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(K_L1 * N_TILE, dtype, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(K_L1 * N_TILE, dtype, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(M_TILE * K_L0, dtype, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(M_TILE * K_L0, dtype, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(K_L0 * N_TILE, dtype, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(K_L0 * N_TILE, dtype, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(M_TILE * N_TILE, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_part_ptr = tla.allocate(threads, tla.Float32, tla.AddressSpace.ub, 256)
    ub_part = tla.make_tensor(ub_part_ptr, tla.make_layout(tla.make_shape(threads), tla.make_stride(1)))
    ub_scalar_ptr = tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 256)
    ub_scalar = tla.make_tensor(ub_scalar_ptr, tla.make_layout(tla.make_shape(8), tla.make_stride(1)))
    # Per-request control values (token_base, seq_length, used, start, group
    # count, group base), one slot per request, then the group total and the
    # largest per-request group count. The norm weight is staged once as FP32.
    ub_meta_ptr = tla.allocate(6 * META + 2, tla.Int32, tla.AddressSpace.ub, 256)
    ub_meta = tla.make_tensor(ub_meta_ptr, tla.make_layout(tla.make_shape(6 * META + 2), tla.make_stride(1)))
    ub_gamma_ptr = tla.allocate(threads, tla.Float32, tla.AddressSpace.ub, 256)
    ub_gamma = tla.make_tensor(ub_gamma_ptr, tla.make_layout(tla.make_shape(threads), tla.make_stride(1)))
    # Batched vector path (coff 1, inference): the rows of a core's groups are
    # brought to UB with one strided MTE2 per batch of ``MAXG`` groups,
    # compressed with register vectors and written back with one MTE3.
    # Register vectors kept live per group: the rows of ``stage_c`` chunks plus
    # the pooled chunks; 8 fp32 vectors per chunk of rows.
    fast_ok = coff == 1 and CHUNKS > 0 and MAXG > 0 and rows_c <= 8 and threads == CHUNKS * 64
    stage_c = min(CHUNKS, max(1, 16 // rows_c))
    # Staging window of the SIMT path: ``STAGE_ROWS`` projection rows, aliased
    # with the batched path's rows buffer (the two paths never run at the same
    # time; both hand the buffer on through rows_free).
    stage_elems = max(STAGE_ROWS, MAXG * rows_c if fast_ok else 0) * N_TOTAL
    ub_stage_ptr = tla.allocate(stage_elems, tla.Float32, tla.AddressSpace.ub, 256)
    ub_stage = tla.make_tensor(ub_stage_ptr, tla.make_layout(tla.make_shape(stage_elems), tla.make_stride(1)))
    ub_stage2 = tla.make_tensor(
        ub_stage_ptr,
        tla.make_layout(tla.make_shape(stage_elems // N_TOTAL, N_TOTAL), tla.make_stride(N_TOTAL, 1)),
    )
    # Running softmax statistics of chunked groups (max, sum of exp, weighted sum).
    ub_acc_ptr = tla.allocate(3 * threads, tla.Float32, tla.AddressSpace.ub, 256)
    ub_acc = tla.make_tensor(ub_acc_ptr, tla.make_layout(tla.make_shape(3 * threads), tla.make_stride(1)))
    rows_ready = tla.flag("rows_ready", tla.pipes.MTE2, tla.pipes.VECTOR)
    rows_free = tla.flag("rows_free", tla.pipes.VECTOR, tla.pipes.MTE2)
    # SIMT persist: ape added in UB by the vector unit, rows written by MTE3.
    persist_out = tla.flag("persist_out", tla.pipes.VECTOR, tla.pipes.MTE3)
    persist_done = tla.flag("persist_done", tla.pipes.MTE3, tla.pipes.MTE2)
    fast_dtype = tla.Float16 if is_fp16 else tla.BFloat16
    if tla.const_expr(fast_ok):
        ub_list_ptr = tla.allocate(META, tla.Int32, tla.AddressSpace.ub, 256)
        ub_list = tla.make_tensor(ub_list_ptr, tla.make_layout(tla.make_shape(META), tla.make_stride(1)))
        ub_rows = tla.make_tensor(
            ub_stage_ptr,
            tla.make_layout(tla.make_shape(MAXG * rows_c * N_TOTAL), tla.make_stride(1)),
        )
        ub_rows64 = tla.make_tensor(
            ub_stage_ptr,
            tla.make_layout(tla.make_shape(MAXG * rows_c * N_TOTAL // 64, 64), tla.make_stride(64, 1)),
        )
        # Outputs at the odd rows of the output buffer; the even rows stay
        # zero and fill the rows between the outputs of the token-aligned layout.
        ub_out_ptr = tla.allocate(2 * MAXG * CHUNKS * 64, fast_dtype, tla.AddressSpace.ub, 256)
        ub_out64 = tla.make_tensor(
            ub_out_ptr,
            tla.make_layout(tla.make_shape(2 * MAXG * CHUNKS, 64), tla.make_stride(64, 1)),
        )
        ub_out_o = tla.make_tensor(
            ub_out_ptr + CHUNKS * 64,
            tla.make_layout(tla.make_shape(MAXG, CHUNKS * 64), tla.make_stride(2 * CHUNKS * 64, 1)),
        )
        ub_out_p = tla.make_tensor(
            ub_out_ptr,
            tla.make_layout(tla.make_shape(MAXG, 2 * CHUNKS * 64), tla.make_stride(2 * CHUNKS * 64, 1)),
        )
        ub_out1 = tla.make_tensor(
            ub_out_ptr, tla.make_layout(tla.make_shape(2 * MAXG * CHUNKS * 64), tla.make_stride(1))
        )
        ub_ape_ptr = tla.allocate(rows_c * (N_TOTAL // 2), tla.Float32, tla.AddressSpace.ub, 256)
        ub_ape = tla.make_tensor(
            ub_ape_ptr,
            tla.make_layout(tla.make_shape(rows_c * (N_TOTAL // 2)), tla.make_stride(1)),
        )
        ub_ape64 = tla.make_tensor(
            ub_ape_ptr,
            tla.make_layout(tla.make_shape(rows_c * (N_TOTAL // 2) // 64, 64), tla.make_stride(64, 1)),
        )
        ub_inv_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        ub_inv = tla.make_tensor(ub_inv_ptr, tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)))
        ub_gamma64 = tla.make_tensor(
            ub_gamma_ptr, tla.make_layout(tla.make_shape(threads // 64, 64), tla.make_stride(64, 1))
        )
        if tla.const_expr(grad_enabled):
            # softmax_score rows [0, MAXG * rows_c) and kv rows behind them,
            # one 64-lane row per (group, row, chunk); MTE3 writes both to the
            # aux outputs after the batch.
            ub_aux_ptr = tla.allocate(2 * MAXG * rows_c * CHUNKS * 64, tla.Float32, tla.AddressSpace.ub, 256)
            ub_aux64 = tla.make_tensor(
                ub_aux_ptr,
                tla.make_layout(tla.make_shape(2 * MAXG * rows_c * CHUNKS, 64), tla.make_stride(64, 1)),
            )
    with tla.cube():
        tla.set_flag(l1a0_free)
        tla.set_flag(l1a1_free)
        tla.set_flag(l1b0_free)
        tla.set_flag(l1b1_free)
        tla.set_flag(l0a0_free)
        tla.set_flag(l0a1_free)
        tla.set_flag(l0b0_free)
        tla.set_flag(l0b1_free)
        tla.set_flag(l0c_free)
        l1_idx = tla.as_numeric(0)
        l0_idx = tla.as_numeric(0)
        # 1 once the first K chunk of the next tile has been copied into the
        # L1 buffer ``l1_idx`` ahead of the tile (consumed at that tile's k = 0).
        pre_c = tla.as_numeric(0)
        x_ref = tla.make_tensor(x.ptr, tla.make_layout(tla.make_shape(M_TILE, K_L1), tla.make_stride(hidden, 1)))
        x_l1_0 = tla.make_tensor_like(l1a0, x_ref, tla.arch.zN)
        x_l1_1 = tla.make_tensor_like(l1a1, x_ref, tla.arch.zN)
        out_ref = tla.make_tensor(
            proj.ptr, tla.make_layout(tla.make_shape(M_TILE, N_TILE), tla.make_stride(N_TOTAL, 1))
        )
        c_l0 = tla.make_tensor_like(l0c, out_ref, tla.arch.L0Clayout)
        c00 = tla.make_coord(c0, c0)
        # Every wave is exactly ``wave_rows`` tokens (the last one may be
        # shorter); the vector side compresses a group in the wave holding its
        # last token, so every row the group reads is projected by then.
        for wave_c in tla.range(0, n_waves, 1):
            wave_r0c = wave_c * wave_rows
            wave_end_c = wave_r0c + wave_rows
            if wave_end_c > tokens:
                wave_end_c = tokens
            tiles_c = (wave_end_c - wave_r0c + M_TILE - 1) // M_TILE
            for m_tile in tla.range(m_part, tiles_c, m_parts):
                m0 = wave_r0c + m_tile * M_TILE
                # Valid rows of the tile: M_TILE, or fewer for the tail tile.
                # Tiles start at multiples of M_TILE and RING_ROWS is a
                # multiple of M_TILE, so the tile never crosses the ring end.
                rows_tc = wave_end_c - m0
                if rows_tc > M_TILE:
                    rows_tc = M_TILE
                ring0 = (m0 % RING_ROWS) * N_TOTAL
                for n_tile in tla.range(0, n_tiles, 1):
                    w_col = w_row0 + n_tile * N_TILE
                    dst = tla.make_tensor(
                        proj.ptr + ring0 + out_col0 + n_tile * N_TILE,
                        tla.make_layout(tla.make_shape(rows_tc, N_TILE), tla.make_stride(N_TOTAL, 1)),
                    )
                    for k_l1 in tla.range(0, k_l1_count, 1):
                        k1 = k_l1 * K_L1
                        if k_l1 == c0:
                            if pre_c != 0:
                                # Prefetched by the previous tile: already in
                                # buffer ``l1_idx``, ready flags set.
                                pre_c = tla.as_numeric(0)
                            else:
                                _load_k_chunk(
                                    x,
                                    w_ptr,
                                    l1a0,
                                    l1a1,
                                    l1b0,
                                    l1b1,
                                    l1a0_free,
                                    l1a1_free,
                                    l1b0_free,
                                    l1b1_free,
                                    l1a0_ready,
                                    l1a1_ready,
                                    l1b0_ready,
                                    l1b1_ready,
                                    m0,
                                    rows_tc,
                                    w_col,
                                    k1,
                                    hidden,
                                    K_L1,
                                    N_TILE,
                                    M_TILE,
                                    l1_idx,
                                    c0,
                                )
                        else:
                            _load_k_chunk(
                                x,
                                w_ptr,
                                l1a0,
                                l1a1,
                                l1b0,
                                l1b1,
                                l1a0_free,
                                l1a1_free,
                                l1b0_free,
                                l1b1_free,
                                l1a0_ready,
                                l1a1_ready,
                                l1b0_ready,
                                l1b1_ready,
                                m0,
                                rows_tc,
                                w_col,
                                k1,
                                hidden,
                                K_L1,
                                N_TILE,
                                M_TILE,
                                l1_idx,
                                c0,
                            )
                        # Views of the chunk just loaded, for the L0 copies.
                        x_l1 = x_l1_0 if l1_idx == c0 else x_l1_1
                        w_src = tla.make_tensor(
                            w_ptr + w_col * hidden + k1,
                            tla.make_layout(
                                tla.make_shape(K_L1, N_TILE),
                                tla.make_stride(1, hidden),
                                layoutTag=tla.arch.ColumnMajor,
                            ),
                        )
                        w_l1 = tla.make_tensor_like(l1b0 if l1_idx == c0 else l1b1, w_src, tla.arch.nZ)
                        for k_l0 in tla.range(0, k_l0_count, 1):
                            x_v = tla.tile_view(x_l1, tla.make_shape(M_TILE, K_L0), tla.make_coord(c0, k_l0))
                            w_v = tla.tile_view(w_l1, tla.make_shape(K_L0, N_TILE), tla.make_coord(k_l0, c0))
                            a_l0 = tla.make_tensor_like(l0a0 if l0_idx == c0 else l0a1, x_v, tla.arch.zN)
                            b_l0 = tla.make_tensor_like(l0b0 if l0_idx == c0 else l0b1, w_v, tla.arch.nZ)
                            if k_l0 == 0:
                                if l1_idx == c0:
                                    tla.wait_flag(l1a0_ready)
                                else:
                                    tla.wait_flag(l1a1_ready)
                            if l0_idx == c0:
                                tla.wait_flag(l0a0_free)
                            else:
                                tla.wait_flag(l0a1_free)
                            if k_l1 == c0:
                                if k_l0 == c0:
                                    tla.wait_flag(l0c_free)
                            tla.copy(a_l0, x_v)
                            if k_l0 == k_l0_count - 1:
                                if l1_idx == c0:
                                    tla.set_flag(l1a0_free)
                                else:
                                    tla.set_flag(l1a1_free)
                            if k_l0 == 0:
                                if l1_idx == c0:
                                    tla.wait_flag(l1b0_ready)
                                else:
                                    tla.wait_flag(l1b1_ready)
                            if l0_idx == c0:
                                tla.wait_flag(l0b0_free)
                            else:
                                tla.wait_flag(l0b1_free)
                            tla.copy(b_l0, w_v)
                            if k_l0 == k_l0_count - 1:
                                if l1_idx == c0:
                                    tla.set_flag(l1b0_free)
                                else:
                                    tla.set_flag(l1b1_free)
                            tla.set_flag(l0_ab_ready)
                            tla.wait_flag(l0_ab_ready)
                            last = (k_l1 == k_l1_count - 1) and (k_l0 == k_l0_count - 1)
                            unit_flag = 0b11 if last else 0b10
                            init_c = (k_l1 == 0) and (k_l0 == 0)
                            tla.mmad(c_l0, a_l0, b_l0, init_c=init_c, unit_flag=unit_flag)
                            if l0_idx == c0:
                                tla.set_flag(l0a0_free)
                                tla.set_flag(l0b0_free)
                            else:
                                tla.set_flag(l0a1_free)
                                tla.set_flag(l0b1_free)
                            l0_idx = c1 - l0_idx
                        l1_idx = c1 - l1_idx
                    # Next tile of this core: the next N column, else its next
                    # M tile of the wave, else its first M tile of the next
                    # wave. Its first K chunk goes into the free L1 buffer while
                    # this tile's mmad drains and its fixpipe runs.
                    nm0 = m0
                    nrows_n = rows_tc
                    wcol_n = w_col + N_TILE
                    pre_n = tla.Int32(0)
                    if n_tile + 1 < n_tiles:
                        pre_n = tla.Int32(1)
                    else:
                        wcol_n = w_row0
                        nm_tile = m_tile + m_parts
                        if nm_tile < tiles_c:
                            nm0 = wave_r0c + nm_tile * M_TILE
                            nrows_n = wave_end_c - nm0
                            if nrows_n > M_TILE:
                                nrows_n = M_TILE
                            pre_n = tla.Int32(1)
                        else:
                            nwave_r0 = (wave_c + 1) * wave_rows
                            nm0 = nwave_r0 + m_part * M_TILE
                            if nm0 < tokens:
                                nrows_n = tokens - nm0
                                if nrows_n > M_TILE:
                                    nrows_n = M_TILE
                                pre_n = tla.Int32(1)
                    if pre_n != 0:
                        _load_k_chunk(
                            x,
                            w_ptr,
                            l1a0,
                            l1a1,
                            l1b0,
                            l1b1,
                            l1a0_free,
                            l1a1_free,
                            l1b0_free,
                            l1b1_free,
                            l1a0_ready,
                            l1a1_ready,
                            l1b0_ready,
                            l1b1_ready,
                            nm0,
                            nrows_n,
                            wcol_n,
                            0,
                            hidden,
                            K_L1,
                            N_TILE,
                            M_TILE,
                            l1_idx,
                            c0,
                        )
                        pre_c = tla.as_numeric(1)
                    tla.copy(
                        dst,
                        tla.tile_view(c_l0, tla.make_shape(rows_tc, N_TILE), c00),
                        tla.params.CopyL0C2DstParams(unit_flag=0b11),
                    )
                    tla.set_flag(l0c_free)

            # Close the wave: wait for the vector cores to finish the previous
            # wave before they are released onto this one.
            tla.sync_all()
        tla.wait_flag(l1a0_free)
        tla.wait_flag(l1a1_free)
        tla.wait_flag(l1b0_free)
        tla.wait_flag(l1b1_free)
        tla.wait_flag(l0a0_free)
        tla.wait_flag(l0a1_free)
        tla.wait_flag(l0b0_free)
        tla.wait_flag(l0b1_free)
    with tla.vector():
        sub_num = tla.arch.sub_block_num().to(tla.Int32)
        aiv = block * sub_num + tla.arch.sub_block_idx()
        naiv = nblocks * sub_num
        out_dtype = tla.Float16 if tla.const_expr(is_fp16) else tla.BFloat16
        rows = coff * cmp_ratio
        unroll = rows <= 8
        # The TH ring decode path writes every group to the row of its last
        # token and leaves the remaining rows zero.
        token_aligned = is_th and cmp_ratio == 2 and coff == 1 and cache_mode == 2 and not grad_enabled
        if tla.const_expr(fast_ok):
            out_free = tla.flag("out_free", tla.pipes.MTE3, tla.pipes.VECTOR)
            computed = tla.flag("computed", tla.pipes.VECTOR, tla.pipes.MTE3)
            tla.set_flag(out_free)
        tla.set_flag(rows_free)
        with tla.vec.func(mode="simt", thread_block_dim=threads):
            tid, _, _ = tla.arch.thread_idx()
            nthreads, _, _ = tla.arch.thread_block_dim()
            if tid < head_dim:
                ub_gamma[tid] = norm_weight[tid].to(tla.Float32)
            # Per-request control values are loaded by one thread per request
            # (in chunks of nthreads) and prefix-summed in UB while the cube
            # projects the first wave.
            for scan0 in tla.range(0, batch_size, nthreads):
                req = scan0 + tid
                if req < batch_size:
                    tb = req * seq_len
                    sl = seq_len
                    if tla.const_expr(is_th):
                        tb = cu_seqlens[req]
                        sl = cu_seqlens[req + 1] - tb
                    us = sl
                    if tla.const_expr(has_seqused):
                        us = seqused[req]
                    st = tla.Int32(0)
                    if tla.const_expr(has_startpos):
                        st = start_pos[req]
                    ub_meta[req] = tb
                    ub_meta[META + req] = sl
                    ub_meta[2 * META + req] = us
                    ub_meta[3 * META + req] = st
                    ub_meta[4 * META + req] = (st + us) // cmp_ratio - st // cmp_ratio
            tla.arch.sync_threads()
            if tid == 0:
                acc = tla.Int32(0)
                widest = tla.Int32(0)
                for bb in tla.range(0, batch_size, 1):
                    ub_meta[5 * META + bb] = acc
                    cnt_bb = ub_meta[4 * META + bb]
                    acc = acc + cnt_bb
                    widest = tla.max(widest, cnt_bb)
                ub_meta[6 * META] = acc
                ub_meta[6 * META + 1] = widest
            tla.arch.sync_threads()
            if tla.const_expr(fast_ok):
                if ub_meta[6 * META + 1] >= FAST_MIN:
                    # Staging for the batched path: ape as FP32 and the zero
                    # rows of the output buffer (only its even rows are ever
                    # read as zeros; the outputs go to the odd rows).
                    if tla.const_expr(has_ape):
                        for i_ape in tla.range(tid, rows_c * (N_TOTAL // 2), nthreads):
                            ub_ape[i_ape] = ape[i_ape].to(tla.Float32)
                    if tla.const_expr(token_aligned):
                        for i_zero in tla.range(tid, MAXG * CHUNKS * 64, nthreads):
                            ub_out1[(i_zero // (CHUNKS * 64)) * 2 * CHUNKS * 64 + i_zero % (CHUNKS * 64)] = tla.Float32(
                                0.0
                            ).to(fast_dtype)
        for wave in tla.range(0, n_waves, 1):
            # Wait until every cube core has projected this wave.
            tla.sync_all()
            wave_r0 = wave * wave_rows
            wave_r1 = wave_r0 + wave_rows
            if wave_r1 > tokens:
                wave_r1 = tokens
            n_simt = tla.Int32(0)
            if tla.const_expr(fast_ok):
                # Requests whose groups of this wave all read projected rows
                # (none from the state cache) take the batched path; the rest
                # are listed for the SIMT path below.
                count_max_f = ub_meta[6 * META + 1]
                # Short requests that share a wave (every request of a decode
                # batch does) are spread over disjoint sets of cores, as many
                # requests as the wave holds: no core then pays the per-request
                # handshakes of two requests, and none is left without a request
                # while others walk several. A request with many groups keeps
                # every core: there the per-request cost is negligible and the
                # SIMT path, which gathers per group, wants as few groups per
                # core as possible.
                cores_f = tla.Int32(1)
                cap_f = naiv
                if count_max_f * 2 <= naiv:
                    reqs_wave_f = wave_rows * batch_size // tokens
                    if reqs_wave_f > batch_size:
                        reqs_wave_f = batch_size
                    if reqs_wave_f < 1:
                        reqs_wave_f = tla.Int32(1)
                    cap_f = naiv // reqs_wave_f
                for _scale_f in tla.range_constexpr(7):
                    if cores_f * 2 <= count_max_f and cores_f * 2 <= cap_f and naiv % (cores_f * 2) == 0:
                        cores_f = cores_f * 2
                first_f = aiv % cores_f
                for b_f in tla.range(aiv // cores_f, batch_size, naiv // cores_f):
                    token_base_f = ub_meta[b_f]
                    seq_length_f = ub_meta[META + b_f]
                    used_f = ub_meta[2 * META + b_f]
                    start_f = ub_meta[3 * META + b_f]
                    base_f = ub_meta[5 * META + b_f]
                    g_start_f = start_f // cmp_ratio
                    g_end_f = (start_f + used_f) // cmp_ratio
                    lo_f = g_start_f
                    hi_f = g_start_f
                    num_lo_f = wave_r0 - token_base_f + start_f
                    if num_lo_f > 0:
                        lo_f = (num_lo_f + cmp_ratio) // cmp_ratio - 1
                        if lo_f < g_start_f:
                            lo_f = g_start_f
                    num_hi_f = wave_r1 - token_base_f + start_f
                    if num_hi_f >= 0:
                        hi_f = num_hi_f // cmp_ratio
                        if hi_f > g_end_f:
                            hi_f = g_end_f
                    count_w_f = hi_f - lo_f
                    n_g_f = tla.Int32(0)
                    # The decision is per request (every core sharing it takes
                    # the same path): the fewest groups a core gets must pay
                    # for the per-batch handshakes.
                    if lo_f * cmp_ratio >= start_f:
                        if count_w_f // cores_f >= FAST_MIN:
                            if first_f < count_w_f:
                                n_g_f = (count_w_f - first_f + cores_f - 1) // cores_f
                    write_start_f = start_f
                    if tla.const_expr(cache_mode == 2):
                        if start_f + used_f > block_size:
                            write_start_f = start_f + used_f - block_size
                    persist_lo_f = wave_r0 - token_base_f
                    if persist_lo_f < write_start_f - start_f:
                        persist_lo_f = write_start_f - start_f
                    if persist_lo_f < 0:
                        persist_lo_f = tla.Int32(0)
                    persist_hi_f = wave_r1 - token_base_f
                    if persist_hi_f > used_f:
                        persist_hi_f = used_f
                    ring_blk_f = tla.Int32(0)
                    if n_g_f > 0:
                        for nb_f in tla.range(0, n_g_f, MAXG):
                            bg_f = n_g_f - nb_f
                            if bg_f > MAXG:
                                bg_f = MAXG
                            g0_f = lo_f + first_f + nb_f * cores_f
                            row0_f = token_base_f + g0_f * cmp_ratio - start_f
                            # One strided MTE2 per run of blocks: ``bg_f``
                            # blocks of the ``rows_c`` contiguous rows of every
                            # group, ``cores_f`` groups apart, split where a
                            # block crosses the ring end (block ``jw_f``).
                            stride_f = cores_f * rows_c
                            span_f = (row0_f // RING_ROWS + 1) * RING_ROWS - row0_f
                            jw_f = span_f // stride_f
                            split_f = span_f - jw_f * stride_f
                            pre_f = jw_f
                            if split_f >= rows_c:
                                pre_f = jw_f + 1
                            if pre_f > bg_f:
                                pre_f = bg_f
                            cross_f = tla.Int32(0)
                            if jw_f < bg_f:
                                if split_f > 0:
                                    if split_f < rows_c:
                                        cross_f = tla.Int32(1)
                            post_f = bg_f - pre_f - cross_f
                            tla.wait_flag(rows_free)
                            # Destinations are pointer-offset views of the rows
                            # buffer: a tile_view at a non-zero row of a 2-D UB
                            # tensor does not land the copy where it says.
                            if pre_f > 0:
                                src_f = tla.make_tensor(
                                    proj.ptr + (row0_f % RING_ROWS) * N_TOTAL,
                                    tla.make_layout(
                                        tla.make_shape(pre_f, rows_c * N_TOTAL),
                                        tla.make_stride(stride_f * N_TOTAL, 1),
                                    ),
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        ub_stage_ptr,
                                        tla.make_layout(
                                            tla.make_shape(pre_f, rows_c * N_TOTAL),
                                            tla.make_stride(rows_c * N_TOTAL, 1),
                                        ),
                                    ),
                                    src_f,
                                )
                            if cross_f != 0:
                                # Block ``jw_f`` straddles the ring end: its
                                # rows before and after the end are two
                                # contiguous copies.
                                sa_f = tla.make_tensor(
                                    proj.ptr + ((row0_f + jw_f * stride_f) % RING_ROWS) * N_TOTAL,
                                    tla.make_layout(tla.make_shape(split_f, N_TOTAL), tla.make_stride(N_TOTAL, 1)),
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        ub_stage_ptr + jw_f * rows_c * N_TOTAL,
                                        tla.make_layout(tla.make_shape(split_f, N_TOTAL), tla.make_stride(N_TOTAL, 1)),
                                    ),
                                    sa_f,
                                )
                                sb_f = tla.make_tensor(
                                    proj.ptr,
                                    tla.make_layout(
                                        tla.make_shape(rows_c - split_f, N_TOTAL), tla.make_stride(N_TOTAL, 1)
                                    ),
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        ub_stage_ptr + (jw_f * rows_c + split_f) * N_TOTAL,
                                        tla.make_layout(
                                            tla.make_shape(rows_c - split_f, N_TOTAL), tla.make_stride(N_TOTAL, 1)
                                        ),
                                    ),
                                    sb_f,
                                )
                            if post_f > 0:
                                src_bf = tla.make_tensor(
                                    proj.ptr + ((row0_f + (pre_f + cross_f) * stride_f) % RING_ROWS) * N_TOTAL,
                                    tla.make_layout(
                                        tla.make_shape(post_f, rows_c * N_TOTAL),
                                        tla.make_stride(stride_f * N_TOTAL, 1),
                                    ),
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        ub_stage_ptr + (pre_f + cross_f) * rows_c * N_TOTAL,
                                        tla.make_layout(
                                            tla.make_shape(post_f, rows_c * N_TOTAL),
                                            tla.make_stride(rows_c * N_TOTAL, 1),
                                        ),
                                    ),
                                    src_bf,
                                )
                            tla.set_flag(rows_ready)
                            tla.wait_flag(out_free)
                            tla.wait_flag(rows_ready)
                            with tla.vec.func(mode="simd"):
                                tla.local_mem_bar(tla.params.MemType.SCALAR_ALL, tla.params.MemType.VEC_ALL)
                                full = tla.create_mask(dtype=tla.Float32, pattern=tla.mask.ALL)
                                one, _ = tla.update_mask(1, dtype=tla.Float32)
                                mask128, _ = tla.update_mask(128, dtype=fast_dtype)
                                broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                to_bf16 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                )
                                to_f32 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    round_mode=tla.params.RoundMode.CAST_NONE,
                                    sat_mode=tla.params.SatMode.UNKNOWN,
                                )
                                for j in tla.range(0, bg_f, 1):
                                    base_j = j * rows_c * n_total
                                    row_k_j = base_j // 64
                                    row_s_j = (base_j + coff_dim) // 64
                                    row_n_j = n_total // 64
                                    pr = []
                                    part = []
                                    for cs in tla.range_constexpr(0, CHUNKS, stage_c):
                                        s_v = []
                                        k_v = []
                                        for r in tla.range_constexpr(rows_c):
                                            for c in tla.range_constexpr(cs, cs + stage_c):
                                                k_v = k_v + [
                                                    tla.tile_view(
                                                        ub_rows64,
                                                        tla.make_shape(1, 64),
                                                        tla.make_coord(row_k_j + r * row_n_j + c, 0),
                                                    ).load()
                                                ]
                                                s_c = tla.tile_view(
                                                    ub_rows64,
                                                    tla.make_shape(1, 64),
                                                    tla.make_coord(row_s_j + r * row_n_j + c, 0),
                                                ).load()
                                                if tla.const_expr(has_ape):
                                                    s_c = tla.add(
                                                        s_c,
                                                        tla.tile_view(
                                                            ub_ape64,
                                                            tla.make_shape(1, 64),
                                                            tla.make_coord(r * CHUNKS + c, 0),
                                                        ).load(),
                                                    )
                                                s_v = s_v + [s_c]
                                        for cc in tla.range_constexpr(stage_c):
                                            mx_c = s_v[cc]
                                            for r in tla.range_constexpr(1, rows_c):
                                                mx_c = tla.max(mx_c, s_v[r * stage_c + cc])
                                            tot_c = tla.exp(tla.sub(s_v[cc], mx_c))
                                            acc_c = tla.mul(k_v[cc], tot_c)
                                            for r in tla.range_constexpr(1, rows_c):
                                                e_r = tla.exp(tla.sub(s_v[r * stage_c + cc], mx_c))
                                                tot_c = tla.add(tot_c, e_r)
                                                acc_c = tla.add(acc_c, tla.mul(k_v[r * stage_c + cc], e_r))
                                            pr_c = tla.div(acc_c, tot_c)
                                            if tla.const_expr(not is_fp16):
                                                pr_c = pr_c.to(tla.BFloat16, to_bf16, mask=full).to(
                                                    tla.Float32, to_f32, mask=mask128
                                                )
                                            pr = pr + [pr_c]
                                            sq = tla.mul(pr_c, pr_c)
                                            part = part + [sq.reduce(tla.ReductionOp.ADD, mask=full)]
                                            if tla.const_expr(grad_enabled):
                                                # Column chunk ``cc`` of every row: the
                                                # normalized score and the kv value.
                                                for r in tla.range_constexpr(rows_c):
                                                    tla.tile_view(
                                                        ub_aux64,
                                                        tla.make_shape(1, 64),
                                                        tla.make_coord((j * rows_c + r) * CHUNKS + cs + cc, 0),
                                                    ).store(
                                                        tla.div(tla.exp(tla.sub(s_v[r * stage_c + cc], mx_c)), tot_c)
                                                    )
                                                    tla.tile_view(
                                                        ub_aux64,
                                                        tla.make_shape(1, 64),
                                                        tla.make_coord(
                                                            MAXG * rows_c * CHUNKS
                                                            + (j * rows_c + r) * CHUNKS
                                                            + cs
                                                            + cc,
                                                            0,
                                                        ),
                                                    ).store(k_v[r * stage_c + cc])
                                    tot = part[0]
                                    for c in tla.range_constexpr(1, CHUNKS):
                                        tot = tla.add(tot, part[c], mask=one)
                                    mean_sq = tla.div(tot, tla.Float32(float(CHUNKS * 64)))
                                    inv = tla.div(
                                        tla.full(1.0, tla.Float32, mask=one),
                                        tla.sqrt(tla.add(mean_sq, tla.Float32(1.0e-6))),
                                    )
                                    tla.tile_view(ub_inv, tla.make_shape(1, 64), tla.make_coord(0, 0)).store(inv)
                                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                                    inv_b = tla.tile_view(ub_inv, tla.make_shape(1, 64), tla.make_coord(0, 0)).load(
                                        params=broadcast
                                    )
                                    for c in tla.range_constexpr(CHUNKS):
                                        nrm = tla.mul(
                                            tla.mul(pr[c], inv_b),
                                            tla.tile_view(
                                                ub_gamma64, tla.make_shape(1, 64), tla.make_coord(c, 0)
                                            ).load(),
                                        )
                                        nb = nrm.to(fast_dtype, to_bf16, mask=full)
                                        packed, _ = tla.deinterleave(nb, nb)
                                        tla.tile_view(
                                            ub_out64,
                                            tla.make_shape(1, 64),
                                            tla.make_coord((2 * j + 1) * CHUNKS + c, 0),
                                        ).store(packed)
                            tla.set_flag(computed)
                            tla.wait_flag(computed)
                            out_row0_f = base_f + g0_f - g_start_f
                            out_stride_f = cores_f * head_dim
                            if tla.const_expr(not is_th):
                                out_row0_f = b_f * ((seq_length_f + cmp_ratio - 1) // cmp_ratio) + g0_f - g_start_f
                            if tla.const_expr(token_aligned):
                                out_row0_f = token_base_f + (g0_f + 1) * cmp_ratio - 1 - start_f
                                out_stride_f = cores_f * cmp_ratio * head_dim
                            if tla.const_expr(token_aligned):
                                # One MTE3 writes the [zero, output] row pairs.
                                dst_f = tla.make_tensor(
                                    cmp_kv.ptr + (out_row0_f - 1) * head_dim,
                                    tla.make_layout(
                                        tla.make_shape(bg_f, 2 * head_dim),
                                        tla.make_stride(cores_f * cmp_ratio * head_dim, 1),
                                    ),
                                )
                                tla.copy(
                                    dst_f,
                                    tla.tile_view(ub_out_p, tla.make_shape(bg_f, 2 * head_dim), tla.make_coord(0, 0)),
                                )
                            else:
                                dst_f = tla.make_tensor(
                                    cmp_kv.ptr + out_row0_f * head_dim,
                                    tla.make_layout(tla.make_shape(bg_f, head_dim), tla.make_stride(out_stride_f, 1)),
                                )
                                tla.copy(
                                    dst_f,
                                    tla.tile_view(ub_out_o, tla.make_shape(bg_f, head_dim), tla.make_coord(0, 0)),
                                )
                            if tla.const_expr(grad_enabled):
                                # Both aux outputs: ``rows_c`` rows per group at the
                                # group's output row, every ``cores_f``-th group.
                                aux_off_f = out_row0_f * rows_c * head_dim
                                aux_stride_f = cores_f * rows_c * head_dim
                                tla.copy(
                                    tla.make_tensor(
                                        softmax_score.ptr + aux_off_f,
                                        tla.make_layout(
                                            tla.make_shape(bg_f, rows_c * head_dim), tla.make_stride(aux_stride_f, 1)
                                        ),
                                    ),
                                    tla.make_tensor(
                                        ub_aux_ptr,
                                        tla.make_layout(
                                            tla.make_shape(bg_f, rows_c * head_dim),
                                            tla.make_stride(rows_c * head_dim, 1),
                                        ),
                                    ),
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        kv_out.ptr + aux_off_f,
                                        tla.make_layout(
                                            tla.make_shape(bg_f, rows_c * head_dim), tla.make_stride(aux_stride_f, 1)
                                        ),
                                    ),
                                    tla.make_tensor(
                                        ub_aux_ptr + MAXG * rows_c * head_dim,
                                        tla.make_layout(
                                            tla.make_shape(bg_f, rows_c * head_dim),
                                            tla.make_stride(rows_c * head_dim, 1),
                                        ),
                                    ),
                                )
                            tla.set_flag(out_free)
                            if tla.const_expr(token_aligned):
                                last_here_f = tla.Int32(0)
                                if g0_f + (bg_f - 1) * cores_f == g_end_f - 1:
                                    last_here_f = tla.Int32(1)
                                if last_here_f != 0:
                                    if seq_length_f > g_end_f * cmp_ratio - start_f:
                                        # Rows after the last output row of the request stay zero.
                                        with tla.vec.func(mode="simt", thread_block_dim=threads):
                                            tid_z, _, _ = tla.arch.thread_idx()
                                            nthreads_z, _, _ = tla.arch.thread_block_dim()
                                            for i_z in tla.range(
                                                tid_z + (g_end_f * cmp_ratio - start_f) * head_dim,
                                                seq_length_f * head_dim,
                                                nthreads_z,
                                            ):
                                                cmp_kv[token_base_f * head_dim + i_z] = tla.Float32(0.0).to(out_dtype)
                            persist_here_f = tla.Int32(0)
                            if persist_hi_f > persist_lo_f:
                                if (g0_f + (bg_f - 1) * cores_f) * cmp_ratio + rows_c - 1 >= persist_lo_f + start_f:
                                    persist_here_f = tla.Int32(1)
                            if persist_here_f != 0:
                                # The new tokens of this batch's groups that fall
                                # in the write window are persisted from UB.
                                if tla.const_expr(cache_mode == 2):
                                    ring_blk_f = state_block_table[b_f]
                                with tla.vec.func(mode="simt", thread_block_dim=threads):
                                    tid_w, _, _ = tla.arch.thread_idx()
                                    nthreads_w, _, _ = tla.arch.thread_block_dim()
                                    for j in tla.range(0, bg_f, 1):
                                        for r in tla.range_constexpr(rows_c):
                                            rel_w = (g0_f + j * cores_f) * cmp_ratio + r - start_f
                                            if rel_w >= persist_lo_f:
                                                if rel_w < persist_hi_f:
                                                    pos_w = start_f + rel_w
                                                    ws_w = (j * rows_c + r) * n_total
                                                    blk_w = tla.Int32(0)
                                                    safe_w = tla.Int32(1)
                                                    if tla.const_expr(cache_mode == 2):
                                                        blk_w = ring_blk_f
                                                        if pos_w < write_start_f:
                                                            safe_w = tla.Int32(0)
                                                        if start_f + used_f > block_size:
                                                            if (
                                                                pos_w - g_start_f * cmp_ratio
                                                            ) % block_size < start_f % cmp_ratio:
                                                                safe_w = tla.Int32(0)
                                                    else:
                                                        blk_idx_w = pos_w // block_size
                                                        if blk_idx_w < table_stride:
                                                            blk_w = state_block_table[b_f * table_stride + blk_idx_w]
                                                        if blk_w == 0:
                                                            safe_w = tla.Int32(0)
                                                    if safe_w != 0:
                                                        for idx_w in tla.range(tid_w, coff_dim, nthreads_w):
                                                            kv_w = ub_rows[ws_w + idx_w]
                                                            score_w = ub_rows[ws_w + coff_dim + idx_w]
                                                            if tla.const_expr(has_ape):
                                                                score_w = (
                                                                    score_w
                                                                    + ub_ape[(pos_w % cmp_ratio) * coff_dim + idx_w]
                                                                )
                                                            st_off_w = (
                                                                blk_w * stride0 + (pos_w % block_size) * n_total + idx_w
                                                            )
                                                            state_cache[st_off_w] = kv_w
                                                            state_cache[st_off_w + coff_dim] = score_w
                            tla.set_flag(rows_free)
                        # The write window behind the last complete group of the
                        # wave belongs to no batch: the request's trailing tokens
                        # (a last group that is not complete) or the rows of the
                        # group that ends in the next wave, which that wave's
                        # window no longer covers. The request's first core
                        # gathers them into the freed window and persists them.
                        tail_lo_f = hi_f * cmp_ratio - start_f
                        if tail_lo_f < persist_lo_f:
                            tail_lo_f = persist_lo_f
                        if first_f == 0:
                            if persist_hi_f > tail_lo_f:
                                _stage_range(
                                    proj,
                                    ub_stage2,
                                    rows_free,
                                    rows_ready,
                                    0,
                                    RING_ROWS,
                                    N_TOTAL,
                                    token_base_f + tail_lo_f,
                                    persist_hi_f - tail_lo_f,
                                    0,
                                    1,
                                    0,
                                    N_TOTAL,
                                )
                                _persist_rows(
                                    ub_stage,
                                    persist_out,
                                    persist_done,
                                    state_cache,
                                    state_block_table,
                                    ape,
                                    token_base_f + tail_lo_f,
                                    persist_hi_f - tail_lo_f,
                                    token_base_f + tail_lo_f,
                                    token_base_f,
                                    start_f,
                                    used_f,
                                    write_start_f,
                                    g_start_f,
                                    b_f,
                                    coff_dim,
                                    N_TOTAL,
                                    block_size,
                                    cmp_ratio,
                                    cache_mode,
                                    has_ape,
                                    stride0,
                                    table_stride,
                                    threads,
                                )
                                tla.set_flag(rows_free)
                        if tla.const_expr(cache_mode == 2):
                            if start_f + used_f > block_size:
                                # A ring that wraps inside this call: the slots of
                                # the prefix group's rows that the write window
                                # reaches are rewritten after that group's reads,
                                # by its first core, inside this wave.
                                if first_f == 0:
                                    if persist_hi_f > persist_lo_f:
                                        if start_f % cmp_ratio > 0:
                                            _rewrite_prefix(
                                                proj,
                                                ub_stage2,
                                                ub_stage,
                                                state_cache,
                                                state_block_table,
                                                ape,
                                                rows_free,
                                                rows_ready,
                                                0,
                                                g_start_f,
                                                start_f,
                                                token_base_f,
                                                persist_lo_f,
                                                persist_hi_f,
                                                write_start_f,
                                                b_f,
                                                coff_dim,
                                                N_TOTAL,
                                                block_size,
                                                cmp_ratio,
                                                has_ape,
                                                stride0,
                                                RING_ROWS,
                                                threads,
                                                STAGE_ROWS,
                                            )
                    else:
                        ub_list[n_simt] = b_f
                        n_simt = n_simt + 1
            # ---- SIMT path ----
            # Work dealing: ``cores_per_batch`` vector cores share each request
            # and take every ``cores_per_batch``-th group of it; the rest of the
            # cores take other requests. One long request gets every core, a batch
            # of short requests spreads over the device without any core paying
            # the per-request overhead for requests it has no group in.
            # ``cores_per_batch`` must divide the vector core count exactly: the
            # request stride is derived from it, and a remainder would hand the
            # same groups to two cores. Like the batched path, no more cores
            # share a request than leave every request of a wave its own cores.
            count_max = ub_meta[6 * META + 1]
            cores_per_batch = tla.Int32(1)
            cap = naiv
            if count_max * 2 <= naiv:
                reqs_wave = wave_rows * batch_size // tokens
                if reqs_wave > batch_size:
                    reqs_wave = batch_size
                if reqs_wave < 1:
                    reqs_wave = tla.Int32(1)
                cap = naiv // reqs_wave
            for _scale in tla.range_constexpr(7):
                if (
                    cores_per_batch * 2 <= count_max
                    and cores_per_batch * 2 <= cap
                    and naiv % (cores_per_batch * 2) == 0
                ):
                    cores_per_batch = cores_per_batch * 2
            first = aiv % cores_per_batch
            b_lo = aiv // cores_per_batch
            b_hi = batch_size
            b_step2 = naiv // cores_per_batch
            if tla.const_expr(fast_ok):
                b_lo = tla.Int32(0)
                b_hi = n_simt
                b_step2 = tla.Int32(1)
            # Whether the staging window holds rows that still owe a rows_free credit.
            held = tla.Int32(0)
            for b_i in tla.range(b_lo, b_hi, b_step2):
                b = b_i
                if tla.const_expr(fast_ok):
                    b = ub_list[b_i]
                token_base = ub_meta[b]
                seq_length = ub_meta[META + b]
                used = ub_meta[2 * META + b]
                start = ub_meta[3 * META + b]
                count = ub_meta[4 * META + b]
                base = ub_meta[5 * META + b]
                g_start = start // cmp_ratio
                g_end = (start + used) // cmp_ratio
                comp_per_batch = (seq_length + cmp_ratio - 1) // cmp_ratio
                # Groups of this request whose last token lies in the wave
                # (group g ends at token_base + (g + 1) * cmp_ratio - 1 - start):
                # the first one is the smallest g with (g + 1) * cmp_ratio >= num_lo + 1.
                lo = g_start
                hi = g_start
                num_lo = wave_r0 - token_base + start
                if num_lo > 0:
                    lo = (num_lo + cmp_ratio) // cmp_ratio - 1
                    if lo < g_start:
                        lo = g_start
                num_hi = wave_r1 - token_base + start
                if num_hi >= 0:
                    hi = num_hi // cmp_ratio
                    if hi > g_end:
                        hi = g_end
                count_w = hi - lo
                # Write window of the request in this wave, as token rows.
                write_start = start
                if tla.const_expr(cache_mode == 2):
                    # A ring that wraps inside this call keeps only the last
                    # ``block_size`` positions.
                    if start + used > block_size:
                        write_start = start + used - block_size
                persist_lo = wave_r0 - token_base
                if persist_lo < write_start - start:
                    persist_lo = write_start - start
                if persist_lo < 0:
                    persist_lo = tla.Int32(0)
                persist_hi = wave_r1 - token_base
                if persist_hi > used:
                    persist_hi = used
                p_lo_row = token_base + persist_lo
                p_hi_row = token_base + persist_hi
                win_lo = tla.Int32(0)
                win_rows = tla.Int32(0)
                # This core's slice of the write range: contiguous rows, the
                # cores sharing the request take consecutive slices.
                ps_lo = p_lo_row
                ps_hi = p_lo_row
                if persist_hi > persist_lo:
                    rpc0 = (p_hi_row - p_lo_row + cores_per_batch - 1) // cores_per_batch
                    ps_lo = p_lo_row + first * rpc0
                    ps_hi = ps_lo + rpc0
                    if ps_hi > p_hi_row:
                        ps_hi = p_hi_row
                n_groups_core = tla.Int32(0)
                if count_w > first:
                    n_groups_core = (count_w - first + cores_per_batch - 1) // cores_per_batch
                if tla.const_expr(token_aligned):
                    # Rows of a request without a complete group stay zero;
                    # cleared once, in the first wave, by its first core.
                    if count == 0:
                        if wave == 0:
                            if first == 0:
                                with tla.vec.func(mode="simt", thread_block_dim=threads):
                                    tid_z0, _, _ = tla.arch.thread_idx()
                                    nthreads_z0, _, _ = tla.arch.thread_block_dim()
                                    for z0 in tla.range(tid_z0, seq_length * head_dim, nthreads_z0):
                                        cmp_kv[token_base * head_dim + z0] = tla.Float32(0.0).to(out_dtype)
                for g_local in tla.range(first, count_w, cores_per_batch):
                    g = lo + g_local
                    # Projected rows of the group, as token rows [pr_lo_row, pr_hi_row):
                    # positions below ``start`` come from the cache, the absent
                    # rows of the first coff-2 group are never read.
                    pr_first_pos = g * cmp_ratio
                    if tla.const_expr(coff == 2):
                        pr_first_pos = (g - 1) * cmp_ratio
                    pr_lo_pos = pr_first_pos
                    if start > pr_lo_pos:
                        pr_lo_pos = start
                    pr_lo_row = token_base + pr_lo_pos - start
                    pr_hi_row = token_base + (g + 1) * cmp_ratio - start
                    if tla.const_expr(rows <= STAGE_ROWS):
                        # The whole group fits the window: consecutive groups of
                        # the request share one gather while they fit in it. The
                        # first gather spans this core's groups and its slice of
                        # the write range (no more), so decode gathers little.
                        if g_local == first:
                            # The window spans exactly what this core's groups
                            # and its persist slice need (and what fits): later
                            # groups extend it while they stay inside STAGE_ROWS.
                            w_lo = pr_lo_row
                            w_hi = pr_hi_row
                            if ps_hi > ps_lo:
                                w_lo_s = w_lo
                                if ps_lo < w_lo_s:
                                    w_lo_s = ps_lo
                                w_hi_s = w_hi
                                if ps_hi > w_hi_s:
                                    w_hi_s = ps_hi
                                if w_hi_s - w_lo_s <= STAGE_ROWS:
                                    w_lo = w_lo_s
                                    w_hi = w_hi_s
                            more_g = tla.Int32(1)
                            for g2_idx in tla.range(1, n_groups_core, 1):
                                if more_g != 0:
                                    pr_hi2 = token_base + (g + g2_idx * cores_per_batch + 1) * cmp_ratio - start
                                    if pr_hi2 - w_lo <= STAGE_ROWS:
                                        w_hi = pr_hi2
                                    else:
                                        more_g = tla.Int32(0)
                            held = _stage_range(
                                proj,
                                ub_stage2,
                                rows_free,
                                rows_ready,
                                held,
                                RING_ROWS,
                                N_TOTAL,
                                w_lo,
                                w_hi - w_lo,
                                0,
                                1,
                                0,
                                N_TOTAL,
                            )
                            win_lo = w_lo
                            win_rows = w_hi - w_lo
                        else:
                            need = tla.Int32(0)
                            if pr_lo_row < win_lo:
                                need = tla.Int32(1)
                            if pr_hi_row > win_lo + win_rows:
                                need = tla.Int32(1)
                            if need != 0:
                                w_hi = pr_hi_row
                                more_g = tla.Int32(1)
                                for g3_idx in tla.range(1, n_groups_core, 1):
                                    if more_g != 0:
                                        pr_hi3 = token_base + (g + g3_idx * cores_per_batch + 1) * cmp_ratio - start
                                        if pr_hi3 - pr_lo_row <= STAGE_ROWS:
                                            w_hi = pr_hi3
                                        else:
                                            more_g = tla.Int32(0)
                                held = _stage_range(
                                    proj,
                                    ub_stage2,
                                    rows_free,
                                    rows_ready,
                                    held,
                                    RING_ROWS,
                                    N_TOTAL,
                                    pr_lo_row,
                                    w_hi - pr_lo_row,
                                    0,
                                    1,
                                    0,
                                    N_TOTAL,
                                )
                                win_lo = pr_lo_row
                                win_rows = w_hi - pr_lo_row
                        # Token row t of the group lives at UB row t - win_lo.
                        wbase = token_base - start - win_lo
                        with tla.vec.func(mode="simt", thread_block_dim=threads):
                            tid_g, _, _ = tla.arch.thread_idx()
                            nthreads_g, _, _ = tla.arch.thread_block_dim()
                            warp_size_g = tla.arch.warpsize()
                            g_rel = g - g_start
                            out_row = b * comp_per_batch + g_rel
                            if tla.const_expr(is_th):
                                if tla.const_expr(token_aligned):
                                    out_row = token_base + (g + 1) * cmp_ratio - 1 - start
                                else:
                                    out_row = base + g_rel
                            out_base = out_row * head_dim
                            aux_base = out_row * rows * head_dim
                            if tla.const_expr(token_aligned):
                                # Each group owns the rows up to its output row; with
                                # one channel per thread every thread zeroes exactly
                                # the column it later writes, so no barrier is needed.
                                z_lo = (g * cmp_ratio - start) * head_dim
                                if g == g_start:
                                    z_lo = tla.Int32(0)
                                z_hi = ((g + 1) * cmp_ratio - start) * head_dim
                                if g == g_start + count - 1:
                                    z_hi = seq_length * head_dim
                                else:
                                    # The group's own output row is written below.
                                    z_hi = z_hi - head_dim
                                for z in tla.range(tid_g + z_lo, z_hi, nthreads_g):
                                    cmp_kv[token_base * head_dim + z] = tla.Float32(0.0).to(out_dtype)

                            # One channel per thread: softmax over the rows of the
                            # group, then the weighted KV pool. The thread count
                            # equals D, so the channel loop has one iteration and
                            # is expanded.
                            pooled_out = tla.Float32(0.0)
                            for _c in tla.range_constexpr(1):
                                c_pool = tid_g
                                sum_exp = tla.Float32(0.0)
                                sum_weighted = tla.Float32(0.0)
                                max_value = tla.Float32(-3.4e38)
                                if tla.const_expr(unroll):
                                    # Fast path: no row of the group comes from the
                                    # state cache, so the row loads carry no branch.
                                    # That is every group except the ones whose first
                                    # row precedes ``start`` (and the absent rows of
                                    # the first group when coff is 2).
                                    use_ws = tla.Int32(1)
                                    pos_first = g * cmp_ratio
                                    if tla.const_expr(coff == 2):
                                        pos_first = (g - 1) * cmp_ratio
                                        if g == 0:
                                            use_ws = tla.Int32(0)
                                    if pos_first < start:
                                        use_ws = tla.Int32(0)
                                    if use_ws != 0:
                                        for r in tla.range_constexpr(rows):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = c_pool
                                            if tla.const_expr(coff == 2):
                                                chunk_r = c_pool + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                            s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                            if tla.const_expr(has_ape):
                                                s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            max_value = tla.max(max_value, s_r)
                                        for r in tla.range_constexpr(rows):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = c_pool
                                            if tla.const_expr(coff == 2):
                                                chunk_r = c_pool + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                            s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                            k_r = ub_stage[(wbase + pos_r) * N_TOTAL + chunk_r]
                                            if tla.const_expr(has_ape):
                                                s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            e_r = tla.exp(s_r - max_value)
                                            sum_exp = sum_exp + e_r
                                            sum_weighted = sum_weighted + k_r * e_r
                                            if tla.const_expr(grad_enabled):
                                                aux_idx = aux_base + r * head_dim + c_pool
                                                softmax_score[aux_idx] = e_r
                                                kv_out[aux_idx] = k_r
                                    else:
                                        # General path: rows before ``start`` come from the
                                        # state cache; a branch per row.

                                        for r in tla.range_constexpr(rows):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = c_pool
                                            if tla.const_expr(coff == 2):
                                                chunk_r = c_pool + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                            s_r = tla.Float32(0.0)
                                            if tla.const_expr(coff == 2 and r % 2 == 0):
                                                absent_r = tla.Int32(0)
                                                if g == 0:
                                                    absent_r = tla.Int32(1)
                                                if absent_r != 0:
                                                    s_r = tla.Float32(-2.0e38)
                                                else:
                                                    if pos_r < start:
                                                        blk_r = tla.Int32(0)
                                                        if tla.const_expr(cache_mode == 2):
                                                            blk_r = state_block_table[b]
                                                        else:
                                                            blk_idx_r = pos_r // block_size
                                                            if blk_idx_r < table_stride:
                                                                blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                        st_r = (
                                                            blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                        )
                                                        s_r = state_cache[st_r + coff_dim]
                                                    else:
                                                        s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                                        if tla.const_expr(has_ape):
                                                            s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            else:
                                                if pos_r < start:
                                                    blk_r = tla.Int32(0)
                                                    if tla.const_expr(cache_mode == 2):
                                                        blk_r = state_block_table[b]
                                                    else:
                                                        blk_idx_r = pos_r // block_size
                                                        if blk_idx_r < table_stride:
                                                            blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                    st_r = blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                    s_r = state_cache[st_r + coff_dim]
                                                else:
                                                    s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                                    if tla.const_expr(has_ape):
                                                        s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            max_value = tla.max(max_value, s_r)
                                        for r in tla.range_constexpr(rows):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = c_pool
                                            if tla.const_expr(coff == 2):
                                                chunk_r = c_pool + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                            s_r = tla.Float32(0.0)
                                            k_r = tla.Float32(0.0)
                                            if tla.const_expr(coff == 2 and r % 2 == 0):
                                                absent_r = tla.Int32(0)
                                                if g == 0:
                                                    absent_r = tla.Int32(1)
                                                if absent_r != 0:
                                                    s_r = tla.Float32(-2.0e38)
                                                else:
                                                    if pos_r < start:
                                                        blk_r = tla.Int32(0)
                                                        if tla.const_expr(cache_mode == 2):
                                                            blk_r = state_block_table[b]
                                                        else:
                                                            blk_idx_r = pos_r // block_size
                                                            if blk_idx_r < table_stride:
                                                                blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                        st_r = (
                                                            blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                        )
                                                        s_r = state_cache[st_r + coff_dim]
                                                        k_r = state_cache[st_r]
                                                    else:
                                                        s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                                        k_r = ub_stage[(wbase + pos_r) * N_TOTAL + chunk_r]
                                                        if tla.const_expr(has_ape):
                                                            s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            else:
                                                if pos_r < start:
                                                    blk_r = tla.Int32(0)
                                                    if tla.const_expr(cache_mode == 2):
                                                        blk_r = state_block_table[b]
                                                    else:
                                                        blk_idx_r = pos_r // block_size
                                                        if blk_idx_r < table_stride:
                                                            blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                    st_r = blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                    s_r = state_cache[st_r + coff_dim]
                                                    k_r = state_cache[st_r]
                                                else:
                                                    s_r = ub_stage[(wbase + pos_r) * N_TOTAL + coff_dim + chunk_r]
                                                    k_r = ub_stage[(wbase + pos_r) * N_TOTAL + chunk_r]
                                                    if tla.const_expr(has_ape):
                                                        s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            e_r = tla.exp(s_r - max_value)
                                            sum_exp = sum_exp + e_r
                                            sum_weighted = sum_weighted + k_r * e_r
                                            if tla.const_expr(grad_enabled):
                                                aux_idx = aux_base + r * head_dim + c_pool
                                                softmax_score[aux_idx] = e_r
                                                kv_out[aux_idx] = k_r
                                else:
                                    for r_max in tla.range(0, rows, 1):
                                        pos = g * cmp_ratio + r_max
                                        chunk_off = c_pool
                                        absent = tla.Int32(0)
                                        if tla.const_expr(coff == 2):
                                            half = r_max // 2
                                            chunk_off = c_pool + (r_max % 2) * head_dim
                                            if (r_max % 2) == 0:
                                                if g == 0:
                                                    absent = tla.Int32(1)
                                                else:
                                                    pos = (g - 1) * cmp_ratio + half
                                            else:
                                                pos = g * cmp_ratio + half
                                        s_val = tla.Float32(0.0)
                                        if absent != 0:
                                            s_val = tla.Float32(-2.0e38)
                                        else:
                                            if pos < start:
                                                blk_id = tla.Int32(0)
                                                if tla.const_expr(cache_mode == 2):
                                                    blk_id = state_block_table[b]
                                                else:
                                                    blk_idx = pos // block_size
                                                    if blk_idx < table_stride:
                                                        blk_id = state_block_table[b * table_stride + blk_idx]
                                                st_base = blk_id * stride0 + (pos % block_size) * n_total + chunk_off
                                                s_val = state_cache[st_base + coff_dim]
                                            else:
                                                s_val = ub_stage[(wbase + pos) * N_TOTAL + coff_dim + chunk_off]
                                                if tla.const_expr(has_ape):
                                                    s_val = s_val + ape[(pos % cmp_ratio) * coff_dim + chunk_off]
                                        if s_val > max_value:
                                            max_value = s_val
                                    for r_sum in tla.range(0, rows, 1):
                                        pos_k = g * cmp_ratio + r_sum
                                        chunk_k = c_pool
                                        absent_k = tla.Int32(0)
                                        if tla.const_expr(coff == 2):
                                            half_k = r_sum // 2
                                            chunk_k = c_pool + (r_sum % 2) * head_dim
                                            if (r_sum % 2) == 0:
                                                if g == 0:
                                                    absent_k = tla.Int32(1)
                                                else:
                                                    pos_k = (g - 1) * cmp_ratio + half_k
                                            else:
                                                pos_k = g * cmp_ratio + half_k
                                        s_k = tla.Float32(0.0)
                                        k_val = tla.Float32(0.0)
                                        if absent_k != 0:
                                            s_k = tla.Float32(-2.0e38)
                                        else:
                                            if pos_k < start:
                                                blk_k = tla.Int32(0)
                                                if tla.const_expr(cache_mode == 2):
                                                    blk_k = state_block_table[b]
                                                else:
                                                    blk_idx_k = pos_k // block_size
                                                    if blk_idx_k < table_stride:
                                                        blk_k = state_block_table[b * table_stride + blk_idx_k]
                                                st_base_k = blk_k * stride0 + (pos_k % block_size) * n_total + chunk_k
                                                k_val = state_cache[st_base_k]
                                                s_k = state_cache[st_base_k + coff_dim]
                                            else:
                                                s_k = ub_stage[(wbase + pos_k) * N_TOTAL + coff_dim + chunk_k]
                                                k_val = ub_stage[(wbase + pos_k) * N_TOTAL + chunk_k]
                                                if tla.const_expr(has_ape):
                                                    s_k = s_k + ape[(pos_k % cmp_ratio) * coff_dim + chunk_k]
                                        e_k = tla.exp(s_k - max_value)
                                        sum_exp = sum_exp + e_k
                                        sum_weighted = sum_weighted + k_val * e_k
                                        if tla.const_expr(grad_enabled):
                                            aux_idx = aux_base + r_sum * head_dim + c_pool
                                            softmax_score[aux_idx] = e_k
                                            kv_out[aux_idx] = k_val
                                if tla.const_expr(grad_enabled):
                                    for r_aux in tla.range(0, rows, 1):
                                        aux_norm_idx = aux_base + r_aux * head_dim + c_pool
                                        softmax_score[aux_norm_idx] = softmax_score[aux_norm_idx] / sum_exp
                                pooled = sum_weighted / sum_exp
                                if tla.const_expr(not is_fp16):
                                    pooled = pooled.to(tla.BFloat16).to(tla.Float32)
                                pooled_out = pooled

                            # Full-row FP32 RMSNorm: warp reductions meet in UB and
                            # the first warp reduces the per-warp sums again.
                            partial = pooled_out * pooled_out
                            warp_sum = tla.arch.warp_reduce_sync(partial, "add")
                            if tid_g % warp_size_g == 0:
                                ub_part[tid_g // warp_size_g] = warp_sum
                            tla.arch.sync_threads()
                            if tid_g < warp_size_g:
                                lane_sum = tla.Float32(0.0)
                                if tid_g < nthreads_g // warp_size_g:
                                    lane_sum = ub_part[tid_g]
                                total_sq = tla.arch.warp_reduce_sync(lane_sum, "add")
                                if tid_g == 0:
                                    mean_sq = total_sq / head_dim.to(tla.Float32)
                                    ub_scalar[0] = tla.Float32(1.0) / tla.sqrt(mean_sq + tla.Float32(1.0e-6))
                            tla.arch.sync_threads()
                            inv_rms = ub_scalar[0]
                            for c_out in tla.range(tid_g, head_dim, nthreads_g):
                                norm_val = pooled_out * inv_rms * ub_gamma[c_out]
                                cmp_kv[out_base + c_out] = norm_val.to(out_dtype)
                    else:
                        # The group is wider than the window: its rows are gathered
                        # in chunks of STAGE_ROWS / 2 rows, two chunks resident
                        # at a time (UB row = row index - chunk start), and the
                        # running max / sums live in ub_acc. Every
                        # chunk is gathered once: its max is taken over the rows
                        # in UB, the running sums are rescaled to it and the
                        # weighted sum of the chunk is added (the final max is
                        # the max of the chunk maxima, so this is the plain
                        # softmax). Only the grad outputs, which need the final
                        # max, walk the chunks a second time.
                        g_rel = g - g_start
                        out_row = b * comp_per_batch + g_rel
                        if tla.const_expr(is_th):
                            out_row = base + g_rel
                        out_base = out_row * head_dim
                        aux_base = out_row * rows * head_dim
                        with tla.vec.func(mode="simt", thread_block_dim=threads):
                            tid_i, _, _ = tla.arch.thread_idx()
                            ub_acc[tid_i] = tla.Float32(-3.4e38)
                            ub_acc[threads + tid_i] = tla.Float32(0.0)
                            ub_acc[2 * threads + tid_i] = tla.Float32(0.0)
                        passes_c = 2 if grad_enabled else 1
                        half_c = STAGE_ROWS // 2
                        nchunks_c = (rows + half_c - 1) // half_c
                        for pass_c in tla.range_constexpr(passes_c):
                            # Two half-size windows: chunk ci + 1 is gathered
                            # while chunk ci is read, so only the first gather's
                            # latency is exposed. One extra ``rows_free`` credit
                            # is taken before the pass and returned after it.
                            tla.set_flag(rows_free)
                            for ci in tla.range_constexpr(nchunks_c):
                                c0r = ci * half_c
                                c1r = c0r + half_c
                                if c1r > rows:
                                    c1r = rows
                                ubh2 = tla.make_tensor(
                                    ub_stage_ptr + (ci % 2) * half_c * N_TOTAL,
                                    tla.make_layout(tla.make_shape(half_c, N_TOTAL), tla.make_stride(N_TOTAL, 1)),
                                )
                                ubh = tla.make_tensor(
                                    ub_stage_ptr + (ci % 2) * half_c * N_TOTAL,
                                    tla.make_layout(tla.make_shape(half_c * N_TOTAL), tla.make_stride(1)),
                                )
                                if tla.const_expr(ci == 0):
                                    tla.wait_flag(rows_free)
                                    _gather_chunk(
                                        proj,
                                        ubh2,
                                        coff,
                                        head_dim,
                                        coff_dim,
                                        N_TOTAL,
                                        RING_ROWS,
                                        token_base,
                                        start,
                                        g,
                                        cmp_ratio,
                                        c0r,
                                        c1r,
                                    )
                                    tla.set_flag(rows_ready)
                                if tla.const_expr(ci + 1 < nchunks_c):
                                    c0n = (ci + 1) * half_c
                                    c1n = c0n + half_c
                                    if c1n > rows:
                                        c1n = rows
                                    ubn2 = tla.make_tensor(
                                        ub_stage_ptr + ((ci + 1) % 2) * half_c * N_TOTAL,
                                        tla.make_layout(tla.make_shape(half_c, N_TOTAL), tla.make_stride(N_TOTAL, 1)),
                                    )
                                    tla.wait_flag(rows_free)
                                    _gather_chunk(
                                        proj,
                                        ubn2,
                                        coff,
                                        head_dim,
                                        coff_dim,
                                        N_TOTAL,
                                        RING_ROWS,
                                        token_base,
                                        start,
                                        g,
                                        cmp_ratio,
                                        c0n,
                                        c1n,
                                    )
                                    tla.set_flag(rows_ready)
                                tla.wait_flag(rows_ready)
                                if tla.const_expr(grad_enabled):
                                    with tla.vec.func(mode="simt", thread_block_dim=threads):
                                        tid_c, _, _ = tla.arch.thread_idx()
                                        m_c = ub_acc[tid_c]
                                        se_c = ub_acc[threads + tid_c]
                                        sw_c = ub_acc[2 * threads + tid_c]
                                        for r in tla.range(c0r, c1r, 1):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = tid_c
                                            absent_r = tla.Int32(0)
                                            if tla.const_expr(coff == 2):
                                                chunk_r = tid_c + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                                if r % 2 == 0:
                                                    if g == 0:
                                                        absent_r = tla.Int32(1)
                                            s_r = tla.Float32(0.0)
                                            k_r = tla.Float32(0.0)
                                            if absent_r != 0:
                                                s_r = tla.Float32(-2.0e38)
                                            else:
                                                if pos_r < start:
                                                    blk_r = tla.Int32(0)
                                                    if tla.const_expr(cache_mode == 2):
                                                        blk_r = state_block_table[b]
                                                    else:
                                                        blk_idx_r = pos_r // block_size
                                                        if blk_idx_r < table_stride:
                                                            blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                    st_r = blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                    s_r = state_cache[st_r + coff_dim]
                                                    k_r = state_cache[st_r]
                                                else:
                                                    s_r = ubh[(r - c0r) * N_TOTAL + coff_dim + chunk_r]
                                                    k_r = ubh[(r - c0r) * N_TOTAL + chunk_r]
                                                    if tla.const_expr(has_ape):
                                                        s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            if tla.const_expr(pass_c == 0):
                                                m_c = tla.max(m_c, s_r)
                                            else:
                                                e_r = tla.exp(s_r - m_c)
                                                se_c = se_c + e_r
                                                sw_c = sw_c + k_r * e_r
                                                if tla.const_expr(grad_enabled):
                                                    # Column ``tid``: a row's own half of the channels.
                                                    aux_idx = aux_base + r * head_dim + tid_c
                                                    softmax_score[aux_idx] = e_r
                                                    kv_out[aux_idx] = k_r
                                        if tla.const_expr(pass_c == 0):
                                            ub_acc[tid_c] = m_c
                                        else:
                                            ub_acc[threads + tid_c] = se_c
                                            ub_acc[2 * threads + tid_c] = sw_c
                                else:
                                    with tla.vec.func(mode="simt", thread_block_dim=threads):
                                        tid_c, _, _ = tla.arch.thread_idx()
                                        m_c = ub_acc[tid_c]
                                        se_c = ub_acc[threads + tid_c]
                                        sw_c = ub_acc[2 * threads + tid_c]
                                        if tla.const_expr(pass_c == 0):
                                            # Chunk max over the rows in UB, then the
                                            # running sums rescaled to it.
                                            m_h = m_c
                                            for r_m in tla.range(c0r, c1r, 1):
                                                pos_r_m = g * cmp_ratio + r_m
                                                chunk_r_m = tid_c
                                                absent_r_m = tla.Int32(0)
                                                if tla.const_expr(coff == 2):
                                                    chunk_r_m = tid_c + (r_m % 2) * head_dim
                                                    pos_r_m = (g - 1 + r_m % 2) * cmp_ratio + r_m // 2
                                                    if r_m % 2 == 0:
                                                        if g == 0:
                                                            absent_r_m = tla.Int32(1)
                                                s_r_m = tla.Float32(0.0)
                                                if absent_r_m != 0:
                                                    s_r_m = tla.Float32(-2.0e38)
                                                else:
                                                    if pos_r_m < start:
                                                        blk_r_m = tla.Int32(0)
                                                        if tla.const_expr(cache_mode == 2):
                                                            blk_r_m = state_block_table[b]
                                                        else:
                                                            blk_idx_r_m = pos_r_m // block_size
                                                            if blk_idx_r_m < table_stride:
                                                                blk_r_m = state_block_table[
                                                                    b * table_stride + blk_idx_r_m
                                                                ]
                                                        st_r_m = (
                                                            blk_r_m * stride0
                                                            + (pos_r_m % block_size) * n_total
                                                            + chunk_r_m
                                                        )
                                                        s_r_m = state_cache[st_r_m + coff_dim]
                                                    else:
                                                        s_r_m = ubh[(r_m - c0r) * N_TOTAL + coff_dim + chunk_r_m]
                                                        if tla.const_expr(has_ape):
                                                            s_r_m = (
                                                                s_r_m
                                                                + ape[(pos_r_m % cmp_ratio) * coff_dim + chunk_r_m]
                                                            )
                                                m_h = tla.max(m_h, s_r_m)
                                            # The first chunk starts from zero sums: no
                                            # rescale (exp of the -3.4e38 init is NaN).
                                            if tla.const_expr(c0r > 0):
                                                sc_c = tla.exp(m_c - m_h)
                                                se_c = se_c * sc_c
                                                sw_c = sw_c * sc_c
                                            m_c = m_h
                                        for r in tla.range(c0r, c1r, 1):
                                            pos_r = g * cmp_ratio + r
                                            chunk_r = tid_c
                                            absent_r = tla.Int32(0)
                                            if tla.const_expr(coff == 2):
                                                chunk_r = tid_c + (r % 2) * head_dim
                                                pos_r = (g - 1 + r % 2) * cmp_ratio + r // 2
                                                if r % 2 == 0:
                                                    if g == 0:
                                                        absent_r = tla.Int32(1)
                                            s_r = tla.Float32(0.0)
                                            k_r = tla.Float32(0.0)
                                            if absent_r != 0:
                                                s_r = tla.Float32(-2.0e38)
                                            else:
                                                if pos_r < start:
                                                    blk_r = tla.Int32(0)
                                                    if tla.const_expr(cache_mode == 2):
                                                        blk_r = state_block_table[b]
                                                    else:
                                                        blk_idx_r = pos_r // block_size
                                                        if blk_idx_r < table_stride:
                                                            blk_r = state_block_table[b * table_stride + blk_idx_r]
                                                    st_r = blk_r * stride0 + (pos_r % block_size) * n_total + chunk_r
                                                    s_r = state_cache[st_r + coff_dim]
                                                    k_r = state_cache[st_r]
                                                else:
                                                    s_r = ubh[(r - c0r) * N_TOTAL + coff_dim + chunk_r]
                                                    k_r = ubh[(r - c0r) * N_TOTAL + chunk_r]
                                                    if tla.const_expr(has_ape):
                                                        s_r = s_r + ape[(pos_r % cmp_ratio) * coff_dim + chunk_r]
                                            if tla.const_expr(pass_c == 0):
                                                e_r = tla.exp(s_r - m_c)
                                                se_c = se_c + e_r
                                                sw_c = sw_c + k_r * e_r
                                            elif tla.const_expr(grad_enabled):
                                                # Column ``tid``: a row's own half of the channels.
                                                aux_idx = aux_base + r * head_dim + tid_c
                                                softmax_score[aux_idx] = tla.exp(s_r - m_c)
                                                kv_out[aux_idx] = k_r
                                        if tla.const_expr(pass_c == 0):
                                            ub_acc[tid_c] = m_c
                                            ub_acc[threads + tid_c] = se_c
                                            ub_acc[2 * threads + tid_c] = sw_c
                                tla.set_flag(rows_free)
                            tla.wait_flag(rows_free)
                        with tla.vec.func(mode="simt", thread_block_dim=threads):
                            tid_n, _, _ = tla.arch.thread_idx()
                            nthreads_n, _, _ = tla.arch.thread_block_dim()
                            warp_size_n = tla.arch.warpsize()
                            sum_exp_n = ub_acc[threads + tid_n]
                            pooled_out = ub_acc[2 * threads + tid_n] / sum_exp_n
                            if tla.const_expr(not is_fp16):
                                pooled_out = pooled_out.to(tla.BFloat16).to(tla.Float32)
                            if tla.const_expr(grad_enabled):
                                for r_aux in tla.range(0, rows, 1):
                                    aux_norm_idx = aux_base + r_aux * head_dim + tid_n
                                    softmax_score[aux_norm_idx] = softmax_score[aux_norm_idx] / sum_exp_n
                            partial = pooled_out * pooled_out
                            warp_sum = tla.arch.warp_reduce_sync(partial, "add")
                            if tid_n % warp_size_n == 0:
                                ub_part[tid_n // warp_size_n] = warp_sum
                            tla.arch.sync_threads()
                            if tid_n < warp_size_n:
                                lane_sum = tla.Float32(0.0)
                                if tid_n < nthreads_n // warp_size_n:
                                    lane_sum = ub_part[tid_n]
                                total_sq = tla.arch.warp_reduce_sync(lane_sum, "add")
                                if tid_n == 0:
                                    mean_sq = total_sq / head_dim.to(tla.Float32)
                                    ub_scalar[0] = tla.Float32(1.0) / tla.sqrt(mean_sq + tla.Float32(1.0e-6))
                            tla.arch.sync_threads()
                            inv_rms = ub_scalar[0]
                            for c_out in tla.range(tid_n, head_dim, nthreads_n):
                                norm_val = pooled_out * inv_rms * ub_gamma[c_out]
                                cmp_kv[out_base + c_out] = norm_val.to(out_dtype)
                # Persist the request's new tokens that this wave projected:
                # this core's slice, from the window when it covers it, else
                # from gathered blocks of rows.
                if persist_hi > persist_lo:
                    covered = tla.Int32(0)
                    if tla.const_expr(rows <= STAGE_ROWS):
                        if held != 0:
                            if ps_lo >= win_lo:
                                if ps_hi <= win_lo + win_rows:
                                    covered = tla.Int32(1)
                    if covered != 0:
                        if ps_hi > ps_lo:
                            _persist_rows(
                                ub_stage,
                                persist_out,
                                persist_done,
                                state_cache,
                                state_block_table,
                                ape,
                                ps_lo,
                                ps_hi - ps_lo,
                                win_lo,
                                token_base,
                                start,
                                used,
                                write_start,
                                g_start,
                                b,
                                coff_dim,
                                N_TOTAL,
                                block_size,
                                cmp_ratio,
                                cache_mode,
                                has_ape,
                                stride0,
                                table_stride,
                                threads,
                            )
                    else:
                        if held != 0:
                            tla.set_flag(rows_free)
                            held = tla.Int32(0)
                        n_blk = (ps_hi - ps_lo + STAGE_ROWS - 1) // STAGE_ROWS
                        for blk in tla.range(0, n_blk, 1):
                            p0 = ps_lo + blk * STAGE_ROWS
                            pn = STAGE_ROWS
                            if pn > ps_hi - p0:
                                pn = ps_hi - p0
                            held = _stage_range(
                                proj,
                                ub_stage2,
                                rows_free,
                                rows_ready,
                                held,
                                RING_ROWS,
                                N_TOTAL,
                                p0,
                                pn,
                                0,
                                1,
                                0,
                                N_TOTAL,
                            )
                            _persist_rows(
                                ub_stage,
                                persist_out,
                                persist_done,
                                state_cache,
                                state_block_table,
                                ape,
                                p0,
                                pn,
                                p0,
                                token_base,
                                start,
                                used,
                                write_start,
                                g_start,
                                b,
                                coff_dim,
                                N_TOTAL,
                                block_size,
                                cmp_ratio,
                                cache_mode,
                                has_ape,
                                stride0,
                                table_stride,
                                threads,
                            )
                            tla.set_flag(rows_free)
                            held = tla.Int32(0)
                if held != 0:
                    tla.set_flag(rows_free)
                    held = tla.Int32(0)
                if tla.const_expr(cache_mode == 2):
                    if start + used > block_size:
                        # The ring wraps inside this call, so some slots of the
                        # write window still hold rows the prefix group read.
                        # Those rows are written by the core that compressed
                        # that group, after its reads, and only inside the window.
                        if first == 0:
                            if persist_hi > persist_lo:
                                if start % cmp_ratio > 0:
                                    held = _rewrite_prefix(
                                        proj,
                                        ub_stage2,
                                        ub_stage,
                                        state_cache,
                                        state_block_table,
                                        ape,
                                        rows_free,
                                        rows_ready,
                                        held,
                                        g_start,
                                        start,
                                        token_base,
                                        persist_lo,
                                        persist_hi,
                                        write_start,
                                        b,
                                        coff_dim,
                                        N_TOTAL,
                                        block_size,
                                        cmp_ratio,
                                        has_ape,
                                        stride0,
                                        RING_ROWS,
                                        threads,
                                        STAGE_ROWS,
                                    )

        tla.pipe_barrier(tla.pipes.ALL)


def _flat_tensor(tensor, name):
    """Flat view of a contiguous operand; non-contiguous operands are rejected.

    Only ``state_cache`` may be non-contiguous (on its first axis) and is
    flattened by the caller through ``_flat_state_cache``.
    """
    if not tensor.is_contiguous():
        raise ValueError(
            "%s must be contiguous; got shape %s with strides %s" % (name, tuple(tensor.shape), tuple(tensor.stride()))
        )
    return tensor.view(-1)


def _flat_state_cache(torch, tensor):
    offset = tensor.storage_offset()
    elem_size = tensor.element_size()
    span = tensor.untyped_storage().nbytes() // elem_size - offset
    return torch.as_strided(tensor, (span,), (1,), offset)


def _device_cores(torch, device):
    try:
        properties = torch.npu.get_device_properties(device)
        return int(properties.cube_core_num), int(properties.vector_core_num)
    except Exception:
        return 32, 64


def _project_tiling(tokens, coff_dim, cores, hidden):
    """Tile grid and K staging for the projection:
    (M tile, N tile, N columns, M parts, K_L1, K_L0).

    Small token counts want many narrow N columns so every core streams its
    slice of the weights; the M tile grows with the token count (a partial
    tail tile is handled inside the kernel). ``n_cols`` is a power of two
    (the N extent is one too) and at least two, so the tiles divide N exactly
    and the kv and gate halves never straddle a core.

    From 1024 tokens on, the projection is bound by the per-core GM->L1
    bandwidth of the weight and x tiles, so the widest tiles the L0 buffers
    hold are used (128x256, K_L0 64): each core streams half the x bytes per
    output column, and every core holds one tile per wave (M parts fill the
    grid).
    """
    n_total = coff_dim * 2
    m_tiles = (tokens + 127) // 128
    # Two N columns at least: the kv and gate halves always sit in different cores.
    n_tile = 256 if n_total >= 512 else 128
    n_cols = n_total // n_tile
    if m_tiles >= 8 and (n_cols * m_tiles >= 16 or tokens >= 2048):
        m_parts = max(1, min(m_tiles, cores // n_cols))
        return 128, n_tile, n_cols, m_parts, 256, 64 if n_tile == 256 else 128
    for m_tile in (16, 32, 64, 128):
        if tokens <= m_tile:
            break
    m_tiles = (tokens + m_tile - 1) // m_tile
    if tokens <= 128:
        m_parts = 1
        cap = min(cores, n_total // 32)
    else:
        m_parts = max(1, min(m_tiles, 4))
        cap = min(cores // m_parts, n_total // 32)
    # N tile of 32..128 keeps L0B within half of its capacity.
    cap = max(cap, n_total // 128)
    n_cols = 2
    while n_cols * 2 <= cap:
        n_cols *= 2
    m_parts = max(1, min(m_parts, cores // n_cols))
    n_tile = n_total // n_cols
    # Fewer, longer K steps when the tiles are narrow: L0A holds M_TILE x K_L0
    # and L0B K_L0 x N_TILE, both double buffered in 64 KB; L1 double buffers
    # M_TILE x K_L1 and K_L1 x N_TILE in 512 KB.
    k_l1 = 512 if m_tile + n_tile <= 256 else PROJECT_K_L1
    # Narrow tiles (M + N <= 64, N >= 16) whose hidden size allows it take K
    # steps of 1024: half the MTE2 copies and flag handshakes of the projection
    # loop, which decode's short x tiles leave exposed.
    if hidden % 1024 == 0 and m_tile + n_tile <= 64 and n_tile >= 16:
        k_l1 = 1024
    k_l0 = min(k_l1, 16384 // max(m_tile, n_tile))
    return m_tile, n_tile, n_cols, m_parts, k_l1, k_l0


def _ring_rows(m_tile, m_parts, rows):
    """Rows of the projection ring: a multiple of the M tile holding two waves
    and the ``rows`` (= ``coff * cmp_ratio``) rows a group may look back on.

    While the vector side reads wave ``i`` (and the tail of ``i - 1`` its first
    groups need) the cube writes wave ``i + 1``; wave ``i + 2`` starts only
    after ``sync_all`` released wave ``i``, so two waves plus the look-back
    is exactly what must stay live.
    """
    wave_rows = m_tile * m_parts
    return -(-(2 * wave_rows + rows) // m_tile) * m_tile


def make_plan(
    torch,
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape,
    state_block_table,
    cu_seqlens,
    seqused,
    start_pos,
    cmp_kv,
    softmax_score,
    kv,
    *,
    cmp_ratio,
    coff,
    cache_mode,
    grad_enabled,
):
    from types import SimpleNamespace

    device = x.device
    if x.dim() == 3:
        batch_size, seq_len, hidden = (int(v) for v in x.shape)
        is_th = False
        tokens = batch_size * seq_len
    else:
        tokens, hidden = (int(v) for v in x.shape)
        is_th = True
        batch_size = int(cu_seqlens.shape[0]) - 1
        seq_len = 0
    coff_dim = int(wkv.shape[0])
    head_dim = int(norm_weight.shape[0])
    block_size = int(state_cache.shape[1])
    stride0 = int(state_cache.stride(0))
    table_stride = int(state_block_table.shape[1]) if state_block_table.dim() >= 2 else 1
    has_ape = ape is not None
    has_seqused = seqused is not None
    has_startpos = start_pos is not None
    cmp_ratio = int(cmp_ratio)
    coff = int(coff)
    cache_mode = int(cache_mode)
    grad_enabled = bool(grad_enabled)
    n_total = 2 * coff_dim

    cube_cores, vector_cores = _device_cores(torch, device)
    m_tile, n_tile, n_cols, m_parts, k_l1, k_l0 = _project_tiling(tokens, coff_dim, cube_cores, hidden)
    threads = min(max(head_dim, 1), MAX_COMPRESS_THREADS)
    rows = coff * cmp_ratio
    ring_rows = _ring_rows(m_tile, m_parts, rows)
    # Batched vector path: one 64-lane register vector per chunk, groups per
    # batch bounded by a 128 KB row buffer.
    chunks = head_dim // 64 if head_dim % 64 == 0 and head_dim <= threads else 0
    maxg = 0
    if coff == 1 and chunks > 0 and rows <= 8:
        maxg = max(1, min(16, FAST_ROWS_BYTES // (rows * n_total * 4)))
        if grad_enabled:
            # The softmax_score and kv rows of a batch are staged in UB too: a
            # group then takes its window rows plus two aux rowsets (8 bytes
            # per projection element), bounded to 128 KB a batch.
            maxg = min(maxg, max(1, (128 * 1024) // (rows * n_total * 8)))
    fast = maxg > 0
    meta = max(threads, batch_size)
    # UB fixed costs of the vector side (bytes); the staging window takes what
    # is left of the budget, at most SIMT_STAGE_BYTES, and covers the batched
    # rows buffer when that path exists.
    fixed = 2 * threads * 4 + 32 + (6 * meta + 2) * 4 + 3 * threads * 4
    if fast:
        fixed += 2 * maxg * chunks * 64 * 2 + rows * (n_total // 2) * 4 + 256 + meta * 4
        if grad_enabled:
            fixed += 2 * maxg * rows * chunks * 64 * 4
    stage_rows = max(1, min(SIMT_STAGE_BYTES, UB_BUDGET_BYTES - fixed) // (n_total * 4))
    if fast:
        stage_rows = max(stage_rows, maxg * rows)

    x_flat = _flat_tensor(x, "x")
    wkv_flat = _flat_tensor(wkv, "wkv")
    wgate_flat = _flat_tensor(wgate, "wgate")
    norm_flat = _flat_tensor(norm_weight, "norm_weight")
    ape_flat = _flat_tensor(ape, "ape") if has_ape else None
    table_flat = _flat_tensor(state_block_table, "state_block_table")
    cu_flat = _flat_tensor(cu_seqlens, "cu_seqlens") if cu_seqlens is not None else None
    seq_flat = _flat_tensor(seqused, "seqused") if has_seqused else None
    start_flat = _flat_tensor(start_pos, "start_pos") if has_startpos else None
    cmp_flat = _flat_tensor(cmp_kv, "cmp_kv")
    softmax_flat = _flat_tensor(softmax_score, "softmax_score")
    kv_out_flat = _flat_tensor(kv, "kv")
    state_flat = _flat_state_cache(torch, state_cache)
    # Workspace of this call: the projection ring and the dummy operands, all
    # fresh ``torch.empty`` allocations released when the launch returns.
    spec = workspace_spec(ring_rows, n_total)
    workspace = allocate_workspace(torch, device, spec)
    proj = workspace["proj"]
    if ape_flat is None:
        ape_flat = workspace["dummy_f32"]
    if cu_flat is None:
        cu_flat = workspace["dummy_i32"]
    if seq_flat is None:
        seq_flat = workspace["dummy_i32"]
    if start_flat is None:
        start_flat = workspace["dummy_i32"]

    tensors = (
        x_flat,
        wkv_flat,
        wgate_flat,
        proj.view(-1),
        state_flat,
        norm_flat,
        ape_flat,
        table_flat,
        cu_flat,
        seq_flat,
        start_flat,
        cmp_flat,
        softmax_flat,
        kv_out_flat,
    )
    lifetime = tuple(dict.fromkeys(tensors + (x, proj, state_cache) + tuple(workspace.values())))
    is_fp16 = x.dtype == torch.float16
    # One compiled variant per configuration; shapes stay runtime arguments.
    constexpr = (
        m_tile,
        n_tile,
        k_l1,
        k_l0,
        threads,
        meta,
        cmp_ratio,
        coff,
        cache_mode,
        is_th,
        has_ape,
        has_seqused,
        has_startpos,
        grad_enabled,
        is_fp16,
        chunks,
        maxg,
        n_total,
        FAST_MIN_GROUPS,
        ring_rows,
        stage_rows,
    )
    signature = tuple((tuple(t.shape), str(t.dtype)) for t in lifetime)
    key = (device.index, constexpr, n_cols, signature)
    scalars = (tokens, hidden, batch_size, seq_len, coff_dim, n_cols, head_dim, block_size, stride0, table_stride)
    return SimpleNamespace(
        tensors=tensors,
        lifetime=lifetime,
        scalars=scalars,
        constexpr=constexpr,
        key=key,
        blocks=n_cols * m_parts,
        workspace=spec,
    )


def _bind(from_dlpack, tla, tensor):
    return from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _bind_all(from_dlpack, tla, plan):
    bindings = tuple(_bind(from_dlpack, tla, tensor) for tensor in plan.tensors)
    return (*bindings, *plan.scalars)


def prepare(from_dlpack, tla, plan):
    from types import SimpleNamespace

    from flashinfer.catlass_dsl._launcher import PreparedLaunch

    args = _bind_all(from_dlpack, tla, plan)
    compiled = tla.compile(compressor_fused, *args, *plan.constexpr, options="--npu-arch 3510")
    launcher = PreparedLaunch(compiled)
    return SimpleNamespace(launcher=launcher)


def launch(prepared, from_dlpack, tla, plan):
    args = _bind_all(from_dlpack, tla, plan)
    payload = prepared.launcher._pack(args)
    prepared.launcher._launch(
        prepared.launcher._name, prepared.launcher._executor.function_handle, plan.blocks, payload, plan.lifetime
    )
