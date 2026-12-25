# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_page_translation.py.
# CSA adapted from aaaakai/QuantSparseFlashMla (right-aligned window and history).
"""Translate a logical row in the Vector stage, before its first KV gather."""

from dataclasses import dataclass

from catlass import tla

from .qsfa_phys64 import (
    KV_BLOCK,
    VL,
    _MODE2_TOPK,
    _MODE2_UB_RECORD_BYTES,
    _clamp_row_count,
    _set_both_aiv,
    _signal_pipe,
    _vector_tensor,
    _vector_view,
    static_range,
)

TOPK = _MODE2_TOPK
SEG = 8192
CONTROL_WORDS = 8  # One MTE3 burst for the Cube trip count, not a row of physical indices.
_TILE_BITS = 8  # At most 16 sparse tiles plus one ORI tile.


@tla.jit
def _translate_tile(
    logical, mapped, table, offset, count, visible, pages, topk=None, slots=TOPK, prefix=0, report=True
):
    src = _vector_tensor(logical, slots, 1)
    dst = _vector_tensor(mapped, slots, 1)
    tab = _vector_tensor(table, count, 1)
    if tla.const_expr(report):
        tail = _vector_tensor(mapped + slots, CONTROL_WORDS, 1)
    with tla.vec.func(mode="simd"):
        base = tla.full(offset, dtype=tla.Int32)
        span = tla.full(count, dtype=tla.Int32).bitcast(tla.UInt32)
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        npage = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        lowmask = tla.full(127, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        lanes = tla.arange(dtype=tla.Int32)
        last = tla.full(1, dtype=tla.Int32)
        # Track the first tile with any masked lane. A later valid slot does
        # not make the prefix dense again, nor does a hole truncate a QSFA row.
        first_masked = tla.full(slots // KV_BLOCK + prefix, dtype=tla.Int32)
        for i in tla.range(slots // VL):
            token = _vector_view(src, i, VL).load()
            idx = tla.shift_right(token, 7) - base
            tiled = tla.cmp(idx.bitcast(tla.UInt32), span, mode="lt")
            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode="lt", mask=tiled)
            if tla.const_expr(topk is not None):
                live = tla.cmp(lanes, topk, mode="lt", mask=live)
                lanes = lanes + VL
            pg = tla.gather(tab, idx, mask=live)
            valid = tla.cmp(pg.bitcast(tla.UInt32), npage, mode="lt", mask=live)
            if tla.const_expr(report):
                tile = i // (KV_BLOCK // VL) + prefix
                current = tla.full(tile, dtype=tla.Int32)
                first_masked = tla.where(valid, first_masked, tla.min(first_masked, current))
                last = tla.where(valid, tla.full(tile + 1, dtype=tla.Int32), last)
            physical = tla.shift_left(pg, 7) + tla.bitwise_and(token, lowmask)
            row = tla.where(valid, physical, invalid)
            _vector_view(dst, i, VL).store(row)
        if tla.const_expr(report):
            # The window (if present) is tile 0. Keep at least one tile for empty-row/LSE handling.
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            count_live = last.reduce(tla.ReductionOp.MAX, mask=all_lanes)
            dense_end = first_masked.reduce(tla.ReductionOp.MIN, mask=all_lanes)
            # Vector consumes both bounds; Cube only needs the low bits.
            encoded = tla.add(count_live, tla.shift_left(dense_end, _TILE_BITS))
            tail.store(encoded, mask=tla.update_mask(1, dtype=tla.Int32)[0])
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _request_index(cu, query, batch, span):
    # task is the global query row, including for long ragged batches.
    seq = tla.as_numeric(0)
    if span > 0:
        seq = query // span
    else:
        # Find the first end strictly greater than query, skipping empty requests.
        hi = batch - 1
        while seq < hi:
            mid = seq + (hi - seq) // 2
            if cu[mid + 1] <= query:
                seq = mid + 1
            else:
                hi = mid
    return seq


@dataclass
class PagedRows:
    """Live device inputs. The sparse bank is KV for QSFA and CMP for CSA."""

    indices: object
    table: object
    lengths: object
    cu: object
    batch: object
    span: object
    width: object
    pages: object
    slots: object
    window_table: object = None
    window_lengths: object = None
    window_width: object = None
    window_pages: object = None
    topk: object = None


@tla.jit
def _read_table(dst, src, seq, width, first, count):
    ptr = src.ptr + seq.to(tla.Int64) * width.to(tla.Int64) + first
    tla.copy(_vector_tensor(dst, count, 1), _vector_tensor(ptr, count, 1))


@tla.jit
def _window_and_stop(logical, scratch, slots, window_end):
    # CSA alone stops at the first -1. Other invalid entries are holes.
    ov_ids = _vector_tensor(logical, KV_BLOCK, 1)
    cv_ids = _vector_tensor(logical + KV_BLOCK, slots, 1)
    stop = _vector_tensor(scratch, VL, 1)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int32)
        miss = tla.full(slots, dtype=tla.Int32)
        first_bad = miss
        pos = lanes
        for i in tla.range(slots // VL):
            token = _vector_view(cv_ids, i, VL).load()
            first_bad = tla.min(
                first_bad, tla.where(tla.cmp(token, tla.full(-1, dtype=tla.Int32), mode="eq"), pos, miss)
            )
            pos = pos + VL
        stop.store(
            first_bad.reduce(tla.ReductionOp.MIN, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)),
            mask=tla.update_mask(1, dtype=tla.Int32)[0],
        )
        for j in static_range(KV_BLOCK // VL):
            _vector_view(ov_ids, j, VL).store(lanes + (window_end - KV_BLOCK + j * VL))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


# Check the largest possible page row at import, independently of the JIT shape.
assert (SEG + 2 * VL + KV_BLOCK + TOPK) * 4 <= (KV_BLOCK // 2) * _MODE2_UB_RECORD_BYTES


@tla.jit
def _index_buffers(raw):
    # Once the last KV pack drains, reuse its two raw banks (43,008 bytes).
    # Table + window + stop + logical IDs = (8192 + 64 + 64 + 2176) * 4 bytes.
    # Resolved IDs have their own UB lifetime and are never materialized in GM.
    table = tla.recast_ptr(raw, dtype=tla.Int32)
    window = table + SEG
    scratch = window + VL
    return table, window, scratch, scratch + VL


@tla.jit
def _start_indices(raw, pages, task, csa: tla.Constexpr[bool], causal: tla.Constexpr[bool]):
    table, window, _, logical = _index_buffers(raw)
    seq = _request_index(pages.cu, task, pages.batch, pages.span)
    visible = pages.lengths[seq]
    if tla.const_expr(causal):
        end = (seq + 1) * pages.span if pages.span > 0 else pages.cu[seq + 1]
        rel = task + 1 - end
        if tla.const_expr(csa):
            visible = _clamp_row_count(visible, pages.width * KV_BLOCK)
        visible = visible + rel
    if visible < 0:
        visible = tla.as_numeric(0)
    slots = pages.slots
    prefix = KV_BLOCK if tla.const_expr(csa) else 0
    _read_table(table, pages.table, seq, pages.width, 0, pages.width)
    src = pages.indices.ptr + task.to(tla.Int64) * tla.Int64(TOPK)
    tla.copy(_vector_tensor(logical + prefix, slots, 1), _vector_tensor(src, slots, 1))
    window_end = tla.as_numeric(0)
    kept = tla.as_numeric(0)
    if tla.const_expr(csa):
        ow = pages.window_width
        olen = _clamp_row_count(pages.window_lengths[seq], ow * KV_BLOCK)
        oend = _clamp_row_count(olen + rel, ow * KV_BLOCK)
        kept = ow if ow < 16 else 16
        start = oend - KV_BLOCK if oend > KV_BLOCK else 0
        page = (start // 1024) * 8
        page = page if page <= ow - kept else ow - kept
        window_end = oend - page * KV_BLOCK
        _read_table(window, pages.window_table, seq, ow, page, kept)
    return visible, window_end, kept


@tla.jit
def _finish_indices(
    sync,
    raw,
    resolved,
    pages,
    control,
    task,
    visible,
    window_end,
    kept,
    csa: tla.Constexpr[bool],
    has_topk: tla.Constexpr[bool],
):
    table, window, scratch, logical = _index_buffers(raw)
    mapped = tla.recast_ptr(resolved, dtype=tla.Int32)
    slots = pages.slots
    prefix = KV_BLOCK if tla.const_expr(csa) else 0
    _signal_pipe(sync.phy_m2v)
    # Before reusing the UB tail, the previous control DMA must have consumed it.
    if task >= tla.arch.block_num():
        tla.wait_flag(sync.count_free)
    if tla.const_expr(csa):
        _window_and_stop(logical, scratch, slots, window_end)
        _signal_pipe(sync.phy_vs)
        stop = _vector_tensor(scratch, VL, 1)[0]
        count = stop if stop < visible else visible
        _translate_tile(logical, mapped, window, 0, kept, window_end, pages.window_pages, slots=KV_BLOCK, report=False)
        _translate_tile(
            logical + KV_BLOCK, mapped + KV_BLOCK, table, 0, pages.width, visible, pages.pages, count, slots, prefix=1
        )
    else:
        count = pages.topk[task] if tla.const_expr(has_topk) else None
        _translate_tile(logical, mapped, table, 0, pages.width, visible, pages.pages, count)
    # Both AIVs need all lane masks. Only AIV0 writes one 32-byte control burst
    # per row. MTE3 signals the paired Cube, no device-wide barrier or host read.
    tail = _vector_tensor(mapped + prefix + slots, CONTROL_WORDS, 1)
    _signal_pipe(sync.count_store)
    if tla.arch.sub_block_idx() == 0:
        tla.copy(_vector_tensor(control.ptr + task.to(tla.Int64) * tla.Int64(CONTROL_WORDS), CONTROL_WORDS, 1), tail)
    tla.set_flag(sync.count_free)
    _set_both_aiv(sync.count_ready, tla.pipes.MTE3)
    _signal_pipe(sync.phy_vs)
    return tail[0]
