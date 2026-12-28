# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""Shared radix TopK selection primitives for Ascend 950."""

from __future__ import annotations

from catlass import tla

from .kv_prefetch import _dcp_local_visible, _smax, _smin

TOPK = 2048
_LANES = 128  # uint16 keys per vector register


@tla.jit
def _flat(ptr, size):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(size), tla.make_stride(1)))


@tla.jit
def _packed_bytes(merge, pair):
    # One native load extracts both byte planes from 256 adjacent keys.
    low, high = tla.tile_view(merge, tla.make_shape(2 * _LANES), tla.make_coord(pair)).load(
        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8)
    )
    return low.bitcast(tla.UInt8), high.bitcast(tla.UInt8)


@tla.jit
def _cdf(merge, length, target, low_byte):
    """Accumulate 256 bins in two registers; low-byte bins filter by high byte."""
    acc0 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN0, type=tla.params.HistogramsType.ACCUMULATE
    )
    acc1 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN1, type=tla.params.HistogramsType.ACCUMULATE
    )
    bins0 = tla.full(0, tla.Int16)
    bins1 = tla.full(0, tla.Int16)
    # Full groups are unrolled to match the hardware selector. Only the tail
    # needs a length mask; DMA padding and stale UB lanes are never counted.
    groups = length // 1024
    for group in tla.range(0, groups, 1):
        for j in tla.range_constexpr(4):
            pair = group * 4 + j
            low, high = _packed_bytes(merge, pair)
            if tla.const_expr(low_byte):
                selected = tla.cmp(high, target, "eq")
                bins0 = tla.histograms(low, bins0, acc0, mask=selected)
                bins1 = tla.histograms(low, bins1, acc1, mask=selected)
            else:
                bins0 = tla.histograms(high, bins0, acc0)
                bins1 = tla.histograms(high, bins1, acc1)
    for tail in tla.range(groups * 4, (length + 255) // 256, 1):
        tail_low, tail_high = _packed_bytes(merge, tail)
        width = length - tail * 256
        if width > 256:
            width = tla.Int32(256)
        valid, _ = tla.update_mask(width, tla.UInt8)
        if tla.const_expr(low_byte):
            tail_mask = tla.bitwise_and(tla.cmp(tail_high, target, "eq"), valid)
            bins0 = tla.histograms(tail_low, bins0, acc0, mask=tail_mask)
            bins1 = tla.histograms(tail_low, bins1, acc1, mask=tail_mask)
        else:
            bins0 = tla.histograms(tail_high, bins0, acc0, mask=valid)
            bins1 = tla.histograms(tail_high, bins1, acc1, mask=valid)
    return bins0, bins1


@tla.jit
def _rank_bin(cdf0, cdf1, rank, lane, upper, mask):
    sentinel = tla.full(32767, tla.Int16)
    lo = tla.where(tla.cmp(cdf0, rank, "ge"), lane, sentinel)
    hi = tla.where(tla.cmp(cdf1, rank, "ge"), upper, sentinel)
    return tla.min(lo, hi, mask=mask).reduce(tla.ReductionOp.MIN, mask=mask)


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_emit_gt_eq_i16(
    uint64_t merge_addr, uint64_t pos_addr, uint64_t pivot_addr, int32_t length) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(merge_addr);
    auto dst = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto piv = reinterpret_cast<__ubuf__ uint16_t *>(pivot_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    int32_t full = length / 128;
    int32_t rem = length - full * 128;
    uint32_t urem = static_cast<uint32_t>(rem > 0 ? rem : 1);
    vector_bool vm = asc_update_mask_b16(urem);

    // Pass 1: keys > cutoff
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, src + c * 128);
        vector_bool m = asc_gt(k, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s, state, off, m);
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask);
    }
    if (rem > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, src + full * 128);
        vector_bool mt = asc_and(asc_gt(kt, cutoff, mask), vm, mask);
        asc_squeeze_and_storeunalign(dst, st, state, off, mt);
    }

    // Pass 2: keys == cutoff (continuing exact same vstur stream)
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, src + c * 128);
        vector_bool m = asc_eq(k, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s, state, off, m);
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask);
    }
    if (rem > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, src + full * 128);
        vector_bool mt = asc_and(asc_eq(kt, cutoff, mask), vm, mask);
        asc_squeeze_and_storeunalign(dst, st, state, off, mt);
    }
    asc_squeeze_and_storeunalign_finalize(dst, state);
    asc_mem_bar(VST_VLD);
}
'''
)
def catlass_emit_gt_eq_i16(
    merge: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    pivot: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    length: tla.Int32,
) -> None: ...


@tla.jit
def _radix_cutoff_simd(merge, cdf, positions, length, pivot, target_k, EMIT: tla.Constexpr[bool]):
    """In-SIMD radix cutoff body; callers may fuse subsequent SIMD ops without leaving SIMD mode."""
    hi0, hi1 = _cdf(merge, length, None, False)
    mask, _ = tla.update_mask(_LANES, tla.Int16)
    lane = tla.arange(0, order="increase", dtype=tla.Int16)
    upper = tla.add(lane, tla.full(_LANES, tla.Int16), mask=mask)
    rank = tla.full((length - target_k + 1).to(tla.Int16), tla.Int16)
    high = tla.full(_rank_bin(hi0, hi1, rank, lane, upper, mask), tla.Int16)
    prev_bin = tla.sub(high, tla.full(1, tla.Int16), mask=mask)
    zero = tla.full(0, tla.Int16)
    prev0 = tla.where(tla.cmp(lane, prev_bin, "eq"), hi0, zero).reduce(tla.ReductionOp.ADD, mask=mask)
    prev1 = tla.where(tla.cmp(upper, prev_bin, "eq"), hi1, zero).reduce(tla.ReductionOp.ADD, mask=mask)
    low_rank = tla.sub(rank, tla.full(tla.add(prev0, prev1), tla.Int16), mask=mask)
    target = tla.bitwise_or(high, tla.shift_left(high, 8)).bitcast(tla.UInt8)
    lo0, lo1 = _cdf(merge, length, target, True)
    low = tla.full(_rank_bin(lo0, lo1, low_rank, lane, upper, mask), tla.Int16)
    cutoff = tla.bitwise_or(tla.shift_left(high, 8), low).bitcast(tla.UInt16)

    pivot.store(cutoff)
    tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    if tla.const_expr(EMIT):
        catlass_emit_gt_eq_i16(merge.ptr, positions.ptr, pivot.ptr, length)


@tla.jit
def _radix_cutoff(merge, cdf, positions, length, pivot, target_k, EMIT: tla.Constexpr[bool]):
    """Emit > cutoff, then == cutoff in candidate order; consume only TOPK."""
    with tla.vec.func(mode="simd"):
        _radix_cutoff_simd(merge, cdf, positions, length, pivot, target_k, EMIT)
    if tla.const_expr(EMIT):
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _retain(values, members, kept_keys, kept_ids):
    tla.copy(_flat(values.ptr, TOPK), kept_keys)
    tla.copy(_flat(members.ptr, TOPK), kept_ids)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _row_visible(qend, klen, row, signed_batch, cap, global_end=None, period=0, rank_offset=0, interleave=1):
    batch = -signed_batch if signed_batch < 0 else signed_batch
    # Upper bound in prefix ends: empty batches (repeated ends) own no rows.
    lo = tla.Int32(0)
    hi = tla.Int32(batch)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if qend[mid] <= row:
            lo = mid + 1
        else:
            hi = mid
    visible = tla.Int32(0)
    if lo < batch:
        actual = _smin(_smax(klen[lo], tla.Int32(0)), cap)
        if tla.const_expr(global_end is not None):
            # Apply the causal offset in global coordinates before mapping to this rank.
            upper = global_end[lo] - (qend[lo] - 1 - row)
            visible = _dcp_local_visible(upper, actual, period, rank_offset, interleave)
        else:
            visible = actual if signed_batch < 0 else actual - (qend[lo] - 1 - row)
            visible = _smax(visible, tla.Int32(0))
    return visible


@tla.jit
def _piece_count(visible, span, split, splits):
    count = span
    if split == splits - 1:
        count = visible - split * span
    return count
