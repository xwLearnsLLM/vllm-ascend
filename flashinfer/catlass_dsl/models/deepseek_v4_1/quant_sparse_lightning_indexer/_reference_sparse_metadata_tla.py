# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

# Adapted from qsli_deepinfer/_reference_sparse_metadata_tla.py.
# Based on DeepGEMM-Ascend fd5d22d, Copyright (c) 2026 DeepSeek (MIT).
# See THIRD_PARTY_NOTICES.md for the original MIT license.

"""Paged sparse schedule for DeepSeek V4.1 MXFP4 candidate blocks."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from ._metadata_launch import bind_metadata_kernel, metadata_device, metadata_stream

# Up to four adjacent queries share a QBlock. A four-bit mask identifies
# the subset that needs each distinct KV block, giving 16 histogram bins.
BLOCK_Q = 4
BUCKETS = 16
WARP = 32
# The fused kernel assigns one thread per Vector segment, two segments per Cube.
FUSED_PLAN_THREADS = 2 * WARP
EXTENDED_PLAN_CORES = 36  # 72 segments use three warps for planning and one warp for the scan.
MERGE_SHIFT = 8
MERGE_THREADS = 1 << MERGE_SHIFT
PAGE_TOKENS = 64  # Compact KV page size, independent of the source cache page size.
PHYSICAL_SLACK = 32  # Extra block slots per query for page-aligned buckets.
SPLIT_WORDS = 10  # Number of 32-bit words in a split descriptor shared with the ring.
# Control bits: membership [0:4], block count [4:11], query count [11:14],
# then the first and last split flags of this interval.
CONTROL_BLOCKS_SHIFT = 4
CONTROL_QUERIES_SHIFT = 11
CONTROL_BEGIN = 1 << 14
CONTROL_END = 1 << 15


@dataclass(frozen=True)
class ReferenceSparseMetadata:
    """Device-resident schedule shared by the FIRST and REUSE score kernels.

    ``aiv_ranges[2 * core + owner]`` gives a half-open range of rows in
    ``split_kv``. An idle Vector block receives [0, 0). Each split records the
    compact page, control bits, first query, split count (first split only),
    two packed mapping offsets and four packed output ranges. The latter
    are defined only at interval boundaries.

    ``physical_starts`` lists source token offsets with 0xffffffff padding.
    Each compact page contains 64 / sparse_block_kv entries. ``mapping``
    restores original candidate positions within each query's uint16 row.
    Its stride is the candidate capacity in blocks, whereas scores use tokens.

    ``qblock_stats`` holds width, cost and two pairs of packed block counts
    at QBlock heads only. ``prepare_range_costs`` holds int64 segment costs.
    The remaining word buffers store uint32 bit patterns in int32 tensors.
    Only entries referenced by the schedule are initialized.
    """

    mapping: Any
    aiv_ranges: Any
    split_kv: Any
    physical_starts: Any
    qblock_stats: Any
    prepare_range_costs: Any


# Round a nonnegative cost or row boundary up without narrowing the intermediate sum.
@tla.jit
def _ceil64(value, divisor):
    return (value + divisor - tla.Int64(1)) // divisor


# Find the first QBlock head at or after the segment start, respecting request boundaries.
@tla.jit
def _align_begin(requests, first, rows):
    aligned = first
    if first < rows:
        request = requests[first].to(tla.Int32)
        start = first
        # Short request runs should not execute a loop proportional to row ID.
        for back in tla.range_constexpr(8):
            if start > 0 and start == first - back:
                if requests[start - 1].to(tla.Int32) == request:
                    start = start - 1
        if start == first - 8:
            search = tla.Int32(1)
            for probe in tla.range(0, first - 8, 1):
                if search != 0:
                    if requests[start - 1].to(tla.Int32) == request:
                        start = start - 1
                    else:
                        search = tla.Int32(0)
        aligned = min(rows, first + (BLOCK_Q - (first - start) % BLOCK_Q) % BLOCK_Q)
        for offset in tla.range(1, aligned - first + 1, 1):
            if first + offset < aligned:
                if requests[first + offset].to(tla.Int32) != request:
                    aligned = first + offset
    return aligned


# Compute QBlock statistics for one row segment and return its first aligned query.
# Only the owning Vector block publishes the local statistics to global memory.
@tla.jit
def _plan_segment(
    contexts,
    requests,
    stats,
    range_costs,
    output_stats,
    output_costs,
    segment,
    publish,
    rows,
    capacity: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    num_aivs: tla.Constexpr[int],
):
    row_count = tla.Int64(rows)
    aiv_count = tla.Int64(num_aivs)
    start = _ceil64(segment.to(tla.Int64) * row_count, aiv_count).to(tla.Int32)
    end = _ceil64((segment.to(tla.Int64) + tla.Int64(1)) * row_count, aiv_count).to(tla.Int32)
    subtotal = tla.Int64(0)
    query = start
    if start < end:
        query = _align_begin(requests, start, rows)
    first = query
    for index in tla.range(query, end, 1):
        if index == query:
            width = tla.Int32(1)
            request = requests[query].to(tla.Int32)
            for offset in tla.range_constexpr(1, BLOCK_Q):
                if width == offset and query + offset < rows:
                    if requests[query + offset].to(tla.Int32) == request:
                        width = width + 1
            count_sum = tla.Int32(0)
            count_max = tla.Int32(0)
            for pair in tla.range_constexpr(2):
                packed = tla.Int32(0)
                for member in tla.range_constexpr(2):
                    offset = 2 * pair + member
                    if offset < width:
                        context = contexts[query + offset].to(tla.Int64)
                        count = tla.min(tla.Int64(capacity), _ceil64(context, tla.Int64(block_kv))).to(tla.Int32)
                        packed = packed + count * (65536**member)
                        count_sum = count_sum + count
                        count_max = tla.max(count_max, count)
                stats[query * 4 + 2 + pair] = packed
                if publish:
                    output_stats[query * 4 + 2 + pair] = packed
            cost = tla.where(count_sum != 0, (count_max + count_sum) * block_kv + 4096 * width, 0)
            stats[query * 4] = width
            stats[query * 4 + 1] = cost
            if publish:
                output_stats[query * 4] = width
                output_stats[query * 4 + 1] = cost
            subtotal = subtotal + cost.to(tla.Int64)
            query = query + width
    range_costs[segment] = subtotal
    if publish:
        output_costs[segment] = subtotal
    return first


# First launch of the two-stage planner. Each Vector block writes one segment to global memory.
@tla.kernel
def _plan_qblocks(
    contexts: tla.Tensor,
    requests: tla.Tensor,
    stats: tla.Tensor,
    range_costs: tla.Tensor,
    rows: tla.Int32,
    capacity: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    num_aivs: tla.Constexpr[int],
) -> None:
    aiv = tla.arch.block_idx()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            lane, _, _ = tla.arch.thread_idx()
            if lane == 0:
                _plan_segment(
                    contexts,
                    requests,
                    stats,
                    range_costs,
                    stats,
                    range_costs,
                    aiv,
                    False,
                    rows,
                    capacity,
                    block_kv,
                    num_aivs,
                )
        tla.pipe_barrier(tla.pipes.ALL)


# Unpack the 16-bit candidate count for one query relative to its QBlock head.
@tla.jit
def _count(stats, query, offset):
    packed = stats[query * 4 + 2 + offset // 2].to(tla.Int32)
    divisor = 1 if offset % 2 == 0 else 65536
    return packed // divisor % 65536


# Estimate the candidate entries assigned to this Cube from the overlap of two cost intervals.
@tla.jit
def _selected(stats, query, prefix, cost, cost_begin, cost_end):
    selected = tla.Int64(0)
    if cost > tla.Int64(0) and prefix + cost > cost_begin:
        count01 = stats[query * 4 + 2].to(tla.Int32)
        count23 = stats[query * 4 + 3].to(tla.Int32)
        count = (count01 % 65536 + count01 // 65536 + count23 % 65536 + count23 // 65536).to(tla.Int64)
        overlap = min(prefix + cost, cost_end) - max(prefix, cost_begin)
        selected = _ceil64(overlap * count, cost)
    return selected


# Return the last key of a bounded probe and the number of entries it spans.
# Exhausted rows contribute INT32_MAX and consume zero entries.
@tla.jit
def _rank_probe(inputs, row, pos, end, step, capacity: tla.Constexpr[int]):
    steps = tla.min(step, end - pos)
    key = tla.Int32(2147483647)
    if steps > 0:
        key = inputs[row * capacity + pos + steps - 1].to(tla.Int32)
    return key, steps


# Locate a cut in the sorted candidate streams and return four row cursors plus the actual rank.
@tla.jit
def _partition(inputs, begins, ends, rank, total, active, capacity: tla.Constexpr[int]):
    # Advance all rows tied at the minimum probe key so a shared block
    # stays in a single partition even if the cut passes the requested rank.
    b0, b1, b2, b3 = begins
    e0, e1, e2, e3 = ends
    p0 = tla.max(b0, e0 + rank - total)
    p1 = tla.max(b1, e1 + rank - total)
    p2 = tla.max(b2, e2 + rank - total)
    p3 = tla.max(b3, e3 + rank - total)
    remaining = rank - ((p0 - b0) + (p1 - b1) + (p2 - b2) + (p3 - b3))
    shift = tla.where(active >= 3, 2, tla.where(active == 2, 1, 0))
    # SIMT cannot lower a dynamic while. At most four short probes exhaust
    # a row; every other step removes at least max(floor(remaining/4), 1).
    # The fixed bound allows 32 geometric steps and up to four short probes.
    for rank_step in tla.range(0, tla.min(rank, 36), 1):
        if remaining > 0:
            step = tla.max(remaining >> shift, 1)
            k0, n0 = _rank_probe(inputs, 0, p0, e0, step, capacity)
            k1, n1 = _rank_probe(inputs, 1, p1, e1, step, capacity)
            k2, n2 = _rank_probe(inputs, 2, p2, e2, step, capacity)
            k3, n3 = _rank_probe(inputs, 3, p3, e3, step, capacity)
            key = tla.min(tla.min(k0, k1), tla.min(k2, k3))
            n0 = tla.where(k0 == key, n0, 0)
            n1 = tla.where(k1 == key, n1, 0)
            n2 = tla.where(k2 == key, n2, 0)
            n3 = tla.where(k3 == key, n3, 0)
            p0, p1, p2, p3 = p0 + n0, p1 + n1, p2 + n2, p3 + n3
            remaining = remaining - (n0 + n1 + n2 + n3)
    return p0, p1, p2, p3, rank - remaining


# Compute an inclusive sum across one 32-lane warp using five shuffle steps.
@tla.jit
def _warp_prefix(value, lane):
    for shift in tla.range_constexpr(5):
        delta = 1 << shift
        previous = tla.arch.shuffle_sync_up(value, delta)
        value = value + tla.where(lane >= delta, previous, 0)
    return value


# Translate a logical block ID through the request page table into a physical token offset.
@tla.jit
def _physical_start(
    table, query, key, logical_pages: tla.Constexpr[int], page_kv: tla.Constexpr[int], block_kv: tla.Constexpr[int]
):
    per_page = page_kv // block_kv
    page_shift = 4 if per_page == 16 else (3 if per_page == 8 else 2)
    # A staged single-row table uses a zero row pitch.
    page = table[query * logical_pages + (key >> page_shift)].to(tla.Int32)
    return page * page_kv + (key & (per_page - 1)) * block_kv


# Reject unequal lengths or endpoints before comparing all remaining keys cooperatively.
@tla.jit
def _identical_slices(inputs, scratch, begins, ends, width, tid, capacity: tla.Constexpr[int]):
    count = ends[0] - begins[0]
    same = (count > 0).to(tla.Int32)
    if count > 0:
        first = inputs[begins[0]].to(tla.Int32)
        last = inputs[ends[0] - 1].to(tla.Int32)
        for row in tla.range_constexpr(1, BLOCK_Q):
            if row < width:
                if ends[row] - begins[row] != count:
                    same = tla.Int32(0)
                else:
                    different_first = inputs[row * capacity + begins[row]].to(tla.Int32) != first
                    different_last = inputs[row * capacity + ends[row] - 1].to(tla.Int32) != last
                    if different_first | different_last:
                        same = tla.Int32(0)

        if same != 0:
            mismatch = tla.Int32(0)
            for i in tla.range(tid, count, MERGE_THREADS):
                value = inputs[begins[0] + i].to(tla.Int32)
                for q in tla.range_constexpr(1, BLOCK_Q):
                    if q < width:
                        if inputs[q * capacity + begins[q] + i].to(tla.Int32) != value:
                            mismatch = tla.Int32(1)
            lane, warp = tid % WARP, tid // WARP
            subtotal = _warp_prefix(mismatch, lane)
            if lane == WARP - 1:
                scratch[warp] = subtotal
            tla.arch.sync_threads()
            for column in tla.range_constexpr(MERGE_THREADS // WARP):
                if scratch[column].to(tla.Int32) != 0:
                    same = tla.Int32(0)
            tla.arch.sync_threads()
    return same


# Emit one shared copy of identical candidate slices and undo each physical pair swap in the map.
@tla.jit
def _write_identical_bucket(
    inputs,
    table,
    physical,
    mapping,
    layout,
    query,
    width,
    physical_begin,
    begins,
    entries,
    tid,
    logical_pages: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    page_kv: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
):
    # A single membership mask remains when all the sliced candidate lists are equal.
    blocks_per_page = PAGE_TOKENS // block_kv
    row_capacity = capacity
    padded = (entries + blocks_per_page - 1) // blocks_per_page * blocks_per_page
    mask = (1 << width) - 1
    for pair in tla.range(2 * tid, padded, 2 * MERGE_THREADS):
        left, right = tla.UInt32(0xFFFFFFFF), tla.UInt32(0xFFFFFFFF)
        if pair < entries:
            left = _physical_start(
                table, query, inputs[begins[0] + pair].to(tla.Int32), logical_pages, page_kv, block_kv
            ).to(tla.UInt32)
        if pair + 1 < entries:
            right = _physical_start(
                table, query, inputs[begins[0] + pair + 1].to(tla.Int32), logical_pages, page_kv, block_kv
            ).to(tla.UInt32)
        physical[physical_begin + pair] = tla.where(left > right, right, left).to(tla.Int32)
        physical[physical_begin + pair + 1] = tla.where(left > right, left, right).to(tla.Int32)
        swap = (left > right).to(tla.Int32)
        for q in tla.range_constexpr(BLOCK_Q):
            if q < width:
                base = (query + q) * row_capacity + begins[q]
                if pair < entries:
                    mapping[base + pair] = (begins[q] + pair + swap).to(tla.UInt16)
                if pair + 1 < entries:
                    mapping[base + pair + 1] = (begins[q] + pair + 1 - swap).to(tla.UInt16)
    if tid < BUCKETS:
        layout[tid] = tla.where(tid == mask, entries, 0)
        layout[BUCKETS + tid] = tla.where(tid > mask, padded, 0)
        for row in tla.range_constexpr(BLOCK_Q):
            layout[(2 + row) * BUCKETS + tid] = tla.where((tid > mask) & (row < width), entries, 0)
    if tid == 0:
        layout[6 * BUCKETS] = padded


# The specialized SIMT merge writes per-thread record counts and the
# identical-slices flag into starts. Scatter later reuses that space for addresses.
_MERGE_C = r"""
#include "kernel_operator.h"
#include <simt_api/asc_simt.h>
namespace qsli_union {
using U = unsigned;
using Buf = __ubuf__ volatile U*;

// Positions are absolute within each sorted row. A cut crossing an equal
// key consumes the entire tie so adjacent partitions never repeat a key.
template<int N>
__simt_callee__ __aicore__ inline U cut(Buf x, U* pos, const U* end, U rank, U count) {
    if constexpr (N == 2) {
        // Merge-path partition. Prefer row 0 on equality, then include
        // the matching row 1 key if the rank bisects an equal pair.
        U a = end[0] - pos[0], b = end[1] - pos[1];
        U lo = rank > b ? rank - b : 0, hi = rank < a ? rank : a;
        while (lo < hi) {
            U mid = (lo + hi) >> 1;
            if (x[pos[0] + mid] <= x[2048 + pos[1] + rank - mid - 1]) lo = mid + 1;
            else hi = mid;
        }
        pos[0] += lo;
        pos[1] += rank - lo;
        if (lo && pos[1] < end[1] && x[pos[0] - 1] == x[2048 + pos[1]]) {
            ++pos[1];
            ++rank;
        }
        return rank;
    }
    int left = rank;
    U live = 0;
    #pragma unroll
    for (int q=0; q<N; ++q) {
        live += pos[q] < end[q];
        U rest = count - (end[q] - pos[q]);
        U skip = rank > rest ? rank - rest : 0;
        pos[q] += skip;
        left -= skip;
    }
    // Probe a common rank in each sorted row. At most N * step keys
    // precede the minimum probe, so every strictly smaller key is safe.
    // Leave a 64-key margin for skew. A failed probe falls through
    // to the exact partition loop without skipping that row.
    constexpr U margin = 64;
    if (left >= N * (margin + 1)) {
        U step = static_cast<U>(left) / N;
        U low = ~0u;
        #pragma unroll
        for (int q=0; q<N; ++q) {
            if (end[q] - pos[q] > step) {
                U probe = x[q*2048 + pos[q] + step];
                low = probe < low ? probe : low;
            }
        }
        #pragma unroll
        for (int q=0; q<N; ++q) {
            U n = end[q] - pos[q];
            U skip = n < step - margin ? n : step - margin;
            if (skip && x[q*2048 + pos[q] + skip - 1] < low) {
                pos[q] += skip;
                left -= skip;
            }
        }
    }
    while (left > 0) {
        U step = static_cast<U>(left) >> ((live > 1) + (live > 2));
        if (!step) step = 1;
        U key[N], delta[N], low = ~0u;
        #pragma unroll
        for (int q=0; q<N; ++q) {
            U n = end[q] - pos[q];
            delta[q] = n < step ? n : step;
            key[q] = delta[q] ? x[q*2048 + pos[q]+delta[q]-1] : ~0u;
            low = key[q] < low ? key[q] : low;
        }
        #pragma unroll
        for (int q=0; q<N; ++q) {
            U advance = key[q] == low ? delta[q] : 0;
            pos[q] += advance;
            left -= advance;
        }
    }
    return rank - left;
}

__simt_callee__ __aicore__ inline U scan_sum(U n, U lane) {
    #pragma unroll
    for (U d=1; d<32; d*=2) {
        U prior=asc_shfl_up(n,d);
        if (lane>=d) n+=prior;
    }
    return n;
}

template<int N>
__simt_vf__ __launch_bounds__(256) inline void merge(Buf x, Buf rec, Buf hist, Buf sizes,
        Buf state, Buf layout, U width, U c0,U c1,U c2,U c3,U lo,U hi) {
    U t = threadIdx.x;
    if (t < 2) {
        U pos[4] = {}, ends[4] = {c0,c1,c2,c3};
        U consumed = cut<N>(x,pos,ends,t ? hi : lo,c0+c1+c2+c3);
        #pragma unroll
        for (int q=0; q<4; ++q) state[2+5*t+q] = pos[q];
        state[6+5*t] = consumed;
    }
    asc_syncthreads();
    if (state[11] <= state[6]) return;
    // The starts array is idle until the DSL scatter. Reserve [0,256)
    // for record counts, [256,264) for warp votes and [264] for equality.
    U len=state[7]-state[2];
    bool same=len!=0;
    #pragma unroll
    for (int q=1; q<N; ++q) {
        if (len && q<width && (state[7+q]-state[2+q]!=len ||
            x[state[2]]!=x[q*2048+state[2+q]] ||
            x[state[7]-1]!=x[q*2048+state[7+q]-1])) same=false;
    }
    if (same && width>1) {
        U diff=0;
        for (U i=t;i<len;i+=256) {
            U key=x[state[2]+i];
            #pragma unroll
            for (int q=1;q<N;++q)
                if (q<width) diff |= key!=x[q*2048+state[2+q]+i];
        }
        U votes=scan_sum(diff,t&31);
        if ((t&31)==31) sizes[256+(t>>5)]=votes;
        asc_syncthreads();
        #pragma unroll
        for (int w=0;w<8;++w) if (sizes[256+w]) same=false;
    }
    if (t==0) sizes[264]=same;
    if (same) return;
    U count = state[11]-state[6], col = t ^ (t>>5);
    #pragma unroll
    for (int b=0; b<(1<<N); ++b) hist[b*256+col]=0;
    U pos[4]={}, ends[4]={};
    #pragma unroll
    for (int q=0; q<N; ++q) {pos[q]=state[2+q]; ends[q]=state[7+q];}
    U used=cut<N>(x,pos,ends,(t*count)>>8,count), n=0;
    while (used < ((t+1)*count >> 8)) {
        U low=~0u, key[N], mask=0;
        #pragma unroll
        for (int q=0;q<N;++q) {
            key[q]=pos[q]<ends[q] ? x[q*2048+pos[q]] : ~0u;
            low=key[q]<low ? key[q] : low;
        }
        U dst=n*768+t;
        rec[dst]=low;
        U a=pos[0] | (pos[1]<<16);
        rec[dst+512]=pos[2] | (pos[3]<<16);
        #pragma unroll
        for (int q=0;q<N;++q) {
            U take=key[q]==low;
            mask |= take<<q;
            pos[q]+=take;
            used+=take;
        }
        rec[dst+256]=a | (mask<<12);
        U h=mask*256+col;
        hist[h]=hist[h]+1;
        ++n;
    }
    sizes[t]=n;
    asc_syncthreads();
    U lane=t&31, warp=t>>5;
    // The following VF reads all 16 counts even for a two-row union.
    if (N == 2 && t >= 4 && t < 16) layout[t] = 0;
    #pragma unroll
    for (U bucket=warp;bucket<(1<<N);bucket+=8) {
        U val[8], sum=0;
        #pragma unroll
        for (U j=0;j<8;j++) {
            U k=lane*8+j;
            val[j]=hist[bucket*256+(k^(k>>5))];
            sum+=val[j];
        }
        U incl=scan_sum(sum,lane), offset=incl-sum;
        #pragma unroll
        for (U j=0;j<8;j++) {
            U k=lane*8+j;
            hist[bucket*256+(k^(k>>5))]=offset;
            offset+=val[j];
        }
        if (lane==31) layout[bucket]=incl;
    }
}
}
extern "C" __aicore__ __attribute__((always_inline)) void qsli_merge(
    uint64_t x,uint64_t rec,uint64_t hist,uint64_t sizes,uint64_t state,uint64_t layout,
    int c0,int c1,int c2,int c3,int lo,int hi,int width) {
    using namespace qsli_union;
    #define QSLI_RUN(N) asc_vf_call<merge<N>>(cce::dim3(256), (Buf)x,(Buf)rec,(Buf)hist,(Buf)sizes,(Buf)state,(Buf)layout, (U)width, (U)c0,(U)c1,(U)c2,(U)c3,(U)lo,(U)hi)
    if (width==2) QSLI_RUN(2);
    else QSLI_RUN(4);
    #undef QSLI_RUN
}
"""


# Bind the specialized 2048-block merge to the same scratch buffers used by the generic path.
@tla.extern(source=_MERGE_C, name="qsli_merge")
def _merge(
    x: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    rec: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    sizes: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    state: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    layout: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    c0: tla.Int32,
    c1: tla.Int32,
    c2: tla.Int32,
    c3: tla.Int32,
    lo: tla.Int32,
    hi: tla.Int32,
    width: tla.Int32,
) -> None: ...


# Group distinct blocks by query membership and build the inverse map in compact traversal order.
@tla.jit
def _bucket_interval(
    inputs,
    table,
    physical,
    mapping,
    records,
    starts,
    histogram,
    layout,
    query,
    width,
    physical_begin,
    begins,
    ends,
    entries,
    tid,
    capacity: tla.Constexpr[int],
    logical_pages: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    page_kv: tla.Constexpr[int],
):
    blocks_per_page = PAGE_TOKENS // block_kv
    row_capacity = capacity
    warps = MERGE_THREADS // WARP
    lane, warp = tid % WARP, tid // WARP
    b0, b1, b2, b3 = begins
    e0, e1, e2, e3 = ends
    identical = tla.Int32(1)
    if tla.const_expr(capacity == 2048):
        # Scratch slot 264 is the flag published by the specialized merge.
        identical = starts[264].to(tla.Int32)
    elif width > 1:
        identical = _identical_slices(inputs, histogram, begins, ends, width, tid, capacity).to(tla.Int32)
    if identical != 0:
        _write_identical_bucket(
            inputs,
            table,
            physical,
            mapping,
            layout,
            query,
            width,
            physical_begin,
            begins,
            e0 - b0,
            tid,
            logical_pages,
            block_kv,
            page_kv,
            capacity,
        )
    else:
        # One histogram column and one bounded, strided record stream per thread.
        hist_col = tid ^ warp
        if tla.const_expr(capacity == 2048):
            num_records = starts[tid].to(tla.Int32)
        else:
            for mask in tla.range_constexpr(BUCKETS):
                histogram[mask * MERGE_THREADS + hist_col] = 0
            active = (
                (e0 > b0).to(tla.Int32) + (e1 > b1).to(tla.Int32) + (e2 > b2).to(tla.Int32) + (e3 > b3).to(tla.Int32)
            )
            p0, p1, p2, p3, consumed = _partition(
                inputs, begins, ends, (tid * entries) >> MERGE_SHIFT, entries, active, capacity
            )
            input_end = ((tid + 1) * entries) >> MERGE_SHIFT
            num_records = tla.Int32(0)
            for merge_step in tla.range((tid * entries) >> MERGE_SHIFT, input_end, 1):
                if consumed < input_end:
                    k0, _ = _rank_probe(inputs, 0, p0, e0, 1, capacity)
                    k1, _ = _rank_probe(inputs, 1, p1, e1, 1, capacity)
                    k2, _ = _rank_probe(inputs, 2, p2, e2, 1, capacity)
                    k3, _ = _rank_probe(inputs, 3, p3, e3, 1, capacity)
                    merge_key = tla.min(tla.min(k0, k1), tla.min(k2, k3))
                    m0, m1 = (k0 == merge_key).to(tla.Int32), (k1 == merge_key).to(tla.Int32)
                    m2, m3 = (k2 == merge_key).to(tla.Int32), (k3 == merge_key).to(tla.Int32)
                    merge_mask = m0 + 2 * m1 + 4 * m2 + 8 * m3
                    merge_record = num_records * (3 * MERGE_THREADS) + tid
                    records[merge_record] = merge_key
                    records[merge_record + MERGE_THREADS] = p0 + merge_mask * 4096 + p1 * 65536
                    records[merge_record + 2 * MERGE_THREADS] = p2 + p3 * 65536
                    merge_h = merge_mask * MERGE_THREADS + hist_col
                    histogram[merge_h] = histogram[merge_h].to(tla.Int32) + 1
                    p0, p1, p2, p3 = p0 + m0, p1 + m1, p2 + m2, p3 + m3
                    consumed = consumed + m0 + m1 + m2 + m3
                    num_records = num_records + 1
            tla.arch.sync_threads()

        if tla.const_expr(capacity != 2048):
            # Each warp scans its buckets in sorted partition order, with eight
            # adjacent partition counts per lane, as in the pin.
            for bucket in tla.range(warp, BUCKETS, warps):
                lane_blocks = tla.Int32(0)
                for scan_i in tla.range_constexpr(warps):
                    scan_part = lane * warps + scan_i
                    scan_h = bucket * MERGE_THREADS + (scan_part ^ (scan_part // WARP))
                    lane_blocks = lane_blocks + histogram[scan_h].to(tla.Int32)
                scan_prefix = _warp_prefix(lane_blocks, lane)
                scan_offset = scan_prefix - lane_blocks
                for scan_i in tla.range_constexpr(warps):
                    scan_part = lane * warps + scan_i
                    scan_h = bucket * MERGE_THREADS + (scan_part ^ (scan_part // WARP))
                    scan_count = histogram[scan_h].to(tla.Int32)
                    histogram[scan_h] = scan_offset
                    scan_offset = scan_offset + scan_count
                if lane == WARP - 1:
                    layout[bucket] = scan_prefix
            tla.arch.sync_threads()

        count = tla.Int32(0)
        if lane < BUCKETS:
            count = layout[lane].to(tla.Int32)
        # Physical placement includes page padding, but query mappings
        # count only valid blocks in buckets containing that query.
        aligned = (count + blocks_per_page - 1) // blocks_per_page * blocks_per_page
        layout_padded = tla.Int32(0)
        if warp == 0:
            layout_prefix = _warp_prefix(aligned, lane)
            layout_padded = tla.arch.shuffle_sync(layout_prefix, WARP - 1)
            if lane < BUCKETS:
                layout[BUCKETS + lane] = layout_prefix - aligned
            if lane == 0:
                layout[6 * BUCKETS] = layout_padded
        if warp < BLOCK_Q:
            selected = tla.where((lane >> warp) & 1 != 0, count, 0)
            query_prefix = _warp_prefix(selected, lane)
            if lane < BUCKETS:
                layout[(2 + warp) * BUCKETS + lane] = query_prefix - selected
        tla.arch.sync_threads()

        # Scatter by the exclusive partition prefixes; only that thread updates its scatter_cursor.
        for scatter_i in tla.range(0, num_records, 1):
            scatter_record = scatter_i * (3 * MERGE_THREADS) + tid
            scatter_key = records[scatter_record].to(tla.Int32)
            scatter_mask = (records[scatter_record + MERGE_THREADS].to(tla.Int32) >> 12) & (BUCKETS - 1)
            scatter_h = scatter_mask * MERGE_THREADS + hist_col
            scatter_cursor = histogram[scatter_h].to(tla.Int32)
            scatter_offset = layout[BUCKETS + scatter_mask].to(tla.Int32) + scatter_cursor
            starts[scatter_offset] = _physical_start(table, query, scatter_key, logical_pages, page_kv, block_kv)
            histogram[scatter_h] = scatter_cursor + 1
            records[scatter_record] = scatter_offset
        if tid < BUCKETS:
            scatter_base = layout[BUCKETS + tid].to(tla.Int32)
            for pad in tla.range(count, aligned, 1):
                starts[scatter_base + pad] = -1
        tla.arch.sync_threads()

        # Scatter has finished reading the histogram. Reuse it for the inverse
        # mapping, accounting for the unsigned sort that moves padding to the right.
        for assemble_i in tla.range(0, num_records, 1):
            assemble_record = assemble_i * (3 * MERGE_THREADS) + tid
            assemble_offset = records[assemble_record].to(tla.Int32)
            packed01 = records[assemble_record + MERGE_THREADS].to(tla.Int32)
            packed23 = records[assemble_record + 2 * MERGE_THREADS].to(tla.Int32)
            assemble_mask = (packed01 >> 12) & (BUCKETS - 1)
            assemble_pair = assemble_offset & -2
            assemble_swap = starts[assemble_pair].to(tla.UInt32) > starts[assemble_pair + 1].to(tla.UInt32)
            assemble_cursor = (assemble_offset - layout[BUCKETS + assemble_mask].to(tla.Int32)) ^ assemble_swap.to(
                tla.Int32
            )
            for assemble_q in tla.range_constexpr(BLOCK_Q):
                if (assemble_mask >> assemble_q) & 1 != 0:
                    packed = packed01 if assemble_q < 2 else packed23
                    original = (packed >> ((assemble_q % 2) * 16)) & 4095
                    assemble_dest = layout[(2 + assemble_q) * BUCKETS + assemble_mask].to(tla.Int32) + assemble_cursor
                    histogram[assemble_q * capacity + assemble_dest] = original
        tla.arch.sync_threads()
        for pair in tla.range(2 * tid, layout[6 * BUCKETS].to(tla.Int32), 2 * MERGE_THREADS):
            left, right = starts[pair].to(tla.UInt32), starts[pair + 1].to(tla.UInt32)
            physical[physical_begin + pair] = tla.where(left > right, right, left).to(tla.Int32)
            physical[physical_begin + pair + 1] = tla.where(left > right, left, right).to(tla.Int32)
        for q in tla.range_constexpr(BLOCK_Q):
            for i in tla.range(tid, ends[q] - begins[q], MERGE_THREADS):
                dest = (query + q) * row_capacity + begins[q] + i
                mapping[dest] = histogram[q * capacity + i].to(tla.UInt16)
    tla.arch.sync_threads()


# Pack a ring descriptor. Physical offsets are in compact pages, map offsets in blocks,
# and the low and high halves of each output range are the start and length in tokens.
@tla.jit
def _store_split(
    splits,
    query,
    width,
    physical_begin,
    split_begin,
    begins,
    ends,
    mask,
    idx,
    total,
    count,
    base,
    pos,
    map0,
    map1,
    map2,
    map3,
    block_kv: tla.Constexpr[int],
    blocks_per_split: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
):
    blocks_per_page = PAGE_TOKENS // block_kv
    row_capacity = capacity
    word = (split_begin + idx) * SPLIT_WORDS
    n = tla.min(blocks_per_split, count - pos)
    control = mask + n * (1 << CONTROL_BLOCKS_SHIFT) + width * (1 << CONTROL_QUERIES_SHIFT)
    control = control + tla.where(idx == 0, CONTROL_BEGIN, 0) + tla.where(idx == total - 1, CONTROL_END, 0)
    splits[word] = physical_begin // blocks_per_page + (base + pos) // blocks_per_page
    splits[word + 1] = control
    splits[word + 2] = query
    splits[word + 3] = tla.where(idx == 0, total, 0)
    maps = (map0, map1, map2, map3)
    for pair in tla.range_constexpr(2):
        pair_mask = (mask >> (2 * pair)) % 4
        left = begins[2 * pair] + maps[2 * pair] + pos
        right = row_capacity + begins[2 * pair + 1] + maps[2 * pair + 1] + pos
        packed = tla.where(pair_mask == 2, right, tla.where(pair_mask != 0, left, 0))
        splits[word + 4 + pair] = packed + tla.where(pair_mask == 3, right * 65536, 0)
    if idx == 0 or idx == total - 1:
        for q in tla.range_constexpr(BLOCK_Q):
            splits[word + 6 + q] = begins[q] * block_kv + (ends[q] - begins[q]) * block_kv * 65536


# Divide each membership bucket into score tiles and return the total split count.
@tla.jit
def _emit_splits(
    splits,
    layout,
    query,
    width,
    physical_begin,
    split_begin,
    begins,
    ends,
    tid,
    block_kv: tla.Constexpr[int],
    blocks_per_split: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
):
    total = tla.Int32(0)
    if width == 1:
        count = ends[0] - begins[0]
        total = (count + blocks_per_split - 1) // blocks_per_split
        for idx in tla.range(tid, total, MERGE_THREADS):
            _store_split(
                splits,
                query,
                width,
                physical_begin,
                split_begin,
                begins,
                ends,
                1,
                idx,
                total,
                count,
                0,
                idx * blocks_per_split,
                0,
                0,
                0,
                0,
                block_kv,
                blocks_per_split,
                capacity,
            )
    else:
        lane, warp = tid % WARP, tid // WARP
        count, base = tla.Int32(0), tla.Int32(0)
        map0, map1, map2, map3 = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
        if lane < BUCKETS:
            count = layout[lane].to(tla.Int32)
            base = layout[BUCKETS + lane].to(tla.Int32)
            map0 = layout[2 * BUCKETS + lane].to(tla.Int32)
            map1 = layout[3 * BUCKETS + lane].to(tla.Int32)
            map2 = layout[4 * BUCKETS + lane].to(tla.Int32)
            map3 = layout[5 * BUCKETS + lane].to(tla.Int32)
        n = (count + blocks_per_split - 1) // blocks_per_split
        # A bucket is shared when it contains queries in both pairs (0, 1) and (2, 3).
        in0, in1 = lane % 4 != 0, (lane >> 2) % 4 != 0
        shared = _warp_prefix(tla.where(in0 and in1, n, 0), lane)
        private0 = _warp_prefix(tla.where(in0 and not in1, n, 0), lane)
        private1 = _warp_prefix(tla.where(in1 and not in0, n, 0), lane)
        all_splits = _warp_prefix(n, lane)
        num_shared = tla.arch.shuffle_sync(shared, WARP - 1)
        num_private0 = tla.arch.shuffle_sync(private0, WARP - 1)
        num_private1 = tla.arch.shuffle_sync(private1, WARP - 1)
        total = tla.arch.shuffle_sync(all_splits, WARP - 1)
        bucket_begin = tla.where(in0 and in1, shared, tla.where(in0, private0, private1)) - n
        for batch in tla.range(warp * WARP, total, MERGE_THREADS):
            valid = batch + lane < total
            rank = tla.min(batch + lane, total - 1)
            mask = tla.Int32(0)
            for i in tla.range_constexpr(4):
                step = BUCKETS >> (i + 1)
                end = tla.arch.shuffle_sync(all_splits, mask + step - 1)
                mask = mask + tla.where(end <= rank, step, 0)
            chunk = rank - tla.arch.shuffle_sync(all_splits - n, mask)
            bucket_count = tla.arch.shuffle_sync(count, mask)
            bucket_base = tla.arch.shuffle_sync(base, mask)
            local = tla.arch.shuffle_sync(bucket_begin, mask) + chunk
            m0 = tla.arch.shuffle_sync(map0, mask)
            m1 = tla.arch.shuffle_sync(map1, mask)
            m2 = tla.arch.shuffle_sync(map2, mask)
            m3 = tla.arch.shuffle_sync(map3, mask)
            # Schedule shared tiles first, then alternate private tiles until
            # one query pair runs out. The longer queue fills the remaining slots.
            idx = local
            if mask % 4 == 0:
                idx = num_shared + local + tla.min(local + 1, num_private0)
            elif (mask >> 2) % 4 == 0:
                idx = num_shared + local + tla.min(local, num_private1)
            if valid:
                _store_split(
                    splits,
                    query,
                    width,
                    physical_begin,
                    split_begin,
                    begins,
                    ends,
                    mask,
                    idx,
                    total,
                    bucket_count,
                    bucket_base,
                    chunk * blocks_per_split,
                    m0,
                    m1,
                    m2,
                    m3,
                    block_kv,
                    blocks_per_split,
                    capacity,
                )
    return total


# Partition work by Cube cost, then assign each intersecting QBlock slice to one Vector owner.
# Each owner writes a disjoint interval of split records and publishes its two endpoints.
@tla.jit
def _emit_intervals(
    contexts: tla.Tensor,
    requests: tla.Tensor,
    sparse: tla.Tensor,
    table: tla.Tensor,
    output_stats: tla.Tensor,
    output_costs: tla.Tensor,
    ranges: tla.Tensor,
    physical: tla.Tensor,
    mapping: tla.Tensor,
    splits: tla.Tensor,
    rows,
    capacity: tla.Constexpr[int],
    logical_pages: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    page_kv: tla.Constexpr[int],
    cores: tla.Constexpr[int],
    blocks_per_split: tla.Constexpr[int],
    max_splits: tla.Constexpr[int],
    fused: tla.Constexpr[bool],
    arena,
    aiv,
) -> None:
    blocks_per_page = PAGE_TOKENS // block_kv
    # ceil(total / threads) bounds each thread's merge records even when its
    # starting cut advances over a tie and its last record crosses the end rank.
    record_words = (BLOCK_Q * capacity + MERGE_THREADS - 1) // MERGE_THREADS * 3 * MERGE_THREADS
    start_words = BLOCK_Q * capacity + BUCKETS * blocks_per_page
    input_words = BLOCK_Q * capacity
    hist_words = max(BUCKETS * MERGE_THREADS, input_words)
    num_aivs = 2 * cores
    records_offset = 0
    starts_offset = records_offset + 4 * record_words
    inputs_offset = starts_offset + 4 * start_words
    histogram_offset = inputs_offset + 4 * input_words
    # UB offsets are bytes. State uses two cursor words followed by two
    # partition cuts, each storing four candidate positions and a consumed rank.
    state_offset = histogram_offset + 4 * hist_words
    layout_offset = state_offset + 64
    stats_offset = layout_offset + 416
    range_costs_offset = stats_offset + ((384 * 16 + 31) // 32) * 32
    heads_offset = range_costs_offset + ((num_aivs * 8 + 31) // 32) * 32
    records = tla.make_tensor(
        tla.recast_ptr(arena + records_offset, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(record_words), tla.make_stride(1)),
    )
    starts = tla.make_tensor(
        tla.recast_ptr(arena + starts_offset, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(start_words), tla.make_stride(1)),
    )
    inputs = tla.make_tensor(
        tla.recast_ptr(arena + inputs_offset, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(input_words), tla.make_stride(1)),
    )
    histogram = tla.make_tensor(
        tla.recast_ptr(arena + histogram_offset, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(hist_words), tla.make_stride(1)),
    )
    state = tla.make_tensor(
        tla.recast_ptr(arena + state_offset, dtype=tla.Int32), tla.make_layout(tla.make_shape(12), tla.make_stride(1))
    )
    layout = tla.make_tensor(
        tla.recast_ptr(arena + layout_offset, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(6 * BUCKETS + 1), tla.make_stride(1)),
    )
    if tla.const_expr(fused):
        stats = tla.make_tensor(
            tla.recast_ptr(arena + stats_offset, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(384 * 4), tla.make_stride(1)),
        )
        range_costs = tla.make_tensor(
            tla.recast_ptr(arena + range_costs_offset, dtype=tla.Int64),
            tla.make_layout(tla.make_shape(num_aivs), tla.make_stride(1)),
        )
        heads = tla.make_tensor(
            tla.recast_ptr(arena + heads_offset, dtype=tla.Int32),
            tla.make_layout(tla.make_shape(num_aivs), tla.make_stride(1)),
        )
    else:
        stats, range_costs = output_stats, output_costs
    sp_ready = tla.flag("meta_sp_ready", tla.pipes.MTE2, tla.pipes.VECTOR)
    sp_free = tla.flag("meta_sp_free", tla.pipes.VECTOR, tla.pipes.MTE2)
    if tla.const_expr(fused):
        # The merge arena is idle during planning. Reserve two aligned 384-row
        # views and DMA only the active prefix, including non-aligned tails.
        ptr = tla.recast_ptr(arena, dtype=tla.Int32)
        plan_layout = tla.make_layout(tla.make_shape(1, rows), tla.make_stride(rows, 1), layoutTag=tla.arch.RowMajor)
        tla.copy(tla.make_tensor(ptr, plan_layout), tla.make_tensor(contexts.ptr, plan_layout))
        tla.copy(tla.make_tensor(ptr + 384, plan_layout), tla.make_tensor(requests.ptr, plan_layout))
        tla.set_flag(sp_ready)
        tla.wait_flag(sp_ready)
        vec = tla.make_layout(tla.make_shape(384), tla.make_stride(1))
        plan_contexts = tla.make_tensor(ptr, vec)
        plan_requests = tla.make_tensor(ptr + 384, vec)
        plan_threads = 3 * WARP if cores == EXTENDED_PLAN_CORES else FUSED_PLAN_THREADS
        with tla.vec.func(mode="simt", thread_block_dim=plan_threads):
            tid, _, _ = tla.arch.thread_idx()
            if tid < num_aivs:
                heads[tid] = _plan_segment(
                    plan_contexts,
                    plan_requests,
                    stats,
                    range_costs,
                    output_stats,
                    output_costs,
                    tid,
                    tid == aiv,
                    rows,
                    capacity,
                    block_kv,
                    num_aivs,
                )
            # Scan two segments per lane. On 28 cores the last four lanes
            # contribute zero but still participate in every warp shuffle.
            if tla.const_expr(cores == 28 or cores == WARP):
                tla.arch.sync_threads()
                if tid < WARP:
                    left = tla.Int32(0)
                    right = tla.Int32(0)
                    if tid < cores:
                        left = range_costs[tid * 2].to(tla.Int32)
                        right = range_costs[tid * 2 + 1].to(tla.Int32)
                    inclusive = _warp_prefix(left + right, tid)
                    if tid < cores:
                        range_costs[tid * 2] = (inclusive - right).to(tla.Int64)
                        range_costs[tid * 2 + 1] = inclusive.to(tla.Int64)
            if tla.const_expr(cores == EXTENDED_PLAN_CORES):
                # All 72 segment costs must be visible before warp 0 reads them.
                # Its first 24 lanes scan triples. Padded lanes join every shuffle.
                tla.arch.sync_threads()
                if tid < WARP:
                    base = tid * 3
                    first_cost = tla.Int32(0)
                    second_cost = tla.Int32(0)
                    last_cost = tla.Int32(0)
                    if base < num_aivs:
                        first_cost = range_costs[base].to(tla.Int32)
                        second_cost = range_costs[base + 1].to(tla.Int32)
                        last_cost = range_costs[base + 2].to(tla.Int32)
                    inclusive = _warp_prefix(first_cost + second_cost + last_cost, tid)
                    if base < num_aivs:
                        range_costs[base] = (inclusive - last_cost - second_cost).to(tla.Int64)
                        range_costs[base + 1] = (inclusive - last_cost).to(tla.Int64)
                        range_costs[base + 2] = inclusive.to(tla.Int64)
        tla.pipe_barrier(tla.pipes.ALL)
    core = aiv // 2
    total_cost = tla.Int64(0)
    use_prefix = fused and (cores == 28 or cores == WARP or cores == EXTENDED_PLAN_CORES)
    if tla.const_expr(use_prefix):
        total_cost = range_costs[num_aivs - 1].to(tla.Int64)
    else:
        for sum_segment in tla.range(0, cores * 2, 1):
            total_cost = total_cost + range_costs[sum_segment].to(tla.Int64)
    core_count = tla.Int64(cores)
    cost_begin = _ceil64(total_cost * core.to(tla.Int64), core_count)
    cost_end = _ceil64(total_cost * (core.to(tla.Int64) + tla.Int64(1)), core_count)
    prefix, initial_prefix = tla.Int64(0), total_cost
    next_query = tla.Int32(rows)
    # Locate the first inclusive prefix strictly greater than this core's cost boundary.
    if tla.const_expr(use_prefix):
        if total_cost > tla.Int64(0):
            pos = tla.Int32(0)
            initial_prefix = tla.Int64(0)
            if tla.const_expr(cores == EXTENDED_PLAN_CORES):
                # Skip the first eight segments when possible, leaving at most 64 to search.
                if range_costs[7].to(tla.Int64) <= cost_begin:
                    pos = tla.Int32(8)
                    initial_prefix = range_costs[7].to(tla.Int64)
            for bit in tla.range_constexpr(6):
                stride = WARP >> bit
                # For 28 cores the probes reach 32, 48, then at most 56.
                # Segment 56 holds the total, strictly above cost_begin.
                edge = range_costs[pos + stride - 1].to(tla.Int64)
                if edge <= cost_begin:
                    pos = pos + stride
                    initial_prefix = edge
            next_query = heads[pos].to(tla.Int32)
    else:
        next_query = tla.Int32(rows)
        initial_prefix = total_cost
        prefix = tla.Int64(0)
        for segment in tla.range(0, cores * 2, 1):
            next_prefix = prefix + range_costs[segment].to(tla.Int64)
            if prefix <= cost_begin and cost_begin < next_prefix:
                if tla.const_expr(fused):
                    next_query = heads[segment].to(tla.Int32)
                else:
                    segment_first = _ceil64(segment.to(tla.Int64) * tla.Int64(rows), tla.Int64(num_aivs)).to(tla.Int32)
                    next_query = _align_begin(requests, segment_first, rows)
                initial_prefix = prefix
            prefix = next_prefix
    prefix = initial_prefix
    probe = next_query
    estimated = tla.Int64(0)
    while probe < rows and prefix < cost_end:
        probe_cost = stats[probe * 4 + 1].to(tla.Int64)
        estimated = estimated + _selected(stats, probe, prefix, probe_cost, cost_begin, cost_end)
        prefix = prefix + probe_cost
        probe = probe + stats[probe * 4].to(tla.Int32)
    first, stop = next_query, probe
    prefix, seen = initial_prefix, tla.Int64(0)
    with tla.vec.func(mode="simt", thread_block_dim=32):
        itid, _, _ = tla.arch.thread_idx()
        if itid == 0:
            state[0] = tla.Int32(0)
            state[1] = tla.Int32(0)
    tla.set_flag(sp_free)
    query = first
    for emit_index in tla.range(first, stop, 1):
        if emit_index == query:
            dispatch_width = stats[query * 4].to(tla.Int32)
            cost = stats[query * 4 + 1].to(tla.Int64)
            selected = _selected(stats, query, prefix, cost, cost_begin, cost_end)
            # Assign the whole slice by its midpoint. After ownership switches
            # to the second Vector block, the first can stop walking the interval.
            owner = tla.Int32(1) if tla.Int64(2) * seen + selected >= estimated else tla.Int32(0)
            seen = seen + selected
            following = stop if (owner == 1 and aiv % 2 == 0) else query + dispatch_width
            if selected != tla.Int64(0) and aiv % 2 == owner:
                c0 = _count(stats, query, 0)
                c1 = _count(stats, query, 1)
                c2 = _count(stats, query, 2)
                c3 = _count(stats, query, 3)
                size = c0 + c1 + c2 + c3
                if size > 0:
                    begin_rank, end_rank = tla.Int32(0), size
                    if prefix < cost_begin:
                        begin_rank = _ceil64((cost_begin - prefix) * size.to(tla.Int64), cost).to(tla.Int32)
                    if prefix + cost > cost_end:
                        end_rank = _ceil64((cost_end - prefix) * size.to(tla.Int64), cost).to(tla.Int32)
                    tla.wait_flag(sp_free)
                    total_sp = dispatch_width * capacity
                    gm_sp = tla.make_tensor(
                        sparse.ptr + query * capacity,
                        tla.make_layout(
                            tla.make_shape(1, total_sp), tla.make_stride(total_sp, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    ub_sp = tla.make_tensor(
                        tla.recast_ptr(arena + inputs_offset, dtype=tla.Int32),
                        tla.make_layout(
                            tla.make_shape(1, total_sp), tla.make_stride(total_sp, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    tla.copy(ub_sp, gm_sp)
                    # Stage the 4 KiB page table with the candidate rows. Both
                    # transfers share the ready/free events for this QBlock.
                    if tla.const_expr(capacity == 2048 and logical_pages == 1024):
                        table_offset = heads_offset + num_aivs * 4 if fused else stats_offset
                        table_offset = (table_offset + 31) // 32 * 32
                        table_layout = tla.make_layout(
                            tla.make_shape(1, logical_pages),
                            tla.make_stride(logical_pages, 1),
                            layoutTag=tla.arch.RowMajor,
                        )
                        table_ptr = tla.recast_ptr(arena + table_offset, dtype=tla.Int32)
                        tla.copy(
                            tla.make_tensor(table_ptr, table_layout),
                            tla.make_tensor(table.ptr + query * logical_pages, table_layout),
                        )
                        local_table = tla.make_tensor(
                            table_ptr, tla.make_layout(tla.make_shape(logical_pages), tla.make_stride(1))
                        )
                    else:
                        local_table = table
                    tla.set_flag(sp_ready)
                    tla.wait_flag(sp_ready)
                    if tla.const_expr(capacity == 2048):
                        _merge(
                            inputs.ptr,
                            records.ptr,
                            histogram.ptr,
                            starts.ptr,
                            state.ptr,
                            layout.ptr,
                            c0,
                            c1,
                            c2,
                            c3,
                            begin_rank,
                            end_rank,
                            dispatch_width,
                        )
                    with tla.vec.func(mode="simt", thread_block_dim=MERGE_THREADS):
                        tid, _, _ = tla.arch.thread_idx()
                        counts = (c0, c1, c2, c3)
                        active = (
                            (c0 != 0).to(tla.Int32)
                            + (c1 != 0).to(tla.Int32)
                            + (c2 != 0).to(tla.Int32)
                            + (c3 != 0).to(tla.Int32)
                        )
                        b0, b1, b2, b3 = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
                        e0, e1, e2, e3 = c0, c1, c2, c3
                        begin, end = tla.Int32(0), size
                        if tla.const_expr(capacity == 2048):
                            b0, b1, b2, b3 = (
                                state[2].to(tla.Int32),
                                state[3].to(tla.Int32),
                                state[4].to(tla.Int32),
                                state[5].to(tla.Int32),
                            )
                            e0, e1, e2, e3 = (
                                state[7].to(tla.Int32),
                                state[8].to(tla.Int32),
                                state[9].to(tla.Int32),
                                state[10].to(tla.Int32),
                            )
                            begin, end = state[6].to(tla.Int32), state[11].to(tla.Int32)
                        elif begin_rank != 0 or end_rank != size:
                            if tid < 2:
                                rank = tla.where(tid == 0, begin_rank, end_rank)
                                p0, p1, p2, p3, consumed = _partition(
                                    inputs, (0, 0, 0, 0), counts, rank, size, active, capacity
                                )
                                state[2 + tid * 5] = p0
                                state[3 + tid * 5] = p1
                                state[4 + tid * 5] = p2
                                state[5 + tid * 5] = p3
                                state[6 + tid * 5] = consumed
                            tla.arch.sync_threads()
                            b0, b1, b2, b3 = (
                                state[2].to(tla.Int32),
                                state[3].to(tla.Int32),
                                state[4].to(tla.Int32),
                                state[5].to(tla.Int32),
                            )
                            e0, e1, e2, e3 = (
                                state[7].to(tla.Int32),
                                state[8].to(tla.Int32),
                                state[9].to(tla.Int32),
                                state[10].to(tla.Int32),
                            )
                            begin, end = state[6].to(tla.Int32), state[11].to(tla.Int32)
                        begins = (b0, b1, b2, b3)
                        ends = (e0, e1, e2, e3)
                        if begin < end:
                            range_begin = state[0].to(tla.Int32)
                            cursor = state[1].to(tla.Int32)
                            if cursor == 0:
                                range_begin = query * max_splits + begin // blocks_per_split + core * BUCKETS
                                cursor = range_begin
                            physical_begin = (
                                query * (capacity + PHYSICAL_SLACK)
                                + (begin // blocks_per_page + core * BUCKETS) * blocks_per_page
                            )
                            _bucket_interval(
                                inputs,
                                local_table,
                                physical,
                                mapping,
                                records,
                                starts,
                                histogram,
                                layout,
                                query,
                                dispatch_width,
                                physical_begin,
                                begins,
                                ends,
                                end - begin,
                                tid,
                                capacity,
                                0 if capacity == 2048 and logical_pages == 1024 else logical_pages,
                                block_kv,
                                page_kv,
                            )
                            emitted = _emit_splits(
                                splits,
                                layout,
                                query,
                                dispatch_width,
                                physical_begin,
                                cursor,
                                begins,
                                ends,
                                tid,
                                block_kv,
                                blocks_per_split,
                                capacity,
                            )
                            if tid == 0:
                                state[0] = range_begin
                                state[1] = cursor + emitted
                            tla.arch.sync_threads()
                    tla.set_flag(sp_free)
            prefix = prefix + cost
            query = following
    tla.wait_flag(sp_free)
    with tla.vec.func(mode="simt", thread_block_dim=32):
        ptid, _, _ = tla.arch.thread_idx()
        if ptid == 0:
            ranges[aiv * 2] = state[0].to(tla.Int32)
            ranges[aiv * 2 + 1] = state[1].to(tla.Int32)
    tla.pipe_barrier(tla.pipes.ALL)


# Reserve per-Vector scratch storage and emit intervals from local or previously published statistics.
@tla.kernel
def _build_aiv_intervals(
    contexts: tla.Tensor,
    requests: tla.Tensor,
    sparse: tla.Tensor,
    table: tla.Tensor,
    output_stats: tla.Tensor,
    output_costs: tla.Tensor,
    ranges: tla.Tensor,
    physical: tla.Tensor,
    mapping: tla.Tensor,
    splits: tla.Tensor,
    rows: tla.Int32,
    capacity: tla.Constexpr[int],
    logical_pages: tla.Constexpr[int],
    block_kv: tla.Constexpr[int],
    page_kv: tla.Constexpr[int],
    cores: tla.Constexpr[int],
    blocks_per_split: tla.Constexpr[int],
    max_splits: tla.Constexpr[int],
    fused: tla.Constexpr[bool],
) -> None:
    with tla.vector():
        blocks_per_page = PAGE_TOKENS // block_kv
        record_words = (BLOCK_Q * capacity + MERGE_THREADS - 1) // MERGE_THREADS * 3 * MERGE_THREADS
        start_words = BLOCK_Q * capacity + BUCKETS * blocks_per_page
        input_words = BLOCK_Q * capacity
        hist_words = max(BUCKETS * MERGE_THREADS, input_words)
        static_bytes = (record_words + start_words + input_words + hist_words) * 4 + 480
        if tla.const_expr(fused):
            static_bytes += ((384 * 16 + 31) // 32) * 32 + ((cores * 16 + 31) // 32) * 32 + cores * 8
        if tla.const_expr(capacity == 2048 and logical_pages == 1024):
            static_bytes = (static_bytes + 31) // 32 * 32 + logical_pages * 4
        arena = tla.allocate(static_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
        _emit_intervals(
            contexts,
            requests,
            sparse,
            table,
            output_stats,
            output_costs,
            ranges,
            physical,
            mapping,
            splits,
            rows,
            capacity,
            logical_pages,
            block_kv,
            page_kv,
            cores,
            blocks_per_split,
            max_splits,
            fused,
            arena,
            tla.arch.block_idx(),
        )


_CACHE = {}


@lru_cache(maxsize=128)
def _plan_sizes(rows, capacity, sparse_block_kv, num_ai_cores, is_fp4):
    num_aivs = 2 * num_ai_cores
    blocks_per_split = (512 if is_fp4 else 256) // sparse_block_kv
    max_splits = (BLOCK_Q * capacity + blocks_per_split - 1) // blocks_per_split + BUCKETS - 1
    records = num_aivs * ((rows + num_aivs - 1) // num_aivs) * max_splits + num_ai_cores * BUCKETS
    physical_words = rows * (capacity + PHYSICAL_SLACK) + num_ai_cores * BUCKETS * (PAGE_TOKENS // sparse_block_kv)
    return blocks_per_split, max_splits, records, physical_words


def prepare_model(native, contexts, table, requests, candidates, lengths, rows, cores):
    """Reuse only a validated, already compiled one-launch planner."""
    blocks, splits, records, physical = _plan_sizes(rows, 2048, 8, cores, True)
    artifacts = _CACHE.get((candidates.device, (2048, 1024, 8, 128, cores, blocks, splits, True)))
    if not artifacts or not hasattr(artifacts[1], "qsli_handle"):
        return None
    result = native.prepare(
        artifacts[1].qsli_handle, cores, records, physical, contexts, requests, candidates, table, lengths
    )
    if result is not None:
        return ReferenceSparseMetadata(*result[:6]), result[6]
    return None


def _allocate_reference_sparse_metadata(
    context_lens,
    block_table,
    request_indices,
    sparse_indices,
    *,
    page_kv: int = 128,
    sparse_block_kv: int = 8,
    is_fp4: bool = True,
    num_ai_cores: int,
) -> ReferenceSparseMetadata:
    """Validate input layouts and size the plan and compile-time launch constants.

    Reserve worst-case storage before any device work so planning needs no
    host read of candidate counts. Reject allocations that exceed UB capacity
    or the signed index range of the device kernels.
    """
    import torch

    tensors = (context_lens, block_table, request_indices, sparse_indices)
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("context_lens, block_table, request_indices and sparse_indices must be tensors")
    device = sparse_indices.device
    if device.type != "npu" or any(
        t.device != device or t.dtype != torch.int32 or not t.is_contiguous() for t in tensors
    ):
        raise ValueError("inputs must be contiguous int32 tensors on the same NPU")
    if sparse_indices.ndim != 2 or not all(sparse_indices.shape):
        raise ValueError("sparse_indices must have nonempty shape [Q, C]")
    rows, capacity = sparse_indices.shape
    if context_lens.shape != (rows,) or request_indices.shape != (rows,):
        raise ValueError("context_lens and request_indices must have shape [Q]")
    if block_table.ndim != 2 or block_table.shape[0] != rows or not block_table.shape[1]:
        raise ValueError("block_table must have nonempty shape [Q, logical_pages]")
    if (
        type(page_kv) is not int
        or type(sparse_block_kv) is not int
        or page_kv not in (64, 128)
        or sparse_block_kv not in (8, 16)
    ):
        raise ValueError("page_kv must be 64 or 128; sparse_block_kv must be 8 or 16")
    if type(num_ai_cores) is not int or num_ai_cores <= 0 or type(is_fp4) is not bool:
        raise ValueError("num_ai_cores must be a positive integer and is_fp4 must be bool")
    if not 1 <= capacity <= 4096 or capacity % (page_kv // sparse_block_kv):
        raise ValueError("C must be in [1, 4096] and align to the supplied KV page")
    blocks_per_page = PAGE_TOKENS // sparse_block_kv
    record_words = (BLOCK_Q * capacity + MERGE_THREADS - 1) // MERGE_THREADS * 3 * MERGE_THREADS
    start_words = BLOCK_Q * capacity + BUCKETS * blocks_per_page
    input_words = BLOCK_Q * capacity
    hist_words = max(BUCKETS * MERGE_THREADS, input_words)
    planner_bytes = (record_words + start_words + input_words + hist_words) * 4 + 480
    # The 36-core specialization covers all 72 segments. Other grids above
    # two warps continue to use the separate planning kernel.
    num_aivs = 2 * num_ai_cores
    fused = rows <= 384 and (num_aivs <= FUSED_PLAN_THREADS or num_ai_cores == EXTENDED_PLAN_CORES)
    if fused:
        planner_bytes += 384 * 16 + ((num_aivs * 8 + 31) // 32) * 32 + num_aivs * 4
    if capacity == 2048 and block_table.shape[1] == 1024:
        planner_bytes = (planner_bytes + 31) // 32 * 32 + 4096
    if planner_bytes > 219136:
        raise ValueError("num_max_sparse_blocks=%d exceeds the planner kernel UB budget" % capacity)
    row_capacity = capacity
    blocks_per_split, max_splits, records, physical_words = _plan_sizes(
        rows, capacity, sparse_block_kv, num_ai_cores, is_fp4
    )
    if (
        max(
            rows * row_capacity,
            rows * 4,
            sparse_indices.numel(),
            block_table.numel(),
            records * SPLIT_WORDS,
            physical_words,
        )
        >= 2**31
    ):
        raise ValueError("planner tensor exceeds the DSL's signed 32-bit indexing range")
    plan = ReferenceSparseMetadata(
        mapping=sparse_indices.new_empty((rows, row_capacity), dtype=torch.uint16),
        aiv_ranges=sparse_indices.new_empty((num_aivs, 2)),
        split_kv=sparse_indices.new_empty((records, SPLIT_WORDS)),
        physical_starts=sparse_indices.new_empty((physical_words,)),
        qblock_stats=sparse_indices.new_empty((rows, 4)),
        prepare_range_costs=sparse_indices.new_empty((num_aivs,), dtype=torch.int64),
    )
    emit_constants = (
        rows,
        capacity,
        block_table.shape[1],
        sparse_block_kv,
        page_kv,
        num_ai_cores,
        blocks_per_split,
        max_splits,
        fused,
    )
    return plan, emit_constants


def build_reference_sparse_metadata(
    context_lens,
    block_table,
    request_indices,
    sparse_indices,
    *,
    page_kv: int = 128,
    sparse_block_kv: int = 8,
    is_fp4: bool = True,
    num_ai_cores: int,
) -> ReferenceSparseMetadata:
    """Build the sparse score schedule on the current NPU stream.

    Inputs are contiguous int32: contexts and request IDs [Q], page table
    [Q, logical_pages], and sparse block IDs [Q, C] (C in [1, 4096], aligned to
    page_kv/sparse_block_kv, with logits width C*sparse_block_kv). Adjacent
    equal request IDs form runs, and each used prefix has exactly
    min(C, ceil(context / sparse_block_kv)) strictly increasing block IDs, with
    0 <= ID * sparse_block_kv < context. Each referenced logical page must fit in the table.
    Contexts and page IDs must be nonnegative and used physical token offsets
    must fit uint32 excluding 0xffffffff. Page tables must agree on referenced
    pages within a request; the QBlock uses its first row's table. The planner
    emits whole block ranges, including the last block of a nonaligned context.
    Data-dependent preconditions are not checked on the host.
    """
    plan, emit_constants = _allocate_reference_sparse_metadata(
        context_lens,
        block_table,
        request_indices,
        sparse_indices,
        page_kv=page_kv,
        sparse_block_kv=sparse_block_kv,
        is_fp4=is_fp4,
        num_ai_cores=num_ai_cores,
    )
    rows, capacity = sparse_indices.shape
    num_aivs = 2 * num_ai_cores
    device = sparse_indices.device
    plan_constants = (rows, capacity, sparse_block_kv, num_aivs)
    plan_args = (context_lens, request_indices, plan.qblock_stats, plan.prepare_range_costs)
    emit_args = (
        context_lens,
        request_indices,
        sparse_indices,
        block_table,
        plan.qblock_stats,
        plan.prepare_range_costs,
        plan.aiv_ranges,
        plan.physical_starts,
        plan.mapping,
        plan.split_kv,
    )
    # Rows are supplied at launch. The cache key still distinguishes core
    # counts and the single-launch and two-launch variants.
    key = (device, emit_constants[1:])
    with metadata_device(device):
        artifacts = _CACHE.get(key)
        if artifacts is None:

            def compile_kernel(kernel, args, constants):
                """Compile flattened tensor arguments with a trailing int32 row count."""
                views = tuple(from_dlpack(t.view(-1), layout_tag=tla.arch.RowMajor) for t in args)
                artifact = tla.compile(kernel, *views, tla.Int32(rows), *constants[1:], options="--npu-arch 3510")
                return bind_metadata_kernel(artifact, len(args) + 1, trailing_i32=True)

            emit = compile_kernel(_build_aiv_intervals, emit_args, emit_constants)
            plan_kernel = None if emit_constants[-1] else compile_kernel(_plan_qblocks, plan_args, plan_constants)
            artifacts = (plan_kernel, emit)
            _CACHE[key] = artifacts
        stream = metadata_stream(device)
        if artifacts[0] is not None:
            artifacts[0](*plan_args, rows, block_num=num_aivs, stream=stream)
        artifacts[1](*emit_args, rows, block_num=num_aivs, stream=stream)
    return plan
