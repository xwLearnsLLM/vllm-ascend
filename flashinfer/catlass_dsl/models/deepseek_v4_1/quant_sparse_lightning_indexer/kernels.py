# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

# Adapted from qsli_deepinfer/_reference_sparse_ring_tla.py.
# Based on DeepGEMM-Ascend fd5d22d, Copyright (c) 2026 DeepSeek (MIT).
# See THIRD_PARTY_NOTICES.md for the original MIT license.

"""MXFP4 implementation of the fd5d22d85 paged sparse score schedule.

The caller supplies the reference planner's ranges/records (or synthetic ones).
FIRST and REUSE are separate specializations of the same schedule.

AIC stages the current QBlock on FIRST and prefetches the next on REUSE.
The KV ring uses split compact DMA and independent dual L0B/L0C credits. FIRST converts
and publishes each 256-token half as soon as its gather completes, with
separate RAW and converted-buffer credits per half. AIV prefetches weights
and mapping by QBlock, reduces and scatters in SIMD, and writes the QBlock
interval by DMA.
"""

from dataclasses import dataclass

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from ._metadata_launch import bind_metadata_kernel, metadata_device, metadata_stream


# Each L1 slot holds one split. Even and odd slots alternate between the two AIV producers.
_RING = 6
# Keep one slot for the current transfer and prefetch the remaining slots.
_LOOKAHEAD = _RING - 1
# Sizes are in KV tokens. Each split spans up to eight compact pages regardless of raw page size.
_SPLIT = 512
_PAGE = 64
_DIM = 128
_HEADS_TIERS = (4, 8, 12, 16, 20, 24, 28, 32)
_ROWS_BUCKET = 384


def _rows_extent(rows):
    """Bucket the JIT query extent while the plan supplies the live row intervals."""
    return max(_ROWS_BUCKET, (rows + _ROWS_BUCKET - 1) // _ROWS_BUCKET * _ROWS_BUCKET)


_WORDS_PER_TOKEN = 17  # two 32-byte FP4 stripes, then one 4-byte scale word
_THREADS = 256
# Match the planner ABI. Control bits 14 and 15 delimit the splits that share one query block.
_RECORD_WORDS = 10
_BEGIN = 1 << 14
_END = 1 << 15

# Cube helpers bridge the 64-token storage granularity and the 128-token matrix issue granularity.
_REUSE_REPITCH = r"""
#include "kernel_operator.h"
#include "c_api/cube_datamove/cube_datamove.h"
#include "c_api/cube_compute/cube_compute.h"
extern "C" [aicore] __attribute__((always_inline)) void qsli_snapshot_dma(
    uint64_t dst, uint64_t src, int32_t bytes) {
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(dst),
        reinterpret_cast<__gm__ uint8_t*>(src), 1, bytes, 0, 0, false,
        asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
}
extern "C" [aicore] __attribute__((always_inline)) void qsli_reuse_l1_to_l0b(
    uint64_t dst_addr, uint64_t data_addr, uint64_t sf_addr, int32_t n, int32_t issued) {
    asc_copy_l12l0b(
        reinterpret_cast<__cb__ fp4x2_e2m1_t*>(dst_addr),
        reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(data_addr),
        0, 0, n / 16, 2, n / 16, issued / 16);
    asc_copy_l12l0b_mx(
        dst_addr / 16, reinterpret_cast<__cbuf__ fp8_e8m0_t*>(sf_addr),
        0, 0, n / 16, 2, 2, 2);
}
extern "C" [aicore] __attribute__((always_inline)) void qsli_reuse_mmad_mx(
    uint64_t c_addr, uint64_t a_addr, uint64_t b_addr, int32_t m, int32_t n) {
    asc_mmad_mx(
        reinterpret_cast<__cc__ float*>(c_addr),
        reinterpret_cast<__ca__ fp4x2_e2m1_t*>(a_addr),
        reinterpret_cast<__cb__ fp4x2_e2m1_t*>(b_addr),
        m, 128, n, asc_unit_flag_mode::ENABLE_UPDATE, true, false, true);
}
extern "C" [aicore] __attribute__((always_inline)) void qsli_l0c2ub_bf16_relu(
    uint64_t dst_addr, uint64_t src_addr, int32_t m, int32_t n, int32_t owner) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2ub(
        reinterpret_cast<__ubuf__ bfloat16_t*>(dst_addr),
        reinterpret_cast<__cc__ float*>(src_addr),
        static_cast<uint16_t>(n), static_cast<uint16_t>(m),
        static_cast<uint32_t>(n), static_cast<uint16_t>(m),
        static_cast<int8_t>(owner),
        asc_dual_dst_mode::DUAL_DST_DISABLE,
        asc_unit_flag_mode::ENABLE_UPDATE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NORMAL,
        false, true, false, false);
}
"""


# Move one contiguous snapshot span from GM to L1. The transfer size is in bytes.
@tla.extern(source=_REUSE_REPITCH, name="qsli_snapshot_dma")
def _snapshot_dma(
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.l1], src: tla.Pointer[tla.Int32, tla.AddressSpace.gm], size: tla.Int32
) -> None: ...


# Apply ReLU and convert FP32 accumulators to BF16 while copying to the owning AIV.
@tla.extern(source=_REUSE_REPITCH, name="qsli_l0c2ub_bf16_relu")
def _l0c2ub_bf16_relu(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    m: tla.Int32,
    n: tla.Int32,
    owner: tla.Int32,
) -> None: ...


# Read n compact rows and their scales from L1 using the issued matrix width as the L0B pitch.
@tla.extern(source=_REUSE_REPITCH, name="qsli_reuse_l1_to_l0b")
def _reuse_l1_to_l0b(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l0b],
    data: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    scale: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    n: tla.Int32,
    issued: tla.Int32,
) -> None: ...


# Multiply the staged MXFP4 tiles into a fresh FP32 accumulator with reduction dimension 128.
@tla.extern(source=_REUSE_REPITCH, name="qsli_reuse_mmad_mx")
def _reuse_mmad_mx(
    c: tla.Pointer[tla.UInt8, tla.AddressSpace.l0c],
    a: tla.Pointer[tla.UInt8, tla.AddressSpace.l0a],
    b: tla.Pointer[tla.UInt8, tla.AddressSpace.l0b],
    m: tla.Int32,
    n: tla.Int32,
) -> None: ...


# Expose a contiguous pointer range to vector operations in units of the pointed-to type.
@tla.jit
def _array(ptr, length):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(length), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    )


# Bind a matrix view using the storage layout required by the destination memory level.
@tla.jit
def _matrix(ptr, m, n, dtype, tag):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, n), dtype, tag))


# Use physical strides while restricting the copy to the logical tile extent.
@tla.jit
def _native(ptr, physical, logical, dtype, tag):
    # Physical staging pitch differs from the copied logical extent: FIRST
    # stages 512 tokens per L1 slot, REUSE keeps the compact span's n tokens.
    base = tla.make_layout_with_tag(physical, dtype, tag)
    return tla.make_tensor(
        ptr, tla.make_layout(base.shape, base.stride, origin_shape=tla.make_shape(*logical), layoutTag=tag)
    )


# Translate a sequence number across the two AIV ranges into a word offset in the split table.
@tla.jit
def _record(r0, r1, count0, seq):
    record = r0 + seq
    if seq >= count0:
        record = r1 + seq - count0
    return record * _RECORD_WORDS


# Exchange a FIRST ring slot between its Vector producer and the Cube consumer.
@tla.jit
def _cross_kv(bank, flags, pipe, notify):
    # mode=4 requires a static AIV id. Each named flag is used by exactly
    # one AIV: owner 1 handles even stages, owner 0 handles odd stages.
    for slot in tla.range_constexpr(_RING):
        if bank == slot:
            if tla.const_expr(notify):
                tla.cross_core_set_flag(flags[slot], pipe, aiv_id=(slot ^ 1) & 1)
            else:
                tla.cross_core_wait_flag(flags[slot], pipe, aiv_id=(slot ^ 1) & 1)


# Synchronize snapshot DMA and L0B loads within the Cube pipeline on REUSE.
@tla.jit
def _local_kv(bank, flags, notify):
    for slot in tla.range_constexpr(_RING):
        if bank == slot:
            if tla.const_expr(notify):
                tla.set_flag(flags[slot])
            else:
                tla.wait_flag(flags[slot])


# Signal or wait on the score buffer for one AIV and one pipeline stage.
@tla.jit
def _score_flag(owner, stage, flags, pipe, notify):
    flag0 = flags[0]
    if tla.const_expr(len(flags) == 2):
        if stage == 1:
            if owner == 0:
                if tla.const_expr(notify):
                    tla.cross_core_set_flag(flags[1], pipe, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(flags[1], pipe, aiv_id=0)
            else:
                if tla.const_expr(notify):
                    tla.cross_core_set_flag(flags[1], pipe, aiv_id=1)
                else:
                    tla.cross_core_wait_flag(flags[1], pipe, aiv_id=1)
    if stage == 0:
        if owner == 0:
            if tla.const_expr(notify):
                tla.cross_core_set_flag(flag0, pipe, aiv_id=0)
            else:
                tla.cross_core_wait_flag(flag0, pipe, aiv_id=0)
        else:
            if tla.const_expr(notify):
                tla.cross_core_set_flag(flag0, pipe, aiv_id=1)
            else:
                tla.cross_core_wait_flag(flag0, pipe, aiv_id=1)


# View rows with contiguous columns and an explicit row pitch measured in elements.
@tla.jit
def _rows(ptr, rows, cols, pitch):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(rows, cols), tla.make_stride(pitch, 1), layoutTag=tla.arch.RowMajor)
    )


# Locate packed K data (part 0) or scales (part 1) in 32-bit words for the selected KV layout.
@tla.jit
def _raw_words(token, part, pa_layout, page_tokens, page_stride_words):
    if tla.const_expr(pa_layout == 1):
        return token // 8 * 136 + (0 if part == 0 else 128)
    if tla.const_expr(pa_layout == 3):
        # Page table entries encode unsigned physical token offsets.
        token64 = token.to(tla.Int64) & tla.Int64(0xFFFFFFFF)
        page = tla.Int64(page_tokens)
        base = token64 // page * page_stride_words.to(tla.Int64)
        if tla.const_expr(part == 0):
            return base + token64 % page * tla.Int64(16)
        return base + tla.Int64(page_tokens * 16) + token64 % page
    if tla.const_expr(pa_layout == 2):
        base = token // page_tokens * page_stride_words
        if tla.const_expr(part == 0):
            return base + token % page_tokens * 16
        return base + page_tokens * 16 + token % page_tokens
    if tla.const_expr(part == 0):
        return token * 16
    return token


# The DMA source stride is unsigned. Reversed and repeated addresses require independent reads.
_RAW_COPY_C = r"""
#include "kernel_operator.h"
#include "c_api/vector_datamove/vector_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qsli_raw_copy_gm2ub(
    uint64_t src_addr, uint64_t dst_addr, int64_t first, int64_t second, int32_t words, int32_t paired) {
    auto src = reinterpret_cast<__gm__ int32_t*>(src_addr);
    auto dst = reinterpret_cast<__ubuf__ int32_t*>(dst_addr);
    uint32_t bytes = static_cast<uint32_t>(words) * 4u;
    if (paired && second > first) {
        uint64_t stride = static_cast<uint64_t>(second - first) * 4ull;
        asc_copy_gm2ub_align(dst, src + first, 2u, bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, stride, bytes);
    } else {
        asc_copy_gm2ub_align(dst, src + first, 1u, bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, bytes, bytes);
        if (paired) {
            asc_copy_gm2ub_align(dst + words, src + second, 1u, bytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, bytes, bytes);
        }
    }
}
"""


# Gather one or two GM spans into adjacent UB regions. Increasing offsets permit a strided DMA.
@tla.extern(source=_RAW_COPY_C, name="qsli_raw_copy_gm2ub")
def _raw_copy_ext(
    src: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    first: tla.Int64,
    second: tla.Int64,
    words: tla.Int32,
    paired: tla.Int32,
) -> None: ...


# Pass word offsets as int64 so the copy can address pages beyond the signed int32 word range.
@tla.jit
def _raw_copy(src, dst, first, second, words, paired):
    _raw_copy_ext(
        src, dst, first.to(tla.Int64), second.to(tla.Int64), tla.Int32(words), tla.Int32(1) if paired else tla.Int32(0)
    )


# The split-array layout stores FP4 data and E8M0 scales at separate GM base addresses.
_SPLIT_GATHER = r"""
#include "kernel_operator.h"
#include "c_api/cache_ctrl/cache_ctrl.h"
#include "c_api/vector_datamove/vector_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qsli_split_gather(
    uint64_t raw_addr, uint64_t sf_addr, uint64_t ids_addr, uint64_t dst_addr,
    int32_t begin, int32_t stop, int32_t blocks) {
    auto raw = reinterpret_cast<__gm__ int32_t*>(raw_addr);
    auto sf = reinterpret_cast<__gm__ int32_t*>(sf_addr);
    auto ids = reinterpret_cast<__gm__ int32_t*>(ids_addr);
    auto dst = reinterpret_cast<__ubuf__ int32_t*>(dst_addr);
    constexpr auto mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto sf_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    // Bring the split's ID cache lines in before the two DMA passes.
    // Keep 512-byte K bursts separate from 32-byte scales to avoid switching sizes per pair.
    if (begin == 0) {
        for (int j = 0; j < blocks; j += 16)
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(ids + j), 0);
    }
    #pragma unroll 4
    for (int32_t i = begin; i < stop; i += 2) {
        int32_t x = ids[i], y = i + 1 < stop ? ids[i+1] : -1;
        if (x < 0) continue;
        auto k = dst + i * 128;
        if (y > x) {
            uint64_t step = static_cast<uint64_t>(y - x);
            asc_copy_gm2ub_align(k, raw + x * 16, 2u, 512u, 0, 0, false, mode, step * 64, 512);
        } else {
            asc_copy_gm2ub_align(k, raw + x * 16, 1u, 512u, 0, 0, false, mode, 512, 512);
            if (y >= 0) {
                asc_copy_gm2ub_align(k + 128, raw + y * 16, 1u, 512u, 0, 0, false, mode, 512, 512);
            }
        }
    }
    #pragma unroll 4
    for (int32_t i = begin; i < stop; i += 2) {
        int32_t x = ids[i], y = i + 1 < stop ? ids[i+1] : -1;
        if (x < 0) continue;
        auto scale = dst + 8192 + i * 8;
        if (y > x) {
            uint64_t step = static_cast<uint64_t>(y - x);
            asc_copy_gm2ub_align(scale, sf + x, 2u, 32u, 0, 0, false, sf_mode, step * 4, 32);
        } else {
            asc_copy_gm2ub_align(scale, sf + x, 1u, 32u, 0, 0, false, sf_mode, 32, 32);
            if (y >= 0) {
                asc_copy_gm2ub_align(scale + 8, sf + y, 1u, 32u, 0, 0, false, sf_mode, 32, 32);
            }
        }
    }
}
"""


# Gather eight-token blocks from separate data and scale arrays into their respective UB planes.
@tla.extern(source=_SPLIT_GATHER, name="qsli_split_gather")
def _split_gather(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    sf: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    begin: tla.Int32,
    stop: tla.Int32,
    blocks: tla.Int32,
) -> None: ...


# Each page contains all packed data followed by all scales. Inter-page padding affects only the page base.
_PAGES_GATHER = r"""
#include "kernel_operator.h"
#include "c_api/cache_ctrl/cache_ctrl.h"
#include "c_api/vector_datamove/vector_datamove.h"
template <int32_t P>
[aicore] __attribute__((always_inline)) inline void qsli_pages_gather_impl(
    uint64_t raw_addr, uint64_t ids_addr, uint64_t dst_addr,
    int32_t begin, int32_t stop, int32_t blocks, int32_t page_stride_words, int32_t gather_mode) {
    constexpr int32_t sf_base = P * 16;
    constexpr int32_t shift = (P == 128) ? 7 : 6;
    auto raw = reinterpret_cast<__gm__ int32_t*>(raw_addr);
    auto ids = reinterpret_cast<__gm__ int32_t*>(ids_addr);
    auto dst = reinterpret_cast<__ubuf__ int32_t*>(dst_addr);
    constexpr auto kmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto smode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    if (begin == 0) {
        for (int j = 0; j < blocks; j += 16)
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(ids + j), 0);
    }
    int32_t even_stop = stop & ~1;
    if (gather_mode != 0) {
        // Two passes: keep 512-byte data bursts and 32-byte scale bursts separate.
        auto ip0 = reinterpret_cast<__gm__ int64_t*>(ids_addr) + (begin >> 1);
        auto kd = dst + begin * 128;
        #pragma unroll 4
        for (int32_t i = begin; i < even_stop; i += 2, ++ip0, kd += 256) {
            int64_t pair = *ip0;
            int32_t x = static_cast<int32_t>(pair);
            int32_t y = static_cast<int32_t>(pair >> 32);
            if (x < 0) continue;
            int32_t offx = x & (P - 1);
            int32_t bx = (x >> shift) * page_stride_words;
            int32_t px = bx + (offx << 4);
            if (y > x) {
                int32_t offy = y & (P - 1);
                int32_t by = (y >> shift) * page_stride_words;
                int32_t py = by + (offy << 4);
                asc_copy_gm2ub_align(kd, raw + px, 2u, 512u, 0, 0, false, kmode,
                                     static_cast<uint64_t>(py - px) * 4ull, 512);
            } else {
                asc_copy_gm2ub_align(kd, raw + px, 1u, 512u, 0, 0, false, kmode, 512, 512);
                if (y >= 0) {
                    int32_t offy = y & (P - 1);
                    int32_t by = (y >> shift) * page_stride_words;
                    asc_copy_gm2ub_align(kd + 128, raw + by + (offy << 4), 1u, 512u, 0, 0, false, kmode, 512, 512);
                }
            }
        }
        if (stop & 1) {
            int32_t x = ids[even_stop];
            if (x >= 0) {
                int32_t offx = x & (P - 1);
                int32_t bx = (x >> shift) * page_stride_words;
                asc_copy_gm2ub_align(kd, raw + bx + (offx << 4), 1u, 512u, 0, 0, false, kmode, 512, 512);
            }
        }
        // Aligned FP4 pages use one SIMT scale load per pair of tokens.
        if (gather_mode == 2 && (raw_addr & 7) == 0 && (page_stride_words & 1) == 0)
            return;
        auto ip1 = reinterpret_cast<__gm__ int64_t*>(ids_addr) + (begin >> 1);
        auto sd = dst + 8192 + begin * 8;
        #pragma unroll 4
        for (int32_t i = begin; i < even_stop; i += 2, ++ip1, sd += 16) {
            int64_t pair = *ip1;
            int32_t x = static_cast<int32_t>(pair);
            int32_t y = static_cast<int32_t>(pair >> 32);
            if (x < 0) continue;
            int32_t offx = x & (P - 1);
            int32_t bx = (x >> shift) * page_stride_words;
            int32_t sx = bx + sf_base + offx;
            if (y > x) {
                int32_t offy = y & (P - 1);
                int32_t by = (y >> shift) * page_stride_words;
                int32_t sy = by + sf_base + offy;
                asc_copy_gm2ub_align(sd, raw + sx, 2u, 32u, 0, 0, false, smode,
                                     static_cast<uint64_t>(sy - sx) * 4ull, 32);
            } else {
                asc_copy_gm2ub_align(sd, raw + sx, 1u, 32u, 0, 0, false, smode, 32, 32);
                if (y >= 0) {
                    int32_t offy = y & (P - 1);
                    int32_t by = (y >> shift) * page_stride_words;
                    asc_copy_gm2ub_align(sd + 8, raw + by + sf_base + offy, 1u, 32u, 0, 0, false, smode, 32, 32);
                }
            }
        }
        if (stop & 1) {
            int32_t x = ids[even_stop];
            if (x >= 0) {
                int32_t offx = x & (P - 1);
                int32_t bx = (x >> shift) * page_stride_words;
                asc_copy_gm2ub_align(sd, raw + bx + sf_base + offx, 1u, 32u, 0, 0, false, smode, 32, 32);
            }
        }
        return;
    }
    auto ip = reinterpret_cast<__gm__ int64_t*>(ids_addr) + (begin >> 1);
    auto kd = dst + begin * 128;
    auto sd = dst + 8192 + begin * 8;
    #pragma unroll 4
    for (int32_t i = begin; i < even_stop; i += 2, ++ip, kd += 256, sd += 16) {
        int64_t pair = *ip;
        int32_t x = static_cast<int32_t>(pair);
        int32_t y = static_cast<int32_t>(pair >> 32);
        if (x < 0) continue;
        int32_t offx = x & (P - 1);
        int32_t bx = (x >> shift) * page_stride_words;
        int32_t px = bx + (offx << 4);
        if (y > x) {
            int32_t offy = y & (P - 1);
            int32_t by = (y >> shift) * page_stride_words;
            int32_t py = by + (offy << 4);
            asc_copy_gm2ub_align(kd, raw + px, 2u, 512u, 0, 0, false, kmode,
                                 static_cast<uint64_t>(py - px) * 4ull, 512);
            int32_t sx = bx + sf_base + offx;
            int32_t sy = by + sf_base + offy;
            asc_copy_gm2ub_align(sd, raw + sx, 2u, 32u, 0, 0, false, smode,
                                 static_cast<uint64_t>(sy - sx) * 4ull, 32);
        } else {
            asc_copy_gm2ub_align(kd, raw + px, 1u, 512u, 0, 0, false, kmode, 512, 512);
            int32_t sx = bx + sf_base + offx;
            asc_copy_gm2ub_align(sd, raw + sx, 1u, 32u, 0, 0, false, smode, 32, 32);
            if (y >= 0) {
                int32_t offy = y & (P - 1);
                int32_t by = (y >> shift) * page_stride_words;
                asc_copy_gm2ub_align(kd + 128, raw + by + (offy << 4), 1u, 512u, 0, 0, false, kmode, 512, 512);
                int32_t sy = by + sf_base + offy;
                asc_copy_gm2ub_align(sd + 8, raw + sy, 1u, 32u, 0, 0, false, smode, 32, 32);
            }
        }
    }
    if (stop & 1) {
        int32_t x = ids[even_stop];
        if (x >= 0) {
            int32_t offx = x & (P - 1);
            int32_t bx = (x >> shift) * page_stride_words;
            asc_copy_gm2ub_align(kd, raw + bx + (offx << 4), 1u, 512u, 0, 0, false, kmode, 512, 512);
            int32_t sx = bx + sf_base + offx;
            asc_copy_gm2ub_align(sd, raw + sx, 1u, 32u, 0, 0, false, smode, 32, 32);
        }
    }
}
extern "C" [aicore] __attribute__((always_inline)) void qsli_pages_gather(
    uint64_t raw_addr, uint64_t ids_addr, uint64_t dst_addr,
    int32_t begin, int32_t stop, int32_t blocks, int32_t page_tokens, int32_t page_stride_words,
    int32_t gather_mode) {
    if (page_tokens == 128) {
        qsli_pages_gather_impl<128>(raw_addr, ids_addr, dst_addr, begin, stop, blocks, page_stride_words, gather_mode);
    } else {
        qsli_pages_gather_impl<64>(raw_addr, ids_addr, dst_addr, begin, stop, blocks, page_stride_words, gather_mode);
    }
}
"""


# A 64-bit load covers two adjacent four-byte scale words on an aligned 128-token page.
_SF_GATHER_C = r"""
#include "kernel_operator.h"
#include <simt_api/asc_simt.h>

__simt_vf__ __launch_bounds__(256) inline void qsli_load_scales(
    __gm__ uint64_t* raw, __gm__ uint32_t* ids, __ubuf__ uint64_t* scales,
    uint32_t blocks, uint32_t page_stride_words) {
    // One 512-token split, eight tokens per physical block, 128 tokens per page.
    const uint32_t row = 2 * threadIdx.x;
    if (row >= blocks * 8) return;
    const uint32_t start = asc_ldca(ids + row / 8);
    if (start == 0xffffffffu) return;
    const uint32_t token = start + row % 8;
    const uint32_t word = (token / 128) * page_stride_words + 128 * 16 + token % 128;
    scales[row / 2] = __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::CACHEABLE>(
        raw + word / 2);
}

extern "C" [aicore] __attribute__((always_inline)) void qsli_sf_gather(
    uint64_t raw_addr, uint64_t ids_addr, uint64_t scales_addr, int32_t blocks, int32_t page_stride_words) {
    if ((raw_addr & 7) == 0 && (page_stride_words & 1) == 0) {
        asc_vf_call<qsli_load_scales>(cce::dim3(256),
            reinterpret_cast<__gm__ uint64_t*>(raw_addr),
            reinterpret_cast<__gm__ uint32_t*>(ids_addr),
            reinterpret_cast<__ubuf__ uint64_t*>(scales_addr), blocks, page_stride_words);
    }
}
"""


# Load aligned page-major scales in token pairs. DMA covers the unaligned case.
@tla.extern(source=_SF_GATHER_C, name="qsli_sf_gather")
def _sf_gather(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    scales: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    blocks: tla.Int32,
    page_stride_words: tla.Int32,
) -> None: ...


# Read page-major blocks using the runtime page stride, including any inter-page padding.
@tla.extern(source=_PAGES_GATHER, name="qsli_pages_gather")
def _pages_gather(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    begin: tla.Int32,
    stop: tla.Int32,
    blocks: tla.Int32,
    page_tokens: tla.Int32,
    page_stride_words: tla.Int32,
    gather_mode: tla.Int32,
) -> None: ...


# Wait for the previous conversion to release this half before gathering up to 256 raw tokens.
@tla.jit
def _prefetch_half(
    raw,
    scales,
    physical,
    records,
    di,
    raw_ub,
    half,
    block,
    pa_layout,
    page_tokens,
    page_stride_words,
    free,
    loaded,
    gather_mode,
):
    # The previous convert of this half must release its RAW region first.
    tla.wait_flag(free)
    page = records[di].to(tla.Int32)
    blocks = (records[di + 1].to(tla.Int32) >> 4) & 127
    chunk = _SPLIT // 2
    stop = min(blocks, (half + 1) * (chunk // block))
    if tla.const_expr(block == 8 and pa_layout == 0):
        _split_gather(raw.ptr, scales.ptr, physical.ptr + page * 8, raw_ub, tla.Int32(half * 32), stop, blocks)
    elif tla.const_expr(block == 8 and pa_layout == 2):
        _pages_gather(
            raw.ptr,
            physical.ptr + page * 8,
            raw_ub,
            tla.Int32(half * 32),
            stop,
            blocks,
            tla.Int32(page_tokens),
            page_stride_words,
            tla.Int32(gather_mode),
        )
    else:
        for b in tla.range(half * (chunk // block), stop, 2):
            pos = page * (_PAGE // block) + b
            first = physical[pos].to(tla.Int32)
            second = tla.Int32(-1)
            if b + 1 < blocks:
                second = physical[pos + 1].to(tla.Int32)
            dst = raw_ub + b * block * 16
            sf = raw_ub + _SPLIT * 16 + b * block
            if tla.const_expr(pa_layout == 1 and block == 16):
                # The external 544B format interleaves SF every 8 tokens.
                # A 16-token block is therefore two separate MTE2 copies.
                for piece in tla.range_constexpr(2):
                    f = first + piece * 8
                    if first >= 0:
                        _raw_copy(
                            raw.ptr,
                            dst + piece * 128,
                            _raw_words(f, 0, pa_layout, page_tokens, page_stride_words),
                            0,
                            128,
                            False,
                        )
                        _raw_copy(
                            scales.ptr,
                            sf + piece * 8,
                            _raw_words(f, 1, pa_layout, page_tokens, page_stride_words),
                            0,
                            8,
                            False,
                        )
                    if second >= 0:
                        g = second + piece * 8
                        _raw_copy(
                            raw.ptr,
                            dst + 256 + piece * 128,
                            _raw_words(g, 0, pa_layout, page_tokens, page_stride_words),
                            0,
                            128,
                            False,
                        )
                        _raw_copy(
                            scales.ptr,
                            sf + 16 + piece * 8,
                            _raw_words(g, 1, pa_layout, page_tokens, page_stride_words),
                            0,
                            8,
                            False,
                        )
            else:
                if first != -1:
                    _raw_copy(
                        raw.ptr,
                        dst,
                        _raw_words(first, 0, pa_layout, page_tokens, page_stride_words),
                        _raw_words(second, 0, pa_layout, page_tokens, page_stride_words),
                        block * 16,
                        second != -1,
                    )
                    # Split scale pages use the same paired DMA and half-ready flag as K.
                    if tla.const_expr(block != 8 or pa_layout == 0 or pa_layout == 3):
                        _raw_copy(
                            scales.ptr,
                            sf,
                            _raw_words(first, 1, pa_layout, page_tokens, page_stride_words),
                            _raw_words(second, 1, pa_layout, page_tokens, page_stride_words),
                            block,
                            second != -1,
                        )
    if tla.const_expr(half == 0 and block == 8 and pa_layout == 1):
        # The pinned first-half prefetch gathers the packed scale words for
        # both chunks with a SIMT loader instead of a per-block DMA.
        raw_sf = tla.make_tensor(raw_ub, tla.make_layout(tla.make_shape(_SPLIT * _WORDS_PER_TOKEN), tla.make_stride(1)))
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for row in tla.range(tid * 2, blocks * block, _THREADS * 2):
                block_idx = row // block
                start = physical[page * (_PAGE // block) + block_idx].to(tla.Int32)
                if start >= 0:
                    token = start + row % block
                    src = token
                    if tla.const_expr(pa_layout == 1):
                        src = token // 8 * 136 + 128 + token % 8
                    elif tla.const_expr(pa_layout == 2):
                        src = (
                            token // page_tokens * (page_tokens * _WORDS_PER_TOKEN)
                            + page_tokens * 16
                            + token % page_tokens
                        )
                    raw_sf[_SPLIT * 16 + row] = scales[src]
                    raw_sf[_SPLIT * 16 + row + 1] = scales[src + 1]
    tla.set_flag(loaded)
    if tla.const_expr(half == 0 and gather_mode == 2):
        # Both converts of the previous record precede this VF on the vector
        # pipe. The next converts consume these scales on that same pipe.
        _sf_gather(raw.ptr, physical.ptr + page * 8, raw_ub + _SPLIT * 16, blocks, page_stride_words)


# The converted UB tile uses the same 512-token stripe pitch as a FIRST L1 slot.
_CONVERT_HALF = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

extern "C" [aicore] __attribute__((always_inline)) void qsli_convert_raw_half(
    uint64_t raw_addr, uint64_t scratch_addr, int32_t tokens, int32_t issued, int32_t half) {
    auto raw = reinterpret_cast<__ubuf__ int32_t*>(raw_addr);
    auto scratch = reinterpret_cast<__ubuf__ int32_t*>(scratch_addr);
    const int32_t begin = half * 256;
    const int32_t end = issued < begin + 256 ? issued : begin + 256;

    auto all32 = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> zero;
    Duplicate(zero, static_cast<int32_t>(0), all32);
    int32_t row = begin;
    const int32_t full_end = tokens < end ? tokens : end;
    // Each token contains two consecutive eight-word stripes. Read four
    // tokens per register and interleave their stripes word by word:
    // lane 16*t + 2*w + s reads word 16*t + 8*s + w. DeInterleave then
    // separates both registers into two contiguous eight-token stripes.
    RegTensor<int32_t> lane32;
    RegTensor<uint32_t> token_base, word_in_stripe, stripe_base, stripe_index, mask32;
    Arange(lane32, static_cast<int32_t>(0));
    auto& lanes = reinterpret_cast<RegTensor<uint32_t>&>(lane32);
    Duplicate(mask32, static_cast<uint32_t>(48), all32);
    And(token_base, lanes, mask32, all32);
    Duplicate(mask32, static_cast<uint32_t>(14), all32);
    And(word_in_stripe, lanes, mask32, all32);
    ShiftRights(word_in_stripe, word_in_stripe, static_cast<int16_t>(1), all32);
    Duplicate(mask32, static_cast<uint32_t>(1), all32);
    And(stripe_base, lanes, mask32, all32);
    ShiftLefts(stripe_base, stripe_base, static_cast<int16_t>(3), all32);
    Add(stripe_index, token_base, word_in_stripe, all32);
    Add(stripe_index, stripe_index, stripe_base, all32);
    // Splits contain whole blocks of 8 or 16 tokens.
    for (; row + 8 <= full_end; row += 8) {
        RegTensor<int32_t> a, b, packed0, packed1, stripe0, stripe1;
        LoadAlign(a, raw + row * 16);
        LoadAlign(b, raw + row * 16 + 64);
        Gather(packed0, a, stripe_index);
        Gather(packed1, b, stripe_index);
        DeInterleave(stripe0, stripe1, packed0, packed1);
        StoreAlign(scratch + row * 8, stripe0, all32);
        StoreAlign(scratch + (512 + row) * 8, stripe1, all32);
    }
    for (; row < end; row += 8) {
        StoreAlign(scratch + row * 8, zero, all32);
        StoreAlign(scratch + (512 + row) * 8, zero, all32);
    }

    auto scales = reinterpret_cast<__ubuf__ uint16_t*>(raw + 512 * 16);
    auto packed = reinterpret_cast<__ubuf__ uint16_t*>(scratch + 512 * 16);
    auto all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> lane16;
    RegTensor<uint16_t> tmask, gmask, one, pad, token, group, pair, perm, offsets;
    Arange(lane16, static_cast<int16_t>(0));
    auto& lane = reinterpret_cast<RegTensor<uint16_t>&>(lane16);
    Duplicate(tmask, static_cast<uint16_t>(15), all16);
    Duplicate(gmask, static_cast<uint16_t>(96), all16);
    Duplicate(one, static_cast<uint16_t>(1), all16);
    Duplicate(pad, static_cast<uint16_t>(0x7F7F), all16);
    And(token, lane, tmask, all16);
    And(group, lane, gmask, all16);
    ShiftRights(pair, lane, static_cast<int16_t>(4), all16);
    And(pair, pair, one, all16);
    ShiftLefts(perm, token, static_cast<int16_t>(1), all16);
    Add(perm, perm, group, all16);
    Add(perm, perm, pair, all16);
    ShiftRights(offsets, group, static_cast<int16_t>(1), all16);
    Add(offsets, offsets, token, all16);
    // Full scale vectors need no per-iteration validity checks.
    int32_t scale_row = begin;
    for (; scale_row + 64 <= full_end; scale_row += 64) {
        RegTensor<uint16_t> raw_scales, native_scales;
        LoadAlign(raw_scales, scales + scale_row * 2);
        Gather(native_scales, raw_scales, perm);
        StoreAlign(packed + scale_row * 2, native_scales, all16);
    }
    if (scale_row < full_end) {
        RegTensor<uint16_t> raw_scales, native_scales;
        LoadAlign(raw_scales, scales + scale_row * 2);
        Gather(native_scales, raw_scales, perm);
        MaskReg valid;
        Compares<uint16_t, CMPMODE::LT>(valid, offsets, static_cast<uint16_t>(full_end - scale_row), all16);
        Select(native_scales, native_scales, pad, valid);
        StoreAlign(packed + scale_row * 2, native_scales, all16);
        scale_row += 64;
    }
    for (; scale_row < end; scale_row += 64) {
        StoreAlign(packed + scale_row * 2, pad, all16);
    }
}
"""


# Repack a half split into two K stripes and a scale plane, padding the issued matrix tail.
@tla.extern(source=_CONVERT_HALF)
def qsli_convert_raw_half(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    tokens: tla.Int32,
    issued: tla.Int32,
    half: tla.Int32,
) -> None: ...


# Convert the active half. The tokens argument counts valid rows and n includes Cube padding.
@tla.jit
def _convert_half(raw_ub, scratch, tokens, n, half):
    with tla.vec.func(mode="simd"):
        qsli_convert_raw_half(raw_ub, scratch, tokens, n, tla.Int32(half))


# Load the compact, page-rounded split into the selected L1 ring slot.
@tla.jit
def _reuse_transfer(compact, l1, page, blocks, bank, block):
    tokens = blocks * block
    n = (tokens + _PAGE - 1) // _PAGE * _PAGE
    # Keep the compact n-token span contiguous in L1. Repitching to the issued
    # 128-row MAD width happens only at the L1->L0B transfer.
    src = compact.ptr + page * (_PAGE * _WORDS_PER_TOKEN)
    dst = l1 + bank * (_SPLIT * _WORDS_PER_TOKEN)
    _snapshot_dma(dst, src, n * (_WORDS_PER_TOKEN * 4))


# Preserve compact storage in GM even when the final half needs additional L1 padding for Cube.
_PUBLISH_HALF_C = r"""
#include "kernel_operator.h"
#include "c_api/vector_datamove/vector_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qsli_publish_half_dma(
    uint64_t compact_base, uint64_t l1_slot, uint64_t scratch_addr,
    int32_t n, int32_t begin, int32_t rows, int32_t aligned) {
    auto cg = reinterpret_cast<__gm__ int32_t*>(compact_base);
    auto l1 = reinterpret_cast<__cbuf__ int32_t*>(l1_slot);
    auto sc = reinterpret_cast<__ubuf__ int32_t*>(scratch_addr);
    uint32_t row_bytes = static_cast<uint32_t>(rows) * 32u;
    uint32_t sf_bytes = static_cast<uint32_t>(rows) * 4u;
    asc_copy_ub2gm_align(cg + n * 16 + begin, sc + 512 * 16 + begin, 1u, sf_bytes,
                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, sf_bytes, sf_bytes);
    asc_copy_ub2gm_align(cg + begin * 8, sc + begin * 8, 2u, row_bytes,
                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, n * 32u, 512u * 32u);
    uint32_t al_bytes = static_cast<uint32_t>(aligned) * 32u;
    uint32_t al_sf_bytes = static_cast<uint32_t>(aligned) * 4u;
    asc_copy_ub2l1(l1 + begin * 8, sc + begin * 8, al_bytes);
    asc_copy_ub2l1(l1 + 512 * 8 + begin * 8, sc + 512 * 8 + begin * 8, al_bytes);
    asc_copy_ub2l1(l1 + 512 * 16 + begin, sc + 512 * 16 + begin, al_sf_bytes);
}
"""


# Write converted K and scales to the compact GM snapshot and the fixed-pitch L1 slot.
@tla.extern(source=_PUBLISH_HALF_C, name="qsli_publish_half_dma")
def _publish_half_dma(
    compact: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    l1: tla.Pointer[tla.Int32, tla.AddressSpace.l1],
    scratch: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    n: tla.Int32,
    begin: tla.Int32,
    rows: tla.Int32,
    aligned: tla.Int32,
) -> None: ...


# Limit the GM write to complete snapshot pages and round the L1 write to 128-token tiles.
@tla.jit
def _publish_half(compact, l1, scratch, page, blocks, bank, block, half):
    tokens = blocks * block
    n = (tokens + _PAGE - 1) // _PAGE * _PAGE
    begin = half * (_SPLIT // 2)
    rows = tla.Int32(0)
    if n > begin:
        rows = n - begin
        if rows > _SPLIT // 2:
            rows = tla.Int32(_SPLIT // 2)
    if rows > 0:
        aligned = (rows + 127) // 128 * 128
        base = compact.ptr + page * (_PAGE * _WORDS_PER_TOKEN)
        slot = l1 + bank * (_SPLIT * _WORDS_PER_TOKEN)
        _publish_half_dma(base, slot, scratch, n, tla.Int32(begin), rows, aligned)


# Convert each loaded half on FIRST and signal Cube readiness only after publishing the whole split.
@tla.jit
def _produce(
    compact, l1, raw_ub, scratch, records, di, bank, block, refill, ready, loaded, raw_free, copy_free, conv_ready
):
    page = records[di].to(tla.Int32)
    blocks = (records[di + 1].to(tla.Int32) >> 4) & 127
    tokens = blocks * block
    issued = (tokens + 127) // 128 * 128
    _cross_kv(bank, refill, tla.pipes.MTE3, False)
    for half in tla.range_constexpr(2):
        if half == 0 or issued > _SPLIT // 2:
            tla.wait_flag(loaded[half])
            tla.wait_flag(copy_free[half])
            _convert_half(raw_ub, scratch, tokens, issued, half)
            # Retire the raw slot and publish the converted half on their own pipes.
            tla.set_flag(raw_free[half])
            tla.set_flag(conv_ready[half])
            tla.wait_flag(conv_ready[half])
            _publish_half(compact, l1, scratch, page, blocks, bank, block, half)
            tla.set_flag(copy_free[half])
    _cross_kv(bank, ready, tla.pipes.MTE3, True)


# Wait for the ring slot to become free, reload it from the snapshot and notify the L0B loader.
@tla.jit
def _read_reuse(compact, l1, records, idx, bank, block, refill, ready):
    page = records[idx].to(tla.Int32)
    blocks = (records[idx + 1].to(tla.Int32) >> 4) & 127
    _local_kv(bank, refill, False)
    _reuse_transfer(compact, l1, page, blocks, bank, block)
    _local_kv(bank, ready, True)


# Stage the query heads and their four scale bytes per head for one query block in L1.
@tla.jit
def _load_query(q, qs, records, di, aq, sf, heads, heads_pad):
    row = records[di + 2].to(tla.Int32)
    nq = (records[di + 1].to(tla.Int32) >> 11) & 7
    # Copy each query's heads rows into its 16-row-aligned slot of the L1 tile;
    # the padding rows are ignored by the reduce (it only reads head < heads).
    for local in tla.range(nq):
        gq = tla.get_tile(q, tla.make_coord((row + local) * heads, 0), tla.make_shape(heads, _DIM))
        gs = tla.make_tensor(
            qs.ptr + (row + local) * heads * 4,
            tla.make_layout(
                tla.make_shape((1, heads), (2, 2)),
                tla.make_stride((row - row, 4), (1, 2)),
                origin_shape=tla.make_shape(heads, 4),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        tla.copy(tla.get_tile(aq, tla.make_coord(local * heads_pad, 0), tla.make_shape(heads, _DIM)), gq)
        tla.copy(tla.get_tile(sf, tla.make_coord(local * heads_pad, 0), tla.make_shape(heads, 4)), gs)


# Queue the next query block in the free REUSE buffer and skip requests past the final split.
@tla.jit
def _prefetch_query(q, qs, records, r0, r1, count0, count, seq, stage, l1q, l1s, qready, qfree, heads, heads_pad):
    if seq < count:
        di = _record(r0, r1, count0, seq)
        for slot in tla.range_constexpr(2):
            if stage == slot:
                tla.wait_flag(qfree[slot])
                _load_query(q, qs, records, di, l1q[slot], l1s[slot], heads, heads_pad)
                tla.set_flag(qready[slot])


# Transfer one query tile and its matching MX scales from L1 to L0A.
@tla.jit
def _query_l0a(a, aq, sf, local, m, heads_pad):
    src = tla.get_tile(aq, tla.make_coord(local * heads_pad, 0), tla.make_shape(m, _DIM))
    scale = tla.get_tile(sf, tla.make_coord(local * heads_pad, 0), tla.make_shape(m, 4))
    tla.copy(a, src, scale=scale)


# Prepare paired and single-query operands for the masks used by successive splits.
@tla.jit
def _install_query(aq, sf, width, pair_a, single_a, heads_pad):
    for pair in tla.range_constexpr(2):
        if pair * 2 + 1 < width:
            _query_l0a(pair_a[pair], aq, sf, pair * 2, 2 * heads_pad, heads_pad)
        for member in tla.range_constexpr(2):
            local = pair * 2 + member
            if local < width:
                _query_l0a(single_a[local], aq, sf, local, heads_pad, heads_pad)


# Read the FIRST K stripes and scale plane from a fixed-pitch L1 slot into L0B.
@tla.jit
def _load_l0b(l1, b, bank, rows, pitch):
    # FIRST stages the fixed 512-token slot and copies the issued width.
    fp4, e8 = tla.Float4E2M1, tla.Float8E8M0
    slot = l1 + bank * (_SPLIT * _WORDS_PER_TOKEN)
    k = _native(tla.recast_ptr(slot, dtype=fp4), (_DIM, pitch), (_DIM, rows), fp4, tla.arch.nZ)
    s = _native(tla.recast_ptr(slot + _SPLIT * 16, dtype=e8), (4, pitch), (4, rows), e8, tla.arch.nNMxScale)
    tla.copy(b, k, scale=s)


# Find the REUSE scale plane immediately after the compact data span and expand the L0B pitch.
@tla.jit
def _load_l0b_reuse(l1, b, bank, n, issued):
    slot = l1 + bank * (_SPLIT * _WORDS_PER_TOKEN)
    _reuse_l1_to_l0b(
        tla.recast_ptr(b.ptr, dtype=tla.UInt8),
        tla.recast_ptr(slot, dtype=tla.UInt8),
        tla.recast_ptr(slot + n * 16, dtype=tla.UInt8),
        n,
        issued,
    )


# Compute a query pair or singleton, then hand its BF16 scores to the target AIV via FIX.
@tla.jit
def _dot(a, b, c, dot, m, n, peer, stage, score_free, score_ready, cfree, cbank, reuse):
    f32 = tla.Float32
    acc = _matrix(c, m, n, f32, tla.arch.L0Clayout)
    for cb in tla.range_constexpr(2):
        if cbank == cb:
            tla.wait_flag(cfree[cb])
    if tla.const_expr(reuse):
        _reuse_mmad_mx(
            tla.recast_ptr(c, dtype=tla.UInt8),
            tla.recast_ptr(a.ptr, dtype=tla.UInt8),
            tla.recast_ptr(b.ptr, dtype=tla.UInt8),
            m,
            n,
        )
    else:
        tla.mmad_mx(acc, a, b, init_c=True, unit_flag=0b11, compute_order=tla.params.ComputeOrder.N_FIRST)
    _score_flag(peer, stage, score_free, tla.pipes.FIX, False)
    _l0c2ub_bf16_relu(dot, c, m, n, tla.Int32(peer))
    _score_flag(peer, stage, score_ready, tla.pipes.FIX, True)
    for cb in tla.range_constexpr(2):
        if cbank == cb:
            tla.set_flag(cfree[cb])


# Stage the weights and scatter maps for up to two queries assigned to this AIV.
@tla.jit
def _prefetch_epilogue(
    w,
    mapping,
    weights,
    map_ub,
    records,
    r0,
    r1,
    count0,
    count,
    seq,
    owner,
    stage,
    block,
    ready,
    free,
    heads,
    logits_width,
):
    if seq < count:
        di = _record(r0, r1, count0, seq)
        row = records[di + 2].to(tla.Int32) + owner * 2
        width = (records[di + 1].to(tla.Int32) >> 11) & 7
        owned = min(2, width - owner * 2)
        pitch = logits_width // block
        # Each UB bank holds two int16 rows. Keep its DMA destination 32B aligned
        # even for block=16, page=64, where the row pitch can be 4 mod 8.
        map_bank = (2 * pitch + 15) // 16 * 16
        wbank = (2 * heads + 15) // 16 * 16
        for bank in tla.range_constexpr(2):
            if stage == bank:
                tla.wait_flag(free[bank])
                if owned > 0:
                    wg = _matrix(w.ptr + row * heads, 1, owned * heads, tla.BFloat16, tla.arch.RowMajor)
                    wu = _matrix(weights + bank * wbank, 1, owned * heads, tla.BFloat16, tla.arch.RowMajor)
                    mg = _matrix(mapping.ptr + row * pitch, 1, owned * pitch, tla.Int16, tla.arch.RowMajor)
                    mu = _matrix(map_ub + bank * map_bank, 1, owned * pitch, tla.Int16, tla.arch.RowMajor)
                    tla.copy(wu, wg)
                    tla.copy(mu, mg)
                tla.set_flag(ready[bank])


# The installed DSL lacks native BF16 FMA and 16-bit vscatter index
# arithmetic in the same VF. Keep the register-only operations together;
# all GM/UB movement and ownership remain in TLA.
# Accumulate in head order and scatter only active lanes of each 128-token chunk.
# qsli_reduce_short handles the bounded tile sizes. The generic implementation
# also handles partial chunks and uses the per-query map to recover candidate order.
_REDUCE_SCATTER = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

__aicore__ __attribute__((always_inline)) void qsli_scatter_chunk(
    __ubuf__ bfloat16_t* out, RegTensor<bfloat16_t>& sum,
    RegTensor<uint16_t>& map_reg, RegTensor<uint16_t>& block_lane,
    RegTensor<uint16_t>& within, int16_t shift,
    int32_t base, int32_t begin, int32_t tokens, int32_t offset, int32_t block, int32_t limit) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> idx, pos, relative;
    Adds(idx, block_lane, static_cast<uint16_t>((base & 15) + offset / block), all);
    Gather(pos, map_reg, idx);
    ShiftLefts(pos, pos, shift, all);
    Add(pos, pos, within, all);
    Adds(relative, pos, static_cast<uint16_t>(-begin), all);
    uint32_t active = tokens > offset ? static_cast<uint32_t>(tokens - offset) : 0u;
    auto tail = UpdateMask<bfloat16_t>(active);
    MaskReg valid;
    Compares<uint16_t, CMPMODE::LT>(valid, relative, static_cast<uint16_t>(limit), tail);
    Scatter(out, sum, relative, valid);
}

template <int Chunks, int32_t H>
__aicore__ __attribute__((always_inline)) void qsli_reduce_short(__ubuf__ bfloat16_t* dots, __ubuf__ bfloat16_t* weights,
    __ubuf__ bfloat16_t* out, RegTensor<uint16_t>& map_reg,
    RegTensor<uint16_t>& block_lane, RegTensor<uint16_t>& within,
    int16_t shift, int32_t base, int32_t begin, int32_t tokens, int32_t block,
    int32_t heads, int32_t limit) {
    const int32_t nh = (H > 0) ? H : heads;
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<bfloat16_t> a0, a1, a2, a3;
    Duplicate(a0, static_cast<bfloat16_t>(0.0f), all);
    a1 = a2 = a3 = a0;
    for (int32_t head = 0; head < nh; ++head) {
        auto src = dots + head * (128 * Chunks);
        RegTensor<bfloat16_t> weight, x0, x1, x2, x3;
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(weight, weights + head);
        LoadAlign(x0, src + 0);
        MulAddDst(a0, x0, weight, all);
        if constexpr (Chunks > 1) {
            LoadAlign(x1, src + 128);
            MulAddDst(a1, x1, weight, all);
        }
        if constexpr (Chunks > 2) {
            LoadAlign(x2, src + 256);
            MulAddDst(a2, x2, weight, all);
        }
        if constexpr (Chunks > 3) {
            LoadAlign(x3, src + 384);
            MulAddDst(a3, x3, weight, all);
        }
    }
    qsli_scatter_chunk(out, a0, map_reg, block_lane, within, shift, base, begin, tokens, 0, block, limit);
    if constexpr (Chunks > 1) qsli_scatter_chunk(out, a1, map_reg, block_lane, within, shift, base, begin, tokens, 128, block, limit);
    if constexpr (Chunks > 2) qsli_scatter_chunk(out, a2, map_reg, block_lane, within, shift, base, begin, tokens, 256, block, limit);
    if constexpr (Chunks > 3) qsli_scatter_chunk(out, a3, map_reg, block_lane, within, shift, base, begin, tokens, 384, block, limit);
}

template <int32_t H, int32_t HP, int32_t STRIDE>
__aicore__ __attribute__((always_inline)) void qsli_reduce_scatter_fused_impl(
    uint64_t dot_addr, uint64_t weight_addr, uint64_t mapping_addr, uint64_t out_addr,
    int32_t maps, int32_t begin0, int32_t begin1, int32_t tokens, int32_t stride,
    int32_t block, int32_t mask, int32_t heads, int32_t heads_pad, int32_t out_stride) {
    const int32_t nh = (H > 0) ? H : heads;
    const int32_t nrow = (HP > 0) ? HP : heads_pad;
    const int32_t nstride = (STRIDE > 0) ? STRIDE : out_stride;
    auto dots = reinterpret_cast<__ubuf__ bfloat16_t*>(dot_addr);
    auto weights = reinterpret_cast<__ubuf__ bfloat16_t*>(weight_addr);
    auto map = reinterpret_cast<__ubuf__ uint16_t*>(mapping_addr);
    auto out = reinterpret_cast<__ubuf__ bfloat16_t*>(out_addr);
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<int16_t> lane;
    RegTensor<uint16_t> block_lane, within, block_mask;
    const int16_t shift = block == 8 ? 3 : 4;
    Arange(lane, static_cast<int16_t>(0));
    auto& lane_bits = reinterpret_cast<RegTensor<uint16_t>&>(lane);
    ShiftRights(block_lane, lane_bits, shift, all);
    Duplicate(block_mask, static_cast<uint16_t>(block - 1), all);
    And(within, lane_bits, block_mask, all);
    if (mask == 3 && stride == 512) {
        RegTensor<bfloat16_t> a0, a1, a2, a3, b0, b1, b2, b3;
        Duplicate(a0, static_cast<bfloat16_t>(0.0f), all);
        a1 = a2 = a3 = b0 = b1 = b2 = b3 = a0;
        for (int32_t head = 0; head < nh; ++head) {
            auto src0 = dots + head * 512;
            auto src1 = dots + (nrow + head) * 512;
            RegTensor<bfloat16_t> x0, x1, x2, x3, w0, y0, y1, y2, y3, w1;
            LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w0, weights + head);
            LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w1, weights + nh + head);
            LoadAlign(x0, src0);
            LoadAlign(x1, src0 + 128);
            LoadAlign(x2, src0 + 256);
            LoadAlign(x3, src0 + 384);
            MulAddDst(a0, x0, w0, all);
            MulAddDst(a1, x1, w0, all);
            MulAddDst(a2, x2, w0, all);
            MulAddDst(a3, x3, w0, all);
            LoadAlign(y0, src1);
            LoadAlign(y1, src1 + 128);
            LoadAlign(y2, src1 + 256);
            LoadAlign(y3, src1 + 384);
            MulAddDst(b0, y0, w1, all);
            MulAddDst(b1, y1, w1, all);
            MulAddDst(b2, y2, w1, all);
            MulAddDst(b3, y3, w1, all);
        }
        int32_t base0 = maps & 65535;
        int32_t base1 = (maps >> 16) & 65535;
        RegTensor<uint16_t> map0, map1;
        LoadAlign(map0, map + (base0 & ~15));
        qsli_scatter_chunk(out, a0, map0, block_lane, within, shift, base0, begin0, tokens, 0, block, nstride);
        qsli_scatter_chunk(out, a1, map0, block_lane, within, shift, base0, begin0, tokens, 128, block, nstride);
        qsli_scatter_chunk(out, a2, map0, block_lane, within, shift, base0, begin0, tokens, 256, block, nstride);
        qsli_scatter_chunk(out, a3, map0, block_lane, within, shift, base0, begin0, tokens, 384, block, nstride);
        LoadAlign(map1, map + (base1 & ~15));
        qsli_scatter_chunk(out + nstride, b0, map1, block_lane, within, shift, base1, begin1, tokens, 0, block, nstride);
        qsli_scatter_chunk(out + nstride, b1, map1, block_lane, within, shift, base1, begin1, tokens, 128, block, nstride);
        qsli_scatter_chunk(out + nstride, b2, map1, block_lane, within, shift, base1, begin1, tokens, 256, block, nstride);
        qsli_scatter_chunk(out + nstride, b3, map1, block_lane, within, shift, base1, begin1, tokens, 384, block, nstride);
    } else {
        for (int32_t q = 0; q < 2; ++q) {
            if (((mask >> q) & 1) == 0) continue;
            auto q_dots = dots + ((mask == 3 && q == 1) ? (nrow * stride) : 0);
            auto q_weights = weights + q * nh;
            auto q_out = out + q * nstride;
            int32_t base = (mask == 3 && q == 1) ? ((maps >> 16) & 65535) : (maps & 65535);
            int32_t begin = q == 0 ? begin0 : begin1;
            RegTensor<uint16_t> map_reg;
            LoadAlign(map_reg, map + (base & ~15));
            if (stride == 128) qsli_reduce_short<1, H>(q_dots, q_weights, q_out, map_reg, block_lane, within, shift, base, begin, tokens, block, nh, nstride);
            else if (stride == 256) qsli_reduce_short<2, H>(q_dots, q_weights, q_out, map_reg, block_lane, within, shift, base, begin, tokens, block, nh, nstride);
            else if (stride == 384) qsli_reduce_short<3, H>(q_dots, q_weights, q_out, map_reg, block_lane, within, shift, base, begin, tokens, block, nh, nstride);
            else qsli_reduce_short<4, H>(q_dots, q_weights, q_out, map_reg, block_lane, within, shift, base, begin, tokens, block, nh, nstride);
        }
    }
}

extern "C" [aicore] __attribute__((always_inline)) void qsli_reference_reduce_scatter_fused(
    uint64_t dot_addr, uint64_t weight_addr, uint64_t mapping_addr, uint64_t out_addr,
    int32_t maps, int32_t begin0, int32_t begin1, int32_t tokens, int32_t stride,
    int32_t block, int32_t mask, int32_t heads, int32_t heads_pad, int32_t out_stride) {
    if (heads == 32 && heads_pad == 32 && out_stride == 16384) {
        qsli_reduce_scatter_fused_impl<32, 32, 16384>(dot_addr, weight_addr, mapping_addr, out_addr,
            maps, begin0, begin1, tokens, stride, block, mask, heads, heads_pad, out_stride);
    } else {
        qsli_reduce_scatter_fused_impl<0, 0, 0>(dot_addr, weight_addr, mapping_addr, out_addr,
            maps, begin0, begin1, tokens, stride, block, mask, heads, heads_pad, out_stride);
    }
}
"""


# Reduce weighted head scores and scatter valid tokens to their candidate-order output positions.
@tla.extern(source=_REDUCE_SCATTER)
def qsli_reference_reduce_scatter_fused(
    dots: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    mapping: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    maps: tla.Int32,
    begin0: tla.Int32,
    begin1: tla.Int32,
    tokens: tla.Int32,
    stride: tla.Int32,
    block: tla.Int32,
    mask: tla.Int32,
    heads: tla.Int32,
    heads_pad: tla.Int32,
    out_stride: tla.Int32,
) -> None: ...


# Dispatch the SIMD reduction with a two-bit query mask and a per-query mapping offset.
@tla.jit
def _reduce_scores(
    dot, weights, mapping, logits, maps, begin0, begin1, tokens, n, block, mask, heads, heads_pad, logits_width
):
    with tla.vec.func(mode="simd"):
        qsli_reference_reduce_scatter_fused(
            dot,
            weights,
            mapping,
            logits,
            maps,
            begin0,
            begin1,
            tokens,
            n,
            tla.Int32(block),
            mask,
            tla.Int32(heads),
            tla.Int32(heads_pad),
            tla.Int32(logits_width),
        )


# Copy the contiguous output interval accumulated across all splits of this query block to GM.
@tla.jit
def _flush(logits, out, records, di, row, owner, width, begin0, begin1, logits_width):
    for local in tla.range_constexpr(2):
        q = owner * 2 + local
        if q < width:
            r = records[di + 6 + q].to(tla.Int32)
            begin = begin0 if local == 0 else begin1
            count = (r & 65535) + ((r >> 16) & 65535) - begin
            if count > 0:
                src = _matrix(logits + local * logits_width, 1, count, tla.BFloat16, tla.arch.RowMajor)
                dst = _matrix(out.ptr + (row + q) * logits_width + begin, 1, count, tla.BFloat16, tla.arch.RowMajor)
                tla.copy(dst, src)


# Process both AIV record ranges in the same order on Cube and Vector. FIRST builds the KV
# snapshot while computing scores. REUSE loads that snapshot and overlaps two score stages.
@tla.kernel
def _native_ring(
    q: tla.Tensor,
    qs: tla.Tensor,
    w: tla.Tensor,
    raw: tla.Tensor,
    rs: tla.Tensor,
    physical: tla.Tensor,
    ranges: tla.Tensor,
    records: tla.Tensor,
    mapping: tla.Tensor,
    compact: tla.Tensor,
    out: tla.Tensor,
    page_stride_words: tla.Int32,
    first: tla.Constexpr[bool],
    block: tla.Constexpr[int],
    pa_layout: tla.Constexpr[int],
    page_tokens: tla.Constexpr[int],
    heads: tla.Constexpr[int],
    logits_width: tla.Constexpr[int],
    gather_mode: tla.Constexpr[int],
):
    fp4, e8, bf16 = tla.Float4E2M1, tla.Float8E8M0, tla.BFloat16
    heads_pad = (heads + 15) // 16 * 16
    # Six non-aliasing native L1 slots. A record changes slot only at the next
    # SplitKV (not at a query pair). Two score credits are per AIV in REUSE.
    l1 = tla.allocate(_RING * _SPLIT * _WORDS_PER_TOKEN, tla.Int32, tla.AddressSpace.l1, 512)
    q_current = _matrix(
        tla.allocate(4 * heads_pad * _DIM, fp4, tla.AddressSpace.l1, 512), 4 * heads_pad, _DIM, fp4, tla.arch.zN
    )
    sf_current = _matrix(
        tla.allocate(4 * heads_pad * 4, e8, tla.AddressSpace.l1, 512), 4 * heads_pad, 4, e8, tla.arch.zZMxScale
    )
    l0a = tla.allocate(4 * heads_pad * _DIM, tla.Int8, tla.AddressSpace.l0a, 512)
    l0b = tla.allocate(_SPLIT * _DIM, tla.Int8, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(2 * 2 * heads_pad * _SPLIT, tla.Float32, tla.AddressSpace.l0c, 1024)
    # REUSE can dedicate the space saved on raw and conversion buffers to a second score stage.
    score_stages = 1 if first else 2
    dots_size = score_stages * 2 * heads_pad * _SPLIT
    map_bank = (2 * (logits_width // block) + 15) // 16 * 16
    mapping_size = 2 * map_bank + 128
    # Bank sizes count 16-bit elements, but all offsets into the byte-addressed arena below are in bytes.
    weights_offset = dots_size * 2
    wbank = (2 * heads + 15) // 16 * 16
    mapping_offset = weights_offset + 4 * wbank
    logits_offset = mapping_offset + mapping_size * 2
    scratch_offset = logits_offset + 4 * logits_width
    raw_offset = scratch_offset + _SPLIT * _WORDS_PER_TOKEN * 4
    end = raw_offset + _SPLIT * _WORDS_PER_TOKEN * 4 if first else scratch_offset
    # Planning completes before the FIRST pipeline consumes this same UB arena.
    arena = tla.allocate(end, tla.UInt8, tla.AddressSpace.ub, 256)
    dots = tla.recast_ptr(arena, dtype=bf16)
    weights = tla.recast_ptr(arena + weights_offset, dtype=bf16)
    map_ub = tla.recast_ptr(arena + mapping_offset, dtype=tla.Int16)
    logits = tla.recast_ptr(arena + logits_offset, dtype=bf16)
    score_ready0 = tla.cross_flag("score_ready0", mode=4)
    score_free0 = tla.cross_flag("score_free0", mode=4)
    if tla.const_expr(first):
        scratch = tla.recast_ptr(arena + scratch_offset, dtype=tla.Int32)
        raw_ub = tla.recast_ptr(arena + raw_offset, dtype=tla.Int32)
        loaded = (
            tla.flag("raw_loaded0", tla.pipes.MTE2, tla.pipes.VECTOR),
            tla.flag("raw_loaded1", tla.pipes.MTE2, tla.pipes.VECTOR),
        )
        raw_free = (
            tla.flag("raw_free0", tla.pipes.VECTOR, tla.pipes.MTE2),
            tla.flag("raw_free1", tla.pipes.VECTOR, tla.pipes.MTE2),
        )
        copy_free = (
            tla.flag("copy_free0", tla.pipes.MTE3, tla.pipes.VECTOR),
            tla.flag("copy_free1", tla.pipes.MTE3, tla.pipes.VECTOR),
        )
        conv_ready = (
            tla.flag("conv_ready0", tla.pipes.VECTOR, tla.pipes.MTE3),
            tla.flag("conv_ready1", tla.pipes.VECTOR, tla.pipes.MTE3),
        )
        score_ready, score_free = (score_ready0,), (score_free0,)
        ready = (
            tla.cross_flag("ready0", mode=4),
            tla.cross_flag("ready1", mode=4),
            tla.cross_flag("ready2", mode=4),
            tla.cross_flag("ready3", mode=4),
            tla.cross_flag("ready4", mode=4),
            tla.cross_flag("ready5", mode=4),
        )
        refill = (
            tla.cross_flag("free0", mode=4),
            tla.cross_flag("free1", mode=4),
            tla.cross_flag("free2", mode=4),
            tla.cross_flag("free3", mode=4),
            tla.cross_flag("free4", mode=4),
            tla.cross_flag("free5", mode=4),
        )
    else:
        score_ready = (score_ready0, tla.cross_flag("score_ready1", mode=4))
        score_free = (score_free0, tla.cross_flag("score_free1", mode=4))
        ready = (
            tla.flag("ready0", tla.pipes.MTE2, tla.pipes.MTE1),
            tla.flag("ready1", tla.pipes.MTE2, tla.pipes.MTE1),
            tla.flag("ready2", tla.pipes.MTE2, tla.pipes.MTE1),
            tla.flag("ready3", tla.pipes.MTE2, tla.pipes.MTE1),
            tla.flag("ready4", tla.pipes.MTE2, tla.pipes.MTE1),
            tla.flag("ready5", tla.pipes.MTE2, tla.pipes.MTE1),
        )
        refill = (
            tla.flag("free0", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("free1", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("free2", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("free3", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("free4", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("free5", tla.pipes.MTE1, tla.pipes.MTE2),
        )
    qready0 = tla.flag("q_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
    qfree0 = tla.flag("q_free0", tla.pipes.MTE1, tla.pipes.MTE2)
    if tla.const_expr(not first):
        q_next = _matrix(
            tla.allocate(4 * heads_pad * _DIM, fp4, tla.AddressSpace.l1, 512), 4 * heads_pad, _DIM, fp4, tla.arch.zN
        )
        sf_next = _matrix(
            tla.allocate(4 * heads_pad * 4, e8, tla.AddressSpace.l1, 512), 4 * heads_pad, 4, e8, tla.arch.zZMxScale
        )
        l1q, l1s = (q_current, q_next), (sf_current, sf_next)
        qready = (qready0, tla.flag("q_ready1", tla.pipes.MTE2, tla.pipes.MTE1))
        qfree = (qfree0, tla.flag("q_free1", tla.pipes.MTE1, tla.pipes.MTE2))
    load_done = tla.flag("load_done", tla.pipes.MTE1, tla.pipes.CUBE)
    bfree = (
        tla.flag("b_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=0),
        tla.flag("b_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=1),
    )
    afree = tla.flag("a_free", tla.pipes.CUBE, tla.pipes.MTE1, id=2)
    cfree = (tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE), tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE))
    epi_ready = (
        tla.flag("epi_ready0", tla.pipes.MTE2, tla.pipes.VECTOR),
        tla.flag("epi_ready1", tla.pipes.MTE2, tla.pipes.VECTOR),
    )
    epi_free = (
        tla.flag("epi_free0", tla.pipes.VECTOR, tla.pipes.MTE2),
        tla.flag("epi_free1", tla.pipes.VECTOR, tla.pipes.MTE2),
    )
    logits_ready = tla.flag("logits_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    logits_free = tla.flag("logits_free", tla.pipes.MTE3, tla.pipes.VECTOR)

    with tla.cube():
        pair_a = (
            _matrix(tla.recast_ptr(l0a, dtype=fp4), 2 * heads_pad, _DIM, fp4, tla.arch.zN),
            _matrix(tla.recast_ptr(l0a + heads_pad * _DIM, dtype=fp4), 2 * heads_pad, _DIM, fp4, tla.arch.zN),
        )
        single_a = (
            _matrix(tla.recast_ptr(l0a + 4 * (heads_pad * _DIM // 2), dtype=fp4), heads_pad, _DIM, fp4, tla.arch.zN),
            _matrix(tla.recast_ptr(l0a + 5 * (heads_pad * _DIM // 2), dtype=fp4), heads_pad, _DIM, fp4, tla.arch.zN),
            _matrix(tla.recast_ptr(l0a + 6 * (heads_pad * _DIM // 2), dtype=fp4), heads_pad, _DIM, fp4, tla.arch.zN),
            _matrix(tla.recast_ptr(l0a + 7 * (heads_pad * _DIM // 2), dtype=fp4), heads_pad, _DIM, fp4, tla.arch.zN),
        )
        c = tla.arch.block_idx()
        r0 = ranges[4 * c].to(tla.Int32)
        r1 = ranges[4 * c + 2].to(tla.Int32)
        count0 = ranges[4 * c + 1].to(tla.Int32) - r0
        count = count0 + ranges[4 * c + 3].to(tla.Int32) - r1
        for credit in tla.range_constexpr(2):
            tla.set_flag(bfree[credit])
        for cb in tla.range_constexpr(2):
            tla.set_flag(cfree[cb])
        tla.set_flag(afree)
        if tla.const_expr(not first):
            for slot in tla.range_constexpr(2):
                tla.set_flag(qfree[slot])
        for fill in tla.range_constexpr(_RING):
            if tla.const_expr(first):
                tla.cross_core_set_flag(refill[fill], tla.pipes.MTE1, aiv_id=(fill ^ 1) & 1)
            else:
                tla.set_flag(refill[fill])
        if tla.const_expr(not first):
            # Prime the compact KV slots before issuing the first query.
            # Independent ready flags gate both consumers on MTE1.
            for ahead in tla.range(min(count, _LOOKAHEAD)):
                _read_reuse(compact, l1, records, _record(r0, r1, count0, ahead), ahead, block, refill, ready)
            _prefetch_query(q, qs, records, r0, r1, count0, count, 0, 0, l1q, l1s, qready, qfree, heads, heads_pad)
        # Score stages advance per active query pair. The L0C bank alternates on every issued matrix product.
        score0, score1, cbank = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        query_stage = tla.Int32(0)
        for seq in tla.range(count):
            bank = seq % _RING
            di = _record(r0, r1, count0, seq)
            control = records[di + 1].to(tla.Int32)
            width = (control >> 11) & 7
            n = (((control >> 4) & 127) * block + 127) // 128 * 128
            # The compact scale offset depends on the stored page count, even when n rounds up by another 64.
            compact_n = (((control >> 4) & 127) * block + _PAGE - 1) // _PAGE * _PAGE
            for credit in tla.range_constexpr(2):
                if credit == seq % 2:
                    tla.wait_flag(bfree[credit])
            if control & _BEGIN != 0:
                tla.wait_flag(afree)
                # Install both pair and single forms once for this QBlock.
                if tla.const_expr(first):
                    tla.set_flag(qfree0)
                    tla.wait_flag(qfree0)
                    _load_query(q, qs, records, di, q_current, sf_current, heads, heads_pad)
                    tla.set_flag(qready0)
                    tla.wait_flag(qready0)
                    _install_query(q_current, sf_current, width, pair_a, single_a, heads_pad)
                else:
                    for wait_q in tla.range_constexpr(2):
                        if query_stage == wait_q:
                            tla.wait_flag(qready[wait_q])
                    # The first split carries the group length, so prefetch can skip all remaining splits of this query.
                    next_seq = seq + records[di + 3].to(tla.Int32)
                    _prefetch_query(
                        q,
                        qs,
                        records,
                        r0,
                        r1,
                        count0,
                        count,
                        next_seq,
                        query_stage ^ 1,
                        l1q,
                        l1s,
                        qready,
                        qfree,
                        heads,
                        heads_pad,
                    )
                    for install_q in tla.range_constexpr(2):
                        if query_stage == install_q:
                            _install_query(l1q[install_q], l1s[install_q], width, pair_a, single_a, heads_pad)
                            tla.set_flag(qfree[install_q])
                    query_stage = query_stage ^ 1
            if tla.const_expr(first):
                _cross_kv(bank, ready, tla.pipes.MTE1, False)
            else:
                _local_kv(bank, ready, False)
                if seq + _LOOKAHEAD < count:
                    fetch_seq = seq + _LOOKAHEAD
                    fetch_bank = fetch_seq % _RING
                    fetch_di = _record(r0, r1, count0, fetch_seq)
                    _read_reuse(compact, l1, records, fetch_di, fetch_bank, block, refill, ready)
            if tla.const_expr(first):
                b = _matrix(
                    tla.recast_ptr(l0b + (seq % 2) * (_SPLIT * _DIM // 2), dtype=fp4), _DIM, n, fp4, tla.arch.nZ
                )
                _load_l0b(l1, b, bank, n, tla.Int32(_SPLIT))
            else:
                b = _matrix(
                    tla.recast_ptr(l0b + (seq % 2) * (_SPLIT * _DIM // 2), dtype=fp4), _DIM, n, fp4, tla.arch.nZ
                )
                _load_l0b_reuse(l1, b, bank, compact_n, n)
            if tla.const_expr(first):
                _cross_kv(bank, refill, tla.pipes.MTE1, True)
            else:
                _local_kv(bank, refill, True)
            tla.set_flag(load_done)
            tla.wait_flag(load_done)
            # Each mask bit selects one query. A singleton uses only one padded head tile in the accumulator.
            for pair in tla.range_constexpr(2):
                mask = (control >> (2 * pair)) & 3
                if mask != 0:
                    stage = score0 if pair == 0 else score1
                    dot = dots + stage * (2 * heads_pad * _SPLIT)
                    acc = l0c + cbank * (2 * heads_pad * _SPLIT)
                    if mask == 3:
                        _dot(
                            pair_a[pair],
                            b,
                            acc,
                            dot,
                            2 * heads_pad,
                            n,
                            pair,
                            stage,
                            score_free,
                            score_ready,
                            cfree,
                            cbank,
                            not first,
                        )
                    elif mask == 1:
                        _dot(
                            single_a[pair * 2],
                            b,
                            acc,
                            dot,
                            heads_pad,
                            n,
                            pair,
                            stage,
                            score_free,
                            score_ready,
                            cfree,
                            cbank,
                            not first,
                        )
                    else:
                        _dot(
                            single_a[pair * 2 + 1],
                            b,
                            acc,
                            dot,
                            heads_pad,
                            n,
                            pair,
                            stage,
                            score_free,
                            score_ready,
                            cfree,
                            cbank,
                            not first,
                        )
                    cbank = cbank ^ 1
                    if tla.const_expr(score_stages == 2):
                        if tla.const_expr(pair == 0):
                            score0 = score0 ^ 1
                        else:
                            score1 = score1 ^ 1
            for credit in tla.range_constexpr(2):
                if credit == seq % 2:
                    tla.set_flag(bfree[credit])
            if control & _END != 0:
                tla.set_flag(afree)
        for credit in tla.range_constexpr(2):
            tla.wait_flag(bfree[credit])
        tla.wait_flag(afree)
        for cb in tla.range_constexpr(2):
            tla.wait_flag(cfree[cb])
        if tla.const_expr(not first):
            for slot in tla.range_constexpr(2):
                tla.wait_flag(qfree[slot])
        # Drain both AIVs, including unused stages whose initial free flags were never consumed.
        for drain in tla.range_constexpr(score_stages):
            _score_flag(0, drain, score_free, tla.pipes.FIX, False)
            _score_flag(1, drain, score_free, tla.pipes.FIX, False)
        if tla.const_expr(not first):
            for drain_bank in tla.range_constexpr(_RING):
                tla.wait_flag(refill[drain_bank])
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        c = tla.arch.block_idx()
        # Each AIV reduces its own query pair. FIRST gather ownership follows ring parity independently.
        owner = tla.arch.sub_block_idx()
        r0 = ranges[4 * c].to(tla.Int32)
        r1 = ranges[4 * c + 2].to(tla.Int32)
        count0 = ranges[4 * c + 1].to(tla.Int32) - r0
        count = count0 + ranges[4 * c + 3].to(tla.Int32) - r1
        for stage in tla.range_constexpr(score_stages):
            _score_flag(owner, stage, score_free, tla.pipes.VECTOR, True)
        if tla.const_expr(first):
            tla.set_flag(raw_free[0])
            tla.set_flag(raw_free[1])
            tla.set_flag(copy_free[0])
            tla.set_flag(copy_free[1])
            for prefill in tla.range(_RING):
                if owner == ((prefill ^ 1) & 1) and prefill < count:
                    preload_di = _record(r0, r1, count0, prefill)
                    preload_n = ((records[preload_di + 1].to(tla.Int32) >> 4) & 127) * block
                    _prefetch_half(
                        raw,
                        rs,
                        physical,
                        records,
                        preload_di,
                        raw_ub,
                        0,
                        block,
                        pa_layout,
                        page_tokens,
                        page_stride_words,
                        raw_free[0],
                        loaded[0],
                        gather_mode,
                    )
                    if preload_n > _SPLIT // 2:
                        _prefetch_half(
                            raw,
                            rs,
                            physical,
                            records,
                            preload_di,
                            raw_ub,
                            1,
                            block,
                            pa_layout,
                            page_tokens,
                            page_stride_words,
                            raw_free[1],
                            loaded[1],
                            gather_mode,
                        )
                    _produce(
                        compact,
                        l1,
                        raw_ub,
                        scratch,
                        records,
                        preload_di,
                        prefill,
                        block,
                        refill,
                        ready,
                        loaded,
                        raw_free,
                        copy_free,
                        conv_ready,
                    )
        score, begin0, begin1 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        epi_stage = tla.Int32(0)
        tla.set_flag(logits_free)
        tla.set_flag(epi_free[0])
        tla.set_flag(epi_free[1])
        _prefetch_epilogue(
            w,
            mapping,
            weights,
            map_ub,
            records,
            r0,
            r1,
            count0,
            count,
            0,
            owner,
            0,
            block,
            epi_ready,
            epi_free,
            heads,
            logits_width,
        )
        for seq in tla.range(count):
            di = _record(r0, r1, count0, seq)
            control = records[di + 1].to(tla.Int32)
            row = records[di + 2].to(tla.Int32)
            width = (control >> 11) & 7
            mask = (control >> (2 * owner)) & 3
            if control & _BEGIN != 0:
                begin0 = records[di + 6 + owner * 2].to(tla.Int32) & 65535
                begin1 = records[di + 7 + owner * 2].to(tla.Int32) & 65535
                tla.wait_flag(logits_free)
                for consume_ep in tla.range_constexpr(2):
                    if epi_stage == consume_ep:
                        tla.wait_flag(epi_ready[consume_ep])
                next_group = seq + records[di + 3].to(tla.Int32)
                _prefetch_epilogue(
                    w,
                    mapping,
                    weights,
                    map_ub,
                    records,
                    r0,
                    r1,
                    count0,
                    count,
                    next_group,
                    owner,
                    epi_stage ^ 1,
                    block,
                    epi_ready,
                    epi_free,
                    heads,
                    logits_width,
                )
            if tla.const_expr(first):
                bank = seq % _RING
                # Overlap the first raw half of the next occupant of this bank with reduction of the current scores.
                next_di = _record(r0, r1, count0, seq + _RING)
                if owner == ((bank ^ 1) & 1) and seq + _RING < count:
                    _prefetch_half(
                        raw,
                        rs,
                        physical,
                        records,
                        next_di,
                        raw_ub,
                        0,
                        block,
                        pa_layout,
                        page_tokens,
                        page_stride_words,
                        raw_free[0],
                        loaded[0],
                        gather_mode,
                    )
            if mask != 0:
                tokens = ((control >> 4) & 127) * block
                n = (tokens + 127) // 128 * 128
                dot = dots + score * (2 * heads_pad * _SPLIT)
                _score_flag(owner, score, score_ready, tla.pipes.VECTOR, False)
                bank_weights = weights + epi_stage * wbank
                current_map = map_ub + epi_stage * map_bank
                maps = records[di + 4 + owner].to(tla.Int32)
                # Constant width and mask avoid a spill fence after SIMT
                # gathering and reduce the REUSE epilogue startup cost.
                if tla.const_expr(
                    gather_mode == 2 or (not first and heads == 32 and block == 8 and logits_width == 16384)
                ):
                    for chunks in tla.range_constexpr(1, 5):
                        if n == chunks * 128:
                            for active in tla.range_constexpr(1, 4):
                                if mask == active:
                                    _reduce_scores(
                                        dot,
                                        bank_weights,
                                        current_map,
                                        logits,
                                        maps,
                                        begin0,
                                        begin1,
                                        tokens,
                                        tla.Int32(chunks * 128),
                                        block,
                                        tla.Int32(active),
                                        heads,
                                        heads_pad,
                                        logits_width,
                                    )
                else:
                    _reduce_scores(
                        dot,
                        bank_weights,
                        current_map,
                        logits,
                        maps,
                        begin0,
                        begin1,
                        tokens,
                        n,
                        block,
                        mask,
                        heads,
                        heads_pad,
                        logits_width,
                    )
                _score_flag(owner, score, score_free, tla.pipes.VECTOR, True)
                if tla.const_expr(score_stages == 2):
                    score = score ^ 1
            if tla.const_expr(first):
                if owner == ((bank ^ 1) & 1) and seq + _RING < count:
                    next_n = ((records[next_di + 1].to(tla.Int32) >> 4) & 127) * block
                    if next_n > _SPLIT // 2:
                        _prefetch_half(
                            raw,
                            rs,
                            physical,
                            records,
                            next_di,
                            raw_ub,
                            1,
                            block,
                            pa_layout,
                            page_tokens,
                            page_stride_words,
                            raw_free[1],
                            loaded[1],
                            gather_mode,
                        )
                    _produce(
                        compact,
                        l1,
                        raw_ub,
                        scratch,
                        records,
                        next_di,
                        bank,
                        block,
                        refill,
                        ready,
                        loaded,
                        raw_free,
                        copy_free,
                        conv_ready,
                    )
            if control & _END != 0:
                # Retire the previous contiguous interval before reusing UB.
                tla.set_flag(logits_ready)
                tla.wait_flag(logits_ready)
                for release_ep in tla.range_constexpr(2):
                    if epi_stage == release_ep:
                        tla.set_flag(epi_free[release_ep])
                epi_stage = epi_stage ^ 1
                _flush(logits, out, records, di, row, owner, width, begin0, begin1, logits_width)
                tla.set_flag(logits_free)
        tla.wait_flag(logits_free)
        tla.wait_flag(epi_free[0])
        tla.wait_flag(epi_free[1])
        if tla.const_expr(first):
            tla.wait_flag(raw_free[0])
            tla.wait_flag(raw_free[1])
            tla.wait_flag(copy_free[0])
            tla.wait_flag(copy_free[1])
            for drained in tla.range_constexpr(_RING):
                if owner == ((drained ^ 1) & 1):
                    tla.cross_core_wait_flag(refill[drained], tla.pipes.MTE3, aiv_id=(drained ^ 1) & 1)
        tla.pipe_barrier(tla.pipes.ALL)


@dataclass(frozen=True)
class ReferenceSparseKV:
    """Keep the FIRST snapshot and the plan that addresses it together for REUSE.

    Each Cube consumes two half-open AIV ranges of split records. A record's
    compact page indexes both the physical block starts and the packed words.
    Only pages referenced by these records are initialized by FIRST.
    """

    # Physical token positions use one entry per candidate block, including compact page padding.
    physical_starts: object
    aiv_ranges: object
    split_kv: object
    # Packed GM snapshot in 32-bit words. The block field below counts tokens per candidate block.
    words: object
    block: int


def allocate_reference_sparse_kv(physical_starts, aiv_ranges, split_kv, *, block=8):
    """Allocate FIRST's output. Keep these same plan tensors for ordered REUSE."""
    import torch

    if block not in (8, 16):
        raise ValueError("sparse block must be 8 or 16")
    count = physical_starts.numel()
    if count == 0 or count % (_PAGE // block):
        raise ValueError("physical_starts must contain whole 64-token compact pages")
    if count * block * _WORDS_PER_TOKEN > 2**31 - 1:
        raise ValueError("compact storage exceeds int32 word indexing")
    return ReferenceSparseKV(
        physical_starts,
        aiv_ranges,
        split_kv,
        physical_starts.new_empty((count * block * _WORDS_PER_TOKEN,), dtype=torch.int32),
        block,
    )


# Cache compiled launchers only. Each call supplies the current tensors, stream and page stride.
_ARTIFACTS = {}


def _ring_constants(first, block, pa_layout, page_tokens, heads, logits_width, rows):
    # Mode 0 interleaves data and scale DMA. Mode 1 issues two passes.
    # Mode 2 uses SIMT for scales, falling back to two passes on 4B-only alignment.
    gather_mode = 0
    if first and pa_layout == 2 and block == 8:
        # With contiguous stripe loads, SIMT scale gather pays off from
        # three six-query requests. Keep DMA for the smallest batches.
        if rows >= 18 and (heads, page_tokens, logits_width) == (32, 128, 16384):
            gather_mode = 2
        elif rows >= 180:
            gather_mode = 1
    return (first, block, pa_layout, page_tokens, heads, logits_width, gather_mode)


def model_launcher(device, rows, first):
    """Only use the native path after normal compilation has verified the ABI."""
    constants = _ring_constants(first, 8, 2 if first else 0, 128 if first else 0, 32, 16384, rows)
    return _ARTIFACTS.get((device, _rows_extent(rows), constants))


def reference_sparse_logits(q, qs, weights, mapping, snapshot, *, raw_k=None, raw_scale=None, full_coverage=False):
    """Run FIRST with raw_k, or REUSE with no raw KV; return BF16 [Q, C*block].

    ``q`` is [Q, H, 64] packed MXFP4 (H in 4..32 step 4), ``qs`` [Q, H, 2, 2]
    E8M0 scales, ``weights`` [Q, H] BF16 and ``mapping`` [Q, C] uint16 (planner
    row stride = C); the logits width is C*block.  Raw KV can be page-major
    [P, page_kv*68] uint8 (dim-0 stride may carry 4-byte aligned padding,
    addressed in place) or the split / 8-token-record forms.  FIRST gathers the
    candidate KV into the snapshot; REUSE reads it.  Skip tail initialization only when the
    consumer exclusively reads positions below each row's compact length.
    """
    import torch

    if not isinstance(snapshot, ReferenceSparseKV):
        raise TypeError("snapshot must be allocated by allocate_reference_sparse_kv")
    device = q.device
    if q.ndim != 3:
        raise ValueError("q must be [Q, H, 64] packed MXFP4")
    rows, heads, q_bytes = q.shape
    block = snapshot.block
    ranges, records, physical = snapshot.aiv_ranges, snapshot.split_kv, snapshot.physical_starts
    if (
        device.type != "npu"
        or rows == 0
        or heads not in _HEADS_TIERS
        or q_bytes != _DIM // 2
        or qs.shape != (rows, heads, 2, 2)
        or weights.shape != (rows, heads)
    ):
        raise ValueError("expected MXFP4 Q [Q,H,64] with H in 4..32 step 4 and matching scales/weights on NPU")
    if mapping.ndim != 2 or block not in (8, 16):
        raise ValueError("invalid sparse metadata or compact storage shape")
    map_rows, capacity = mapping.shape
    logits_width = capacity * block
    heads_pad = (heads + 15) // 16 * 16
    wbank = (2 * heads + 15) // 16 * 16
    map_bank = (2 * capacity + 15) // 16 * 16
    # Check the UB budget using the kernel's aligned weight and mapping pitches.
    if logits_width > 0 and (2048 * heads_pad + 4 * wbank + 69888 + 4 * logits_width + 4 * map_bank > 253952):
        raise ValueError("logits width %d exceeds the ring kernel UB budget for heads=%d" % (logits_width, heads))
    range_shape = ranges.shape
    record_shape = records.shape
    if (
        mapping.dtype not in (torch.int16, torch.uint16)
        or mapping.device != device
        or not mapping.is_contiguous()
        or map_rows != rows
        or logits_width <= 0
        or logits_width >= 65536
        or len(range_shape) != 2
        or range_shape[1] != 2
        or not range_shape[0]
        or range_shape[0] % 2
        or len(record_shape) != 2
        or record_shape[1] != _RECORD_WORDS
        or not record_shape[0]
        or snapshot.words.numel() != physical.numel() * block * _WORDS_PER_TOKEN
    ):
        raise ValueError("invalid sparse metadata or compact storage shape")
    pairs = (
        (q, torch.uint8),
        (qs, torch.uint8),
        (physical, torch.int32),
        (ranges, torch.int32),
        (records, torch.int32),
        (weights, torch.bfloat16),
        (snapshot.words, torch.int32),
    )
    for t, dtype in pairs:
        if t.device != device or not t.is_contiguous() or t.dtype != dtype:
            raise ValueError("query, metadata and workspace must be contiguous typed tensors on the same NPU")
    first = raw_k is not None
    # Raw layouts: 0 split arrays, 1 eight-token records, 2 page-major, 3 page-major with 64-bit offsets.
    pa_layout, page_tokens = 0, 0
    page_stride_words = 0
    # REUSE never dereferences the raw pointers, but both phases share the same pointer ABI.
    raw = rs = ranges
    if first:
        raw_shape = raw_k.shape
        if raw_scale is not None:
            if raw_k.ndim != 4 or raw_k.shape[-2:] != (1, 64) or raw_scale.shape != (*raw_k.shape[:2], 1, 2, 2):
                raise ValueError("invalid split raw PA shape")
            page_tokens = raw_k.shape[1]
        elif raw_k.ndim == 3 and raw_k.shape[2] == 544:
            pa_layout, page_tokens = 1, raw_k.shape[1] * 8
        elif len(raw_shape) == 2 and raw_shape[1] % 68 == 0:
            pa_layout, page_tokens = 2, raw_shape[1] // 68
        else:
            raise ValueError("invalid packed raw PA shape")
        if page_tokens not in (64, 128):
            raise ValueError("raw PA must have 64 or 128 tokens per page")
        if pa_layout == 2:
            # Page-major layout may carry a padded page stride (kv_cache dim-0 non-contiguous).
            stride, inner = raw_k.stride()
            if inner != 1 or stride < raw_shape[1] or stride % 4:
                raise ValueError(
                    "page-major raw PA must have unit inner stride and a 4-byte aligned page stride >= page bytes"
                )
        for t in (raw_k,) if raw_scale is None else (raw_k, raw_scale):
            if t.dtype != torch.uint8 or t.device != device or t.data_ptr() % 4:
                raise ValueError("raw PA must be aligned uint8 on the query NPU")
            if pa_layout != 2 and not t.is_contiguous():
                raise ValueError("raw PA must be aligned contiguous uint8 on the query NPU")
        if pa_layout == 2:
            page_stride_words = stride // 4
            if stride != raw_shape[1]:
                span = (raw_shape[0] - 1) * stride + raw_shape[1]
                if raw_k.storage_offset() + span > raw_k.untyped_storage().nbytes():
                    raise ValueError("page-major raw PA storage does not cover the padded page stride")
                raw = torch.as_strided(raw_k, (span,), (1,), raw_k.storage_offset()).view(torch.int32)
            else:
                raw = raw_k.view(-1).view(torch.int32)
        else:
            raw = raw_k.view(-1).view(torch.int32)
        if pa_layout == 2 and raw.numel() >= 2**31:
            # The small-page paired gather uses int32 word offsets. Route
            # larger stores through the ring's int64 GM copy path.
            pa_layout = 3
        rs = raw if raw_scale is None else raw_scale.view(-1).view(torch.int32)
    elif raw_scale is not None:
        raise ValueError("REUSE does not accept raw scales")
    out = (
        weights.new_empty((rows, logits_width))
        if full_coverage
        else torch.full((rows, logits_width), float("-inf"), dtype=torch.bfloat16, device=device)
    )
    vectors = (weights, raw, rs, physical, ranges, records, mapping.view(torch.int16), snapshot.words, out)
    constants = _ring_constants(first, block, pa_layout, page_tokens, heads, logits_width, rows)
    extent = _rows_extent(rows)
    # All operand dtypes are fixed by the checks above and mapping is passed as int16.
    key = (device, extent, constants)

    with metadata_device(device):
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            qt = from_dlpack(
                q.new_empty((extent, *q.shape[1:])).view(-1, _DIM // 2),
                layout_tag=tla.arch.RowMajor,
                origin_shape=(extent * heads, _DIM),
                element_type=tla.Float4E2M1,
            )
            st = from_dlpack(
                qs.new_empty((extent, *qs.shape[1:])).view(-1, 4),
                layout_tag=tla.arch.RowMajor,
                element_type=tla.Float8E8M0,
            )
            args = (qt, st, *(from_dlpack(t.view(-1), layout_tag=tla.arch.VectorLayout) for t in vectors))
            artifact = tla.compile(_native_ring, *args, tla.Int32(0), *constants, options="--npu-arch 3510")
            artifact = bind_metadata_kernel(artifact, len(args) + 1, trailing_i32=True)
            if len(_ARTIFACTS) >= 16:
                _ARTIFACTS.pop(next(iter(_ARTIFACTS)))
            _ARTIFACTS[key] = artifact
        # The planner publishes two Vector intervals per Cube. Derive the launch grid from the plan itself.
        artifact(q, qs, *vectors, page_stride_words, block_num=range_shape[0] // 2, stream=metadata_stream(device))
    return out
