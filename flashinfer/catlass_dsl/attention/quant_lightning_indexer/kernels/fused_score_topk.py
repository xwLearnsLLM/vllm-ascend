# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, licensed under CANN Open Software License Agreement Version 2.0.

"""H32 MXFP8 fused score, on-chip radix selection and cross-core TopK merge."""

from __future__ import annotations

from catlass import tla

from .kv_prefetch import (
    _MX_UNIT_FLAG,
    DIM,
    MX_SCALES,
    PAGE,
    TILE_N,
    _load_mx_k_to_l0b,
    _prefetch_pair,
    _prefetch_scale_pair,
    _smax,
    _smin,
    _stagger_pair,
    _tile_pages,
)
from .score_grouped import (
    HEADS,
    K_PREFETCH_SLOTS,
    RAW_N,
    _send_mx_score_128_nobar,
    catlass_init_fixpipe_nz2nd_64h,
)
from .topk_radix import TOPK, _flat

FUSED_SEG_PAIRS_DISJOINT = 256
FUSED_SEG_PAIRS_DISJOINT_I32 = 1 << 22
FUSED_SEG_PAIRS_SHARED = 512


def fused_segment_capacity(q_slots: int, max_w: int = 4) -> int:
    if q_slots == 2:
        seg_pairs = FUSED_SEG_PAIRS_DISJOINT_I32 if max_w <= 3 else FUSED_SEG_PAIRS_DISJOINT
    else:
        seg_pairs = FUSED_SEG_PAIRS_SHARED
    return seg_pairs * 256


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

static __simd_callee__ __attribute__((always_inline)) void catlass_fused_store_key(
    __ubuf__ uint16_t *dst, vector_bfloat16_t scores, vector_bool mask) {
    vector_int16_t bits = reinterpret_cast<vector_int16_t&>(scores);
    vector_int16_t fill, sign_bit, flip, key;
    asc_shiftright_scalar(fill, bits, 15, mask);
    asc_duplicate_scalar(sign_bit, static_cast<int16_t>(-32768));
    asc_or(flip, fill, sign_bit, mask);
    asc_xor(key, bits, flip, mask);
    asc_storealign(dst, reinterpret_cast<vector_uint16_t&>(key), mask);
}

// Single noinline machine-code copy (~1 KiB) shared across all call sites!
extern "C" __aicore__ __attribute__((noinline)) void catlass_reduce_two_32h_split(
    uint64_t page0_addr, uint64_t page1_addr, uint64_t weight_addr,
    uint64_t dst0_addr, uint64_t dst1_addr) {
    constexpr int32_t page = 128;
    constexpr int32_t heads = 32;
    constexpr int32_t stride = 256;
    auto x0 = reinterpret_cast<__ubuf__ bfloat16_t *>(page0_addr);
    auto x1 = reinterpret_cast<__ubuf__ bfloat16_t *>(page1_addr);
    auto w_row0 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto w_row1 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr) + heads;
    auto d0_out = reinterpret_cast<__ubuf__ uint16_t *>(dst0_addr);
    auto d1_out = reinterpret_cast<__ubuf__ uint16_t *>(dst1_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t a0, a1, b0, b1, c0, c1, d0, d1;
    asc_duplicate_scalar(a0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(a1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(c0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(c1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(d0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(d1, static_cast<bfloat16_t>(0), mask);
    for (int32_t h = 0; h < heads; h += 2) {
        vector_bfloat16_t w00, w01, w10, w11, x;
        asc_loadalign_brc_postupdate(w00, w_row0, 1);
        asc_loadalign_brc_postupdate(w01, w_row0, 1);
        asc_loadalign_brc_postupdate(w10, w_row1, 1);
        asc_loadalign_brc_postupdate(w11, w_row1, 1);

        asc_loadalign(x, x0 + (h + 0) * stride); asc_mula(a0, x, w00, mask);
        asc_loadalign(x, x1 + (h + 0) * stride); asc_mula(b0, x, w00, mask);
        asc_loadalign(x, x0 + (h + 1) * stride); asc_mula(a1, x, w01, mask);
        asc_loadalign(x, x1 + (h + 1) * stride); asc_mula(b1, x, w01, mask);

        asc_loadalign(x, x0 + (heads + h + 0) * stride); asc_mula(c0, x, w10, mask);
        asc_loadalign(x, x1 + (heads + h + 0) * stride); asc_mula(d0, x, w10, mask);
        asc_loadalign(x, x0 + (heads + h + 1) * stride); asc_mula(c1, x, w11, mask);
        asc_loadalign(x, x1 + (heads + h + 1) * stride); asc_mula(d1, x, w11, mask);
    }
    asc_add(a0, a0, a1, mask);
    asc_add(b0, b0, b1, mask);
    asc_add(c0, c0, c1, mask);
    asc_add(d0, d0, d1, mask);
    catlass_fused_store_key(d0_out, a0, mask);
    catlass_fused_store_key(d0_out + page, b0, mask);
    catlass_fused_store_key(d1_out, c0, mask);
    catlass_fused_store_key(d1_out + page, d0, mask);
}
'''
)
def catlass_reduce_two_32h_split(
    page0: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    page1: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    dst0: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    dst1: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

static __simd_callee__ __attribute__((always_inline)) void catlass_fused_store_key_1r(
    __ubuf__ uint16_t *dst, vector_bfloat16_t scores, vector_bool mask) {
    vector_int16_t bits = reinterpret_cast<vector_int16_t&>(scores);
    vector_int16_t fill, sign_bit, flip, key;
    asc_shiftright_scalar(fill, bits, 15, mask);
    asc_duplicate_scalar(sign_bit, static_cast<int16_t>(-32768));
    asc_or(flip, fill, sign_bit, mask);
    asc_xor(key, bits, flip, mask);
    asc_storealign(dst, reinterpret_cast<vector_uint16_t&>(key), mask);
}

extern "C" __aicore__ __attribute__((noinline)) void catlass_reduce_one_32h_split(
    uint64_t page0_addr, uint64_t page1_addr, uint64_t weight_addr, uint64_t dst0_addr) {
    constexpr int32_t page = 128;
    constexpr int32_t heads = 32;
    constexpr int32_t stride = 256;
    auto x0 = reinterpret_cast<__ubuf__ bfloat16_t *>(page0_addr);
    auto x1 = reinterpret_cast<__ubuf__ bfloat16_t *>(page1_addr);
    auto w_row0 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto d0_out = reinterpret_cast<__ubuf__ uint16_t *>(dst0_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t a0, a1, b0, b1;
    asc_duplicate_scalar(a0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(a1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b1, static_cast<bfloat16_t>(0), mask);
    for (int32_t h = 0; h < heads; h += 2) {
        vector_bfloat16_t w00, w01, x;
        asc_loadalign_brc_postupdate(w00, w_row0, 1);
        asc_loadalign_brc_postupdate(w01, w_row0, 1);
        asc_loadalign(x, x0 + (h + 0) * stride); asc_mula(a0, x, w00, mask);
        asc_loadalign(x, x1 + (h + 0) * stride); asc_mula(b0, x, w00, mask);
        asc_loadalign(x, x0 + (h + 1) * stride); asc_mula(a1, x, w01, mask);
        asc_loadalign(x, x1 + (h + 1) * stride); asc_mula(b1, x, w01, mask);
    }
    asc_add(a0, a0, a1, mask);
    asc_add(b0, b0, b1, mask);
    catlass_fused_store_key_1r(d0_out, a0, mask);
    catlass_fused_store_key_1r(d0_out + page, b0, mask);
}
'''
)
def catlass_reduce_one_32h_split(
    page0: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    page1: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    dst0: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


# Epilogue variable-length pure-SIMD 2-pass exact radix cutoff + gather implementation (int32 global IDs)
# mode == 1: ids-only merge drain (writes 2048 ids to dst_id_addr, no key gather/copy-back)
# mode == 2: Stage-1 merge drain (writes 2048 keys to dst_k_addr AND 2048 ids to dst_id_addr)
# mode == 3: general rollover drain (writes keys/ids to dst_k/dst_id AND copies back into rk/ri[0..2047])
_RADIX_DRAIN_IMPL_CPP = r'''
static __simd_callee__ __attribute__((always_inline)) void catlass_cdf_u16_impl(
    __ubuf__ uint16_t *keys, int32_t length, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    int32_t full256 = length / 256;
    for (int32_t p = 0; p < full256; ++p) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + p * 512);
        if (low_byte) {
            vector_bool sel = asc_eq(hi, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, mask8);
            asc_cumulative_histogram_bin1(bins1, hi, mask8);
        }
    }
    int32_t rem = length - full256 * 256;
    if (rem > 0) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + full256 * 512);
        uint32_t urem = static_cast<uint32_t>(rem);
        vector_bool vm = asc_update_mask_b8(urem);
        if (low_byte) {
            vector_bool sel = asc_and(asc_eq(hi, target, mask8), vm, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, vm);
            asc_cumulative_histogram_bin1(bins1, hi, vm);
        }
    }
}

static __simd_callee__ __attribute__((always_inline)) vector_int16_t catlass_rank_bin_impl(
    vector_int16_t cdf0, vector_int16_t cdf1, vector_int16_t rank,
    vector_int16_t lane, vector_int16_t upper, vector_bool mask16) {
    vector_int16_t sentinel;
    asc_duplicate_scalar(sentinel, static_cast<int16_t>(32767), mask16);
    vector_int16_t lo = asc_select(lane, sentinel, asc_ge(cdf0, rank, mask16));
    vector_int16_t hi = asc_select(upper, sentinel, asc_ge(cdf1, rank, mask16));
    vector_int16_t m = asc_min(lo, hi, mask16);
    vector_int16_t rmin, brc;
    asc_reduce_min(rmin, m, mask16);
    asc_duplicate(brc, rmin, mask16);
    return brc;
}

static __aicore__ __attribute__((always_inline)) void catlass_radix_drain_impl(
    uint64_t rk_addr, uint64_t ri_addr, uint64_t pos_addr,
    uint64_t dst_k_addr, uint64_t dst_id_addr, int32_t length, int32_t mode, int32_t parity = -1) {
    auto rk = reinterpret_cast<__ubuf__ uint16_t *>(rk_addr);
    auto ri = reinterpret_cast<__ubuf__ int32_t *>(ri_addr);
    auto pos_i16 = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto kk = reinterpret_cast<__ubuf__ uint16_t *>(dst_k_addr);
    auto ki = reinterpret_cast<__ubuf__ int32_t *>(dst_id_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(length - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_cdf_u16_impl(rk, length, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_impl(hi0, hi1, rank, lane, upper, mask16);

    vector_int16_t prev_bin;
    asc_sub(prev_bin, high, one16, mask16);
    vector_int16_t p0v = asc_select(hi0, zero16, asc_eq(lane, prev_bin, mask16));
    vector_int16_t p1v = asc_select(hi1, zero16, asc_eq(upper, prev_bin, mask16));
    vector_int32_t s0_32, s1_32, s_tot32;
    asc_reduce_sum(s0_32, p0v, mask16);
    asc_reduce_sum(s1_32, p1v, mask16);
    asc_add(s_tot32, s0_32, s1_32, mask32);
    vector_int16_t s_tot16, prev_brc, low_rank;
    asc_int322int16(s_tot16, s_tot32, mask32, ASC_POSITION_EVEN);
    asc_duplicate(prev_brc, s_tot16, mask16);
    asc_sub(low_rank, rank, prev_brc, mask16);

    vector_int16_t high_sh8, target16;
    asc_shiftleft_scalar(high_sh8, high, 8, mask16);
    asc_or(target16, high, high_sh8, mask16);
    vector_uint8_t target8 = reinterpret_cast<vector_uint8_t&>(target16);

    catlass_cdf_u16_impl(rk, length, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    if (mode == 2 && length <= 5376) {
        asc_storealign(pos_u16 + 6400, cutoff, mask16);
    }

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    int32_t full128 = length / 128;
    int32_t rem128 = length - full128 * 128;
    uint32_t urem = static_cast<uint32_t>(rem128 > 0 ? rem128 : 1);
    vector_bool vm = asc_update_mask_b16(urem);

    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_gt(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    if (rem128 > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, rk + full128 * 128);
        asc_squeeze_and_storeunalign(pos_i16, st, state, off, asc_and(asc_gt(kt, cutoff, mask16), vm, mask16));
    }
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_eq(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    if (rem128 > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, rk + full128 * 128);
        asc_squeeze_and_storeunalign(pos_i16, st, state, off, asc_and(asc_eq(kt, cutoff, mask16), vm, mask16));
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    asc_mem_bar(VST_VLD);

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p;
        asc_loadalign(p, pos_u16 + i * 128);
        if (mode == 2 || mode == 3) {
            vector_uint16_t kv;
            asc_gather(kv, rk, p, mask16);
            asc_storealign(kk + i * 128, kv, mask16);
        }
        vector_int32_t id0, id1;
        vector_uint32_t pe, po, p0, p1;
        if (parity >= 16) {
            // B1: lanes are stored in logical (even, odd) pair order.
            // A position gives the shard, pair within the shard and byte.
            const bool small = parity < 24;
            const int32_t stride = small ? 1024 : 2048;
            vector_uint16_t low, tile, odd, high, m, v;
            asc_duplicate_scalar(m, static_cast<uint16_t>(255), mask16);
            asc_and(low,p,m,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(stride-256), mask16);
            asc_and(tile,p,m,mask16);
            asc_add(tile,tile,tile,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(stride), mask16);
            asc_and(odd,p,m,mask16);
            if (small) asc_shiftright_scalar(odd,odd,2,mask16);
            else asc_shiftright_scalar(odd,odd,3,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(-2*stride), mask16);
            asc_and(high,p,m,mask16);
            asc_or(v,low,tile,mask16);
            asc_or(v,v,odd,mask16);
            asc_or(v,v,high,mask16);
            asc_uint162uint32(pe,v,mask16,ASC_POSITION_EVEN);
            asc_uint162uint32(po,v,mask16,ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            int32_t start = (parity & 7) * stride * 8;
            asc_add_scalar(id0,reinterpret_cast<vector_int32_t&>(p0),start,mask32);
            asc_add_scalar(id1,reinterpret_cast<vector_int32_t&>(p1),start,mask32);
        } else if (parity >= 6) {
            // Four or eight lanes. Only the 128K four-lane case needs bit 16.
            vector_uint16_t packed;
            asc_gather(packed,reinterpret_cast<__ubuf__ uint16_t *>(ri),p,mask16);
            asc_uint162uint32(pe,packed,mask16,ASC_POSITION_EVEN);
            asc_uint162uint32(po,packed,mask16,ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            id0 = reinterpret_cast<vector_int32_t&>(p0);
            id1 = reinterpret_cast<vector_int32_t&>(p1);
            if (parity == 7) {
                vector_uint16_t edge, flag, z;
                asc_duplicate_scalar(edge,static_cast<uint16_t>(6144),mask16);
                asc_duplicate_scalar(z,static_cast<uint16_t>(0),mask16);
                asc_duplicate_scalar(flag,static_cast<uint16_t>(32768),mask16);
                flag = asc_select(flag,z,asc_ge(p,edge,mask16));
                asc_uint162uint32(pe,flag,mask16,ASC_POSITION_EVEN);
                asc_uint162uint32(po,flag,mask16,ASC_POSITION_ODD);
                asc_intlv(p0,p1,pe,po);
                vector_int32_t a = reinterpret_cast<vector_int32_t&>(p0);
                vector_int32_t b = reinterpret_cast<vector_int32_t&>(p1);
                asc_add(a,a,a,mask32);
                asc_add(b,b,b,mask32);
                asc_add(id0,id0,a,mask32);
                asc_add(id1,id1,b,mask32);
            }
        } else if (parity >= 0) {
            // Packed local IDs omit the alternating 256-token page-pair bit.
            vector_uint16_t packed, boundary, own, peer, bit;
            asc_gather(packed, reinterpret_cast<__ubuf__ uint16_t *>(ri), p, mask16);
            asc_duplicate_scalar(boundary, static_cast<uint16_t>(length >> 1), mask16);
            asc_duplicate_scalar(own, static_cast<uint16_t>(parity * 256), mask16);
            asc_duplicate_scalar(peer, static_cast<uint16_t>((1-parity) * 256), mask16);
            bit = asc_select(peer, own, asc_ge(p,boundary,mask16));
            vector_uint32_t be, bo, b0, b1;
            asc_uint162uint32(be, bit, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(bo, bit, mask16, ASC_POSITION_ODD);
            asc_intlv(b0,b1,be,bo);
            asc_uint162uint32(pe, packed, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(po, packed, mask16, ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            id0 = reinterpret_cast<vector_int32_t&>(p0);
            id1 = reinterpret_cast<vector_int32_t&>(p1);
            vector_int32_t hi, h0, h1;
            asc_duplicate_scalar(hi, 65280, mask32);
            asc_and(h0,id0,hi,mask32);
            asc_and(h1,id1,hi,mask32);
            asc_add(id0,id0,h0,mask32);
            asc_add(id1,id1,h1,mask32);
            asc_add(id0,id0,reinterpret_cast<vector_int32_t&>(b0),mask32);
            asc_add(id1,id1,reinterpret_cast<vector_int32_t&>(b1),mask32);
        } else {
            asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
            asc_intlv(p0, p1, pe, po);
            asc_gather(id0, ri, p0, mask32);
            asc_gather(id1, ri, p1, mask32);
        }
        asc_storealign(ki + i * 128, id0, mask32);
        asc_storealign(ki + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
    if (mode == 3) {
        for (int32_t i = 0; i < 16; ++i) {
            vector_uint16_t kv;
            asc_loadalign(kv, kk + i * 128);
            asc_storealign(rk + i * 128, kv, mask16);
            vector_int32_t id0, id1;
            asc_loadalign(id0, ki + i * 128);
            asc_loadalign(id1, ki + i * 128 + 64);
            asc_storealign(ri + i * 128, id0, mask32);
            asc_storealign(ri + i * 128 + 64, id1, mask32);
        }
        asc_mem_bar(VST_VLD);
    }
}
'''


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _RADIX_DRAIN_IMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_radix_drain_u16(
    uint64_t rk_addr, uint64_t ri_addr, uint64_t pos_addr,
    uint64_t dst_k_addr, uint64_t dst_id_addr, int32_t length, int32_t mode) {
    // Lengths are in H32 candidates. Keep the dynamic fallback for ragged groups.
    #define MERGE(N,M,P) catlass_radix_drain_impl(rk_addr,ri_addr,pos_addr,dst_k_addr,dst_id_addr,N,M,P)
    if (mode >= 24) MERGE(16384,2,mode);
    else if (mode >= 16) MERGE(8192,2,mode);
    else if (mode == 12) MERGE(4096,2,-1);
    else if (mode >= 10) { if (length == 4096) MERGE(4096,2,mode-10); else MERGE(5376,2,mode-10); }
    else if (mode == 8) MERGE(24576,1,mode);
    else if (mode >= 6) MERGE(12288,1,mode);
    else if (mode >= 4) { if (length == 4096) MERGE(4096,1,mode-4); else MERGE(5376,1,mode-4); }
    else if (mode == 2) {
        if (length == 20480) MERGE(20480,2,-1);
        else if (length == 18432) MERGE(18432,2,-1);
        else if (length == 16384) MERGE(16384,2,-1);
        else if (length == 14336) MERGE(14336,2,-1);
        else if (length == 12288) MERGE(12288,2,-1);
        else if (length == 10240) MERGE(10240,2,-1);
        else if (length == 8192) MERGE(8192,2,-1);
        else if (length == 6144) MERGE(6144,2,-1);
        else if (length == 4096) MERGE(4096,2,-1);
        else MERGE(length,2,-1);
    }
    else if (length == 4096) MERGE(4096,1,-1);
    else if (length == 6144) MERGE(6144,1,-1);
    else if (length == 8192) MERGE(8192,1,-1);
    else if (length == 10240) MERGE(10240,1,-1);
    else if (length == 12288) MERGE(12288,1,-1);
    else if (length == 14336) MERGE(14336,1,-1);
    else if (length == 16384) MERGE(16384,1,-1);
    else if (length == 18432) MERGE(18432,1,-1);
    else if (length == 20480) MERGE(20480,1,-1);
    else MERGE(length,mode,-1);
    #undef MERGE
}
'''
)
def catlass_radix_drain_u16(
    rk: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst_k: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    dst_id: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
    mode: tla.Int32,
) -> None: ...


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_fused_short_row(
    uint64_t kept_i_addr, int32_t visible) {
    auto dst = reinterpret_cast<__ubuf__ int32_t *>(kept_i_addr);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t vis_v, neg1, idx;
    asc_duplicate_scalar(vis_v, visible, mask32);
    asc_duplicate_scalar(neg1, static_cast<int32_t>(-1), mask32);
    asc_arange(idx, static_cast<int32_t>(0));
    for (int32_t i = 0; i < 32; ++i) {
        vector_bool m = asc_lt(idx, vis_v, mask32);
        vector_int32_t out_v = asc_select(idx, neg1, m);
        asc_storealign(dst + i * 64, out_v, mask32);
        asc_add_scalar(idx, idx, static_cast<int32_t>(64), mask32);
    }
    asc_mem_bar(VST_VLD);
}
'''
)
def catlass_fused_short_row(
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    visible: tla.Int32,
) -> None: ...


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_add_offset_i32_2048(
    uint64_t ids_addr, int32_t offset) {
    auto p = reinterpret_cast<__ubuf__ int32_t *>(ids_addr);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i = 0; i < 32; ++i) {
        vector_int32_t v;
        asc_loadalign(v, p + i * 64);
        asc_add_scalar(v, v, offset, mask32);
        asc_storealign(p + i * 64, v, mask32);
    }
    asc_mem_bar(VST_VLD);
}
'''
)
def catlass_add_offset_i32_2048(
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    offset: tla.Int32,
) -> None: ...


# ---------------------------------------------------------------------------
# TLA JIT Helpers for Score Step & Staggered Quad Ingest
# ---------------------------------------------------------------------------


@tla.jit
def _step_pair_splitk(
    idx,
    pair_begin,
    pair_count,
    pair_end,
    need_sf_free,
    batch,
    pages,
    physical_pages,
    single_q_block,
    group_query,
    group_rows,
    end,
    kv,
    k,
    sk,
    table,
    l1_k,
    l1_sk,
    l0_q,
    l0_k,
    l0_c,
    l0c_ptrs,
    raw,
    scale_ub,
    ws_ub,
    batch_k_pool,
    buf_off,
    m_l1k,
    m_l0k,
    m_w,
    m_sf,
    ready,
    free,
    sf_ready,
    sf_free,
    SLOT: tla.Constexpr[int],
    HALF_IDX: tla.Constexpr[int],
    K_BANK: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool],
    Q_SLOTS: tla.Constexpr[int] = 0,
    WIDTH1: tla.Constexpr[int] = 0,
):
    """Execute one K page-pair for single-slot alternating-AIV (Q_SLOTS=1) or disjoint-AIV dual-slot (Q_SLOTS=2)."""
    Q_SLOTS_EFF = 1 if Q_SLOTS == 0 else Q_SLOTS
    DISJOINT_AIV = Q_SLOTS_EFF == 2
    SLOT_WS = (WIDTH, WIDTH1) if WIDTH1 > 0 else (WIDTH, WIDTH)[:Q_SLOTS_EFF]
    SLOT_OFFS = (0, WIDTH) if WIDTH1 > 0 else (0, WIDTH)[:Q_SLOTS_EFF]
    REUSE_Q = (WIDTH + WIDTH1) if WIDTH1 > 0 else Q_SLOTS_EFF * WIDTH
    SLOT_STRIDE = Q_SLOTS_EFF if Q_SLOTS_EFF % 2 == 1 else Q_SLOTS_EFF + 1
    cur_pair = pair_begin + idx
    refill_k_idx = idx + K_PREFETCH_SLOTS
    refill_sf_idx = idx + K_PREFETCH_SLOTS
    SF_AIV = SLOT % 2
    min_row_vis = kv if FULL_PREFIX else kv - (end - group_query - 1)
    full_vis_pair = group_rows == REUSE_Q and cur_pair * TILE_N + TILE_N <= min_row_vis

    with tla.cube():
        cv0, cv1, _, _ = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if cv0 or cv1:
            tla.cross_core_wait_flag(sf_ready, tla.pipes.MTE1, aiv_id=SF_AIV)
            _load_mx_k_to_l0b(
                l1_k[SLOT],
                l1_sk[SLOT],
                l0_k[K_BANK],
                m_l1k[SLOT],
                m_l0k[K_BANK],
            )
            if refill_sf_idx < pair_count or need_sf_free != 0:
                tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=SF_AIV)
        elif need_sf_free != 0 and refill_sf_idx >= pair_count:
            tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=SF_AIV)
        if refill_k_idx < pair_count:
            _prefetch_pair(
                l1_k[SLOT],
                m_l1k[SLOT],
                k,
                table,
                batch,
                pair_begin + refill_k_idx,
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                PAGE_STRIDE,
            )
        if cv0 or cv1:
            m_l0k[K_BANK].lock(pipe=tla.pipes.CUBE)
            if full_vis_pair:
                for qslot in (0, 1)[:Q_SLOTS_EFF]:
                    SW = SLOT_WS[qslot]
                    TILE_MOD = (SLOT * SLOT_STRIDE + qslot) % 4
                    C_BANK = qslot if DISJOINT_AIV else (TILE_MOD % 2)
                    RB = (SLOT % 2) if DISJOINT_AIV else (TILE_MOD // 2)
                    tla.mmad_mx(
                        l0_c[qslot][C_BANK],
                        l0_q[qslot],
                        l0_k[K_BANK],
                        init_c=True,
                        unit_flag=_MX_UNIT_FLAG,
                    )
                    tla.cross_core_wait_flag(free[RB], tla.pipes.FIX, aiv_id=C_BANK)
                    _send_mx_score_128_nobar(l0c_ptrs[C_BANK], raw[RB], ready[RB], C_BANK, SW)
            else:
                for qslot in (0, 1)[:Q_SLOTS_EFF]:
                    SW = SLOT_WS[qslot]
                    c_query = group_query + SLOT_OFFS[qslot]
                    c_qr = _smin(tla.Int32(SW), end - c_query)
                    c_vis = kv if FULL_PREFIX else kv - (end - c_query - c_qr)
                    if c_qr > 0 and cur_pair * TILE_N < c_vis:
                        TILE_MOD = (SLOT * SLOT_STRIDE + qslot) % 4
                        C_BANK = qslot if DISJOINT_AIV else (TILE_MOD % 2)
                        RB = (SLOT % 2) if DISJOINT_AIV else (TILE_MOD // 2)
                        tla.mmad_mx(
                            l0_c[qslot][C_BANK],
                            l0_q[qslot],
                            l0_k[K_BANK],
                            init_c=True,
                            unit_flag=_MX_UNIT_FLAG,
                        )
                        tla.cross_core_wait_flag(free[RB], tla.pipes.FIX, aiv_id=C_BANK)
                        _send_mx_score_128_nobar(l0c_ptrs[C_BANK], raw[RB], ready[RB], C_BANK, SW)
            m_l0k[K_BANK].unlock(pipe=tla.pipes.CUBE)

    with tla.vector():
        aiv = tla.arch.sub_block_idx()
        rv0, rv1, rt0, rt1 = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if refill_sf_idx < pair_count and aiv == SF_AIV:
            refill_pair = pair_begin + refill_sf_idx
            if rv0 or rv1:
                tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=SF_AIV)
            _prefetch_scale_pair(
                scale_ub,
                l1_sk[SLOT],
                m_sf,
                sk,
                table,
                batch,
                refill_pair,
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                sf_ready,
                SF_AIV,
                SCALE_STRIDE,
            )

        if rv0 or rv1:
            reverse = rv0 and rv1 and rt0 > rt1
            first = tla.Int32(PAGE) if reverse else tla.Int32(0)
            second = PAGE - first
            h_off = buf_off + tla.Int64(SLOT * TILE_N if DISJOINT_AIV else HALF_IDX * TILE_N)
            # Unified single-copy qslot loop (halves Vector code size!)
            for qslot in (0, 1)[:Q_SLOTS_EFF]:
                SW = SLOT_WS[qslot]
                TILE_MOD = (SLOT * SLOT_STRIDE + qslot) % 4
                AIV = qslot if DISJOINT_AIV else (TILE_MOD % 2)
                RB = (SLOT % 2) if DISJOINT_AIV else (TILE_MOD // 2)
                if aiv == AIV:
                    v_live = full_vis_pair
                    if not v_live:
                        v_query = group_query + SLOT_OFFS[qslot]
                        v_qr = _smin(tla.Int32(SW), end - v_query)
                        v_vis = kv if FULL_PREFIX else kv - (end - v_query - v_qr)
                        v_live = v_qr > 0 and cur_pair * TILE_N < v_vis
                    if v_live:
                        r0_off = h_off if DISJOINT_AIV else (h_off + tla.Int64((qslot * 2) * 1024))
                        tla.cross_core_wait_flag(ready[RB], tla.pipes.VECTOR, aiv_id=AIV)
                        m_w.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            if tla.const_expr(SW == 1):
                                catlass_reduce_one_32h_split(
                                    raw[RB] + first.to(tla.Int64),
                                    raw[RB] + second.to(tla.Int64),
                                    ws_ub[qslot],
                                    batch_k_pool + r0_off,
                                )
                            else:
                                catlass_reduce_two_32h_split(
                                    raw[RB] + first.to(tla.Int64),
                                    raw[RB] + second.to(tla.Int64),
                                    ws_ub[qslot],
                                    batch_k_pool + r0_off,
                                    batch_k_pool + r0_off + tla.Int64(1024),
                                )
                                if tla.const_expr(SW == 3):
                                    catlass_reduce_one_32h_split(
                                        raw[RB] + 16384 + first.to(tla.Int64),
                                        raw[RB] + 16384 + second.to(tla.Int64),
                                        ws_ub[qslot] + 64,
                                        batch_k_pool + r0_off + tla.Int64(2048),
                                    )
                                elif tla.const_expr(SW == 4):
                                    catlass_reduce_two_32h_split(
                                        raw[RB] + 16384 + first.to(tla.Int64),
                                        raw[RB] + 16384 + second.to(tla.Int64),
                                        ws_ub[qslot] + 64,
                                        batch_k_pool + r0_off + tla.Int64(2048),
                                        batch_k_pool + r0_off + tla.Int64(2048) + tla.Int64(1024),
                                    )
                        m_w.unlock(pipe=tla.pipes.VECTOR)
                        tla.cross_core_set_flag(free[RB], tla.pipes.VECTOR, aiv_id=AIV)


_DRAIN_5376_IMPL_CPP = r'''
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_cdf_const_impl(
    __ubuf__ uint16_t *keys, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    for (int32_t p = 0; p < BLOCKS256; ++p) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + p * 512);
        if (low_byte) {
            vector_bool sel = asc_eq(hi, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, mask8);
            asc_cumulative_histogram_bin1(bins1, hi, mask8);
        }
    }
}

static __simd_callee__ __attribute__((always_inline)) vector_int16_t catlass_rank_bin_const_impl(
    vector_int16_t cdf0, vector_int16_t cdf1, vector_int16_t rank,
    vector_int16_t lane, vector_int16_t upper, vector_bool mask16) {
    vector_int16_t sentinel;
    asc_duplicate_scalar(sentinel, static_cast<int16_t>(32767), mask16);
    vector_int16_t lo = asc_select(lane, sentinel, asc_ge(cdf0, rank, mask16));
    vector_int16_t hi = asc_select(upper, sentinel, asc_ge(cdf1, rank, mask16));
    vector_int16_t m = asc_min(lo, hi, mask16);
    vector_int16_t rmin, brc;
    asc_reduce_min(rmin, m, mask16);
    asc_duplicate(brc, rmin, mask16);
    return brc;
}

// Compact zero-pad of rk[occ .. n_elem - 1] (handles arbitrary occ <= n_elem, 128-aligned n_elem)
static __simd_callee__ __attribute__((always_inline)) void catlass_zero_pad_range_impl(
    __ubuf__ uint16_t *rk, int32_t occ, int32_t n_elem) {
    if (occ >= n_elem) return;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t z16;
    asc_duplicate_scalar(z16, static_cast<uint16_t>(0), mask16);
    int32_t rem = occ & 127;
    if (rem != 0) {
        int32_t base128 = occ - rem;
        uint32_t urem = static_cast<uint32_t>(rem);
        vector_bool vm = asc_update_mask_b16(urem);
        vector_uint16_t kv;
        asc_loadalign(kv, rk + base128);
        kv = asc_select(kv, z16, vm);
        asc_storealign(rk + base128, kv, mask16);
        occ = base128 + 128;
    }
    for (int32_t p = occ; p < n_elem; p += 128) {
        asc_storealign(rk + p, z16, mask16);
    }
    asc_mem_bar(VST_VLD);
}

// Zero-pads rk[occ..N_ELEM-1], runs 2-pass CDF, stores exact 2048th cutoff to piv!
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_phaseA_const_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *piv, int32_t occ) {
    constexpr int32_t N_ELEM = BLOCKS256 * 256;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    catlass_zero_pad_range_impl(rk, occ, N_ELEM);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(N_ELEM - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_cdf_const_impl<BLOCKS256>(rk, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_const_impl(hi0, hi1, rank, lane, upper, mask16);

    vector_int16_t prev_bin;
    asc_sub(prev_bin, high, one16, mask16);
    vector_int16_t p0v = asc_select(hi0, zero16, asc_eq(lane, prev_bin, mask16));
    vector_int16_t p1v = asc_select(hi1, zero16, asc_eq(upper, prev_bin, mask16));
    vector_int32_t s0_32, s1_32, s_tot32;
    asc_reduce_sum(s0_32, p0v, mask16);
    asc_reduce_sum(s1_32, p1v, mask16);
    asc_add(s_tot32, s0_32, s1_32, mask32);
    vector_int16_t s_tot16, prev_brc, low_rank;
    asc_int322int16(s_tot16, s_tot32, mask32, ASC_POSITION_EVEN);
    asc_duplicate(prev_brc, s_tot16, mask16);
    asc_sub(low_rank, rank, prev_brc, mask16);

    vector_int16_t high_sh8, target16;
    asc_shiftleft_scalar(high_sh8, high, 8, mask16);
    asc_or(target16, high, high_sh8, mask16);
    vector_uint8_t target8 = reinterpret_cast<vector_uint8_t&>(target16);

    catlass_cdf_const_impl<BLOCKS256>(rk, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_const_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    asc_storealign(piv, cutoff, mask16);
    asc_mem_bar(VST_VLD);
}

// Returns new_occ in {2048, 2176} (all elements >= cutoff kept when ge_cnt <= 2176; rare tie fallback picks exact 2048).
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_phaseB_ge_const_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32) {
    constexpr int32_t BLOCKS128 = BLOCKS256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2176;
    auto scratch_id2k = pos_u16 + 4352;
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_ge(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    sprsti(SPR_AR, ar_u32, 0);
    asc_mem_bar(VST_LD);
    int32_t ge_cnt = static_cast<int32_t>(ar_u32[0] >> 1);
    int32_t out_cnt = ge_cnt;
    if (ge_cnt > 2176) {
        asc_squeeze_and_storeunalign_init();
        vector_store_unalign st2;
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_gt(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_eq(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_squeeze_and_storeunalign_finalize(pos_i16, st2);
        out_cnt = 2048;
    }
    asc_mem_bar(VST_VLD);

    int32_t full128 = out_cnt >> 7;
    int32_t tail128 = out_cnt & 127;
    int32_t n_vec = full128 + (tail128 > 0 ? 1 : 0);
    vector_uint16_t z16;
    asc_duplicate_scalar(z16, static_cast<uint16_t>(0), mask16);
    if (full128 > 0) {
        for (int32_t i = 0; i < full128; ++i) {
            vector_uint16_t p, kv, iv;
            asc_loadalign(p, pos_u16 + i * 128);
            asc_gather(kv, rk, p, mask16);
            asc_gather(iv, ri16, p, mask16);
            asc_storealign(scratch_2k + i * 128, kv, mask16);
            asc_storealign(scratch_id2k + i * 128, iv, mask16);
        }
    }
    if (tail128 > 0) {
        uint32_t urem = static_cast<uint32_t>(tail128);
        vector_bool m_rem = asc_update_mask_b16(urem);
        vector_uint16_t p, kv, iv;
        asc_loadalign(p, pos_u16 + full128 * 128);
        p = asc_select(p, z16, m_rem);
        asc_gather(kv, rk, p, m_rem);
        asc_gather(iv, ri16, p, m_rem);
        kv = asc_select(kv, z16, m_rem);
        asc_storealign(scratch_2k + full128 * 128, kv, mask16);
        asc_storealign(scratch_id2k + full128 * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < n_vec; ++i) {
        vector_uint16_t kv, iv;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(iv, scratch_id2k + i * 128);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri16 + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    return (out_cnt + 15) & ~15;
}

template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_fast_ge_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32, int32_t occ) {
    catlass_drain_phaseA_const_impl<BLOCKS256>(rk, piv, occ);
    return catlass_drain_phaseB_ge_const_impl<BLOCKS256>(rk, ri16, piv, pos_i16, ar_u32);
}

static __simd_callee__ __attribute__((always_inline)) void catlass_cdf_var_impl(
    __ubuf__ uint16_t *keys, int32_t blocks256, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    for (int32_t p = 0; p < blocks256; ++p) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + p * 512);
        if (low_byte) {
            vector_bool sel = asc_eq(hi, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, mask8);
            asc_cumulative_histogram_bin1(bins1, hi, mask8);
        }
    }
}

// Exact-2048 drain for final_mode 0/1/2: scans only ceil(occ / 256) blocks instead of full ROW_BUF.
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_const_u16_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, int32_t occ) {
    int32_t blocks256 = (occ + 255) >> 8;
    if (blocks256 > BLOCKS256) blocks256 = BLOCKS256;
    int32_t n_elem = blocks256 * 256;
    int32_t blocks128 = blocks256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2048;
    auto scratch_id2k = pos_u16 + 4096;
    catlass_zero_pad_range_impl(rk, occ, n_elem);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(n_elem - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_cdf_var_impl(rk, blocks256, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_const_impl(hi0, hi1, rank, lane, upper, mask16);

    vector_int16_t prev_bin;
    asc_sub(prev_bin, high, one16, mask16);
    vector_int16_t p0v = asc_select(hi0, zero16, asc_eq(lane, prev_bin, mask16));
    vector_int16_t p1v = asc_select(hi1, zero16, asc_eq(upper, prev_bin, mask16));
    vector_int32_t s0_32, s1_32, s_tot32;
    asc_reduce_sum(s0_32, p0v, mask16);
    asc_reduce_sum(s1_32, p1v, mask16);
    asc_add(s_tot32, s0_32, s1_32, mask32);
    vector_int16_t s_tot16, prev_brc, low_rank;
    asc_int322int16(s_tot16, s_tot32, mask32, ASC_POSITION_EVEN);
    asc_duplicate(prev_brc, s_tot16, mask16);
    asc_sub(low_rank, rank, prev_brc, mask16);

    vector_int16_t high_sh8, target16;
    asc_shiftleft_scalar(high_sh8, high, 8, mask16);
    asc_or(target16, high, high_sh8, mask16);
    vector_uint8_t target8 = reinterpret_cast<vector_uint8_t&>(target16);

    catlass_cdf_var_impl(rk, blocks256, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_const_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    asc_storealign(piv, cutoff, mask16);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < blocks128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_gt(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < blocks128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_eq(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    asc_mem_bar(VST_VLD);

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p, kv, iv;
        asc_loadalign(p, pos_u16 + i * 128);
        asc_gather(kv, rk, p, mask16);
        asc_gather(iv, ri16, p, mask16);
        asc_storealign(scratch_2k + i * 128, kv, mask16);
        asc_storealign(scratch_id2k + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t kv, iv;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(iv, scratch_id2k + i * 128);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri16 + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
}

template <int BLOCKS>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_buf_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, int32_t occ) {
    catlass_drain_const_u16_impl<BLOCKS>(rk, ri16, piv, pos_i16, occ);
}

// One-time in-place expansion of 2048 uint16 local IDs -> 2048 int32 global IDs inside 12 KiB row_id_pool slot!
static __simd_callee__ __attribute__((always_inline)) void catlass_expand_u16_to_i32_inplace(
    __ubuf__ uint16_t *ri16, int32_t base_tok_w, int32_t slot_off, int32_t wide_id) {
    asc_mem_bar(VST_VLD);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    auto ri32 = reinterpret_cast<__ubuf__ int32_t *>(ri16);
    if (wide_id == 0) {
        for (int32_t i = 15; i >= 0; --i) {
            vector_uint16_t u16;
            asc_loadalign(u16, ri16 + i * 128);
            vector_uint32_t ue, uo, u0, u1;
            asc_uint162uint32(ue, u16, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(uo, u16, mask16, ASC_POSITION_ODD);
            asc_intlv(u0, u1, ue, uo);
            vector_int32_t id0 = reinterpret_cast<vector_int32_t&>(u0);
            vector_int32_t id1 = reinterpret_cast<vector_int32_t&>(u1);
            asc_add_scalar(id0, id0, base_tok_w, mask32);
            asc_add_scalar(id1, id1, base_tok_w, mask32);
            asc_storealign(ri32 + i * 128, id0, mask32);
            asc_storealign(ri32 + i * 128 + 64, id1, mask32);
        }
    } else {
        int32_t base_s = base_tok_w + slot_off * 256;
        vector_int32_t hi_mask32;
        asc_duplicate_scalar(hi_mask32, static_cast<int32_t>(0xFF00), mask32);
        for (int32_t i = 15; i >= 0; --i) {
            vector_uint16_t u16;
            asc_loadalign(u16, ri16 + i * 128);
            vector_uint32_t ue, uo, u0, u1;
            asc_uint162uint32(ue, u16, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(uo, u16, mask16, ASC_POSITION_ODD);
            asc_intlv(u0, u1, ue, uo);
            vector_int32_t id0 = reinterpret_cast<vector_int32_t&>(u0);
            vector_int32_t id1 = reinterpret_cast<vector_int32_t&>(u1);
            vector_int32_t h0, h1;
            asc_and(h0, id0, hi_mask32, mask32);
            asc_and(h1, id1, hi_mask32, mask32);
            asc_add(id0, id0, h0, mask32);
            asc_add(id1, id1, h1, mask32);
            asc_add_scalar(id0, id0, base_s, mask32);
            asc_add_scalar(id1, id1, base_s, mask32);
            asc_storealign(ri32 + i * 128, id0, mask32);
            asc_storealign(ri32 + i * 128 + 64, id1, mask32);
        }
    }
    asc_mem_bar(VST_VLD);
}

// int32-ID streaming drain (for DISJOINT_AIV MAX_W<=3 zero-rollover infinite KV streaming).
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_phaseB_ge_i32_impl(
    __ubuf__ uint16_t *rk, __ubuf__ int32_t *ri32, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32) {
    constexpr int32_t BLOCKS128 = BLOCKS256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2176;
    auto scratch_id2k = reinterpret_cast<__ubuf__ int32_t *>(pos_u16 + 4352);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_ge(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    sprsti(SPR_AR, ar_u32, 0);
    asc_mem_bar(VST_LD);
    int32_t ge_cnt = static_cast<int32_t>(ar_u32[0] >> 1);
    int32_t out_cnt = ge_cnt;
    if (ge_cnt > 2176) {
        asc_squeeze_and_storeunalign_init();
        vector_store_unalign st2;
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_gt(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_eq(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_squeeze_and_storeunalign_finalize(pos_i16, st2);
        out_cnt = 2048;
    }
    asc_mem_bar(VST_VLD);

    int32_t full128 = out_cnt >> 7;
    int32_t tail128 = out_cnt & 127;
    int32_t n_vec = full128 + (tail128 > 0 ? 1 : 0);
    vector_uint16_t z16;
    asc_duplicate_scalar(z16, static_cast<uint16_t>(0), mask16);
    for (int32_t i = 0; i < full128; ++i) {
        vector_uint16_t p, kv;
        vector_uint32_t pe, po, p0, p1;
        vector_int32_t id0, id1;
        asc_loadalign(p, pos_u16 + i * 128);
        asc_gather(kv, rk, p, mask16);
        asc_storealign(scratch_2k + i * 128, kv, mask16);
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        asc_gather(id0, ri32, p0, mask32);
        asc_gather(id1, ri32, p1, mask32);
        asc_storealign(scratch_id2k + i * 128, id0, mask32);
        asc_storealign(scratch_id2k + i * 128 + 64, id1, mask32);
    }
    if (tail128 > 0) {
        uint32_t urem = static_cast<uint32_t>(tail128);
        vector_bool m_rem = asc_update_mask_b16(urem);
        vector_uint16_t p, kv;
        vector_uint32_t pe, po, p0, p1;
        vector_int32_t id0, id1;
        asc_loadalign(p, pos_u16 + full128 * 128);
        p = asc_select(p, z16, m_rem);
        asc_gather(kv, rk, p, m_rem);
        kv = asc_select(kv, z16, m_rem);
        asc_storealign(scratch_2k + full128 * 128, kv, mask16);
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        asc_gather(id0, ri32, p0, mask32);
        asc_gather(id1, ri32, p1, mask32);
        asc_storealign(scratch_id2k + full128 * 128, id0, mask32);
        asc_storealign(scratch_id2k + full128 * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < n_vec; ++i) {
        vector_uint16_t kv;
        vector_int32_t id0, id1;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(id0, scratch_id2k + i * 128);
        asc_loadalign(id1, scratch_id2k + i * 128 + 64);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri32 + i * 128, id0, mask32);
        asc_storealign(ri32 + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
    return (out_cnt + 15) & ~15;
}

template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_fast_ge_i32_impl(
    __ubuf__ uint16_t *rk, __ubuf__ int32_t *ri32, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32, int32_t occ) {
    catlass_drain_phaseA_const_impl<BLOCKS256>(rk, piv, occ);
    return catlass_drain_phaseB_ge_i32_impl<BLOCKS256>(rk, ri32, piv, pos_i16, ar_u32);
}

template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_const_i32_impl(
    __ubuf__ uint16_t *rk, __ubuf__ int32_t *ri32, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, int32_t occ) {
    constexpr int32_t BLOCKS128 = BLOCKS256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2176;
    auto scratch_id2k = reinterpret_cast<__ubuf__ int32_t *>(pos_u16 + 4352);
    catlass_drain_phaseA_const_impl<BLOCKS256>(rk, piv, occ);

    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_gt(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_eq(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    asc_mem_bar(VST_VLD);

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p, kv;
        vector_uint32_t pe, po, p0, p1;
        vector_int32_t id0, id1;
        asc_loadalign(p, pos_u16 + i * 128);
        asc_gather(kv, rk, p, mask16);
        asc_storealign(scratch_2k + i * 128, kv, mask16);
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        asc_gather(id0, ri32, p0, mask32);
        asc_gather(id1, ri32, p1, mask32);
        asc_storealign(scratch_id2k + i * 128, id0, mask32);
        asc_storealign(scratch_id2k + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t kv;
        vector_int32_t id0, id1;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(id0, scratch_id2k + i * 128);
        asc_loadalign(id1, scratch_id2k + i * 128 + 64);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri32 + i * 128, id0, mask32);
        asc_storealign(ri32 + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
'''


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((noinline)) void catlass_state_v_init(uint64_t state_v_addr, int32_t keep_pr) {
    auto s = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    if (keep_pr == 0) {
        for (int32_t i = 0; i < 32; ++i) s[i] = 0;
    } else {
        for (int32_t i = 0; i < 8; ++i) s[i] = 0;
        for (int32_t i = 16; i < 32; ++i) s[i] = 0;
    }
}
'''
)
def catlass_state_v_init(state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub], keep_pr: tla.Int32) -> None: ...


@tla.extern(
    source=r'''
#include "c_api/asc_simd.h"
#include <cstdint>
using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_update_piv_from_pos(
    uint64_t pos_addr, uint64_t piv_addr, uint64_t out16_addr) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr) + 6400;
    auto dst = reinterpret_cast<__ubuf__ uint16_t *>(piv_addr);
    auto out16 = reinterpret_cast<__ubuf__ uint16_t *>(out16_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    asc_mem_bar(VST_VLD);
    vector_uint16_t cur, old_p, best;
    asc_loadalign(cur, src);
    asc_loadalign(old_p, dst);
    asc_max(best, cur, old_p, mask16);
    asc_storealign(dst, best, mask16);
    asc_storealign(out16, best, mask16);
    asc_mem_bar(VST_VLD);
}
'''
)
def catlass_update_piv_from_pos(
    pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    piv: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    out16: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


_INGEST_OCT_TMPL_CPP = (
    '#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r'''
template <int BLOCKS>
static __aicore__ __attribute__((always_inline)) void catlass_ingest_oct_rows_impl(
    uint64_t batch_base_addr, uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t p0_o,
    int32_t id_pair_base, int32_t wide_id, int32_t width, int32_t rvis_0, int32_t rvis_step, int32_t pair_limit, int32_t early_limit) {
    constexpr int32_t ROW_BUF = BLOCKS * 256;
    constexpr int32_t DRAIN_TRIG = ROW_BUF - 1024;
    asc_mem_bar(VST_VLD);
    auto batch_base = reinterpret_cast<__ubuf__ uint16_t *>(batch_base_addr);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri_base = reinterpret_cast<__ubuf__ uint16_t *>(ri_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto fpos = reinterpret_cast<__ubuf__ uint16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);

    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
    vector_int16_t hi_mask16;
    asc_duplicate_scalar(hi_mask16, static_cast<int16_t>(-256), mask16);
    int32_t base_tok_w = id_pair_base * 256;
    int16_t step_h = (wide_id == 0) ? static_cast<int16_t>(384) : static_cast<int16_t>(128);

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;


        int32_t slot_off = (width == 2 && ((r >> 1) & 1) == 1) ? 1 - aiv : aiv;
        int32_t tok0 = (p0_o + slot_off) * 256;
        int32_t tok0_rel = tok0 - base_tok_w;
        int32_t base_w = ((p0_o + slot_off - id_pair_base) >> 1) << 8;
        int16_t idx_start16 = static_cast<int16_t>((wide_id == 0) ? tok0_rel : base_w);
        auto src = batch_base + r * 1024;
        auto rk = rk_base + r * ROW_BUF;
        auto ri = ri_base + r * ROW_BUF;
        auto piv = piv_base + r * 128;

        // Exact SIMD causal clip on the final boundary octet (eliminates decode straggler!)
        if (rvis > pair_limit) rvis = pair_limit;
        // Tail octet: only scan live alternating pairs. At most the last
        // pair needs a causal mask, including an odd final physical page.
        if (tok0 >= rvis) continue;
        int32_t live = 4;
        if (tok0 + 1792 > rvis) {
            live = (rvis - tok0 + 511) >> 9;
            int32_t rem = rvis - tok0 - (live - 1) * 512;
            for (int s = 0; s < 2; ++s) {
                auto dst = src + (live - 1) * 256 + s * 128;
                if (rem <= s * 128) {
                    asc_storealign(dst, zero16, mask16);
                } else if (rem < (s+1)*128) {
                    uint32_t valid = rem - s*128;
                    vector_uint16_t v;
                    asc_loadalign(v, dst);
                    v = asc_select(v, zero16, asc_update_mask_b16(valid));
                    asc_storealign(dst, v, mask16);
                }
            }
            asc_mem_bar(VST_VLD);
        }

        int32_t occ = st_i32[r];
        int32_t pr = st_i32[8 + r];

        // Full ROW_BUF=5376 overflow-only SINGLE-COPY 1-pass asc_ge drain (min drain count, zero register spills!)
        int32_t done = 0;
        if (pr == 0) {
            vector_int16_t v_idx;
            asc_arange(v_idx, idx_start16);
            for (int32_t h = 0; h < live; ++h) {
                vector_uint16_t kv0, kv1;
                int32_t off = h * 256;
                asc_loadalign(kv0, src + off);
                asc_storealign(rk + occ + off, kv0, mask16);
                asc_storealign(ri + occ + off, reinterpret_cast<vector_uint16_t&>(v_idx), mask16);
                asc_add_scalar(v_idx, v_idx, static_cast<int16_t>(128), mask16);
                asc_loadalign(kv1, src + off + 128);
                asc_storealign(rk + occ + off + 128, kv1, mask16);
                asc_storealign(ri + occ + off + 128, reinterpret_cast<vector_uint16_t&>(v_idx), mask16);
                asc_add_scalar(v_idx, v_idx, step_h, mask16);
            }
            occ += live * 256;
            done = 1;
        }
        int32_t do_drain = (done != 0 && occ > DRAIN_TRIG) ? 1 : 0;
        for (int32_t step = 0; step < 3; ++step) {
            if (do_drain != 0) {
                asc_mem_bar(VST_VLD);
                occ = catlass_drain_fast_ge_impl<BLOCKS>(rk, ri, piv, tmp_pos, ar_u32, occ);
                pr = 1;
                do_drain = 0;
                if (done != 0) break;
            }
            if (done != 0) break;
            vector_uint16_t cutoff;
            asc_loadalign(cutoff, piv);
            asc_squeeze_and_storeunalign_init();
            vector_store_unalign sp;
            vector_int16_t off;
            asc_arange(off, static_cast<int16_t>(0));
            if (live == 4) {
                for (int32_t c = 0; c < 8; ++c) {
                    vector_uint16_t kv, sq;
                    asc_loadalign(kv, src + c * 128);
                    asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off), asc_gt(kv, cutoff, mask16));
                    asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
                }
            } else {
                for (int32_t c = 0; c < live * 2; ++c) {
                    vector_uint16_t kv, sq;
                    asc_loadalign(kv, src + c * 128);
                    asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off), asc_gt(kv, cutoff, mask16));
                    asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
                }
            }
            asc_squeeze_and_storeunalign_finalize(fpos, sp);
            sprsti(SPR_AR, ar_u32, 0);
            asc_mem_bar(VST_LD);
            int32_t added = static_cast<int32_t>(ar_u32[0] >> 1);
            if (added > 0) {
                // Advance by 32-byte lines. The capacity check still covers the
                // entire last vector store, including its zero-filled lanes.
                int32_t padded = (added + 15) & ~15;
                if (occ + ((added + 127) & ~127) > ROW_BUF) {
                    do_drain = 1;
                    continue;
                }
                asc_mem_bar(VST_VLD);
                int16_t tok0_rel16 = static_cast<int16_t>(tok0_rel);
                int16_t base_w16 = static_cast<int16_t>(base_w);
                int32_t full_a = added >> 7;
                int32_t tail_a = added & 127;
                if (full_a > 0) {
                    if (wide_id == 0) {
                        for (int32_t bi = 0; bi < full_a; ++bi) {
                            int32_t base = bi * 128;
                            vector_uint16_t pos, vals;
                            asc_loadalign(pos, fpos + base);
                            asc_gather(vals, src, pos, mask16);
                            asc_storealign(rk + occ + base, vals, mask16);
                            vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                            vector_int16_t h16, m16;
                            asc_and(h16, pi, hi_mask16, mask16);
                            asc_add(m16, pi, h16, mask16);
                            asc_add_scalar(m16, m16, tok0_rel16, mask16);
                            asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                        }
                    } else {
                        for (int32_t bi = 0; bi < full_a; ++bi) {
                            int32_t base = bi * 128;
                            vector_uint16_t pos, vals;
                            asc_loadalign(pos, fpos + base);
                            asc_gather(vals, src, pos, mask16);
                            asc_storealign(rk + occ + base, vals, mask16);
                            vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                            vector_int16_t m16;
                            asc_add_scalar(m16, pi, base_w16, mask16);
                            asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                        }
                    }
                }
                if (tail_a > 0) {
                    int32_t base = full_a * 128;
                    uint32_t uw = static_cast<uint32_t>(tail_a);
                    vector_bool m_rem = asc_update_mask_b16(uw);
                    vector_uint16_t pos, vals;
                    asc_loadalign(pos, fpos + base);
                    pos = asc_select(pos, zero16, m_rem);
                    asc_gather(vals, src, pos, m_rem);
                    vals = asc_select(vals, zero16, m_rem);
                    asc_storealign(rk + occ + base, vals, mask16);
                    vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                    vector_int16_t m16;
                    if (wide_id == 0) {
                        vector_int16_t h16;
                        asc_and(h16, pi, hi_mask16, mask16);
                        asc_add(m16, pi, h16, mask16);
                        asc_add_scalar(m16, m16, tok0_rel16, mask16);
                    } else {
                        asc_add_scalar(m16, pi, base_w16, mask16);
                    }
                    asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                }
                occ += padded;
            }
            done = 1;
            break;
        }
        // Consume the penultimate octet while the Cube computes the last.
        // Keep the exact fallback for exceptionally dense final tails.
        if (early_limit > 0 && occ > early_limit) {
            asc_mem_bar(VST_VLD);
            occ = catlass_drain_fast_ge_impl<BLOCKS>(rk, ri, piv, tmp_pos, ar_u32, occ);
            pr = 1;
        }
        st_i32[r] = occ;
        st_i32[8 + r] = pr;
    }
}
'''
)


@tla.extern(
    source=_INGEST_OCT_TMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_ingest_oct_rows_simd(
    uint64_t batch_base_addr, uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t p0_o,
    int32_t id_pair_base, int32_t wide_id, int32_t width, int32_t rvis_0, int32_t rvis_step, int32_t pair_limit, int32_t early_limit) {
    catlass_ingest_oct_rows_impl<21>(
        batch_base_addr, rk_base_addr, ri_base_addr, piv_base_addr, tmp_pos_addr, state_v_addr,
        r_lo, r_end, aiv, p0_o, id_pair_base, wide_id, width, rvis_0, rvis_step, pair_limit, early_limit);
}
'''
)
def catlass_ingest_oct_rows_simd(
    batch_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    aiv: tla.Int32,
    p0_o: tla.Int32,
    id_pair_base: tla.Int32,
    wide_id: tla.Int32,
    width: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    pair_limit: tla.Int32,
    early_limit: tla.Int32,
) -> None: ...


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_ingest_quad_contig_simd(
    uint64_t batch_base_addr, uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t p0_q, int32_t id_pair_base,
    int32_t rvis_0, int32_t rvis_step, int32_t pair_limit) {
    asc_mem_bar(VST_VLD);
    auto batch_base = reinterpret_cast<__ubuf__ uint16_t *>(batch_base_addr);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri_base = reinterpret_cast<__ubuf__ uint16_t *>(ri_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto fpos = reinterpret_cast<__ubuf__ uint16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);

    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
    int32_t base_tok_w = id_pair_base * 256;

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;
        if (rvis > pair_limit) rvis = pair_limit;
        int32_t tok0 = p0_q * 256;
        if (tok0 >= rvis) continue;
        int32_t tok0_rel = tok0 - base_tok_w;
        auto src = batch_base + r * 1024;
        auto rk = rk_base + r * 5376;
        auto ri = ri_base + r * 5376;
        auto piv = piv_base + r * 128;

        int32_t valid_toks = rvis - tok0;
        if (valid_toks > 1024) valid_toks = 1024;
        int32_t live_vecs = (valid_toks + 127) >> 7;
        if (valid_toks < 1024) {
            int32_t rem = valid_toks & 127;
            if (rem > 0) {
                auto dst = src + (live_vecs - 1) * 128;
                vector_uint16_t v;
                asc_loadalign(v, dst);
                uint32_t urem = static_cast<uint32_t>(rem);
                v = asc_select(v, zero16, asc_update_mask_b16(urem));
                asc_storealign(dst, v, mask16);
                asc_mem_bar(VST_VLD);
            }
        }

        int32_t occ = st_i32[r];
        int32_t pr = st_i32[8 + r];
        int32_t done = 0;
        if (pr == 0) {
            vector_int16_t v_idx;
            asc_arange(v_idx, static_cast<int16_t>(tok0_rel));
            for (int32_t c = 0; c < live_vecs; ++c) {
                vector_uint16_t kv;
                asc_loadalign(kv, src + c * 128);
                asc_storealign(rk + occ + c * 128, kv, mask16);
                asc_storealign(ri + occ + c * 128, reinterpret_cast<vector_uint16_t&>(v_idx), mask16);
                asc_add_scalar(v_idx, v_idx, static_cast<int16_t>(128), mask16);
            }
            occ += live_vecs * 128;
            done = 1;
        }
        int32_t do_drain = (done != 0 && occ > 4352) ? 1 : 0;
        while (done == 0 || do_drain != 0) {
            if (do_drain != 0) {
                occ = catlass_drain_fast_ge_impl<21>(rk, ri, piv, tmp_pos, ar_u32, occ);
                pr = 1;
                do_drain = 0;
                if (done != 0) break;
            }
            vector_uint16_t cutoff;
            asc_loadalign(cutoff, piv);
            asc_squeeze_and_storeunalign_init();
            vector_store_unalign sp;
            vector_int16_t off;
            asc_arange(off, static_cast<int16_t>(0));
            for (int32_t c = 0; c < live_vecs; ++c) {
                vector_uint16_t kv, sq;
                asc_loadalign(kv, src + c * 128);
                asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off), asc_gt(kv, cutoff, mask16));
                asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
            }
            asc_squeeze_and_storeunalign_finalize(fpos, sp);
            sprsti(SPR_AR, ar_u32, 0);
            asc_mem_bar(VST_LD);
            int32_t added = static_cast<int32_t>(ar_u32[0] >> 1);
            if (added > 0) {
                int32_t padded = (added + 15) & ~15;
                if (occ + ((added + 127) & ~127) > 5376) {
                    do_drain = 1;
                    continue;
                }
                asc_mem_bar(VST_VLD);
                int16_t tok0_rel16 = static_cast<int16_t>(tok0_rel);
                int32_t full_a = added >> 7;
                int32_t tail_a = added & 127;
                for (int32_t bi = 0; bi < full_a; ++bi) {
                    int32_t base = bi * 128;
                    vector_uint16_t pos, vals;
                    asc_loadalign(pos, fpos + base);
                    asc_gather(vals, src, pos, mask16);
                    asc_storealign(rk + occ + base, vals, mask16);
                    vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                    asc_add_scalar(pi, pi, tok0_rel16, mask16);
                    asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(pi), mask16);
                }
                if (tail_a > 0) {
                    int32_t base = full_a * 128;
                    uint32_t utail = static_cast<uint32_t>(tail_a);
                    vector_bool tm = asc_update_mask_b16(utail);
                    vector_uint16_t pos, vals;
                    asc_loadalign(pos, fpos + base);
                    asc_gather(vals, src, pos, tm);
                    vals = asc_select(vals, zero16, tm);
                    asc_storealign(rk + occ + base, vals, mask16);
                    vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                    asc_add_scalar(pi, pi, tok0_rel16, mask16);
                    asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(pi), mask16);
                }
                occ += padded;
            }
            done = 1;
        }
        st_i32[r] = occ;
        st_i32[8 + r] = pr;
    }
}
'''
)
def catlass_ingest_quad_contig_simd(
    batch_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    p0_q: tla.Int32,
    id_pair_base: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    pair_limit: tla.Int32,
) -> None: ...


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_ingest_quad_i32_b17(
    uint64_t batch_base_addr, uint64_t rk_base_addr, uint64_t ri32_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t p0_q,
    int32_t rvis_0, int32_t rvis_step, int32_t pair_limit) {
    constexpr int32_t BLOCKS = 17;
    constexpr int32_t ROW_BUF = BLOCKS * 256;
    constexpr int32_t DRAIN_TRIG = ROW_BUF - 1024;
    asc_mem_bar(VST_VLD);
    auto batch_base = reinterpret_cast<__ubuf__ uint16_t *>(batch_base_addr);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri32_base = reinterpret_cast<__ubuf__ int32_t *>(ri32_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto fpos = reinterpret_cast<__ubuf__ uint16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);

    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;
        if (rvis > pair_limit) rvis = pair_limit;
        int32_t tok0 = p0_q * 256;
        if (tok0 >= rvis) continue;
        auto src = batch_base + r * 1024;
        auto rk = rk_base + r * ROW_BUF;
        auto ri32 = ri32_base + r * ROW_BUF;
        auto piv = piv_base + r * 128;

        int32_t valid_toks = rvis - tok0;
        if (valid_toks > 1024) valid_toks = 1024;
        int32_t live_vecs = (valid_toks + 127) >> 7;
        if (valid_toks < 1024) {
            int32_t rem = valid_toks & 127;
            if (rem > 0) {
                auto dst = src + (live_vecs - 1) * 128;
                vector_uint16_t v;
                asc_loadalign(v, dst);
                uint32_t urem = static_cast<uint32_t>(rem);
                v = asc_select(v, zero16, asc_update_mask_b16(urem));
                asc_storealign(dst, v, mask16);
                asc_mem_bar(VST_VLD);
            }
        }

        int32_t occ = st_i32[r];
        int32_t pr = st_i32[8 + r];
        int32_t done = 0;
        if (pr == 0) {
            vector_int32_t v_id0, v_id1;
            asc_arange(v_id0, tok0);
            asc_add_scalar(v_id1, v_id0, static_cast<int32_t>(64), mask32);
            for (int32_t c = 0; c < live_vecs; ++c) {
                vector_uint16_t kv;
                asc_loadalign(kv, src + c * 128);
                asc_storealign(rk + occ + c * 128, kv, mask16);
                asc_storealign(ri32 + occ + c * 128, v_id0, mask32);
                asc_storealign(ri32 + occ + c * 128 + 64, v_id1, mask32);
                asc_add_scalar(v_id0, v_id0, static_cast<int32_t>(128), mask32);
                asc_add_scalar(v_id1, v_id1, static_cast<int32_t>(128), mask32);
            }
            occ += live_vecs * 128;
            done = 1;
        }
        int32_t do_drain = (done != 0 && occ > DRAIN_TRIG) ? 1 : 0;
        while (done == 0 || do_drain != 0) {
            if (do_drain != 0) {
                occ = catlass_drain_fast_ge_i32_impl<BLOCKS>(rk, ri32, piv, tmp_pos, ar_u32, occ);
                pr = 1;
                do_drain = 0;
                if (done != 0) break;
            }
            vector_uint16_t cutoff;
            asc_loadalign(cutoff, piv);
            asc_squeeze_and_storeunalign_init();
            vector_store_unalign sp;
            vector_int16_t off;
            asc_arange(off, static_cast<int16_t>(0));
            for (int32_t c = 0; c < live_vecs; ++c) {
                vector_uint16_t kv, sq;
                asc_loadalign(kv, src + c * 128);
                asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off), asc_gt(kv, cutoff, mask16));
                asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
            }
            asc_squeeze_and_storeunalign_finalize(fpos, sp);
            sprsti(SPR_AR, ar_u32, 0);
            asc_mem_bar(VST_LD);
            int32_t added = static_cast<int32_t>(ar_u32[0] >> 1);
            if (added > 0) {
                int32_t padded = (added + 15) & ~15;
                if (occ + ((added + 127) & ~127) > ROW_BUF) {
                    do_drain = 1;
                    continue;
                }
                asc_mem_bar(VST_VLD);
                int32_t full_a = added >> 7;
                int32_t tail_a = added & 127;
                for (int32_t bi = 0; bi < full_a; ++bi) {
                    int32_t base = bi * 128;
                    vector_uint16_t pos, vals;
                    vector_uint32_t pe, po, p0, p1;
                    vector_int32_t id0, id1;
                    asc_loadalign(pos, fpos + base);
                    asc_gather(vals, src, pos, mask16);
                    asc_storealign(rk + occ + base, vals, mask16);
                    asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
                    asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
                    asc_intlv(p0, p1, pe, po);
                    asc_add_scalar(id0, reinterpret_cast<vector_int32_t&>(p0), tok0, mask32);
                    asc_add_scalar(id1, reinterpret_cast<vector_int32_t&>(p1), tok0, mask32);
                    asc_storealign(ri32 + occ + base, id0, mask32);
                    asc_storealign(ri32 + occ + base + 64, id1, mask32);
                }
                if (tail_a > 0) {
                    int32_t base = full_a * 128;
                    uint32_t utail = static_cast<uint32_t>(tail_a);
                    vector_bool tm = asc_update_mask_b16(utail);
                    vector_uint16_t pos, vals;
                    vector_uint32_t pe, po, p0, p1;
                    vector_int32_t id0, id1;
                    asc_loadalign(pos, fpos + base);
                    pos = asc_select(pos, zero16, tm);
                    asc_gather(vals, src, pos, tm);
                    vals = asc_select(vals, zero16, tm);
                    asc_storealign(rk + occ + base, vals, mask16);
                    asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
                    asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
                    asc_intlv(p0, p1, pe, po);
                    asc_add_scalar(id0, reinterpret_cast<vector_int32_t&>(p0), tok0, mask32);
                    asc_add_scalar(id1, reinterpret_cast<vector_int32_t&>(p1), tok0, mask32);
                    asc_storealign(ri32 + occ + base, id0, mask32);
                    asc_storealign(ri32 + occ + base + 64, id1, mask32);
                }
                occ += padded;
            }
            done = 1;
        }
        st_i32[r] = occ;
        st_i32[8 + r] = pr;
    }
}
'''
)
def catlass_ingest_quad_i32_b17(
    batch_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri32_base: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    p0_q: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    pair_limit: tla.Int32,
) -> None: ...


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_finalize_rows_i32_b17(
    uint64_t rk_base_addr, uint64_t ri32_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end) {
    constexpr int32_t ROW_BUF = 17 * 256;
    asc_mem_bar(VST_VLD);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri32_base = reinterpret_cast<__ubuf__ int32_t *>(ri32_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t occ = st_i32[r];
        auto rk = rk_base + r * ROW_BUF;
        auto ri32 = ri32_base + r * ROW_BUF;
        auto piv = piv_base + r * 128;
        st_i32[16 + r] = 0;
        if (occ > 2048) {
            catlass_drain_const_i32_impl<17>(rk, ri32, piv, tmp_pos, occ);
            st_i32[r] = 2048;
            st_i32[8 + r] = 1;
        } else if (occ < 2048) {
            catlass_zero_pad_range_impl(rk, occ, 2048);
        }
    }
}
'''
)
def catlass_finalize_rows_i32_b17(
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri32_base: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
) -> None: ...


_FINALIZE_ROWS_TMPL_CPP = (
    '#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r'''
template <int BLOCKS>
static __aicore__ __attribute__((always_inline)) void catlass_finalize_rows_impl(
    uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t pair_begin, int32_t wide_id, int32_t width,
    int32_t rvis_0, int32_t rvis_step, int32_t final_mode) {
    constexpr int32_t ROW_BUF = BLOCKS * 256;
    asc_mem_bar(VST_VLD);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri_base = reinterpret_cast<__ubuf__ uint16_t *>(ri_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);
    int32_t base_tok_w = pair_begin * 256;

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;

        int32_t occ = st_i32[r];
        auto rk = rk_base + r * ROW_BUF;
        auto ri = ri_base + r * ROW_BUF;
        auto piv = piv_base + r * 128;
        st_i32[16 + r] = 0;
        {
            // The owner can keep its filtered tail and select only once.
            if (final_mode == 3 && occ <= 3072) {
                catlass_zero_pad_range_impl(rk, occ, 3072);
            } else if (final_mode == 4 && occ <= 2688) {
                catlass_zero_pad_range_impl(rk, occ, 2688);
            } else if (occ > 2048) {
                catlass_drain_buf_impl<BLOCKS>(rk, ri, piv, tmp_pos, occ);
                if (final_mode == 3) catlass_zero_pad_range_impl(rk, 2048, 3072);
                if (final_mode == 4) catlass_zero_pad_range_impl(rk, 2048, 2688);
                st_i32[r] = 2048;
                st_i32[8 + r] = 1;
            } else if (final_mode >= 1 && occ < 2048) {
                catlass_zero_pad_range_impl(rk, occ, 2048);
            }
            if (final_mode == 3) {
                asc_mem_bar(VST_VLD);
                const auto all = asc_create_mask_b16(PAT_ALL);
                for (int j = 0; j < 3072; j += 128) {
                    vector_uint16_t idx;
                    asc_loadalign(idx,ri+j);
                    asc_add_scalar(idx,idx,static_cast<uint16_t>(base_tok_w),all);
                    asc_storealign(ri+j,idx,all);
                }
            }
            if (final_mode == 0 || final_mode == 2) {
                int32_t slot_off = (width == 2 && ((r >> 1) & 1) == 1) ? 1 - aiv : aiv;
                catlass_expand_u16_to_i32_inplace(ri, base_tok_w, slot_off, wide_id);
            }
        }
    }
}
'''
)


@tla.extern(
    source=_FINALIZE_ROWS_TMPL_CPP
    + r'''
extern "C" __aicore__ __attribute__((noinline)) void catlass_finalize_rows_simd(
    uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t pair_begin, int32_t wide_id, int32_t width,
    int32_t rvis_0, int32_t rvis_step, int32_t final_mode) {
    catlass_finalize_rows_impl<21>(
        rk_base_addr, ri_base_addr, piv_base_addr, tmp_pos_addr, state_v_addr,
        r_lo, r_end, aiv, pair_begin, wide_id, width, rvis_0, rvis_step, final_mode);
}
'''
)
def catlass_finalize_rows_simd(
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    aiv: tla.Int32,
    pair_begin: tla.Int32,
    wide_id: tla.Int32,
    width: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    final_mode: tla.Int32,
) -> None: ...


@tla.jit
def _owner_worker(pair_idx, per_w, extra, cut):
    owner = tla.Int64(0)
    if pair_idx < cut:
        owner = pair_idx // (per_w + tla.Int64(1))
    else:
        owner = extra + (pair_idx - cut) // per_w
    return owner.to(tla.Int32)


@tla.jit
def _l1_chunk_size(gl, L1_FAN: tla.Constexpr[int]):
    # AM-GM balanced 2-level merge tree: minimizes F1 + ceil(L / F1) when gl > L1_FAN.
    f1 = tla.Int32(L1_FAN)
    if gl <= 16:
        f1 = tla.Int32(4)
    elif gl <= 25:
        f1 = tla.Int32(5)
    elif gl <= 36:
        f1 = tla.Int32(6)
    elif gl <= 49:
        f1 = tla.Int32(7)
    elif gl <= 64:
        f1 = tla.Int32(8)
    return _smin(f1, tla.Int32(L1_FAN))


@tla.kernel
def qli_v4_fused_mxfp8(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    table: tla.Tensor,
    out: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_ids: tla.Tensor,
    ways: tla.Int32,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    physical_pages: tla.Int32,
    WORKERS: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
    W_FP32: tla.Constexpr[bool] = False,
    Q_SLOTS: tla.Constexpr[int] = 0,
    WIDTH1: tla.Constexpr[int] = 0,
) -> None:
    """Zero-HBM-score fused MXFP8 Score + Streaming TopK=2048 (alternating-AIV or disjoint-AIV dual-slot)."""
    Q_SLOTS_EFF = 1 if Q_SLOTS == 0 else Q_SLOTS
    assert 1 <= Q_SLOTS_EFF <= 2
    assert WIDTH1 == 0 or Q_SLOTS_EFF == 2
    DISJOINT_AIV = Q_SLOTS_EFF == 2
    SLOT_WS = (WIDTH, WIDTH1) if WIDTH1 > 0 else (WIDTH, WIDTH)[:Q_SLOTS_EFF]
    SLOT_OFFS = (0, WIDTH) if WIDTH1 > 0 else (0, WIDTH)[:Q_SLOTS_EFF]
    REUSE_Q = (WIDTH + WIDTH1) if WIDTH1 > 0 else Q_SLOTS_EFF * WIDTH
    MAX_W = max(WIDTH, WIDTH1)
    OWN_CAP = MAX_W if DISJOINT_AIV else REUSE_Q
    LANES_PER_WORKER = 1 if DISJOINT_AIV else 2
    USE_I32_UB = DISJOINT_AIV and (MAX_W <= 3)
    L1_FAN = 10 if MAX_W >= 2 else 8
    SEG_PAIRS = (
        FUSED_SEG_PAIRS_DISJOINT_I32
        if USE_I32_UB
        else (FUSED_SEG_PAIRS_DISJOINT if DISJOINT_AIV else FUSED_SEG_PAIRS_SHARED)
    )
    ROW_BUF = 4352 if USE_I32_UB else 5376
    PEER_HALF = 2688
    FINAL_PEER_MODE = 4
    W_CAST_ELEMS = ((REUSE_Q * HEADS + 63) // 64) * 64
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN

    l1q_ptrs = tuple(
        tla.allocate((SLOT_WS[s] * HEADS) * DIM, dtype, tla.AddressSpace.l1, 512) for s in (0, 1)[:Q_SLOTS_EFF]
    )
    l1sq_ptrs = tuple(
        tla.allocate((SLOT_WS[s] * HEADS) * MX_SCALES, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        for s in (0, 1)[:Q_SLOTS_EFF]
    )
    l1k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))
    l1sk_ptrs = tuple(tla.allocate(MX_SCALES * TILE_N, tla.Float8E8M0, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))

    l0q_ptrs = tuple(
        tla.allocate((SLOT_WS[s] * HEADS) * DIM, dtype, tla.AddressSpace.l0a, 1024) for s in (0, 1)[:Q_SLOTS_EFF]
    )
    l0k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1))
    l0c_ptrs = tuple(tla.allocate((MAX_W * HEADS) * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024) for _ in (0, 1))
    RAW_POOL_ELEMS = (
        max(2 * (MAX_W * HEADS) * RAW_N + 128, 47104) if MAX_W >= 2 else (2 * (MAX_W * HEADS) * RAW_N + 128)
    )
    raw_pool = tla.allocate(RAW_POOL_ELEMS, tla.BFloat16, tla.AddressSpace.ub, 256)
    raw = (raw_pool, raw_pool + (MAX_W * HEADS) * RAW_N + 128)
    scale_ub = tla.allocate(MX_SCALES * TILE_N, tla.UInt8, tla.AddressSpace.ub, 256)
    ws_pool = tla.allocate(W_CAST_ELEMS, tla.BFloat16, tla.AddressSpace.ub, 256)
    ws_f32_pool = tla.allocate(W_CAST_ELEMS, tla.Float32, tla.AddressSpace.ub, 256) if tla.const_expr(W_FP32) else None
    ws_ub = tuple(ws_pool + SLOT_OFFS[s] * HEADS for s in (0, 1)[:Q_SLOTS_EFF])

    batch_k_pool = tla.allocate(max(OWN_CAP * 2048, 8192), tla.UInt16, tla.AddressSpace.ub, 256)
    POOL_U16_ELEMS = max(OWN_CAP * ROW_BUF * (3 if USE_I32_UB else 2), 41216)
    pool = tla.allocate(POOL_U16_ELEMS, tla.UInt16, tla.AddressSpace.ub, 256)

    ids = pool + OWN_CAP * ROW_BUF
    ids_i32 = tla.recast_ptr(ids, dtype=tla.Int32)
    pos = tla.allocate(8704 if USE_I32_UB else 6528, tla.Int16, tla.AddressSpace.ub, 256)
    piv = tla.allocate(OWN_CAP * 128, tla.UInt16, tla.AddressSpace.ub, 256)
    state = tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 256)
    kk = tla.recast_ptr(raw_pool, dtype=tla.UInt16)
    ki = tla.recast_ptr(raw_pool + 2048, dtype=tla.Int32)
    # Dedicated Vector-only 2048xint32 scratch (batch_k_pool >= 16 KB, never written by Cube FIX)
    # used by DISJOINT_AIV short-row / epilogue writes so Cube cannot race on raw_pool.
    short_ki = tla.recast_ptr(batch_k_pool, dtype=tla.Int32)
    l1_q = tuple(
        tla.make_tensor(l1q_ptrs[s], tla.make_layout_with_tag(((SLOT_WS[s] * HEADS), DIM), dtype, tla.arch.zN))
        for s in (0, 1)[:Q_SLOTS_EFF]
    )
    l1_sq = tuple(
        tla.make_tensor(
            l1sq_ptrs[s],
            tla.make_layout_with_tag(((SLOT_WS[s] * HEADS), MX_SCALES), tla.Float8E8M0, tla.arch.zZMxScale),
        )
        for s in (0, 1)[:Q_SLOTS_EFF]
    )
    l0_q = tuple(
        tla.make_tensor(l0q_ptrs[s], tla.make_layout_with_tag(((SLOT_WS[s] * HEADS), DIM), dtype, tla.arch.zN))
        for s in (0, 1)[:Q_SLOTS_EFF]
    )

    k_layout = tla.make_layout_with_tag((DIM, TILE_N), dtype, tla.arch.nZ)
    s_layout = tla.make_layout_with_tag((MX_SCALES, TILE_N), tla.Float8E8M0, tla.arch.nNMxScale)
    l1_k = tuple(tla.make_tensor(p, k_layout) for p in l1k_ptrs)
    l1_sk = tuple(tla.make_tensor(p, s_layout) for p in l1sk_ptrs)
    l0_k = (tla.make_tensor(l0k_ptrs[0], k_layout), tla.make_tensor(l0k_ptrs[1], k_layout))

    l0_c = tuple(
        (
            tla.make_tensor(
                l0c_ptrs[0],
                tla.make_layout_with_tag(((SLOT_WS[s] * HEADS), TILE_N), tla.Float32, tla.arch.L0Clayout),
            ),
            tla.make_tensor(
                l0c_ptrs[1],
                tla.make_layout_with_tag(((SLOT_WS[s] * HEADS), TILE_N), tla.Float32, tla.arch.L0Clayout),
            ),
        )
        for s in (0, 1)[:Q_SLOTS_EFF]
    )

    m_l1q = (
        tla.mutex("f_l1q0", id=0),
        tla.mutex("f_l1q1", id=4),
    )[:Q_SLOTS_EFF]
    m_l1k = (
        tla.mutex("f_l1k0", id=1),
        tla.mutex("f_l1k1", id=10),
        tla.mutex("f_l1k2", id=14),
        tla.mutex("f_l1k3", id=15),
    )
    m_l0q = tla.mutex("f_l0q", id=2)
    m_l0k = (tla.mutex("f_l0k0", id=3), tla.mutex("f_l0k1", id=11))
    m_w = tla.mutex("f_weights", id=5)

    # Exactly 6 binary cross_flag(mode=4) (sync_id 1..6, leaving sync_id=0 for sync_all_aiv, strictly < 8!)
    ready = (tla.cross_flag("f_r0", mode=4), tla.cross_flag("f_r1", mode=4))
    free = (tla.cross_flag("f_f0", mode=4), tla.cross_flag("f_f1", mode=4))

    m_sf = tla.mutex("f_scale", id=8)
    sf_ready = tla.cross_flag("f_sr", mode=4)
    sf_free = tla.cross_flag("f_sf", mode=4)

    with tla.cube():
        catlass_init_fixpipe_nz2nd_64h()

    # Distribute query groups cyclically. Each shard owns a disjoint
    # contiguous span, so all logical indices remain absolute int32.
    worker = tla.arch.block_idx()
    linear_mode = (ways == 0).to(tla.Int32)
    workers64 = tla.Int64(WORKERS)
    zero64 = tla.Int64(0)
    total_pairs_lin = tla.Int64(0)
    per_w_lin = tla.Int64(1)
    extra_lin = tla.Int64(0)
    cut_lin = tla.Int64(0)
    work_begin_lin = tla.Int64(0)
    work_end_lin = tla.Int64(0)
    may_need_l1 = tla.Int32(0)
    int_mode = tla.Int32(0)
    int_c_lo = tla.Int32(1)
    int_c_hi = tla.Int32(1)
    int_c_rem = tla.Int32(0)
    int_my_g = tla.Int32(-1)
    if linear_mode != 0:
        total_groups_lin = tla.Int32(0)
        active_groups_lin = tla.Int32(0)
        max_pairs_lin = tla.Int64(0)
        min_pairs_lin = tla.Int64(1 << 30)
        c_prev = tla.Int32(0)
        for cb in tla.range(B):
            c_end = _smin(_smax(qend[cb], c_prev), T)
            c_kv = _smin(_smax(klen[cb], tla.Int32(0)), CAP)
            c_rows = c_end - c_prev
            if c_rows > 0:
                c_groups = (c_rows + REUSE_Q - 1) // REUSE_Q
                total_groups_lin = total_groups_lin + c_groups
                for cg in tla.range(c_groups):
                    cg_q = c_prev + cg * REUSE_Q
                    cg_r = _smin(tla.Int32(REUSE_Q), c_end - cg_q)
                    cg_vis = c_kv if FULL_PREFIX else c_kv - (c_end - cg_q - cg_r)
                    if cg_vis > TOPK:
                        cg_pages = (_smax(cg_vis, tla.Int32(0)) + PAGE - 1) // PAGE
                        cg_p = ((cg_pages + 1) // 2).to(tla.Int64)
                        total_pairs_lin = total_pairs_lin + cg_p
                        max_pairs_lin = _smax(max_pairs_lin, cg_p)
                        min_pairs_lin = _smin(min_pairs_lin, cg_p)
                        active_groups_lin = active_groups_lin + tla.Int32(1)
            c_prev = c_end
        if total_pairs_lin > zero64:
            per_w_lin = total_pairs_lin // workers64
            extra_lin = total_pairs_lin % workers64
            max_w_lin = per_w_lin + (extra_lin > zero64).to(tla.Int64)
            # When all groups fit on distinct workers and the heaviest group is within the
            # cross-core merge margin (~24 pairs + 10%), switch to direct output (linear_mode = 0)
            # on device with zero host sync (ACLGraph-safe).
            direct_lhs = max_pairs_lin * tla.Int64(10)
            direct_rhs = max_w_lin * tla.Int64(11) + tla.Int64(240)
            if total_groups_lin <= WORKERS and direct_lhs <= direct_rhs:
                linear_mode = tla.Int32(0)
            else:
                cut_lin = extra_lin * (per_w_lin + tla.Int64(1))
                w64 = worker.to(tla.Int64)
                work_begin_lin = w64 * per_w_lin + _smin(w64, extra_lin)
                work_end_lin = work_begin_lin + per_w_lin + (w64 < extra_lin).to(tla.Int64)
                max_span_w = max_pairs_lin
                if per_w_lin > zero64:
                    max_span_w = (max_pairs_lin - tla.Int64(1)) // per_w_lin + tla.Int64(2)
                max_lanes_ub = _smin(max_span_w, workers64) * tla.Int64(LANES_PER_WORKER)
                # OR-ALLOC: Zero-straddle integer worker apportionment when active groups <= WORKERS
                # and KV lengths are nearly uniform. Threshold scales inversely with REUSE_Q (36 // REUSE_Q).
                workers32 = tla.Int32(WORKERS)
                ten64 = tla.Int64(10)
                eleven64 = tla.Int64(11)
                if active_groups_lin > 0 and active_groups_lin <= WORKERS:
                    cand_c_rem = workers32 % active_groups_lin
                    if cand_c_rem != 0 and max_pairs_lin * ten64 <= min_pairs_lin * eleven64:
                        cand_c_lo = workers32 // active_groups_lin
                        cand_c_hi = cand_c_lo + tla.Int32(1)
                        max_p_int = (max_pairs_lin + cand_c_lo.to(tla.Int64) - tla.Int64(1)) // cand_c_lo.to(tla.Int64)
                        int_lanes = cand_c_hi.to(tla.Int64) * tla.Int64(LANES_PER_WORKER)
                        imbal = max_p_int - max_w_lin
                        l1_fan64 = tla.Int64(L1_FAN)
                        int_le_fan = int_lanes <= l1_fan64
                        lin_gt_fan = max_lanes_ub > l1_fan64
                        saves_l1 = int_le_fan and lin_gt_fan
                        imbal_ok = imbal <= tla.Int64(36 // REUSE_Q)
                        imbal_l1 = imbal <= tla.Int64(120 // REUSE_Q)
                        l1_ok = saves_l1 and imbal_l1
                        if min_pairs_lin >= cand_c_hi.to(tla.Int64) and (imbal_ok or l1_ok):
                            int_mode = tla.Int32(1)
                            int_c_lo = cand_c_lo
                            int_c_hi = cand_c_hi
                            int_c_rem = cand_c_rem
                            hi_workers = int_c_rem * int_c_hi
                            if worker < hi_workers:
                                int_my_g = worker // int_c_hi
                            else:
                                int_my_g = int_c_rem + (worker - hi_workers) // int_c_lo
                            max_lanes_ub = int_lanes
                may_need_l1 = (max_lanes_ub > tla.Int64(L1_FAN)).to(tla.Int32)
    if T > 0:
        with tla.vector():
            for init_rb in (0, 1):
                tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=1)

        prev = tla.Int32(0)
        offset = tla.Int32(0)
        g_cursor = tla.Int64(0)
        g_idx_lin = tla.Int32(0)
        slot_cursor = tla.Int32(0)
        for batch in tla.range(B):
            past_work = (
                (g_idx_lin > int_my_g).to(tla.Int32) if int_mode != 0 else (g_cursor >= work_end_lin).to(tla.Int32)
            )
            done_lin = (linear_mode != 0).to(tla.Int32) * (may_need_l1 == 0).to(tla.Int32) * past_work
            end = prev if done_lin != 0 else _smin(_smax(qend[batch], prev), T)
            kv = tla.Int32(0) if done_lin != 0 else _smin(_smax(klen[batch], tla.Int32(0)), CAP)
            rows = end - prev
            single_q_block = (rows <= REUSE_Q).to(tla.Int32)
            groups = tla.Int32(0) if done_lin != 0 else (rows + REUSE_Q - 1) // REUSE_Q
            first_group = tla.Int32(0) if linear_mode != 0 else (worker + WORKERS - offset) % WORKERS
            group_step = tla.Int32(1) if linear_mode != 0 else tla.Int32(WORKERS)
            sf_primed = tla.Int32(0)
            for group in tla.range(first_group, groups, group_step):
                group_query = prev + group * REUSE_Q
                group_rows = _smin(tla.Int32(REUSE_Q), end - group_query)
                group_visible = kv if FULL_PREFIX else kv - (end - group_query - group_rows)
                pages = (_smax(group_visible, tla.Int32(0)) + PAGE - 1) // PAGE
                pairs = (pages + 1) // 2
                total_pair_begin = tla.Int32(0)
                total_pair_end = tla.Int32(0)
                slot_base = tla.Int32(0)
                slot_lanes = tla.Int32(0)
                slot_shard = tla.Int32(0)
                if linear_mode != 0:
                    if pairs > 0 and group_visible > TOPK and total_pairs_lin > zero64:
                        g_lanes = tla.Int32(0)
                        if int_mode != 0:
                            c_g = int_c_hi if g_idx_lin < int_c_rem else int_c_lo
                            w_first = (
                                g_idx_lin * int_c_hi
                                if g_idx_lin < int_c_rem
                                else int_c_rem * int_c_hi + (g_idx_lin - int_c_rem) * int_c_lo
                            )
                            w_last = w_first + c_g
                            g_lanes = c_g * tla.Int32(LANES_PER_WORKER)
                            if worker >= w_first and worker < w_last:
                                sh = worker - w_first
                                p_per = pairs // c_g
                                p_ex = pairs % c_g
                                total_pair_begin = sh * p_per + _smin(sh, p_ex)
                                total_pair_end = total_pair_begin + p_per + (sh < p_ex).to(tla.Int32)
                                slot_base = slot_cursor
                                slot_lanes = g_lanes
                                slot_shard = sh
                        else:
                            g_begin = g_cursor
                            g_end = g_cursor + pairs.to(tla.Int64)
                            w_first = _owner_worker(g_begin, per_w_lin, extra_lin, cut_lin)
                            w_last = _owner_worker(g_end - tla.Int64(1), per_w_lin, extra_lin, cut_lin) + tla.Int32(1)
                            g_lanes = (w_last - w_first) * tla.Int32(LANES_PER_WORKER)
                            if worker >= w_first and worker < w_last:
                                total_pair_begin = (_smax(work_begin_lin, g_begin) - g_begin).to(tla.Int32)
                                total_pair_end = (_smin(work_end_lin, g_end) - g_begin).to(tla.Int32)
                                slot_base = slot_cursor
                                slot_lanes = g_lanes
                                slot_shard = worker - w_first
                            g_cursor = g_end
                        g_idx_lin = g_idx_lin + tla.Int32(1)
                        slot_cursor = slot_cursor + group_rows * g_lanes
                else:
                    total_pair_begin = tla.Int32(0)
                    total_pair_end = pairs
                total_pair_count = total_pair_end - total_pair_begin
                pair_phase = tla.Int32(0)

                vis0 = kv if FULL_PREFIX else kv - (end - group_query - 1)
                step = tla.Int32(0) if FULL_PREFIX else tla.Int32(1)
                num_segs = (
                    (total_pair_count + tla.Int32(SEG_PAIRS - 1)) // tla.Int32(SEG_PAIRS)
                    if (total_pair_count > SEG_PAIRS and group_visible > TOPK)
                    else tla.Int32(1)
                )

                run_segs = num_segs if (linear_mode == 0 or total_pair_count > 0) else tla.Int32(0)
                for seg in tla.range(run_segs):
                    pair_begin = total_pair_begin + seg * tla.Int32(SEG_PAIRS) if num_segs > 1 else total_pair_begin
                    pair_end = (
                        _smin(total_pair_end, pair_begin + tla.Int32(SEG_PAIRS)) if num_segs > 1 else total_pair_end
                    )
                    pair_count = pair_end - pair_begin
                    need_sf_free = (tla.Int32(1) if DISJOINT_AIV else linear_mode) * (seg + tla.Int32(1) < num_segs).to(
                        tla.Int32
                    )
                    use_sf_primed = sf_primed if seg == 0 else tla.Int32(0)
                    if seg == 0:
                        sf_primed = tla.Int32(0)
                    wide = (pair_count > 256).to(tla.Int32) + (linear_mode == 0).to(tla.Int32)
                    with tla.vector():  # noqa: SIM117
                        with tla.vec.func(mode="simd"):
                            catlass_state_v_init(state, (seg > 0).to(tla.Int32))
                    if pair_count > 0 and group_visible > TOPK:
                        # Pipelined prologue:
                        # seg == 0 interleaves Q[0], K[0], Q[1..2], K[1..3] MTE2 BEFORE Q L1->L0A MTE1,
                        # and primes SF[0..1] BEFORE loading/casting W, then SF[2..3].
                        with tla.cube():
                            if seg == 0:
                                for qslot in (0, 1)[:Q_SLOTS_EFF]:
                                    query = group_query + SLOT_OFFS[qslot]
                                    qr = _smin(tla.Int32(SLOT_WS[qslot]), end - query)
                                    if qr > 0:
                                        qm = qr * HEADS
                                        gm_q = tla.make_tensor(
                                            q.ptr + query.to(tla.Int64) * tla.Int64(HEADS * DIM),
                                            tla.make_layout(
                                                tla.make_shape(qm, DIM),
                                                tla.make_stride(DIM, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        gm_sq = tla.make_tensor(
                                            sq.ptr + query.to(tla.Int64) * tla.Int64(HEADS * MX_SCALES),
                                            tla.make_layout(
                                                tla.make_shape((1, qm), (2, 2)),
                                                tla.make_stride((query - query, MX_SCALES), (1, 2)),
                                                origin_shape=tla.make_shape(qm, MX_SCALES),
                                                layoutTag=tla.arch.RowMajorMxScaleA,
                                            ),
                                        )
                                        m_l1q[qslot].lock(pipe=tla.pipes.MTE2)
                                        tla.copy(
                                            tla.get_tile(l1_q[qslot], tla.make_coord(0, 0), tla.make_shape(qm, DIM)),
                                            gm_q,
                                        )
                                        tla.copy(
                                            tla.get_tile(
                                                l1_sq[qslot], tla.make_coord(0, 0), tla.make_shape(qm, MX_SCALES)
                                            ),
                                            gm_sq,
                                        )
                                        m_l1q[qslot].unlock(pipe=tla.pipes.MTE2)
                                    if tla.const_expr(qslot == 0):
                                        _prefetch_pair(
                                            l1_k[0],
                                            m_l1k[0],
                                            k,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            PAGE_STRIDE,
                                        )
                                for p_slot in (1, 2, 3):
                                    _prefetch_pair(
                                        l1_k[p_slot],
                                        m_l1k[p_slot],
                                        k,
                                        table,
                                        batch,
                                        _stagger_pair(tla.Int32(p_slot), pair_begin, pair_count, pair_phase),
                                        pair_end,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        PAGE_STRIDE,
                                    )
                                m_l0q.lock(pipe=tla.pipes.MTE1)
                                for qslot_m1 in (0, 1)[:Q_SLOTS_EFF]:
                                    query_m1 = group_query + SLOT_OFFS[qslot_m1]
                                    if query_m1 < end:
                                        m_l1q[qslot_m1].lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q[qslot_m1], l1_q[qslot_m1], scale=l1_sq[qslot_m1])
                                        m_l1q[qslot_m1].unlock(pipe=tla.pipes.MTE1)
                                m_l0q.unlock(pipe=tla.pipes.MTE1)
                                m_l0q.lock(pipe=tla.pipes.CUBE)
                            else:
                                for p_slot in (0, 1, 2, 3):
                                    _prefetch_pair(
                                        l1_k[p_slot],
                                        m_l1k[p_slot],
                                        k,
                                        table,
                                        batch,
                                        _stagger_pair(tla.Int32(p_slot), pair_begin, pair_count, pair_phase),
                                        pair_end,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        PAGE_STRIDE,
                                    )
                        with tla.vector():
                            aiv_p0 = tla.arch.sub_block_idx()
                            if seg == 0:
                                if use_sf_primed == 0:
                                    for sf_p01 in (0, 1):
                                        if tla.Int32(sf_p01) < pair_count and aiv_p0 == sf_p01:
                                            _prefetch_scale_pair(
                                                scale_ub,
                                                l1_sk[sf_p01],
                                                m_sf,
                                                sk,
                                                table,
                                                batch,
                                                _stagger_pair(tla.Int32(sf_p01), pair_begin, pair_count, pair_phase),
                                                pair_end,
                                                pages,
                                                physical_pages,
                                                single_q_block,
                                                sf_ready,
                                                sf_p01,
                                                SCALE_STRIDE,
                                            )
                                w_layout = tla.make_layout(
                                    tla.make_shape(group_rows * HEADS),
                                    tla.make_stride(1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                if tla.const_expr(W_FP32):
                                    m_w.lock(pipe=tla.pipes.MTE2)
                                    tla.copy(
                                        tla.make_tensor(ws_f32_pool, w_layout),
                                        tla.make_tensor(w.ptr + group_query.to(tla.Int64) * tla.Int64(HEADS), w_layout),
                                    )
                                    m_w.unlock(pipe=tla.pipes.MTE2)
                                    m_w.lock(pipe=tla.pipes.VECTOR)
                                    w_full_layout = tla.make_layout(
                                        tla.make_shape(W_CAST_ELEMS),
                                        tla.make_stride(1),
                                        layoutTag=tla.arch.RowMajor,
                                    )
                                    w_f32_t = tla.make_tensor(ws_f32_pool, w_full_layout)
                                    w_bf_t = tla.make_tensor(ws_pool, w_full_layout)
                                    with tla.vec.func(mode="simd"):
                                        w_cast = tla.params.CastParams(
                                            reg_slot=tla.params.RegSlot.ZERO,
                                            sat_mode=tla.params.SatMode.SAT,
                                            round_mode=tla.params.RoundMode.CAST_RINT,
                                        )
                                        w_pack = tla.params.NormalStoreParams(
                                            store_dist=tla.params.StoreDist.DIST_PACK_B32
                                        )
                                        w_mask_f, _ = tla.update_mask(64, tla.Float32)
                                        w_mask_b, _ = tla.update_mask(128, tla.BFloat16)
                                        for wc in tla.range_constexpr(0, W_CAST_ELEMS // 64, 1):
                                            wv = tla.tile_view(w_f32_t, tla.make_shape(64), tla.make_coord(wc)).load()
                                            tla.tile_view(w_bf_t, tla.make_shape(64), tla.make_coord(wc)).store(
                                                wv.to(tla.BFloat16, w_cast, w_mask_f), w_pack, mask=w_mask_b
                                            )
                                    m_w.unlock(pipe=tla.pipes.VECTOR)
                                else:
                                    m_w.lock(pipe=tla.pipes.MTE2)
                                    tla.copy(
                                        tla.make_tensor(ws_pool, w_layout),
                                        tla.make_tensor(w.ptr + group_query.to(tla.Int64) * tla.Int64(HEADS), w_layout),
                                    )
                                    m_w.unlock(pipe=tla.pipes.MTE2)
                                for sf_p0 in (2, 3):
                                    if tla.Int32(sf_p0) < pair_count and aiv_p0 == (sf_p0 % 2):
                                        _prefetch_scale_pair(
                                            scale_ub,
                                            l1_sk[sf_p0],
                                            m_sf,
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready,
                                            sf_p0 % 2,
                                            SCALE_STRIDE,
                                        )
                            else:
                                for sf_p0 in (0, 1, 2, 3):
                                    if aiv_p0 == (sf_p0 % 2):
                                        if DISJOINT_AIV or linear_mode != 0:
                                            tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=sf_p0 % 2)
                                        if tla.Int32(sf_p0) < pair_count:
                                            _prefetch_scale_pair(
                                                scale_ub,
                                                l1_sk[sf_p0],
                                                m_sf,
                                                sk,
                                                table,
                                                batch,
                                                _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                                pair_end,
                                                pages,
                                                physical_pages,
                                                single_q_block,
                                                sf_ready,
                                                sf_p0 % 2,
                                                SCALE_STRIDE,
                                            )
                        if tla.const_expr(DISJOINT_AIV):
                            # Ping-pong quads (4 consecutive pairs = 1024 contiguous tokens per AIV).
                            # AIV 0 owns qslot 0 (W0 rows), AIV 1 owns qslot 1 (W1 rows).
                            quads = (pair_count + 3) // 4
                            for quad in tla.range(quads):
                                current = ((quad % 2) * (OWN_CAP * 1024)).to(tla.Int64)
                                last = ((1 - quad % 2) * (OWN_CAP * 1024)).to(tla.Int64)
                                for slot in (0, 1, 2, 3):
                                    idx = quad * 4 + slot
                                    if idx < pair_count:
                                        _step_pair_splitk(
                                            idx,
                                            pair_begin,
                                            pair_count,
                                            pair_end,
                                            need_sf_free,
                                            batch,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            group_query,
                                            group_rows,
                                            end,
                                            kv,
                                            k,
                                            sk,
                                            table,
                                            l1_k,
                                            l1_sk,
                                            l0_q,
                                            l0_k,
                                            l0_c,
                                            l0c_ptrs,
                                            raw,
                                            scale_ub,
                                            ws_ub,
                                            batch_k_pool,
                                            current,
                                            m_l1k,
                                            m_l0k,
                                            m_w,
                                            m_sf,
                                            ready,
                                            free,
                                            sf_ready,
                                            sf_free,
                                            slot,
                                            slot,
                                            slot % 2,
                                            PAGE_STRIDE,
                                            SCALE_STRIDE,
                                            WIDTH,
                                            FULL_PREFIX,
                                            Q_SLOTS_EFF,
                                            WIDTH1,
                                        )
                                    with tla.vector():
                                        if quad > 0:
                                            aiv_i = tla.arch.sub_block_idx()
                                            own_off_i = tla.Int32(0) if aiv_i == 0 else tla.Int32(WIDTH)
                                            own_w_i = tla.Int32(WIDTH) if aiv_i == 0 else tla.Int32(SLOT_WS[1])
                                            own_rows_i = _smax(tla.Int32(0), _smin(own_w_i, group_rows - own_off_i))
                                            if tla.Int32(slot) < own_rows_i:
                                                with tla.vec.func(mode="simd"):
                                                    if tla.const_expr(USE_I32_UB):
                                                        catlass_ingest_quad_i32_b17(
                                                            batch_k_pool + last,
                                                            pool,
                                                            ids_i32,
                                                            piv,
                                                            pos,
                                                            state,
                                                            tla.Int32(slot),
                                                            tla.Int32(slot + 1),
                                                            pair_begin + (quad - 1) * 4,
                                                            vis0 + own_off_i * step,
                                                            step,
                                                            pair_end * 256,
                                                        )
                                                    else:
                                                        catlass_ingest_quad_contig_simd(
                                                            batch_k_pool + last,
                                                            pool,
                                                            ids,
                                                            piv,
                                                            pos,
                                                            state,
                                                            tla.Int32(slot),
                                                            tla.Int32(slot + 1),
                                                            pair_begin + (quad - 1) * 4,
                                                            pair_begin,
                                                            vis0 + own_off_i * step,
                                                            step,
                                                            pair_end * 256,
                                                        )
                            with tla.vector():
                                final_buf = (((quads - 1) % 2) * (OWN_CAP * 1024)).to(tla.Int64)
                                aiv_f = tla.arch.sub_block_idx()
                                own_off_f = tla.Int32(0) if aiv_f == 0 else tla.Int32(WIDTH)
                                own_w_f = tla.Int32(WIDTH) if aiv_f == 0 else tla.Int32(SLOT_WS[1])
                                own_rows_f = _smax(tla.Int32(0), _smin(own_w_f, group_rows - own_off_f))
                                if own_rows_f > 0:
                                    with tla.vec.func(mode="simd"):
                                        if tla.const_expr(USE_I32_UB):
                                            catlass_ingest_quad_i32_b17(
                                                batch_k_pool + final_buf,
                                                pool,
                                                ids_i32,
                                                piv,
                                                pos,
                                                state,
                                                tla.Int32(0),
                                                own_rows_f,
                                                pair_begin + (quads - 1) * 4,
                                                vis0 + own_off_f * step,
                                                step,
                                                pair_end * 256,
                                            )
                                        else:
                                            catlass_ingest_quad_contig_simd(
                                                batch_k_pool + final_buf,
                                                pool,
                                                ids,
                                                piv,
                                                pos,
                                                state,
                                                tla.Int32(0),
                                                own_rows_f,
                                                pair_begin + (quads - 1) * 4,
                                                pair_begin,
                                                vis0 + own_off_f * step,
                                                step,
                                                pair_end * 256,
                                            )
                        else:
                            # Ping-pong octets. Interleave consumption of the previous
                            # rows with the next four-pair Cube work on each half.
                            octets = (pair_count + 7) // 8
                            for quad in tla.range(octets * 2):
                                octet = quad // 2
                                early_limit = tla.Int32(0)
                                if octet == octets - 1 and linear_mode == 0:
                                    early_limit = tla.Int32(2304)
                                half = quad % 2
                                current = ((octet % 2) * (REUSE_Q * 1024) + half * 512).to(tla.Int64)
                                last = ((1 - octet % 2) * (REUSE_Q * 1024)).to(tla.Int64)
                                for slot in (0, 1, 2, 3):
                                    idx = quad * 4 + slot
                                    if idx < pair_count:
                                        _step_pair_splitk(
                                            idx,
                                            pair_begin,
                                            pair_count,
                                            pair_end,
                                            need_sf_free,
                                            batch,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            group_query,
                                            group_rows,
                                            end,
                                            kv,
                                            k,
                                            sk,
                                            table,
                                            l1_k,
                                            l1_sk,
                                            l0_q,
                                            l0_k,
                                            l0_c,
                                            l0c_ptrs,
                                            raw,
                                            scale_ub,
                                            ws_ub,
                                            batch_k_pool,
                                            current,
                                            m_l1k,
                                            m_l0k,
                                            m_w,
                                            m_sf,
                                            ready,
                                            free,
                                            sf_ready,
                                            sf_free,
                                            slot,
                                            slot // 2,
                                            slot % 2,
                                            PAGE_STRIDE,
                                            SCALE_STRIDE,
                                            WIDTH,
                                            FULL_PREFIX,
                                            Q_SLOTS_EFF,
                                            WIDTH1,
                                        )

                                    with tla.vector():
                                        light = tla.arch.sub_block_idx()
                                        if octet > 0 and slot < 2 and light != slot % 2:
                                            first = half * 2
                                            stop = _smin(group_rows, first + 2)
                                            with tla.vec.func(mode="simd"):
                                                catlass_ingest_oct_rows_simd(
                                                    batch_k_pool + last,
                                                    pool,
                                                    ids,
                                                    piv,
                                                    pos,
                                                    state,
                                                    first,
                                                    stop,
                                                    light,
                                                    pair_begin + (octet - 1) * 8,
                                                    pair_begin,
                                                    wide,
                                                    tla.Int32(WIDTH),
                                                    vis0,
                                                    step,
                                                    pair_end * 256,
                                                    early_limit,
                                                )
                            with tla.vector():
                                final_buf = (((octets - 1) % 2) * (REUSE_Q * 1024)).to(tla.Int64)
                                last_aiv = tla.arch.sub_block_idx()
                                with tla.vec.func(mode="simd"):
                                    catlass_ingest_oct_rows_simd(
                                        batch_k_pool + final_buf,
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        tla.Int32(0),
                                        group_rows,
                                        last_aiv,
                                        pair_begin + (octets - 1) * 8,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        pair_end * 256,
                                        tla.Int32(0),
                                    )
                    if tla.const_expr(DISJOINT_AIV):
                        do_preprime = tla.Int32(0)
                        next_pgs = tla.Int32(0)
                        next_pe = tla.Int32(0)
                        if linear_mode == 0 and pair_count > 0 and group_visible > TOPK and seg == run_segs - 1:
                            next_group = group + group_step
                            if next_group < groups:
                                next_gq = prev + next_group * REUSE_Q
                                next_gr = _smin(tla.Int32(REUSE_Q), end - next_gq)
                                next_gvis = kv if FULL_PREFIX else kv - (end - next_gq - next_gr)
                                next_pgs = (_smax(next_gvis, tla.Int32(0)) + PAGE - 1) // PAGE
                                next_prs = (next_pgs + 1) // 2
                                next_pe = _smin(next_prs, tla.Int32(SEG_PAIRS))
                                if next_pe > 0 and next_gvis > TOPK:
                                    do_preprime = tla.Int32(1)
                                    sf_primed = tla.Int32(1)
                        with tla.vector():
                            if pair_count > 0 and group_visible > TOPK:
                                aiv_d = tla.arch.sub_block_idx()
                                # Inter-group overlap: pre-prime next group's l1_sk[0..1] BEFORE Group g epilogue
                                # so Cube immediately runs Group g+1 Q+K+pairs 0..1 underneath finalize & out stores.
                                if do_preprime != 0:
                                    if aiv_d == 0:
                                        tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=0)
                                        _prefetch_scale_pair(
                                            scale_ub,
                                            l1_sk[0],
                                            m_sf,
                                            sk,
                                            table,
                                            batch,
                                            tla.Int32(0),
                                            next_pe,
                                            next_pgs,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready,
                                            0,
                                            SCALE_STRIDE,
                                        )
                                    else:
                                        tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=1)
                                        if tla.Int32(1) < next_pe:
                                            _prefetch_scale_pair(
                                                scale_ub,
                                                l1_sk[1],
                                                m_sf,
                                                sk,
                                                table,
                                                batch,
                                                tla.Int32(1),
                                                next_pe,
                                                next_pgs,
                                                physical_pages,
                                                single_q_block,
                                                sf_ready,
                                                1,
                                                SCALE_STRIDE,
                                            )
                                own_off_d = tla.Int32(0) if aiv_d == 0 else tla.Int32(WIDTH)
                                own_w_d = tla.Int32(WIDTH) if aiv_d == 0 else tla.Int32(SLOT_WS[1])
                                own_rows_d = _smax(tla.Int32(0), _smin(own_w_d, group_rows - own_off_d))
                                if own_rows_d > 0:
                                    if tla.const_expr(USE_I32_UB):
                                        with tla.vec.func(mode="simd"):
                                            catlass_finalize_rows_i32_b17(
                                                pool, ids_i32, piv, pos, state, tla.Int32(0), own_rows_d
                                            )
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        if linear_mode == 0:
                                            for r_out in tla.range(own_rows_d):
                                                row_id = group_query + own_off_d + r_out
                                                local_vis_d = vis0 + (own_off_d + r_out) * step
                                                base = (r_out * ROW_BUF).to(tla.Int64)
                                                dst = row_id.to(tla.Int64) * tla.Int64(TOPK)
                                                if local_vis_d <= TOPK:
                                                    with tla.vec.func(mode="simd"):
                                                        catlass_fused_short_row(
                                                            short_ki, _smax(local_vis_d, tla.Int32(0))
                                                        )
                                                    tla.pipe_barrier(tla.pipes.ALL)
                                                    tla.copy(_flat(out.ptr + dst, TOPK), _flat(short_ki, TOPK))
                                                    tla.pipe_barrier(tla.pipes.ALL)
                                                else:
                                                    tla.copy(_flat(out.ptr + dst, TOPK), _flat(ids_i32 + base, TOPK))
                                            tla.pipe_barrier(tla.pipes.ALL)
                                        else:
                                            for r_out in tla.range(own_rows_d):
                                                row_id = group_query + own_off_d + r_out
                                                local_vis_d = vis0 + (own_off_d + r_out) * step
                                                base = (r_out * ROW_BUF).to(tla.Int64)
                                                if slot_lanes == 1:
                                                    if local_vis_d > TOPK:
                                                        dst = row_id.to(tla.Int64) * tla.Int64(TOPK)
                                                        tla.copy(
                                                            _flat(out.ptr + dst, TOPK), _flat(ids_i32 + base, TOPK)
                                                        )
                                                else:
                                                    slot_out = slot_base + (own_off_d + r_out) * slot_lanes + slot_shard
                                                    dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                                    tla.copy(
                                                        _flat(partial_keys.ptr + dest, TOPK), _flat(pool + base, TOPK)
                                                    )
                                                    tla.copy(
                                                        _flat(partial_ids.ptr + dest, TOPK), _flat(ids_i32 + base, TOPK)
                                                    )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                    else:
                                        if linear_mode == 0 and num_segs == 1:
                                            # Row-pipelined finalize + async MTE3 out store (overlaps row r MTE3 with row r+1 finalize).
                                            ep_vm30 = tla.flag("f_ep_vm30", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
                                            ep_vm31 = tla.flag("f_ep_vm31", tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
                                            ep_m3v0 = tla.flag("f_ep_m3v0", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)
                                            ep_m3v1 = tla.flag("f_ep_m3v1", tla.pipes.MTE3, tla.pipes.VECTOR, id=2)
                                            ep_b0 = tla.Int32(0)
                                            ep_b1 = tla.Int32(0)
                                            for r_ep in tla.range(own_rows_d):
                                                row_id_ep = group_query + own_off_d + r_ep
                                                local_vis_ep = vis0 + (own_off_d + r_ep) * step
                                                base_ep = (r_ep * ROW_BUF).to(tla.Int64)
                                                dst_ep = row_id_ep.to(tla.Int64) * tla.Int64(TOPK)
                                                if local_vis_ep <= TOPK:
                                                    with tla.vec.func(mode="simd"):
                                                        catlass_fused_short_row(
                                                            short_ki, _smax(local_vis_ep, tla.Int32(0))
                                                        )
                                                    tla.pipe_barrier(tla.pipes.ALL)
                                                    tla.copy(_flat(out.ptr + dst_ep, TOPK), _flat(short_ki, TOPK))
                                                    tla.pipe_barrier(tla.pipes.ALL)
                                                else:
                                                    if r_ep % 2 == 0:
                                                        if ep_b0 != 0:
                                                            tla.wait_flag(ep_m3v0)
                                                            ep_b0 = tla.Int32(0)
                                                    else:
                                                        if ep_b1 != 0:
                                                            tla.wait_flag(ep_m3v1)
                                                            ep_b1 = tla.Int32(0)
                                                    with tla.vec.func(mode="simd"):
                                                        catlass_finalize_rows_simd(
                                                            pool,
                                                            ids,
                                                            piv,
                                                            pos,
                                                            state,
                                                            r_ep,
                                                            r_ep + tla.Int32(1),
                                                            aiv_d,
                                                            pair_begin,
                                                            tla.Int32(0),
                                                            tla.Int32(WIDTH),
                                                            vis0 + own_off_d * step,
                                                            step,
                                                            tla.Int32(2),
                                                        )
                                                    if r_ep % 2 == 0:
                                                        tla.set_flag(ep_vm30)
                                                        tla.wait_flag(ep_vm30)
                                                        tla.copy(
                                                            _flat(out.ptr + dst_ep, TOPK),
                                                            _flat(tla.recast_ptr(ids + base_ep, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.set_flag(ep_m3v0)
                                                        ep_b0 = tla.Int32(1)
                                                    else:
                                                        tla.set_flag(ep_vm31)
                                                        tla.wait_flag(ep_vm31)
                                                        tla.copy(
                                                            _flat(out.ptr + dst_ep, TOPK),
                                                            _flat(tla.recast_ptr(ids + base_ep, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.set_flag(ep_m3v1)
                                                        ep_b1 = tla.Int32(1)
                                            if ep_b0 != 0:
                                                tla.wait_flag(ep_m3v0)
                                            if ep_b1 != 0:
                                                tla.wait_flag(ep_m3v1)
                                            tla.pipe_barrier(tla.pipes.ALL)
                                        else:
                                            with tla.vec.func(mode="simd"):
                                                catlass_finalize_rows_simd(
                                                    pool,
                                                    ids,
                                                    piv,
                                                    pos,
                                                    state,
                                                    tla.Int32(0),
                                                    own_rows_d,
                                                    aiv_d,
                                                    pair_begin,
                                                    tla.Int32(0),
                                                    tla.Int32(WIDTH),
                                                    vis0 + own_off_d * step,
                                                    step,
                                                    tla.Int32(2),
                                                )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            if linear_mode == 0:
                                                w_merge_i = tla.recast_ptr(batch_k_pool, dtype=tla.Int32)
                                                w_seg_kk = tla.recast_ptr(pos + 4224, dtype=tla.UInt16)
                                                for r_out in tla.range(own_rows_d):
                                                    row_id = group_query + own_off_d + r_out
                                                    local_vis_d = vis0 + (own_off_d + r_out) * step
                                                    base = (r_out * ROW_BUF).to(tla.Int64)
                                                    acc_slot = (WORKERS * 8 + worker * REUSE_Q + own_off_d + r_out).to(
                                                        tla.Int64
                                                    ) * tla.Int64(TOPK)
                                                    dst = row_id.to(tla.Int64) * tla.Int64(TOPK)
                                                    if local_vis_d <= TOPK:
                                                        if seg == num_segs - 1:
                                                            with tla.vec.func(mode="simd"):
                                                                catlass_fused_short_row(
                                                                    short_ki, _smax(local_vis_d, tla.Int32(0))
                                                                )
                                                            tla.pipe_barrier(tla.pipes.ALL)
                                                            tla.copy(_flat(out.ptr + dst, TOPK), _flat(short_ki, TOPK))
                                                            tla.pipe_barrier(tla.pipes.ALL)
                                                    elif seg == 0:
                                                        tla.copy(
                                                            _flat(partial_keys.ptr + acc_slot, TOPK),
                                                            _flat(pool + base, TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(partial_ids.ptr + acc_slot, TOPK),
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                    elif local_vis_d > pair_begin * 256:
                                                        tla.copy(
                                                            _flat(pool + base + TOPK, TOPK),
                                                            _flat(partial_keys.ptr + acc_slot, TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(w_merge_i, TOPK),
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(w_merge_i + TOPK, TOPK),
                                                            _flat(partial_ids.ptr + acc_slot, TOPK),
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        with tla.vec.func(mode="simd"):
                                                            catlass_radix_drain_u16(
                                                                pool + base,
                                                                w_merge_i,
                                                                pos,
                                                                w_seg_kk,
                                                                tla.recast_ptr(ids + base, dtype=tla.Int32),
                                                                tla.Int32(4096),
                                                                tla.Int32(12),
                                                            )
                                                            catlass_update_piv_from_pos(
                                                                pos,
                                                                piv + (r_out * 128).to(tla.Int64),
                                                                tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                                            )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        if seg == num_segs - 1:
                                                            tla.copy(
                                                                _flat(out.ptr + dst, TOPK),
                                                                _flat(
                                                                    tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK
                                                                ),
                                                            )
                                                        else:
                                                            tla.copy(
                                                                _flat(partial_keys.ptr + acc_slot, TOPK),
                                                                _flat(w_seg_kk, TOPK),
                                                            )
                                                            tla.copy(
                                                                _flat(partial_ids.ptr + acc_slot, TOPK),
                                                                _flat(
                                                                    tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK
                                                                ),
                                                            )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                    elif seg == num_segs - 1:
                                                        tla.copy(
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                            _flat(partial_ids.ptr + acc_slot, TOPK),
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        tla.copy(
                                                            _flat(out.ptr + dst, TOPK),
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                            elif num_segs > 1 and seg > 0:
                                                w_merge_i = tla.recast_ptr(batch_k_pool, dtype=tla.Int32)
                                                w_seg_kk = tla.recast_ptr(pos + 4224, dtype=tla.UInt16)
                                                for r_out in tla.range(own_rows_d):
                                                    row_id = group_query + own_off_d + r_out
                                                    local_vis_d = vis0 + (own_off_d + r_out) * step
                                                    slot_out = slot_base + (own_off_d + r_out) * slot_lanes + slot_shard
                                                    dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                                    dst = row_id.to(tla.Int64) * tla.Int64(TOPK)
                                                    base = (r_out * ROW_BUF).to(tla.Int64)
                                                    if local_vis_d > pair_begin * 256:
                                                        tla.copy(
                                                            _flat(pool + base + TOPK, TOPK),
                                                            _flat(partial_keys.ptr + dest, TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(w_merge_i, TOPK),
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(w_merge_i + TOPK, TOPK),
                                                            _flat(partial_ids.ptr + dest, TOPK),
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        with tla.vec.func(mode="simd"):
                                                            catlass_radix_drain_u16(
                                                                pool + base,
                                                                w_merge_i,
                                                                pos,
                                                                w_seg_kk,
                                                                tla.recast_ptr(ids + base, dtype=tla.Int32),
                                                                tla.Int32(4096),
                                                                tla.Int32(12),
                                                            )
                                                            catlass_update_piv_from_pos(
                                                                pos,
                                                                piv + (r_out * 128).to(tla.Int64),
                                                                tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                                            )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        if slot_lanes == 1 and seg == num_segs - 1:
                                                            tla.copy(
                                                                _flat(out.ptr + dst, TOPK),
                                                                _flat(
                                                                    tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK
                                                                ),
                                                            )
                                                        else:
                                                            tla.copy(
                                                                _flat(partial_keys.ptr + dest, TOPK),
                                                                _flat(w_seg_kk, TOPK),
                                                            )
                                                            tla.copy(
                                                                _flat(partial_ids.ptr + dest, TOPK),
                                                                _flat(
                                                                    tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK
                                                                ),
                                                            )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                    elif slot_lanes == 1 and seg == num_segs - 1 and local_vis_d > TOPK:
                                                        tla.copy(
                                                            _flat(short_ki, TOPK), _flat(partial_ids.ptr + dest, TOPK)
                                                        )
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                                        tla.copy(_flat(out.ptr + dst, TOPK), _flat(short_ki, TOPK))
                                                        tla.pipe_barrier(tla.pipes.ALL)
                                            else:
                                                for r_out in tla.range(own_rows_d):
                                                    row_id = group_query + own_off_d + r_out
                                                    local_vis_d = vis0 + (own_off_d + r_out) * step
                                                    base = (r_out * ROW_BUF).to(tla.Int64)
                                                    if slot_lanes == 1 and num_segs == 1:
                                                        if local_vis_d > TOPK:
                                                            dst = row_id.to(tla.Int64) * tla.Int64(TOPK)
                                                            tla.copy(
                                                                _flat(out.ptr + dst, TOPK),
                                                                _flat(
                                                                    tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK
                                                                ),
                                                            )
                                                    else:
                                                        slot_out = (
                                                            slot_base + (own_off_d + r_out) * slot_lanes + slot_shard
                                                        )
                                                        dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                                        tla.copy(
                                                            _flat(partial_keys.ptr + dest, TOPK),
                                                            _flat(pool + base, TOPK),
                                                        )
                                                        tla.copy(
                                                            _flat(partial_ids.ptr + dest, TOPK),
                                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                                        )
                                                tla.pipe_barrier(tla.pipes.ALL)
                            elif linear_mode == 0 and group_visible <= TOPK and seg == num_segs - 1:
                                aiv_s = tla.arch.sub_block_idx()
                                own_off_s = tla.Int32(0) if aiv_s == 0 else tla.Int32(WIDTH)
                                own_w_s = tla.Int32(WIDTH) if aiv_s == 0 else tla.Int32(SLOT_WS[1])
                                own_rows_s = _smax(tla.Int32(0), _smin(own_w_s, group_rows - own_off_s))
                                for r_s in tla.range(own_rows_s):
                                    local_vis_s = _smax(vis0 + (own_off_s + r_s) * step, tla.Int32(0))
                                    dst_s = (group_query + own_off_s + r_s).to(tla.Int64) * tla.Int64(TOPK)
                                    with tla.vec.func(mode="simd"):
                                        catlass_fused_short_row(short_ki, local_vis_s)
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    tla.copy(_flat(out.ptr + dst_s, TOPK), _flat(short_ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        if linear_mode == 0:
                            # Two FIX handshakes recycle the existing ping-pong flags.
                            # Both peers must finish the previous reads before reusing slots.
                            with tla.cube():
                                for phase in (0, 1):
                                    tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=0)
                                    tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=1)
                                    tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=0)
                                    tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=1)
                            with tla.vector():
                                owner = tla.arch.sub_block_idx()
                                half_q = (REUSE_Q + 1) // 2
                                mine = owner * half_q
                                other = (1 - owner) * half_q
                                mine_end = _smin(mine + half_q, group_rows)
                                other_end = _smin(other + half_q, group_rows)
                                shared = worker * REUSE_Q
                                packed_ids = tla.recast_ptr(partial_ids.ptr, dtype=tla.UInt16)
                                with tla.vec.func(mode="simd"):
                                    catlass_finalize_rows_simd(
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        other,
                                        other_end,
                                        owner,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        tla.Int32(FINAL_PEER_MODE),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                                if owner == 0:
                                    tla.cross_core_wait_flag(ready[0], tla.pipes.MTE3, aiv_id=0)
                                else:
                                    tla.cross_core_wait_flag(ready[0], tla.pipes.MTE3, aiv_id=1)
                                for rs in tla.range(other, other_end):
                                    send_dest = ((shared + rs) * PEER_HALF).to(tla.Int64)
                                    send_base = (rs * ROW_BUF).to(tla.Int64)
                                    tla.copy(
                                        _flat(partial_keys.ptr + send_dest, PEER_HALF),
                                        _flat(pool + send_base, PEER_HALF),
                                    )
                                    tla.copy(
                                        _flat(packed_ids + send_dest, PEER_HALF), _flat(ids + send_base, PEER_HALF)
                                    )
                                if owner == 0:
                                    tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=0)
                                else:
                                    tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=1)
                                with tla.vec.func(mode="simd"):
                                    catlass_finalize_rows_simd(
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        mine,
                                        mine_end,
                                        owner,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        tla.Int32(FINAL_PEER_MODE),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                                if owner == 0:
                                    tla.cross_core_wait_flag(ready[0], tla.pipes.MTE2, aiv_id=0)
                                else:
                                    tla.cross_core_wait_flag(ready[0], tla.pipes.MTE2, aiv_id=1)
                                for rl in tla.range(mine, mine_end):
                                    src = ((shared + rl) * PEER_HALF).to(tla.Int64)
                                    load_dst = (rl * ROW_BUF + PEER_HALF).to(tla.Int64)
                                    tla.copy(
                                        _flat(pool + load_dst, PEER_HALF), _flat(partial_keys.ptr + src, PEER_HALF)
                                    )
                                    tla.copy(_flat(ids + load_dst, PEER_HALF), _flat(packed_ids + src, PEER_HALF))
                                tla.pipe_barrier(tla.pipes.ALL)
                                scratch_k = pool + (other * ROW_BUF).to(tla.Int64)
                                scratch_i = tla.recast_ptr(ids + (other * ROW_BUF).to(tla.Int64), dtype=tla.Int32)
                                for r in tla.range(mine, mine_end):
                                    local_vis = vis0 + r * step
                                    parity = owner
                                    if tla.const_expr(WIDTH == 2):  # noqa: SIM102
                                        if r == 2 or r == 3 or r == 6 or r == 7:
                                            parity = 1 - owner
                                    own_base = (r * ROW_BUF).to(tla.Int64)
                                    acc_slot = (WORKERS * 8 + worker * REUSE_Q + r).to(tla.Int64) * tla.Int64(TOPK)
                                    dst = (group_query + r).to(tla.Int64) * tla.Int64(TOPK)
                                    if local_vis <= TOPK:
                                        if seg == num_segs - 1:
                                            with tla.vec.func(mode="simd"):
                                                catlass_fused_short_row(ki, local_vis)
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                            tla.pipe_barrier(tla.pipes.ALL)
                                    elif num_segs == 1:
                                        with tla.vec.func(mode="simd"):
                                            catlass_radix_drain_u16(
                                                pool + own_base,
                                                tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                                pos,
                                                kk,
                                                ki,
                                                tla.Int32(ROW_BUF),
                                                parity + 4,
                                            )
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                    elif seg == 0:
                                        with tla.vec.func(mode="simd"):
                                            catlass_radix_drain_u16(
                                                pool + own_base,
                                                tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                                pos,
                                                kk,
                                                ki,
                                                tla.Int32(ROW_BUF),
                                                parity + 10,
                                            )
                                            catlass_update_piv_from_pos(
                                                pos,
                                                piv + (r * 128).to(tla.Int64),
                                                tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                            )
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        tla.copy(_flat(partial_keys.ptr + acc_slot, TOPK), _flat(kk, TOPK))
                                        tla.copy(_flat(partial_ids.ptr + acc_slot, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                    elif local_vis > pair_begin * 256:
                                        with tla.vec.func(mode="simd"):
                                            catlass_radix_drain_u16(
                                                pool + own_base,
                                                tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                                pos,
                                                kk,
                                                ki,
                                                tla.Int32(ROW_BUF),
                                                parity + 10,
                                            )
                                            catlass_add_offset_i32_2048(ki, pair_begin * 256)
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        tla.copy(_flat(scratch_k, TOPK), _flat(partial_keys.ptr + acc_slot, TOPK))
                                        tla.copy(_flat(scratch_i, TOPK), _flat(partial_ids.ptr + acc_slot, TOPK))
                                        tla.copy(_flat(scratch_k + TOPK, TOPK), _flat(kk, TOPK))
                                        tla.copy(_flat(scratch_i + TOPK, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        with tla.vec.func(mode="simd"):
                                            catlass_radix_drain_u16(
                                                scratch_k, scratch_i, pos, kk, ki, tla.Int32(4096), tla.Int32(12)
                                            )
                                            catlass_update_piv_from_pos(
                                                pos,
                                                piv + (r * 128).to(tla.Int64),
                                                tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                            )
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        if seg == num_segs - 1:
                                            tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                        else:
                                            tla.copy(_flat(partial_keys.ptr + acc_slot, TOPK), _flat(kk, TOPK))
                                            tla.copy(_flat(partial_ids.ptr + acc_slot, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                    elif seg == num_segs - 1:
                                        tla.copy(_flat(ki, TOPK), _flat(partial_ids.ptr + acc_slot, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                if owner == 0:
                                    tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=0)
                                else:
                                    tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=1)
                        else:
                            with tla.vector():
                                aiv_final = tla.arch.sub_block_idx()
                                with tla.vec.func(mode="simd"):
                                    catlass_finalize_rows_simd(
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        tla.Int32(0),
                                        group_rows,
                                        aiv_final,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        tla.Int32(2),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                                if num_segs > 1 and seg > 0:
                                    # Local per-AIV G_piv super-chunk merge (no raw_pool usage, overlaps Cube seg+1 K prefetch!).
                                    w_merge_i = tla.recast_ptr(batch_k_pool, dtype=tla.Int32)
                                    w_seg_kk = tla.recast_ptr(pos + 4224, dtype=tla.UInt16)
                                    for r_out in tla.range(group_rows):
                                        local_vis_w = vis0 + r_out * step
                                        if local_vis_w > pair_begin * 256:
                                            slot_out = slot_base + r_out * slot_lanes + slot_shard * 2 + aiv_final
                                            dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                            base = (r_out * ROW_BUF).to(tla.Int64)
                                            tla.copy(
                                                _flat(pool + base + TOPK, TOPK),
                                                _flat(partial_keys.ptr + dest, TOPK),
                                            )
                                            tla.copy(
                                                _flat(w_merge_i, TOPK),
                                                _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                            )
                                            tla.copy(_flat(w_merge_i + TOPK, TOPK), _flat(partial_ids.ptr + dest, TOPK))
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            with tla.vec.func(mode="simd"):
                                                catlass_radix_drain_u16(
                                                    pool + base,
                                                    w_merge_i,
                                                    pos,
                                                    w_seg_kk,
                                                    tla.recast_ptr(ids + base, dtype=tla.Int32),
                                                    tla.Int32(4096),
                                                    tla.Int32(12),
                                                )
                                                catlass_update_piv_from_pos(
                                                    pos,
                                                    piv + (r_out * 128).to(tla.Int64),
                                                    tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                                )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            tla.copy(_flat(partial_keys.ptr + dest, TOPK), _flat(w_seg_kk, TOPK))
                                            tla.copy(
                                                _flat(partial_ids.ptr + dest, TOPK),
                                                _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                            )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                else:
                                    for r_out in tla.range(group_rows):
                                        slot_out = (
                                            slot_base + r_out * slot_lanes + slot_shard * 2 + tla.arch.sub_block_idx()
                                        )
                                        dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                        base = (r_out * ROW_BUF).to(tla.Int64)
                                        tla.copy(_flat(partial_keys.ptr + dest, TOPK), _flat(pool + base, TOPK))
                                        tla.copy(
                                            _flat(partial_ids.ptr + dest, TOPK),
                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                        )
                                    tla.pipe_barrier(tla.pipes.ALL)
                if total_pair_count > 0 and group_visible > TOPK:
                    with tla.cube():
                        m_l0q.unlock(pipe=tla.pipes.CUBE)
                        tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=0)
                        tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=1)
                    with tla.vector():
                        if sf_primed == 0:
                            if tla.arch.sub_block_idx() == 0:
                                tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=0)
                            else:
                                tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=1)
            prev = end
            offset = (offset + groups) % WORKERS

        # --- Cube epilogue: drain all 4 free flags cleanly ---
        with tla.cube():
            for end_rb in (0, 1):
                tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=0)
                tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=1)
            tla.pipe_barrier(tla.pipes.ALL)

        if linear_mode != 0:
            with tla.vector():
                gid = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
                # MAX_W>=3 fits up to L1_FAN=10 lanes (20480 elems) in a single UB pass:
                # pool[0..20480) = keys, pool[20480..41088) = mp, raw_pool[6144..47104) = mi.
                if tla.const_expr(MAX_W >= 2):
                    mi = tla.recast_ptr(raw_pool + 6144, dtype=tla.Int32)
                    mp = tla.recast_ptr(pool + 20480, dtype=tla.Int16)
                else:
                    mi = tla.recast_ptr(pool + 18432, dtype=tla.Int32)
                    mp = tla.recast_ptr(raw_pool + 8192, dtype=tla.Int16)
                l2_m2v = tla.flag("f_l2_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
                l2_v2m2 = tla.flag("f_l2_v2m2", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
                l2_vm3 = tla.flag("f_l2_vm3", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
                l2_m3v = tla.flag("f_l2_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
                tla.sync_all_aiv()
                tla.set_flag(l2_v2m2)
                tla.set_flag(l2_m3v)
                # Level-1 merge only when max_lanes_ub > L1_FAN (completely skipped for medium/large B).
                if may_need_l1 != 0:
                    l1_g_cur = tla.Int64(0)
                    l1_g_idx = tla.Int32(0)
                    l1_s_cur = tla.Int32(0)
                    l1_m_cur = slot_cursor
                    need_l1_sync = tla.Int32(0)
                    l1_task_base = tla.Int32(0)
                    l1_prev = tla.Int32(0)
                    for l1_b in tla.range(B):
                        l1_end = _smin(_smax(qend[l1_b], l1_prev), T)
                        l1_kv = _smin(_smax(klen[l1_b], tla.Int32(0)), CAP)
                        l1_rows = l1_end - l1_prev
                        if l1_rows > 0:
                            l1_groups = (l1_rows + REUSE_Q - 1) // REUSE_Q
                            for l1_g in tla.range(l1_groups):
                                l1_gq = l1_prev + l1_g * REUSE_Q
                                l1_gr = _smin(tla.Int32(REUSE_Q), l1_end - l1_gq)
                                l1_gvis = l1_kv if FULL_PREFIX else l1_kv - (l1_end - l1_gq - l1_gr)
                                l1_pages = (_smax(l1_gvis, tla.Int32(0)) + PAGE - 1) // PAGE
                                l1_pairs = (l1_pages + 1) // 2
                                if l1_pairs > 0 and l1_gvis > TOPK and total_pairs_lin > zero64:
                                    l1_gl = tla.Int32(0)
                                    if int_mode != 0:
                                        l1_cg = int_c_hi if l1_g_idx < int_c_rem else int_c_lo
                                        l1_gl = l1_cg * tla.Int32(LANES_PER_WORKER)
                                    else:
                                        l1_gb = l1_g_cur
                                        l1_ge = l1_g_cur + l1_pairs.to(tla.Int64)
                                        l1_wf = _owner_worker(l1_gb, per_w_lin, extra_lin, cut_lin)
                                        l1_wl = _owner_worker(
                                            l1_ge - tla.Int64(1), per_w_lin, extra_lin, cut_lin
                                        ) + tla.Int32(1)
                                        l1_gl = (l1_wl - l1_wf) * tla.Int32(LANES_PER_WORKER)
                                        l1_g_cur = l1_ge
                                    l1_g_idx = l1_g_idx + tla.Int32(1)
                                    if l1_gl > L1_FAN:
                                        need_l1_sync = tla.Int32(1)
                                        l1_chunk_sz = _l1_chunk_size(l1_gl, L1_FAN)
                                        l1_gfan = (l1_gl + l1_chunk_sz - tla.Int32(1)) // l1_chunk_sz
                                        l1_n = l1_gr * l1_gfan
                                        l1_off = (gid - l1_task_base % (WORKERS * 2) + WORKERS * 2) % (WORKERS * 2)
                                        for task in tla.range(l1_off, l1_n, WORKERS * 2):
                                            l1_row1 = task // l1_gfan
                                            l1_chunk1 = task % l1_gfan
                                            l1_lb = l1_chunk1 * l1_chunk_sz
                                            l1_lc = _smin(l1_chunk_sz, l1_gl - l1_lb)
                                            l1_ec = l1_lc * tla.Int32(TOPK)
                                            l1_st1 = (l1_s_cur + l1_row1 * l1_gl + l1_lb).to(tla.Int64) * tla.Int64(
                                                TOPK
                                            )
                                            tla.wait_flag(l2_v2m2)
                                            tla.copy(_flat(pool, l1_ec), _flat(partial_keys.ptr + l1_st1, l1_ec))
                                            tla.copy(_flat(mi, l1_ec), _flat(partial_ids.ptr + l1_st1, l1_ec))
                                            tla.set_flag(l2_m2v)
                                            tla.wait_flag(l2_m2v)
                                            tla.wait_flag(l2_m3v)
                                            with tla.vec.func(mode="simd"):
                                                catlass_radix_drain_u16(pool, mi, mp, kk, ki, l1_ec, tla.Int32(2))
                                            tla.set_flag(l2_v2m2)
                                            tla.set_flag(l2_vm3)
                                            tla.wait_flag(l2_vm3)
                                            l1_mid = (l1_m_cur + task).to(tla.Int64) * tla.Int64(TOPK)
                                            tla.copy(_flat(partial_keys.ptr + l1_mid, TOPK), _flat(kk, TOPK))
                                            tla.copy(_flat(partial_ids.ptr + l1_mid, TOPK), _flat(ki, TOPK))
                                            tla.set_flag(l2_m3v)
                                        l1_m_cur = l1_m_cur + l1_n
                                        l1_task_base = l1_task_base + l1_n
                                    l1_s_cur = l1_s_cur + l1_gr * l1_gl
                        l1_prev = l1_end
                    if need_l1_sync != 0:
                        tla.wait_flag(l2_m3v)
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.sync_all_aiv()
                        tla.set_flag(l2_m3v)
                # Level-2 final merge per row -> out (MTE3 overlapped with next row's MTE2)
                l2_g_cur = tla.Int64(0)
                l2_g_idx = tla.Int32(0)
                l2_s_cur = tla.Int32(0)
                l2_m_cur = slot_cursor
                l2_prev = tla.Int32(0)
                l2_task_idx = tla.Int32(0)
                for l2_b in tla.range(B):
                    l2_end = _smin(_smax(qend[l2_b], l2_prev), T)
                    l2_kv = _smin(_smax(klen[l2_b], tla.Int32(0)), CAP)
                    l2_rows = l2_end - l2_prev
                    if l2_rows > 0:
                        l2_groups = (l2_rows + REUSE_Q - 1) // REUSE_Q
                        for l2_g in tla.range(l2_groups):
                            l2_gq = l2_prev + l2_g * REUSE_Q
                            l2_gr = _smin(tla.Int32(REUSE_Q), l2_end - l2_gq)
                            l2_gvis = l2_kv if FULL_PREFIX else l2_kv - (l2_end - l2_gq - l2_gr)
                            l2_pages = (_smax(l2_gvis, tla.Int32(0)) + PAGE - 1) // PAGE
                            l2_pairs = (l2_pages + 1) // 2
                            l2_gl = tla.Int32(0)
                            l2_gfan = tla.Int32(0)
                            if l2_pairs > 0 and l2_gvis > TOPK and total_pairs_lin > zero64:
                                if int_mode != 0:
                                    l2_cg = int_c_hi if l2_g_idx < int_c_rem else int_c_lo
                                    l2_gl = l2_cg * tla.Int32(LANES_PER_WORKER)
                                else:
                                    l2_gb = l2_g_cur
                                    l2_ge = l2_g_cur + l2_pairs.to(tla.Int64)
                                    l2_wf = _owner_worker(l2_gb, per_w_lin, extra_lin, cut_lin)
                                    l2_wl = _owner_worker(
                                        l2_ge - tla.Int64(1), per_w_lin, extra_lin, cut_lin
                                    ) + tla.Int32(1)
                                    l2_gl = (l2_wl - l2_wf) * tla.Int32(LANES_PER_WORKER)
                                l2_g_idx = l2_g_idx + tla.Int32(1)
                                if l2_gl > L1_FAN:
                                    l2_chunk_sz = _l1_chunk_size(l2_gl, L1_FAN)
                                    l2_gfan = (l2_gl + l2_chunk_sz - tla.Int32(1)) // l2_chunk_sz
                            for r_loc in tla.range(l2_gr):
                                row = l2_gq + r_loc
                                visible = l2_kv if FULL_PREFIX else l2_kv - (l2_end - 1 - row)
                                visible = _smax(visible, tla.Int32(0))
                                if not (l2_gl == 1 and visible > TOPK):
                                    if l2_task_idx % (WORKERS * 2) == gid:
                                        if visible <= TOPK:
                                            tla.wait_flag(l2_m3v)
                                            with tla.vec.func(mode="simd"):
                                                catlass_fused_short_row(ki, visible)
                                        else:
                                            begin = (l2_s_cur + r_loc * l2_gl).to(tla.Int64) * tla.Int64(TOPK)
                                            length = l2_gl * tla.Int32(TOPK)
                                            if l2_gl > L1_FAN:
                                                begin = (l2_m_cur + r_loc * l2_gfan).to(tla.Int64) * tla.Int64(TOPK)
                                                length = l2_gfan * tla.Int32(TOPK)
                                            tla.wait_flag(l2_v2m2)
                                            tla.copy(_flat(pool, length), _flat(partial_keys.ptr + begin, length))
                                            tla.copy(_flat(mi, length), _flat(partial_ids.ptr + begin, length))
                                            tla.set_flag(l2_m2v)
                                            tla.wait_flag(l2_m2v)
                                            tla.wait_flag(l2_m3v)
                                            with tla.vec.func(mode="simd"):
                                                catlass_radix_drain_u16(pool, mi, mp, kk, ki, length, tla.Int32(1))
                                            tla.set_flag(l2_v2m2)
                                        tla.set_flag(l2_vm3)
                                        tla.wait_flag(l2_vm3)
                                        tla.copy(
                                            _flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), _flat(ki, TOPK)
                                        )
                                        tla.set_flag(l2_m3v)
                                    l2_task_idx = l2_task_idx + tla.Int32(1)
                            if l2_gl > 0:
                                l2_g_cur = l2_g_cur + l2_pairs.to(tla.Int64)
                                l2_s_cur = l2_s_cur + l2_gr * l2_gl
                                if l2_gl > L1_FAN:
                                    l2_m_cur = l2_m_cur + l2_gr * l2_gfan
                    l2_prev = l2_end
                tla.wait_flag(l2_v2m2)
                tla.wait_flag(l2_m3v)
                tla.pipe_barrier(tla.pipes.ALL)
