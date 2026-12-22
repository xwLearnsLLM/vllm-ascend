"""Generalized CATLASS-DSL LightningIndexer & 2D Split-Q x Split-K kernels for Ascend 950 (PR & DT).

Supports:
  - Arbitrary positive S1, S2 (zero sequence-length caps, bounded workspace)
  - N1 in [1, 128] (bucketed natively to 16 / 32 / 64 / 128)
  - D multiple of 16 in [16, 256] (bucketed natively to 64 / 128 / 256)
  - topk_length in [1, 8192] (exact FP32 score selection with ascending key-index tie-break)
  - Dynamic physical Cube/Vector core counts (4 / 8 / 28 / 32 / 36 AIC) and PR/DT Split-K policy
"""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

from ._base_kernels import li_fma, li_widen_key_bf16, li_widen_key_fp16
from . import kernels as K
from .direct_short import _DIRECT_SHORT_EXT, run_visible_range_fill

_GEN_SELECT_EXT = (
    _DIRECT_SHORT_EXT
    + r"""
static __aicore__ inline void ubd16_select_ties_by_min_idx(
    __ubuf__ float *vals,
    __ubuf__ int32_t *idxs,
    __ubuf__ int32_t *out_pos,
    __ubuf__ uint16_t *hist,
    int32_t count,
    uint32_t ord_kth,
    int32_t wr_base,
    int32_t need) {
    // Find the need-th smallest non-negative int32 idx among entries with ubd16_to_ord(vals[j]) == ord_kth
    // using 4-pass 8-bit MSB radix selection (O(N), bit-exact ascending key-index tie-break) and emit positions j.
    uint32_t prefix = 0u;
    int32_t rem = need;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        for (int32_t b = 0; b < 256; ++b) hist[b] = 0;
        uint32_t mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int32_t j = 0; j < count; ++j) {
            int32_t id = idxs[j];
            if (id >= 0 && ubd16_to_ord(vals[j]) == ord_kth) {
                uint32_t u = static_cast<uint32_t>(id);
                if ((u & mask) == prefix) {
                    uint32_t byte_v = (u >> shift) & 255u;
                    hist[byte_v] += 1;
                }
            }
        }
        uint32_t chosen = 0u;
        for (int32_t b = 0; b < 256; ++b) {
            int32_t c = static_cast<int32_t>(hist[b]);
            if (c >= rem) {
                chosen = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        prefix |= (chosen << shift);
    }
    int32_t kth_id = static_cast<int32_t>(prefix);
    int32_t wr = wr_base;
    int32_t lim = wr_base + need;
    for (int32_t j = 0; j < count; ++j) {
        int32_t id = idxs[j];
        if (id >= 0 && id <= kth_id && ubd16_to_ord(vals[j]) == ord_kth) {
            if (wr < lim) {
                out_pos[wr] = j;
                ++wr;
            }
        }
    }
}

extern "C" __aicore__ __attribute__((always_inline))
void ubd16_select_exact_kv(__ubuf__ float *scores, __ubuf__ int32_t *out_idx,
                           __ubuf__ int32_t *band, __ubuf__ uint16_t *hist,
                           __ubuf__ float *tv, __ubuf__ int32_t *ti,
                           __ubuf__ int32_t *hint_box,
                           int32_t vis, int32_t topk) {
    // Assumes vis > topk; emits exact local indices in [0, vis) into out_idx[0..topk).
    int32_t hint = hint_box[0];
    int32_t origin = 0, b = 0;
    int32_t rank = vis - topk + 1;
    int32_t ok = ubv2_find_15bit_bucket(scores, hist, vis, rank, hint, origin, b);
    if (!ok) {
        for (int32_t j = 0; j < topk; ++j) out_idx[j] = j;
        pipe_barrier(PIPE_ALL);
        return;
    }
    int32_t code15 = origin + b;
    int32_t nh = code15 - 128;
    if (nh < 1) nh = 1;
    if (nh + 255 >= 32767) nh = 32766 - 255;
    hint_box[0] = nh;

    auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(scores);
    if (code15 >= 0x4000) ubv2_sub7_hist_vf<true>(hist, score_words, vis, static_cast<uint16_t>(code15));
    else ubv2_sub7_hist_vf<false>(hist, score_words, vis, static_cast<uint16_t>(code15));
    pipe_barrier(PIPE_ALL);

    int32_t b2 = 1, lim2 = 128;
    while (b2 < lim2) {
        int32_t m = (b2 + lim2) / 2;
        if (hist[m] >= rank) lim2 = m;
        else b2 = m + 1;
    }
    uint32_t code22 = (static_cast<uint32_t>(code15) << 7) + static_cast<uint32_t>(b2 - 1);
    float f_min = ubd16_from_ord(code22 << 10);
    float f_max = ubd16_from_ord((code22 << 10) | 0x3FFu);

    int32_t done = 0;
    if (hist[b2 - 1] == vis - topk && f_min != 0.0f) {
        ubv2_emit_idx_vf<true, true>(out_idx, scores, out_idx, static_cast<uint32_t>(vis), f_min);
        pipe_barrier(PIPE_ALL);
        int32_t ns1 = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        if (ns1 == topk) done = 1;
    }

    if (!done) {
        ubv2_emit_idx_vf<true, false>(out_idx, scores, out_idx, static_cast<uint32_t>(vis), f_max);
        pipe_barrier(PIPE_ALL);
        int32_t ns = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        int32_t need = topk - ns;
        if (need > 0) {
            int32_t nb_est = static_cast<int32_t>(hist[b2]) - static_cast<int32_t>(hist[b2 - 1]);
            int32_t used_sort = 0;
            if (nb_est <= 512 && f_min != 0.0f && f_max != 0.0f) {
                ubv2_emit_band_pos_vf(band, scores, static_cast<uint32_t>(vis), f_min, f_max);
                pipe_barrier(PIPE_ALL);
                int32_t nb = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
                if (nb <= 512 && nb >= need) {
                    for (int32_t i = 0; i < nb; ++i) {
                        int32_t id = band[i];
                        float v = scores[id];
                        int32_t j = i;
                        while (j > 0 && (tv[j - 1] < v || (tv[j - 1] == v && ti[j - 1] > id))) {
                            tv[j] = tv[j - 1];
                            ti[j] = ti[j - 1];
                            --j;
                        }
                        tv[j] = v;
                        ti[j] = id;
                    }
                    for (int32_t p = 0; p < need; ++p) out_idx[ns + p] = ti[p];
                    used_sort = 1;
                }
            }
            if (!used_sort) {
                auto *h10 = reinterpret_cast<__ubuf__ uint16_t *>(band);
                for (int32_t i = 0; i < 1024; ++i) h10[i] = 0;
                uint32_t base_ord = code22 << 10;
                for (int32_t j = 0; j < vis; ++j) {
                    float v = scores[j];
                    if (v >= f_min && v <= f_max) {
                        uint32_t o = ubd16_to_ord(v);
                        uint32_t sub = (o >= base_ord) ? (o - base_ord) : 0u;
                        if (sub > 1023u) sub = 1023u;
                        h10[sub] += 1;
                    }
                }
                int32_t acc = 0;
                uint32_t kth_sub = 0;
                int32_t above_cnt = 0;
                for (int32_t s = 1023; s >= 0; --s) {
                    int32_t c = static_cast<int32_t>(h10[s]);
                    if (acc + c >= need) {
                        kth_sub = static_cast<uint32_t>(s);
                        above_cnt = acc;
                        break;
                    }
                    acc += c;
                }
                uint32_t ord_kth = base_ord + kth_sub;
                int32_t wr_gt = ns;
                int32_t wr_eq = ns + above_cnt;
                int32_t eq_rem = need - above_cnt;
                for (int32_t j = 0; j < vis; ++j) {
                    float v = scores[j];
                    if (v >= f_min && v <= f_max) {
                        uint32_t o = ubd16_to_ord(v);
                        if (o > ord_kth) {
                            if (wr_gt < ns + above_cnt) out_idx[wr_gt++] = j;
                        } else if (o == ord_kth && eq_rem > 0) {
                            out_idx[wr_eq++] = j;
                            --eq_rem;
                        }
                    }
                }
            }
        }
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubd16_merge_pairs(__ubuf__ float *vals, __ubuf__ int32_t *idxs,
                       __ubuf__ int32_t *out_pos,
                       __ubuf__ int32_t *band, __ubuf__ uint16_t *hist,
                       __ubuf__ float *tv, __ubuf__ int32_t *ti,
                       int32_t count, int32_t topk, int32_t has_neg) {
    // Emit selected positions in [0, valid) (or -1 for padding) into out_pos[0..topk);
    // caller gathers idxs[pos] and vals[pos] in 256-thread SIMT.
    int32_t valid = count;
    if (has_neg) {
        valid = 0;
        for (int32_t j = 0; j < count; ++j) {
            int32_t id = idxs[j];
            if (id >= 0) {
                if (valid != j) {
                    vals[valid] = vals[j];
                    idxs[valid] = id;
                }
                ++valid;
            }
        }
    }
    if (valid <= topk) {
        for (int32_t j = 0; j < valid; ++j) out_pos[j] = j;
        for (int32_t j = valid; j < topk; ++j) out_pos[j] = -1;
        pipe_barrier(PIPE_ALL);
        return;
    }

    int32_t origin = 0, b = 0;
    int32_t rank = valid - topk + 1;
    int32_t ok = ubv2_find_15bit_bucket(vals, hist, valid, rank, -1, origin, b);
    if (!ok) {
        uint32_t ord0 = ubd16_to_ord(vals[0]);
        ubd16_select_ties_by_min_idx(vals, idxs, out_pos, hist, valid, ord0, 0, topk);
        pipe_barrier(PIPE_ALL);
        return;
    }

    int32_t code15 = origin + b;
    auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(vals);
    if (code15 >= 0x4000) ubv2_sub7_hist_vf<true>(hist, score_words, valid, static_cast<uint16_t>(code15));
    else ubv2_sub7_hist_vf<false>(hist, score_words, valid, static_cast<uint16_t>(code15));
    pipe_barrier(PIPE_ALL);

    int32_t b2 = 1, lim2 = 128;
    while (b2 < lim2) {
        int32_t m = (b2 + lim2) / 2;
        if (hist[m] >= rank) lim2 = m;
        else b2 = m + 1;
    }
    uint32_t code22 = (static_cast<uint32_t>(code15) << 7) + static_cast<uint32_t>(b2 - 1);
    float f_min = ubd16_from_ord(code22 << 10);
    float f_max = ubd16_from_ord((code22 << 10) | 0x3FFu);

    if (hist[b2 - 1] == valid - topk && f_min != 0.0f) {
        ubv2_emit_idx_vf<true, true>(out_pos, vals, out_pos, static_cast<uint32_t>(valid), f_min);
        pipe_barrier(PIPE_ALL);
        int32_t ns1 = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        if (ns1 == topk) {
            pipe_barrier(PIPE_ALL);
            return;
        }
    }

    ubv2_emit_idx_vf<true, false>(out_pos, vals, out_pos, static_cast<uint32_t>(valid), f_max);
    pipe_barrier(PIPE_ALL);
    int32_t ns = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
    int32_t need = topk - ns;
    if (need <= 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    int32_t nb_est = static_cast<int32_t>(hist[b2]) - static_cast<int32_t>(hist[b2 - 1]);
    if (nb_est <= 512 && f_min != 0.0f && f_max != 0.0f) {
        ubv2_emit_band_pos_vf(band, vals, static_cast<uint32_t>(valid), f_min, f_max);
        pipe_barrier(PIPE_ALL);
        int32_t nb = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        if (nb <= 512 && nb >= need) {
            for (int32_t i = 0; i < nb; ++i) {
                int32_t pos = band[i];
                float v = vals[pos];
                int32_t id = idxs[pos];
                int32_t j = i;
                while (j > 0 && (tv[j - 1] < v || (tv[j - 1] == v && idxs[ti[j - 1]] > id))) {
                    tv[j] = tv[j - 1];
                    ti[j] = ti[j - 1];
                    --j;
                }
                tv[j] = v;
                ti[j] = pos;
            }
            for (int32_t p = 0; p < need; ++p) out_pos[ns + p] = ti[p];
            pipe_barrier(PIPE_ALL);
            return;
        }
    }

    auto *h10 = reinterpret_cast<__ubuf__ uint16_t *>(band);
    for (int32_t i = 0; i < 1024; ++i) h10[i] = 0;
    uint32_t base_ord = code22 << 10;
    for (int32_t j = 0; j < valid; ++j) {
        float v = vals[j];
        if (v >= f_min && v <= f_max) {
            uint32_t o = ubd16_to_ord(v);
            uint32_t sub = (o >= base_ord) ? (o - base_ord) : 0u;
            if (sub > 1023u) sub = 1023u;
            h10[sub] += 1;
        }
    }
    int32_t acc = 0;
    uint32_t kth_sub = 0;
    int32_t above_cnt = 0;
    int32_t eq_total = 0;
    for (int32_t s = 1023; s >= 0; --s) {
        int32_t c = static_cast<int32_t>(h10[s]);
        if (acc + c >= need) {
            kth_sub = static_cast<uint32_t>(s);
            above_cnt = acc;
            eq_total = c;
            break;
        }
        acc += c;
    }
    uint32_t ord_kth = base_ord + kth_sub;
    int32_t wr_gt = ns;
    for (int32_t j = 0; j < valid; ++j) {
        float v = vals[j];
        if (v >= f_min && v <= f_max) {
            uint32_t o = ubd16_to_ord(v);
            if (o > ord_kth && wr_gt < ns + above_cnt) {
                out_pos[wr_gt++] = j;
            }
        }
    }
    int32_t eq_rem = need - above_cnt;
    if (eq_rem > 0) {
        if (eq_total <= eq_rem) {
            int32_t wr_eq = ns + above_cnt;
            for (int32_t j = 0; j < valid; ++j) {
                if (ubd16_to_ord(vals[j]) == ord_kth && wr_eq < topk) {
                    out_pos[wr_eq++] = j;
                }
            }
        } else {
            ubd16_select_ties_by_min_idx(vals, idxs, out_pos, hist, valid, ord_kth, ns + above_cnt, eq_rem);
        }
    }
    pipe_barrier(PIPE_ALL);
}
"""
)


@tla.extern(source=_GEN_SELECT_EXT)
def ubd16_select_exact_kv(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tv: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    ti: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hint_box: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    vis: tla.Int32,
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_GEN_SELECT_EXT)
def ubd16_merge_pairs(
    vals: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    idxs: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    out_pos: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tv: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    ti: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    count: tla.Int32,
    topk: tla.Int32,
    has_neg: tla.Int32,
) -> None: ...


@tla.kernel
def li_chunk_topk_kv(
    q: tla.Tensor,  # [q_tiles * head_chunks * tile_m, head_dim] row-major, fp16/bf16
    k: tla.Tensor,  # [s2_buf, head_dim] row-major, fp16/bf16 (s2_buf >= 128)
    w: tla.Tensor,  # [q_tiles * 2 * n_head] row-major, fp16/bf16
    out_idx: tla.Tensor,  # [rows * k_splits * k_loc] i32
    out_val: tla.Tensor,  # [rows * k_splits * k_loc] f32 (or dummy when write_val=False)
    rows: tla.Int32,
    s2: tla.Int32,
    vis_offset: tla.Int32,
    k_base_global: tla.Int32,
    k_chunk: tla.Int32,
    k_splits: tla.Int32,
    q_tiles: tla.Int32,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    k_loc: tla.Constexpr[int],
    is_causal: tla.Constexpr[bool],
    write_val: tla.Constexpr[bool],
) -> None:
    """Generalized 2D (Split-Q x Split-K) Cube+Vector exact in-UB TopK kernel.

    tile_rows = 2 (1 row per AIV), hc_heads = min(n_head, 64), head_chunks = n_head // hc_heads,
    d_step = min(head_dim, 128), d_chunks = head_dim // d_step.
    For head_chunks == 2 (n_head == 128), Q is pre-grouped per tile as [q_tiles, 2(hc), 128(2*64), head_dim]
    so every (qt, hc) slice is a single contiguous [tile_m, head_dim] matrix for exact zN fractal loading.
    """
    slab = tla.allocate(51904, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    kblock = 128
    hc_heads = 64 if n_head > 64 else n_head
    head_chunks = n_head // hc_heads
    d_step = 128 if head_dim > 128 else head_dim
    d_chunks = head_dim // d_step
    tile_m = 2 * hc_heads
    half_m = hc_heads

    # L1 holds all Q chunks for the 2 rows in this tile: up to 2 * 128 * 256 * 2B = 128 KiB << 512 KiB.
    l1_q = tla.allocate(head_chunks * d_chunks * tile_m * d_step, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * d_step, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(d_step * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )

    raw_ub = (tla.recast_ptr(slab + 0, dtype=tla.Float32), tla.recast_ptr(slab + 8192, dtype=tla.Float32))
    scores_p = tla.recast_ptr(slab + 16384, dtype=tla.Float32)
    out_i_p = tla.recast_ptr(slab + 32768, dtype=tla.Int32)
    out_v_p = tla.recast_ptr(slab + 40960, dtype=tla.Float32)
    band_p = tla.recast_ptr(slab + 49152, dtype=tla.Int32)
    w_ub = tla.recast_ptr(slab + 50176, dtype=tla.Float32)
    w_in = tla.recast_ptr(slab + 50432, dtype=w.ptr.dtype)
    hist_p = tla.recast_ptr(slab + 50560, dtype=tla.UInt16)
    tv_p = tla.recast_ptr(slab + 50816, dtype=tla.Float32)
    ti_p = tla.recast_ptr(slab + 51328, dtype=tla.Int32)
    hint_p = tla.recast_ptr(slab + 51840, dtype=tla.Int32)

    scores_t = tla.make_tensor(scores_p, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    hint_t = tla.make_tensor(hint_p, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))

    m_l1q = tla.mutex(resource="gn_l1q", id=0)
    m_l1k = (tla.mutex(resource="gn_l1k0", id=1), tla.mutex(resource="gn_l1k1", id=2))
    m_l0q = tla.mutex(resource="gn_l0q", id=3)
    m_l0k = (tla.mutex(resource="gn_l0k0", id=4), tla.mutex(resource="gn_l0k1", id=5))
    m_l0c = (tla.mutex(resource="gn_l0c0", id=6), tla.mutex(resource="gn_l0c1", id=10))
    m_w = tla.mutex(resource="gn_w", id=7)

    ready = (tla.cross_flag("gn_r0", mode=4), tla.cross_flag("gn_r1", mode=4))
    free = (tla.cross_flag("gn_f0", mode=4), tla.cross_flag("gn_f1", mode=4))

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock), tla.make_stride(kblock, 1), layoutTag=tla.arch.RowMajor
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    total_tasks = q_tiles * k_splits

    with tla.cube():
        blk = tla.arch.block_idx()
        bnum = tla.arch.block_num()
        gm_q_blk_l = tla.make_layout(
            tla.make_shape(tile_m, d_step),
            tla.make_stride(head_dim, 1),
            layoutTag=tla.arch.RowMajor,
        )
        gm_k_l = tla.make_layout(
            tla.make_shape(d_step, kblock),
            tla.make_stride(1, head_dim),
            layoutTag=tla.arch.ColumnMajor,
        )
        q_ref_c = tla.make_tensor(
            q.ptr,
            tla.make_layout(
                tla.make_shape(tile_m, d_step),
                tla.make_stride(d_step, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )

        for tid_c in tla.range(blk, total_tasks, bnum):
            qt_raw_c = tid_c // k_splits
            ks_c = tid_c - qt_raw_c * k_splits
            qt_c = (q_tiles - 1 - qt_raw_c) if tla.const_expr(is_causal) else qt_raw_c
            row_base_c = qt_c * 2
            k_start_c = ks_c * k_chunk
            k_end_c = k_start_c + k_chunk
            if k_end_c > s2:
                k_end_c = s2
            vis_max_c = (vis_offset + row_base_c + 2) if tla.const_expr(is_causal) else (k_base_global + s2)
            loc_vis_max_c = vis_max_c - (k_base_global + k_start_c)
            if loc_vis_max_c < 0:
                loc_vis_max_c = tla.Int32(0)
            k_len_c = k_end_c - k_start_c
            if loc_vis_max_c > k_len_c:
                loc_vis_max_c = k_len_c

            if loc_vis_max_c > 0:
                m_l1q.lock(pipe=tla.pipes.MTE2)
                for hc_load in tla.range_constexpr(0, head_chunks, 1):
                    for dc_load in tla.range_constexpr(0, d_chunks, 1):
                        blk_off = (hc_load * d_chunks + dc_load) * tile_m * d_step
                        gm_q_sub = tla.make_tensor(
                            q.ptr
                            + (qt_c.to(tla.Int64) * tla.Int64(head_chunks) + tla.Int64(hc_load))
                            * tla.Int64(tile_m * head_dim)
                            + tla.Int64(dc_load * d_step),
                            gm_q_blk_l,
                        )
                        l1_q_dst = tla.make_tensor_like(l1_q + blk_off, gm_q_sub, tla.arch.zN)
                        tla.copy(l1_q_dst, gm_q_sub)
                m_l1q.unlock(pipe=tla.pipes.MTE2)
                l1_q_once = tla.make_tensor_like(l1_q, q_ref_c, tla.arch.zN)
                l0_q_once = tla.make_tensor_like(l0_q, l1_q_once, tla.arch.zN)
                if tla.const_expr(head_chunks == 1 and d_chunks == 1):
                    m_l1q.lock(pipe=tla.pipes.MTE1)
                    m_l0q.lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_q_once, l1_q_once)
                    m_l0q.unlock(pipe=tla.pipes.MTE1)
                    m_l1q.unlock(pipe=tla.pipes.MTE1)

                nkb_c = (loc_vis_max_c + kblock - 1) // kblock
                n_full_c = loc_vis_max_c // kblock
                n_pairs_c = (n_full_c + 1) // 2

                for pair_c in tla.range(0, n_pairs_c, 1):
                    for slot_c in (0, 1):
                        kb_c = pair_c * 2 + slot_c
                        if slot_c == 0 or kb_c < n_full_c:
                            k_gm_row = k_start_c + kb_c * kblock
                            for hc_c in tla.range_constexpr(0, head_chunks, 1):
                                m_l0c[slot_c].lock(pipe=tla.pipes.CUBE)
                                for dc_c in tla.range_constexpr(0, d_chunks, 1):
                                    if tla.const_expr(not (head_chunks == 1 and d_chunks == 1)):
                                        blk_off_c = (hc_c * d_chunks + dc_c) * tile_m * d_step
                                        l1_q_src = tla.make_tensor_like(l1_q + blk_off_c, q_ref_c, tla.arch.zN)
                                        l0_q_t = tla.make_tensor_like(l0_q, l1_q_src, tla.arch.zN)
                                        m_l1q.lock(pipe=tla.pipes.MTE1)
                                        m_l0q.lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q_t, l1_q_src)
                                        m_l0q.unlock(pipe=tla.pipes.MTE1)
                                        m_l1q.unlock(pipe=tla.pipes.MTE1)

                                    gm_k_c = tla.make_tensor(
                                        k.ptr + k_gm_row.to(tla.Int64) * tla.Int64(head_dim) + tla.Int64(dc_c * d_step),
                                        gm_k_l,
                                    )
                                    l1_k_t = tla.make_tensor_like(l1_k[slot_c], gm_k_c, tla.arch.nZ)
                                    m_l1k[slot_c].lock(pipe=tla.pipes.MTE2)
                                    tla.copy(l1_k_t, gm_k_c)
                                    m_l1k[slot_c].unlock(pipe=tla.pipes.MTE2)
                                    l0_k_t = tla.make_tensor_like(l0_k[slot_c], l1_k_t, tla.arch.nZ)
                                    m_l1k[slot_c].lock(pipe=tla.pipes.MTE1)
                                    m_l0k[slot_c].lock(pipe=tla.pipes.MTE1)
                                    tla.copy(l0_k_t, l1_k_t)
                                    m_l0k[slot_c].unlock(pipe=tla.pipes.MTE1)
                                    m_l1k[slot_c].unlock(pipe=tla.pipes.MTE1)

                                    m_l0q.lock(pipe=tla.pipes.CUBE)
                                    m_l0k[slot_c].lock(pipe=tla.pipes.CUBE)
                                    if tla.const_expr(head_chunks == 1 and d_chunks == 1):
                                        tla.mmad(c_t[slot_c], l0_q_once, l0_k_t, init_c=True)
                                    else:
                                        tla.mmad(c_t[slot_c], l0_q_t, l0_k_t, init_c=(dc_c == 0))
                                    m_l0k[slot_c].unlock(pipe=tla.pipes.CUBE)
                                    m_l0q.unlock(pipe=tla.pipes.CUBE)
                                m_l0c[slot_c].unlock(pipe=tla.pipes.CUBE)

                                tla.cross_core_wait_flag(free[slot_c], tla.pipes.FIX, aiv_id=0)
                                tla.cross_core_wait_flag(free[slot_c], tla.pipes.FIX, aiv_id=1)
                                raw_t_c = tla.make_tensor(raw_ub[slot_c], raw_layout)
                                m_l0c[slot_c].lock(pipe=tla.pipes.FIX)
                                tla.copy(
                                    raw_t_c,
                                    c_t[slot_c],
                                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                                )
                                m_l0c[slot_c].unlock(pipe=tla.pipes.FIX)
                                tla.cross_core_set_flag(ready[slot_c], tla.pipes.FIX, aiv_id=0)
                                tla.cross_core_set_flag(ready[slot_c], tla.pipes.FIX, aiv_id=1)

                if nkb_c > n_full_c:
                    k_gm_tail = k_start_c + loc_vis_max_c - kblock
                    if k_gm_tail < 0:
                        k_gm_tail = tla.Int32(0)
                    for hc_ct in tla.range_constexpr(0, head_chunks, 1):
                        m_l0c[0].lock(pipe=tla.pipes.CUBE)
                        for dc_ct in tla.range_constexpr(0, d_chunks, 1):
                            if tla.const_expr(not (head_chunks == 1 and d_chunks == 1)):
                                blk_off_ct = (hc_ct * d_chunks + dc_ct) * tile_m * d_step
                                l1_q_srct = tla.make_tensor_like(l1_q + blk_off_ct, q_ref_c, tla.arch.zN)
                                l0_q_tt = tla.make_tensor_like(l0_q, l1_q_srct, tla.arch.zN)
                                m_l1q.lock(pipe=tla.pipes.MTE1)
                                m_l0q.lock(pipe=tla.pipes.MTE1)
                                tla.copy(l0_q_tt, l1_q_srct)
                                m_l0q.unlock(pipe=tla.pipes.MTE1)
                                m_l1q.unlock(pipe=tla.pipes.MTE1)

                            gm_k_ct = tla.make_tensor(
                                k.ptr + k_gm_tail.to(tla.Int64) * tla.Int64(head_dim) + tla.Int64(dc_ct * d_step),
                                gm_k_l,
                            )
                            l1_k_tt = tla.make_tensor_like(l1_k[0], gm_k_ct, tla.arch.nZ)
                            m_l1k[0].lock(pipe=tla.pipes.MTE2)
                            tla.copy(l1_k_tt, gm_k_ct)
                            m_l1k[0].unlock(pipe=tla.pipes.MTE2)
                            l0_k_tt = tla.make_tensor_like(l0_k[0], l1_k_tt, tla.arch.nZ)
                            m_l1k[0].lock(pipe=tla.pipes.MTE1)
                            m_l0k[0].lock(pipe=tla.pipes.MTE1)
                            tla.copy(l0_k_tt, l1_k_tt)
                            m_l0k[0].unlock(pipe=tla.pipes.MTE1)
                            m_l1k[0].unlock(pipe=tla.pipes.MTE1)

                            m_l0q.lock(pipe=tla.pipes.CUBE)
                            m_l0k[0].lock(pipe=tla.pipes.CUBE)
                            if tla.const_expr(head_chunks == 1 and d_chunks == 1):
                                tla.mmad(c_t[0], l0_q_once, l0_k_tt, init_c=True)
                            else:
                                tla.mmad(c_t[0], l0_q_tt, l0_k_tt, init_c=(dc_ct == 0))
                            m_l0k[0].unlock(pipe=tla.pipes.CUBE)
                            m_l0q.unlock(pipe=tla.pipes.CUBE)
                        m_l0c[0].unlock(pipe=tla.pipes.CUBE)

                        tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=1)
                        raw_t_ct = tla.make_tensor(raw_ub[0], raw_layout)
                        m_l0c[0].lock(pipe=tla.pipes.FIX)
                        tla.copy(
                            raw_t_ct,
                            c_t[0],
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                        )
                        m_l0c[0].unlock(pipe=tla.pipes.FIX)
                        tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        blk_v = tla.arch.block_idx()
        bnum_v = tla.arch.block_num()
        sub_id = tla.arch.sub_block_idx()
        hint_t[0] = -1
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        out_i_t = tla.make_tensor(out_i_p, tla.make_layout(tla.make_shape(k_loc), tla.make_stride(1)))
        out_v_t = tla.make_tensor(out_v_p, tla.make_layout(tla.make_shape(k_loc), tla.make_stride(1)))
        tmp_sc = tla.make_tensor(tv_p, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))

        for tid_v in tla.range(blk_v, total_tasks, bnum_v):
            qt_raw_v = tid_v // k_splits
            ks_v = tid_v - qt_raw_v * k_splits
            qt_v = (q_tiles - 1 - qt_raw_v) if tla.const_expr(is_causal) else qt_raw_v
            row_base_v = qt_v * 2
            row_v = row_base_v + sub_id
            k_start_v = ks_v * k_chunk
            k_end_v = k_start_v + k_chunk
            if k_end_v > s2:
                k_end_v = s2
            k_len_v = k_end_v - k_start_v
            vis_max_v = (vis_offset + row_base_v + 2) if tla.const_expr(is_causal) else (k_base_global + s2)
            loc_vis_max_v = vis_max_v - (k_base_global + k_start_v)
            if loc_vis_max_v < 0:
                loc_vis_max_v = tla.Int32(0)
            if loc_vis_max_v > k_len_v:
                loc_vis_max_v = k_len_v

            vis_row = (vis_offset + row_v + 1) if tla.const_expr(is_causal) else (k_base_global + s2)
            loc_vis_row = vis_row - (k_base_global + k_start_v)
            if loc_vis_row < 0:
                loc_vis_row = tla.Int32(0)
            if loc_vis_row > k_len_v:
                loc_vis_row = k_len_v

            if loc_vis_max_v > 0:
                w_in_t = tla.make_tensor(w_in, tla.make_layout(tla.make_shape(n_head), tla.make_stride(1)))
                gm_w = tla.make_tensor(
                    w.ptr + row_v.to(tla.Int64) * tla.Int64(n_head),
                    tla.make_layout(tla.make_shape(n_head), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                )
                m_w.lock(pipe=tla.pipes.MTE2)
                tla.copy(w_in_t, gm_w)
                m_w.unlock(pipe=tla.pipes.MTE2)
                m_w.lock(pipe=tla.pipes.VECTOR)
                w_f32_1d = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(n_head), tla.make_stride(1)))
                if tla.const_expr(n_head == 128 and w.ptr.dtype == tla.BFloat16):
                    li_widen_key_bf16(w_ub, w_in)
                elif tla.const_expr(n_head == 128 and w.ptr.dtype == tla.Float16):
                    li_widen_key_fp16(w_ub, w_in)
                else:
                    with tla.vec.func(mode="simt", thread_block_dim=128):
                        tw = tla.arch.thread_idx()[0]
                        if tw < n_head:
                            w_f32_1d[tw] = w_in_t[tw].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)
                m_w.unlock(pipe=tla.pipes.VECTOR)
                w_2d = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(1, n_head), tla.make_stride(n_head, 1)))

                nkb_v = (loc_vis_max_v + kblock - 1) // kblock
                n_full_v = loc_vis_max_v // kblock
                n_pairs_v = (n_full_v + 1) // 2
                half_hc = hc_heads // 2

                for pair_v in tla.range(0, n_pairs_v, 1):
                    for slot_v in (0, 1):
                        kb_v = pair_v * 2 + slot_v
                        if slot_v == 0 or kb_v < n_full_v:
                            for hc_v in tla.range_constexpr(0, head_chunks, 1):
                                tla.cross_core_wait_flag(ready[slot_v], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_wait_flag(ready[slot_v], tla.pipes.VECTOR, aiv_id=1)
                                raw_view_v = tla.make_tensor(
                                    raw_ub[slot_v],
                                    tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                                )
                                with tla.vec.func(mode="simd"):
                                    zero_fv = tla.full(0.0, tla.Float32)
                                    mask64_v, _ = tla.update_mask(64, tla.Float32)
                                    if tla.const_expr(hc_v == 0):
                                        lo0 = tla.full(0.0, tla.Float32)
                                        hi0 = tla.full(0.0, tla.Float32)
                                    else:
                                        lo0 = tla.tile_view(
                                            scores_t, tla.make_shape(64), tla.make_coord(kb_v * 2)
                                        ).load()
                                        hi0 = tla.tile_view(
                                            scores_t, tla.make_shape(64), tla.make_coord(kb_v * 2 + 1)
                                        ).load()
                                    lo1 = tla.full(0.0, tla.Float32)
                                    hi1 = tla.full(0.0, tla.Float32)
                                    for hd_v in tla.range(0, half_hc, 1):
                                        h_idx0 = hc_v * hc_heads + hd_v
                                        w0 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(0, h_idx0)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        c0 = hd_v * 2
                                        lo0 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_v, tla.make_shape(64), tla.make_coord(c0)
                                                ).load(),
                                                zero_fv,
                                            ),
                                            w0,
                                            lo0,
                                        )
                                        hi0 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_v, tla.make_shape(64), tla.make_coord(c0 + 1)
                                                ).load(),
                                                zero_fv,
                                            ),
                                            w0,
                                            hi0,
                                        )
                                        hd2 = hd_v + half_hc
                                        h_idx1 = hc_v * hc_heads + hd2
                                        w1 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(0, h_idx1)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        c1 = hd2 * 2
                                        lo1 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_v, tla.make_shape(64), tla.make_coord(c1)
                                                ).load(),
                                                zero_fv,
                                            ),
                                            w1,
                                            lo1,
                                        )
                                        hi1 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_v, tla.make_shape(64), tla.make_coord(c1 + 1)
                                                ).load(),
                                                zero_fv,
                                            ),
                                            w1,
                                            hi1,
                                        )
                                    lo0 = tla.add(lo0, lo1, mask=mask64_v)
                                    hi0 = tla.add(hi0, hi1, mask=mask64_v)
                                    tla.tile_view(scores_t, tla.make_shape(64), tla.make_coord(kb_v * 2)).store(
                                        lo0, mask=mask64_v
                                    )
                                    tla.tile_view(scores_t, tla.make_shape(64), tla.make_coord(kb_v * 2 + 1)).store(
                                        hi0, mask=mask64_v
                                    )
                                tla.cross_core_set_flag(free[slot_v], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_set_flag(free[slot_v], tla.pipes.VECTOR, aiv_id=1)

                if nkb_v > n_full_v:
                    for hc_vt in tla.range_constexpr(0, head_chunks, 1):
                        tla.cross_core_wait_flag(ready[0], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_wait_flag(ready[0], tla.pipes.VECTOR, aiv_id=1)
                        raw_view_vt = tla.make_tensor(
                            raw_ub[0],
                            tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                        )
                        with tla.vec.func(mode="simd"):
                            zero_fvt = tla.full(0.0, tla.Float32)
                            mask64_vt, _ = tla.update_mask(64, tla.Float32)
                            if tla.const_expr(hc_vt == 0):
                                lo0_t = tla.full(0.0, tla.Float32)
                                hi0_t = tla.full(0.0, tla.Float32)
                            else:
                                lo0_t = tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(0)).load()
                                hi0_t = tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(1)).load()
                            lo1_t = tla.full(0.0, tla.Float32)
                            hi1_t = tla.full(0.0, tla.Float32)
                            for hd_vt in tla.range(0, half_hc, 1):
                                h_idx0t = hc_vt * hc_heads + hd_vt
                                w0_t = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(0, h_idx0t)).load(
                                    params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                )
                                c0_t = hd_vt * 2
                                lo0_t = li_fma(
                                    tla.max(
                                        tla.tile_view(raw_view_vt, tla.make_shape(64), tla.make_coord(c0_t)).load(),
                                        zero_fvt,
                                    ),
                                    w0_t,
                                    lo0_t,
                                )
                                hi0_t = li_fma(
                                    tla.max(
                                        tla.tile_view(raw_view_vt, tla.make_shape(64), tla.make_coord(c0_t + 1)).load(),
                                        zero_fvt,
                                    ),
                                    w0_t,
                                    hi0_t,
                                )
                                hd2_t = hd_vt + half_hc
                                h_idx1t = hc_vt * hc_heads + hd2_t
                                w1_t = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(0, h_idx1t)).load(
                                    params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                )
                                c1_t = hd2_t * 2
                                lo1_t = li_fma(
                                    tla.max(
                                        tla.tile_view(raw_view_vt, tla.make_shape(64), tla.make_coord(c1_t)).load(),
                                        zero_fvt,
                                    ),
                                    w1_t,
                                    lo1_t,
                                )
                                hi1_t = li_fma(
                                    tla.max(
                                        tla.tile_view(raw_view_vt, tla.make_shape(64), tla.make_coord(c1_t + 1)).load(),
                                        zero_fvt,
                                    ),
                                    w1_t,
                                    hi1_t,
                                )
                            lo0_t = tla.add(lo0_t, lo1_t, mask=mask64_vt)
                            hi0_t = tla.add(hi0_t, hi1_t, mask=mask64_vt)
                            tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(0)).store(lo0_t, mask=mask64_vt)
                            tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(1)).store(hi0_t, mask=mask64_vt)
                        tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=1)

                    tla.pipe_barrier(tla.pipes.ALL)
                    k_tail_start = n_full_v * kblock
                    rem_k = loc_vis_max_v - k_tail_start
                    k_gm_row_v = k_start_v + loc_vis_max_v - kblock
                    if k_gm_row_v < 0:
                        k_gm_row_v = tla.Int32(0)
                    src_off = k_start_v + k_tail_start - k_gm_row_v
                    for jk in tla.range(0, rem_k, 1):
                        scores_t[k_tail_start + jk] = tmp_sc[src_off + jk]
                    tla.pipe_barrier(tla.pipes.ALL)

            if row_v < rows:
                tla.pipe_barrier(tla.pipes.ALL)
                base_g = k_base_global + k_start_v
                if loc_vis_row <= k_loc:
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        tp0 = tla.arch.thread_idx()[0]
                        for p0 in tla.range(tp0, k_loc, 256):
                            if p0 < loc_vis_row:
                                out_i_t[p0] = base_g + p0
                                if tla.const_expr(write_val):
                                    out_v_t[p0] = scores_t[p0]
                            else:
                                out_i_t[p0] = tla.Int32(-1)
                                if tla.const_expr(write_val):
                                    out_v_t[p0] = tla.Float32(float("-inf"))
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    ubd16_select_exact_kv(
                        scores_p,
                        out_i_p,
                        band_p,
                        hist_p,
                        tv_p,
                        ti_p,
                        hint_p,
                        loc_vis_row,
                        tla.Int32(k_loc),
                    )
                    if tla.const_expr(write_val) or base_g != 0:
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            tp1 = tla.arch.thread_idx()[0]
                            for p1 in tla.range(tp1, k_loc, 256):
                                loc1 = out_i_t[p1]
                                if tla.const_expr(write_val):
                                    out_v_t[p1] = scores_t[loc1]
                                out_i_t[p1] = base_g + loc1
                        tla.pipe_barrier(tla.pipes.ALL)
                out_off = (row_v.to(tla.Int64) * k_splits.to(tla.Int64) + ks_v.to(tla.Int64)) * tla.Int64(k_loc)
                gm_oi = tla.make_tensor(
                    out_idx.ptr + out_off,
                    tla.make_layout(tla.make_shape(k_loc), tla.make_stride(1)),
                )
                if tla.const_expr(k_loc % 8 == 0):
                    tla.copy(gm_oi, out_i_t)
                    if tla.const_expr(write_val):
                        gm_ov = tla.make_tensor(
                            out_val.ptr + out_off,
                            tla.make_layout(tla.make_shape(k_loc), tla.make_stride(1)),
                        )
                        tla.copy(gm_ov, out_v_t)
                else:
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        tw_o = tla.arch.thread_idx()[0]
                        for c_o in tla.range(tw_o, k_loc, 256):
                            gm_oi[c_o] = out_i_t[c_o]
                    if tla.const_expr(write_val):
                        gm_ov_s = tla.make_tensor(
                            out_val.ptr + out_off,
                            tla.make_layout(tla.make_shape(k_loc), tla.make_stride(1)),
                        )
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            tw_v = tla.arch.thread_idx()[0]
                            for c_v in tla.range(tw_v, k_loc, 256):
                                gm_ov_s[c_v] = out_v_t[c_v]
                tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_split_k_merge(
    in_idx: tla.Tensor,  # [rows, n_in_splits, k_in] flattened i32
    in_val: tla.Tensor,  # [rows, n_in_splits, k_in] flattened f32
    out_idx: tla.Tensor,  # [rows, n_out_splits, topk] flattened i32
    out_val: tla.Tensor,  # [rows, n_out_splits, topk] flattened f32
    rows: tla.Int32,
    n_in_splits: tla.Int32,
    n_out_splits: tla.Int32,
    group_size: tla.Int32,
    k_in: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    write_val: tla.Constexpr[bool],
) -> None:
    """Vector-only exact UB tree merge of (in_val, in_idx) candidate groups into exact TopK."""
    slab = tla.allocate(51456, tla.Float32, tla.AddressSpace.ub, 256)
    in_v_p = tla.recast_ptr(slab + 0, dtype=tla.Float32)
    in_i_p = tla.recast_ptr(slab + 16384, dtype=tla.Int32)
    out_i_p = tla.recast_ptr(slab + 32768, dtype=tla.Int32)
    out_v_p = tla.recast_ptr(slab + 40960, dtype=tla.Float32)
    band_p = tla.recast_ptr(slab + 49152, dtype=tla.Int32)
    hist_p = tla.recast_ptr(slab + 50176, dtype=tla.UInt16)
    tv_p = tla.recast_ptr(slab + 50432, dtype=tla.Float32)
    ti_p = tla.recast_ptr(slab + 50944, dtype=tla.Int32)

    in_v_ub = tla.make_tensor(in_v_p, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    in_i_ub = tla.make_tensor(in_i_p, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    out_i_ub = tla.make_tensor(out_i_p, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
    out_v_ub = tla.make_tensor(out_v_p, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))

    total_items = rows * n_out_splits
    with tla.vector():
        aid = tla.arch.block_idx()
        stride = tla.arch.block_num()
        for item in tla.range(aid, total_items, stride):
            r = item // n_out_splits
            g = item - r * n_out_splits
            s_start = g * group_size
            s_end = s_start + group_size
            if s_end > n_in_splits:
                s_end = n_in_splits
            g_cnt = s_end - s_start
            n_elems = g_cnt * k_in
            in_off = (r.to(tla.Int64) * n_in_splits.to(tla.Int64) + s_start.to(tla.Int64)) * tla.Int64(k_in)

            if tla.const_expr(k_in % 8 == 0):
                for s_loc in tla.range(0, g_cnt, 1):
                    src_off = in_off + s_loc.to(tla.Int64) * tla.Int64(k_in)
                    dst_off = s_loc * k_in
                    tla.copy(
                        tla.make_tensor(in_i_p + dst_off, tla.make_layout(tla.make_shape(k_in), tla.make_stride(1))),
                        tla.make_tensor(
                            in_idx.ptr + src_off, tla.make_layout(tla.make_shape(k_in), tla.make_stride(1))
                        ),
                    )
                    tla.copy(
                        tla.make_tensor(in_v_p + dst_off, tla.make_layout(tla.make_shape(k_in), tla.make_stride(1))),
                        tla.make_tensor(
                            in_val.ptr + src_off, tla.make_layout(tla.make_shape(k_in), tla.make_stride(1))
                        ),
                    )
            else:
                gm_in_i = tla.make_tensor(
                    in_idx.ptr + in_off, tla.make_layout(tla.make_shape(n_elems), tla.make_stride(1))
                )
                gm_in_v = tla.make_tensor(
                    in_val.ptr + in_off, tla.make_layout(tla.make_shape(n_elems), tla.make_stride(1))
                )
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tl = tla.arch.thread_idx()[0]
                    for j_l in tla.range(tl, n_elems, 256):
                        in_i_ub[j_l] = gm_in_i[j_l]
                        in_v_ub[j_l] = gm_in_v[j_l]
            tla.pipe_barrier(tla.pipes.ALL)
            flag_ub = tla.make_tensor(band_p, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tf = tla.arch.thread_idx()[0]
                ln = tla.Int32(0)
                for jf in tla.range(tf, n_elems, 256):
                    if in_i_ub[jf] < 0:
                        ln = tla.Int32(1)
                flag_ub[tf] = ln
                tla.arch.sync_threads()
                if tf == 0:
                    any_n = tla.Int32(0)
                    for kf in tla.range(0, 256, 1):
                        if flag_ub[kf] != 0:
                            any_n = tla.Int32(1)
                    flag_ub[0] = any_n
            tla.pipe_barrier(tla.pipes.ALL)
            has_neg = flag_ub[0]

            ubd16_merge_pairs(
                in_v_p,
                in_i_p,
                out_i_p,
                band_p,
                hist_p,
                tv_p,
                ti_p,
                n_elems,
                tla.Int32(topk),
                has_neg,
            )
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tg = tla.arch.thread_idx()[0]
                for pg in tla.range(tg, topk, 256):
                    pos = out_i_ub[pg]
                    if pos >= 0:
                        out_i_ub[pg] = in_i_ub[pos]
                        if tla.const_expr(write_val):
                            out_v_ub[pg] = in_v_ub[pos]
                    else:
                        out_i_ub[pg] = tla.Int32(-1)
                        if tla.const_expr(write_val):
                            out_v_ub[pg] = tla.Float32(float("-inf"))
            tla.pipe_barrier(tla.pipes.ALL)
            out_off = (r.to(tla.Int64) * n_out_splits.to(tla.Int64) + g.to(tla.Int64)) * tla.Int64(topk)
            gm_oi = tla.make_tensor(out_idx.ptr + out_off, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
            if tla.const_expr(topk % 8 == 0):
                tla.copy(gm_oi, out_i_ub)
                if tla.const_expr(write_val):
                    gm_ov = tla.make_tensor(
                        out_val.ptr + out_off, tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
                    )
                    tla.copy(gm_ov, out_v_ub)
            else:
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tw_m = tla.arch.thread_idx()[0]
                    for cm in tla.range(tw_m, topk, 256):
                        gm_oi[cm] = out_i_ub[cm]
                if tla.const_expr(write_val):
                    gm_ov_m = tla.make_tensor(
                        out_val.ptr + out_off, tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
                    )
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        tw_vm = tla.arch.thread_idx()[0]
                        for cvm in tla.range(tw_vm, topk, 256):
                            gm_ov_m[cvm] = out_v_ub[cvm]
            tla.pipe_barrier(tla.pipes.ALL)
        tla.pipe_barrier(tla.pipes.ALL)


_STAGE1_CACHE = {}
_MERGE_CACHE = {}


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


def _pad_q_w(q_seg, w_seg, rows_pad, n_pad, d_pad):
    """Pad [rows, n_head, head_dim] and [rows, n_head] to Cube-aligned buckets.

    For n_pad == 128 (head_chunks == 2), reorders Q into [q_tiles, 2(hc), 128(2*64), d_pad]
    so each (qt, hc) tile is a single contiguous [128, d_pad] matrix in GM for zN loading.
    """
    rows, n_head, head_dim = q_seg.shape
    if rows == rows_pad and n_head == n_pad and head_dim == d_pad:
        q_full = q_seg.contiguous()
        w_full = w_seg.contiguous()
    else:
        q_full = torch.zeros((rows_pad, n_pad, d_pad), dtype=q_seg.dtype, device=q_seg.device)
        q_full[:rows, :n_head, :head_dim].copy_(q_seg)
        w_full = torch.zeros((rows_pad, n_pad), dtype=w_seg.dtype, device=w_seg.device)
        w_full[:rows, :n_head].copy_(w_seg)
    if n_pad == 128:
        qt = rows_pad // 2
        q_full = q_full.view(qt, 2, 2, 64, d_pad).transpose(1, 2).contiguous()
    return q_full.reshape(-1, d_pad), w_full.reshape(-1)


def _pad_k(k_seg, d_pad):
    """Ensure K has shape [>=128, d_pad] contiguous (zero-copy when s2 >= 128 and d == d_pad)."""
    s2, head_dim = k_seg.shape
    s2_buf = max(128, s2)
    if s2 == s2_buf and head_dim == d_pad:
        return k_seg.contiguous()
    k_buf = torch.zeros((s2_buf, d_pad), dtype=k_seg.dtype, device=k_seg.device)
    k_buf[:s2, :head_dim].copy_(k_seg)
    return k_buf


def _launch_stage1(
    q2,
    k2,
    w2,
    out_idx,
    out_val,
    rows,
    s2,
    vis_offset,
    k_base_global,
    k_chunk,
    k_splits,
    q_tiles,
    *,
    n_pad,
    d_pad,
    k_loc,
    is_causal,
    write_val,
    block_num,
):
    dev_idx = q2.device.index
    key = (dev_idx, q2.dtype, n_pad, d_pad, k_loc, bool(is_causal), bool(write_val))
    prep = _STAGE1_CACHE.get(key)
    if prep is None:
        tag = tla.arch.RowMajor
        token = K._li_compiling.set(True)
        try:
            compiled = tla.compile(
                li_chunk_topk_kv,
                from_dlpack(q2, layout_tag=tag),
                from_dlpack(k2, layout_tag=tag),
                from_dlpack(w2, layout_tag=tag),
                from_dlpack(out_idx, layout_tag=tag),
                from_dlpack(out_val, layout_tag=tag),
                tla.Int32(rows),
                tla.Int32(s2),
                tla.Int32(vis_offset),
                tla.Int32(k_base_global),
                tla.Int32(k_chunk),
                tla.Int32(k_splits),
                tla.Int32(q_tiles),
                int(n_pad),
                int(d_pad),
                int(k_loc),
                bool(is_causal),
                bool(write_val),
                options="--npu-arch 3510",
            )
        finally:
            K._li_compiling.reset(token)
        prep = PreparedLaunch(compiled)
        _STAGE1_CACHE[key] = prep
    owners = (q2, k2, w2, out_idx, out_val)
    prep(
        (
            *owners,
            int(rows),
            int(s2),
            int(vis_offset),
            int(k_base_global),
            int(k_chunk),
            int(k_splits),
            int(q_tiles),
        ),
        owners,
        block_num=block_num,
    )


def _launch_merge(
    in_idx, in_val, out_idx, out_val, rows, n_in_splits, n_out_splits, group_size, *, k_in, topk, write_val, vec_cores
):
    dev_idx = in_idx.device.index
    key = (dev_idx, int(k_in), int(topk), bool(write_val))
    prep = _MERGE_CACHE.get(key)
    if prep is None:
        tag = tla.arch.RowMajor
        token = K._li_compiling.set(True)
        try:
            compiled = tla.compile(
                li_split_k_merge,
                from_dlpack(in_idx, layout_tag=tag),
                from_dlpack(in_val, layout_tag=tag),
                from_dlpack(out_idx, layout_tag=tag),
                from_dlpack(out_val, layout_tag=tag),
                tla.Int32(rows),
                tla.Int32(n_in_splits),
                tla.Int32(n_out_splits),
                tla.Int32(group_size),
                int(k_in),
                int(topk),
                bool(write_val),
                options="--npu-arch 3510",
            )
        finally:
            K._li_compiling.reset(token)
        prep = PreparedLaunch(compiled)
        _MERGE_CACHE[key] = prep
    owners = (in_idx, in_val, out_idx, out_val)
    prep(
        (*owners, int(rows), int(n_in_splits), int(n_out_splits), int(group_size)),
        owners,
        block_num=min(vec_cores, rows * n_out_splits),
    )


def _tree_reduce_splits(cur_idx, cur_val, rows, n_splits, k_in, topk, final_out_idx, final_out_val, vec_cores):
    """Tree-reduce [rows, n_splits, k_in] -> [rows, topk] in UB until 1 split remains."""
    dev = cur_idx.device
    write_final_val = final_out_val is not None
    dummy_val = torch.empty((1,), dtype=torch.float32, device=dev)
    while n_splits > 1:
        max_group = max(2, 16384 // k_in)
        if n_splits <= max_group:
            n_out = 1
            group = n_splits
            dst_i = final_out_idx.reshape(-1)
            dst_v = final_out_val.reshape(-1) if write_final_val else dummy_val
            wv = write_final_val
        else:
            group = max_group
            n_out = (n_splits + group - 1) // group
            dst_i = torch.empty((rows * n_out * topk,), dtype=torch.int32, device=dev)
            dst_v = torch.empty((rows * n_out * topk,), dtype=torch.float32, device=dev)
            wv = True
        _launch_merge(
            cur_idx,
            cur_val,
            dst_i,
            dst_v,
            rows,
            n_splits,
            n_out,
            group,
            k_in=k_in,
            topk=topk,
            write_val=wv,
            vec_cores=vec_cores,
        )
        cur_idx, cur_val = dst_i, dst_v
        n_splits = n_out
        k_in = topk


def run_general_li(q, k, w, out, *, topk, is_causal, vis_offset_override=None):
    """Run generalized & 2D Split-Q x Split-K CATLASS-DSL LightningIndexer on [1, S1, N1, D].

    Handles ANY S1 >= 1, S2 >= 1, N1 in [1, 128], D multiple of 16 in [16, 256], topk in [1, 8192].
    """
    dev = q.device
    dev_idx = dev.index
    rows, n_head, head_dim = q.shape[1], q.shape[2], q.shape[3]
    s2 = k.shape[1]
    if rows <= 0:
        return out
    if s2 <= 0:
        out.fill_(-1)
        return out

    vis_offset = (s2 - rows) if (is_causal and vis_offset_override is None) else (vis_offset_override or 0)
    if s2 <= topk:
        run_visible_range_fill(out.reshape(-1), rows, s2, vis_offset, is_causal=is_causal, dev_idx=dev_idx, topk=topk)
        return out

    cube_cores, vec_cores, is_pr = device_topology(dev)
    n_pad = _pad_n_head(n_head)
    d_pad = _pad_head_dim(head_dim)
    q_3d = q[0]
    k_2d = k[0, :, 0, :]
    w_2d = w[0]
    out_2d = out[0, :, 0, :]

    q_tiles_total = (rows + 1) // 2
    min_split_k_len = 1024 if is_pr else 2048
    want_split_k = s2 > 16384 or (
        q_tiles_total < cube_cores
        and s2 >= max(4096, topk * 2)
        and (s2 // max(2, cube_cores // q_tiles_total)) >= min_split_k_len
    )

    if not want_split_k and s2 <= 16384:
        k_buf = _pad_k(k_2d, d_pad)
        need_q_pad = (rows % 2 != 0) or (n_head != n_pad) or (head_dim != d_pad) or (n_pad == 128)
        q_slab_rows = (8192 // (cube_cores * 2)) * (cube_cores * 2) if need_q_pad else rows
        q_slab_rows = max(cube_cores * 2, q_slab_rows)
        dummy_v = torch.empty((1,), dtype=torch.float32, device=dev)
        for r0 in range(0, rows, q_slab_rows):
            r1 = min(r0 + q_slab_rows, rows)
            seg_r = r1 - r0
            seg_pad = ((seg_r + 1) // 2) * 2
            q_buf, w_buf = _pad_q_w(q_3d[r0:r1], w_2d[r0:r1], seg_pad, n_pad, d_pad)
            qt = seg_pad // 2
            slab_vis_off = (vis_offset + r0) if is_causal else 0
            _launch_stage1(
                q_buf,
                k_buf,
                w_buf,
                out_2d[r0:r1].reshape(-1),
                dummy_v,
                seg_r,
                s2,
                slab_vis_off,
                0,
                16384,
                1,
                qt,
                n_pad=n_pad,
                d_pad=d_pad,
                k_loc=topk,
                is_causal=is_causal,
                write_val=False,
                block_num=min(cube_cores, qt),
            )
        return out

    if q_tiles_total < cube_cores:
        target_splits = (cube_cores + q_tiles_total - 1) // q_tiles_total
        ideal_chunk = (s2 + target_splits - 1) // target_splits
        k_chunk = max(min_split_k_len, min(16384, ((ideal_chunk + 127) // 128) * 128))
        k_chunk = min(16384, max(k_chunk, ((topk + 127) // 128) * 128))
    else:
        k_chunk = 16384

    max_super_splits = max(cube_cores, 8) if rows <= 32 else (8 if topk <= 2048 else 4)
    bytes_per_row_split = topk * 8
    target_ws_bytes = 32 * 1024 * 1024
    max_rows_ws = max(2, target_ws_bytes // max(1, (max_super_splits + 1) * bytes_per_row_split))
    wave_rows = cube_cores * 2
    if rows <= max_rows_ws:
        q_slab_rows = rows
    elif max_rows_ws >= wave_rows:
        q_slab_rows = (max_rows_ws // wave_rows) * wave_rows
    else:
        q_slab_rows = (max_rows_ws // 2) * 2

    for r0 in range(0, rows, q_slab_rows):
        r1 = min(r0 + q_slab_rows, rows)
        seg_r = r1 - r0
        seg_pad = ((seg_r + 1) // 2) * 2
        qt = seg_pad // 2
        q_buf, w_buf = _pad_q_w(q_3d[r0:r1], w_2d[r0:r1], seg_pad, n_pad, d_pad)
        slab_vis_off = (vis_offset + r0) if is_causal else 0
        slab_k_limit = min(s2, max(0, vis_offset + r1)) if is_causal else s2
        if slab_k_limit <= 0:
            out_2d[r0:r1].fill_(-1)
            continue
        if slab_k_limit <= topk:
            run_visible_range_fill(
                out_2d[r0:r1].reshape(-1),
                seg_r,
                slab_k_limit,
                slab_vis_off,
                is_causal=is_causal,
                dev_idx=dev_idx,
                topk=topk,
            )
            continue

        super_len = max_super_splits * k_chunk
        acc_idx = None
        acc_val = None
        for k0 in range(0, slab_k_limit, super_len):
            k1 = min(k0 + super_len, slab_k_limit)
            sub_k_len = k1 - k0
            k_splits = (sub_k_len + k_chunk - 1) // k_chunk
            k_buf = _pad_k(k_2d[k0:k1], d_pad)
            is_last_super = k1 >= slab_k_limit

            has_acc = acc_idx is not None
            total_slots = k_splits + (1 if has_acc else 0)
            if not has_acc and k_splits == 1 and is_last_super:
                dummy_v = torch.empty((1,), dtype=torch.float32, device=dev)
                _launch_stage1(
                    q_buf,
                    k_buf,
                    w_buf,
                    out_2d[r0:r1].reshape(-1),
                    dummy_v,
                    seg_r,
                    sub_k_len,
                    slab_vis_off,
                    k0,
                    k_chunk,
                    1,
                    qt,
                    n_pad=n_pad,
                    d_pad=d_pad,
                    k_loc=topk,
                    is_causal=is_causal,
                    write_val=False,
                    block_num=min(cube_cores, qt),
                )
                break

            part_idx = torch.empty((seg_r, k_splits, topk), dtype=torch.int32, device=dev)
            part_val = torch.empty((seg_r, k_splits, topk), dtype=torch.float32, device=dev)
            _launch_stage1(
                q_buf,
                k_buf,
                w_buf,
                part_idx.reshape(-1),
                part_val.reshape(-1),
                seg_r,
                sub_k_len,
                slab_vis_off,
                k0,
                k_chunk,
                k_splits,
                qt,
                n_pad=n_pad,
                d_pad=d_pad,
                k_loc=topk,
                is_causal=is_causal,
                write_val=True,
                block_num=min(cube_cores, qt * k_splits),
            )
            if has_acc:
                merged_in_idx = torch.cat((acc_idx.unsqueeze(1), part_idx), dim=1).contiguous()
                merged_in_val = torch.cat((acc_val.unsqueeze(1), part_val), dim=1).contiguous()
                del part_idx, part_val
            else:
                merged_in_idx = part_idx
                merged_in_val = part_val

            if is_last_super:
                _tree_reduce_splits(
                    merged_in_idx.reshape(-1),
                    merged_in_val.reshape(-1),
                    seg_r,
                    total_slots,
                    topk,
                    topk,
                    out_2d[r0:r1],
                    None,
                    vec_cores,
                )
            else:
                next_idx = torch.empty((seg_r, topk), dtype=torch.int32, device=dev)
                next_val = torch.empty((seg_r, topk), dtype=torch.float32, device=dev)
                _tree_reduce_splits(
                    merged_in_idx.reshape(-1),
                    merged_in_val.reshape(-1),
                    seg_r,
                    total_slots,
                    topk,
                    topk,
                    next_idx,
                    next_val,
                    vec_cores,
                )
                acc_idx, acc_val = next_idx, next_val
    return out
