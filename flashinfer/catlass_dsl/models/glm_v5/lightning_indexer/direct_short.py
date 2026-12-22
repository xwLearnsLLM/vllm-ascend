"""Zero-workspace 1-kernel CATLASS-DSL short-key paths (S2 <= 16384) for Ascend 950 LightningIndexer."""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

from ._base_kernels import li_fma, li_widen_key_bf16, li_widen_key_fp16
from . import kernels as K
from .mode0 import _UB_SELECT_V2

_DIRECT_SHORT_EXT = (
    _UB_SELECT_V2
    + r"""
static __aicore__ inline float ubd16_from_ord(uint32_t ord) {
    uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __builtin_bit_cast(float, u);
}

static __aicore__ inline uint32_t ubd16_to_ord(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__simd_vf__ inline void ubd16_fill_prefix_vf(__ubuf__ int32_t *out_idx, int32_t vis, int32_t topk) {
    Reg::RegTensor<int32_t> v_vis, neg1;
    Reg::Duplicate(v_vis, vis);
    Reg::Duplicate(neg1, -1);
    Reg::MaskReg all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    int32_t groups = (topk + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<int32_t> idx, res;
        Reg::MaskReg m;
        Reg::Arange(idx, 64 * g);
        Reg::Compare<int32_t, CMPMODE::LT>(m, idx, v_vis, all);
        Reg::Select(res, idx, neg1, m);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(out_idx + 64 * g, res, all);
    }
}

__simd_vf__ inline void ubd16_fill_chunk_vf(__ubuf__ int32_t *out_idx, int32_t vis, int32_t base, int32_t count) {
    Reg::RegTensor<int32_t> v_vis, neg1;
    Reg::Duplicate(v_vis, vis);
    Reg::Duplicate(neg1, -1);
    Reg::MaskReg all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<int32_t> idx, res;
        Reg::MaskReg m;
        Reg::Arange(idx, base + 64 * g);
        Reg::Compare<int32_t, CMPMODE::LT>(m, idx, v_vis, all);
        Reg::Select(res, idx, neg1, m);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(out_idx + 64 * g, res, all);
    }
}

extern "C" __aicore__ __attribute__((always_inline))
void ubd16_fill_chunk(__ubuf__ int32_t *out_idx, int32_t vis, int32_t base, int32_t count) {
    ubd16_fill_chunk_vf(out_idx, vis, base, count);
    pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubd16_fill_prefix(__ubuf__ int32_t *out_idx, int32_t vis, int32_t topk) {
    ubd16_fill_prefix_vf(out_idx, vis, topk);
    pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubd16_select_exact(__ubuf__ float *scores, __ubuf__ int32_t *out_idx,
                        __ubuf__ int32_t *band, __ubuf__ uint16_t *hist,
                        __ubuf__ float *tv, __ubuf__ int32_t *ti,
                        __ubuf__ int32_t *hint_box, int32_t vis, int32_t topk) {
    if (vis <= topk) {
        ubd16_fill_prefix_vf(out_idx, vis, topk);
        pipe_barrier(PIPE_ALL);
        return;
    }
    int32_t hint = hint_box[0];
    int32_t origin = 0, b = 0;
    int32_t rank = vis - topk + 1;
    int32_t ok = ubv2_find_15bit_bucket(scores, hist, vis, rank, hint, origin, b);
    if (!ok) {
        ubd16_fill_prefix_vf(out_idx, topk, topk);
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

    if (hist[b2 - 1] == vis - topk && f_min != 0.0f) {
        ubv2_emit_idx_vf<true, true>(out_idx, scores, out_idx, static_cast<uint32_t>(vis), f_min);
        pipe_barrier(PIPE_ALL);
        int32_t ns1 = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        if (ns1 == topk) return;
    }

    ubv2_emit_idx_vf<true, false>(out_idx, scores, out_idx, static_cast<uint32_t>(vis), f_max);
    pipe_barrier(PIPE_ALL);
    int32_t ns = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
    int32_t need = topk - ns;
    if (need <= 0) return;

    int32_t nb_est = static_cast<int32_t>(hist[b2]) - static_cast<int32_t>(hist[b2 - 1]);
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
            pipe_barrier(PIPE_ALL);
            return;
        }
    }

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
    pipe_barrier(PIPE_ALL);
}
"""
)


@tla.extern(source=_DIRECT_SHORT_EXT)
def ubd16_fill_prefix(
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    vis: tla.Int32,
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DIRECT_SHORT_EXT)
def ubd16_fill_chunk(
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    vis: tla.Int32,
    base: tla.Int32,
    count: tla.Int32,
) -> None: ...


@tla.extern(source=_DIRECT_SHORT_EXT)
def ubd16_select_exact(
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


@tla.kernel
def li_visible_range_fill(
    out: tla.Tensor,
    rows: tla.Int32,
    s2: tla.Int32,
    vis_offset: tla.Int32,
    topk: tla.Constexpr[int],
    is_causal: tla.Constexpr[bool],
) -> None:
    """Zero-H2D, zero-workspace 1-kernel fill for rows whose visible key count <= topk (1..8192)."""
    chunk_cap = 2048
    out_ub = tla.allocate(chunk_cap, tla.Int32, tla.AddressSpace.ub, 256)
    with tla.vector():
        aid = tla.arch.block_idx()
        stride = tla.arch.block_num()
        for r in tla.range(aid, rows, stride):
            vis = (vis_offset + r + 1) if tla.const_expr(is_causal) else s2
            if vis < 0:
                vis = tla.Int32(0)
            if vis > s2:
                vis = s2
            if tla.const_expr(topk % 8 == 0):
                for base in tla.range_constexpr(0, topk, chunk_cap):
                    seg_len = chunk_cap if (topk - base) >= chunk_cap else (topk - base)
                    ubd16_fill_chunk(out_ub, vis, tla.Int32(base), tla.Int32(seg_len))
                    out_t = tla.make_tensor(out_ub, tla.make_layout(tla.make_shape(seg_len), tla.make_stride(1)))
                    gm_o = tla.make_tensor(
                        out.ptr + r.to(tla.Int64) * tla.Int64(topk) + tla.Int64(base),
                        tla.make_layout(tla.make_shape(seg_len), tla.make_stride(1)),
                    )
                    tla.copy(gm_o, out_t)
                    tla.pipe_barrier(tla.pipes.ALL)
            else:
                gm_row = tla.make_tensor(
                    out.ptr + r.to(tla.Int64) * tla.Int64(topk),
                    tla.make_layout(tla.make_shape(topk), tla.make_stride(1)),
                )
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tid = tla.arch.thread_idx()[0]
                    for col in tla.range(tid, topk, 256):
                        gm_row[col] = col if col < vis else tla.Int32(-1)
                tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_ub_direct16k(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    out: tla.Tensor,
    rows: tla.Int32,
    s2: tla.Int32,
    vis_offset: tla.Int32,
    first_tile: tla.Int32,
    ntiles: tla.Int32,
    is_causal: tla.Constexpr[bool],
    has_k_tail: tla.Constexpr[bool],
) -> None:
    """1-kernel zero-workspace exact in-UB TopK for rows >= 4 and 2049 <= S2 <= 16384."""
    slab = tla.allocate(55808, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = 128
    half_m = 64
    kblock = 128
    head_dim = 128
    n_active = ntiles - first_tile

    l1_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )

    raw_ub = (tla.recast_ptr(slab + 0, dtype=tla.Float32), tla.recast_ptr(slab + 8192, dtype=tla.Float32))
    scores_base = tla.recast_ptr(slab + 16384, dtype=tla.Float32)
    out_p = (tla.recast_ptr(slab + 49152, dtype=tla.Int32), tla.recast_ptr(slab + 51200, dtype=tla.Int32))
    band_p = tla.recast_ptr(slab + 53248, dtype=tla.Int32)
    w_ub = tla.recast_ptr(slab + 54272, dtype=tla.Float32)
    w_in = tla.recast_ptr(slab + 54400, dtype=w.ptr.dtype)
    hist_p = tla.recast_ptr(slab + 54464, dtype=tla.UInt16)
    tv_p = tla.recast_ptr(slab + 54720, dtype=tla.Float32)
    ti_p = tla.recast_ptr(slab + 55232, dtype=tla.Int32)
    hint_p = tla.recast_ptr(slab + 55744, dtype=tla.Int32)

    out_t = (
        tla.make_tensor(out_p[0], tla.make_layout(tla.make_shape(2048), tla.make_stride(1))),
        tla.make_tensor(out_p[1], tla.make_layout(tla.make_shape(2048), tla.make_stride(1))),
    )
    hint_t = tla.make_tensor(hint_p, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    scores_rows = (
        tla.make_tensor(scores_base, tla.make_layout(tla.make_shape(16384), tla.make_stride(1))),
        tla.make_tensor(scores_base + 16384, tla.make_layout(tla.make_shape(16384), tla.make_stride(1))),
    )

    m_l1q = tla.mutex(resource="d16_l1q", id=0)
    m_l1k = (tla.mutex(resource="d16_l1k0", id=1), tla.mutex(resource="d16_l1k1", id=2))
    m_l0q = tla.mutex(resource="d16_l0q", id=3)
    m_l0k = (tla.mutex(resource="d16_l0k0", id=4), tla.mutex(resource="d16_l0k1", id=5))
    m_l0c = (tla.mutex(resource="d16_l0c0", id=6), tla.mutex(resource="d16_l0c1", id=10))
    m_w = tla.mutex(resource="d16_w", id=7)
    m_out = (tla.mutex(resource="d16_out0", id=8), tla.mutex(resource="d16_out1", id=9))

    ready = (tla.cross_flag("d16_r0", mode=4), tla.cross_flag("d16_r1", mode=4))
    free = (tla.cross_flag("d16_f0", mode=4), tla.cross_flag("d16_f1", mode=4))

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock), tla.make_stride(kblock, 1), layoutTag=tla.arch.RowMajor
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        blk = tla.arch.block_idx()
        bnum = tla.arch.block_num()
        n_waves = (n_active + bnum - 1) // bnum
        s2_full_kb = s2 // 128
        for wave in tla.range(0, n_waves, 1):
            base_idx = wave * bnum
            rem_w = n_active - base_idx
            lane = blk
            if tla.const_expr(is_causal):
                if (wave & 1) == 1 and rem_w >= bnum:
                    lane = bnum - 1 - blk
            idx_a = base_idx + lane
            if idx_a < n_active:
                task = (ntiles - 1 - idx_a) if tla.const_expr(is_causal) else (first_tile + idx_a)
                row_base = task * 4
                if row_base + 4 > rows:
                    row_base = rows - 4
                vis_max = (vis_offset + row_base + 4) if tla.const_expr(is_causal) else s2
                if vis_max > s2:
                    vis_max = s2
                nkb = (vis_max + 127) // 128
                n_full = nkb
                if tla.const_expr(has_k_tail):
                    if n_full > s2_full_kb:
                        n_full = s2_full_kb
                n_pairs = (n_full + 1) // 2

                gm_q_l = tla.make_layout(
                    tla.make_shape(tile_m, head_dim), tla.make_stride(head_dim, 1), layoutTag=tla.arch.RowMajor
                )
                gm_q = tla.make_tensor(q.ptr + row_base.to(tla.Int64) * tla.Int64(32 * head_dim), gm_q_l)
                l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
                m_l1q.lock(pipe=tla.pipes.MTE2)
                tla.copy(l1_q_t, gm_q)
                m_l1q.unlock(pipe=tla.pipes.MTE2)
                l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
                m_l1q.lock(pipe=tla.pipes.MTE1)
                m_l0q.lock(pipe=tla.pipes.MTE1)
                tla.copy(l0_q_t, l1_q_t)
                m_l0q.unlock(pipe=tla.pipes.MTE1)
                m_l1q.unlock(pipe=tla.pipes.MTE1)

                gm_k_l = tla.make_layout(
                    tla.make_shape(head_dim, kblock), tla.make_stride(1, head_dim), layoutTag=tla.arch.ColumnMajor
                )
                for pair in tla.range(0, n_pairs, 1):
                    for slot in (0, 1):
                        kb = pair * 2 + slot
                        if slot == 0 or kb < n_full:
                            gm_k = tla.make_tensor(k.ptr + (kb * kblock).to(tla.Int64) * tla.Int64(head_dim), gm_k_l)
                            l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                            m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                            tla.copy(l1_k_t, gm_k)
                            m_l1k[slot].unlock(pipe=tla.pipes.MTE2)
                            l0_k_t = tla.make_tensor_like(l0_k[slot], l1_k_t, tla.arch.nZ)
                            m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                            m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                            tla.copy(l0_k_t, l1_k_t)
                            m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                            m_l1k[slot].unlock(pipe=tla.pipes.MTE1)
                            m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                            m_l0q.lock(pipe=tla.pipes.CUBE)
                            m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                            tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=True)
                            m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                            m_l0q.unlock(pipe=tla.pipes.CUBE)
                            m_l0c[slot].unlock(pipe=tla.pipes.CUBE)
                            tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=0)
                            tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=1)
                            raw_t = tla.make_tensor(raw_ub[slot], raw_layout)
                            m_l0c[slot].lock(pipe=tla.pipes.FIX)
                            tla.copy(
                                raw_t,
                                c_t[slot],
                                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                            )
                            m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                            tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                            tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)

                if tla.const_expr(has_k_tail):
                    if nkb > n_full:
                        gm_kt = tla.make_tensor(k.ptr + (s2 - kblock).to(tla.Int64) * tla.Int64(head_dim), gm_k_l)
                        l1_kt = tla.make_tensor_like(l1_k[0], gm_kt, tla.arch.nZ)
                        m_l1k[0].lock(pipe=tla.pipes.MTE2)
                        tla.copy(l1_kt, gm_kt)
                        m_l1k[0].unlock(pipe=tla.pipes.MTE2)
                        l0_kt = tla.make_tensor_like(l0_k[0], l1_kt, tla.arch.nZ)
                        m_l1k[0].lock(pipe=tla.pipes.MTE1)
                        m_l0k[0].lock(pipe=tla.pipes.MTE1)
                        tla.copy(l0_kt, l1_kt)
                        m_l0k[0].unlock(pipe=tla.pipes.MTE1)
                        m_l1k[0].unlock(pipe=tla.pipes.MTE1)
                        m_l0c[0].lock(pipe=tla.pipes.CUBE)
                        m_l0q.lock(pipe=tla.pipes.CUBE)
                        m_l0k[0].lock(pipe=tla.pipes.CUBE)
                        tla.mmad(c_t[0], l0_q_t, l0_kt, init_c=True)
                        m_l0k[0].unlock(pipe=tla.pipes.CUBE)
                        m_l0q.unlock(pipe=tla.pipes.CUBE)
                        m_l0c[0].unlock(pipe=tla.pipes.CUBE)
                        tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=1)
                        raw_t0 = tla.make_tensor(raw_ub[0], raw_layout)
                        m_l0c[0].lock(pipe=tla.pipes.FIX)
                        tla.copy(
                            raw_t0, c_t[0], tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
                        )
                        m_l0c[0].unlock(pipe=tla.pipes.FIX)
                        tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        blk = tla.arch.block_idx()
        bnum = tla.arch.block_num()
        sub_id = tla.arch.sub_block_idx()
        hint_t[0] = -1
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        n_waves = (n_active + bnum - 1) // bnum
        s2_full_kb = s2 // 128
        for wave in tla.range(0, n_waves, 1):
            base_idx = wave * bnum
            rem_w = n_active - base_idx
            lane = blk
            if tla.const_expr(is_causal):
                if (wave & 1) == 1 and rem_w >= bnum:
                    lane = bnum - 1 - blk
            idx_a = base_idx + lane
            if idx_a < n_active:
                task = (ntiles - 1 - idx_a) if tla.const_expr(is_causal) else (first_tile + idx_a)
                row_min_write = task * 4
                row_base = row_min_write
                if row_base + 4 > rows:
                    row_base = rows - 4
                vis_max = (vis_offset + row_base + 4) if tla.const_expr(is_causal) else s2
                if vis_max > s2:
                    vis_max = s2
                nkb = (vis_max + 127) // 128
                n_full = nkb
                if tla.const_expr(has_k_tail):
                    if n_full > s2_full_kb:
                        n_full = s2_full_kb
                n_pairs = (n_full + 1) // 2

                gm_w_l = tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.RowMajor)
                w_t = tla.make_tensor(w_in, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
                m_w.lock(pipe=tla.pipes.MTE2)
                tla.copy(w_t, tla.make_tensor(w.ptr + row_base.to(tla.Int64) * tla.Int64(32), gm_w_l))
                m_w.unlock(pipe=tla.pipes.MTE2)
                m_w.lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(w.ptr.dtype == tla.BFloat16):
                    li_widen_key_bf16(w_ub, w_in)
                else:
                    li_widen_key_fp16(w_ub, w_in)
                tla.pipe_barrier(tla.pipes.ALL)
                m_w.unlock(pipe=tla.pipes.VECTOR)
                w_2d = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(4, 32), tla.make_stride(32, 1)))

                for pair_d in tla.range(0, n_pairs, 1):
                    for slot_d in (0, 1):
                        kb_d = pair_d * 2 + slot_d
                        if slot_d == 0 or kb_d < n_full:
                            tla.cross_core_wait_flag(ready[slot_d], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_wait_flag(ready[slot_d], tla.pipes.VECTOR, aiv_id=1)
                            raw_view_d = tla.make_tensor(
                                raw_ub[slot_d], tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1))
                            )
                            with tla.vec.func(mode="simd"):
                                zero_fd = tla.full(0.0, tla.Float32)
                                mask64_d, _ = tla.update_mask(64, tla.Float32)
                                for rd in tla.range_constexpr(0, 2, 1):
                                    w_row = sub_id * 2 + rd
                                    lo0 = tla.full(0.0, tla.Float32)
                                    lo1 = tla.full(0.0, tla.Float32)
                                    hi0 = tla.full(0.0, tla.Float32)
                                    hi1 = tla.full(0.0, tla.Float32)
                                    for hd in tla.range(0, 16, 1):
                                        w0 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(w_row, hd)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        c0 = (rd * 32 + hd) * 2
                                        lo0 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_d, tla.make_shape(64), tla.make_coord(c0)
                                                ).load(),
                                                zero_fd,
                                            ),
                                            w0,
                                            lo0,
                                        )
                                        hi0 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_d, tla.make_shape(64), tla.make_coord(c0 + 1)
                                                ).load(),
                                                zero_fd,
                                            ),
                                            w0,
                                            hi0,
                                        )
                                        h2 = hd + 16
                                        w1 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(w_row, h2)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        c1 = (rd * 32 + h2) * 2
                                        lo1 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_d, tla.make_shape(64), tla.make_coord(c1)
                                                ).load(),
                                                zero_fd,
                                            ),
                                            w1,
                                            lo1,
                                        )
                                        hi1 = li_fma(
                                            tla.max(
                                                tla.tile_view(
                                                    raw_view_d, tla.make_shape(64), tla.make_coord(c1 + 1)
                                                ).load(),
                                                zero_fd,
                                            ),
                                            w1,
                                            hi1,
                                        )
                                    lo0 = tla.add(lo0, lo1, mask=mask64_d)
                                    hi0 = tla.add(hi0, hi1, mask=mask64_d)
                                    tla.tile_view(scores_rows[rd], tla.make_shape(64), tla.make_coord(kb_d * 2)).store(
                                        lo0, mask=mask64_d
                                    )
                                    tla.tile_view(
                                        scores_rows[rd], tla.make_shape(64), tla.make_coord(kb_d * 2 + 1)
                                    ).store(hi0, mask=mask64_d)
                            tla.cross_core_set_flag(free[slot_d], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_set_flag(free[slot_d], tla.pipes.VECTOR, aiv_id=1)

                if tla.const_expr(has_k_tail):
                    if nkb > n_full:
                        tla.cross_core_wait_flag(ready[0], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_wait_flag(ready[0], tla.pipes.VECTOR, aiv_id=1)
                        raw_vt = tla.make_tensor(
                            raw_ub[0], tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1))
                        )
                        tmp_sc = tla.make_tensor(tv_p, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
                        with tla.vec.func(mode="simd"):
                            zero_ft = tla.full(0.0, tla.Float32)
                            mask64_t, _ = tla.update_mask(64, tla.Float32)
                            for rd_t in tla.range_constexpr(0, 2, 1):
                                w_row_t = sub_id * 2 + rd_t
                                lo0_t = tla.full(0.0, tla.Float32)
                                lo1_t = tla.full(0.0, tla.Float32)
                                hi0_t = tla.full(0.0, tla.Float32)
                                hi1_t = tla.full(0.0, tla.Float32)
                                for hd_t in tla.range(0, 16, 1):
                                    w0_t = tla.tile_view(
                                        w_2d, tla.make_shape(1, 1), tla.make_coord(w_row_t, hd_t)
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    c0_t = (rd_t * 32 + hd_t) * 2
                                    lo0_t = li_fma(
                                        tla.max(
                                            tla.tile_view(raw_vt, tla.make_shape(64), tla.make_coord(c0_t)).load(),
                                            zero_ft,
                                        ),
                                        w0_t,
                                        lo0_t,
                                    )
                                    hi0_t = li_fma(
                                        tla.max(
                                            tla.tile_view(raw_vt, tla.make_shape(64), tla.make_coord(c0_t + 1)).load(),
                                            zero_ft,
                                        ),
                                        w0_t,
                                        hi0_t,
                                    )
                                    h2_t = hd_t + 16
                                    w1_t = tla.tile_view(
                                        w_2d, tla.make_shape(1, 1), tla.make_coord(w_row_t, h2_t)
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    c1_t = (rd_t * 32 + h2_t) * 2
                                    lo1_t = li_fma(
                                        tla.max(
                                            tla.tile_view(raw_vt, tla.make_shape(64), tla.make_coord(c1_t)).load(),
                                            zero_ft,
                                        ),
                                        w1_t,
                                        lo1_t,
                                    )
                                    hi1_t = li_fma(
                                        tla.max(
                                            tla.tile_view(raw_vt, tla.make_shape(64), tla.make_coord(c1_t + 1)).load(),
                                            zero_ft,
                                        ),
                                        w1_t,
                                        hi1_t,
                                    )
                                lo0_t = tla.add(lo0_t, lo1_t, mask=mask64_t)
                                hi0_t = tla.add(hi0_t, hi1_t, mask=mask64_t)
                                tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(rd_t * 2)).store(
                                    lo0_t, mask=mask64_t
                                )
                                tla.tile_view(tmp_sc, tla.make_shape(64), tla.make_coord(rd_t * 2 + 1)).store(
                                    hi0_t, mask=mask64_t
                                )
                        tla.pipe_barrier(tla.pipes.ALL)
                        k_start_t = s2_full_kb * kblock
                        rem_k = s2 - k_start_t
                        src_off = kblock - rem_k
                        for j_k in tla.range(0, rem_k, 1):
                            scores_rows[0][k_start_t + j_k] = tmp_sc[src_off + j_k]
                            scores_rows[1][k_start_t + j_k] = tmp_sc[128 + src_off + j_k]
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[0], tla.pipes.VECTOR, aiv_id=1)

                for rsub in tla.range_constexpr(0, 2, 1):
                    row = row_base + sub_id * 2 + rsub
                    if row >= row_min_write and row < rows:
                        vis = (vis_offset + row + 1) if tla.const_expr(is_causal) else s2
                        if vis < 0:
                            vis = tla.Int32(0)
                        if vis > s2:
                            vis = s2
                        m_out[rsub].lock(pipe=tla.pipes.VECTOR)
                        ubd16_select_exact(
                            scores_base + rsub * 16384,
                            out_p[rsub],
                            band_p,
                            hist_p,
                            tv_p,
                            ti_p,
                            hint_p,
                            vis,
                            tla.Int32(2048),
                        )
                        m_out[rsub].unlock(pipe=tla.pipes.VECTOR)
                        m_out[rsub].lock(pipe=tla.pipes.MTE3)
                        gm_o = tla.make_tensor(
                            out.ptr + row.to(tla.Int64) * tla.Int64(2048),
                            tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
                        )
                        tla.copy(gm_o, out_t[rsub])
                        m_out[rsub].unlock(pipe=tla.pipes.MTE3)

        if tla.const_expr(is_causal):
            prefix_end = first_tile * 4
            if prefix_end > rows:
                prefix_end = rows
            if prefix_end > 0:
                tla.pipe_barrier(tla.pipes.ALL)
                aid = blk * 2 + sub_id
                n_aivs = bnum * 2
                for pr in tla.range(aid, prefix_end, n_aivs):
                    vis_p = vis_offset + pr + 1
                    if vis_p < 0:
                        vis_p = tla.Int32(0)
                    if vis_p > s2:
                        vis_p = s2
                    m_out[0].lock(pipe=tla.pipes.VECTOR)
                    ubd16_fill_prefix(out_p[0], vis_p, tla.Int32(2048))
                    m_out[0].unlock(pipe=tla.pipes.VECTOR)
                    m_out[0].lock(pipe=tla.pipes.MTE3)
                    gm_op = tla.make_tensor(
                        out.ptr + pr.to(tla.Int64) * tla.Int64(2048),
                        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
                    )
                    tla.copy(gm_op, out_t[0])
                    m_out[0].unlock(pipe=tla.pipes.MTE3)
        tla.pipe_barrier(tla.pipes.ALL)


_VIS_CACHE = {}
_D16_CACHE = {}


def run_visible_range_fill(out_flat, rows, s2, vis_offset, *, is_causal, dev_idx, topk=2048):
    """Fill [0, rows) with visible key indices (0..vis-1, -1 pad) in one zero-workspace kernel."""
    if rows <= 0:
        return
    _, vec_cores, _ = device_topology(out_flat.device)
    key = (dev_idx, int(topk), bool(is_causal))
    prep = _VIS_CACHE.get(key)
    if prep is None:
        token = K._li_compiling.set(True)
        try:
            compiled = tla.compile(
                li_visible_range_fill,
                from_dlpack(out_flat, layout_tag=tla.arch.RowMajor),
                tla.Int32(rows),
                tla.Int32(s2),
                tla.Int32(vis_offset),
                int(topk),
                bool(is_causal),
                options="--npu-arch 3510",
            )
        finally:
            K._li_compiling.reset(token)
        prep = PreparedLaunch(compiled)
        _VIS_CACHE[key] = prep
    prep((out_flat, int(rows), int(s2), int(vis_offset)), (out_flat,), block_num=min(vec_cores, rows))


def run_direct_short(q, k, w, out, *, is_causal):
    """Run 1-kernel zero-workspace exact TopK for any contiguous [1, S1, 32, 128] with 1 <= S2 <= 16384."""
    rows, s2 = q.shape[1], k.shape[1]
    dev_idx = q.device.index
    raw = out.reshape(-1)
    vis_offset = (s2 - rows) if is_causal else 0
    if s2 <= 2048:
        run_visible_range_fill(raw, rows, s2, vis_offset, is_causal=is_causal, dev_idx=dev_idx)
        return out

    if rows < 4:
        # Avoid 4D torch.nn.functional.pad (~2 ms ACLNN PadV3D fallback on NPU).
        if rows == 1:
            q_pad = q.expand(1, 4, 32, 128).contiguous()
            w_pad = w.expand(1, 4, 32).contiguous()
        else:
            q_pad = torch.zeros((1, 4, 32, 128), dtype=q.dtype, device=q.device)
            w_pad = torch.zeros((1, 4, 32), dtype=w.dtype, device=w.device)
            q_pad[:, :rows].copy_(q)
            w_pad[:, :rows].copy_(w)
        tmp = torch.empty((1, 4, 1, 2048), dtype=torch.int32, device=q.device)
        _launch_direct16k(q_pad, k, w_pad, tmp.reshape(-1), 4, s2, vis_offset, is_causal=is_causal, dev_idx=dev_idx)
        out.copy_(tmp[:, :rows])
        return out

    ntiles = (rows + 3) // 4
    first_tile = max(0, min(ntiles, (2048 - vis_offset) // 4)) if is_causal else 0
    if first_tile >= ntiles:
        run_visible_range_fill(raw, rows, s2, vis_offset, is_causal=is_causal, dev_idx=dev_idx)
        return out

    _launch_direct16k(
        q, k, w, raw, rows, s2, vis_offset, is_causal=is_causal, dev_idx=dev_idx, first_tile=first_tile, ntiles=ntiles
    )
    return out


def _launch_direct16k(q, k, w, raw, rows, s2, vis_offset, *, is_causal, dev_idx, first_tile=0, ntiles=None):
    if ntiles is None:
        ntiles = (rows + 3) // 4
    has_k_tail = (s2 % 128) != 0
    q2 = q.reshape(-1, 128)
    k2 = k.reshape(-1, 128)
    w2 = w.reshape(-1)
    key = (dev_idx, q.dtype, is_causal, has_k_tail)
    prep = _D16_CACHE.get(key)
    if prep is None:
        tag = tla.arch.RowMajor
        token = K._li_compiling.set(True)
        try:
            compiled = tla.compile(
                li_ub_direct16k,
                from_dlpack(q2, layout_tag=tag),
                from_dlpack(k2, layout_tag=tag),
                from_dlpack(w2, layout_tag=tag),
                from_dlpack(raw, layout_tag=tag),
                tla.Int32(rows),
                tla.Int32(s2),
                tla.Int32(vis_offset),
                tla.Int32(first_tile),
                tla.Int32(ntiles),
                is_causal,
                has_k_tail,
                options="--npu-arch 3510",
            )
        finally:
            K._li_compiling.reset(token)
        prep = PreparedLaunch(compiled)
        _D16_CACHE[key] = prep
    owners = (q2, k2, w2, raw)
    cube_cores, _, _ = device_topology(q.device)
    # Match physical Cube core count (28 on 950PR_9579 / DT_957x, 32 on 958x, 36 on 959x)
    # to avoid tail waves while keeping fused prefix-fill fully parallel when first_tile > 0.
    blocks = min(cube_cores, ntiles) if (is_causal and first_tile > 0) else min(cube_cores, ntiles - first_tile)
    prep(
        (*owners, int(rows), int(s2), int(vis_offset), int(first_tile), int(ntiles)),
        owners,
        block_num=blocks,
    )
