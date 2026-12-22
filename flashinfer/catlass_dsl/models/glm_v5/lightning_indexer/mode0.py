"""Unified in-UB compacted CATLASS-DSL kernels for Ascend 950 LightningIndexer (sparse_mode 0 & 1)."""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

from ._base_kernels import li_fma, li_widen_key_bf16, li_widen_key_fp16
from . import kernels as K

_UB_SELECT_V2 = r"""
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
namespace Reg = AscendC::MicroAPI;
using AscendC::CMPMODE;

__simd_callee__ inline void ubv2_window_codes(Reg::RegTensor<uint16_t> &halfwords,
                                              Reg::RegTensor<uint16_t> &sign_bit,
                                              Reg::RegTensor<uint16_t> &window_lo,
                                              Reg::RegTensor<uint16_t> &window_hi,
                                              Reg::MaskReg &all) {
    Reg::RegTensor<uint16_t> negative, positive, ordered;
    Reg::MaskReg signed_mask;
    Reg::Compare<uint16_t, CMPMODE::GE>(signed_mask, halfwords, sign_bit, all);
    Reg::Not(negative, halfwords, all);
    Reg::Xor(positive, halfwords, sign_bit, all);
    Reg::Select(ordered, negative, positive, signed_mask);
    Reg::ShiftRights(ordered, ordered, static_cast<int16_t>(1), all);
    Reg::Max(ordered, ordered, window_lo, all);
    Reg::Min(ordered, ordered, window_hi, all);
    Reg::Sub(halfwords, ordered, window_lo, all);
}

template <bool Positive>
__simd_vf__ inline void ubv2_win_hist_vf(__ubuf__ uint16_t *hist, __ubuf__ uint32_t *score_bits,
                                         int32_t valid, uint16_t origin) {
    Reg::RegTensor<uint16_t> lo, hi, sign_bit, window_lo, window_hi;
    Reg::Duplicate(lo, 0);
    Reg::Duplicate(hi, 0);
    Reg::RegTensor<int16_t> positive_lo, positive_hi;
    if constexpr (Positive) {
        Reg::Duplicate(positive_lo, static_cast<int16_t>(origin - 0x4000));
        Reg::Duplicate(positive_hi, static_cast<int16_t>(origin + 255 - 0x4000));
    } else {
        Reg::Duplicate(sign_bit, static_cast<uint16_t>(0x8000));
        Reg::Duplicate(window_lo, origin);
        Reg::Duplicate(window_hi, static_cast<uint16_t>(origin + 255));
    }
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t remaining = static_cast<uint32_t>(valid);
    for (int32_t group = 0; group < (valid + 255) / 256; ++group) {
        Reg::MaskReg all8 = Reg::UpdateMask<uint8_t>(remaining);
        Reg::RegTensor<uint32_t> unused_a, high_a, unused_b, high_b;
        auto *input = score_bits + 256 * group;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_a, high_a, input);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_b, high_b, input + 128);
        if constexpr (Positive) {
            auto &a = (Reg::RegTensor<int16_t>&)high_a;
            auto &b = (Reg::RegTensor<int16_t>&)high_b;
            Reg::ShiftRights(a, a, static_cast<int16_t>(1), all16);
            Reg::ShiftRights(b, b, static_cast<int16_t>(1), all16);
            Reg::Max(a, a, positive_lo, all16);
            Reg::Max(b, b, positive_lo, all16);
            Reg::Min(a, a, positive_hi, all16);
            Reg::Min(b, b, positive_hi, all16);
            Reg::Sub(a, a, positive_lo, all16);
            Reg::Sub(b, b, positive_lo, all16);
        } else {
            ubv2_window_codes((Reg::RegTensor<uint16_t>&)high_a, sign_bit, window_lo, window_hi, all16);
            ubv2_window_codes((Reg::RegTensor<uint16_t>&)high_b, sign_bit, window_lo, window_hi, all16);
        }
        Reg::RegTensor<uint8_t> buckets, unused;
        Reg::DeInterleave(buckets, unused, (Reg::RegTensor<uint8_t>&)high_a,
                          (Reg::RegTensor<uint8_t>&)high_b);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0,
                        Reg::HistogramsType::ACCUMULATE>(lo, buckets, all8);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1,
                        Reg::HistogramsType::ACCUMULATE>(hi, buckets, all8);
    }
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist, lo, all16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist + 128, hi, all16);
}

__simd_vf__ inline void ubv2_top8_hist_vf(__ubuf__ uint16_t *hist, __ubuf__ uint32_t *score_bits, int32_t valid) {
    Reg::RegTensor<uint16_t> lo, hi, sign_bit;
    Reg::Duplicate(lo, 0);
    Reg::Duplicate(hi, 0);
    Reg::Duplicate(sign_bit, static_cast<uint16_t>(0x8000));
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t remaining = static_cast<uint32_t>(valid);
    for (int32_t group = 0; group < (valid + 255) / 256; ++group) {
        Reg::MaskReg all8 = Reg::UpdateMask<uint8_t>(remaining);
        Reg::RegTensor<uint32_t> unused_a, high_a, unused_b, high_b;
        auto *input = score_bits + 256 * group;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_a, high_a, input);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(unused_b, high_b, input + 128);
        auto &ha = (Reg::RegTensor<uint16_t>&)high_a;
        auto &hb = (Reg::RegTensor<uint16_t>&)high_b;
        Reg::RegTensor<uint16_t> na, pa, nb, pb;
        Reg::MaskReg sa, sb;
        Reg::Compare<uint16_t, CMPMODE::GE>(sa, ha, sign_bit, all16);
        Reg::Not(na, ha, all16);
        Reg::Xor(pa, ha, sign_bit, all16);
        Reg::Select(ha, na, pa, sa);
        Reg::ShiftRights(ha, ha, static_cast<int16_t>(8), all16);
        Reg::Compare<uint16_t, CMPMODE::GE>(sb, hb, sign_bit, all16);
        Reg::Not(nb, hb, all16);
        Reg::Xor(pb, hb, sign_bit, all16);
        Reg::Select(hb, nb, pb, sb);
        Reg::ShiftRights(hb, hb, static_cast<int16_t>(8), all16);
        Reg::RegTensor<uint8_t> buckets, unused;
        Reg::DeInterleave(buckets, unused, (Reg::RegTensor<uint8_t>&)ha, (Reg::RegTensor<uint8_t>&)hb);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0,
                        Reg::HistogramsType::ACCUMULATE>(lo, buckets, all8);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1,
                        Reg::HistogramsType::ACCUMULATE>(hi, buckets, all8);
    }
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist, lo, all16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist + 128, hi, all16);
}

template <bool Positive>
__simd_vf__ inline void ubv2_sub7_hist_vf(__ubuf__ uint16_t *hist, __ubuf__ uint32_t *score_bits,
                                          int32_t valid, uint16_t target_code15) {
    Reg::RegTensor<uint16_t> lo, hi, one16, c64, b_zero, b_hi;
    Reg::Duplicate(lo, 0);
    Reg::Duplicate(hi, 0);
    Reg::Duplicate(one16, static_cast<uint16_t>(1));
    Reg::Duplicate(c64, static_cast<uint16_t>(64));
    Reg::Duplicate(b_zero, static_cast<uint16_t>(0));
    Reg::Duplicate(b_hi, static_cast<uint16_t>(129));
    Reg::RegTensor<int16_t> stgt0, stgt1;
    Reg::RegTensor<uint16_t> sign_bit, utgt0, utgt1;
    if constexpr (Positive) {
        int16_t base_s = static_cast<int16_t>((static_cast<uint32_t>(target_code15) << 1) - 0x8000u);
        Reg::Duplicate(stgt0, base_s);
        Reg::Duplicate(stgt1, static_cast<int16_t>(base_s + 1));
    } else {
        uint16_t base_u = static_cast<uint16_t>(target_code15 << 1);
        Reg::Duplicate(sign_bit, static_cast<uint16_t>(0x8000));
        Reg::Duplicate(utgt0, base_u);
        Reg::Duplicate(utgt1, static_cast<uint16_t>(base_u + 1));
    }
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t remaining = static_cast<uint32_t>(valid);
    for (int32_t group = 0; group < (valid + 255) / 256; ++group) {
        Reg::MaskReg all8 = Reg::UpdateMask<uint8_t>(remaining);
        Reg::RegTensor<uint32_t> low_a, high_a, low_b, high_b;
        auto *input = score_bits + 256 * group;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(low_a, high_a, input);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(low_b, high_b, input + 128);
        auto &la = (Reg::RegTensor<uint16_t>&)low_a;
        auto &lb = (Reg::RegTensor<uint16_t>&)low_b;
        Reg::RegTensor<uint16_t> buca, bucb;
        if constexpr (Positive) {
            auto &sha = (Reg::RegTensor<int16_t>&)high_a;
            auto &shb = (Reg::RegTensor<int16_t>&)high_b;
            Reg::RegTensor<uint16_t> sa0, sa1, sb0, sb1;
            Reg::MaskReg ma_hi, ma_lt, ma_gt, mb_hi, mb_lt, mb_gt;
            Reg::ShiftRights(sa0, la, static_cast<int16_t>(10), all16);
            Reg::Add(sa0, sa0, one16, all16);
            Reg::Add(sa1, sa0, c64, all16);
            Reg::Compare<int16_t, CMPMODE::EQ>(ma_hi, sha, stgt1, all16);
            Reg::Select(sa0, sa1, sa0, ma_hi);
            Reg::Compare<int16_t, CMPMODE::LT>(ma_lt, sha, stgt0, all16);
            Reg::Compare<int16_t, CMPMODE::GT>(ma_gt, sha, stgt1, all16);
            Reg::Select(buca, b_zero, sa0, ma_lt);
            Reg::Select(buca, b_hi, buca, ma_gt);

            Reg::ShiftRights(sb0, lb, static_cast<int16_t>(10), all16);
            Reg::Add(sb0, sb0, one16, all16);
            Reg::Add(sb1, sb0, c64, all16);
            Reg::Compare<int16_t, CMPMODE::EQ>(mb_hi, shb, stgt1, all16);
            Reg::Select(sb0, sb1, sb0, mb_hi);
            Reg::Compare<int16_t, CMPMODE::LT>(mb_lt, shb, stgt0, all16);
            Reg::Compare<int16_t, CMPMODE::GT>(mb_gt, shb, stgt1, all16);
            Reg::Select(bucb, b_zero, sb0, mb_lt);
            Reg::Select(bucb, b_hi, bucb, mb_gt);
        } else {
            auto &ha = (Reg::RegTensor<uint16_t>&)high_a;
            auto &hb = (Reg::RegTensor<uint16_t>&)high_b;
            Reg::RegTensor<uint16_t> nha, pha, nla, oha, ola, sa0, sa1;
            Reg::MaskReg sga, ma_hi, ma_lt, ma_gt;
            Reg::Compare<uint16_t, CMPMODE::GE>(sga, ha, sign_bit, all16);
            Reg::Not(nha, ha, all16);
            Reg::Xor(pha, ha, sign_bit, all16);
            Reg::Select(oha, nha, pha, sga);
            Reg::Not(nla, la, all16);
            Reg::Select(ola, nla, la, sga);
            Reg::ShiftRights(sa0, ola, static_cast<int16_t>(10), all16);
            Reg::Add(sa0, sa0, one16, all16);
            Reg::Add(sa1, sa0, c64, all16);
            Reg::Compare<uint16_t, CMPMODE::EQ>(ma_hi, oha, utgt1, all16);
            Reg::Select(sa0, sa1, sa0, ma_hi);
            Reg::Compare<uint16_t, CMPMODE::LT>(ma_lt, oha, utgt0, all16);
            Reg::Compare<uint16_t, CMPMODE::GT>(ma_gt, oha, utgt1, all16);
            Reg::Select(buca, b_zero, sa0, ma_lt);
            Reg::Select(buca, b_hi, buca, ma_gt);

            Reg::RegTensor<uint16_t> nhb, phb, nlb, ohb, olb, sb0, sb1;
            Reg::MaskReg sgb, mb_hi, mb_lt, mb_gt;
            Reg::Compare<uint16_t, CMPMODE::GE>(sgb, hb, sign_bit, all16);
            Reg::Not(nhb, hb, all16);
            Reg::Xor(phb, hb, sign_bit, all16);
            Reg::Select(ohb, nhb, phb, sgb);
            Reg::Not(nlb, lb, all16);
            Reg::Select(olb, nlb, lb, sgb);
            Reg::ShiftRights(sb0, olb, static_cast<int16_t>(10), all16);
            Reg::Add(sb0, sb0, one16, all16);
            Reg::Add(sb1, sb0, c64, all16);
            Reg::Compare<uint16_t, CMPMODE::EQ>(mb_hi, ohb, utgt1, all16);
            Reg::Select(sb0, sb1, sb0, mb_hi);
            Reg::Compare<uint16_t, CMPMODE::LT>(mb_lt, ohb, utgt0, all16);
            Reg::Compare<uint16_t, CMPMODE::GT>(mb_gt, ohb, utgt1, all16);
            Reg::Select(bucb, b_zero, sb0, mb_lt);
            Reg::Select(bucb, b_hi, bucb, mb_gt);
        }
        Reg::RegTensor<uint8_t> buckets, unused;
        Reg::DeInterleave(buckets, unused, (Reg::RegTensor<uint8_t>&)buca, (Reg::RegTensor<uint8_t>&)bucb);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0,
                        Reg::HistogramsType::ACCUMULATE>(lo, buckets, all8);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1,
                        Reg::HistogramsType::ACCUMULATE>(hi, buckets, all8);
    }
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist, lo, all16);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(hist + 128, hi, all16);
}

static __aicore__ inline float ubv2_code15_floor(uint32_t code) {
    uint32_t word = code << 17;
    word = word & 0x80000000u ? word ^ 0x80000000u : ~word;
    return __builtin_bit_cast(float, word);
}

static __aicore__ inline float ubv2_code22_floor(uint32_t code22) {
    uint32_t word = code22 << 10;
    word = word & 0x80000000u ? word ^ 0x80000000u : ~word;
    return __builtin_bit_cast(float, word);
}

static __aicore__ inline int32_t ubv2_find_15bit_bucket(__ubuf__ float *vals, __ubuf__ uint16_t *hist,
                                                        int32_t count, int32_t rank,
                                                        int32_t hint_origin,
                                                        int32_t &out_origin, int32_t &out_b) {
    auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(vals);
    int32_t origin = hint_origin;
    if (origin >= 1 && origin + 255 < 32767) {
        if (origin >= 0x4000) ubv2_win_hist_vf<true>(hist, score_words, count, static_cast<uint16_t>(origin));
        else ubv2_win_hist_vf<false>(hist, score_words, count, static_cast<uint16_t>(origin));
        pipe_barrier(PIPE_ALL);
        int32_t b = 0, lim = 255;
        while (b < lim) {
            int32_t m = (b + lim) / 2;
            if (hist[m] >= rank) lim = m;
            else b = m + 1;
        }
        if (b > 0 && b < 255) {
            out_origin = origin;
            out_b = b;
            return 1;
        }
    }
    ubv2_top8_hist_vf(hist, score_words, count);
    pipe_barrier(PIPE_ALL);
    int32_t b8 = 0, lim8 = 255;
    while (b8 < lim8) {
        int32_t m = (b8 + lim8) / 2;
        if (hist[m] >= rank) lim8 = m;
        else b8 = m + 1;
    }
    origin = b8 * 128 - 64;
    if (origin < 1) origin = 1;
    if (origin + 255 >= 32767) origin = 32766 - 255;
    if (origin >= 0x4000) ubv2_win_hist_vf<true>(hist, score_words, count, static_cast<uint16_t>(origin));
    else ubv2_win_hist_vf<false>(hist, score_words, count, static_cast<uint16_t>(origin));
    pipe_barrier(PIPE_ALL);
    int32_t b = 0, lim = 255;
    while (b < lim) {
        int32_t m = (b + lim) / 2;
        if (hist[m] >= rank) lim = m;
        else b = m + 1;
    }
    if (b > 0 && b < 255) {
        out_origin = origin;
        out_b = b;
        return 1;
    }
    return 0;
}

template <bool Direct, bool Inclusive>
__simd_vf__ inline void ubv2_emit_idx_vf(__ubuf__ int32_t *out_idx,
                                         __ubuf__ float *cand_v, __ubuf__ int32_t *cand_i,
                                         uint32_t count, float thresh) {
    Reg::RegTensor<float> vth;
    Reg::Duplicate(vth, thresh);
    Reg::UnalignRegForStore align_i;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    uint32_t rem = count;
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<float> sc;
        Reg::RegTensor<int32_t> id, pi;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(rem);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sc, cand_v + 64 * g);
        if constexpr (Direct) {
            Reg::Arange(id, 64 * g);
        } else {
            Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(id, cand_i + 64 * g);
        }
        if constexpr (Inclusive) {
            Reg::Compare<float, CMPMODE::GE>(keep, sc, vth, live);
        } else {
            Reg::Compare<float, CMPMODE::GT>(keep, sc, vth, live);
        }
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(pi, id, keep);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(out_idx, pi, align_i);
    }
    Reg::StoreUnAlignPost(out_idx, align_i);
}

__simd_vf__ inline void ubv2_emit_band_pos_vf(__ubuf__ int32_t *out_pos, __ubuf__ float *cand_v,
                                              uint32_t count, float lower, float upper) {
    Reg::RegTensor<float> vlo, vhi;
    Reg::Duplicate(vlo, lower);
    Reg::Duplicate(vhi, upper);
    Reg::UnalignRegForStore align_p;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    uint32_t rem = count;
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<float> sc;
        Reg::RegTensor<int32_t> pos, pp;
        Reg::MaskReg m_ge, m_le, keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(rem);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sc, cand_v + 64 * g);
        Reg::Compare<float, CMPMODE::GE>(m_ge, sc, vlo, live);
        Reg::Compare<float, CMPMODE::LE>(m_le, sc, vhi, live);
        Reg::MaskAnd(keep, m_ge, m_le, live);
        Reg::Arange(pos, 64 * g);
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(pp, pos, keep);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(out_pos, pp, align_p);
    }
    Reg::StoreUnAlignPost(out_pos, align_p);
}

__simd_vf__ inline void ubv2_count_band_vf(__ubuf__ int32_t *out_cnt, __ubuf__ float *cand_v,
                                           uint32_t count, float lower, float upper) {
    Reg::RegTensor<float> vlo, vhi;
    Reg::Duplicate(vlo, lower);
    Reg::Duplicate(vhi, upper);
    Reg::RegTensor<int32_t> acc, one;
    Reg::Duplicate(acc, 0);
    Reg::Duplicate(one, 1);
    Reg::MaskReg all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    uint32_t rem = count;
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<float> sc;
        Reg::MaskReg m_ge, m_le, keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(rem);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sc, cand_v + 64 * g);
        Reg::Compare<float, CMPMODE::GE>(m_ge, sc, vlo, live);
        Reg::Compare<float, CMPMODE::LE>(m_le, sc, vhi, live);
        Reg::MaskAnd(keep, m_ge, m_le, live);
        Reg::Add(acc, acc, one, keep);
    }
    Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(out_cnt, acc, all);
}

__simd_vf__ inline void ubv2_compact_v_vf(__ubuf__ float *cand_v, uint32_t count, float cutoff) {
    Reg::RegTensor<float> vcut;
    Reg::Duplicate(vcut, cutoff);
    Reg::UnalignRegForStore align_v;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    uint32_t rem = count;
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<float> sc, pv;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(rem);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sc, cand_v + 64 * g);
        Reg::Compare<float, CMPMODE::GT>(keep, sc, vcut, live);
        Reg::Squeeze<float, Reg::GatherMaskMode::STORE_REG>(pv, sc, keep);
        Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(cand_v, pv, align_v);
    }
    Reg::StoreUnAlignPost(cand_v, align_v);
}

template <bool PilotArange>
__simd_vf__ inline void ubv2_compact_i_vf(__ubuf__ float *src_v, __ubuf__ int32_t *cand_i,
                                          uint32_t count, float cutoff) {
    Reg::RegTensor<float> vcut;
    Reg::Duplicate(vcut, cutoff);
    Reg::UnalignRegForStore align_i;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    uint32_t rem = count;
    int32_t groups = (count + 63) / 64;
    for (int32_t g = 0; g < groups; ++g) {
        Reg::RegTensor<float> sc;
        Reg::RegTensor<int32_t> id, pi;
        Reg::MaskReg keep;
        Reg::MaskReg live = Reg::UpdateMask<float>(rem);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sc, src_v + 64 * g);
        if constexpr (PilotArange) {
            Reg::Arange(id, 64 * g);
        } else {
            Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(id, cand_i + 64 * g);
        }
        Reg::Compare<float, CMPMODE::GT>(keep, sc, vcut, live);
        Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(pi, id, keep);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(cand_i, pi, align_i);
    }
    Reg::StoreUnAlignPost(cand_i, align_i);
}

__simd_vf__ inline void ubv2_bcast_cut_cnt_vf(__ubuf__ float *cut_row, __ubuf__ int32_t *cnt_row,
                                              float cut_val, int32_t cnt_val) {
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> vc;
    Reg::RegTensor<int32_t> vn;
    Reg::Duplicate(vc, cut_val);
    Reg::Duplicate(vn, cnt_val);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(cut_row, vc, all);
    Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM>(cnt_row, vn, all);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubv2_pilot_4rows(__ubuf__ float *cand_v_base, __ubuf__ int32_t *cand_i_base,
                      __ubuf__ uint16_t *hist, __ubuf__ float *cut_ub, __ubuf__ int32_t *cnt_ub,
                      __ubuf__ int32_t *hint_box, int32_t cap, int32_t pilot_n, int32_t k_pilot) {
    int32_t hint = hint_box[0];
    int32_t rank = pilot_n - k_pilot + 1;
    for (int32_t r = 0; r < 4; ++r) {
        __ubuf__ float *cv = cand_v_base + r * cap;
        __ubuf__ int32_t *ci = cand_i_base + r * cap;
        int32_t origin = 0, b = 0;
        int32_t ok = ubv2_find_15bit_bucket(cv, hist, pilot_n, rank, hint, origin, b);
        if (!ok) {
            ubv2_bcast_cut_cnt_vf(cut_ub + r * 64, cnt_ub + r * 64, -__builtin_inff(), 0);
            continue;
        }
        int32_t code15 = origin + b;
        hint = code15 - 128;
        if (hint < 1) hint = 1;
        if (hint + 255 >= 32767) hint = 32766 - 255;
        float cut = ubv2_code15_floor(code15);
        ubv2_compact_i_vf<true>(cv, ci, static_cast<uint32_t>(pilot_n), cut);
        pipe_barrier(PIPE_ALL);
        int32_t cnt = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        ubv2_compact_v_vf(cv, static_cast<uint32_t>(pilot_n), cut);
        ubv2_bcast_cut_cnt_vf(cut_ub + r * 64, cnt_ub + r * 64, cut, cnt);
        pipe_barrier(PIPE_ALL);
    }
    hint_box[0] = hint;
}

extern "C" __aicore__ __attribute__((always_inline))
void ubv2_recompact_4rows(__ubuf__ float *cand_v_base, __ubuf__ int32_t *cand_i_base,
                          __ubuf__ uint16_t *hist, __ubuf__ float *cut_ub, __ubuf__ int32_t *cnt_ub,
                          int32_t cap, int32_t trigger, int32_t target, float delta) {
    for (int32_t r = 0; r < 4; ++r) {
        int32_t cnt = cnt_ub[r * 64];
        if (cnt < trigger || cnt > cap) continue;
        __ubuf__ float *cv = cand_v_base + r * cap;
        __ubuf__ int32_t *ci = cand_i_base + r * cap;
        float old_cut = cut_ub[r * 64];
        uint32_t bits = __builtin_bit_cast(uint32_t, old_cut);
        int32_t hint_origin = -1;
        if ((bits & 0x7f800000u) != 0x7f800000u) {
            uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
            hint_origin = static_cast<int32_t>(ordered >> 17) - 2;
        }
        int32_t rank = cnt - target + 1;
        int32_t origin = 0, b = 0;
        if (!ubv2_find_15bit_bucket(cv, hist, cnt, rank, hint_origin, origin, b)) continue;
        int32_t code15 = origin + b;
        float b_lo = ubv2_code15_floor(code15);
        float b_hi = ubv2_code15_floor(code15 + 1);
        float new_cut = b_lo - 2.0f * delta;
        int32_t expected_kept = cnt - hist[b];
        if (b_hi - b_lo > 3.0f * delta && expected_kept < 2200) {
            auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(cv);
            if (code15 >= 0x4000) ubv2_sub7_hist_vf<true>(hist, score_words, cnt, static_cast<uint16_t>(code15));
            else ubv2_sub7_hist_vf<false>(hist, score_words, cnt, static_cast<uint16_t>(code15));
            pipe_barrier(PIPE_ALL);
            int32_t b2 = 1, lim2 = 128;
            while (b2 < lim2) {
                int32_t m = (b2 + lim2) / 2;
                if (hist[m] >= rank) lim2 = m;
                else b2 = m + 1;
            }
            uint32_t code22 = (static_cast<uint32_t>(code15) << 7) + static_cast<uint32_t>(b2 - 1);
            float f_lo = ubv2_code22_floor(code22);
            new_cut = f_lo - 2.0f * delta;
            uint32_t ncb = __builtin_bit_cast(uint32_t, new_cut);
            if ((ncb & 0x7f800000u) == 0x7f800000u) continue;
            int32_t c22_nc = static_cast<int32_t>((ncb & 0x80000000u ? ~ncb : ncb ^ 0x80000000u) >> 10);
            int32_t s_nc = c22_nc - (code15 << 7) + 1;
            if (s_nc < 1 || s_nc > 128) continue;
            int32_t kept_est = cnt - hist[s_nc - 1];
            if (kept_est < 2200 || kept_est > trigger - 64) continue;
        } else {
            uint32_t ncb = __builtin_bit_cast(uint32_t, new_cut);
            if ((ncb & 0x7f800000u) == 0x7f800000u) continue;
            int32_t c15_nc = static_cast<int32_t>((ncb & 0x80000000u ? ~ncb : ncb ^ 0x80000000u) >> 17) - origin;
            if (c15_nc <= 0 || c15_nc >= 255) continue;
            int32_t kept_est = cnt - hist[c15_nc - 1];
            if (kept_est < 2200 || kept_est > trigger - 64) continue;
        }
        if (!(new_cut > old_cut)) continue;
        ubv2_compact_i_vf<false>(cv, ci, static_cast<uint32_t>(cnt), new_cut);
        pipe_barrier(PIPE_ALL);
        int32_t new_cnt = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
        ubv2_compact_v_vf(cv, static_cast<uint32_t>(cnt), new_cut);
        ubv2_bcast_cut_cnt_vf(cut_ub + r * 64, cnt_ub + r * 64, new_cut, new_cnt);
        pipe_barrier(PIPE_ALL);
    }
}

template <bool Direct>
static __aicore__ inline void ubv2_select_impl(__ubuf__ float *cand_v, __ubuf__ int32_t *cand_i,
                                               __ubuf__ int32_t *strict, __ubuf__ int32_t *band,
                                               __ubuf__ uint16_t *hist, __ubuf__ int32_t *counter,
                                               __ubuf__ float *tv, __ubuf__ int32_t *ti,
                                               __ubuf__ int32_t *hint_box,
                                               int32_t count, int32_t topk, float cut_hint,
                                               float delta, int32_t band_cap) {
    counter[0] = -1;
    counter[1] = 0;
    int32_t hint_origin = -1;
    if constexpr (Direct) {
        hint_origin = hint_box[1];
    } else {
        uint32_t bits = __builtin_bit_cast(uint32_t, cut_hint);
        if ((bits & 0x7f800000u) != 0x7f800000u) {
            uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
            hint_origin = static_cast<int32_t>(ordered >> 17) - 2;
        }
    }
    int32_t origin = 0, b = 0;
    int32_t rank = count - topk + 1;
    if (!ubv2_find_15bit_bucket(cand_v, hist, count, rank, hint_origin, origin, b)) return;

    int32_t code15 = origin + b;
    if constexpr (Direct) {
        int32_t nh = code15 - 128;
        if (nh < 1) nh = 1;
        if (nh + 255 >= 32767) nh = 32766 - 255;
        hint_box[1] = nh;
    }
    float b_lo = ubv2_code15_floor(code15);
    float b_hi = ubv2_code15_floor(code15 + 1);

    float cut_lo = b_lo - 1.25f * delta;
    float cut_hi = b_hi + 1.25f * delta;
    if (b_hi - b_lo > 3.0f * delta) {
        auto *score_words = reinterpret_cast<__ubuf__ uint32_t *>(cand_v);
        if (code15 >= 0x4000) ubv2_sub7_hist_vf<true>(hist, score_words, count, static_cast<uint16_t>(code15));
        else ubv2_sub7_hist_vf<false>(hist, score_words, count, static_cast<uint16_t>(code15));
        pipe_barrier(PIPE_ALL);
        int32_t b2 = 1, lim2 = 128;
        while (b2 < lim2) {
            int32_t m = (b2 + lim2) / 2;
            if (hist[m] >= rank) lim2 = m;
            else b2 = m + 1;
        }
        uint32_t code22 = (static_cast<uint32_t>(code15) << 7) + static_cast<uint32_t>(b2 - 1);
        float f_lo = ubv2_code22_floor(code22);
        float f_hi = ubv2_code22_floor(code22 + 1);
        cut_lo = f_lo - 1.25f * delta;
        cut_hi = f_hi + 1.25f * delta;
        uint32_t flo_b = __builtin_bit_cast(uint32_t, cut_lo);
        uint32_t fhi_b = __builtin_bit_cast(uint32_t, cut_hi);
        if ((flo_b & 0x7f800000u) == 0x7f800000u || (fhi_b & 0x7f800000u) == 0x7f800000u) return;
        int32_t c22_lo = static_cast<int32_t>((flo_b & 0x80000000u ? ~flo_b : flo_b ^ 0x80000000u) >> 10);
        int32_t c22_hi = static_cast<int32_t>((fhi_b & 0x80000000u ? ~fhi_b : fhi_b ^ 0x80000000u) >> 10);
        int32_t base22 = code15 << 7;
        int32_t s_lo = c22_lo - base22 + 1;
        int32_t s_hi = c22_hi - base22 + 1;
        if (s_lo >= 1 && s_lo <= 128 && hist[s_lo - 1] == count - topk) {
            float cut_exact = ubv2_code22_floor(static_cast<uint32_t>(c22_lo));
            if (cut_exact != 0.0f) {
                ubv2_emit_idx_vf<Direct, true>(strict, cand_v, cand_i, static_cast<uint32_t>(count), cut_exact);
                pipe_barrier(PIPE_ALL);
                int32_t ns1 = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
                if (ns1 == topk) {
                    counter[0] = topk;
                    counter[1] = 0;
                    pipe_barrier(PIPE_ALL);
                    return;
                }
            }
        }
        if (s_lo >= 1 && s_hi <= 128) {
            if (hist[s_hi] - hist[s_lo - 1] > 1024) return;
        } else {
            if (hist[128] - hist[0] > 768) return;
        }
    } else {
        uint32_t blo_bits = __builtin_bit_cast(uint32_t, cut_lo);
        uint32_t bhi_bits = __builtin_bit_cast(uint32_t, cut_hi);
        if ((blo_bits & 0x7f800000u) == 0x7f800000u || (bhi_bits & 0x7f800000u) == 0x7f800000u) return;
        int32_t clo = static_cast<int32_t>((blo_bits & 0x80000000u ? ~blo_bits : blo_bits ^ 0x80000000u) >> 17) - origin;
        int32_t chi = static_cast<int32_t>((bhi_bits & 0x80000000u ? ~bhi_bits : bhi_bits ^ 0x80000000u) >> 17) - origin;
        if (clo <= 0 || chi >= 255) {
            ubv2_count_band_vf(ti, cand_v, static_cast<uint32_t>(count), cut_lo, cut_hi);
            pipe_barrier(PIPE_ALL);
            int32_t bc = 0;
            for (int32_t k = 0; k < 64; ++k) bc += ti[k];
            if (bc > band_cap) return;
        } else {
            if (hist[clo - 1] == count - topk) {
                float cut_exact = ubv2_code15_floor(static_cast<uint32_t>(origin + clo));
                if (cut_exact != 0.0f) {
                    ubv2_emit_idx_vf<Direct, true>(strict, cand_v, cand_i, static_cast<uint32_t>(count), cut_exact);
                    pipe_barrier(PIPE_ALL);
                    int32_t ns1 = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
                    if (ns1 == topk) {
                        counter[0] = topk;
                        counter[1] = 0;
                        pipe_barrier(PIPE_ALL);
                        return;
                    }
                }
            }
            if (hist[chi] - hist[clo - 1] > 1024) return;
        }
    }

    ubv2_emit_idx_vf<Direct, false>(strict, cand_v, cand_i, static_cast<uint32_t>(count), cut_hi);
    pipe_barrier(PIPE_ALL);
    int32_t ns = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
    if (ns > topk) return;
    if (ns == topk) {
        counter[0] = ns;
        counter[1] = 0;
        pipe_barrier(PIPE_ALL);
        return;
    }

    ubv2_emit_band_pos_vf(band, cand_v, static_cast<uint32_t>(count), cut_lo, cut_hi);
    pipe_barrier(PIPE_ALL);
    int32_t nb = static_cast<int32_t>(AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
    if (ns + nb < topk || nb > 1024) return;

    if (ns + nb == topk) {
        for (int32_t i = 0; i < nb; ++i) strict[ns + i] = Direct ? band[i] : cand_i[band[i]];
        counter[0] = topk;
        counter[1] = 0;
        pipe_barrier(PIPE_ALL);
        return;
    }

    if (nb > band_cap) return;
    for (int32_t i = 0; i < nb; ++i) {
        int32_t pos = band[i];
        float v = cand_v[pos];
        int32_t id = Direct ? pos : cand_i[pos];
        int32_t j = i;
        while (j > 0 && tv[j - 1] < v) {
            tv[j] = tv[j - 1];
            ti[j] = ti[j - 1];
            --j;
        }
        tv[j] = v;
        ti[j] = id;
    }
    int32_t need = topk - ns;
    float kth = tv[need - 1];
    int32_t above = 0;
    while (above < nb && tv[above] - kth > delta) ++above;
    int32_t end = above;
    while (end < nb && tv[end] - kth >= -delta) ++end;
    if (ns + end == topk) {
        for (int32_t p = 0; p < end; ++p) strict[ns + p] = ti[p];
        counter[0] = topk;
        counter[1] = 0;
    } else {
        for (int32_t p = 0; p < above; ++p) strict[ns + p] = ti[p];
        for (int32_t p = above; p < end; ++p) band[p - above] = ti[p];
        counter[0] = ns + above;
        counter[1] = end - above;
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubv2_select_candidates(__ubuf__ float *cand_v, __ubuf__ int32_t *cand_i,
                            __ubuf__ int32_t *strict, __ubuf__ int32_t *band,
                            __ubuf__ uint16_t *hist, __ubuf__ int32_t *counter,
                            __ubuf__ float *tv, __ubuf__ int32_t *ti,
                            __ubuf__ int32_t *hint_box,
                            int32_t count, int32_t topk, float cut_hint,
                            float delta, int32_t band_cap) {
    ubv2_select_impl<false>(cand_v, cand_i, strict, band, hist, counter, tv, ti, hint_box,
                            count, topk, cut_hint, delta, band_cap);
}

extern "C" __aicore__ __attribute__((always_inline))
void ubv2_select_direct(__ubuf__ float *cand_v, __ubuf__ int32_t *cand_i,
                        __ubuf__ int32_t *strict, __ubuf__ int32_t *band,
                        __ubuf__ uint16_t *hist, __ubuf__ int32_t *counter,
                        __ubuf__ float *tv, __ubuf__ int32_t *ti,
                        __ubuf__ int32_t *hint_box,
                        int32_t count, int32_t topk, float cut_hint,
                        float delta, int32_t band_cap) {
    ubv2_select_impl<true>(cand_v, cand_i, strict, band, hist, counter, tv, ti, hint_box,
                           count, topk, cut_hint, delta, band_cap);
}

__simd_vf__ inline void ubv2_pack16_vf(__ubuf__ uint16_t *dst, __ubuf__ int32_t *src) {
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    for (int32_t g = 0; g < 16; ++g) {
        Reg::RegTensor<uint32_t> lo_a, hi_a;
        auto *in_u32 = reinterpret_cast<__ubuf__ uint32_t *>(src + g * 128);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B16>(lo_a, hi_a, in_u32);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(dst + g * 128, (Reg::RegTensor<uint16_t>&)lo_a, all16);
    }
}

extern "C" __aicore__ __attribute__((always_inline))
void ubv2_pack16(__ubuf__ int32_t *dst_i32, __ubuf__ int32_t *src_i32) {
    ubv2_pack16_vf(reinterpret_cast<__ubuf__ uint16_t *>(dst_i32), src_i32);
    pipe_barrier(PIPE_ALL);
}
"""


@tla.extern(source=_UB_SELECT_V2)
def ubv2_pilot_4rows(
    cand_v_base: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cand_i_base: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    cut_ub: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cnt_ub: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hint_box: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    cap: tla.Int32,
    pilot_n: tla.Int32,
    k_pilot: tla.Int32,
) -> None: ...


@tla.extern(source=_UB_SELECT_V2)
def ubv2_recompact_4rows(
    cand_v_base: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cand_i_base: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    cut_ub: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cnt_ub: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    cap: tla.Int32,
    trigger: tla.Int32,
    target: tla.Int32,
    delta: tla.Float32,
) -> None: ...


@tla.extern(source=_UB_SELECT_V2)
def ubv2_select_candidates(
    cand_v: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cand_i: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    strict: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    counter: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    tv: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    ti: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hint_box: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    count: tla.Int32,
    topk: tla.Int32,
    cut_hint: tla.Float32,
    delta: tla.Float32,
    band_cap: tla.Int32,
) -> None: ...


@tla.extern(source=_UB_SELECT_V2)
def ubv2_select_direct(
    cand_v: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    cand_i: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    strict: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    band: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hist: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    counter: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    tv: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    ti: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    hint_box: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    count: tla.Int32,
    topk: tla.Int32,
    cut_hint: tla.Float32,
    delta: tla.Float32,
    band_cap: tla.Int32,
) -> None: ...


@tla.extern(source=_UB_SELECT_V2)
def ubv2_pack16(
    dst_i32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    src_i32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.kernel
def li_ub_compact_v2(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    last_key_block: tla.Tensor,
    out: tla.Tensor,
    band_gm: tla.Tensor,
    meta_gm: tla.Tensor,
    block_fail: tla.Tensor,
    ntiles: tla.Constexpr[int],
    first_tile: tla.Constexpr[int],
    s2: tla.Constexpr[int],
    vis_offset: tla.Constexpr[int],
    is_causal: tla.Constexpr[bool],
    partial_block: tla.Constexpr[int],
    pack_mode: tla.Constexpr[int],
    pilot_pairs_cfg: tla.Constexpr[int],
    pilot_target: tla.Constexpr[int],
    band_cap: tla.Constexpr[int],
) -> None:
    """Unified in-UB compacted LightningIndexer for sparse_mode=1 (causal) and sparse_mode=0 (full-visible)."""
    slab = tla.allocate(53952, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = 256
    half_m = 128
    kblock = 64
    head_dim = 128
    cap = 3968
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
    cand_v_base = tla.recast_ptr(slab + 16384, dtype=tla.Float32)
    cand_i_base = tla.recast_ptr(slab + 32256, dtype=tla.Int32)
    strict_p = tla.recast_ptr(slab + 48128, dtype=tla.Int32)
    band_p = tla.recast_ptr(slab + 50240, dtype=tla.Int32)
    pack_p = tla.recast_ptr(slab + 51328, dtype=tla.Int32)
    w_ub = tla.recast_ptr(slab + 52608, dtype=tla.Float32)
    w_input = tla.recast_ptr(slab + 52736, dtype=w.ptr.dtype)
    hist_p = tla.recast_ptr(slab + 52864, dtype=tla.UInt16)
    cut_ub = tla.recast_ptr(slab + 53120, dtype=tla.Float32)
    cnt_ub = tla.recast_ptr(slab + 53376, dtype=tla.Int32)
    tv_p = tla.recast_ptr(slab + 53632, dtype=tla.Float32)
    ti_p = tla.recast_ptr(slab + 53696, dtype=tla.Int32)
    cnt_sel_p = tla.recast_ptr(slab + 53760, dtype=tla.Int32)
    meta_p = tla.recast_ptr(slab + 53824, dtype=tla.Int32)
    hint_p = tla.recast_ptr(slab + 53888, dtype=tla.Int32)

    cut_t = tla.make_tensor(cut_ub, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt_ub, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    strict_t = tla.make_tensor(strict_p, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
    band_t = tla.make_tensor(band_p, tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)))
    pack16_t = tla.make_tensor(pack_p, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    pack20_t = tla.make_tensor(pack_p, tla.make_layout(tla.make_shape(1280), tla.make_stride(1)))
    cnt_sel_t = tla.make_tensor(cnt_sel_p, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    meta_t = tla.make_tensor(meta_p, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    hint_t = tla.make_tensor(hint_p, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))

    m_l1q = tla.mutex(resource="v2_l1q", id=0)
    m_l1k = (tla.mutex(resource="v2_l1k0", id=1), tla.mutex(resource="v2_l1k1", id=2))
    m_l0q = tla.mutex(resource="v2_l0q", id=3)
    m_l0k = (tla.mutex(resource="v2_l0k0", id=4), tla.mutex(resource="v2_l0k1", id=5))
    m_l0c = (tla.mutex(resource="v2_l0c0", id=6), tla.mutex(resource="v2_l0c1", id=10))
    m_w = tla.mutex(resource="v2_w", id=7)
    m_out = tla.mutex(resource="v2_out", id=8)
    m_pack = tla.mutex(resource="v2_pack", id=9)

    ready = (tla.cross_flag("v2_ready_0", mode=4), tla.cross_flag("v2_ready_1", mode=4))
    free = (tla.cross_flag("v2_free_0", mode=4), tla.cross_flag("v2_free_1", mode=4))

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
                vis_max = (vis_offset + task * 8 + 8) if tla.const_expr(is_causal) else s2
                if vis_max > s2:
                    vis_max = s2
                nkb = (vis_max + 63) // 64
                n_pairs = (nkb + 1) // 2

                gm_q = tla.make_tensor(
                    q.ptr + task * tile_m * head_dim,
                    tla.make_layout(
                        tla.make_shape(tile_m, head_dim), tla.make_stride(head_dim, 1), layoutTag=tla.arch.RowMajor
                    ),
                )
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

                for pair in tla.range(0, n_pairs, 1):
                    for slot in (0, 1):
                        kb = pair * 2 + slot
                        if slot == 0 or kb < nkb:
                            gm_k = tla.make_tensor(
                                k.ptr + (kb * kblock).to(tla.Int64) * tla.Int64(head_dim),
                                tla.make_layout(
                                    tla.make_shape(head_dim, kblock),
                                    tla.make_stride(1, head_dim),
                                    layoutTag=tla.arch.ColumnMajor,
                                ),
                            )
                            l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                            m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                            if tla.const_expr(partial_block >= 0):
                                if kb == partial_block:
                                    tail = tla.make_tensor(
                                        last_key_block.ptr,
                                        tla.make_layout(
                                            tla.make_shape(head_dim, kblock),
                                            tla.make_stride(1, head_dim),
                                            layoutTag=tla.arch.ColumnMajor,
                                        ),
                                    )
                                    tla.copy(l1_k_t, tail)
                                else:
                                    tla.copy(l1_k_t, gm_k)
                            else:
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
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        blk = tla.arch.block_idx()
        bnum = tla.arch.block_num()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        cand_v_rows = (
            tla.make_tensor(cand_v_base + 0 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_v_base + 1 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_v_base + 2 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_v_base + 3 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
        )
        cand_i_rows = (
            tla.make_tensor(cand_i_base + 0 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_i_base + 1 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_i_base + 2 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
            tla.make_tensor(cand_i_base + 3 * cap, tla.make_layout(tla.make_shape(cap), tla.make_stride(1))),
        )
        hint_t[0] = -1
        hint_t[1] = -1
        any_fail = tla.Int32(0)

        n_waves = (n_active + bnum - 1) // bnum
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
                vis_max = (vis_offset + task * 8 + 8) if tla.const_expr(is_causal) else s2
                if vis_max > s2:
                    vis_max = s2
                vis_aiv_min = (vis_offset + task * 8 + sub_id * 4 + 1) if tla.const_expr(is_causal) else s2
                nkb = (vis_max + 63) // 64
                n_pairs = (nkb + 1) // 2
                direct_mode = vis_max <= cap

                gm_w = tla.make_tensor(
                    w.ptr + (task * 8 + sub_id * 4) * 32,
                    tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                )
                w_t = tla.make_tensor(w_input, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
                m_w.lock(pipe=tla.pipes.MTE2)
                tla.copy(w_t, gm_w)
                m_w.unlock(pipe=tla.pipes.MTE2)
                m_w.lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(w.ptr.dtype == tla.BFloat16):
                    li_widen_key_bf16(w_ub, w_input)
                elif tla.const_expr(w.ptr.dtype == tla.Float16):
                    li_widen_key_fp16(w_ub, w_input)
                else:
                    with tla.vec.func(mode="simd"):
                        w_dst = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
                        for wc in tla.range_constexpr(0, 2, 1):
                            tla.tile_view(w_dst, tla.make_shape(64), tla.make_coord(wc)).store(
                                tla.tile_view(w_t, tla.make_shape(64), tla.make_coord(wc)).load()
                            )
                tla.pipe_barrier(tla.pipes.ALL)
                w_2d = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(4, 32), tla.make_stride(32, 1)))

                if direct_mode:
                    for pair_d in tla.range(0, n_pairs, 1):
                        for slot_d in (0, 1):
                            kb_d = pair_d * 2 + slot_d
                            if slot_d == 0 or kb_d < nkb:
                                tla.cross_core_wait_flag(ready[slot_d], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_wait_flag(ready[slot_d], tla.pipes.VECTOR, aiv_id=1)
                                raw_view_d = tla.make_tensor(
                                    raw_ub[slot_d],
                                    tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                                )
                                with tla.vec.func(mode="simd"):
                                    zero_fd = tla.full(0.0, tla.Float32)
                                    mask64_d, _ = tla.update_mask(64, tla.Float32)
                                    for rd in tla.range_constexpr(0, 4, 1):
                                        acc0 = tla.full(0.0, tla.Float32)
                                        acc1 = tla.full(0.0, tla.Float32)
                                        for hd in tla.range(0, 16, 1):
                                            w0 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(rd, hd)).load(
                                                params=tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_BRC_B32
                                                )
                                            )
                                            h0 = tla.tile_view(
                                                raw_view_d, tla.make_shape(64), tla.make_coord(rd * 32 + hd)
                                            )
                                            acc0 = li_fma(tla.max(h0.load(), zero_fd), w0, acc0)
                                            h2 = hd + 16
                                            w1 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(rd, h2)).load(
                                                params=tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_BRC_B32
                                                )
                                            )
                                            h1 = tla.tile_view(
                                                raw_view_d, tla.make_shape(64), tla.make_coord(rd * 32 + h2)
                                            )
                                            acc1 = li_fma(tla.max(h1.load(), zero_fd), w1, acc1)
                                        acc0 = tla.add(acc0, acc1, mask=mask64_d)
                                        tla.tile_view(cand_v_rows[rd], tla.make_shape(64), tla.make_coord(kb_d)).store(
                                            acc0, mask=mask64_d
                                        )
                                tla.cross_core_set_flag(free[slot_d], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_set_flag(free[slot_d], tla.pipes.VECTOR, aiv_id=1)
                else:
                    pilot_pairs = pilot_pairs_cfg
                    pilot_n = pilot_pairs * 128
                    for pair1 in tla.range(0, pilot_pairs, 1):
                        for slot1 in (0, 1):
                            kb1 = pair1 * 2 + slot1
                            tla.cross_core_wait_flag(ready[slot1], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_wait_flag(ready[slot1], tla.pipes.VECTOR, aiv_id=1)
                            raw_view1 = tla.make_tensor(
                                raw_ub[slot1], tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1))
                            )
                            with tla.vec.func(mode="simd"):
                                zero_f1 = tla.full(0.0, tla.Float32)
                                mask64_1, _ = tla.update_mask(64, tla.Float32)
                                for r1 in tla.range_constexpr(0, 4, 1):
                                    acc0 = tla.full(0.0, tla.Float32)
                                    acc1 = tla.full(0.0, tla.Float32)
                                    for head1 in tla.range(0, 16, 1):
                                        w0 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(r1, head1)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        h0 = tla.tile_view(
                                            raw_view1, tla.make_shape(64), tla.make_coord(r1 * 32 + head1)
                                        )
                                        acc0 = li_fma(tla.max(h0.load(), zero_f1), w0, acc0)
                                        h2 = head1 + 16
                                        w1 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(r1, h2)).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        h1 = tla.tile_view(raw_view1, tla.make_shape(64), tla.make_coord(r1 * 32 + h2))
                                        acc1 = li_fma(tla.max(h1.load(), zero_f1), w1, acc1)
                                    acc0 = tla.add(acc0, acc1, mask=mask64_1)
                                    tla.tile_view(cand_v_rows[r1], tla.make_shape(64), tla.make_coord(kb1)).store(
                                        acc0, mask=mask64_1
                                    )
                            tla.cross_core_set_flag(free[slot1], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_set_flag(free[slot1], tla.pipes.VECTOR, aiv_id=1)

                    k_pil = (tla.Int32(pilot_target * pilot_n) + vis_aiv_min // 2) // vis_aiv_min
                    if k_pil < 20:
                        k_pil = 20
                    if k_pil > pilot_n - 16:
                        k_pil = pilot_n - 16
                    tla.pipe_barrier(tla.pipes.ALL)
                    ubv2_pilot_4rows(
                        cand_v_base,
                        cand_i_base,
                        hist_p,
                        cut_ub,
                        cnt_ub,
                        hint_p,
                        tla.Int32(cap),
                        tla.Int32(pilot_n),
                        k_pil,
                    )

                    full_pairs = (
                        (vis_aiv_min // 128)
                        if tla.const_expr(is_causal)
                        else ((s2 // 128) if tla.const_expr(partial_block >= 0) else n_pairs)
                    )
                    if full_pairs < pilot_pairs:
                        full_pairs = pilot_pairs
                    if full_pairs > n_pairs:
                        full_pairs = n_pairs

                    pairs_since_chk = tla.Int32(0)
                    for pair2 in tla.range(pilot_pairs, full_pairs, 1):
                        for slot2 in (0, 1):
                            kb2 = pair2 * 2 + slot2
                            tla.cross_core_wait_flag(ready[slot2], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_wait_flag(ready[slot2], tla.pipes.VECTOR, aiv_id=1)
                            raw_view2 = tla.make_tensor(
                                raw_ub[slot2],
                                tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                            )
                            with tla.vec.func(mode="simd"):
                                zero_f2 = tla.full(0.0, tla.Float32)
                                mask64_2, _ = tla.update_mask(64, tla.Float32)
                                lanes = tla.arange(0, dtype=tla.Int32)
                                zero_i = tla.full(0, tla.Int32)
                                one_i = tla.full(1, tla.Int32)
                                cap_v = tla.full(cap, tla.Int32)
                                k_idx = tla.add(lanes, kb2 * 64)
                                for r2 in tla.range_constexpr(0, 4, 1):
                                    acc2_0 = tla.full(0.0, tla.Float32)
                                    acc2_1 = tla.full(0.0, tla.Float32)
                                    for head2 in tla.range(0, 16, 1):
                                        w2_0 = tla.tile_view(
                                            w_2d, tla.make_shape(1, 1), tla.make_coord(r2, head2)
                                        ).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        h2_0 = tla.tile_view(
                                            raw_view2, tla.make_shape(64), tla.make_coord(r2 * 32 + head2)
                                        )
                                        acc2_0 = li_fma(tla.max(h2_0.load(), zero_f2), w2_0, acc2_0)
                                        h2_idx = head2 + 16
                                        w2_1 = tla.tile_view(
                                            w_2d, tla.make_shape(1, 1), tla.make_coord(r2, h2_idx)
                                        ).load(
                                            params=tla.params.NormalLoadParams(
                                                load_dist=tla.params.LoadDist.DIST_BRC_B32
                                            )
                                        )
                                        h2_1 = tla.tile_view(
                                            raw_view2, tla.make_shape(64), tla.make_coord(r2 * 32 + h2_idx)
                                        )
                                        acc2_1 = li_fma(tla.max(h2_1.load(), zero_f2), w2_1, acc2_1)
                                    acc2_0 = tla.add(acc2_0, acc2_1, mask=mask64_2)
                                    cutoff = tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(r2)).load()
                                    keep = tla.cmp(acc2_0, cutoff, "gt")
                                    n = tla.full(
                                        tla.add(zero_i, one_i, mask=keep).reduce(tla.ReductionOp.ADD, mask=mask64_2),
                                        tla.Int32,
                                    )
                                    base = tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(r2)).load()
                                    pos = tla.add(base, lanes)
                                    wm = tla.bitwise_and(tla.cmp(lanes, n, "lt"), tla.cmp(pos, cap_v, "lt"))
                                    tla.scatter(
                                        cand_v_rows[r2], tla.squeeze(acc2_0, keep), pos.bitcast(tla.UInt32), mask=wm
                                    )
                                    tla.scatter(
                                        cand_i_rows[r2], tla.squeeze(k_idx, keep), pos.bitcast(tla.UInt32), mask=wm
                                    )
                                    tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(r2)).store(tla.add(base, n))
                            tla.cross_core_set_flag(free[slot2], tla.pipes.VECTOR, aiv_id=0)
                            tla.cross_core_set_flag(free[slot2], tla.pipes.VECTOR, aiv_id=1)

                        pairs_since_chk = pairs_since_chk + 1
                        if pairs_since_chk == 6 and pair2 + 1 < n_pairs:
                            pairs_since_chk = tla.Int32(0)
                            tla.pipe_barrier(tla.pipes.ALL)
                            if cnt_t[0] >= 3200 or cnt_t[64] >= 3200 or cnt_t[128] >= 3200 or cnt_t[192] >= 3200:
                                ubv2_recompact_4rows(
                                    cand_v_base,
                                    cand_i_base,
                                    hist_p,
                                    cut_ub,
                                    cnt_ub,
                                    tla.Int32(cap),
                                    tla.Int32(3200),
                                    tla.Int32(2560),
                                    tla.Float32(K._BAND),
                                )

                    for pair_t in tla.range(full_pairs, n_pairs, 1):
                        for slot_t in (0, 1):
                            kb_t = pair_t * 2 + slot_t
                            if slot_t == 0 or kb_t < nkb:
                                tla.cross_core_wait_flag(ready[slot_t], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_wait_flag(ready[slot_t], tla.pipes.VECTOR, aiv_id=1)
                                raw_view_t = tla.make_tensor(
                                    raw_ub[slot_t],
                                    tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1)),
                                )
                                with tla.vec.func(mode="simd"):
                                    zero_ft = tla.full(0.0, tla.Float32)
                                    mask64_t, _ = tla.update_mask(64, tla.Float32)
                                    lanes_t = tla.arange(0, dtype=tla.Int32)
                                    zero_it = tla.full(0, tla.Int32)
                                    one_it = tla.full(1, tla.Int32)
                                    cap_vt = tla.full(cap, tla.Int32)
                                    k_idx_t = tla.add(lanes_t, kb_t * 64)
                                    for rt in tla.range_constexpr(0, 4, 1):
                                        acct_0 = tla.full(0.0, tla.Float32)
                                        acct_1 = tla.full(0.0, tla.Float32)
                                        for head_t in tla.range(0, 16, 1):
                                            wt_0 = tla.tile_view(
                                                w_2d, tla.make_shape(1, 1), tla.make_coord(rt, head_t)
                                            ).load(
                                                params=tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_BRC_B32
                                                )
                                            )
                                            ht_0 = tla.tile_view(
                                                raw_view_t, tla.make_shape(64), tla.make_coord(rt * 32 + head_t)
                                            )
                                            acct_0 = li_fma(tla.max(ht_0.load(), zero_ft), wt_0, acct_0)
                                            ht_idx = head_t + 16
                                            wt_1 = tla.tile_view(
                                                w_2d, tla.make_shape(1, 1), tla.make_coord(rt, ht_idx)
                                            ).load(
                                                params=tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_BRC_B32
                                                )
                                            )
                                            ht_1 = tla.tile_view(
                                                raw_view_t, tla.make_shape(64), tla.make_coord(rt * 32 + ht_idx)
                                            )
                                            acct_1 = li_fma(tla.max(ht_1.load(), zero_ft), wt_1, acct_1)
                                        acct_0 = tla.add(acct_0, acct_1, mask=mask64_t)
                                        cutoff_t = tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(rt)).load()
                                        keep_t = tla.cmp(acct_0, cutoff_t, "gt")
                                        if tla.const_expr(is_causal):
                                            vr = vis_aiv_min + rt
                                            keep_t = tla.bitwise_and(
                                                tla.cmp(k_idx_t, tla.full(vr, tla.Int32), "lt"), keep_t
                                            )
                                        elif tla.const_expr(partial_block >= 0):
                                            keep_t = tla.bitwise_and(
                                                tla.cmp(k_idx_t, tla.full(s2, tla.Int32), "lt"), keep_t
                                            )
                                        nt_cnt = tla.full(
                                            tla.add(zero_it, one_it, mask=keep_t).reduce(
                                                tla.ReductionOp.ADD, mask=mask64_t
                                            ),
                                            tla.Int32,
                                        )
                                        baset = tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(rt)).load()
                                        post = tla.add(baset, lanes_t)
                                        wmt = tla.bitwise_and(
                                            tla.cmp(lanes_t, nt_cnt, "lt"), tla.cmp(post, cap_vt, "lt")
                                        )
                                        tla.scatter(
                                            cand_v_rows[rt],
                                            tla.squeeze(acct_0, keep_t),
                                            post.bitcast(tla.UInt32),
                                            mask=wmt,
                                        )
                                        tla.scatter(
                                            cand_i_rows[rt],
                                            tla.squeeze(k_idx_t, keep_t),
                                            post.bitcast(tla.UInt32),
                                            mask=wmt,
                                        )
                                        tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(rt)).store(
                                            tla.add(baset, nt_cnt)
                                        )
                                tla.cross_core_set_flag(free[slot_t], tla.pipes.VECTOR, aiv_id=0)
                                tla.cross_core_set_flag(free[slot_t], tla.pipes.VECTOR, aiv_id=1)

                m_w.unlock(pipe=tla.pipes.VECTOR)
                tla.pipe_barrier(tla.pipes.ALL)

                for rsub in tla.range_constexpr(0, 4, 1):
                    row = task * 8 + sub_id * 4 + rsub
                    vr_sel = (vis_aiv_min + rsub) if tla.const_expr(is_causal) else s2
                    if vr_sel > s2:
                        vr_sel = s2
                    nc = vr_sel if direct_mode else cnt_t[rsub * 64]
                    ns = tla.Int32(-1)
                    nb = tla.Int32(0)
                    m_out.lock(pipe=tla.pipes.VECTOR)
                    if nc >= 2048 and nc <= cap:
                        if direct_mode:
                            ubv2_select_direct(
                                cand_v_base + rsub * cap,
                                cand_i_base + rsub * cap,
                                strict_p,
                                band_p,
                                hist_p,
                                cnt_sel_p,
                                tv_p,
                                ti_p,
                                hint_p,
                                nc,
                                tla.Int32(2048),
                                tla.Float32(0.0),
                                tla.Float32(K._BAND),
                                tla.Int32(band_cap),
                            )
                        else:
                            ubv2_select_candidates(
                                cand_v_base + rsub * cap,
                                cand_i_base + rsub * cap,
                                strict_p,
                                band_p,
                                hist_p,
                                cnt_sel_p,
                                tv_p,
                                ti_p,
                                hint_p,
                                nc,
                                tla.Int32(2048),
                                cut_t[rsub * 64],
                                tla.Float32(K._BAND),
                                tla.Int32(band_cap),
                            )
                        ns = cnt_sel_t[0]
                        nb = cnt_sel_t[1]
                    ok_row = nc >= 2048 and nc <= cap and ns >= 0 and ns <= 2048 and ns + nb >= 2048 and nb <= band_cap
                    if tla.const_expr(pack_mode == 1):
                        if ok_row:
                            m_pack.lock(pipe=tla.pipes.VECTOR)
                            ubv2_pack16(pack_p, strict_p)
                            m_pack.unlock(pipe=tla.pipes.VECTOR)
                        m_out.unlock(pipe=tla.pipes.VECTOR)
                        m_pack.lock(pipe=tla.pipes.MTE3)
                        if ok_row:
                            gm_out16 = tla.make_tensor(
                                out.ptr + row.to(tla.Int64) * tla.Int64(1024),
                                tla.make_layout(tla.make_shape(1024), tla.make_stride(1)),
                            )
                            tla.copy(gm_out16, pack16_t)
                        m_pack.unlock(pipe=tla.pipes.MTE3)
                        m_out.lock(pipe=tla.pipes.MTE3)
                        if ok_row and nb > 0:
                            gm_band = tla.make_tensor(
                                band_gm.ptr + row.to(tla.Int64) * tla.Int64(band_cap),
                                tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)),
                            )
                            tla.copy(gm_band, band_t)
                        m_out.unlock(pipe=tla.pipes.MTE3)
                    elif tla.const_expr(pack_mode == 2):
                        if ok_row:
                            m_pack.lock(pipe=tla.pipes.VECTOR)
                            with tla.vec.func(mode="simt", thread_block_dim=256):
                                ln = tla.arch.thread_idx()[0]
                                hi_w = tla.Int32(0)
                                for pr in tla.range_constexpr(0, 4, 1):
                                    v0 = strict_t[ln * 8 + pr * 2]
                                    v1 = strict_t[ln * 8 + pr * 2 + 1]
                                    pack20_t[ln * 5 + pr] = (v0 & 65535) | ((v1 & 65535) << 16)
                                    hi_w = hi_w | (((v0 >> 16) & 15) << (pr * 8)) | (((v1 >> 16) & 15) << (pr * 8 + 4))
                                pack20_t[ln * 5 + 4] = hi_w
                            tla.pipe_barrier(tla.pipes.ALL)
                            m_pack.unlock(pipe=tla.pipes.VECTOR)
                        m_out.unlock(pipe=tla.pipes.VECTOR)
                        m_pack.lock(pipe=tla.pipes.MTE3)
                        if ok_row:
                            gm_out20 = tla.make_tensor(
                                out.ptr + row.to(tla.Int64) * tla.Int64(1280),
                                tla.make_layout(tla.make_shape(1280), tla.make_stride(1)),
                            )
                            tla.copy(gm_out20, pack20_t)
                        m_pack.unlock(pipe=tla.pipes.MTE3)
                        m_out.lock(pipe=tla.pipes.MTE3)
                        if ok_row and nb > 0:
                            gm_band = tla.make_tensor(
                                band_gm.ptr + row.to(tla.Int64) * tla.Int64(band_cap),
                                tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)),
                            )
                            tla.copy(gm_band, band_t)
                        m_out.unlock(pipe=tla.pipes.MTE3)
                    else:
                        m_out.unlock(pipe=tla.pipes.VECTOR)
                        m_out.lock(pipe=tla.pipes.MTE3)
                        if ok_row:
                            gm_out = tla.make_tensor(
                                out.ptr + row.to(tla.Int64) * tla.Int64(2048),
                                tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
                            )
                            tla.copy(gm_out, strict_t)
                            if nb > 0:
                                gm_band = tla.make_tensor(
                                    band_gm.ptr + row.to(tla.Int64) * tla.Int64(band_cap),
                                    tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)),
                                )
                                tla.copy(gm_band, band_t)
                        m_out.unlock(pipe=tla.pipes.MTE3)

                    if ok_row:
                        meta_t[rsub] = 0
                        meta_t[8 + rsub] = ns
                        meta_t[16 + rsub] = nb
                    else:
                        meta_t[rsub] = 2 if (nc >= 2048 and nc <= cap) else 1
                        meta_t[8 + rsub] = 0
                        meta_t[16 + rsub] = 0
                        any_fail = tla.Int32(1)

                tla.pipe_barrier(tla.pipes.ALL)
                gm_meta = tla.make_tensor(
                    meta_gm.ptr + (task * 2 + sub_id).to(tla.Int64) * tla.Int64(32),
                    tla.make_layout(tla.make_shape(32), tla.make_stride(1)),
                )
                tla.copy(gm_meta, meta_t)
                tla.pipe_barrier(tla.pipes.ALL)

        bf_ub = tla.make_tensor(hint_p + 16, tla.make_layout(tla.make_shape(8), tla.make_stride(1)))
        bf_ub[0] = any_fail
        tla.pipe_barrier(tla.pipes.ALL)
        gm_bf = tla.make_tensor(
            block_fail.ptr + (blk * 2 + sub_id).to(tla.Int64) * tla.Int64(8),
            tla.make_layout(tla.make_shape(8), tla.make_stride(1)),
        )
        tla.copy(gm_bf, bf_ub)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_queue_fast_v2(
    meta_gm: tla.Tensor,
    block_fail: tla.Tensor,
    queue: tla.Tensor,
    rv: tla.Tensor,
    tko: tla.Tensor,
    dirty: tla.Tensor,
    blen: tla.Tensor,
    rows: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    first_tile: tla.Constexpr[int],
    active_blocks: tla.Constexpr[int],
    s2: tla.Constexpr[int],
    vis_offset: tla.Constexpr[int],
    is_causal: tla.Constexpr[bool],
) -> None:
    """Build replay queue and initialize per-row replay metadata in GM before replay launches."""
    with tla.vector():
        if tla.arch.block_idx() == 0:
            q_cnt = tla.Int32(0)
            n_aivs = active_blocks * 2
            n_active = ntiles - first_tile
            n_waves = (n_active + active_blocks - 1) // active_blocks
            for aid in tla.range(0, n_aivs, 1):
                if block_fail[aid, 0] != 0:
                    blk = aid // 2
                    sub = aid % 2
                    for wave in tla.range(0, n_waves, 1):
                        base_idx = wave * active_blocks
                        rem_w = n_active - base_idx
                        lane = blk
                        if tla.const_expr(is_causal):
                            if (wave & 1) == 1 and rem_w >= active_blocks:
                                lane = active_blocks - 1 - blk
                        idx_a = base_idx + lane
                        if idx_a < n_active:
                            task = (ntiles - 1 - idx_a) if tla.const_expr(is_causal) else (first_tile + idx_a)
                            mt_idx = task * 2 + sub
                            for rsub in tla.range_constexpr(0, 4, 1):
                                if meta_gm[mt_idx, rsub] != 0:
                                    row_q = task * 8 + sub * 4 + rsub
                                    vis_q = (vis_offset + row_q + 1) if tla.const_expr(is_causal) else s2
                                    if vis_q > s2:
                                        vis_q = s2
                                    queue[q_cnt] = row_q
                                    rv[row_q] = vis_q
                                    tko[task] = 0
                                    dirty[row_q] = 0
                                    blen[row_q] = 0
                                    q_cnt = q_cnt + 1
            queue[rows] = q_cnt
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_refine_v2(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    out: tla.Tensor,
    band_gm: tla.Tensor,
    meta_gm: tla.Tensor,
    first_row: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    pack_mode: tla.Constexpr[int],
    band_cap: tla.Constexpr[int],
) -> None:
    """Exact golden-order FMA refinement supporting unpacked, 16-bit, and 20-bit packed output."""
    slab = tla.allocate(24576, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    with tla.vector():
        band_p = tla.recast_ptr(slab + 0, dtype=tla.Int32)
        band_t = tla.make_tensor(band_p, tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)))
        rbase = tla.recast_ptr(slab + 256, dtype=tla.Float32)
        q_local = tla.recast_ptr(rbase, dtype=dtype)
        k_local = tla.recast_ptr(rbase + 2048, dtype=dtype)
        k_wide = tla.recast_ptr(rbase + 2112, dtype=tla.Float32)
        q_wide = k_wide + 128
        ws = q_wide + 128 * 64
        products = ws + 64
        exact = products + 64
        pack_buf = tla.recast_ptr(slab + 12288, dtype=tla.Int32)
        unp_buf = tla.recast_ptr(slab + 14336, dtype=tla.Int32)
        meta_ub = tla.recast_ptr(slab + 16384, dtype=tla.Int32)
        meta_ub_t = tla.make_tensor(meta_ub, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))

        q_l = tla.make_layout(tla.make_shape(32 * 128), tla.make_stride(1))
        k_l = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
        q_t = tla.make_tensor(q_local, q_l)
        k_t = tla.make_tensor(k_local, k_l)
        kw2d = tla.make_tensor(k_wide, tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1)))
        q64_t = tla.make_tensor(q_wide, tla.make_layout(tla.make_shape(128 * 64), tla.make_stride(1)))
        ws_t = tla.make_tensor(ws, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        prod_t = tla.make_tensor(products, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        ex_t = tla.make_tensor(exact, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
        oi_t = tla.make_tensor(out.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
        oi16_t = tla.make_tensor(
            tla.recast_ptr(out.ptr, dtype=tla.Int16), tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1))
        )
        p20_t = tla.make_tensor(pack_buf, tla.make_layout(tla.make_shape(1280), tla.make_stride(1)))
        u20_t = tla.make_tensor(unp_buf, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))

        first_grp = first_row // 4
        total_grps = rows // 4
        n_chunks = (total_grps - first_grp + 31) // 32
        for ch in tla.range(tla.arch.block_idx(), n_chunks, tla.arch.block_num()):
            g0 = first_grp + ch * 32
            ng = total_grps - g0
            if ng > 32:
                ng = 32
            gm_m = tla.make_tensor(
                meta_gm.ptr + g0.to(tla.Int64) * tla.Int64(32),
                tla.make_layout(tla.make_shape(1024), tla.make_stride(1)),
            )
            tla.copy(meta_ub_t, gm_m)
            tla.pipe_barrier(tla.pipes.ALL)
            for gi in tla.range(0, ng, 1):
                g_abs = g0 + gi
                mbase = gi * 32
                for r4 in tla.range_constexpr(0, 4, 1):
                    nb = meta_ub_t[mbase + 16 + r4]
                    if nb > 0:
                        row = g_abs * 4 + r4
                        ns = meta_ub_t[mbase + 8 + r4]
                        gm_b = tla.make_tensor(
                            band_gm.ptr + row.to(tla.Int64) * tla.Int64(band_cap),
                            tla.make_layout(tla.make_shape(band_cap), tla.make_stride(1)),
                        )
                        gq = tla.make_tensor(q.ptr + row.to(tla.Int64) * tla.Int64(32 * 128), q_l)
                        tla.copy(band_t, gm_b)
                        tla.copy(q_t, gq)
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simt", thread_block_dim=256):
                            tw = tla.arch.thread_idx()[0]
                            for ld in tla.range(tw, 128 * 32, 256):
                                h_t = ld % 32
                                d_t = ld // 32
                                q64_t[d_t * 64 + h_t] = q_t[h_t * 128 + d_t].to(tla.Float32)
                            if tw < 64:
                                vw = tla.Float32(0.0)
                                if tw < 32:
                                    vw = wf[row * 32 + tw].to(tla.Float32)
                                ws_t[tw] = vw
                        tla.pipe_barrier(tla.pipes.ALL)

                        for jb in tla.range(0, nb, 1):
                            kg = tla.make_tensor(
                                k.ptr + band_t[jb].to(tla.Int64) * tla.Int64(128),
                                tla.make_layout(tla.make_shape(128), tla.make_stride(1)),
                            )
                            tla.copy(k_t, kg)
                            tla.pipe_barrier(tla.pipes.ALL)
                            if tla.const_expr(dtype == tla.BFloat16):
                                li_widen_key_bf16(k_wide, k_local)
                            else:
                                li_widen_key_fp16(k_wide, k_local)
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simd"):
                                acc = tla.full(0.0, tla.Float32)
                                for d3 in tla.range(0, 128, 1):
                                    av = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                                    bv = tla.tile_view(kw2d, tla.make_shape(1, 1), tla.make_coord(0, d3)).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    acc = li_fma(av, bv, acc)
                                zero_f = tla.full(0.0, tla.Float32)
                                m64, _ = tla.update_mask(64, tla.Float32)
                                r64 = tla.max(acc, zero_f, mask=m64)
                                w64 = tla.tile_view(ws_t, tla.make_shape(64), tla.make_coord(0)).load()
                                p64 = tla.mul(r64, w64, mask=m64)
                                tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(p64)
                            tla.pipe_barrier(tla.pipes.ALL)
                            a0 = tla.Float32(0.0)
                            a1 = tla.Float32(0.0)
                            for h0 in tla.range_constexpr(0, 16, 1):
                                a0 = a0 + prod_t[h0]
                            for h1 in tla.range_constexpr(16, 32, 1):
                                a1 = a1 + prod_t[h1]
                            ex_t[jb] = a0 + a1

                        if tla.const_expr(pack_mode == 2):
                            gm_o20 = tla.make_tensor(
                                out.ptr + row.to(tla.Int64) * tla.Int64(1280),
                                tla.make_layout(tla.make_shape(1280), tla.make_stride(1)),
                            )
                            tla.copy(p20_t, gm_o20)
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simt", thread_block_dim=256):
                                ln = tla.arch.thread_idx()[0]
                                hi_w = p20_t[ln * 5 + 4]
                                for pr in tla.range_constexpr(0, 4, 1):
                                    lo = p20_t[ln * 5 + pr]
                                    u20_t[ln * 8 + pr * 2] = (lo & 65535) | (((hi_w >> (pr * 8)) & 15) << 16)
                                    u20_t[ln * 8 + pr * 2 + 1] = ((lo >> 16) & 65535) | (
                                        ((hi_w >> (pr * 8 + 4)) & 15) << 16
                                    )
                            tla.pipe_barrier(tla.pipes.ALL)
                            for ii_idx in tla.range(0, nb, 1):
                                vi = ex_t[ii_idx]
                                ii = band_t[ii_idx]
                                rk = tla.Int32(0)
                                for jj_idx in tla.range(0, nb, 1):
                                    vj = ex_t[jj_idx]
                                    if vj > vi:
                                        rk = rk + 1
                                    else:
                                        if vj == vi:
                                            if band_t[jj_idx] < ii:
                                                rk = rk + 1
                                if ns + rk < 2048:
                                    u20_t[ns + rk] = ii
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simt", thread_block_dim=256):
                                ln = tla.arch.thread_idx()[0]
                                hi_w = tla.Int32(0)
                                for pr in tla.range_constexpr(0, 4, 1):
                                    v0 = u20_t[ln * 8 + pr * 2]
                                    v1 = u20_t[ln * 8 + pr * 2 + 1]
                                    p20_t[ln * 5 + pr] = (v0 & 65535) | ((v1 & 65535) << 16)
                                    hi_w = hi_w | (((v0 >> 16) & 15) << (pr * 8)) | (((v1 >> 16) & 15) << (pr * 8 + 4))
                                p20_t[ln * 5 + 4] = hi_w
                            tla.pipe_barrier(tla.pipes.ALL)
                            tla.copy(gm_o20, p20_t)
                            tla.pipe_barrier(tla.pipes.ALL)
                        else:
                            for ii_idx in tla.range(0, nb, 1):
                                vi = ex_t[ii_idx]
                                ii = band_t[ii_idx]
                                rk = tla.Int32(0)
                                for jj_idx in tla.range(0, nb, 1):
                                    vj = ex_t[jj_idx]
                                    if vj > vi:
                                        rk = rk + 1
                                    else:
                                        if vj == vi:
                                            if band_t[jj_idx] < ii:
                                                rk = rk + 1
                                if ns + rk < 2048:
                                    if tla.const_expr(pack_mode == 1):
                                        oi16_t[row.to(tla.Int64) * tla.Int64(2048) + (ns + rk).to(tla.Int64)] = ii.to(
                                            tla.Int16
                                        )
                                    else:
                                        oi_t[row.to(tla.Int64) * tla.Int64(2048) + (ns + rk).to(tla.Int64)] = ii
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_replay_rows_v2(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    last_key_block: tla.Tensor,
    schedule: tla.Tensor,
    scores: tla.Tensor,
    row_range: tla.Tensor,
    rv: tla.Tensor,
    tko: tla.Tensor,
    out: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    blen: tla.Tensor,
    ntiles: tla.Constexpr[int],
    s2: tla.Constexpr[int],
    vis_offset: tla.Constexpr[int],
    is_causal: tla.Constexpr[bool],
    rpad: tla.Constexpr[int],
    partial_block: tla.Constexpr[int],
    pack_mode: tla.Constexpr[int],
) -> None:
    """Exact full-row replay for rare outlier/adversarial rows in both causal and full-visible modes."""
    slab = tla.allocate(54400, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = 256
    half_m = 128
    kblock = 128
    head_dim = 128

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
    raw_ub = (tla.recast_ptr(slab + 0, dtype=tla.Float32), tla.recast_ptr(slab + 16384, dtype=tla.Float32))
    score_ub = (tla.recast_ptr(slab + 32768, dtype=tla.Float32), tla.recast_ptr(slab + 33280, dtype=tla.Float32))
    w_ub = tla.recast_ptr(slab + 33792, dtype=tla.Float32)
    w_input = tla.recast_ptr(slab + 34048, dtype=w.ptr.dtype)
    mm_ub = tla.recast_ptr(slab + 34176, dtype=tla.Float32)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))

    m_l1q = tla.mutex(resource="r2_l1q", id=0)
    m_l1k = (tla.mutex(resource="r2_l1k0", id=1), tla.mutex(resource="r2_l1k1", id=2))
    m_l0q = tla.mutex(resource="r2_l0q", id=3)
    m_l0k = (tla.mutex(resource="r2_l0k0", id=4), tla.mutex(resource="r2_l0k1", id=5))
    m_l0c = (tla.mutex(resource="r2_l0c0", id=6), tla.mutex(resource="r2_l0c1", id=10))
    m_w = tla.mutex(resource="r2_w", id=7)
    m_score = (tla.mutex(resource="r2_sc0", id=8), tla.mutex(resource="r2_sc1", id=9))
    ready = (tla.cross_flag("r2_ready_0", mode=4), tla.cross_flag("r2_ready_1", mode=4))
    free = (tla.cross_flag("r2_free_0", mode=4), tla.cross_flag("r2_free_1", mode=4))

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock), tla.make_stride(kblock, 1), layoutTag=tla.arch.RowMajor
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        limit = schedule[ntiles * 8]
        for slot_index in tla.range(tla.arch.block_idx(), limit, tla.arch.block_num()):
            row_id = schedule[slot_index]
            task = row_id // 8
            vis_row = (vis_offset + row_id + 1) if tla.const_expr(is_causal) else s2
            if vis_row > s2:
                vis_row = s2
            nkb = (vis_row + 127) // 128
            n_pairs = (nkb + 1) // 2

            gm_q = tla.make_tensor(
                q.ptr + task * tile_m * head_dim,
                tla.make_layout(
                    tla.make_shape(tile_m, head_dim), tla.make_stride(head_dim, 1), layoutTag=tla.arch.RowMajor
                ),
            )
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

            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    gm_k = tla.make_tensor(
                        k.ptr + (kb * kblock).to(tla.Int64) * tla.Int64(head_dim),
                        tla.make_layout(
                            tla.make_shape(head_dim, kblock),
                            tla.make_stride(1, head_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(partial_block >= 0):
                        if kb == partial_block:
                            tail = tla.make_tensor(
                                last_key_block.ptr,
                                tla.make_layout(
                                    tla.make_shape(head_dim, kblock),
                                    tla.make_stride(1, head_dim),
                                    layoutTag=tla.arch.ColumnMajor,
                                ),
                            )
                            tla.copy(l1_k_t, tail)
                        else:
                            tla.copy(l1_k_t, gm_k)
                    else:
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
                    tla.copy(raw_t, c_t[slot], tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                    m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)
        limit = schedule[ntiles * 8]
        for slot_index in tla.range(tla.arch.block_idx(), limit, tla.arch.block_num()):
            row_id = schedule[slot_index]
            task = row_id // 8
            vis_row = (vis_offset + row_id + 1) if tla.const_expr(is_causal) else s2
            if vis_row > s2:
                vis_row = s2
            nkb = (vis_row + 127) // 128
            n_pairs = (nkb + 1) // 2

            gm_w = tla.make_tensor(
                w.ptr + task * tile_m,
                tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
            )
            w_t = tla.make_tensor(w_input, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
            m_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_t, gm_w)
            m_w.unlock(pipe=tla.pipes.MTE2)
            with tla.vec.func(mode="simd"):
                pinf = tla.full(float("inf"), tla.Float32)
                ninf = tla.full(float("-inf"), tla.Float32)
                for rm in tla.range_constexpr(0, 4, 1):
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2)).store(pinf)
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2 + 1)).store(ninf)
            tla.pipe_barrier(tla.pipes.ALL)
            m_w.lock(pipe=tla.pipes.VECTOR)
            cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
            with tla.vec.func(mode="simt", thread_block_dim=256):
                lane_w = tla.arch.thread_idx()[0]
                cooked[lane_w] = w_t[lane_w].to(tla.Float32)
            tla.pipe_barrier(tla.pipes.ALL)
            w_2d = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(8, 32), tla.make_stride(32, 1)))

            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                    raw_view = tla.make_tensor(
                        raw_ub[slot], tla.make_layout(tla.make_shape(half_m * kblock), tla.make_stride(1))
                    )
                    score_view = tla.make_tensor(
                        score_ub[slot], tla.make_layout(tla.make_shape(4, kblock), tla.make_stride(kblock, 1))
                    )
                    m_score[slot].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        pinf_v = tla.full(float("inf"), tla.Float32)
                        ninf_v = tla.full(float("-inf"), tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        lanes_r = tla.arange(0, dtype=tla.Int32)
                        vis_v = tla.full(vis_row, tla.Int32)
                        m_lo = tla.cmp(tla.add(lanes_r, kb * 128), vis_v, "lt")
                        m_hi = tla.cmp(tla.add(lanes_r, kb * 128 + 64), vis_v, "lt")
                        for r in tla.range_constexpr(0, 4, 1):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                            accb0 = tla.full(0.0, tla.Float32)
                            accb1 = tla.full(0.0, tla.Float32)
                            for head in tla.range(0, 16, 1):
                                w0 = tla.tile_view(
                                    w_2d, tla.make_shape(1, 1), tla.make_coord(sub_id * 4 + r, head)
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * 32 + head) + 0)
                                )
                                acc0 = li_fma(tla.max(h0.load(), zero_f), w0, acc0)
                                h1 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * 32 + head) + 1)
                                )
                                acc1 = li_fma(tla.max(h1.load(), zero_f), w0, acc1)
                                h2 = head + 16
                                w1 = tla.tile_view(w_2d, tla.make_shape(1, 1), tla.make_coord(sub_id * 4 + r, h2)).load(
                                    params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                )
                                h0b = tla.tile_view(raw_view, tla.make_shape(64), tla.make_coord(2 * (r * 32 + h2) + 0))
                                accb0 = li_fma(tla.max(h0b.load(), zero_f), w1, accb0)
                                h1b = tla.tile_view(raw_view, tla.make_shape(64), tla.make_coord(2 * (r * 32 + h2) + 1))
                                accb1 = li_fma(tla.max(h1b.load(), zero_f), w1, accb1)
                            acc0 = tla.add(acc0, accb0, mask=mask64)
                            acc1 = tla.add(acc1, accb1, mask=mask64)
                            tla.tile_view(score_view, tla.make_shape(1, 64), tla.make_coord(r, 0)).store(
                                acc0, mask=mask64
                            )
                            tla.tile_view(score_view, tla.make_shape(1, 64), tla.make_coord(r, 1)).store(
                                acc1, mask=mask64
                            )
                            a0_min = tla.where(m_lo, acc0, pinf_v)
                            a1_min = tla.where(m_hi, acc1, pinf_v)
                            a0_max = tla.where(m_lo, acc0, ninf_v)
                            a1_max = tla.where(m_hi, acc1, ninf_v)
                            bmin = tla.min(a0_min, a1_min, mask=mask64)
                            bmax = tla.max(a0_max, a1_max, mask=mask64)
                            pmin = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).load()
                            pmax = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).load()
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).store(
                                tla.min(bmin, pmin, mask=mask64)
                            )
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).store(
                                tla.max(bmax, pmax, mask=mask64)
                            )
                    m_score[slot].unlock(pipe=tla.pipes.VECTOR)
                    if pair + 1 < n_pairs:
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                    m_score[slot].lock(pipe=tla.pipes.MTE3)
                    if row_id % 8 // 4 == sub_id:
                        base = tla.arch.block_idx().to(tla.Int64) * tla.Int64(rpad) + (kb * kblock).to(tla.Int64)
                        dest = tla.make_tensor(
                            scores.ptr + base,
                            tla.make_layout(
                                tla.make_shape(1, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(dest, tla.tile_view(score_view, tla.make_shape(1, 128), tla.make_coord(row_id % 4, 0)))
                    m_score[slot].unlock(pipe=tla.pipes.MTE3)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mred, _ = tla.update_mask(64, tla.Float32)
                for rm3 in tla.range_constexpr(0, 4, 1):
                    mnv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).load()
                    mxv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).load()
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).store(
                        tla.full(mnv.reduce(tla.ReductionOp.MIN, mask=mred), tla.Float32)
                    )
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).store(
                        tla.full(mxv.reduce(tla.ReductionOp.MAX, mask=mred), tla.Float32)
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            if row_id % 8 // 4 == sub_id:
                r4 = row_id % 4
                row_lo = mm_t[r4 * 128]
                row_hi = mm_t[r4 * 128 + 64]
                row_range[row_id, 0] = row_lo
                row_range[row_id, 1] = row_hi
                tla.pipe_barrier(tla.pipes.ALL)
                K.stream_li_topk(
                    slab,
                    scores,
                    rv,
                    row_range,
                    out,
                    thr,
                    dirty,
                    row_id,
                    rpad,
                    2048,
                    ntiles * 8,
                    0.0,
                    0,
                    True,
                    False,
                    pack_mode == 2,
                    pack_mode == 1,
                )
                tla.pipe_barrier(tla.pipes.ALL)
                if row_hi > row_lo:
                    K.stream_li_exact(
                        slab,
                        q,
                        w,
                        k,
                        scores,
                        rv,
                        thr,
                        tko,
                        blen,
                        dirty,
                        row_id,
                        32,
                        128,
                        8,
                        rpad,
                        ntiles * 8,
                        1024,
                        K._BAND,
                        True,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    K.stream_li_topk(
                        slab,
                        scores,
                        rv,
                        row_range,
                        out,
                        thr,
                        dirty,
                        row_id,
                        rpad,
                        2048,
                        ntiles * 8,
                        K._BAND,
                        1,
                        True,
                        False,
                        pack_mode == 2,
                        pack_mode == 1,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
            for last_slot in (0, 1):
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_expand16_chunks(out: tla.Tensor, start_ch: tla.Constexpr[int], stop_ch: tla.Constexpr[int]) -> None:
    """Parallel 16-row SIMD 16-bit -> 32-bit expansion for chunk range [start_ch, stop_ch)."""
    src = tla.allocate(16384, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(32768, tla.Int32, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    half = tla.make_tensor(
        tla.recast_ptr(src, dtype=tla.UInt16), tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    )
    dist = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    with tla.vector():
        for ch in tla.range(start_ch + tla.arch.block_idx(), stop_ch, tla.arch.block_num()):
            tla.copy(st, tla.make_tensor(out.ptr + ch.to(tla.Int64) * tla.Int64(16384), sl))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simd"):
                mask_lo = tla.full(65535, tla.Int32)
                for it in tla.range(0, 512, 1):
                    v = tla.tile_view(half, tla.make_shape(64), tla.make_coord(it)).load(params=dist).bitcast(tla.Int32)
                    tla.tile_view(dt, tla.make_shape(64), tla.make_coord(it)).store(tla.bitwise_and(v, mask_lo))
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + ch.to(tla.Int64) * tla.Int64(32768), dl), dt)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_expand16_tail_chunks(out: tla.Tensor, n_ch: tla.Constexpr[int]) -> None:
    """Back-to-front 16-row SIMD 16-bit -> 32-bit expansion for prefix [0, n_ch) chunks."""
    src = tla.allocate(16384, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(32768, tla.Int32, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    half = tla.make_tensor(
        tla.recast_ptr(src, dtype=tla.UInt16), tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    )
    dist = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    with tla.vector():
        for step in tla.range(0, n_ch, 1):
            ch = n_ch - 1 - step
            tla.copy(st, tla.make_tensor(out.ptr + ch.to(tla.Int64) * tla.Int64(16384), sl))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simd"):
                mask_lo = tla.full(65535, tla.Int32)
                for it in tla.range(0, 512, 1):
                    v = tla.tile_view(half, tla.make_shape(64), tla.make_coord(it)).load(params=dist).bitcast(tla.Int32)
                    tla.tile_view(dt, tla.make_shape(64), tla.make_coord(it)).store(tla.bitwise_and(v, mask_lo))
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + ch.to(tla.Int64) * tla.Int64(32768), dl), dt)
            tla.pipe_barrier(tla.pipes.ALL)


def expand16_inplace(out_flat, rows):
    _, vec_cores, _ = device_topology(out_flat.device)
    tag = tla.arch.RowMajor
    arg = K._tensor_arg(out_flat, layout_tag=tag)
    stop = rows // 16
    while stop > 32:
        start = (stop + 1) // 2
        blks = min(vec_cores, stop - start)
        K._artifact(("ubv2-exp16c", start, stop), li_expand16_chunks, [arg, start, stop])(arg, block_num=blks)
        stop = start
    if stop > 0:
        K._artifact(("ubv2-exp16t", stop), li_expand16_tail_chunks, [arg, stop])(arg, block_num=1)


@tla.kernel
def li_expand20_chunks(out: tla.Tensor, start: tla.Constexpr[int], stop: tla.Constexpr[int]) -> None:
    """Parallel 8-row chunked 20-bit -> 32-bit expansion for non-overlapping row range [start, stop)."""
    src = tla.allocate(10240, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(16384, tla.Int32, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(10240), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    with tla.vector():
        n_ch = (stop - start) // 8
        for idx in tla.range(tla.arch.block_idx(), n_ch, tla.arch.block_num()):
            r0 = start + idx * 8
            tla.copy(st, tla.make_tensor(out.ptr + r0.to(tla.Int64) * tla.Int64(1280), sl))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                ln = tla.arch.thread_idx()[0]
                for rr in tla.range_constexpr(0, 8, 1):
                    sb = rr * 1280
                    db = rr * 2048
                    high = st[sb + ln * 5 + 4]
                    for pr in tla.range_constexpr(0, 4, 1):
                        lo = st[sb + ln * 5 + pr]
                        dt[db + ln * 8 + pr * 2] = (lo & 65535) | (((high >> (pr * 8)) & 15) << 16)
                        dt[db + ln * 8 + pr * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pr * 8 + 4)) & 15) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + r0.to(tla.Int64) * tla.Int64(2048), dl), dt)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_expand20_tail(out: tla.Tensor, stop: tla.Constexpr[int]) -> None:
    """Sequential back-to-front 8-row 20-bit -> 32-bit expansion for prefix [0, stop)."""
    src = tla.allocate(10240, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(16384, tla.Int32, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(10240), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    with tla.vector():
        n_ch = stop // 8
        for step in tla.range(0, n_ch, 1):
            r0 = (n_ch - 1 - step) * 8
            tla.copy(st, tla.make_tensor(out.ptr + r0.to(tla.Int64) * tla.Int64(1280), sl))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                ln = tla.arch.thread_idx()[0]
                for rr in tla.range_constexpr(0, 8, 1):
                    sb = rr * 1280
                    db = rr * 2048
                    high = st[sb + ln * 5 + 4]
                    for pr in tla.range_constexpr(0, 4, 1):
                        lo = st[sb + ln * 5 + pr]
                        dt[db + ln * 8 + pr * 2] = (lo & 65535) | (((high >> (pr * 8)) & 15) << 16)
                        dt[db + ln * 8 + pr * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pr * 8 + 4)) & 15) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + r0.to(tla.Int64) * tla.Int64(2048), dl), dt)
            tla.pipe_barrier(tla.pipes.ALL)


def expand20_inplace(out_flat, rows):
    _, vec_cores, _ = device_topology(out_flat.device)
    tag = tla.arch.RowMajor
    arg = K._tensor_arg(out_flat, layout_tag=tag)
    stop = rows
    while stop > 512:
        start = ((stop * 5 + 7) // 8 + 7) // 8 * 8
        if start >= stop:
            break
        blks = min(vec_cores, (stop - start) // 8)
        K._artifact(("ubv2-exp20c", start, stop), li_expand20_chunks, [arg, start, stop])(arg, block_num=blks)
        stop = start
    if stop > 0:
        K._artifact(("ubv2-exp20t", stop), li_expand20_tail, [arg, stop])(arg, block_num=1)


_UBV2_BUNDLE_CACHE = {}


def _compile_prepared(fn, args):
    token = K._li_compiling.set(True)
    try:
        compiled = tla.compile(
            fn,
            *(from_dlpack(arg[0], layout_tag=arg[1]) if isinstance(arg, tuple) else arg for arg in args),
            options="--npu-arch 3510",
        )
    finally:
        K._li_compiling.reset(token)
    return PreparedLaunch(compiled)


def _run_ub_compact(q, k, w, out, *, is_causal, pack_mode, first_tile, in_place_ws):
    """Unified launcher for sparse_mode=1 (causal) and sparse_mode=0 (full-visible)."""
    dev = q.device
    dev_idx = dev.index
    rows, s2 = q.shape[1], k.shape[1]
    ntiles = rows // 8
    vis_offset = (s2 - rows) if is_causal else 0
    band_cap = 32 if (in_place_ws and pack_mode == 0 and rows > 32768) else 64

    k2 = k.reshape(-1, 128)
    rem64 = s2 % 64
    partial64 = s2 // 64 if rem64 else -1
    last_key64 = torch.nn.functional.pad(k2[-rem64:], (0, 0, 0, 64 - rem64)) if rem64 else k2

    if s2 <= 16384:
        pilot_pairs = 8
        pilot_target = 3050
    elif s2 <= 32768:
        pilot_pairs = 12
        pilot_target = 3100
    elif s2 <= 131072:
        pilot_pairs = 20
        pilot_target = 3650
    else:
        pilot_pairs = 30
        pilot_target = 5400

    cube_cores, vec_cores, _ = device_topology(dev)
    blocks = min(cube_cores, ntiles - first_tile)
    pad = (s2 + 16383) // 16384 * 16384
    rpad = 32768 if (rows == 16384 and pad == 16384) else pad

    bf_rows = max(64, blocks * 2)
    n_band = rows * band_cap
    n_meta = (rows // 4) * 32
    n_bf = bf_rows * 8
    n_q = rows + 64
    n_rng = rows * 2
    n_rv = rows
    n_tko = ntiles
    n_thr = rows
    n_dir = rows
    n_bln = rows
    fixed_ws = n_band + n_meta + n_bf + n_q + n_rng + n_rv + n_tko + n_thr + n_dir + n_bln

    raw = out.reshape(-1)
    if in_place_ws:
        if pack_mode == 0:
            ws_pool = raw[: 2048 * 2048]
        elif pack_mode == 1:
            ws_pool = raw[rows * 1024 :]
        else:
            ws_pool = raw[rows * 1280 :]
        avail_sc = ws_pool.numel() - fixed_ws
        max_rb = min(cube_cores, 16 if rpad <= 65536 else 8)
        rblocks = min(max_rb, avail_sc // rpad)
        if rblocks < 1:
            raise RuntimeError(f"Insufficient in-place workspace: avail={ws_pool.numel()}, need={fixed_ws + rpad}")
        ws = ws_pool
    else:
        rblocks = min(cube_cores, 16 if rpad <= 65536 else (8 if rpad <= 131072 else 2))
        ws = torch.empty(fixed_ws + rblocks * rpad, dtype=torch.int32, device=dev)

    off = 0
    band_gm = ws[off : off + n_band].view(rows, band_cap)
    off += n_band
    meta_gm = ws[off : off + n_meta].view(rows // 4, 32)
    off += n_meta
    block_fail = ws[off : off + n_bf].view(bf_rows, 8)
    off += n_bf
    queue = ws[off : off + n_q]
    off += n_q
    ranges = ws[off : off + n_rng].view(torch.float32).view(rows, 2)
    off += n_rng
    rv = ws[off : off + n_rv]
    off += n_rv
    tko = ws[off : off + n_tko]
    off += n_tko
    thr = ws[off : off + n_thr].view(torch.float32)
    off += n_thr
    dirty = ws[off : off + n_dir]
    off += n_dir
    blen = ws[off : off + n_bln]
    off += n_bln
    scratch = ws[off : off + rblocks * rpad].view(torch.float32).view(rblocks, rpad)

    q2 = q.reshape(-1, 128)
    w2 = w.reshape(rows, 32)
    rem128 = s2 % 128
    pb128 = s2 // 128 if rem128 else -1
    lk128 = torch.nn.functional.pad(k2[-rem128:], (0, 0, 0, 128 - rem128)) if rem128 else k2

    bkey = (dev_idx, q.dtype, w.dtype, rows, s2, is_causal, pack_mode, first_tile, band_cap, rpad, blocks)
    bundle = _UBV2_BUNDLE_CACHE.get(bkey)
    if bundle is None:
        tag = tla.arch.RowMajor
        kf = _compile_prepared(
            li_ub_compact_v2,
            [
                *((x, tag) for x in (q2, k2, w2, last_key64, raw, band_gm, meta_gm, block_fail)),
                ntiles,
                first_tile,
                s2,
                vis_offset,
                is_causal,
                partial64,
                pack_mode,
                pilot_pairs,
                pilot_target,
                band_cap,
            ],
        )
        kr = _compile_prepared(
            li_refine_v2,
            [*((x, tag) for x in (q2, k2, w2, raw, band_gm, meta_gm)), first_tile * 8, rows, pack_mode, band_cap],
        )
        kq = _compile_prepared(
            li_queue_fast_v2,
            [
                *((x, tag) for x in (meta_gm, block_fail, queue, rv, tko, dirty, blen)),
                rows,
                ntiles,
                first_tile,
                blocks,
                s2,
                vis_offset,
                is_causal,
            ],
        )
        rep_k = _compile_prepared(
            li_replay_rows_v2,
            [
                *((x, tag) for x in (q2, k2, w2, lk128, queue, scratch, ranges, rv, tko, raw, thr, dirty, blen)),
                ntiles,
                s2,
                vis_offset,
                is_causal,
                rpad,
                pb128,
                pack_mode,
            ],
        )
        bundle = (kf, kr, kq, rep_k, min(vec_cores, max(1, (rows - first_tile * 8 + 127) // 128)))
        _UBV2_BUNDLE_CACHE[bkey] = bundle

    kf, kr, kq, rep_k, ref_blocks = bundle
    a_f = (q2, k2, w2, last_key64, raw, band_gm, meta_gm, block_fail)
    kf(a_f, a_f, block_num=blocks)
    a_r = (q2, k2, w2, raw, band_gm, meta_gm)
    kr(a_r, a_r, block_num=ref_blocks)
    a_q = (meta_gm, block_fail, queue, rv, tko, dirty, blen)
    kq(a_q, a_q, block_num=1)
    a_rep = (q2, k2, w2, lk128, queue, scratch, ranges, rv, tko, raw, thr, dirty, blen)
    rep_k(a_rep, a_rep, block_num=rblocks)

    if pack_mode == 1:
        expand16_inplace(raw, rows)
    elif pack_mode == 2:
        expand20_inplace(raw, rows)
    elif is_causal and first_tile > 0:
        from .direct_short import run_visible_range_fill

        run_visible_range_fill(raw, first_tile * 8, s2, vis_offset, is_causal=True, dev_idx=dev_idx)


@tla.kernel
def li_one_row_topk(
    scores: tla.Tensor,
    rv: tla.Tensor,
    row_range: tla.Tensor,
    out: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    rpad: tla.Constexpr[int],
    keys: tla.Constexpr[int],
) -> None:
    """Exact zero-workspace 1-row TopK from precomputed FP32 scores in arena."""
    slab = tla.allocate(54400, tla.Float32, tla.AddressSpace.ub, 256)
    with tla.vector():
        if tla.arch.block_idx() == 0:
            buf = tla.make_tensor(
                tla.recast_ptr(slab, dtype=tla.Float32), tla.make_layout(tla.make_shape(4096), tla.make_stride(1))
            )
            mm = tla.make_tensor(
                tla.recast_ptr(slab + 4096, dtype=tla.Float32),
                tla.make_layout(tla.make_shape(128), tla.make_stride(1)),
            )
            with tla.vec.func(mode="simd"):
                tla.tile_view(mm, tla.make_shape(64), tla.make_coord(0)).store(tla.full(float("inf"), tla.Float32))
                tla.tile_view(mm, tla.make_shape(64), tla.make_coord(1)).store(tla.full(float("-inf"), tla.Float32))
            tla.pipe_barrier(tla.pipes.ALL)
            n_seg = (keys + 4095) // 4096
            for seg in tla.range(0, n_seg, 1):
                base = seg * 4096
                tla.copy(
                    buf, tla.make_tensor(scores.ptr + base, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    lanes = tla.arange(0, dtype=tla.Int32)
                    kv = tla.full(keys, tla.Int32)
                    pinf = tla.full(float("inf"), tla.Float32)
                    ninf = tla.full(float("-inf"), tla.Float32)
                    mask64, _ = tla.update_mask(64, tla.Float32)
                    cur_min = tla.tile_view(mm, tla.make_shape(64), tla.make_coord(0)).load()
                    cur_max = tla.tile_view(mm, tla.make_shape(64), tla.make_coord(1)).load()
                    for g in tla.range(0, 64, 1):
                        v = tla.tile_view(buf, tla.make_shape(64), tla.make_coord(g)).load()
                        m = tla.cmp(tla.add(lanes, base + g * 64), kv, "lt")
                        cur_min = tla.min(cur_min, tla.where(m, v, pinf), mask=mask64)
                        cur_max = tla.max(cur_max, tla.where(m, v, ninf), mask=mask64)
                    tla.tile_view(mm, tla.make_shape(64), tla.make_coord(0)).store(cur_min)
                    tla.tile_view(mm, tla.make_shape(64), tla.make_coord(1)).store(cur_max)
                tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simd"):
                mask64_r, _ = tla.update_mask(64, tla.Float32)
                mn = tla.tile_view(mm, tla.make_shape(64), tla.make_coord(0)).load()
                mx = tla.tile_view(mm, tla.make_shape(64), tla.make_coord(1)).load()
                tla.tile_view(mm, tla.make_shape(64), tla.make_coord(0)).store(
                    tla.full(mn.reduce(tla.ReductionOp.MIN, mask=mask64_r), tla.Float32)
                )
                tla.tile_view(mm, tla.make_shape(64), tla.make_coord(1)).store(
                    tla.full(mx.reduce(tla.ReductionOp.MAX, mask=mask64_r), tla.Float32)
                )
            tla.pipe_barrier(tla.pipes.ALL)
            rv[0] = keys
            row_range[0, 0] = mm[0]
            row_range[0, 1] = mm[64]
            dirty[0] = 0
            tla.pipe_barrier(tla.pipes.ALL)
            K.stream_li_topk(
                slab,
                scores,
                rv,
                row_range,
                out,
                thr,
                dirty,
                tla.Int32(0),
                rpad,
                2048,
                1,
                0.0,
                0,
                True,
                False,
                False,
                False,
            )
            tla.pipe_barrier(tla.pipes.ALL)


def run_one_row_zero_mem(q, k, w, out, arena):
    """Exact 1-row TopK using arena only (0 extra NPU memory, ~0.08 ms)."""
    keys = k.shape[0]
    rpad = (keys + 16383) // 16384 * 16384
    pos = 0

    def take(n):
        nonlocal pos
        begin = pos
        pos += ((n + 63) // 64) * 64
        if pos > arena.numel():
            raise RuntimeError(f"one-row arena overflow: need {pos} > {arena.numel()}")
        return arena[begin : begin + n]

    q32 = take(32 * 128).view(torch.float32).view(32, 128)
    w32 = take(32).view(torch.float32)
    k32 = take(keys * 128).view(torch.float32).view(keys, 128)
    dots = take(32 * keys).view(torch.float32).view(32, keys)
    scores = take(rpad).view(torch.float32)
    rv = take(64)
    rng = take(64).view(torch.float32).view(32, 2)
    thr = take(64).view(torch.float32)
    dirty = take(64)

    q32.copy_(q.reshape(32, 128))
    w32.copy_(w.reshape(32))
    k32.copy_(k.reshape(keys, 128))
    torch.mm(q32, k32.T, out=dots)
    dots.relu_().mul_(w32.unsqueeze(1))
    torch.sum(dots, dim=0, out=scores[:keys])

    tag = tla.arch.RowMajor
    args = [K._tensor_arg(x, layout_tag=tag) for x in (scores, rv, rng, out.view(1, 2048), thr, dirty)]
    K._artifact(("one-row-topk", rpad, keys), li_one_row_topk, [*args, rpad, keys])(*args, block_num=1)


def can_use_ub_compact_causal(rows, s2):
    """Return True if (rows, s2) fits the in-UB compacted causal path (S2 > 16384)."""
    if not (8 <= rows <= 65536 and s2 > 16384):
        return False
    return rows <= s2 and rows % 8 == 0


def run_ub_compact_causal(q, k, w, out):
    """Run in-UB compacted causal (sparse_mode=1) path for S2 > 16384 with PR/DT strategy."""
    rows, s2 = q.shape[1], k.shape[1]
    _, _, is_pr = device_topology(q.device)
    if s2 > 1048576:
        # 20-bit pack_mode=2 caps indices at 2^20-1; keep full 32-bit indices for S2 > 1M.
        vis_offset = s2 - rows
        first_tile = max(0, (2048 - vis_offset) // 8)
        _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=0, first_tile=first_tile, in_place_ws=False)
    elif is_pr:
        # Ascend950PR has ~2.58x lower DDR bandwidth (ddr_rate 31 vs 80) and 128 GiB HBM:
        # skip full-output read-modify-write expand16/20 passes to cut GM traffic.
        vis_offset = s2 - rows
        first_tile = max(0, (2048 - vis_offset) // 8)
        if rows == s2 and rows >= 8192:
            _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=0, first_tile=256, in_place_ws=True)
        else:
            _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=0, first_tile=first_tile, in_place_ws=False)
    elif rows == s2 and rows >= 8192:
        _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=0, first_tile=256, in_place_ws=True)
    elif rows >= 8192 and s2 - rows >= 2048 and s2 <= 65536 and rows % 16 == 0:
        _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=1, first_tile=0, in_place_ws=True)
    elif rows >= 8192 and s2 - rows >= 2048 and s2 > 65536:
        _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=2, first_tile=0, in_place_ws=True)
    else:
        vis_offset = s2 - rows
        first_tile = max(0, (2048 - vis_offset) // 8)
        _run_ub_compact(q, k, w, out, is_causal=True, pack_mode=0, first_tile=first_tile, in_place_ws=False)
    return out


def run_sparse_mode0(q, k, w, out):
    """Run full-visible (sparse_mode=0) LightningIndexer on a single contiguous [1, S1, 32, 128] sequence."""
    s1, s2 = q.shape[1], k.shape[1]
    if s2 <= 16384:
        from .direct_short import run_direct_short

        return run_direct_short(q, k, w, out, is_causal=False)
    _, _, is_pr = device_topology(q.device)
    rem = s1 % 8
    rows = s1 - rem
    if rows > 0:
        q_main = q[:, :rows]
        w_main = w[:, :rows]
        out_main = out[:, :rows]
        if s2 > 1048576 or is_pr or s2 <= 131072 or rows < 8192:
            _run_ub_compact(q_main, k, w_main, out_main, is_causal=False, pack_mode=0, first_tile=0, in_place_ws=False)
        else:
            _run_ub_compact(q_main, k, w_main, out_main, is_causal=False, pack_mode=2, first_tile=0, in_place_ws=True)
    if rem > 0:
        from .general_li import run_general_li

        run_general_li(
            q[:, rows:],
            k,
            w[:, rows:],
            out[:, rows:],
            topk=2048,
            is_causal=False,
        )
    return out
