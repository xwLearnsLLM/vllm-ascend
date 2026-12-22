#pragma once
#include "packed_vector.hpp"
namespace mega {
// Rows are padded to 64 FP32 lanes, so each repeat corresponds to one value row.
// Fold 64-lane stripes, then reduce eight lanes twice. Padding rows are ignored.
__aicore__ inline void matvec(LocalTensor<float> dst, LocalTensor<float> state, LocalTensor<float> x,
                              LocalTensor<float> tmp, int rows, int pk)
{
    int r8 = up(rows, 8) * 8;
    uint8_t pitch = pk / 8;
    Mul(tmp, state, x, uint64_t(64), uint8_t(r8), BinaryRepeatParams(1, 1, 1, pitch, pitch, 0));
    sync();
    MulAddDst(tmp, state[64], x[64], uint64_t(64), uint8_t(r8), BinaryRepeatParams(1, 1, 1, pitch, pitch, 0));
    sync();
    auto rb = local<float>(144 * 1024, r8 * 8);
    BlockReduceSum(rb, tmp, uint8_t(r8), uint64_t(64), 1, 1, pitch);
    sync();
    BlockReduceSum(dst, rb, uint8_t(r8 / 8), uint64_t(64), 1, 1, 8);
    sync();
}
__aicore__ inline void normalize(LocalTensor<float> x, int n, float mult)
{
    auto sq = local<float>(148 * 1024, n);
    Mul(sq, x, x, n);
    sync();
    float length = unary(sum1(sq, n) + 1.e-6f, 2);
    Muls(x, x, length * mult, n);
    sync();
}
// DK and DV are both 128 in this interface. A task owns the entire value
// head, so its BF16 core rounding and gated RMSNorm can stay in UB.
template <bool ResidentZ = false>
__aicore__ inline void gateHead(const MegaArgs& d, LocalTensor<float> c, LocalTensor<float> gamma, uint64_t qkvz,
                                uint64_t out, int t, int head)
{
    constexpr int D = 128;
    auto rounded = local<bf>(160 * 1024, D);
    auto z = local<float>(138 * 1024, D), tmp = local<float>(140 * 1024, D);
    Cast(rounded, c, RoundMode::CAST_RINT, D);
    sync();
    Cast(c, rounded, RoundMode::CAST_NONE, D);
    sync();
    Mul(tmp, c, c, D);
    sync();
    float inv = unary(sum1(tmp, D) / D + d.eps, 2);
    if constexpr (!ResidentZ) bfload(z, qkvz, int64_t(t) * (d.C + d.Z) + d.C + head * D, D);
    Muls(tmp, z, -1.f, D);
    sync();
    Exp(tmp, tmp, D);
    sync();
    Adds(tmp, tmp, 1.f, D);
    sync();
    Div(z, z, tmp, D);
    sync();
    Muls(c, c, inv, D);
    sync();
    Mul(c, c, gamma, D);
    sync();
    Mul(c, c, z, D);
    sync();
    bfsave(out, (int64_t(t) * d.V + head) * D, c, D);
}
template <class Args>
__aicore__ inline void verify(const Args& d, uint64_t filtered, uint64_t ba, uint64_t qkvz, uint64_t gated, int id,
                              int stride)
{
    int pk = up(d.DK, 64) * 64;
    int block = med(128, 16384 / pk / 8 * 8);
    int tiles = up(d.DV, block);
    int hk = (d.C - d.Z) / (2 * d.DK);
    auto state = local<float>(0, 16384), tmp = local<float>(64 * 1024, 16384);
    auto q = local<float>(128 * 1024, 128);
    auto v = local<float>(132 * 1024, 128), record = local<float>(133 * 1024, 257);
    auto u = record, k = record[128], res = local<float>(135 * 1024, 128);
    auto br = local<float>(136 * 1024, 1024);
    auto gamma = local<float>(142 * 1024, 128);
    bfload(gamma, d.gamma, 0, 128);
    for (int job = id; job < d.N * d.V * tiles; job += stride) {
        int row = job / (d.V * tiles), h = (job / tiles) % d.V, v0 = job % tiles * block, n = med(d.DV - v0, block);
        int start = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        int64_t p = index(d.ids, row, d.page64);
        if (start < 0 || start >= end || end > d.T || end - start > d.S) continue;
        if (p <= 0 || p >= d.M) {
            Duplicate(res, 0.f, n);
            sync();
            for (int t = start; t < end; t++) bfsave(gated, (int64_t(t) * d.V + h) * d.DV + v0, res, n);
            continue;
        }
        int64_t first = checkpointHead(d, p, h, v0, d.DV, d.DK);
        int count = up(n, 8) * 8 * pk;
        if (d.cp32) {
            load(state, gm<float>(d.cp)[first], count);
            sync();
        } else
            bfload(state, d.cp, first, count);
        float al = unary(gm<float>(d.logs).GetValue(h), 0), bias = gm<float>(d.bias).GetValue(h);
        float invsqrt = unary(float(d.DK), 2);
        for (int t = start; t < end; t++) {
            int hq = h / (d.V / hk);
            int64_t at = int64_t(t) * d.C + hq * d.DK;
            bfload(q, filtered, at, d.DK);
            bfload(k, filtered, at + hk * d.DK, d.DK);
            normalize(q, d.DK, invsqrt);
            normalize(k, d.DK, 1.f);
            bfload(v, filtered, int64_t(t) * d.C + 2 * hk * d.DK + h * d.DV + v0, n);
            float a = bval(ba, int64_t(t) * 2 * d.V + d.V + h) + bias, b = bval(ba, int64_t(t) * 2 * d.V + h);
            float sp = stableSoftplus(a);
            float decay = unary(-al * sp, 0), beta = 1.f / (1.f + unary(-b, 0));
            Muls(state, state, decay, count);
            sync();
            matvec(res, state, k, tmp, n, pk);
            Sub(u, v, res, n);
            sync();
            Muls(u, u, beta, n);
            sync();
            Brcb(br.ReinterpretCast<uint32_t>(), u.ReinterpretCast<uint32_t>(), uint8_t(up(n, 8)),
                 BrcbRepeatParams(1, 8));
            sync();
            uint8_t pitch = pk / 8;
            for (int j = 0; j < pk; j += 64) {
                MulAddDst(state[j], br, k[j], uint64_t(64), uint8_t(n), BinaryRepeatParams(1, 0, 1, pitch, 1, 0));
                sync();
            }
            matvec(res, state, q, tmp, n, pk);
            gateHead(d, res, gamma, qkvz, gated, t, h);
            int64_t pos = replayPosition(d, p, h, t - start, d.DV + d.DK + 1);
            record.SetValue(256, decay);
            sync();
            store(gm<float>(d.replay)[pos], record, 257);
            sync();
        }
    }
}
}  // namespace mega
