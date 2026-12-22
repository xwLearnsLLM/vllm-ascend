#pragma once
namespace mega {
// Unit lower triangular solve. For normalized inputs,
// U = B + L*U and Y = Y0 + C*U. Right elimination of L produces
// [inv(I-L); C*inv(I-L)] without dividing by cumulative decays.
template <bool WideHeads = false>
__aicore__ inline void triangularRows(const MegaArgs& d, uint64_t filtered, uint64_t metadata, uint64_t products,
                                      uint64_t gram, uint64_t coeff, int pitch, int id, int workers, int chunk = 0,
                                      uint64_t carryKeys = 0)
{
    constexpr int D = 128, R = 64;
    const int hk = (d.C - d.Z) / 256;
    auto lower = local<float>(0, R * R), both = local<float>(16 * 1024, 2 * R * R);
    auto rawQ = local<float>(48 * 1024, R * R), rawK = local<float>(64 * 1024, R * R);
    // The wide metadata region is released before carry staging uses this address range.
    auto info = local<float>((WideHeads ? 136 : 80) * 1024, R * 4 * (WideHeads ? 48 : 32));
    auto factors = local<float>(112 * 1024, R);
    auto column = local<float>(113 * 1024, 2 * R);
    auto offsets = local<uint32_t>(114 * 1024, 2 * R);
    auto br = local<float>(116 * 1024, 2 * R * 8), q = local<float>(120 * 1024, 8 * D);
    auto k = local<float>(124 * 1024, 8 * D), v = local<float>(128 * 1024, 8 * D);
    auto qscale = local<float>(132 * 1024, R), kscale = local<float>(133 * 1024, R), beta = local<float>(134 * 1024, R);
    auto work = local<float>(135 * 1024, 64);
    auto rounded = local<bf>(160 * 1024, 8 * D);
    for (int64_t job = id; job < int64_t(d.N) * d.V; job += workers) {
        int row = job / d.V, head = job % d.V, qhead = head / (d.V / hk);
        int start = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        int64_t first = int64_t(start) + int64_t(chunk) * 64;
        if (first >= end) continue;
        int n = med(64, end - first);
        int64_t page = index(d.ids, row, d.page64);
        if (n <= 0 || page <= 0 || page >= d.M) continue;
        int64_t g = (int64_t(first) * 2 * hk + qhead) * pitch;
        {
            readRows(rawQ, gm<float>(gram)[g], n, pitch, 2 * hk * pitch);
            readRows(rawK, gm<float>(gram)[g + hk * pitch], n, pitch, 2 * hk * pitch);
        }
        load(info, gm<float>(metadata)[int64_t(first) * 4 * d.V], n * 4 * d.V);
        sync();
        Duplicate(lower, 0.f, n * pitch);
        Duplicate(both, 0.f, 2 * n * pitch);
        Duplicate(factors, 0.f, pitch);
        sync();
        float prefix = 1.f;
        {
            for (int i = 0; i < n; i++) {
                auto meta = info[i * 4 * d.V];
                float alpha = meta.GetValue(2 * d.V + head), b = meta.GetValue(3 * d.V + head);
                float qi = meta.GetValue(qhead), ki = meta.GetValue(d.V + qhead);
                prefix *= alpha;
                qscale.SetValue(i, prefix * qi);
                kscale.SetValue(i, prefix * ki);
                beta.SetValue(i, b);
                Muls(factors, factors, alpha, pitch);
                sync();
                factors.SetValue(i, ki);
                sync();
                auto li = lower[i * pitch], ci = both[(2 * i + 1) * pitch];
                if (i) {
                    Mul(li, rawK[i * pitch], factors, i);
                    sync();
                    Muls(li, li, -b * ki, i);
                }
                Mul(ci, rawQ[i * pitch], factors, i + 1);
                sync();
                Muls(ci, ci, qi, i + 1);
                sync();
                both.SetValue(2 * i * pitch + i, 1.f);
                offsets.SetValue(2 * i, 2 * i * pitch * 4);
                offsets.SetValue(2 * i + 1, (2 * i + 1) * pitch * 4);
            }
            sync();
        }
        if (carryKeys && first + n < end) {
            // factors[j] already contains k_norm[j] times all subsequent
            // decays in this block, including the identity suffix at its end.
            auto out = gm<float>(carryKeys)[(carrySlot(d, row, start) * d.V + head) * (64 * D + 8)];
            for (int i = 0; i < n; i += 8) {
                int nr = med(8, n - i);
                readRows(rounded, gm<bf>(filtered)[(first + i) * d.C + (hk + qhead) * D], nr, D, d.C);
                Cast(k, rounded, RoundMode::CAST_NONE, nr * D);
                sync();
                Brcb(work.ReinterpretCast<uint32_t>(), factors[i].ReinterpretCast<uint32_t>(), 1,
                     BrcbRepeatParams(1, 8));
                sync();
                for (int c = 0; c < D; c += 64)
                    Mul(k[c], k[c], work, uint64_t(64), uint8_t(nr), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                sync();
                store(out[i * D], k, nr * D);
                sync();
            }
            auto last = local<float>(136 * 1024, 8);
            last.SetValue(0, prefix);
            sync();
            store(out[64 * D], last, 1);
            sync();
        }
        // L[j] is zero from column j onward. Updating every row together
        // leaves the current pivot column intact and preserves causality.
        for (int j = n - 1; j > 0; j--) {
            Gather(column, both, offsets, uint32_t(4 * j), uint32_t(2 * n));
            sync();
            Brcb(br.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), up(2 * n, 8),
                 BrcbRepeatParams(1, 8));
            sync();
            MulAddDst(both, br, lower[j * pitch], uint64_t(pitch), uint8_t(2 * n),
                      BinaryRepeatParams(1, 0, 1, pitch / 8, 1, 0));
            sync();
        }
        writeRows(gm<float>(coeff)[(int64_t(first) * 2 * d.V + head) * pitch], both, 2 * n, pitch, d.V * pitch);
        for (int i = 0; i < n; i += 8) {
            int count = med(8, n - i);
            auto dest = gm<float>(products)[int64_t(first + i) * 2 * d.Z + head * D];
            readRows(q, dest, count, D, 2 * d.Z);
            readRows(k, dest[d.Z], count, D, 2 * d.Z);
            readRows(rounded, gm<bf>(filtered)[int64_t(first + i) * d.C + (2 * hk + head) * D], count, D, d.C);
            Cast(v, rounded, RoundMode::CAST_NONE, count * D);
            sync();
            Brcb(work.ReinterpretCast<uint32_t>(), qscale[i].ReinterpretCast<uint32_t>(), 1, BrcbRepeatParams(1, 8));
            sync();
            for (int j = 0; j < D; j += 64)
                Mul(q[j], q[j], work, uint64_t(64), uint8_t(count), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            sync();
            Brcb(work.ReinterpretCast<uint32_t>(), kscale[i].ReinterpretCast<uint32_t>(), 1, BrcbRepeatParams(1, 8));
            sync();
            for (int j = 0; j < D; j += 64)
                Mul(k[j], k[j], work, uint64_t(64), uint8_t(count), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            sync();
            Sub(v, v, k, count * D);
            sync();
            Brcb(work.ReinterpretCast<uint32_t>(), beta[i].ReinterpretCast<uint32_t>(), 1, BrcbRepeatParams(1, 8));
            sync();
            for (int j = 0; j < D; j += 64)
                Mul(v[j], v[j], work, uint64_t(64), uint8_t(count), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            sync();
            writeRows(dest, q, count, D, 2 * d.Z);
            writeRows(dest[d.Z], v, count, D, 2 * d.Z);
        }
    }
}
__aicore__ inline void applyTriangular(const MegaArgs& d, uint64_t coeff, uint64_t products, uint64_t pairs, int pitch,
                                       int chunk = 0)
{
    using namespace Catlass;
    using L = layout::RowMajor;
    using F = Gemm::GemmType<float, L>;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<32, 128, 64>,
                                         GemmShape<32, 128, 32>, F, F, F>;
    SetHF32Mode(false);
    Arch::Resource<typename Block::ArchTag> res;
    Block mul(res);
    for (int64_t job = GetBlockIdx(); job < int64_t(d.N) * d.V; job += GetBlockNum()) {
        int row = job / d.V, head = job % d.V;
        int start = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        int64_t first = int64_t(start) + int64_t(chunk) * 64;
        if (first >= end) continue;
        int n = med(64, end - first);
        int64_t page = index(d.ids, row, d.page64);
        if (n <= 0 || page <= 0 || page >= d.M) continue;
        auto rhs = gm<float>(products)[int64_t(first) * 2 * d.Z + d.Z + head * 128];
        L lb(n, 128, 2 * d.Z);
        for (int i = 0; i < n; i += 16) {
            int nr = med(n - i, 16);
            L la(2 * nr, n, d.V * pitch), lc(2 * nr, 128, d.Z);
            mul(gm<float>(coeff)[(int64_t(first + i) * 2 * d.V + head) * pitch], la, rhs, lb,
                gm<float>(pairs)[int64_t(first + i) * 2 * d.Z + head * 128], lc, GemmCoord(2 * nr, 128, n));
        }
    }
    sync();
}
}  // namespace mega
