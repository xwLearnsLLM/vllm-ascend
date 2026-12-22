#pragma once
namespace mega {
// Finish eight consecutive tokens at a time. A packed tile may cross a
// request boundary, so choose the page anew for each subrange of the tile.
template <bool WideHeads = false, class Args>
__aicore__ inline void finishVerify(const Args& d, uint64_t filtered, uint64_t meta, uint64_t gates, uint64_t pairs,
                                    uint64_t base, uint64_t output, int id, int workers)
{
    constexpr int R = 8, D = 128, Record = 264;
    int hk = (d.C - d.Z) / (2 * D);
    auto y = local<float>(0, R * D), tmp = local<float>(4096, R * D), gate = local<float>(8192, R * D);
    auto info = local<float>(12 * 1024, R * 4 * (WideHeads ? 48 : 32)), rec = local<float>(18 * 1024, R * Record);
    auto keys = local<float>(28 * 1024, R * D);
    auto sums = local<float>(33 * 1024, 64), inv = local<float>(34 * 1024, 8), aux = local<float>(35 * 1024, 8);
    auto buf = local<float>(36 * 1024, 64);
    auto narrow = local<bf>(38 * 1024, R * D);
    for (int64_t job = id; job < int64_t(up(d.T, R)) * d.V; job += workers) {
        int head = job % d.V, qhead = head / (d.V / hk);
        int64_t begin = job / d.V * R, last = begin + med(R, d.T - begin);
        for (int64_t t = begin; t < last;) {
            int lo = 0, hi = d.N;
            while (lo < hi) {
                int m = lo + (hi - lo) / 2;
                if (index(d.starts, m + 1, d.offset64) <= t)
                    lo = m + 1;
                else
                    hi = m;
            }
            int start = index(d.starts, lo, d.offset64), end = index(d.starts, lo + 1, d.offset64);
            int nr = med(last - t, end - t);
            int64_t page = index(d.ids, lo, d.page64), at = t * d.Z + head * D;
            if (page <= 0 || page >= d.M) {
                Duplicate(y, 0.f, nr * D);
                sync();
                Cast(narrow, y, RoundMode::CAST_RINT, nr * D);
                sync();
                writeRows(gm<bf>(output)[at], narrow, nr, D, d.Z);
                t += nr;
                continue;
            }
            int64_t pair = t * 2 * d.Z + head * D;
            readRows(y, gm<float>(pairs)[pair + d.Z], nr, D, 2 * d.Z);
            readRows(tmp, gm<float>(base)[pair], nr, D, 2 * d.Z);
            Add(y, y, tmp, nr * D);
            sync();
            Cast(narrow, y, RoundMode::CAST_RINT, nr * D);
            sync();
            Cast(y, narrow, RoundMode::CAST_NONE, nr * D);
            sync();
            if (nr < R) {
                Duplicate(y[nr * D], 0.f, (R - nr) * D);
                sync();
            }
            Mul(tmp, y, y, R * D);
            sync();
            Add(tmp, tmp, tmp[64], uint64_t(64), uint8_t(R), BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            sync();
            BlockReduceSum(buf, tmp, R, uint64_t(64), 1, 1, 16);
            sync();
            BlockReduceSum(sums, buf, 1, uint64_t(64), 1, 1, 8);
            sync();
            Muls(sums, sums, 1.f / D, R);
            sync();
            Adds(sums, sums, d.eps, R);
            sync();
            Rsqrt(inv, sums, R);
            sync();
            Mul(aux, sums, inv, R);
            sync();
            Mul(aux, aux, inv, R);
            sync();
            Muls(aux, aux, -0.5f, R);
            sync();
            Adds(aux, aux, 1.5f, R);
            sync();
            Mul(inv, inv, aux, R);
            sync();
            Brcb(buf.ReinterpretCast<uint32_t>(), inv.ReinterpretCast<uint32_t>(), 1, BrcbRepeatParams(1, 8));
            sync();
            readRows(gate, gm<float>(gates)[t * (d.C + d.Z) / 2 + head * D], nr, D, (d.C + d.Z) / 2);
            for (int c = 0; c < D; c += 64)
                Mul(y[c], y[c], buf, uint64_t(64), uint8_t(nr), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            sync();
            Mul(y, y, gate, nr * D);
            sync();
            Cast(narrow, y, RoundMode::CAST_RINT, nr * D);
            sync();
            writeRows(gm<bf>(output)[at], narrow, nr, D, d.Z);
            readRows(tmp, gm<float>(pairs)[pair], nr, D, 2 * d.Z);
            readRows(narrow, gm<bf>(filtered)[t * d.C + (hk + qhead) * D], nr, D, d.C);
            Cast(keys, narrow, RoundMode::CAST_NONE, nr * D);
            sync();
            load(info, gm<float>(meta)[t * 4 * d.V], nr * 4 * d.V);
            sync();
            for (int i = 0; i < nr; i++) {
                auto m = info[i * 4 * d.V];
                Adds(rec[i * Record], tmp[i * D], 0.f, D);
                Muls(rec[i * Record + D], keys[i * D], m.GetValue(d.V + qhead), D);
                rec.SetValue(i * Record + 2 * D, m.GetValue(2 * d.V + head));
            }
            sync();
            writeRows(gm<float>(d.replay)[replayPosition(d, page, head, t - start)], rec, nr, 2 * D + 1, 2 * D + 1);
            t += nr;
        }
    }
}
}  // namespace mega
