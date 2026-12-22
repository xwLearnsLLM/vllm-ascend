// Included inside namespace mega for the wide-batch projection image.
// Both dot products use the same resident keys. Issue the independent
// vector operations together between dependent reduction steps.
__aicore__ inline void pairedDots(LocalTensor<float> kd, LocalTensor<float> qd, LocalTensor<float> keys,
                                  LocalTensor<float> k, LocalTensor<float> q, LocalTensor<float> ktmp,
                                  LocalTensor<float> qtmp, int count)
{
    int rows = up(count, 8) * 8;
    const BinaryRepeatParams rep(1, 1, 1, 16, 16, 0);
    const uint64_t mask = 64;
    Mul(ktmp, keys, k, mask, uint8_t(rows), rep);
    Mul(qtmp, keys, q, mask, uint8_t(rows), rep);
    PipeBarrier<PIPE_V>();
    MulAddDst(ktmp, keys[64], k[64], mask, uint8_t(rows), rep);
    MulAddDst(qtmp, keys[64], q[64], mask, uint8_t(rows), rep);
    PipeBarrier<PIPE_V>();
    auto wk = local<float>(144 * 1024, 128), wq = local<float>(145 * 1024, 128);
    BlockReduceSum(wk, ktmp, uint8_t(rows), mask, 1, 1, 16);
    BlockReduceSum(wq, qtmp, uint8_t(rows), mask, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    BlockReduceSum(kd, wk, uint8_t(rows / 8), mask, 1, 1, 8);
    BlockReduceSum(qd, wq, uint8_t(rows / 8), mask, 1, 1, 8);
    sync();
}
__aicore__ inline void scaleHeadRows(LocalTensor<float> values, LocalTensor<float> scales, int n)
{
    auto br = local<float>(110 * 1024, 128);
    Brcb(br.ReinterpretCast<uint32_t>(), scales.ReinterpretCast<uint32_t>(), up(n, 8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    for (int c = 0; c < 128; c += 64)
        Mul(values[c], values[c], br, uint64_t(64), uint8_t(n), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void normalizeHeadInputs(LocalTensor<float> queries, LocalTensor<float> keys, LocalTensor<float> core,
                                           LocalTensor<float> read, LocalTensor<float> qnorm, LocalTensor<float> knorm,
                                           LocalTensor<float> qp, LocalTensor<float> kp, int n)
{
    constexpr int BroadcastSize = 128;
    auto factors = local<float>(110 * 1024, 4 * BroadcastSize);
    auto queryScale = factors[0], keyScale = factors[BroadcastSize];
    auto coreScale = factors[2 * BroadcastSize], readScale = factors[3 * BroadcastSize];
    const auto repeats = up(n, 8);
    const BrcbRepeatParams broadcast(1, 8);
    Brcb(queryScale.ReinterpretCast<uint32_t>(), qnorm.ReinterpretCast<uint32_t>(), repeats, broadcast);
    Brcb(keyScale.ReinterpretCast<uint32_t>(), knorm.ReinterpretCast<uint32_t>(), repeats, broadcast);
    Brcb(coreScale.ReinterpretCast<uint32_t>(), qp.ReinterpretCast<uint32_t>(), repeats, broadcast);
    Brcb(readScale.ReinterpretCast<uint32_t>(), kp.ReinterpretCast<uint32_t>(), repeats, broadcast);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams multiply(1, 1, 0, 16, 16, 1);
    for (int column = 0; column < 128; column += 64) {
        Mul(queries[column], queries[column], queryScale, uint64_t(64), uint8_t(n), multiply);
        Mul(keys[column], keys[column], keyScale, uint64_t(64), uint8_t(n), multiply);
        Mul(core[column], core[column], coreScale, uint64_t(64), uint8_t(n), multiply);
        Mul(read[column], read[column], readScale, uint64_t(64), uint8_t(n), multiply);
    }
    PipeBarrier<PIPE_V>();
}
template <bool Batched = false, bool WideHeads = false, class Args>
__aicore__ inline void shortVerify(const Args& d, uint64_t filtered, uint64_t prepared, uint64_t products,
                                   uint64_t qkvz, uint64_t gated, int id, int workers, bool compactProducts = false)
{
    constexpr int D = 128, MaxRows = 16, ReplayStride = 264;
    auto keys = local<float>(0, MaxRows * D), updates = local<float>(8 * 1024, MaxRows * D);
    auto tmp = local<float>(16 * 1024, MaxRows * D);
    auto keyDots = local<float>(24 * 1024, MaxRows), queryDots = local<float>(25 * 1024, MaxRows);
    auto queries = local<float>(26 * 1024, MaxRows * D);
    auto read = local<float>(34 * 1024, MaxRows * D), core = local<float>(42 * 1024, MaxRows * D);
    auto values = local<float>(50 * 1024, MaxRows * D), gate = local<float>(58 * 1024, MaxRows * D);
    auto metadata = local<float>((WideHeads ? 146 : 66) * 1024, MaxRows * 4 * (WideHeads ? 48 : 32));
    auto term = local<float>(74 * 1024, D);
    auto records = local<float>(76 * 1024, MaxRows * ReplayStride);
    auto rounded = local<bf>(160 * 1024, MaxRows * D);
    const int hk = (d.C - d.Z) / (2 * D);
    const int group = d.V / hk;
    const bool fusedDual = compactProducts && ckptFusedDual(d);
    for (int job = id; job < d.N * d.V; job += workers) {
        int row = job / d.V, head = job % d.V;
        int first = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        if (first >= end) continue;
        int n = end - first;
        int64_t page = index(d.ids, row, d.page64);
        auto dest = gm<bf>(gated)[int64_t(first) * d.Z + head * D];
        if (page <= 0 || page >= d.M) {
            Duplicate(core, 0.f, n * D);
            sync();
            Cast(rounded, core, RoundMode::CAST_RINT, n * D);
            sync();
            writeRows(dest, rounded, n, D, d.Z);
            continue;
        }
        int qhead = head / group;
        if constexpr (Batched) {
            auto firstConv = gm<bf>(filtered)[int64_t(first) * d.C];
            const int gatePitch = (d.C + d.Z) / 2;
            auto gateInput = gm<float>(qkvz)[int64_t(first) * gatePitch + head * D];
            auto narrowKeys = local<bf>(164 * 1024, MaxRows * D);
            auto narrowValues = local<bf>(168 * 1024, MaxRows * D);
            if (n < MaxRows) Duplicate(keys[n * D], 0.f, (MaxRows - n) * D);

            const uint16_t rows = static_cast<uint16_t>(n);
            const DataCopyExtParams convCopy{rows, D * sizeof(bf), uint32_t((d.C - D) * sizeof(bf)), 0, 0};
            const DataCopyExtParams gateCopy{rows, D * sizeof(float), uint32_t((gatePitch - D) * sizeof(float)), 0, 0};
            const DataCopyPadExtParams<bf> bfPadding{false, 0, 0, 0};
            const DataCopyPadExtParams<float> floatPadding{false, 0, 0, 0};
            DataCopyPad(rounded, firstConv[qhead * D], convCopy, bfPadding);
            DataCopyPad(narrowKeys, firstConv[(qhead + hk) * D], convCopy, bfPadding);
            DataCopyPad(narrowValues, firstConv[(2 * hk + head) * D], convCopy, bfPadding);
            if (compactProducts) {
                int prodW = D;
                int64_t pOff = int64_t(first) * 2 * d.Z + int64_t(head) * 2 * n * D;
                if (fusedDual) {
                    const int localH = head - qhead * group;
                    const int pairStart = (localH / 2) * 2;
                    const int headsNow = med(2, group - pairStart);
                    prodW = headsNow * D;
                    pOff = int64_t(first) * 2 * d.Z + int64_t(qhead * group + pairStart) * 2 * n * D +
                           (localH - pairStart) * D;
                }
                auto product = gm<float>(products)[pOff];
                const DataCopyExtParams productCopy{rows, D * sizeof(float), uint32_t((2 * prodW - D) * sizeof(float)),
                                                    0, 0};
                DataCopyPad(core, product, productCopy, floatPadding);
                DataCopyPad(read, product[prodW], productCopy, floatPadding);
            } else {
                auto product = gm<float>(products)[int64_t(first) * 2 * d.Z + head * D];
                const DataCopyExtParams productCopy{rows, D * sizeof(float), uint32_t((2 * d.Z - D) * sizeof(float)), 0,
                                                    0};
                DataCopyPad(core, product, productCopy, floatPadding);
                DataCopyPad(read, product[d.Z], productCopy, floatPadding);
            }
            DataCopyPad(gate, gateInput, gateCopy, floatPadding);
            load(metadata, gm<float>(prepared)[int64_t(first) * 4 * d.V], n * 4 * d.V);
            SetFlag<HardEvent::MTE2_V>(0);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(queries, rounded, RoundMode::CAST_NONE, n * D);
            Cast(keys, narrowKeys, RoundMode::CAST_NONE, n * D);
            Cast(values, narrowValues, RoundMode::CAST_NONE, n * D);
            WaitFlag<HardEvent::MTE2_S>(0);
        } else {
            auto firstConv = gm<bf>(filtered)[int64_t(first) * d.C];
            readHeads(queries, firstConv[qhead * D], n, d.C);
            if (n < MaxRows) {
                Duplicate(keys[n * D], 0.f, (MaxRows - n) * D);
                sync();
            }
            readHeads(keys, firstConv[(qhead + hk) * D], n, d.C);
            readHeads(values, firstConv[(2 * hk + head) * D], n, d.C);
            auto product = gm<float>(products)[int64_t(first) * 2 * d.Z + head * D];
            readRows(core, product, n, D, 2 * d.Z);
            readRows(read, product[d.Z], n, D, 2 * d.Z);
            readRows(gate, gm<float>(qkvz)[int64_t(first) * (d.C + d.Z) / 2 + head * D], n, D, (d.C + d.Z) / 2);
            load(metadata, gm<float>(prepared)[int64_t(first) * 4 * d.V], n * 4 * d.V);
            sync();
        }
        auto qnorm = local<float>(104 * 1024, MaxRows), knorm = local<float>(105 * 1024, MaxRows);
        auto qp = local<float>(106 * 1024, MaxRows), kp = local<float>(107 * 1024, MaxRows);
        auto qtmp = local<float>(112 * 1024, MaxRows * D);
        float factors[MaxRows], prefix = 1.f;
        for (int i = 0; i < n; i++) {
            auto info = metadata[i * 4 * d.V];
            float qi = info.GetValue(qhead), ki = info.GetValue(d.V + qhead);
            const float decay = info.GetValue(2 * d.V + head);
            prefix *= decay;
            if constexpr (Batched) records.SetValue(i * ReplayStride + 2 * D, decay);
            qnorm.SetValue(i, qi);
            knorm.SetValue(i, ki);
            qp.SetValue(i, prefix * qi);
            kp.SetValue(i, prefix * ki);
        }
        if constexpr (Batched) {
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            PipeBarrier<PIPE_V>();
            normalizeHeadInputs(queries, keys, core, read, qnorm, knorm, qp, kp, n);
        } else {
            sync();
            scaleHeadRows(queries, qnorm, n);
            scaleHeadRows(keys, knorm, n);
            scaleHeadRows(core, qp, n);
            scaleHeadRows(read, kp, n);
        }
        for (int i = 0; i < n; i++) {
            int off = i * D;
            auto info = metadata[i * 4 * d.V];
            float decay = info.GetValue(2 * d.V + head), beta = info.GetValue(3 * d.V + head);
            if (i)
                pairedDots(keyDots, queryDots, keys, keys[off], queries[off], tmp, qtmp, i + 1);
            else
                matvec(queryDots, keys, queries[off], tmp, 1, D);
            for (int j = 0; j < i; j++) {
                factors[j] *= decay;
                Axpy(read[off], updates[j * D], factors[j] * keyDots.GetValue(j), D);
                Axpy(core[off], updates[j * D], factors[j] * queryDots.GetValue(j), D);
                PipeBarrier<PIPE_V>();
            }
            factors[i] = 1.f;
            Sub(term, values[off], read[off], D);
            PipeBarrier<PIPE_V>();
            Muls(updates[off], term, beta, D);
            PipeBarrier<PIPE_V>();
            if constexpr (Batched) {
                // These operations only read the completed update and write separate buffers.
                const float queryDot = queryDots.GetValue(i);
                auto rec = records[i * ReplayStride];
                Axpy(core[off], updates[off], queryDot, D);
                Adds(rec, updates[off], 0.f, D);
                Adds(rec[D], keys[off], 0.f, D);
                PipeBarrier<PIPE_V>();
            } else {
                Axpy(core[off], updates[off], queryDots.GetValue(i), D);
                PipeBarrier<PIPE_V>();
                auto rec = records[i * ReplayStride];
                Adds(rec, updates[off], 0.f, D);
                Adds(rec[D], keys[off], 0.f, D);
                sync();
                rec.SetValue(2 * D, decay);
                sync();
            }
        }
        if constexpr (Batched) {
            SetFlag<HardEvent::V_MTE3>(0);
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
        } else {
            sync();
        }
        const DataCopyExtParams replayCopy{static_cast<uint16_t>(n), (2 * D + 1) * sizeof(float), 0, 0, 0};
        auto replayGm = gm<float>(d.replay);
        replayGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(replayGm[replayPosition(d, page, head, 0)], records, replayCopy);
        Cast(rounded, core, RoundMode::CAST_RINT, n * D);
        PipeBarrier<PIPE_V>();
        Cast(core, rounded, RoundMode::CAST_NONE, n * D);
        const int normRows = up(n, 8) * 8;
        if (n < normRows) {
            Duplicate(core[n * D], 0.f, (normRows - n) * D);
        }
        PipeBarrier<PIPE_V>();
        Mul(tmp, core, core, normRows * D);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[64], uint64_t(64), normRows, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        auto sums = local<float>(96 * 1024, 128), work = local<float>(97 * 1024, 128);
        BlockReduceSum(work, tmp, normRows, uint64_t(64), 1, 1, 16);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(sums, work, normRows / 8, uint64_t(64), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(sums, sums, 1.f / D, normRows);
        PipeBarrier<PIPE_V>();
        Adds(sums, sums, d.eps, normRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(keyDots, sums, normRows);
        PipeBarrier<PIPE_V>();
        Mul(queryDots, sums, keyDots, normRows);
        PipeBarrier<PIPE_V>();
        Mul(queryDots, queryDots, keyDots, normRows);
        PipeBarrier<PIPE_V>();
        Muls(queryDots, queryDots, -0.5f, normRows);
        PipeBarrier<PIPE_V>();
        Adds(queryDots, queryDots, 1.5f, normRows);
        PipeBarrier<PIPE_V>();
        Mul(keyDots, keyDots, queryDots, normRows);
        PipeBarrier<PIPE_V>();
        Brcb(work.ReinterpretCast<uint32_t>(), keyDots.ReinterpretCast<uint32_t>(), normRows / 8,
             BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < D; j += 64) {
            Mul(core[j], core[j], work, uint64_t(64), uint8_t(n), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            if constexpr (!Batched) PipeBarrier<PIPE_V>();
        }
        if constexpr (Batched) PipeBarrier<PIPE_V>();
        Mul(core, core, gate, n * D);
        PipeBarrier<PIPE_V>();
        Cast(rounded, core, RoundMode::CAST_RINT, n * D);
        sync();
        writeRows(dest, rounded, n, D, d.Z);
    }
}
