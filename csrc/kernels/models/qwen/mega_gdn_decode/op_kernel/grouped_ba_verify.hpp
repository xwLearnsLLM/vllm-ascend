// Included inside namespace mega after the shared short-window helpers.
__aicore__ inline void pairedDotsFast(LocalTensor<float> kd, LocalTensor<float> qd, LocalTensor<float> keys,
                                      LocalTensor<float> k, LocalTensor<float> q, LocalTensor<float> ktmp,
                                      LocalTensor<float> qtmp, int count)
{
    const int rows = up(count, 8) * 8;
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
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void scaleGroupedHeadRows(LocalTensor<float> values, LocalTensor<float> scales, int rows)
{
    if (rows == 1) {
        Muls(values, values, scales.GetValue(0), 128);
        PipeBarrier<PIPE_V>();
        return;
    }
    auto br = local<float>(140 * 1024, 128);
    Brcb(br.ReinterpretCast<uint32_t>(), scales.ReinterpretCast<uint32_t>(), up(rows, 8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    for (int c = 0; c < 128; c += 64) {
        Mul(values[c], values[c], br, uint64_t(64), uint8_t(rows), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    }
    PipeBarrier<PIPE_V>();
}

// Packed multi-head verifier for S==5 short windows (1 <= n <= 5, Heads in {2, 3, 4}).
// All Heads value heads sharing one Q/K head are loaded and processed horizontally as
// contiguous [n, Heads*128] strips:
//   - 1 concurrent MTE2 wave loads Q, K, metadata, V[Heads], core[Heads], read[Heads], gate[Heads].
//   - Scalar metadata and dot tables are hoisted to stack registers before the causal loop.
//   - Vector ops run across all Heads (256..512 floats) and a single batched RMSNorm covers all n*Heads rows.
//   - MTE3 replay & gated stores overlap with the next job's MTE2 loads and Q/K dot products.
// Peak UB layout strictly within [0, 146 KiB) << 192 KiB with zero address overlap.
template <int Heads, class Args>
__aicore__ inline void groupedBaVerifyPacked(const Args& d, uint64_t filtered, uint64_t prepared, uint64_t products,
                                             uint64_t qkvz, uint64_t gated, int id, int workers, int hk, int group,
                                             int subgroups)
{
    constexpr int D = 128;
    constexpr int MaxRows = 5;
    constexpr int RowCap = 8;
    constexpr int Lanes = Heads * D;
    constexpr int MaxTotalRows = ((MaxRows * Heads + 7) / 8) * 8;
    constexpr int ReplayStride = 264;

    auto keys = local<float>(0, RowCap * D);
    auto queries = local<float>(4 * 1024, RowCap * D);
    auto tmp = local<float>(8 * 1024, RowCap * D);
    auto qtmp = local<float>(12 * 1024, RowCap * D);
    auto tableK = local<float>(16 * 1024, RowCap * RowCap);
    auto tableQ = local<float>(17 * 1024, RowCap * RowCap);
    auto qnorm = local<float>(18 * 1024, RowCap);
    auto knorm = local<float>(19 * 1024, RowCap);
    auto metadata = local<float>(20 * 1024, MaxRows * 4 * 48);

    auto core = local<float>(24 * 1024, MaxTotalRows * D);
    auto read = local<float>(36 * 1024, MaxRows * Lanes);
    auto values = local<float>(48 * 1024, MaxRows * Lanes);
    auto gate = local<float>(60 * 1024, MaxRows * Lanes);
    auto updates = local<float>(72 * 1024, MaxRows * Lanes);
    auto normTmp = local<float>(84 * 1024, MaxTotalRows * D);
    auto records = local<float>(96 * 1024, MaxRows * Heads * ReplayStride);
    auto sums = local<float>(118 * 1024, 128);
    auto work = local<float>(119 * 1024, 256);
    auto inv = local<float>(120 * 1024, 128);
    auto aux = local<float>(121 * 1024, 128);
    auto rounded = local<bf>(124 * 1024, MaxRows * Lanes);
    auto narrowKeys = local<bf>(130 * 1024, MaxRows * D);
    auto narrowValues = local<bf>(132 * 1024, MaxRows * Lanes);
    auto narrowQ = local<bf>(138 * 1024, MaxRows * D);

    const int gatePitch = (d.C + d.Z) / 2;
    const bool fusedDual = ckptFusedDual(d);
    const DataCopyPadExtParams<bf> bfPad{false, 0, 0, 0};
    const DataCopyPadExtParams<float> fpPad{false, 0, 0, 0};
    bool replayMte3VPending = false;
    bool replayMte3SPending = false;
    bool outMte3VPending = false;
    bool vMte2Pending = false;
    bool sMte2Pending = false;

    for (int64_t job = id; job < int64_t(d.N) * hk * subgroups; job += workers) {
        const int row = int(job / (hk * subgroups));
        const int qhead = int((job / subgroups) % hk);
        const int firstHead = qhead * group + int(job % subgroups) * Heads;
        const int first = index(d.starts, row, d.offset64);
        const int end = index(d.starts, row + 1, d.offset64);
        if (first >= end) continue;
        const int n = end - first;
        const int64_t page = index(d.ids, row, d.page64);
        const uint16_t urows = static_cast<uint16_t>(n);
        const int totalRows = n * Heads;
        const int totalElems = totalRows * D;
        const DataCopyExtParams outCopy{urows, Lanes * sizeof(bf), 0, uint32_t((d.Z - Lanes) * sizeof(bf)), 0};
        auto dest = gm<bf>(gated)[int64_t(first) * d.Z + firstHead * D];

        if (page <= 0 || page >= d.M) {
            if (outMte3VPending) {
                WaitFlag<HardEvent::MTE3_V>(1);
                outMte3VPending = false;
            }
            Duplicate(core, 0.f, totalElems);
            PipeBarrier<PIPE_V>();
            Cast(rounded, core, RoundMode::CAST_RINT, totalElems);
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            DataCopyPad(dest, rounded, outCopy);
            SetFlag<HardEvent::MTE3_V>(1);
            outMte3VPending = true;
            if (vMte2Pending) WaitFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(0);
            vMte2Pending = true;
            continue;
        }

        // Single concurrent MTE2 wave: none of these buffers alias previous job's MTE3 records/rounded.
        if (vMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(0);
            vMte2Pending = false;
        }
        if (sMte2Pending) {
            WaitFlag<HardEvent::S_MTE2>(0);
            sMte2Pending = false;
        }
        auto firstConv = gm<bf>(filtered)[int64_t(first) * d.C];
        auto gateInput = gm<float>(qkvz)[int64_t(first) * gatePitch + firstHead * D];
        const DataCopyExtParams qkCopy{urows, D * sizeof(bf), uint32_t((d.C - D) * sizeof(bf)), 0, 0};
        const DataCopyExtParams vCopy{urows, Lanes * sizeof(bf), uint32_t((d.C - Lanes) * sizeof(bf)), 0, 0};
        const DataCopyExtParams gateCopy{urows, Lanes * sizeof(float), uint32_t((gatePitch - Lanes) * sizeof(float)), 0,
                                         0};

        if (n < RowCap) Duplicate(keys[n * D], 0.f, (RowCap - n) * D);
        DataCopyPad(narrowQ, firstConv[qhead * D], qkCopy, bfPad);
        DataCopyPad(narrowKeys, firstConv[(qhead + hk) * D], qkCopy, bfPad);
        DataCopyPad(narrowValues, firstConv[(2 * hk + firstHead) * D], vCopy, bfPad);
        const int64_t reqProdBase = int64_t(first) * 2 * d.Z;
        if constexpr (Heads == 2) {
            if (fusedDual) {
                const int64_t pBase = reqProdBase + int64_t(firstHead) * 2 * n * D;
                const DataCopyExtParams prodCopy{urows, Lanes * sizeof(float), Lanes * sizeof(float), 0, 0};
                DataCopyPad(core, gm<float>(products)[pBase], prodCopy, fpPad);
                DataCopyPad(read, gm<float>(products)[pBase + Lanes], prodCopy, fpPad);
            } else {
                const DataCopyExtParams prodCopy{urows, D * sizeof(float), D * sizeof(float),
                                                 uint32_t((Lanes - D) * sizeof(float) / 32), 0};
                for (int h = 0; h < Heads; ++h) {
                    const int64_t pBase = reqProdBase + int64_t(firstHead + h) * 2 * n * D;
                    DataCopyPad(core[h * D], gm<float>(products)[pBase], prodCopy, fpPad);
                    DataCopyPad(read[h * D], gm<float>(products)[pBase + D], prodCopy, fpPad);
                }
            }
        } else {
            const int stepH = fusedDual ? 2 : 1;
            for (int h = 0; h < Heads; h += stepH) {
                const int hNow = med(stepH, Heads - h);
                const int wElems = hNow * D;
                const int64_t pBase = reqProdBase + int64_t(firstHead + h) * 2 * n * D;
                const DataCopyExtParams prodCopy{urows, uint32_t(wElems * sizeof(float)),
                                                 uint32_t(wElems * sizeof(float)),
                                                 uint32_t((Lanes - wElems) * sizeof(float) / 32), 0};
                DataCopyPad(core[h * D], gm<float>(products)[pBase], prodCopy, fpPad);
                DataCopyPad(read[h * D], gm<float>(products)[pBase + wElems], prodCopy, fpPad);
            }
        }
        DataCopyPad(gate, gateInput, gateCopy, fpPad);
        load(metadata, gm<float>(prepared)[int64_t(first) * 4 * d.V], n * 4 * d.V);
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::MTE2_S>(0);

        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(queries, narrowQ, RoundMode::CAST_NONE, n * D);
        Cast(keys, narrowKeys, RoundMode::CAST_NONE, n * D);
        Cast(values, narrowValues, RoundMode::CAST_NONE, totalElems);

        // Hoist all per-token/per-head metadata into registers once.
        WaitFlag<HardEvent::MTE2_S>(0);
        float qnArr[MaxRows], knArr[MaxRows];
        float decArr[MaxRows][Heads], betaArr[MaxRows][Heads];
        float prefix[Heads];
        for (int h = 0; h < Heads; ++h) prefix[h] = 1.f;
        for (int i = 0; i < n; ++i) {
            const int mbase = i * 4 * d.V;
            qnArr[i] = metadata.GetValue(mbase + qhead);
            knArr[i] = metadata.GetValue(mbase + d.V + qhead);
            qnorm.SetValue(i, qnArr[i]);
            knorm.SetValue(i, knArr[i]);
            for (int h = 0; h < Heads; ++h) {
                decArr[i][h] = metadata.GetValue(mbase + 2 * d.V + firstHead + h);
                betaArr[i][h] = metadata.GetValue(mbase + 3 * d.V + firstHead + h);
            }
        }
        SetFlag<HardEvent::S_V>(0);
        SetFlag<HardEvent::S_MTE2>(0);
        sMte2Pending = true;
        WaitFlag<HardEvent::S_V>(0);
        PipeBarrier<PIPE_V>();

        // Normalize Q and K once for all Heads; scale core & read across all (i, h) in one vector burst.
        scaleGroupedHeadRows(queries, qnorm, n);
        scaleGroupedHeadRows(keys, knorm, n);
        for (int i = 0; i < n; ++i) {
            for (int h = 0; h < Heads; ++h) {
                prefix[h] *= decArr[i][h];
                const int off = i * Lanes + h * D;
                Muls(core[off], core[off], prefix[h] * qnArr[i], D);
                Muls(read[off], read[off], prefix[h] * knArr[i], D);
            }
        }
        // Compute causal Q/K dot tables for all i = 0..n-1.
        for (int i = 0; i < n; ++i) {
            auto kd = tableK[i * RowCap], qd = tableQ[i * RowCap];
            if (i)
                pairedDotsFast(kd, qd, keys, keys[i * D], queries[i * D], tmp, qtmp, i + 1);
            else
                matvec(qd, keys, queries[0], tmp, 1, D);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);

        float tk[MaxRows][MaxRows], tq[MaxRows][MaxRows];
        for (int i = 0; i < n; ++i) {
            const int rowOff = i * RowCap;
            for (int j = 0; j < i; ++j) {
                tk[i][j] = tableK.GetValue(rowOff + j);
                tq[i][j] = tableQ.GetValue(rowOff + j);
            }
            tq[i][i] = tableQ.GetValue(rowOff + i);
        }

        if (replayMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(0);
            replayMte3VPending = false;
        }
        if (replayMte3SPending) {
            WaitFlag<HardEvent::MTE3_S>(0);
            replayMte3SPending = false;
        }

        // Packed causal verify loop: all Heads run together per token with zero UB GetValue() stalls.
        float factors[MaxRows][Heads];
        for (int i = 0; i < n; ++i) {
            const int rowBase = i * Lanes;
            for (int j = 0; j < i; ++j) {
                const int prevBase = j * Lanes;
                const float kdot = tk[i][j], qdot = tq[i][j];
                for (int h = 0; h < Heads; ++h) {
                    factors[j][h] *= decArr[i][h];
                    const int dstOff = rowBase + h * D;
                    const int srcOff = prevBase + h * D;
                    Axpy(read[dstOff], updates[srcOff], factors[j][h] * kdot, D);
                    Axpy(core[dstOff], updates[srcOff], factors[j][h] * qdot, D);
                }
                PipeBarrier<PIPE_V>();
            }
            for (int h = 0; h < Heads; ++h) factors[i][h] = 1.f;
            Sub(normTmp, values[rowBase], read[rowBase], Lanes);
            PipeBarrier<PIPE_V>();
            for (int h = 0; h < Heads; ++h) {
                Muls(updates[rowBase + h * D], normTmp[h * D], betaArr[i][h], D);
            }
            PipeBarrier<PIPE_V>();
            // All Heads share the exact same diagonal dot product tq[i][i] = q_i . k_i.
            Axpy(core[rowBase], updates[rowBase], tq[i][i], Lanes);
            for (int h = 0; h < Heads; ++h) {
                auto rec = records[(h * n + i) * ReplayStride];
                Adds(rec, updates[rowBase + h * D], 0.f, D);
                Adds(rec[D], keys[i * D], 0.f, D);
                rec.SetValue(2 * D, decArr[i][h]);
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(0);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        const DataCopyExtParams replayCopy{urows, (2 * D + 1) * sizeof(float), 0, 0, 0};
        auto replayGm = gm<float>(d.replay);
        replayGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        for (int h = 0; h < Heads; ++h) {
            DataCopyPad(replayGm[replayPosition(d, page, firstHead + h, 0)], records[h * n * ReplayStride], replayCopy);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_S>(0);
        replayMte3VPending = true;
        replayMte3SPending = true;

        // Single batched RMSNorm across all totalRows = n * Heads rows (matches per-head BF16 boundary).
        if (outMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(1);
            outMte3VPending = false;
        }
        Cast(rounded, core, RoundMode::CAST_RINT, totalElems);
        PipeBarrier<PIPE_V>();
        Cast(core, rounded, RoundMode::CAST_NONE, totalElems);
        const int normRows = up(totalRows, 8) * 8;
        if (totalRows < normRows) {
            Duplicate(core[totalElems], 0.f, (normRows - totalRows) * D);
        }
        PipeBarrier<PIPE_V>();
        Mul(normTmp, core, core, normRows * D);
        PipeBarrier<PIPE_V>();
        Add(normTmp, normTmp, normTmp[64], uint64_t(64), uint8_t(normRows), BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        BlockReduceSum(work, normTmp, uint8_t(normRows), uint64_t(64), 1, 1, 16);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(sums, work, uint8_t(normRows / 8), uint64_t(64), 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(sums, sums, 1.f / D, normRows);
        PipeBarrier<PIPE_V>();
        Adds(sums, sums, d.eps, normRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(inv, sums, normRows);
        PipeBarrier<PIPE_V>();
        Mul(aux, sums, inv, normRows);
        PipeBarrier<PIPE_V>();
        Mul(aux, aux, inv, normRows);
        PipeBarrier<PIPE_V>();
        Muls(aux, aux, -0.5f, normRows);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 1.5f, normRows);
        PipeBarrier<PIPE_V>();
        Mul(inv, inv, aux, normRows);
        PipeBarrier<PIPE_V>();
        Brcb(work.ReinterpretCast<uint32_t>(), inv.ReinterpretCast<uint32_t>(), uint8_t(normRows / 8),
             BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < D; j += 64) {
            Mul(core[j], core[j], work, uint64_t(64), uint8_t(totalRows), BinaryRepeatParams(1, 1, 0, 16, 16, 1));
        }
        PipeBarrier<PIPE_V>();
        Mul(core, core, gate, totalElems);
        PipeBarrier<PIPE_V>();
        Cast(rounded, core, RoundMode::CAST_RINT, totalElems);
        SetFlag<HardEvent::V_MTE2>(0);
        vMte2Pending = true;
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopyPad(dest, rounded, outCopy);
        SetFlag<HardEvent::MTE3_V>(1);
        outMte3VPending = true;
    }

    if (replayMte3VPending) WaitFlag<HardEvent::MTE3_V>(0);
    if (replayMte3SPending) WaitFlag<HardEvent::MTE3_S>(0);
    if (outMte3VPending) WaitFlag<HardEvent::MTE3_V>(1);
    if (vMte2Pending) WaitFlag<HardEvent::V_MTE2>(0);
    if (sMte2Pending) WaitFlag<HardEvent::S_MTE2>(0);
    sync();
}

template <bool WideHeads = false, class Args>
__aicore__ inline void groupedBaVerify(const Args& d, uint64_t filtered, uint64_t prepared, uint64_t products,
                                       uint64_t qkvz, uint64_t gated, int id, int workers)
{
    const int hk = (d.C - d.Z) / 256, group = d.V / hk;
    const int perJob = group == 4 && d.S <= 8 && int64_t(d.N) * hk < 2 * workers ? 2 : group;
    const int subgroups = group / perJob;
    if (perJob == 3) {
        groupedBaVerifyPacked<3>(d, filtered, prepared, products, qkvz, gated, id, workers, hk, group, subgroups);
    } else if (perJob == 2) {
        groupedBaVerifyPacked<2>(d, filtered, prepared, products, qkvz, gated, id, workers, hk, group, subgroups);
    } else {
        groupedBaVerifyPacked<4>(d, filtered, prepared, products, qkvz, gated, id, workers, hk, group, subgroups);
    }
}
