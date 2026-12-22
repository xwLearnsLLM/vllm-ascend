// The owning Vector core keeps the checkpoint, three historical taps,
// fourth-tap weights and optional BA gates across the QKVZ handoff.
// All intermediate helpers used before verification stay outside [64,156) KiB.
template <class Args>
__aicore__ inline void singlePrefetch(const Args& d, int head, int64_t p = -1)
{
    constexpr int D = 128;
    if (head >= d.V) return;
    if (p == -1) p = singlePage(d);
    if (p <= 0 || p >= d.M) return;
    int hk = (d.C - d.Z) / 256, qhead = head / (d.V / hk);
    auto prefix = local<float>(128 * 1024, 3 * D), weight = local<float>(130 * 1024, 3 * D);
    auto hist = local<bf>(0, 3 * D), filter = local<bf>(1024, 4 * D);
    auto a = local<float>(4096, 3 * D), w = local<float>(8192, 4 * D);
    for (int part = 0; part < 3; part++) {
        int col = (part == 2 ? 2 * hk + head : part * hk + qhead) * D;
        readRows(hist, gm<bf>(d.history)[historyPage(d, p) + col], 3, D, d.C);
        readRows(filter, gm<bf>(d.conv)[col], 4, D, d.C);
        Cast(a, hist, RoundMode::CAST_NONE, 3 * D);
        Cast(w, filter, RoundMode::CAST_NONE, 4 * D);
        sync();
        Mul(a, a, w, 3 * D);
        Adds(weight[part * D], w[3 * D], 0.f, D);
        sync();
        Add(prefix[part * D], a, a[D], D);
        sync();
        Add(prefix[part * D], prefix[part * D], a[2 * D], D);
        sync();
    }
    if (!d.sba) {
        auto x = local<float>(0, 5120), b = local<float>(20 * 1024, 5120), aval = local<float>(40 * 1024, 5120);
        auto scalar = local<float>(60 * 1024, 8);
        auto rounded = local<bf>(61 * 1024, 16);
        bfload(x, d.x, 0, d.H);
        bfload(b, d.wb, int64_t(head) * d.H, d.H);
        bfload(aval, d.wb, int64_t(d.V + head) * d.H, d.H);
        Mul(b, b, x, d.H);
        Mul(aval, aval, x, d.H);
        sync();
        float bsum = sum1(b, d.H), asum = sum1(aval, d.H);
        scalar.SetValue(0, bsum);
        scalar.SetValue(1, asum);
        sync();
        Cast(rounded, scalar, RoundMode::CAST_RINT, 2);
        sync();
        Cast(scalar, rounded, RoundMode::CAST_NONE, 2);
        sync();
        float logit = scalar.GetValue(1) + gm<float>(d.bias).GetValue(head);
        float sp = stableSoftplus(logit);
        auto g = local<float>(154 * 1024, 8);
        float decay = unary(-unary(gm<float>(d.logs).GetValue(head), 0) * sp, 0);
        float beta = 1.f / (1.f + unary(-scalar.GetValue(0), 0));
        g.SetValue(0, decay);
        g.SetValue(1, beta);
        sync();
    }
    auto gamma = local<float>(152 * 1024, D), state = local<float>(64 * 1024, D * D);
    bfload(gamma, d.gamma, 0, D);
    int64_t offset = checkpointHead(d, p, head);
    if (d.cp32) {
        load(state, gm<float>(d.cp)[offset], D * D);
        sync();
    } else
        bfload(state, d.cp, offset, D * D);
}
// All four projected stripes are contiguous in the owning vector core's UB.
// Only one head stores each raw Q/K stripe for the deferred convolution history.
__aicore__ inline void loadOneQuantizedHead(const MegaArgs& d, uint64_t acc, float step, uint64_t raw, int head,
                                            LocalTensor<float> qkv)
{
    constexpr int D = 128, Channels = 4 * D;
    const int hk = (d.C - d.Z) / 256, group = d.V / hk, qhead = head / group;
    const int offsets[4] = {qhead * D, (hk + qhead) * D, (2 * hk + head) * D, d.C + head * D};
    auto ints = local<int32_t>(0, Channels);
    auto values = local<float>(2048, Channels), scale = local<float>(4096, Channels);
    auto narrow = local<bf>(6144, Channels);
    for (int part = 0; part < 4; part++) {
        load(ints[part * D], gm<int32_t>(acc)[offsets[part]], D);
        load(narrow[part * D], gm<bf>(d.sqkvz)[offsets[part]], D);
    }
    sync();
    Cast(values, ints, RoundMode::CAST_RINT, Channels);
    Cast(scale, narrow, RoundMode::CAST_NONE, Channels);
    sync();
    Muls(values, values, step, Channels);
    sync();
    Mul(values, values, scale, Channels);
    sync();
    Cast(narrow, values, RoundMode::CAST_RINT, Channels);
    sync();
    Cast(qkv, narrow, RoundMode::CAST_NONE, 3 * D);
    Cast(local<float>(138 * 1024, D), narrow[3 * D], RoundMode::CAST_NONE, D);
    if (head % group == 0) {
        store(gm<bf>(raw)[offsets[0]], narrow, D);
        store(gm<bf>(raw)[offsets[1]], narrow[D], D);
    }
    store(gm<bf>(raw)[offsets[2]], narrow[2 * D], D);
    sync();
}
__aicore__ inline void loadOneQuantizedBA(const MegaArgs& d, uint64_t acc, float step, int head, float& b, float& a)
{
    const int width = 2 * d.V;
    auto ints = local<int32_t>(4 * 1024, 64);
    auto values = local<float>(5 * 1024, 64), scales = local<float>(6 * 1024, 64);
    auto narrow = local<bf>(7 * 1024, 64);
    load(ints, gm<int32_t>(acc), width);
    load(narrow, gm<bf>(d.sba), width);
    sync();
    Cast(values, ints, RoundMode::CAST_RINT, width);
    Cast(scales, narrow, RoundMode::CAST_NONE, width);
    sync();
    Muls(values, values, step, width);
    sync();
    Mul(values, values, scales, width);
    sync();
    Cast(narrow, values, RoundMode::CAST_RINT, width);
    sync();
    Cast(values, narrow, RoundMode::CAST_NONE, width);
    sync();
    b = values.GetValue(head);
    a = values.GetValue(d.V + head);
}
template <bool HeadOwned = false, class Args>
__aicore__ inline void singleVerify(const Args& d, uint64_t raw, uint64_t ba, uint64_t gated, int head, int workers,
                                    int64_t p = -1, uint64_t acc = 0, uint64_t baAcc = 0, uint64_t stepPtr = 0)
{
    constexpr int D = 128;
    if (head >= d.V) return;
    auto y = local<float>(136 * 1024, D), rec = local<float>(134 * 1024, 2 * D + 1);
    if (p == -1) p = singlePage(d);
    if (p <= 0 || p >= d.M) {
        Duplicate(y, 0.f, D);
        sync();
        bfsave(gated, head * D, y, D);
        return;
    }
    auto prefix = local<float>(128 * 1024, 3 * D), weight = local<float>(130 * 1024, 3 * D);
    auto qkv = local<float>(132 * 1024, 3 * D), aux = local<float>(0, 3 * D);
    int hk = (d.C - d.Z) / 256, qhead = head / (d.V / hk);
    float step = 1.f;
    if constexpr (HeadOwned) {
        step = gm<float>(stepPtr).GetValue(0);
    }
    if (HeadOwned && d.sqkvz) {
        loadOneQuantizedHead(d, acc, step, raw, head, qkv);
    } else {
        for (int part = 0; part < 3; part++) {
            int col = (part == 2 ? 2 * hk + head : part * hk + qhead) * D;
            bfload(qkv[part * D], raw, col, D);
        }
    }
    Mul(qkv, qkv, weight, 3 * D);
    sync();
    Add(qkv, qkv, prefix, 3 * D);
    sync();
    Muls(aux, qkv, -1.f, 3 * D);
    sync();
    Exp(aux, aux, 3 * D);
    sync();
    Adds(aux, aux, 1.f, 3 * D);
    sync();
    Div(qkv, qkv, aux, 3 * D);
    sync();
    auto narrow = local<bf>(156 * 1024, 3 * D);
    Cast(narrow, qkv, RoundMode::CAST_RINT, 3 * D);
    sync();
    Cast(qkv, narrow, RoundMode::CAST_NONE, 3 * D);
    sync();
    auto q = qkv, k = qkv[D], v = qkv[2 * D];
    normalize(q, D, 0.08838834764831844f);
    normalize(k, D, 1.f);
    auto g = local<float>(154 * 1024, 8);
    float decay, beta;
    if (!d.sba) {
        decay = g.GetValue(0);
        beta = g.GetValue(1);
    } else {
        float b, a;
        if constexpr (HeadOwned) {
            loadOneQuantizedBA(d, baAcc, step, head, b, a);
        } else {
            b = bval(ba, head);
            a = bval(ba, d.V + head);
        }
        float logit = a + gm<float>(d.bias).GetValue(head);
        float sp = stableSoftplus(logit);
        decay = unary(-unary(gm<float>(d.logs).GetValue(head), 0) * sp, 0);
        beta = 1.f / (1.f + unary(-b, 0));
    }
    auto state = local<float>(64 * 1024, D * D), pq = local<float>(0, D * 64), pk = local<float>(32 * 1024, D * 64);
    auto sq = local<float>(140 * 1024, D * 8), sk = local<float>(144 * 1024, D * 8);
    auto read = local<float>(137 * 1024, D);
    const BinaryRepeatParams pitch(1, 1, 1, 8, 16, 0);
    Mul(pq, state, q, uint64_t(64), D, pitch);
    Mul(pk, state, k, uint64_t(64), D, pitch);
    sync();
    MulAddDst(pq, state[64], q[64], uint64_t(64), D, pitch);
    MulAddDst(pk, state[64], k[64], uint64_t(64), D, pitch);
    sync();
    BlockReduceSum(sq, pq, D, uint64_t(64), 1, 1, 8);
    BlockReduceSum(sk, pk, D, uint64_t(64), 1, 1, 8);
    sync();
    BlockReduceSum(y, sq, D / 8, uint64_t(64), 1, 1, 8);
    BlockReduceSum(read, sk, D / 8, uint64_t(64), 1, 1, 8);
    sync();
    Muls(read, read, decay, D);
    Muls(y, y, decay, D);
    Mul(aux, k, q, D);
    sync();
    float dot = sum1(aux, D);
    Sub(rec, v, read, D);
    sync();
    Muls(rec, rec, beta, D);
    sync();
    Axpy(y, rec, dot, D);
    Adds(rec[D], k, 0.f, D);
    sync();
    rec.SetValue(2 * D, decay);
    sync();
    store(gm<float>(d.replay)[replayPosition(d, p, head, 0)], rec, 2 * D + 1);
    sync();
    if (HeadOwned && d.sqkvz)
        gateHead<true>(d, y, local<float>(152 * 1024, D), raw, gated, 0, head);
    else
        gateHead(d, y, local<float>(152 * 1024, D), raw, gated, 0, head);
}
