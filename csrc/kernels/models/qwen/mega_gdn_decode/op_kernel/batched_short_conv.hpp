// Loaded inside namespace mega after the existing convolution implementation.
struct ShortConvJob {
    static constexpr int Batch = 4;
    int col;
    int rows;
    int64_t page[Batch];
    int start[Batch];
    int offset[Batch];
    int length[Batch];
};

template <class Args>
__aicore__ inline bool prepareNextShortConvJob(const Args& d, int tiles, int reqBatch, int64_t totalJobs, int workers,
                                               int64_t& cursor, ShortConvJob& out)
{
    constexpr int channels = 128, batch = ShortConvJob::Batch;
    while (cursor < totalJobs) {
        const int64_t job = cursor;
        cursor += workers;
        const int request = int(job / tiles) * reqBatch;
        out.col = int(job % tiles) * channels;
        out.rows = 0;
        for (int i = 0; i < batch; ++i) {
            out.length[i] = 0;
            if (i >= reqBatch || request + i >= d.N) continue;
            const int first = index(d.starts, request + i, d.offset64);
            const int end = index(d.starts, request + i + 1, d.offset64);
            const int64_t state = index(d.ids, request + i, d.page64);
            if (first >= end || state <= 0 || state >= d.M) continue;
            out.page[i] = state;
            out.start[i] = first;
            out.length[i] = end - first;
            out.offset[i] = out.rows;
            out.rows += out.length[i];
        }
        if (out.rows > 0) return true;
    }
    return false;
}

template <class Args>
__aicore__ inline void issueShortConvLoad(const Args& d, uint64_t raw, int slot, const ShortConvJob& j,
                                          uint32_t rowBytes, uint32_t stateGap, uint32_t inputGap, int rawStride,
                                          bool vMte2Pending[2], bool hMte3Mte2Pending[2])
{
    constexpr int channels = 128, batch = ShortConvJob::Batch, span = 8, inputRows = batch * span;
    constexpr int SlotBytes = 56 * 1024;
    const DataCopyPadExtParams<bf> padding{false, 0, 0, 0};
    if (vMte2Pending[slot]) {
        WaitFlag<HardEvent::V_MTE2>(slot);
        vMte2Pending[slot] = false;
    }
    if (hMte3Mte2Pending[slot]) {
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        hMte3Mte2Pending[slot] = false;
    }
    const int base = slot * SlotBytes;
    auto input = local<bf>(base, inputRows * channels);
    auto narrowWeights = local<bf>(base + 50 * 1024, 4 * channels);
    DataCopyPad(narrowWeights, gm<bf>(d.conv)[j.col], DataCopyExtParams{4, rowBytes, stateGap, 0, 0}, padding);
    for (int i = 0; i < batch; ++i) {
        const int n = j.length[i];
        if (!n) continue;
        auto block = input[i * span * channels];
        auto state = gm<bf>(d.history)[historyPage(d, j.page[i]) + j.col];
        DataCopyPad(block, state, DataCopyExtParams{3, rowBytes, stateGap, 0, 0}, padding);
        DataCopyPad(block[3 * channels], gm<bf>(raw)[int64_t(j.start[i]) * rawStride + j.col],
                    DataCopyExtParams{static_cast<uint16_t>(n), rowBytes, inputGap, 0, 0}, padding);
    }
    SetFlag<HardEvent::MTE2_V>(slot);
    SetFlag<HardEvent::MTE2_MTE3>(slot);
}

template <bool Fp32Checkpoint = false, class Args>
__aicore__ inline void convBatchedShort(const Args& d, uint64_t raw, uint64_t filtered, uint64_t packedQK, int id,
                                        int workers)
{
    constexpr int channels = 128, batch = ShortConvJob::Batch, window = 5, historyRows = 3;
    constexpr int span = window + historyRows, inputRows = batch * span, outputRows = batch * window;
    constexpr int SlotBytes = 56 * 1024;
    // Two disjoint 56 KiB ping-pong slots ([0, 56K) and [56K, 112K), well within 192 KiB UB)
    // overlap next-job MTE2 loads, current-job vector conv/SiLU, and previous-job MTE3 stores.
    const int tiles = d.C / channels, rawStride = d.C + d.Z, qkWidth = d.C - d.Z;
    int reqBatch = batch;
    if (d.N >= 2 && int64_t(up(d.N, 2)) * tiles <= 2 * int64_t(workers)) {
        reqBatch = (int64_t(d.N) * tiles <= 4 * int64_t(workers)) ? 1 : 2;
    }
    const int64_t totalJobs = int64_t(up(d.N, reqBatch)) * tiles;
    const uint32_t rowBytes = channels * sizeof(bf);
    const auto stateGap = uint32_t((d.C - channels) * sizeof(bf));
    const auto inputGap = uint32_t((rawStride - channels) * sizeof(bf));
    const uint32_t qkRowBytes = Fp32Checkpoint ? channels * sizeof(float) : rowBytes;
    const uint32_t qkGap = uint32_t(qkWidth - channels) * (qkRowBytes / channels);

    bool vMte2Pending[2] = {false, false};
    bool hMte3Mte2Pending[2] = {false, false};
    bool outMte3VPending[2] = {false, false};

    int64_t cursor = id;
    ShortConvJob jobs[2];
    if (!prepareNextShortConvJob(d, tiles, reqBatch, totalJobs, workers, cursor, jobs[0])) return;
    issueShortConvLoad(d, raw, 0, jobs[0], rowBytes, stateGap, inputGap, rawStride, vMte2Pending, hMte3Mte2Pending);
    int cur = 0;
    for (;;) {
        const int next = cur ^ 1;
        const bool hasNext = prepareNextShortConvJob(d, tiles, reqBatch, totalJobs, workers, cursor, jobs[next]);
        if (hasNext)
            issueShortConvLoad(d, raw, next, jobs[next], rowBytes, stateGap, inputGap, rawStride, vMte2Pending,
                               hMte3Mte2Pending);

        const ShortConvJob& j = jobs[cur];
        const int base = cur * SlotBytes;
        auto input = local<bf>(base, inputRows * channels);
        auto wide = local<float>(base + 8 * 1024, inputRows * channels);
        auto sums = local<float>(base + 24 * 1024, outputRows * channels);
        auto tmp = local<float>(base + 34 * 1024, outputRows * channels);
        auto result = local<bf>(base + 44 * 1024, outputRows * channels);
        auto narrowWeights = local<bf>(base + 50 * 1024, 4 * channels);
        auto weights = local<float>(base + 52 * 1024, 4 * channels);

        WaitFlag<HardEvent::MTE2_MTE3>(cur);
        for (int i = 0; i < batch; ++i) {
            const int n = j.length[i];
            if (!n) continue;
            auto block = input[i * span * channels];
            auto state = gm<bf>(d.history)[historyPage(d, j.page[i]) + j.col];
            DataCopyPad(state, block[channels],
                        DataCopyExtParams{static_cast<uint16_t>(2 + n), rowBytes, 0, stateGap, 0});
        }
        SetFlag<HardEvent::MTE3_MTE2>(cur);
        hMte3Mte2Pending[cur] = true;

        WaitFlag<HardEvent::MTE2_V>(cur);
        for (int i = 0; i < batch; ++i) {
            const int n = j.length[i];
            if (!n) continue;
            Cast(wide[i * span * channels], input[i * span * channels], RoundMode::CAST_NONE,
                 (historyRows + n) * channels);
        }
        Cast(weights, narrowWeights, RoundMode::CAST_NONE, 4 * channels);
        SetFlag<HardEvent::V_MTE2>(cur);
        vMte2Pending[cur] = true;

        if (outMte3VPending[cur]) {
            WaitFlag<HardEvent::MTE3_V>(cur);
            outMte3VPending[cur] = false;
        }
        PipeBarrier<PIPE_V>();
        for (int tap = 0; tap < 4; ++tap) {
            for (int i = 0; i < batch; ++i) {
                const int n = j.length[i];
                if (!n) continue;
                auto out = (tap ? sums : tmp)[j.offset[i] * channels];
                for (int lane = 0; lane < channels; lane += 64)
                    Mul(out[lane], wide[(i * span + tap) * channels + lane], weights[tap * channels + lane],
                        uint64_t(64), uint8_t(n), BinaryRepeatParams(1, 1, 1, channels / 8, channels / 8, 0));
            }
            PipeBarrier<PIPE_V>();
            if (tap) {
                Add(tmp, tmp, sums, j.rows * channels);
                PipeBarrier<PIPE_V>();
            }
        }
        Muls(sums, tmp, -1.f, j.rows * channels);
        PipeBarrier<PIPE_V>();
        Exp(sums, sums, j.rows * channels);
        PipeBarrier<PIPE_V>();
        Adds(sums, sums, 1.f, j.rows * channels);
        PipeBarrier<PIPE_V>();
        Div(tmp, tmp, sums, j.rows * channels);
        PipeBarrier<PIPE_V>();
        Cast(result, tmp, RoundMode::CAST_RINT, j.rows * channels);
        if constexpr (Fp32Checkpoint) {
            if (j.col < qkWidth) {
                PipeBarrier<PIPE_V>();
                Cast(tmp, result, RoundMode::CAST_NONE, j.rows * channels);
            }
        }
        SetFlag<HardEvent::V_MTE3>(cur);
        WaitFlag<HardEvent::V_MTE3>(cur);
        for (int i = 0; i < batch; ++i) {
            const int n = j.length[i];
            if (!n) continue;
            auto block = result[j.offset[i] * channels];
            DataCopyPad(gm<bf>(filtered)[int64_t(j.start[i]) * d.C + j.col], block,
                        DataCopyExtParams{static_cast<uint16_t>(n), rowBytes, 0, stateGap, 0});
            if (j.col < qkWidth) {
                const int64_t dest = int64_t(j.start[i]) * qkWidth + j.col;
                const DataCopyExtParams copy{static_cast<uint16_t>(n), qkRowBytes, 0, qkGap, 0};
                if constexpr (Fp32Checkpoint) {
                    DataCopyPad(gm<float>(packedQK)[dest], tmp[j.offset[i] * channels], copy);
                } else {
                    DataCopyPad(gm<bf>(packedQK)[dest], block, copy);
                }
            }
        }
        SetFlag<HardEvent::MTE3_V>(cur);
        outMte3VPending[cur] = true;

        if (!hasNext) break;
        cur = next;
    }
    for (int s = 0; s < 2; ++s) {
        if (vMte2Pending[s]) WaitFlag<HardEvent::V_MTE2>(s);
        if (hMte3Mte2Pending[s]) WaitFlag<HardEvent::MTE3_MTE2>(s);
        if (outMte3VPending[s]) WaitFlag<HardEvent::MTE3_V>(s);
    }
    sync();
}
