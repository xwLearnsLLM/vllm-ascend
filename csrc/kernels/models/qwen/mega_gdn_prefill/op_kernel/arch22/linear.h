// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "temporal.h"
namespace mega_gdn {
namespace linear {
// Each stream owns a contiguous interval of (value head, chunk) pairs. This
// balances 24 heads across the 40 AIV/AIC lanes of a 20-core A2.
// A head may cross a stream boundary; its true incoming state is checked in Run.
using namespace paired;
__aicore__ inline void Open(GM_ADDR src, GM_ADDR mirror, bool warm, Slice s)
{
    uint32_t count = s.width * d;
    auto live = UbTensor<float>((128 + 32 * s.lane) * kb, count);
    auto bf = UbTensor<bfloat16_t>(64 * kb, count);
    if (warm) {
        DataCopy(live, GlobalView<float>(src)[s.start * d], count);
        WaitPipe<HardEvent::MTE2_V>();
    } else {
        Duplicate(live, 0.0f, count);
        PipeBarrier<PIPE_V>();
    }
    Cast(bf, live, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(mirror)[s.start * d], bf, count);
    CrossCoreSetFlag<2, PIPE_MTE3>(s.Flag(3));
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void Commit(GM_ADDR out, GM_ADDR mirror, GM_ADDR delta, uint32_t n, bool close, Slice s)
{
    uint32_t count = s.width * d;
    auto live = UbTensor<float>((128 + 32 * s.lane) * kb, count), change = UbTensor<float>(32 * kb, count);
    auto bf = UbTensor<bfloat16_t>(64 * kb, count);
    auto ep = UbTensor<float>(4 * kb + s.lane * 128, b);
    WaitPipe<HardEvent::MTE2_S>();
    Muls(live, live, ep.GetValue(n - 1), count);
    PipeBarrier<PIPE_V>();
    CrossCoreWaitFlag(s.Flag(2));
    DataCopy(change, GlobalView<float>(delta)[s.start * d], count);
    WaitPipe<HardEvent::MTE2_V>();

    Add(live, live, change, count);
    PipeBarrier<PIPE_V>();
    if (close) {
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<float>(out)[s.start * d], live, count);
    } else {
        Cast(bf, live, RoundMode::CAST_RINT, count);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(mirror)[s.start * d], bf, count);
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(s.Flag(3));
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void Execute(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const BlockTiling& t,
                               uint32_t rows, uint64_t slot, bool firstWindow, bool warm, bool seedPhase)
{
    const auto& w = t.workspace;
    uint32_t cores = t.cubeCores, slots = cores * 2, core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }
    const uint32_t v = t.valueHeads, k = t.keyHeads, chunks = (rows + b - 1) / b, total = chunks * v;
    // A short seed overlaps chunks assigned to the preceding stream in the
    // real pass. Only the seed's final FP32 state is needed after this phase.
    auto pred = ws + (seedPhase ? w.seedPrediction : w.predictions);
    auto innovation = ws + (seedPhase ? w.seedInnovation : w.innovations);
    uint32_t begin[2], end[2], length = 0;
    for (uint32_t l = 0; l < 2; ++l) {
        uint32_t id = core + l * cores, split = total * id / slots, nxt = total * (id + 1) / slots;
        uint32_t j = split % chunks, look = j < 3 ? j : 3;
        begin[l] = seedPhase ? split - look : split;
        end[l] = seedPhase ? split : nxt;
        uint32_t len = end[l] - begin[l];
        if (len > length) length = len;
    }
    for (uint32_t step = 0; step < length; ++step) {
        for (uint32_t l = 0; l < 2; ++l) {
            uint32_t pos = begin[l] + step;
            if (pos >= end[l]) continue;
            uint32_t id = core + l * cores, h = pos / chunks, j = pos % chunks, n = rows - j * b < b ? rows - j * b : b;
            Slice s{h, 0, d, l, id};
            if ASCEND_IS_AIC {
                Predict(qkv, ws + w.splitMirror, pred, j, n, k, v, s, seedPhase ? id : 0xffffffffU);
            } else {
                s.start = sub * (d / 2);
                s.width = d / 2;
                if (!step || !j) {
                    bool fromBase = !j;
                    auto src = firstWindow ? cache + 4UL * (slot * t.ssmSlotStride + h * d * d)
                                           : ws + w.state + 4UL * h * d * d;
                    if (!fromBase) src = ws + w.splitSeed + 4UL * id * d * d;
                    Open(src, ws + w.splitMirror + 2UL * id * d * d, fromBase ? (!firstWindow || warm) : !seedPhase, s);
                }
                Solve(qkv, ws + w.decays, beta, pred, innovation, j, n, k, v, s, seedPhase ? id : 0xffffffffU);
            }
        }
        for (uint32_t l = 0; l < 2; ++l) {
            uint32_t pos = begin[l] + step;
            if (pos >= end[l]) continue;
            uint32_t id = core + l * cores, h = pos / chunks, j = pos % chunks, n = rows - j * b < b ? rows - j * b : b;
            Slice s{h, 0, d, l, id};
            bool close = pos + 1 == end[l] || j + 1 == chunks;
            if ASCEND_IS_AIC {
                UpdateProducts(innovation, ws + w.coefficients, ws + w.weighted, ws + w.localOutput, ws + w.splitDelta,
                               j, n, v, s, seedPhase ? id : 0xffffffffU);
                if (close) CrossCoreWaitFlag(s.Flag(3));
            } else {
                s.start = sub * (d / 2);
                s.width = d / 2;
                auto out = seedPhase ? ws + w.splitSeed + 4UL * id * d * d
                                     : (j + 1 == chunks ? ws + w.linearFinal + 4UL * h * d * d
                                                        : ws + w.splitRight + 4UL * (id + 1) * d * d);
                Commit(out, ws + w.splitMirror + 2UL * id * d * d, ws + w.splitDelta + 4UL * id * d * d, n, close, s);
            }
        }
    }
}
__aicore__ inline void Run(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const BlockTiling& t, uint32_t rows,
                           uint64_t slot, bool firstWindow, bool warm, bool endRequest)
{
    const auto& w = t.workspace;
    uint32_t v = t.valueHeads, cores = t.cubeCores, slots = 2 * cores, chunks = (rows + b - 1) / b;
    uint32_t total = v * chunks, core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
    }
    // Prime from up to three preceding chunks, then compute each interval.
    Execute(qkv, ws, cache, beta, t, rows, slot, firstWindow, warm, true);
    temporal::Barrier();
    Execute(qkv, ws, cache, beta, t, rows, slot, firstWindow, warm, false);
    temporal::Barrier();
    if ASCEND_IS_AIV {
        uint32_t id = GetBlockIdx();
        if ((total * id / slots) % chunks)
            temporal::VerifyState(ws + w.splitRight, ws + w.splitSeed, ws + w.splitFlags, id);
    }
    temporal::Barrier();
    for (uint32_t h = core; h < v; h += cores) {
        for (uint32_t id = 1; id < slots; ++id) {
            uint32_t begin = total * id / slots;
            if (begin / chunks != h || !(begin % chunks)) continue;
            auto flag = GlobalView<int32_t>(ws + w.splitFlags)[id * 128];
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flag);
            PipeBarrier<PIPE_ALL>();
            if (flag.GetValue(0)) {
                // Copy the verified incoming state into the head-major fallback workspace.
                if ASCEND_IS_AIV {
                    uint32_t sub = GetSubBlockIdx(), size = d * d / 2;
                    auto tmp = UbTensor<float>(0, size);
                    DataCopy(tmp, GlobalView<float>(ws + w.splitRight)[id * d * d + sub * size], size);
                    WaitPipe<HardEvent::MTE2_MTE3>();
                    DataCopy(GlobalView<float>(ws + w.linearRepair)[h * d * d + sub * size], tmp, size);
                    PipeBarrier<PIPE_ALL>();
                }
                temporal::RunSpan(qkv, ws, cache, beta, t, rows, slot, h, begin % chunks, chunks, false, true,
                                  ws + w.linearRepair, ws + w.linearFinal, ws + w.cubeState, ws + w.deltaState);
                break;
            }
        }
    }
    temporal::Barrier();
    if ASCEND_IS_AIV {
        uint32_t plane = v * d * d;
        auto tmp = UbTensor<float>(0, 4096);
        auto dest = GlobalView<float>(endRequest ? cache + 4UL * slot * t.ssmSlotStride : ws + w.state);
        for (uint32_t i = GetBlockIdx() * 4096; i < plane; i += slots * 4096) {
            DataCopy(tmp, GlobalView<float>(ws + w.linearFinal)[i], 4096);
            WaitPipe<HardEvent::MTE2_MTE3>();
            DataCopy(dest[i], tmp, 4096);
            WaitPipe<HardEvent::MTE3_MTE2>();
        }
    }
}
}  // namespace linear
}  // namespace mega_gdn
