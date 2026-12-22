// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "pair_recurrence.h"

namespace mega_gdn {
namespace temporal {
__aicore__ inline void Barrier()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

template <class Tiling>
__aicore__ inline void RunSpan(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const Tiling& t, uint32_t rows,
                               uint64_t slot, uint32_t h, uint32_t firstChunk, uint32_t endChunk, bool firstWindow,
                               bool warm, GM_ADDR incoming, GM_ADDR outgoing, GM_ADDR mirror, GM_ADDR delta)
{
    using namespace paired;
    const uint32_t v = t.valueHeads, k = t.keyHeads;
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        sub = GetSubBlockIdx();
    }
    Slice slice{h, 0, d, 0};
    const auto& w = t.workspace;
    if ASCEND_IS_AIV {
        slice = {h, sub * (d / 2), d / 2, 0};
        OpenState(incoming, mirror, cache, slot, t.ssmSlotStride, firstWindow, warm, slice);
    }
    for (uint32_t j = firstChunk; j < endChunk; ++j) {
        uint32_t valid = rows - j * b < b ? rows - j * b : b;
        if ASCEND_IS_AIC {
            Predict(qkv, mirror, ws + w.predictions, j, valid, k, v, slice);
            UpdateProducts(ws + w.innovations, ws + w.coefficients, ws + w.weighted, ws + w.localOutput, delta, j,
                           valid, v, slice);
        } else {
            Solve(qkv, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, valid, k, v, slice);
            Commit(outgoing, mirror, cache, delta, j, valid, endChunk * b, t.ssmSlotStride, slot, false, slice);
        }
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag(3);
    }
}

// Compare FP32 bit patterns, including signed zero. int32 modular subtraction
// is zero exactly when the two elements have identical bit patterns.
__aicore__ inline void VerifyState(GM_ADDR actual, GM_ADDR seed, GM_ADDR flags, uint32_t head)
{
    constexpr uint32_t d = kHeadDim, hsize = d * d, block = 4096;
    auto lhs = UbTensor<int32_t>(0, block), rhs = UbTensor<int32_t>(16 * 1024, block);
    auto vals = UbTensor<float>(32 * 1024, block), partial = UbTensor<float>(48 * 1024, 64);
    auto max = UbTensor<float>(49 * 1024, 8);
    bool different = false;
    for (uint32_t i = 0; i < hsize; i += block) {
        DataCopy(lhs, GlobalView<int32_t>(actual)[head * hsize + i], block);
        DataCopy(rhs, GlobalView<int32_t>(seed)[head * hsize + i], block);
        WaitPipe<HardEvent::MTE2_V>();
        Sub(lhs, lhs, rhs, block);
        PipeBarrier<PIPE_V>();
        Cast(vals, lhs, RoundMode::CAST_RINT, block);
        PipeBarrier<PIPE_V>();
        Abs(vals, vals, block);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(partial, vals, 64, 64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(max, partial, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WaitPipe<HardEvent::V_S>();
        different |= max.GetValue(0) != 0.0f;
    }
    lhs.SetValue(0, different);
    WaitPipe<HardEvent::S_MTE3>();
    DataCopy(GlobalView<int32_t>(flags)[head * 128], lhs, 8);
}

// Each nonzero modular difference remains nonzero after int32-to-float conversion.
__aicore__ inline void VerifyBand(GM_ADDR actual, GM_ADDR seed, GM_ADDR flags, uint32_t head)
{
    constexpr uint32_t count = 16384, half = 8192;
    auto lhs = UbTensor<int32_t>(0, count), rhs = UbTensor<int32_t>(65536, count);
    auto temp = rhs.ReinterpretCast<float>();
    auto partial = UbTensor<float>(131072, 256), peak = UbTensor<float>(132096, 32);
    DataCopy(lhs, GlobalView<int32_t>(actual)[head * count], count);
    DataCopy(rhs, GlobalView<int32_t>(seed)[head * count], count);
    WaitPipe<HardEvent::MTE2_V>();
    Sub(lhs, lhs, rhs, count);
    PipeBarrier<PIPE_V>();
    Cast(temp, lhs, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Abs(temp, temp, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t h = 0; h < 2; ++h)
        WholeReduceMax(partial[128 * h], temp[h * half], 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak, partial, 64, 4, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak[8], peak, 4, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WaitPipe<HardEvent::V_S>();
    lhs.SetValue(0, peak.GetValue(8) != 0);
    WaitPipe<HardEvent::S_MTE3>();
    DataCopy(GlobalView<int32_t>(flags)[head * 128], lhs, 8);
}
// Verify the provisional entry states before committing the final cache.
constexpr uint32_t maxPartitions = 8;
__aicore__ inline uint32_t Partitions(uint32_t cubeCores, uint32_t chunks)
{
    const uint32_t byCores = cubeCores / 4 < maxPartitions ? cubeCores / 4 : maxPartitions;
    const uint32_t byChunks = chunks / 2;
    const uint32_t p = byCores < byChunks ? byCores : byChunks;
    return p ? p : 1U;
}
template <class Tiling>
__aicore__ inline void Wave(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const Tiling& t, uint32_t rows,
                            uint64_t slot, bool firstWindow, bool warm, bool prime, uint32_t parts)
{
    using namespace paired;
    const auto& w = t.workspace;
    uint32_t core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }
    uint32_t v = t.valueHeads, k = t.keyHeads, cores = t.cubeCores, chunks = (rows + b - 1) / b;
    const uint32_t lookback = t.requests == 1 && t.quantMask == 0 && t.tokens >= 8192 ? 2 : 3;
    auto pred = ws + (prime ? w.seedPrediction : w.predictions);
    auto innovation = ws + (prime ? w.seedInnovation : w.innovations);
    // Keep (partition, head, value stripe) on the same AIV in both waves.
    // The first partition has no seed work and publishes no seed-ready flag.
    for (uint32_t pair = core; pair < parts * v; pair += 2 * cores) {
        uint32_t lanes = pair + cores < parts * v ? 2 : 1;
        uint32_t begin[2], end[2], part[2], largest = 0;
        Slice slices[2];
        for (uint32_t l = 0; l < lanes; ++l) {
            uint32_t task = pair + l * cores, p = task / v, h = task % v, split = p * chunks / parts;
            const uint32_t lb = split < lookback ? split : lookback;
            part[l] = p;
            begin[l] = prime ? (p ? split - lb : 0) : split;
            end[l] = prime ? split : (p + 1) * chunks / parts;
            if (end[l] - begin[l] > largest) largest = end[l] - begin[l];
            slices[l] = {h, 0, d, l};
            if ASCEND_IS_AIV {
                slices[l] = {h, sub * (d / 2), d / 2, l};
                if (prime && !p) continue;
                auto src = p ? ws + w.splitSeed + 4 * p * v * d * d : ws + w.state;
                OpenState(src, ws + w.splitMirror + 2 * p * v * d * d, cache, slot, t.ssmSlotStride,
                          prime || (!p && firstWindow), prime ? false : warm, slices[l]);
            }
        }
        for (uint32_t off = 0; off < largest; ++off) {
            for (uint32_t l = 0; l < lanes; ++l) {
                uint32_t j = begin[l] + off;
                if (j >= end[l]) continue;
                uint32_t n = rows - j * b < b ? rows - j * b : b;
                if ASCEND_IS_AIC
                    Predict(qkv, ws + w.splitMirror + 2 * part[l] * v * d * d, pred, j, n, k, v, slices[l],
                            prime ? pair + l * cores : 0xffffffffU);
                else
                    Solve(qkv, ws + w.decays, beta, pred, innovation, j, n, k, v, slices[l],
                          prime ? pair + l * cores : 0xffffffffU);
            }
            for (uint32_t l = 0; l < lanes; ++l) {
                uint32_t j = begin[l] + off;
                if (j >= end[l]) continue;
                uint32_t n = rows - j * b < b ? rows - j * b : b, p = part[l], stateOff = p * v * d * d;
                auto delta = ws + w.splitDelta + 4 * stateOff;
                if ASCEND_IS_AIC
                    UpdateProducts(innovation, ws + w.coefficients, ws + w.weighted, ws + w.localOutput, delta, j, n, v,
                                   slices[l], prime ? pair + l * cores : 0xffffffffU);
                else
                    Commit(ws + (prime ? w.splitSeed : w.splitRight) + 4 * stateOff, ws + w.splitMirror + 2 * stateOff,
                           cache, delta, j, n, end[l] * b, t.ssmSlotStride, slot, false, slices[l]);
            }
        }
        if ASCEND_IS_AIC
            for (uint32_t l = 0; l < lanes; ++l)
                if (end[l] != begin[l]) CrossCoreWaitFlag(4 * l + 3);
    }
}

// Each of the five time partitions owns four Cube cores. A core keeps two
// neighboring value heads on the same K/Q panel for the whole partition.
template <class Tiling>
__aicore__ inline void RunHeadPair(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const Tiling& t, uint32_t rows,
                                   uint64_t slot, bool firstWindow, bool warm, uint32_t parts)
{
    using namespace paired;
    constexpr uint32_t v = 8, k = 2, plane = v * d * d;
    uint32_t core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        sub = GetSubBlockIdx();
        core /= GetSubBlockNum();
    }
    const uint32_t partition = core / (v / 2), head = 2 * (core % (v / 2)), chunks = (rows + b - 1) / b;
    const uint32_t begin = partition * chunks / parts, end = (partition + 1) * chunks / parts;
    const auto& w = t.workspace;
    auto incoming = partition ? ws + w.splitSeed + 4UL * partition * plane : ws + w.state;
    auto outgoing = ws + w.splitRight + 4UL * partition * plane;
    auto mirror = ws + w.splitMirror + 2UL * partition * plane;
    auto delta = ws + w.splitDelta + 4UL * partition * plane;
    auto left = Slice{head, sub * (d / 2), d / 2, 0}, right = Slice{head + 1, sub * (d / 2), d / 2, 1};
    Workspace pairWorkspace = w;
    pairWorkspace.deltaState = w.splitDelta + 4UL * partition * plane;
    const bool useNz = (end * b <= rows);
    if ASCEND_IS_AIV {
        OpenState(incoming, mirror, cache, slot, t.ssmSlotStride, partition || firstWindow, partition ? false : warm,
                  left, !partition && useNz);
        OpenState(incoming, mirror, cache, slot, t.ssmSlotStride, partition || firstWindow, partition ? false : warm,
                  right, !partition && useNz);
    }
    if (partition) {
        // Build both provisional states on their final owners. Preserve their FP32 UB lanes
        // and BF16 mirrors across the transition into the main recurrence.
        auto pred = ws + w.seedPrediction, innovation = ws + w.seedInnovation;
        const uint32_t look = begin < 3 ? begin : 3;
        for (uint32_t j = begin - look; j < begin; ++j) {
            for (uint32_t l = 0; l < 2; ++l) {
                auto vSlice = l ? right : left;
                uint32_t seedSlot = partition * v + head + l;
                if ASCEND_IS_AIC
                    Predict(qkv, mirror, pred, j, b, k, v, Slice{head + l, 0, d, l}, seedSlot);
                else
                    Solve(qkv, ws + w.decays, beta, pred, innovation, j, b, k, v, vSlice, seedSlot);
            }
            for (uint32_t l = 0; l < 2; ++l) {
                auto vSlice = l ? right : left;
                uint32_t seedSlot = partition * v + head + l;
                if ASCEND_IS_AIC
                    UpdateProducts(innovation, ws + w.coefficients, ws + w.weighted, ws + w.localOutput, delta, j, b, v,
                                   Slice{head + l, 0, d, l}, seedSlot);
                else {
                    Commit(incoming, mirror, cache, delta, j, b, (begin + 1) * b, t.ssmSlotStride, slot, false, vSlice);
                    if (j + 1 == begin) {
                        const uint32_t off = ((head + l) * d + sub * (d / 2)) * d;
                        DataCopy(GlobalView<float>(incoming)[off], UbTensor<float>((128 + 32 * l) * kb, d * d / 2),
                                 d * d / 2);
                        WaitPipe<HardEvent::MTE3_V>();
                    }
                }
            }
        }
        if (useNz) {
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag(3);
                CrossCoreWaitFlag(7);
            } else {
                OpenState(incoming, mirror, cache, slot, t.ssmSlotStride, false, true, left, true);
                OpenState(incoming, mirror, cache, slot, t.ssmSlotStride, false, true, right, true);
            }
        }
    }
    for (uint32_t j = begin; j < end; ++j) {
        const uint32_t valid = rows - j * b < b ? rows - j * b : b;
        if ASCEND_IS_AIC {
            if (valid < b) {
                for (uint32_t l = 0; l < 2; ++l)
                    Predict(qkv, mirror, ws + w.predictions, j, valid, k, v, Slice{head + l, 0, d, l});
                for (uint32_t l = 0; l < 2; ++l)
                    UpdateProducts(ws + w.innovations, ws + w.coefficients, ws + w.weighted, ws + w.localOutput, delta,
                                   j, valid, v, Slice{head + l, 0, d, l});
            } else {
                PredictSiblings(qkv, mirror + 2UL * head * d * d, ws + w.predictions, j, head, k, v, useNz);
                UpdateSiblings(ws, pairWorkspace, j, head, v, useNz);
            }
        } else {
            Solve(qkv, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, valid, k, v, left);
            Solve(qkv, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, valid, k, v, right);
            Commit(outgoing, mirror, cache, delta, j, valid, end * b, t.ssmSlotStride, slot, false, left, useNz);
            Commit(outgoing, mirror, cache, delta, j, valid, end * b, t.ssmSlotStride, slot, false, right, useNz);
        }
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag(3);
        CrossCoreWaitFlag(7);
    }
}

template <class Tiling>
__aicore__ inline void Split(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const Tiling& t, uint32_t rows,
                             uint64_t slot, bool firstWindow, bool warm, bool endRequest, uint32_t parts = 0)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim;
    const auto& w = t.workspace;
    uint32_t v = t.valueHeads, core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
    }
    uint32_t chunks = (rows + b - 1) / b, plane = v * d * d;
    if (!parts) parts = Partitions(t.cubeCores, chunks);
    auto seed = ws + w.splitSeed, ends = ws + w.splitRight, flags = ws + w.splitFlags;
    const bool pairs = t.cubeCores >= 4 && v == 8 && chunks >= 8;
    if (pairs) {
        if (core < parts * (v / 2)) RunHeadPair(qkv, ws, cache, beta, t, rows, slot, firstWindow, warm, parts);
    } else {
        Wave(qkv, ws, cache, beta, t, rows, slot, firstWindow, warm, true, parts);
        Barrier();
        Wave(qkv, ws, cache, beta, t, rows, slot, firstWindow, warm, false, parts);
    }
    Barrier();
    if ASCEND_IS_AIV {
        for (uint32_t id = v + GetBlockIdx(); id < parts * v; id += 2 * t.cubeCores) {
            uint32_t p = id / v;
            VerifyBand(ends + 4 * (p - 1) * plane, seed + 4 * p * plane, flags + p * v * 512, id % v);
        }
    }
    Barrier();
    for (uint32_t h = core; h < v; h += t.cubeCores) {
        uint32_t earliest = parts;
        for (uint32_t p = 1; p < parts; ++p) {
            auto flag = GlobalView<int32_t>(flags)[(p * v + h) * 128];
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flag);
            PipeBarrier<PIPE_ALL>();
            if (flag.GetValue(0)) {
                earliest = p;
                break;
            }
        }
        if (earliest < parts)
            RunSpan(qkv, ws, cache, beta, t, rows, slot, h, earliest * chunks / parts, chunks, false, true,
                    ends + 4 * (earliest - 1) * plane, ends + 4 * (parts - 1) * plane, ws + w.cubeState,
                    ws + w.deltaState);
    }
    Barrier();
    if ASCEND_IS_AIV {
        uint32_t worker = GetBlockIdx(), workers = t.cubeCores * 2;
        auto dest = GlobalView<float>(endRequest ? cache + 4UL * slot * t.ssmSlotStride : ws + w.state);
        auto tmp = UbTensor<float>(0, 4096);
        for (uint32_t i = worker * 4096; i < plane; i += workers * 4096) {
            DataCopy(tmp, GlobalView<float>(ends)[(parts - 1) * plane + i], 4096);
            WaitPipe<HardEvent::MTE2_MTE3>();
            DataCopy(dest[i], tmp, 4096);
            WaitPipe<HardEvent::MTE3_MTE2>();
        }
    }
}
}  // namespace temporal
}  // namespace mega_gdn
