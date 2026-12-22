// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "linear.h"
#include "chunk_coefficients.h"
#include "finish_chunk.h"
#include "narrowba.h"
#include "paneldeq.h"

namespace mega_gdn {
using Address = GM_ADDR;
struct BlockArgs {
    Address x, qkvzWeight, qkvzScale, baWeight, baScale;
    Address convWeight, aLog, dtBias, gatedNorm, oWeight, oScale, convCache, ssmCache;
    Address indices, initial, starts, attention;
};

template <bool overlap = false>
__aicore__ inline void StoreZ(GM_ADDR raw, GM_ADDR token, GM_ADDR scale, GM_ADDR z, uint32_t rows, const BlockTiling& t,
                              uint32_t worker, uint32_t workers)
{
    uint32_t width = t.valueHeads * kHeadDim, groups = t.interleaved ? t.keyHeads : 1;
    uint32_t skip = (2 * t.keyHeads * kHeadDim + width) / groups;
    if ((t.quantMask & 1) && (width / groups) % 256 == 0)
        PanelDequant<overlap>(raw, token, scale, z, rows, width, groups, skip, worker, workers,
                              ProjectionPanelWidth(t));
    else
        CopyProjectionRows(raw, token, scale, z, rows, width, groups, skip, (t.quantMask & 1) != 0, worker, workers);
}
// Balance the first and last windows without introducing a window beyond
// ceil(rows/cap). When cubeCores is provided, align the final window to an exact
// multiple of cubeCores * 128 bands (keeping first 128-row-aligned and >= 2560)
// so the band-pipelined final Gate+O finishes with zero idle-core tail waves.
__aicore__ inline uint32_t FirstBfWindow(uint32_t rows, uint32_t cap, uint32_t cubeCores = 0)
{
    if (cubeCores && rows > cap) {
        const uint32_t nWin = (rows + cap - 1) / cap;
        const uint32_t twoWin = rows - (nWin - 2) * cap;
        const uint32_t step = cubeCores * 128U;
        for (uint32_t targetLast = (cap / step) * step; targetLast >= 2560U; targetLast -= step) {
            if (twoWin <= targetLast) continue;
            const uint32_t first = ((twoWin - targetLast + 127U) / 128U) * 128U;
            const uint32_t last = twoWin - first;
            if (first >= 2560U && first <= cap && last >= 2560U && last <= cap) return first;
        }
    }
    const uint32_t tail = rows % cap;
    const uint32_t first = ((cap + tail) / 256) * 128;
    return tail == 0 || first < tail ? cap : first;
}
__aicore__ inline void WindowBarrier()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

}  // namespace mega_gdn
#include "request_batch.h"
#include "spatial_batch.h"
#include "bf_model.h"
namespace mega_gdn {
__aicore__ inline bool UsesPairWindows(const BlockTiling& t)
{
    return t.requests == 2 && t.valueHeads == 24 && (t.quantMask == 0 || t.quantMask == 7) && t.cubeCores <= 32;
}

__aicore__ inline uint32_t WindowLength(uint32_t remaining, bool first, uint32_t cap, const BlockTiling& t,
                                        uint32_t request)
{
    if (remaining <= cap) return remaining;
    if (UsesPairWindows(t)) {
        // Spread chunks across the remaining windows so a spill never becomes a one-row pipeline.
        const uint32_t chunks = (remaining + kChunkRows - 1) / kChunkRows;
        const uint32_t windows = (remaining + cap - 1) / cap;
        if (t.quantMask == 0 && request == 1 && windows == 2) {
            // O drains the final request. Keep the penultimate projection full when possible,
            // but leave at least two BF16 GEMM M tiles for its final window.
            constexpr uint32_t tileRows = 128;
            const uint32_t fullRows = (remaining - 2 * tileRows) / tileRows * tileRows;
            return fullRows < cap ? fullRows : cap;
        }
        return ((chunks + windows - 1) / windows) * kChunkRows;
    }
    if (first && t.valueHeads == 8 && t.keyHeads == 2 && t.quantMask == 0 && t.tokens >= 8192)
        return FirstBfWindow(remaining, cap, t.cubeCores);
    return cap;
}
__aicore__ inline void RunGeneric(const BlockArgs& args, Address ws, const BlockTiling& t)
{
    uint32_t worker = GetBlockIdx(), workers = t.cubeCores;
    if ASCEND_IS_AIV {
        workers *= 2;
    }
    const uint32_t k = t.keyHeads, v = t.valueHeads, z = v * kHeadDim, c = 2 * k * kHeadDim + z;
    const auto& w = t.workspace;
    const uint32_t windowRows = static_cast<uint32_t>(w.rows);
    Address normalAct = ws + w.activations;
    Address qp = ws + w.projections, bp = qp + 4 * windowRows * (c + z);
    Address g = ws + w.gates, beta = g + 4 * windowRows * v;
    auto slots = GlobalView<int32_t>(args.indices), starts = GlobalView<int32_t>(args.starts);
    auto initial = GlobalView<uint8_t>(args.initial);
    uint32_t haloIndex = 0, prequantized = 0;
    bool primed = false, packed = false;
    // The second request reuses the packed QKVZ weight. For short pairs the 40 MiB reorder costs more
    // than the remaining projections save; the measured crossover on A2 is about 2048 total rows.
    const uint32_t packMinTokens = t.requests == 1 ? 2816U : (UsesPairWindows(t) ? 2048U : 1024U);
    const bool packQ = (v == 24 || v == 8) && (t.quantMask & 1) && t.tokens >= (v == 8 ? 2048U : packMinTokens);
    const bool packBfQ = v == 8 && k == 2 && !(t.quantMask & 1) && t.tokens >= 2048;
    const bool packO = v == 8 && k == 2 && w.packedO != 0;
    bool bfWeightReady = false, oPacked = false;
    if ((v == 24 || v == 8) && (t.quantMask & 2)) {
        if ASCEND_IS_AIV
            PackBA(args.baWeight, ws + w.baPacked, t.hidden, 2 * v, GetBlockIdx(), t.cubeCores * 2);
        WindowBarrier();
    }
    for (uint32_t n = 0; n < t.requests; ++n) {
        const uint32_t begin = static_cast<uint32_t>(starts.GetValue(n)),
                       end = static_cast<uint32_t>(starts.GetValue(n + 1));
        if (begin >= end) continue;
        const uint64_t slot = static_cast<uint64_t>(slots.GetValue(n));
        const bool warm = initial.GetValue(n) != 0;
        for (uint32_t base = begin; base < end;) {
            const uint32_t rows = WindowLength(end - base, base == begin, windowRows, t, n);
            const bool route = v == 8 && k == 2 && !(t.quantMask & 1);
            const bool dual = v == 32 && t.interleaved && t.quantMask == 1 && t.cubeCores > 16 && t.tokens >= 1536;
            const bool retainInput = dual && t.tokens >= 8192 && t.requests == 1;
            auto other = ws + w.sideConv;
            auto qkv = dual && haloIndex ? other : normalAct;
            auto nextQkv = dual ? (haloIndex ? normalAct : other) : normalAct;
            auto z0 = normalAct + 2UL * windowRows * c, z1 = qp + 2UL * windowRows * (c + z);
            auto gateZ = dual ? qkv + 2UL * windowRows * c : (route && haloIndex ? z1 : z0);
            auto nextZ = dual ? nextQkv + 2UL * windowRows * c : (route && !haloIndex ? z1 : z0);
            uint32_t zGroups = t.interleaved ? k : 1;
            auto xs = ws + w.xs + 4 * windowRows * haloIndex;
            auto nextXs = ws + w.xs + 4 * windowRows * (1 - haloIndex);
            Address input = args.x + static_cast<uint64_t>(base) * t.hidden * 2;
            const uint32_t stripeRows = (t.quantMask & 1) ? 512 : (route ? 2048 : windowRows);
            uint32_t lastStripe = 0;
            if (!primed) {
                uint32_t firstCount = rows < stripeRows ? rows : stripeRows;
                if ASCEND_IS_AIV {
                    if (t.quantMask & 3) QuantizeInput(input, ws + w.xq, xs, firstCount, t.hidden, worker, workers);
                }
                WindowBarrier();
                for (uint32_t first = 0; first < rows; first += stripeRows) {
                    uint32_t count = rows - first < stripeRows ? rows - first : stripeRows;
                    auto projStride = (t.quantMask & 1) ? 4UL : 2UL;
                    if ASCEND_IS_AIC {
                        if (packBfQ && bfWeightReady)
                            BfQkvZ<Catlass::layout::nZ, true>(input + 2UL * first * t.hidden, ws + w.packQW,
                                                              qp + 2UL * first * (c + z), gateZ + 2UL * first * z,
                                                              count, t.hidden, c + z, z, zGroups);
                        else if (route)
                            BfQkvZ(input + 2UL * first * t.hidden, args.qkvzWeight, qp + 2UL * first * (c + z),
                                   gateZ + 2UL * first * z, count, t.hidden, c + z, z, zGroups);
                        else
                            StreamProjection(input + 2UL * first * t.hidden, ws + w.xq + first * t.hidden,
                                             args.qkvzWeight, ws + w.packQW, qp + projStride * first * (c + z), count,
                                             t.hidden, c + z, t.quantMask & 1, packed, ProjectionPanelWidth(t),
                                             retainInput);
                        NarrowBA(input + 2UL * first * t.hidden, ws + w.xq + first * t.hidden, args.baWeight,
                                 ws + w.baPacked, bp + 8UL * first * v, count, t.hidden, 2 * v, t.quantMask & 2);
                    } else {
                        if (packBfQ && !bfWeightReady)
                            PackStrips<bfloat16_t>(args.qkvzWeight, ws + w.packQW, c + z, t.hidden, worker, workers);
                        if (packQ && !packed)
                            PackWeight(args.qkvzWeight, ws + w.packQW, t.hidden, c + z, true, worker, workers);
                        if (packO && !oPacked) {
                            if (t.quantMask & 4)
                                PackWeight(args.oWeight, ws + w.packedO, z, t.hidden, true, worker, workers);
                            else
                                PackStrips<bfloat16_t>(args.oWeight, ws + w.packedO, t.hidden, z, worker, workers);
                        }
                        if (first + count < rows && (t.quantMask & 3)) {
                            uint32_t nx = first + count, nr = rows - nx < stripeRows ? rows - nx : stripeRows;
                            QuantizeInput(input + 2UL * nx * t.hidden, ws + w.xq + nx * t.hidden, xs + 4 * nx, nr,
                                          t.hidden, worker, workers);
                        }
                        if (first) {
                            uint32_t prev = first - stripeRows, part = prev / stripeRows;
                            auto prior = prev ? ws + w.halo + (2 + ((part - 1) % 2)) * 6 * c
                                              : args.convCache + 2UL * slot * t.convSlotStride;
                            auto after = ws + w.halo + (2 + (part % 2)) * 6 * c;
                            PrepareConv(qp + projStride * prev * (c + z), xs + 4 * prev, args.qkvzScale,
                                        args.convWeight, args.convCache, prior, after, qkv + 2UL * prev * c, t, slot,
                                        stripeRows, false, prev ? true : warm, worker, workers);
                            if (!route)
                                StoreZ(qp + projStride * prev * (c + z), xs + 4 * prev, args.qkvzScale,
                                       gateZ + 2UL * prev * z, stripeRows, t, worker, workers);
                        }
                    }
                    lastStripe = first;
                    WindowBarrier();
                    packed = packQ;
                    bfWeightReady = packBfQ;
                    oPacked = packO;
                }
            }
            if (!primed) {
                if ASCEND_IS_AIV {
                    uint32_t part = lastStripe / stripeRows;
                    auto prior = part ? ws + w.halo + (2 + ((part - 1) % 2)) * 6 * c
                                      : args.convCache + 2UL * slot * t.convSlotStride;
                    auto projStride = (t.quantMask & 1) ? 4UL : 2UL;
                    PrepareConv(qp + projStride * lastStripe * (c + z), xs + 4 * lastStripe, args.qkvzScale,
                                args.convWeight, args.convCache, prior, ws + w.halo + (1 - haloIndex) * 6 * c,
                                qkv + 2UL * lastStripe * c, t, slot, rows - lastStripe, base + rows == end,
                                part ? true : warm, worker, workers);
                    if (!route)
                        StoreZ(qp + projStride * lastStripe * (c + z), xs + 4 * lastStripe, args.qkvzScale,
                               gateZ + 2UL * lastStripe * z, rows - lastStripe, t, worker, workers);
                }
                WindowBarrier();
            }
            uint32_t remaining = end - base - rows, nextIndex = n, nextBegin = base + rows, nextEnd = end;
            bool nextRequest = !remaining;
            if (nextRequest) {
                ++nextIndex;
                while (nextIndex < t.requests) {
                    nextBegin = starts.GetValue(nextIndex);
                    nextEnd = starts.GetValue(nextIndex + 1);
                    if (nextEnd > nextBegin) break;
                    ++nextIndex;
                }
                remaining = nextIndex < t.requests ? nextEnd - nextBegin : 0;
            }
            const uint32_t nextRows = WindowLength(remaining, nextRequest, windowRows, t, nextIndex);
            auto nextInput = args.x + 2UL * nextBegin * t.hidden;
            const bool quantizeAhead = w.futureX != 0 && dual;
            auto nextQuantized = ws + ((quantizeAhead && haloIndex) ? w.futureX : w.xq);
            // Publish a short quantized prefix so Cube can project it while Vector prepares gates.
            const uint32_t units = v == 24 && packed ? nextRows / 1024 : 0;
            const uint32_t earlyRows = (units / 2) * 256;
            const uint32_t midRows = units * 256;
            if ASCEND_IS_AIV {
                if (earlyRows) QuantizeInput(nextInput, nextQuantized, nextXs, earlyRows, t.hidden, worker, workers);
            }
            if ASCEND_IS_AIC {
                ChunkGrams(qkv, ws + w.gram, rows, k, v, worker, workers);
            }
            if (earlyRows) {
                WindowBarrier();
                if ASCEND_IS_AIC {
                    StreamProjection(nextInput, nextQuantized, args.qkvzWeight, ws + w.packQW, qp, earlyRows, t.hidden,
                                     c + z, true, true, ProjectionPanelWidth(t), retainInput);
                }
            }
            if ASCEND_IS_AIV {
                PrepareGates(bp, xs, args.baScale, args.aLog, args.dtBias, g, beta, t, rows, worker, workers);
                const uint32_t consumed = prequantized > earlyRows ? prequantized : earlyRows;
                if (nextRows > consumed && (t.quantMask & 3))
                    QuantizeInput(nextInput + 2UL * consumed * t.hidden, nextQuantized + consumed * t.hidden,
                                  nextXs + 4 * consumed, nextRows - consumed, t.hidden, worker, workers);
            }
            WindowBarrier();
            uint32_t frontRows =
                v == 24 && packed ? earlyRows + midRows : (v == 32 && (t.quantMask & 1) ? nextRows / 512 * 128 : 0);
            const uint32_t bfFront = packBfQ ? nextRows / 1024 * 128 : 0;
            if ASCEND_IS_AIC {
                if (nextRows)
                    NarrowBA(nextInput, nextQuantized, args.baWeight, ws + w.baPacked, bp, nextRows, t.hidden, 2 * v,
                             t.quantMask & 2);
                if (bfFront)
                    BfQkvZ<Catlass::layout::nZ, true>(nextInput, ws + w.packQW, qp, nextZ, bfFront, t.hidden, c + z, z,
                                                      zGroups);
                if (frontRows > earlyRows)
                    StreamProjection(nextInput + 2UL * earlyRows * t.hidden, nextQuantized + earlyRows * t.hidden,
                                     args.qkvzWeight, ws + w.packQW, qp + 4UL * earlyRows * (c + z),
                                     frontRows - earlyRows, t.hidden, c + z, t.quantMask & 1, packed,
                                     ProjectionPanelWidth(t), retainInput);
            }
            if ASCEND_IS_AIV {
                ChunkCoefficients(ws + w.gram, g, beta, ws + w.coefficients, ws + w.decays, rows, k, v, worker, workers,
                                  qkv, ws + w.weighted);
            }
            WindowBarrier();
            uint64_t nextSlot = nextRows && nextRequest ? slots.GetValue(nextIndex) : slot;
            bool nextWarm = nextRows && nextRequest ? (initial.GetValue(nextIndex) != 0) : true;
            auto firstHalo = nextRequest ? args.convCache + 2UL * nextSlot * t.convSlotStride
                                         : ws + w.halo + (1 - haloIndex) * 6 * c;
            auto prefixHalo = ws + w.halo + 12 * c;
            // Sixteen Cube cores own two GDN heads each. Any remaining Cube cores and their
            // Vector peers can advance the next window using separate activation storage.
            const uint32_t side = (dual && nextRows >= 512 && t.cubeCores > 16) ? (t.cubeCores - 16) : 0;
            const uint32_t active = t.cubeCores - side;
            uint32_t extraRows = side ? ((nextRows * side / t.cubeCores) / 128) * 128 : 0;
            if (extraRows > nextRows - frontRows - 32 && side) extraRows = ((nextRows - frontRows - 32) / 128) * 128;
            LookaheadQuant ahead{};
            // The current window no longer consumes its input scales after gate preparation.
            const uint32_t followingBegin = nextBegin + nextRows;
            if (quantizeAhead && side && followingBegin < end) {
                const uint32_t remain = end - followingBegin;
                const uint32_t possible = 2 * active * (rows / kChunkRows);
                uint32_t count = remain < windowRows ? remain : windowRows;
                ahead = {args.x + 2UL * followingBegin * t.hidden, ws + (haloIndex ? w.xq : w.futureX), xs,
                         count < possible ? count : possible};
            }
            uint32_t owner = worker;
            if ASCEND_IS_AIV
                owner /= GetSubBlockNum();
            if (side && owner >= active) {
                if ASCEND_IS_AIC {
                    if (extraRows && retainInput)
                        ProjectResidentInput(nextQuantized + frontRows * t.hidden, args.qkvzWeight,
                                             qp + 4UL * frontRows * (c + z), extraRows, c + z, ProjectionPanelWidth(t),
                                             owner - active, side);
                    else if (extraRows)
                        ProjectOnSubset<Catlass::layout::RowMajor>(
                            nextQuantized + frontRows * t.hidden, args.qkvzWeight, qp + 4UL * frontRows * (c + z),
                            extraRows, c + z, t.hidden, owner - active, side, ProjectionPanelWidth(t));
                }
                if ASCEND_IS_AIV {
                    if (frontRows) {
                        PrepareConv(qp, nextXs, args.qkvzScale, args.convWeight, args.convCache, firstHalo, prefixHalo,
                                    nextQkv, t, nextSlot, frontRows, false, nextWarm, worker - 2 * active, 2 * side);
                        StoreZ(qp, nextXs, args.qkvzScale, nextZ, frontRows, t, worker - 2 * active, 2 * side);
                    }
                }
            } else if (v == 8 && rows >= 512)
                temporal::Split(qkv, ws, args.ssmCache, beta, t, rows, slot, base == begin, warm, base + rows == end);
            else if (v == 24 && rows >= 512 && t.cubeCores <= 32)
                linear::Run(qkv, ws, args.ssmCache, beta, t, rows, slot, base == begin, warm, base + rows == end);
            else
                PairRecurrence(qkv, ws, args.ssmCache, beta, t, rows, slot, base == begin, warm, base + rows == end,
                               active, ahead);
            const uint32_t savedFront = side ? frontRows : 0;
            frontRows += extraRows;
            auto midHalo = savedFront ? ws + w.halo + 18 * c : prefixHalo;
            auto lastHalo = frontRows > savedFront ? midHalo : (savedFront ? prefixHalo : firstHalo);
            WindowBarrier();
            if ASCEND_IS_AIC {
                if (nextRows) {
                    if (packBfQ)
                        BfQkvZ<Catlass::layout::nZ, true>(nextInput + 2UL * bfFront * t.hidden, ws + w.packQW,
                                                          qp + 2UL * bfFront * (c + z), nextZ + 2UL * bfFront * z,
                                                          nextRows - bfFront, t.hidden, c + z, z, zGroups);
                    else if (route)
                        BfQkvZ(nextInput, args.qkvzWeight, qp, nextZ, nextRows, t.hidden, c + z, z, zGroups);
                    else
                        StreamProjection(nextInput + 2UL * frontRows * t.hidden, nextQuantized + frontRows * t.hidden,
                                         args.qkvzWeight, ws + w.packQW,
                                         qp + ((t.quantMask & 1) ? 4UL : 2UL) * frontRows * (c + z),
                                         nextRows - frontRows, t.hidden, c + z, t.quantMask & 1, packed,
                                         ProjectionPanelWidth(t), retainInput);
                }
            }
            if ASCEND_IS_AIV {
                // Assign consecutive tokens to one AIV to reuse gate factors and gamma.
                if (route && !(t.quantMask & 4))
                    GatePanels(ws, gateZ, args.gatedNorm, t, rows, worker, workers);
                else {
                    const uint32_t groupSize = (v == 32) ? 4 : 8;
                    for (uint32_t group = worker; group * groupSize < rows; group += workers) {
                        const uint32_t first = group * groupSize;
                        const uint32_t j = first / kChunkRows;
                        const uint32_t end = first + groupSize < rows ? first + groupSize : rows;
                        const uint32_t endRow = end - j * kChunkRows;
                        GateChunk(ws + w.localOutput + 4 * j * kChunkRows * z,
                                  ws + w.predictions + 8 * j * kChunkRows * z, ws + w.decays, gateZ, args.gatedNorm,
                                  ws + w.gated, ws + w.oq, ws + w.os, j, first % kChunkRows, endRow, t,
                                  v == 24 && (t.quantMask & 4) ? (rows + 15) / 16 * 16 : 0);
                    }
                }
            }
            if ASCEND_IS_AIV {
                if (frontRows > savedFront)
                    PrepareConv(qp + ((t.quantMask & 1) ? 4UL : 2UL) * savedFront * (c + z), nextXs + 4 * savedFront,
                                args.qkvzScale, args.convWeight, args.convCache, savedFront ? prefixHalo : firstHalo,
                                midHalo, nextQkv + 2UL * savedFront * c, t, nextSlot, frontRows - savedFront, false,
                                savedFront ? true : nextWarm, worker, workers);
            }
            WindowBarrier();
            if ASCEND_IS_AIC {
                Address result = (t.quantMask & 4) ? ws + w.outAccumulator
                                                   : args.attention + static_cast<uint64_t>(base) * t.hidden * 2;
                if (!(t.quantMask & 4) && oPacked)
                    BfQkvZ<Catlass::layout::nZ, true>(ws + w.gated, ws + w.packedO, result, result, rows, z, t.hidden,
                                                      0, 1);
                else if (!(t.quantMask & 4) && packBfQ)
                    BfQkvZ<Catlass::layout::ColumnMajor, true>(ws + w.gated, args.oWeight, result, result, rows, z,
                                                               t.hidden, 0, 1);
                else if ((t.quantMask & 4) && oPacked)
                    PackedProjection(ws + w.gated, ws + w.oq, ws + w.packedO, result, rows, z, t.hidden, true);
                else if (v == 24 && (t.quantMask & 4))
                    Projection<int8_t, int32_t, Catlass::layout::RowMajor, 128, 256, Catlass::layout::zN>(
                        ws + w.oq, args.oWeight, result, rows, t.hidden, z);
                else
                    ProjectRows<bfloat16_t>(ws + w.gated, ws + w.oq, args.oWeight, result, rows, z, t.hidden,
                                            t.quantMask & 4);
            }
            if ASCEND_IS_AIV {
                if (nextRows) {
                    uint64_t byteStride = (t.quantMask & 1) ? 4UL : 2UL;
                    PrepareConv(qp + byteStride * frontRows * (c + z), nextXs + 4 * frontRows, args.qkvzScale,
                                args.convWeight, args.convCache, lastHalo, ws + w.halo + haloIndex * 6 * c,
                                nextQkv + 2UL * frontRows * c, t, nextSlot, nextRows - frontRows, nextRows == remaining,
                                frontRows ? true : nextWarm, worker, workers);
                    if (!route)
                        StoreZ(qp + byteStride * savedFront * (c + z), nextXs + 4 * savedFront, args.qkvzScale,
                               (dual ? nextZ : gateZ) + 2UL * savedFront * z, nextRows - savedFront, t, worker,
                               workers);
                }
            }
            WindowBarrier();
            if (t.quantMask & 4) {
                if ASCEND_IS_AIV {
                    PanelDequant<true>(ws + w.outAccumulator, ws + w.os, args.oScale,
                                       args.attention + static_cast<uint64_t>(base) * t.hidden * 2, rows, t.hidden, 1,
                                       0, worker, workers);
                }
                WindowBarrier();
            }
            prequantized = ahead.rows;
            primed = nextRows != 0;
            haloIndex ^= 1;
            base += rows;
        }
    }
}
}  // namespace mega_gdn
