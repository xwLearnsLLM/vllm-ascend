// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

namespace mega_gdn {
namespace bf_model {
struct Tiling {
    static constexpr uint32_t hidden = 4096, keyHeads = 2, valueHeads = 8, requests = 1;
    const Workspace& workspace;
    uint64_t convLength, convSlotStride, ssmSlotStride;
    uint32_t tokens, interleaved, quantMask, cubeCores;
    float eps;
};

template <bool quantO = false>
__aicore__ inline void Run(const BlockArgs& a, GM_ADDR ws, const BlockTiling& inputTiling)
{
    constexpr uint32_t h = Tiling::hidden, k = Tiling::keyHeads, v = Tiling::valueHeads, d = kHeadDim;
    constexpr uint32_t z = v * d, c = (2 * k + v) * d, rawWidth = c + z, keyWidth = 2 * k * d;
    constexpr bool qO = quantO;
    const bool qQ = (inputTiling.quantMask & 1U) != 0, qBA = (inputTiling.quantMask & 2U) != 0, qX = qQ || qBA;
    const uint64_t rawElem = qQ ? 4UL : 2UL;
    bool firstActive = true;
    for (uint32_t req = 0; req < inputTiling.requests; ++req) {
        uint32_t start = static_cast<uint32_t>(GlobalView<int32_t>(a.starts).GetValue(req));
        uint32_t length = static_cast<uint32_t>(GlobalView<int32_t>(a.starts).GetValue(req + 1)) - start;
        if (!length) continue;
        const Tiling t{inputTiling.workspace,
                       inputTiling.convLength,
                       inputTiling.convSlotStride,
                       inputTiling.ssmSlotStride,
                       length,
                       inputTiling.interleaved,
                       inputTiling.quantMask,
                       inputTiling.cubeCores,
                       inputTiling.eps};
        const auto& w = t.workspace;
        const uint32_t cap = w.rows;
        uint32_t id = GetBlockIdx(), workers = t.cubeCores;
        if ASCEND_IS_AIV
            workers *= 2;

        // Interleaved 397B places Q1/K1 at [1280..1536); cover all Q/K heads in the leading pass.
        const uint32_t lead = t.interleaved ? (1280U + 256U) : (keyWidth + 6 * d);
        const uint32_t zGroups = t.interleaved ? k : 1U;
        constexpr uint32_t pack = 32;
        uint64_t slot = static_cast<uint64_t>(GlobalView<int32_t>(a.indices).GetValue(req));
        bool warm = GlobalView<uint8_t>(a.initial).GetValue(req) != 0;
        auto raw = ws + w.projections, ba = raw + 4UL * cap * rawWidth, act = ws + w.activations;
        auto z0 = act + 2UL * cap * c, z1 = raw + 2UL * cap * rawWidth;
        auto xs0 = ws + w.xs, xs1 = ws + w.xs + 4UL * cap;
        auto gates = ws + w.gates, beta = gates + 4UL * cap * v;
        auto initial = a.convCache + 2UL * slot * t.convSlotStride;
        const uint32_t stripe = (qX && w.packQW) ? 1024U : 2048U;
        uint32_t prevBegin = 0, prevRows = 0;
        for (uint32_t begin = 0, parity = 0; begin < t.tokens; parity ^= 1) {
            uint32_t remain = t.tokens - begin, rows = remain < cap ? remain : cap;
            if (!begin && remain > cap) rows = FirstBfWindow(remain, cap, t.cubeCores);
            const uint32_t nextBegin = begin + rows, left = t.tokens - nextBegin, next = left < cap ? left : cap;
            auto x = a.x + 2UL * (start + begin) * h, nextX = a.x + 2UL * (start + nextBegin) * h;
            auto Z = qQ ? z0 : (parity ? z1 : z0), nextZ = qQ ? z0 : (parity ? z0 : z1);
            auto xs = parity ? xs1 : xs0, nextXs = parity ? xs0 : xs1;
            auto nextHalo = ws + w.halo + 6UL * (1 - parity) * c, followingHalo = ws + w.halo + 6UL * parity * c;
            if (!begin) {
                if (qX) {
                    const uint32_t firstCount = rows < stripe ? rows : stripe;
                    if ASCEND_IS_AIV {
                        if (firstActive && qBA) PackTransposedBA(a.baWeight, ws + w.baPacked, h, 2 * v, id, workers);
                        QuantizeInput(x, ws + w.xq, xs, firstCount, h, id, workers, false);
                    }
                    WindowBarrier();
                }
                // Form the first window while the Vector peers prepare the preceding stripe.
                for (uint32_t at = 0; at < rows; at += stripe) {
                    uint32_t count = rows - at < stripe ? rows - at : stripe;
                    if ASCEND_IS_AIC {
                        // Give BA's first row tiles to the cores with fewer QKVZ tiles.
                        uint32_t tileRows = 128, tileCols = 256;
                        if (!qQ && !at && firstActive) {
                            if (count <= 64) {
                                tileRows = 64;
                                tileCols = 128;
                            } else if (count <= 128)
                                tileCols = 128;
                            else if (count <= 640 && ((count + 191) / 192) * 96 < ((count + 255) / 256) * 128)
                                tileRows = 96;
                        }
                        const uint32_t rotation = ((count + tileRows - 1) / tileRows) * (rawWidth / tileCols);
                        if (qQ) {
                            if (at || !firstActive)
                                Int8QkvZ<Catlass::layout::zN, true>(ws + w.xq + at * h, ws + w.packQW,
                                                                    raw + rawElem * at * rawWidth, count, h, rawWidth);
                            else
                                Int8QkvZ<Catlass::layout::RowMajor, true>(ws + w.xq, a.qkvzWeight, raw, count, h,
                                                                          rawWidth);
                        } else if (at || !firstActive)
                            BfQkvZ<Catlass::layout::nZ, true>(x + 2UL * at * h, ws + w.packQW,
                                                              raw + 2UL * at * rawWidth, Z + 2UL * at * z, count, h,
                                                              rawWidth, z, zGroups);
                        else if (count <= 64)
                            BfQkvZ<Catlass::layout::ColumnMajor, false, 64, 128>(x, a.qkvzWeight, raw, Z, count, h,
                                                                                 rawWidth, z, zGroups);
                        else if (count <= 128)
                            BfQkvZ<Catlass::layout::ColumnMajor, false, 128, 128>(x, a.qkvzWeight, raw, Z, count, h,
                                                                                  rawWidth, z, zGroups);
                        else if (count <= 640 && ((count + 191) / 192) * 96 < ((count + 255) / 256) * 128)
                            BfQkvZ<Catlass::layout::ColumnMajor, false, 96, 256>(x, a.qkvzWeight, raw, Z, count, h,
                                                                                 rawWidth, z, zGroups);
                        else
                            BfQkvZ<Catlass::layout::ColumnMajor, true>(x, a.qkvzWeight, raw, Z, count, h, rawWidth, z,
                                                                       zGroups);
                        if (qBA)
                            TransposedBAInt8(ws + w.xq + at * h, ws + w.baPacked, ba + 8UL * at * v, count, rotation);
                        else
                            TransposedBA(x + 2UL * at * h, a.baWeight, ba + 8UL * at * v, count, rotation);
                    } else {
                        if (!at) {
                            if (firstActive && (inputTiling.requests > 1 || rows > stripe || next)) {
                                if (qQ)
                                    PackWeight(a.qkvzWeight, ws + w.packQW, h, rawWidth, true, id, workers);
                                else
                                    PackStrips<bfloat16_t>(a.qkvzWeight, ws + w.packQW, rawWidth, h, id, workers);
                            }
                            if (firstActive && w.packedO) {
                                if constexpr (qO)
                                    PackWeight(a.oWeight, ws + w.packedO, z, h, true, id, workers);
                                else
                                    PackStrips<bfloat16_t>(a.oWeight, ws + w.packedO, h, z, id, workers);
                            }
                        } else {
                            uint32_t prev = at - stripe, part = prev / stripe;
                            auto prior = prev ? ws + w.halo + 6UL * (2 + (part - 1) % 2) * c : initial;
                            auto tail = ws + w.halo + 6UL * (2 + part % 2) * c;
                            PrepareConv(raw + rawElem * prev * rawWidth, xs + 4UL * prev, a.qkvzScale, a.convWeight,
                                        a.convCache, prior, tail, act + 2UL * prev * c, t, slot, stripe, false,
                                        prev ? true : warm, id, workers);
                            if (qQ) {
                                if (!t.interleaved)
                                    DequantStridedToContiguous<z, c, 4>(raw + rawElem * prev * rawWidth,
                                                                        xs + 4UL * prev, a.qkvzScale,
                                                                        Z + 2UL * prev * z, stripe, id, workers);
                                else
                                    StoreZ<true>(raw + rawElem * prev * rawWidth, xs + 4UL * prev, a.qkvzScale,
                                                 Z + 2UL * prev * z, stripe, inputTiling, id, workers);
                            }
                        }
                        if (qX && at + count < rows) {
                            const uint32_t nx = at + count, nr = rows - nx < stripe ? rows - nx : stripe;
                            QuantizeInput(x + 2UL * nx * h, ws + w.xq + nx * h, xs + 4UL * nx, nr, h, id, workers,
                                          false);
                        }
                    }
                    WindowBarrier();
                }
                const uint32_t at = (rows - 1) / stripe * stripe, part = at / stripe;
                if ASCEND_IS_AIV {
                    auto prior = at ? ws + w.halo + 6UL * (2 + (part - 1) % 2) * c : initial;
                    PrepareConv(raw + rawElem * at * rawWidth, xs + 4UL * at, a.qkvzScale, a.convWeight, a.convCache,
                                prior, nextHalo, act + 2UL * at * c, t, slot, rows - at, !next, at ? true : warm, id,
                                workers);
                    if (qQ) {
                        if (!t.interleaved)
                            DequantStridedToContiguous<z, c, 4>(raw + rawElem * at * rawWidth, xs + 4UL * at,
                                                                a.qkvzScale, Z + 2UL * at * z, rows - at, id, workers);
                        else
                            StoreZ<true>(raw + rawElem * at * rawWidth, xs + 4UL * at, a.qkvzScale, Z + 2UL * at * z,
                                         rows - at, inputTiling, id, workers);
                    }
                }
                WindowBarrier();
                if ASCEND_IS_AIC
                    ChunkGrams(act, ws + w.gram, rows, k, v, id, workers);
                else {
                    PrepareGates(ba, xs, a.baScale, a.aLog, a.dtBias, gates, beta, t, rows, id, workers, {}, pack);
                    if (next && qQ) QuantizeInput(nextX, ws + w.xq, nextXs, next, h, id, workers, false);
                }
                WindowBarrier();
            }
            if ASCEND_IS_AIC {
                if (next) {
                    if (qQ)
                        Int8QkvZ<Catlass::layout::zN, true>(ws + w.xq, ws + w.packQW, raw, next, h, rawWidth, 0, lead);
                    else
                        BfQkvZ<Catlass::layout::nZ, true>(nextX, ws + w.packQW, raw, nextZ, next, h, rawWidth, z,
                                                          zGroups, 0, lead);
                }
            } else {
                if (!begin)
                    ChunkCoefficients(ws + w.gram, gates, beta, ws + w.coefficients, ws + w.decays, rows, k, v, id,
                                      workers, act, ws + w.weighted);
                else if (qO && prevRows) {
                    DequantContiguousRows<h, 2>(ws + w.outAccumulator, ws + w.os, a.oScale,
                                                a.attention + 2UL * (start + prevBegin) * h, prevRows, id, workers);
                    prevRows = 0;
                }
                if (next && !qQ && qBA) QuantizeInput(nextX, ws + w.xq, nextXs, next, h, id, workers);
            }
            WindowBarrier();
            const uint32_t chunks = (rows + kChunkRows - 1) / kChunkRows;
            if (chunks >= 8 && t.cubeCores >= 8) {
                // Each provisional entry consumes two complete preceding chunks.
                const uint32_t parts = temporal::Partitions(t.cubeCores, chunks);
                temporal::Split(act, ws, a.ssmCache, beta, t, rows, slot, !begin, warm, !next, parts);
            } else
                PairRecurrence(act, ws, a.ssmCache, beta, inputTiling, rows, slot, !begin, warm, !next);
            // Split already synchronized all repaired predictions. Only its local
            // cache copy remains outstanding when gate/O and the next QKVZ start.
            if (chunks >= 8 && t.cubeCores >= 8)
                PipeBarrier<PIPE_ALL>();
            else
                WindowBarrier();
            // On the final window a core pair can start O as soon as its own
            // 128-token gate band is in GM. All peers rejoin before the next request.
            if (!next && rows >= 2560) {
                constexpr uint32_t band = 128;
                uint32_t core = id;
                if ASCEND_IS_AIV {
                    core /= GetSubBlockNum();
                    OpenSpatialGate(a.gatedNorm, v);
                }
                for (uint32_t first = core * band; first < rows; first += t.cubeCores * band) {
                    const uint32_t count = rows - first < band ? rows - first : band;
                    if ASCEND_IS_AIV {
                        const uint32_t sub = GetSubBlockIdx();
                        for (uint32_t baseRow = first + sub * 8; baseRow < first + count; baseRow += 16) {
                            const uint32_t j = baseRow / 32, r = baseRow % 32;
                            const uint32_t n = first + count - baseRow < 8 ? first + count - baseRow : 8;
                            if constexpr (qO) {
                                GateRows397Quant(ws + w.localOutput + 4UL * j * 32 * z,
                                                 ws + w.predictions + 8UL * j * 32 * z, ws + w.decays, Z, ws + w.oq,
                                                 ws + w.os, j, r, r + n, inputTiling);
                            } else {
                                GateRows397Bf(ws + w.localOutput + 4UL * j * 32 * z,
                                              ws + w.predictions + 8UL * j * 32 * z, ws + w.decays, Z, ws + w.gated, j,
                                              r, r + n, inputTiling);
                            }
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(14);
                    } else {
                        CrossCoreWaitFlag(14);
                        if constexpr (qO) {
                            auto accOut = ws + w.outAccumulator + 4UL * first * h;
                            if (w.packedO)
                                Int8QkvZ<Catlass::layout::zN, true>(ws + w.oq + first * z, ws + w.packedO, accOut,
                                                                    count, z, h, 0, 0, 0, 1);
                            else
                                Int8QkvZ<Catlass::layout::RowMajor, true>(ws + w.oq + first * z, a.oWeight, accOut,
                                                                          count, z, h, 0, 0, 0, 1);
                        } else {
                            auto out = a.attention + 2UL * (start + begin + first) * h;
                            if (w.packedO)
                                BfQkvZ<Catlass::layout::nZ, true>(ws + w.gated + 2UL * first * z, ws + w.packedO, out,
                                                                  out, count, z, h, 0, 1, 0, 0, 0, 1);
                            else
                                BfQkvZ<Catlass::layout::ColumnMajor, true>(ws + w.gated + 2UL * first * z, a.oWeight,
                                                                           out, out, count, z, h, 0, 1, 0, 0, 0, 1);
                        }
                    }
                }
                WindowBarrier();
                if constexpr (qO) {
                    if ASCEND_IS_AIV
                        DequantContiguousRows<h, 2>(ws + w.outAccumulator, ws + w.os, a.oScale,
                                                    a.attention + 2UL * (start + begin) * h, rows, id, workers);
                    WindowBarrier();
                }
                break;
            }
            if ASCEND_IS_AIC {
                if (next) {
                    if (qBA)
                        TransposedBAInt8(ws + w.xq, ws + w.baPacked, ba, next);
                    else
                        TransposedBA(nextX, a.baWeight, ba, next);
                    if (qQ)
                        Int8QkvZ<Catlass::layout::zN, true>(ws + w.xq, ws + w.packQW, raw, next, h, rawWidth, lead,
                                                            rawWidth - lead);
                    else
                        BfQkvZ<Catlass::layout::nZ, true>(nextX, ws + w.packQW, raw, nextZ, next, h, rawWidth, z,
                                                          zGroups, lead, rawWidth - lead);
                }
            } else {
                OpenSpatialGate(a.gatedNorm, v);
                for (uint32_t firstRow = 8 * id; firstRow < rows; firstRow += 8 * workers) {
                    const uint32_t j = firstRow / 32, r = firstRow % 32;
                    const uint32_t n = rows - firstRow < 8 ? rows - firstRow : 8;
                    if constexpr (qO) {
                        GateRows397Quant(ws + w.localOutput + 4UL * j * 32 * z, ws + w.predictions + 8UL * j * 32 * z,
                                         ws + w.decays, Z, ws + w.oq, ws + w.os, j, r, r + n, inputTiling);
                    } else {
                        GateRows397Bf(ws + w.localOutput + 4UL * j * 32 * z, ws + w.predictions + 8UL * j * 32 * z,
                                      ws + w.decays, Z, ws + w.gated, j, r, r + n, inputTiling);
                    }
                }
                if (next)
                    PrepareConv(raw, nextXs, a.qkvzScale, a.convWeight, a.convCache, nextHalo, followingHalo, act, t,
                                slot, next, next == left, true, id, workers, 0, 2 * k);
            }
            WindowBarrier();
            if (next) {
                if ASCEND_IS_AIC
                    ChunkGrams(act, ws + w.gram, next, k, v, id, workers);
                else {
                    PrepareGates(ba, nextXs, a.baScale, a.aLog, a.dtBias, gates, beta, t, next, id, workers, {}, pack);
                }
                WindowBarrier();
            }
            if ASCEND_IS_AIC {
                if constexpr (qO) {
                    if (w.packedO)
                        Int8QkvZ<Catlass::layout::zN, true>(ws + w.oq, ws + w.packedO, ws + w.outAccumulator, rows, z,
                                                            h);
                    else
                        Int8QkvZ<Catlass::layout::RowMajor, true>(ws + w.oq, a.oWeight, ws + w.outAccumulator, rows, z,
                                                                  h);
                } else {
                    auto out = a.attention + 2UL * (start + begin) * h;
                    if (w.packedO)
                        BfQkvZ<Catlass::layout::nZ, true>(ws + w.gated, ws + w.packedO, out, out, rows, z, h, 0, 1);
                    else
                        BfQkvZ<Catlass::layout::ColumnMajor, true>(ws + w.gated, a.oWeight, out, out, rows, z, h, 0, 1);
                }
            } else if (next) {
                PrepareConv(raw, nextXs, a.qkvzScale, a.convWeight, a.convCache, nextHalo, followingHalo, act, t, slot,
                            next, next == left, true, id, workers, 2 * k);
                if (qQ) {
                    if (!t.interleaved)
                        DequantStridedToContiguous<z, c, 4>(raw, nextXs, a.qkvzScale, nextZ, next, id, workers);
                    else
                        StoreZ<true>(raw, nextXs, a.qkvzScale, nextZ, next, inputTiling, id, workers);
                }
                ChunkCoefficients(ws + w.gram, gates, beta, ws + w.coefficients, ws + w.decays, next, k, v, id, workers,
                                  act, ws + w.weighted);
                if (qQ && left > next) {
                    const uint32_t afterLeft = left - next, afterNext = afterLeft < cap ? afterLeft : cap;
                    QuantizeInput(nextX + 2UL * next * h, ws + w.xq, xs, afterNext, h, id, workers, false);
                }
            }
            WindowBarrier();
            if constexpr (qO) {
                if (!next) {
                    if ASCEND_IS_AIV
                        DequantContiguousRows<h, 2>(ws + w.outAccumulator, ws + w.os, a.oScale,
                                                    a.attention + 2UL * (start + begin) * h, rows, id, workers);
                    WindowBarrier();
                } else {
                    prevBegin = begin;
                    prevRows = rows;
                }
            }
            begin = nextBegin;
        }
        firstActive = false;
    }
}
}  // namespace bf_model
}  // namespace mega_gdn
