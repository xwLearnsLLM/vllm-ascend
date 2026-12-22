// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "../spatial_workspace.h"

namespace mega_gdn::spatial_batch {
struct Frame {
    uint32_t begin, rows;
    uint64_t slot;
    bool first, warm, last;
};
// Frames stay live through output dequantization, eight epochs after admission.
struct RequestWindows {
    Frame frames[9];
    uint32_t request = 0, begin = 0, end = 0;
    uint64_t slot = 0;
    bool warm = false;
    __aicore__ inline bool Admit(const BlockArgs& a, uint32_t activeTokens, uint32_t requests, uint32_t window,
                                 uint32_t cap)
    {
        const bool first = begin == end;
        if (first) {
            while (request < requests) {
                const uint32_t reqStart = static_cast<uint32_t>(GlobalView<int32_t>(a.starts).GetValue(request));
                const uint32_t reqEnd = static_cast<uint32_t>(GlobalView<int32_t>(a.starts).GetValue(request + 1));
                if (reqEnd > reqStart) {
                    begin = reqStart;
                    end = reqEnd;
                    slot = static_cast<uint64_t>(GlobalView<int32_t>(a.indices).GetValue(request));
                    warm = GlobalView<uint8_t>(a.initial).GetValue(request) != 0;
                    ++request;
                    break;
                }
                ++request;
            }
        }
        const uint32_t rows = end - begin < cap ? end - begin : cap;
        frames[window % 9] = {begin, rows, slot, first, warm, begin + rows == end};
        begin += rows;
        return begin == activeTokens;
    }
    __aicore__ inline Frame Get(uint32_t window) const
    {
        return frames[window % 9];
    }
};
template <class LA, uint32_t M, uint32_t N, uint32_t K, uint32_t K0, class LB = Catlass::layout::zN>
__aicore__ inline void PackedProjectionOnSubset(GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t rows,
                                                uint32_t k, uint32_t n, uint32_t packedN, uint32_t core, uint32_t cores,
                                                uint32_t firstCol = 0, uint32_t columns = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = LB;
    using B = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<M, N, K>, GemmShape<M, N, K0>,
                                     Gemm::GemmType<int8_t, LA>, Gemm::GemmType<int8_t, C>, Gemm::GemmType<int32_t, R>>;
    Arch::Resource<Arch::AtlasA2> res;
    B mm(res);
    Gemm::Block::GemmIdentityBlockSwizzle<3, 1> schedule(GemmCoord{rows, columns ? columns : n, k}, MatrixCoord{M, N});
    auto x = GlobalView<int8_t>(input), wt = GlobalView<int8_t>(weight);
    auto y = GlobalView<int32_t>(output);
    auto la = LA::template MakeLayout<int8_t>(rows, k);
    R lc{rows, n};
    auto lb = C::template MakeLayout<int8_t>(k, packedN);
    for (uint32_t id = core; id < schedule.GetCoreLoops(); id += cores) {
        auto tile = schedule.GetBlockCoord(id);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t start = tile.m() * M, col = firstCol + tile.n() * N;
        mm(x[la.GetOffset(MatrixCoord{start, 0U})], la, wt[lb.GetOffset(MatrixCoord{0U, col})], lb, y[start * n + col],
           lc, shape);
    }
    PipeBarrier<PIPE_ALL>();
}

// Both projections read the same INT8 input. Treat each 48-column BA block
// as one more tile after QKVZ so each Cube core keeps a single matmul pipeline.
__aicore__ inline void ProjectQkvzAndBa(GM_ADDR input, GM_ADDR qkvzWeight, GM_ADDR baWeight, GM_ADDR qkvzOutput,
                                        GM_ADDR baOutput, uint32_t rows, uint32_t core, uint32_t cores)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using Z = layout::zN;
    constexpr uint32_t m = 256, n = 128, k = kHidden, qkvz = (2 * kKeys + 2 * kValues) * kHeadDim, ba = 2 * kValues;
    using Block =
        Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<m, n, 512>, GemmShape<m, n, 128>,
                               Gemm::GemmType<int8_t, R>, Gemm::GemmType<int8_t, Z>, Gemm::GemmType<int32_t, R>>;
    Arch::Resource<Arch::AtlasA2> resource;
    Block mm(resource);
    Gemm::Block::GemmIdentityBlockSwizzle<3, 1> schedule(GemmCoord{rows, qkvz, k}, MatrixCoord{m, n});
    const uint32_t qkvzTiles = schedule.GetCoreLoops(), rowTiles = (rows + m - 1) / m;
    auto x = GlobalView<int8_t>(input), wq = GlobalView<int8_t>(qkvzWeight), wb = GlobalView<int8_t>(baWeight);
    auto yq = GlobalView<int32_t>(qkvzOutput), yb = GlobalView<int32_t>(baOutput);
    const auto lq = Z::MakeLayout<int8_t>(k, qkvz), lb = Z::MakeLayout<int8_t>(k, (ba + 31) / 32 * 32);
    for (uint32_t task = core; task < qkvzTiles + rowTiles; task += cores) {
        if (task < qkvzTiles) {
            const auto tile = schedule.GetBlockCoord(task);
            const uint32_t row = tile.m() * m, col = tile.n() * n;
            mm(x[row * k], R{rows, k}, wq[lq.GetOffset(MatrixCoord{0U, col})], lq, yq[row * qkvz + col], R{rows, qkvz},
               schedule.GetActualBlockShape(tile));
        } else {
            const uint32_t row = (task - qkvzTiles) * m, count = rows - row < m ? rows - row : m;
            mm(x[row * k], R{rows, k}, wb, lb, yb[row * ba], R{rows, ba}, GemmCoord{count, ba, k});
        }
    }
    PipeBarrier<PIPE_ALL>();
}
template <bool single, bool quantQ>
__aicore__ inline void Run(const BlockArgs& a, GM_ADDR ws, const BlockTiling& t)
{
    constexpr uint32_t k = single ? 16 : kKeys, v = single ? 32 : kValues, h = single ? 2048 : kHidden,
                       z = v * kHeadDim, c = (2 * k + v) * kHeadDim;
    const uint32_t cap = static_cast<uint32_t>(t.workspace.rows);
    constexpr uint32_t stateCores = single ? kSingleOwners : kOwners;
    const uint32_t activeTokens = static_cast<uint32_t>(GlobalView<int32_t>(a.starts).GetValue(t.requests));
    if (!activeTokens) return;
    RequestWindows batch{};
    uint32_t windows = activeTokens;
    uint32_t core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        sub = GetSubBlockIdx();
        core /= GetSubBlockNum();
    }

    const auto& w = t.workspace;
    constexpr bool qQ = quantQ;
    const bool qBA = (t.quantMask & 2U) != 0, qO = (t.quantMask & 4U) != 0;
    // For a few windows a projection directly from the original weights costs less
    // than streaming the entire weight matrix into a packed workspace first.
    const bool directQ = !single && t.tokens <= 1536;
    const bool packQ = single ? PackResidentWeight(t.tokens) : !directQ;
    const bool directO = t.tokens <= 4096;
    const uint32_t maxAge = qO ? 8U : 7U;
    const uint32_t packQEpoch = (!qQ && !qBA) ? 0U : 1U;
    // A window advances one stage per barrier: input quantization, QKVZ/BA, activations,
    // Gram, coefficients, recurrence, gate and output quantization, O, then dequantization.
    for (uint32_t epoch = 0; epoch < windows + maxAge; ++epoch) {
        if ASCEND_IS_AIV {
            uint32_t lane = core * 2 + sub, lanes = t.cubeCores * 2;
            if (epoch == 0 && qBA) {
                PackBA(a.baWeight, ws + w.baPacked, h, 2 * v, lane, lanes);
            }
            if (epoch == packQEpoch && packQ) {
                if constexpr (qQ)
                    PackWeight(a.qkvzWeight, ws + w.packQW, h, c + z, true, lane, lanes);
                else
                    PackStrips<bfloat16_t>(a.qkvzWeight, ws + w.packQW, c + z, h, lane, lanes);
            }
            if (epoch == 3 && !directO) {
                if (qO)
                    PackWeight(a.oWeight, ws + w.packedO, z, h, true, lane, lanes);
                else
                    PackStrips<bfloat16_t>(a.oWeight, ws + w.packedO, h, z, lane, lanes);
            }
        }
        if (epoch < windows && batch.Admit(a, activeTokens, t.requests, epoch, cap)) windows = epoch + 1;
        const uint32_t stateWindow = epoch - 5;
        bool hasState = epoch >= 5 && stateWindow < windows;
        uint32_t reserved = hasState ? stateCores : 0;
        const uint32_t projCoresSteady = t.cubeCores > stateCores ? t.cubeCores - stateCores : 0U;
        uint32_t stealOCols = 0U;
        if constexpr (!single && !qQ) {
            if (hasState && epoch >= 7 && epoch - 7 < windows) {
                if (cap == 256 && projCoresSteady > 14) {
                    // Align remaining O projection N-tiles (h/256 = 20, M-tiles = 2) to a multiple of
                    // projCoresSteady / gcd(projCoresSteady, 2) so projection cores finish in exact waves.
                    const uint32_t nTiles = h / 256U;
                    const uint32_t stepN = (projCoresSteady % 2U == 0) ? (projCoresSteady / 2U) : projCoresSteady;
                    const uint32_t maxProjN = (qO && !qBA) ? (nTiles / 2U) : nTiles;
                    const uint32_t projN = stepN ? ((maxProjN / stepN) * stepN) : maxProjN;
                    stealOCols = projN < nTiles ? (nTiles - projN) * 256U : 0U;
                } else if (cap == 384 || cap == 256) {
                    stealOCols = projCoresSteady <= 14 ? ((qO && !qBA) ? h : ((!qO && qBA) ? 2048U : 3072U))
                                                       : ((qO && !qBA) ? 2560U : ((!qO && qBA) ? 1024U : 1536U));
                } else {
                    stealOCols = 1536U;
                }
            }
        }
        // Projection AIVs now run 2-head paired ChunkCoefficients<false> + fused FP32 PrepareConv/GateRows
        // with ample headroom; keep all ChunkCoefficients and 4-row O dequant on projectionCores so stateCores
        // stay dedicated to PairRecurrence (matching 35B qO=1 latency to qO=0).
        const bool stealDequantO = false;
        const bool shareCoefficients = false;
        const uint32_t peerTasks = 0xffffffffU;
        LookaheadQuant look{};
        {
            if ((qQ || qBA) && hasState && epoch < windows) {
                auto current = batch.Get(stateWindow), future = batch.Get(epoch);
                auto target = Layout<single>(epoch, PackResidentWeight(t.tokens), cap, t.quantMask);
                const uint32_t chunks = (current.rows + kChunkRows - 1) / kChunkRows;
                const uint32_t possible =
                    single ? chunks * v : (current.rows % kChunkRows ? 0 : chunks * 3 * 2 * stateCores);
                look = {a.x + 2UL * future.begin * h, ws + target.xq, ws + target.xs,
                        future.rows < possible ? future.rows : possible};
            }
        }
        if (core < reserved) {
            uint32_t window = stateWindow;
            auto frame = batch.Get(window);
            const auto rows = frame.rows;

            auto view = Layout<single>(window, PackResidentWeight(t.tokens), cap, t.quantMask);
            BlockTiling stateT = t;
            stateT.workspace = view;
            // A head stays on the same Vector peer for successive windows.
            // Only complete chunks use the four FP32 slices at fixed UB addresses.
            const bool resident = rows % kChunkRows == 0;
            const bool carryIn = resident && !frame.first;
            const bool carryOut = resident && !frame.last && batch.Get(window + 1).rows % kChunkRows == 0;
            PairRecurrence(ws + view.activations, ws, a.ssmCache, ws + view.gates + 4UL * cap * v, stateT, rows,
                           frame.slot, frame.first, frame.warm, frame.last, stateCores, look, single, carryIn,
                           carryOut);
            if constexpr (!single) {
                if ASCEND_IS_AIC {
                    if (stealOCols) {
                        const uint32_t oWin = epoch - 7;
                        const auto oFrame = batch.Get(oWin);
                        const auto oView = Layout<false>(oWin, PackResidentWeight(t.tokens), cap, t.quantMask);
                        const uint32_t firstCol = h - stealOCols;
                        if (!qO) {
                            auto dst = a.attention + 2UL * oFrame.begin * h;
                            if (directO)
                                BfQkvZ<Catlass::layout::ColumnMajor, true>(ws + oView.gated, a.oWeight, dst, dst,
                                                                           oFrame.rows, z, h, 0, 1, firstCol,
                                                                           stealOCols, core, reserved);
                            else
                                BfQkvZ<Catlass::layout::nZ, true>(ws + oView.gated, ws + w.packedO, dst, dst,
                                                                  oFrame.rows, z, h, 0, 1, firstCol, stealOCols, core,
                                                                  reserved);
                        } else if (directO) {
                            Int8QkvZ<Catlass::layout::RowMajor, true, 128, 256>(
                                ws + oView.oq, a.oWeight, ws + oView.outAccumulator, oFrame.rows, z, h, firstCol,
                                stealOCols, core, reserved);
                        } else {
                            Int8QkvZ<Catlass::layout::zN, true, 128, 256>(ws + oView.oq, ws + w.packedO,
                                                                          ws + oView.outAccumulator, oFrame.rows, z, h,
                                                                          firstCol, stealOCols, core, reserved);
                        }
                    }
                }
            }
            if constexpr (single) {
                if ASCEND_IS_AIV {
                    if (shareCoefficients) {
                        const auto coeff = Layout<true>(epoch - 4, PackResidentWeight(t.tokens), cap, t.quantMask);
                        auto gates = ws + coeff.gates;
                        PipeBarrier<PIPE_ALL>();
                        ChunkCoefficients<true>(ws + coeff.gram, gates, gates + 4UL * cap * v, ws + coeff.coefficients,
                                                ws + coeff.decays, cap, k, v, peerTasks + 2 * core + sub,
                                                2 * stateCores, ws + coeff.activations, ws + coeff.weighted);
                    }
                    if (stealDequantO) {
                        const uint32_t dWin = epoch - 8;
                        const auto dFrame = batch.Get(dWin);
                        const auto dView = Layout<true>(dWin, PackResidentWeight(t.tokens), cap, t.quantMask);
                        PipeBarrier<PIPE_ALL>();
                        DequantContiguousRows<h, 1>(ws + dView.outAccumulator, ws + dView.os, a.oScale,
                                                    a.attention + 2UL * dFrame.begin * h, dFrame.rows, 2 * core + sub,
                                                    2 * reserved);
                    }
                }
            }
        } else {
            const uint32_t projectionCores = t.cubeCores - reserved, cubeIndex = core - reserved,
                           vectorIndex = cubeIndex * 2 + sub, vectorCount = projectionCores * 2;
            // Each consumer reads an earlier epoch. Only the state owners exchange mode-2 flags.
            for (uint32_t age = 0; age <= maxAge; ++age) {
                if (epoch < age || epoch - age >= windows) continue;
                if ASCEND_IS_AIC {
                    if (age != 1 && age != 3 && age != 7) continue;
                } else if ((age % 2) != 0)
                    continue;
                uint32_t window = epoch - age;
                auto frame = batch.Get(window);
                const auto rows = frame.rows;

                auto view = Layout<single>(window, PackResidentWeight(t.tokens), cap, t.quantMask);
                auto input = a.x + 2UL * frame.begin * h;
                auto projections = ws + view.projections, ba = projections + 4UL * cap * (c + z),
                     activations = ws + view.activations, gateZ = ws + view.sideConv;
                auto inputScales = ws + view.xs, quantized = ws + view.xq, gates = ws + view.gates,
                     beta = gates + 4UL * cap * v;
                if ASCEND_IS_AIC {
                    if (age == 1) {
                        const bool usePackedQ = packQ && epoch > packQEpoch;
                        if constexpr (!single && qQ) {
                            if (!usePackedQ)
                                Int8QkvZ<Catlass::layout::RowMajor, true, 256, 128>(quantized, a.qkvzWeight,
                                                                                    projections, rows, h, c + z, 0, 0,
                                                                                    cubeIndex, projectionCores);
                            else
                                Int8QkvZ<Catlass::layout::zN, true, 256, 128>(quantized, ws + w.packQW, projections,
                                                                              rows, h, c + z, 0, 0, cubeIndex,
                                                                              projectionCores);
                            if (qBA)
                                PackedProjectionOnSubset<Catlass::layout::RowMajor, 32, 64, 1024, 256>(
                                    quantized, ws + w.baPacked, ba, rows, h, 2 * v, (2 * v + 31) / 32 * 32, cubeIndex,
                                    projectionCores);
                            else
                                BAProduct<bfloat16_t, float>(input, a.baWeight, ba, rows, h, 2 * v,
                                                             Catlass::layout::ColumnMajor{h, 2 * v}, cubeIndex,
                                                             projectionCores);
                        } else {
                            if constexpr (qQ) {
                                if (usePackedQ)
                                    ProjectResidentInput<true>(quantized, ws + w.packQW, projections, rows, c + z,
                                                               ProjectionPanelWidth(t), cubeIndex, projectionCores);
                                else
                                    ProjectResidentInput(quantized, a.qkvzWeight, projections, rows, c + z,
                                                         ProjectionPanelWidth(t), cubeIndex, projectionCores);
                            } else {
                                const uint32_t bfZ = (!single && t.interleaved) ? 0U : z;
                                const uint32_t bfGroups = (single && t.interleaved) ? k : 1U;
                                if (usePackedQ)
                                    BfQkvZ<Catlass::layout::nZ, true>(input, ws + w.packQW, projections, gateZ, rows, h,
                                                                      c + z, bfZ, bfGroups, 0, 0, cubeIndex,
                                                                      projectionCores);
                                else
                                    BfQkvZ<Catlass::layout::ColumnMajor, true>(input, a.qkvzWeight, projections, gateZ,
                                                                               rows, h, c + z, bfZ, bfGroups, 0, 0,
                                                                               cubeIndex, projectionCores);
                            }
                            if (qBA)
                                PackedProjectionOnSubset<Catlass::layout::RowMajor, 32, 64, 1024, 256>(
                                    quantized, ws + w.baPacked, ba, rows, h, 2 * v, (2 * v + 31) / 32 * 32, cubeIndex,
                                    projectionCores);
                            else
                                BAProduct<bfloat16_t, float>(input, a.baWeight, ba, rows, h, 2 * v,
                                                             Catlass::layout::ColumnMajor{h, 2 * v}, cubeIndex,
                                                             projectionCores);
                        }
                    }
                    if (age == 3) ChunkGrams(activations, ws + view.gram, rows, k, v, cubeIndex, projectionCores);
                    if (age == 7) {
                        // Resume round-robin assignment after this epoch's QKVZ/BA tiles across all masks.
                        uint32_t outputCore = cubeIndex;
                        if (epoch >= 1 && epoch - 1 < windows) {
                            const uint32_t prevRows = batch.Get(epoch - 1).rows;
                            uint32_t preceding = 0;
                            if (!qQ)
                                preceding = ((prevRows + 127) / 128) * ((c + z) / 256);
                            else if (!single && qBA && !directQ)
                                preceding = ((prevRows + 255) / 256) * ((c + z) / 128 + 1);
                            else if (!single)
                                preceding = ((prevRows + 255) / 256) * ((c + z) / 128);
                            outputCore = (cubeIndex + projectionCores - preceding % projectionCores) % projectionCores;
                        }
                        const uint32_t projOCols = h - stealOCols;
                        if (projOCols > 0) {
                            if (!qO) {
                                auto dst = a.attention + 2UL * frame.begin * h;
                                if (directO)
                                    BfQkvZ<Catlass::layout::ColumnMajor, true>(ws + view.gated, a.oWeight, dst, dst,
                                                                               rows, z, h, 0, 1, 0, projOCols,
                                                                               outputCore, projectionCores);
                                else
                                    BfQkvZ<Catlass::layout::nZ, true>(ws + view.gated, ws + w.packedO, dst, dst, rows,
                                                                      z, h, 0, 1, 0, projOCols, outputCore,
                                                                      projectionCores);
                            } else if (directO) {
                                Int8QkvZ<Catlass::layout::RowMajor, true, 128, 256>(
                                    ws + view.oq, a.oWeight, ws + view.outAccumulator, rows, z, h, 0, projOCols,
                                    outputCore, projectionCores);
                            } else {
                                Int8QkvZ<Catlass::layout::zN, true, 128, 256>(ws + view.oq, ws + w.packedO,
                                                                              ws + view.outAccumulator, rows, z, h, 0,
                                                                              projOCols, outputCore, projectionCores);
                            }
                        }
                    }
                } else {
                    if (age == 0 && (qQ || qBA) && rows > look.rows)
                        QuantizeInput(input + 2UL * look.rows * h, quantized + look.rows * h,
                                      inputScales + 4UL * look.rows, rows - look.rows, h, vectorIndex, vectorCount,
                                      false);
                    if (age == 2) {
                        auto hist = !frame.first ? ws + w.halo + 6UL * ((window - 1) % 2) * c
                                                 : a.convCache + 2UL * frame.slot * t.convSlotStride;
                        auto tail = ws + w.halo + 6UL * (window % 2) * c;
                        PrepareConv(projections, inputScales, a.qkvzScale, a.convWeight, a.convCache, hist, tail,
                                    activations, t, frame.slot, rows, frame.last, !frame.first || frame.warm,
                                    vectorIndex, vectorCount);
                        if constexpr (qQ) {
                            if constexpr (!single) {
                                if (!t.interleaved)
                                    DequantStridedToContiguous<z, c, 2>(projections, inputScales, a.qkvzScale, gateZ,
                                                                        rows, vectorIndex, vectorCount);
                                else
                                    StoreZ<true>(projections, inputScales, a.qkvzScale, gateZ, rows, t, vectorIndex,
                                                 vectorCount);
                            } else {
                                StoreZ<true>(projections, inputScales, a.qkvzScale, gateZ, rows, t, vectorIndex,
                                             vectorCount);
                            }
                        } else if constexpr (!single) {
                            if (t.interleaved)
                                StoreZ<true>(projections, inputScales, a.qkvzScale, gateZ, rows, t, vectorIndex,
                                             vectorCount);
                        }
                        PrepareGates(ba, inputScales, a.baScale, a.aLog, a.dtBias, gates, beta, t, rows, vectorIndex,
                                     vectorCount);
                    }
                    if (age == 4)
                        ChunkCoefficients(ws + view.gram, gates, beta, ws + view.coefficients, ws + view.decays, rows,
                                          k, v, vectorIndex, vectorCount, activations, ws + view.weighted, {},
                                          peerTasks);
                    if (age == 8 && !stealDequantO)
                        DequantContiguousRows<h, single ? 4 : 2>(ws + view.outAccumulator, ws + view.os, a.oScale,
                                                                 a.attention + 2UL * frame.begin * h, rows, vectorIndex,
                                                                 vectorCount);
                    if (age == 6) {
                        OpenSpatialGate(a.gatedNorm, v);
                        for (uint32_t firstRow = 8 * vectorIndex; firstRow < rows; firstRow += 8 * vectorCount) {
                            uint32_t j = firstRow / 32, r = firstRow % 32,
                                     n = rows - firstRow < 8 ? rows - firstRow : 8;
                            if (!qO)
                                GateRowsSpatial<false>(ws + view.localOutput + 4UL * j * 32 * z,
                                                       ws + view.predictions + 8UL * j * 32 * z, ws + view.decays,
                                                       gateZ, ws + view.gated, ws + view.oq, ws + view.os, j, r, r + n,
                                                       t);
                            else
                                GateRowsSpatial<true>(ws + view.localOutput + 4UL * j * 32 * z,
                                                      ws + view.predictions + 8UL * j * 32 * z, ws + view.decays, gateZ,
                                                      ws + view.gated, ws + view.oq, ws + view.os, j, r, r + n, t);
                        }
                    }
                }
            }
        }
        WindowBarrier();
    }
}
}  // namespace mega_gdn::spatial_batch
