// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Vector gate/normalization/factors, triangular solve, and state endpoint I/O.
#pragma once

#if defined(__DAV_C220_VEC__)
namespace FlashKdaC32StateIO {
__aicore__ inline void InitTranspose128x64Indices(AscendC::LocalTensor<int32_t> indices,
                                                  AscendC::LocalTensor<int32_t> base)
{
    for (uint32_t i = 0; i < 128; ++i) {
        base.SetValue(i, int32_t(i * 64 * sizeof(float)));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    for (uint32_t row = 0; row < 64; ++row) {
        AscendC::Adds(indices[row * 128], base, int32_t(row * sizeof(float)), 128);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void PrepareSeed(GM_ADDR initial, GM_ADDR cache, uint32_t states, bool valueFirst, uint32_t activeAic)
{
    const uint32_t worker = AscendC::GetBlockIdx();
    const uint32_t total = 2 * states;
    if (worker >= total) return;
    const uint32_t lane = worker & 1U, stride = 2 * activeAic;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arena;
    if (valueFirst) {
        pipe.InitBuffer(arena, 160 * 1024);
        auto indices = arena.Get<int32_t>();
        auto in0 = arena.GetWithOffset<float>(8192, 32 * 1024), in1 = arena.GetWithOffset<float>(8192, 64 * 1024);
        auto packed = arena.GetWithOffset<float>(8192, 96 * 1024);
        auto bf0 = arena.GetWithOffset<bfloat16_t>(8192, 128 * 1024),
             bf1 = arena.GetWithOffset<bfloat16_t>(8192, 144 * 1024);
        InitTranspose128x64Indices(indices, arena.GetWithOffset<int32_t>(128, 96 * 1024));
        auto idxU32 = indices.ReinterpretCast<uint32_t>();
        const AscendC::DataCopyParams halfRows{128, 8, 8, 0};
        for (uint32_t task = worker, iter = 0; task < total; task += stride, ++iter) {
            const uint32_t state = task >> 1, s = iter & 1U;
            const bool nextSame = task + 2 * stride < total;
            auto in = s == 0 ? in0 : in1;
            auto bf = s == 0 ? bf0 : bf1;
            AscendC::GlobalTensor<float> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial) + uint64_t(state) * 16384);
            AscendC::GlobalTensor<bfloat16_t> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache) + uint64_t(state) * 16384 +
                                        lane * 8192);
            if (iter >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::DataCopy(in, source[lane * 64], halfRows);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            }
            if (iter > 0) AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(packed, in, idxU32, 0, 8192);
            if (nextSame) {
                if (s == 0)
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (iter >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            }
            AscendC::Cast(bf, packed, AscendC::RoundMode::CAST_RINT, 8192);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            }
            AscendC::DataCopy(destination, bf, 8192);
            if (nextSame) {
                if (s == 0)
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            }
        }
    } else {
        pipe.InitBuffer(arena, 96 * 1024);
        auto in0 = arena.Get<float>(), in1 = arena.GetWithOffset<float>(8192, 32 * 1024);
        auto bf0 = arena.GetWithOffset<bfloat16_t>(8192, 64 * 1024),
             bf1 = arena.GetWithOffset<bfloat16_t>(8192, 80 * 1024);
        for (uint32_t task = worker, iter = 0; task < total; task += stride, ++iter) {
            const uint32_t state = task >> 1, s = iter & 1U;
            const bool nextSame = task + 2 * stride < total;
            auto in = s == 0 ? in0 : in1;
            auto bf = s == 0 ? bf0 : bf1;
            AscendC::GlobalTensor<float> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial) + uint64_t(state) * 16384);
            AscendC::GlobalTensor<bfloat16_t> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache) + uint64_t(state) * 16384 +
                                        lane * 8192);
            if (iter >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::DataCopy(in, source[lane * 8192], 8192);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            }
            if (iter >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            }
            AscendC::Cast(bf, in, AscendC::RoundMode::CAST_RINT, 8192);
            if (nextSame) {
                if (s == 0)
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            }
            AscendC::DataCopy(destination, bf, 8192);
            if (nextSame) {
                if (s == 0)
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void TransposeFinal(GM_ADDR canonical, GM_ADDR final, uint32_t states, uint32_t activeAic)
{
    const uint32_t worker = AscendC::GetBlockIdx();
    const uint32_t total = 2 * states;
    if (worker >= total) return;
    const uint32_t lane = worker & 1U, stride = 2 * activeAic;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 160 * 1024);
    auto indices = arena.Get<int32_t>();
    auto in0 = arena.GetWithOffset<float>(8192, 32 * 1024), in1 = arena.GetWithOffset<float>(8192, 64 * 1024);
    auto out0 = arena.GetWithOffset<float>(8192, 96 * 1024), out1 = arena.GetWithOffset<float>(8192, 128 * 1024);
    InitTranspose128x64Indices(indices, arena.GetWithOffset<int32_t>(128, 96 * 1024));
    auto idxU32 = indices.ReinterpretCast<uint32_t>();
    const AscendC::DataCopyParams halfRows{128, 8, 8, 0};
    for (uint32_t task = worker, iter = 0; task < total; task += stride, ++iter) {
        const uint32_t state = task >> 1, s = iter & 1U;
        const bool nextSame = task + 2 * stride < total;
        auto in = s == 0 ? in0 : in1;
        auto out = s == 0 ? out0 : out1;
        AscendC::GlobalTensor<float> source, destination;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(canonical) + uint64_t(state) * 16384);
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final) + uint64_t(state) * 16384 + lane * 8192);
        if (iter >= 2) {
            if (s == 0)
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            else
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        }
        AscendC::DataCopy(in, source[lane * 64], halfRows);
        if (s == 0) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        }
        if (iter >= 2) {
            if (s == 0)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            else
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        }
        AscendC::Gather(out, in, idxU32, 0, 8192);
        if (nextSame) {
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        }
        if (s == 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
        }
        AscendC::DataCopy(destination, out, 8192);
        if (nextSame) {
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
}  // namespace FlashKdaC32StateIO

namespace KdaForward::Arch22::Chunk32 {

__aicore__ inline void NormalizeQkRows32PreScaled(AscendC::LocalTensor<float> normalized,
                                                  AscendC::LocalTensor<bfloat16_t> raw,
                                                  AscendC::LocalTensor<float> squares, AscendC::LocalTensor<float> rstd,
                                                  AscendC::LocalTensor<float> onesScale,
                                                  AscendC::LocalTensor<float> blocks, float epsilon)
{
    constexpr uint32_t rows = 32, elems = rows * KeyDim;
    AscendC::Cast(normalized, raw, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(squares, normalized, normalized, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams pairs{1, 1, 1, 16, 16, 16};
    AscendC::Add(squares, squares, squares[64], 64, rows, pairs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstd, squares, 64, rows, 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstd, rstd, epsilon, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(rstd, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(rstd, onesScale, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(blocks, rstd, 4, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    AscendC::Mul(normalized, normalized, blocks, 64, rows, scale);
    AscendC::Mul(normalized[64], normalized[64], blocks, 64, rows, scale);
    AscendC::PipeBarrier<PIPE_V>();
}

struct ScoreFactors16 {
    AscendC::LocalTensor<bfloat16_t> qScore;
    AscendC::LocalTensor<bfloat16_t> kScorePlus;
    AscendC::LocalTensor<bfloat16_t> kScoreMinus;
    AscendC::LocalTensor<bfloat16_t> qPlus;
    AscendC::LocalTensor<bfloat16_t> kPlus;
    AscendC::LocalTensor<bfloat16_t> kResidual;
};

template <bool Reverse>
__aicore__ inline void RowVectorSub16(const AscendC::LocalTensor<float> dst, const AscendC::LocalTensor<float> matrix,
                                      const AscendC::LocalTensor<float> vector)
{
    AscendC::BinaryRepeatParams p{
        1, 1, 1, 16, static_cast<uint8_t>(Reverse ? 0 : 16), static_cast<uint8_t>(Reverse ? 16 : 0)};
    if constexpr (Reverse) {
        AscendC::Sub(dst, vector, matrix, 64, 16, p);
        AscendC::Sub(dst[64], vector[64], matrix[64], 64, 16, p);
    } else {
        AscendC::Sub(dst, matrix, vector, 64, 16, p);
        AscendC::Sub(dst[64], matrix[64], vector[64], 64, 16, p);
    }
}

__aicore__ inline float InitHeadGateCache(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR alogAddr,
                                          GM_ADDR dtAddr, uint32_t head, uint32_t heads, float scale = 0.08837890625F)
{
    auto dtCached = ub.GetWithOffset<float>(KeyDim, VUb + 5 * KiB + 256);
    auto betaIdxCached = ub.GetWithOffset<uint32_t>(Chunk, VUb + 5 * KiB + 768);
    auto onesScaleCached = ub.GetWithOffset<float>(Chunk, VUb + 5 * KiB + 896);
    auto aLogTmp = ub.GetWithOffset<float>(8, WorkUb + 1 * KiB);
    AscendC::GlobalTensor<float> ag, dg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alogAddr));
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtAddr));
    AscendC::DataCopy(dtCached, dg[head * KeyDim], KeyDim);
    AscendC::DataCopyExtParams logCopy{1, sizeof(float), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> logPad{true, 0, 7, 0.0F};
    AscendC::DataCopyPad(aLogTmp, ag[head], logCopy, logPad);
    for (uint32_t row = 0; row < Chunk; ++row) {
        betaIdxCached.SetValue(row, (row * heads + head) * sizeof(float));
        onesScaleCached.SetValue(row, row < (Chunk / 2) ? scale : 1.0F);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Exp(aLogTmp, aLogTmp, 1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    const float negEig = -aLogTmp.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    return negEig;
}

template <bool WaitMte3BeforeOut = false>
__aicore__ inline void BuildFactorsExpReuse16PreScaled(
    const AscendC::LocalTensor<float> q, const AscendC::LocalTensor<float> k, const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> anchor, const AscendC::LocalTensor<float> expAnchor, const ScoreFactors16& out,
    const AscendC::LocalTensor<float> exponent, const AscendC::LocalTensor<float> product,
    const AscendC::LocalTensor<float> product2, const AscendC::LocalTensor<float> product3,
    const AscendC::LocalTensor<float> negBetaRows)
{
    constexpr uint32_t rows = Chunk / 2;
    constexpr uint32_t elems = rows * KeyDim;
    const AscendC::BinaryRepeatParams bcastRow{1, 1, 1, 16, 16, 0};
    RowVectorSub16<false>(exponent, prefix, anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::Mul(product2, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (WaitMte3BeforeOut) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Cast(out.kScorePlus, product2, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Mul(q, product, expAnchor, 64, rows, bcastRow);
    AscendC::Mul(q[64], product[64], expAnchor[64], 64, rows, bcastRow);
    AscendC::Mul(product3, product2, expAnchor, 64, rows, bcastRow);
    AscendC::Mul(product3[64], product2[64], expAnchor[64], 64, rows, bcastRow);
    RowVectorSub16<true>(exponent, prefix, anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::Cast(out.qPlus, q, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Mul(product, product3, negBetaRows, 64, rows, {1, 1, 0, 16, 16, 1});
    AscendC::Mul(product[64], product3[64], negBetaRows, 64, rows, {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Mul(product2, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product2, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Mul(q, product2, expAnchor, 64, rows, bcastRow);
    AscendC::Mul(q[64], product2[64], expAnchor[64], 64, rows, bcastRow);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, q, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool Unaligned = false>
__aicore__ inline void PrefetchGateBeta32Fast(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                              AscendC::GlobalTensor<float> g, AscendC::GlobalTensor<float> betaInput,
                                              uint32_t token, uint32_t head, uint32_t heads)
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto betaRaw = ub.GetWithOffset<float>(Chunk * 8, W + 102 * KiB);
    if constexpr (Unaligned) {
        AscendC::DataCopyExtParams betaCopy{1, uint32_t(Chunk * heads * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> betaPad{false, 0, 0, 0.0F};
        AscendC::DataCopyPad(betaRaw, betaInput[uint64_t(token) * heads], betaCopy, betaPad);
    } else {
        AscendC::DataCopy(betaRaw, betaInput[uint64_t(token) * heads], Chunk * heads);
    }
    AscendC::DataCopyParams gateRows{static_cast<uint16_t>(Chunk), 16, static_cast<uint16_t>((heads - 1) * 16), 0};
    AscendC::DataCopy(gate, g[(uint64_t(token) * heads + head) * KeyDim], gateRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
}

template <bool Unaligned = false, bool DeferScoreBarrier = false, bool PrefetchV = false>
__aicore__ inline void PrepareGateAndFactors32Fast(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, AscendC::GlobalTensor<bfloat16_t> q,
    AscendC::GlobalTensor<bfloat16_t> k, AscendC::GlobalTensor<float> g, AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<bfloat16_t> record, uint32_t token, uint32_t head, uint32_t heads, uint32_t bank,
    float lowerBound, float negEig, __gm__ int32_t* scoreEpochPtr, int32_t scoreEpoch, uint32_t validRows = Chunk,
    bool gatePrefetched = false, bool prevMte3Pending = false,
    AscendC::GlobalTensor<bfloat16_t> vg = AscendC::GlobalTensor<bfloat16_t>())
{
    constexpr uint32_t W = WorkUb;
    constexpr uint32_t count = Chunk * KeyDim;
    auto gate = ub.GetWithOffset<float>(count, W + 116 * KiB);
    auto scratch = ub.GetWithOffset<float>(count, StateUb + 4 * KiB + 256);
    auto dtBias = ub.GetWithOffset<float>(KeyDim, VUb + 5 * KiB + 256);
    auto betaIdx = ub.GetWithOffset<uint32_t>(Chunk, VUb + 5 * KiB + 768);
    auto betaScratch = ub.GetWithOffset<float>(Chunk, W + 101 * KiB + 544);
    auto betaRaw = ub.GetWithOffset<float>(Chunk * 8, W + 102 * KiB);
    auto expAnchor = ub.GetWithOffset<float>(KeyDim, W + 106 * KiB + 512);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto beta = ub.GetWithOffset<float>(Chunk, metaOffset);
    auto gamma = ub.GetWithOffset<float>(KeyDim, metaOffset + 128);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    auto raw0 = ub.GetWithOffset<bfloat16_t>(4096, W + 89 * KiB + 256);
    auto rawK0 = ub.GetWithOffset<bfloat16_t>(2048, W + 93 * KiB + 256);
    auto raw1 = ub.GetWithOffset<bfloat16_t>(4096, W + 16 * KiB + 256);
    auto rawK1 = ub.GetWithOffset<bfloat16_t>(2048, W + 20 * KiB + 256);

    if (!gatePrefetched) {
        if (heads == 1) {
            AscendC::DataCopy(beta, betaInput[token], Chunk);
        } else if constexpr (Unaligned) {
            AscendC::DataCopyExtParams betaCopy{1, uint32_t(Chunk * heads * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> betaPad{false, 0, 0, 0.0F};
            AscendC::DataCopyPad(betaRaw, betaInput[uint64_t(token) * heads], betaCopy, betaPad);
        } else {
            AscendC::DataCopy(betaRaw, betaInput[uint64_t(token) * heads], Chunk * heads);
        }
        AscendC::DataCopyParams gateRows{static_cast<uint16_t>(Chunk), 16, static_cast<uint16_t>((heads - 1) * 16), 0};
        AscendC::DataCopy(gate, g[(uint64_t(token) * heads + head) * KeyDim], gateRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    }

    AscendC::DataCopyParams qkRows{static_cast<uint16_t>(Chunk / 2), 8, static_cast<uint16_t>((heads - 1) * 8), 0};
    const uint64_t qkOff0 = (uint64_t(token) * heads + head) * KeyDim;
    const uint64_t qkOff1 = (uint64_t(token + 16) * heads + head) * KeyDim;
    AscendC::DataCopy(raw0, q[qkOff0], qkRows);
    AscendC::DataCopy(rawK0, k[qkOff0], qkRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

    if (gatePrefetched) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    }
    if (heads != 1) {
        AscendC::Gather(beta, betaRaw, betaIdx, 0, Chunk);
    }
    AscendC::Add(gate, gate, dtBias, 64, Chunk, {1, 1, 1, 16, 16, 0});
    AscendC::Add(gate[64], gate[64], dtBias[64], 64, Chunk, {1, 1, 1, 16, 16, 0});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(scratch, gate, negEig, count);
    AscendC::Muls(betaScratch, beta, -1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(scratch, scratch, count);
    AscendC::Exp(betaScratch, betaScratch, Chunk);
    AscendC::Duplicate(gate, lowerBound, count);
    AscendC::Duplicate(beta, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scratch, scratch, 1.0F, count);
    AscendC::Adds(betaScratch, betaScratch, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(gate, gate, scratch, count);
    AscendC::Div(beta, beta, betaScratch, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::DataCopy(raw1, q[qkOff1], qkRows);
    AscendC::DataCopy(rawK1, k[qkOff1], qkRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
    if (validRows < Chunk) {
        AscendC::Duplicate(gate[validRows * KeyDim], 0.0F, (Chunk - validRows) * KeyDim);
        AscendC::PipeBarrier<PIPE_V>();
    }
    // 2-level 8x4 blocked prefix scan with bank-group staggered buffers.
    auto t0 = ub.GetWithOffset<float>(8 * KeyDim, StateUb + 20 * KiB + 512);
    auto t1 = ub.GetWithOffset<float>(8 * KeyDim, StateUb + 24 * KiB + 768);
    auto nb = ub.GetWithOffset<float>(32, W + 104 * KiB);
    auto nbr = ub.GetWithOffset<float>(256, W + 105 * KiB);
    AscendC::Add(gate[1 * KeyDim], gate[1 * KeyDim], gate[0 * KeyDim], uint64_t(64), uint8_t(8), {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[1 * KeyDim + 64], gate[1 * KeyDim + 64], gate[0 * KeyDim + 64], uint64_t(64), uint8_t(8),
                 {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[3 * KeyDim], gate[3 * KeyDim], gate[2 * KeyDim], uint64_t(64), uint8_t(8), {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[3 * KeyDim + 64], gate[3 * KeyDim + 64], gate[2 * KeyDim + 64], uint64_t(64), uint8_t(8),
                 {1, 1, 1, 64, 64, 64});
    AscendC::Muls(nb, beta, -1.0F, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(gate[2 * KeyDim], gate[2 * KeyDim], gate[1 * KeyDim], uint64_t(64), uint8_t(8), {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[2 * KeyDim + 64], gate[2 * KeyDim + 64], gate[1 * KeyDim + 64], uint64_t(64), uint8_t(8),
                 {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[3 * KeyDim], gate[3 * KeyDim], gate[1 * KeyDim], uint64_t(64), uint8_t(8), {1, 1, 1, 64, 64, 64});
    AscendC::Add(gate[3 * KeyDim + 64], gate[3 * KeyDim + 64], gate[1 * KeyDim + 64], uint64_t(64), uint8_t(8),
                 {1, 1, 1, 64, 64, 64});
    AscendC::Brcb(nbr, nb, 4, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Copy(t0.ReinterpretCast<uint32_t>(), gate[3 * KeyDim].ReinterpretCast<uint32_t>(), uint64_t(64),
                  uint8_t(2), {1, 1, 8, 8});
    AscendC::Add(t0[1 * KeyDim], gate[7 * KeyDim], gate[3 * KeyDim], uint64_t(64), uint8_t(7), {1, 1, 1, 16, 64, 64});
    AscendC::Add(t0[1 * KeyDim + 64], gate[7 * KeyDim + 64], gate[3 * KeyDim + 64], uint64_t(64), uint8_t(7),
                 {1, 1, 1, 16, 64, 64});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Copy(t1.ReinterpretCast<uint32_t>(), t0.ReinterpretCast<uint32_t>(), uint64_t(64), uint8_t(4),
                  {1, 1, 8, 8});
    AscendC::Add(t1[2 * KeyDim], t0[2 * KeyDim], t0, uint64_t(64), uint8_t(12), {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(t1[4 * KeyDim], t1[4 * KeyDim], t1, uint64_t(64), uint8_t(8), {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(gate[4 * KeyDim], gate[4 * KeyDim], t1, uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Add(gate[4 * KeyDim + 64], gate[4 * KeyDim + 64], t1[64], uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Add(gate[5 * KeyDim], gate[5 * KeyDim], t1, uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Add(gate[5 * KeyDim + 64], gate[5 * KeyDim + 64], t1[64], uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Add(gate[6 * KeyDim], gate[6 * KeyDim], t1, uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Add(gate[6 * KeyDim + 64], gate[6 * KeyDim + 64], t1[64], uint64_t(64), uint8_t(7), {1, 1, 1, 64, 64, 16});
    AscendC::Copy(gate[7 * KeyDim].ReinterpretCast<uint32_t>(), t1[1 * KeyDim].ReinterpretCast<uint32_t>(),
                  uint64_t(64), uint8_t(7), {1, 1, 64, 16});
    AscendC::Copy(gate[7 * KeyDim + 64].ReinterpretCast<uint32_t>(), t1[1 * KeyDim + 64].ReinterpretCast<uint32_t>(),
                  uint64_t(64), uint8_t(7), {1, 1, 64, 16});
    AscendC::Muls(anchor, t1[7 * KeyDim], 0.5F, KeyDim);
    AscendC::Exp(gamma, t1[7 * KeyDim], KeyDim);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (PrefetchV) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::DataCopyParams vcp{static_cast<uint16_t>(Chunk), 8, static_cast<uint16_t>((heads - 1) * 8), 0};
        AscendC::DataCopy(ub.GetWithOffset<bfloat16_t>(4096, StateUb + 20 * KiB + 512),
                          vg[(uint64_t(token) * heads + head) * KeyDim], vcp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
    }

    auto qNorm = ub.GetWithOffset<float>(Chunk * KeyDim, W + 32 * KiB);
    auto kNorm = ub.GetWithOffset<float>((Chunk / 2) * KeyDim, W + 40 * KiB);
    ScoreFactors16 factors{
        ub.GetWithOffset<bfloat16_t>(2048, W + 48 * KiB + 256), ub.GetWithOffset<bfloat16_t>(2048, W + 52 * KiB + 256),
        ub.GetWithOffset<bfloat16_t>(2048, W + 56 * KiB + 256), ub.GetWithOffset<bfloat16_t>(2048, W + 60 * KiB + 256),
        ub.GetWithOffset<bfloat16_t>(2048, W + 64 * KiB + 256), ub.GetWithOffset<bfloat16_t>(2048, W + 68 * KiB + 256),
    };
    auto exponent = ub.GetWithOffset<float>(2048, W + 72 * KiB + 512);
    auto product = ub.GetWithOffset<float>(2048, W + 80 * KiB + 768);
    auto squares = ub.GetWithOffset<float>(4096, StateUb + 4 * KiB + 256);
    auto product2 = ub.GetWithOffset<float>(2048, StateUb + 4 * KiB + 256);
    auto product3 = ub.GetWithOffset<float>(2048, W + 768);
    auto rstd = ub.GetWithOffset<float>(64, W + 100 * KiB);
    auto onesScale = ub.GetWithOffset<float>(Chunk, VUb + 5 * KiB + 896);
    auto blocks = ub.GetWithOffset<float>(256, W + 100 * KiB + 512);
    constexpr uint32_t half = PHalfBytes / sizeof(bfloat16_t);

    AscendC::Exp(expAnchor, anchor, KeyDim);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
    NormalizeQkRows32PreScaled(qNorm, raw0, squares, rstd, onesScale, blocks, 1.0e-6F);
    if (prevMte3Pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }
    auto negBetaRows0 = ub.GetWithOffset<float>(128, W + 105 * KiB);
    BuildFactorsExpReuse16PreScaled<false>(qNorm, kNorm, gate, anchor, expAnchor, factors, exponent, product, product2,
                                           product3, negBetaRows0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[QscoreP / 2], factors.qScore, half);
    AscendC::DataCopy(record[KscorePlusP / 2], factors.kScorePlus, half);
    AscendC::DataCopy(record[KscoreMinusP / 2], factors.kScoreMinus, half);
    AscendC::DataCopy(record[QplusP / 2], factors.qPlus, half);
    AscendC::DataCopy(record[KplusP / 2], factors.kPlus, half);
    AscendC::DataCopy(record[KresP / 2], factors.kResidual, half);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
    NormalizeQkRows32PreScaled(qNorm, raw1, squares, rstd, onesScale, blocks, 1.0e-6F);
    auto negBetaRows1 = ub.GetWithOffset<float>(128, W + 105 * KiB + 512);
    BuildFactorsExpReuse16PreScaled<true>(qNorm, kNorm, gate[16 * KeyDim], anchor, expAnchor, factors, exponent,
                                          product, product2, product3, negBetaRows1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[(QscoreP / 2) + half], factors.qScore, half);
    AscendC::DataCopy(record[(KscorePlusP / 2) + half], factors.kScorePlus, half);
    AscendC::DataCopy(record[(KscoreMinusP / 2) + half], factors.kScoreMinus, half);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    if constexpr (!DeferScoreBarrier) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WriteGmByPassDCache<int32_t>(scoreEpochPtr, scoreEpoch);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::DataCopy(record[(QplusP / 2) + half], factors.qPlus, half);
    AscendC::DataCopy(record[(KplusP / 2) + half], factors.kPlus, half);
    AscendC::DataCopy(record[(KresP / 2) + half], factors.kResidual, half);
    if constexpr (DeferScoreBarrier) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
    }
}

__aicore__ inline void InvertUnitLower32(AscendC::LocalTensor<float> inverse,
                                         AscendC::LocalTensor<float> negativeLowerByColumn,
                                         AscendC::LocalTensor<float> coefficients, AscendC::LocalTensor<float> rowCopy)
{
    (void)negativeLowerByColumn;
    (void)rowCopy;
    for (uint32_t k = 0; k + 1 < Chunk; ++k) {
        const uint32_t first = k + 1;
        const uint32_t remaining = Chunk - first;
        AscendC::BinaryRepeatParams update{1, 1, 0, 4, 0, 1};
        AscendC::MulAddDst(inverse[first * Chunk], inverse[k * Chunk], coefficients[k * Chunk * 8 + first * 8], Chunk,
                           remaining, update);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void InitSolveTables(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub)
{
    auto gatherIdx = ub.GetWithOffset<int32_t>(Chunk * Chunk, VUb);
    auto lowerTri = ub.GetWithOffset<uint32_t>(Chunk, VUb + 4 * KiB);
    auto strictLowerCol = ub.GetWithOffset<uint32_t>(Chunk, VUb + 4 * KiB + 128);
    auto nonDiag = ub.GetWithOffset<uint32_t>(Chunk, VUb + 4 * KiB + 256);
    auto zeros8 = ub.GetWithOffset<float>(8, VUb + 4 * KiB + 384);
    auto ones8 = ub.GetWithOffset<float>(8, VUb + 4 * KiB + 416);
    auto base = ub.GetWithOffset<int32_t>(Chunk, WorkUb);
    for (uint32_t i = 0; i < Chunk; ++i) {
        base.SetValue(i, static_cast<int32_t>(i * Chunk * sizeof(float)));
        lowerTri.SetValue(i, i + 1 == Chunk ? 0xffffffffU : ((1U << (i + 1)) - 1U));
        strictLowerCol.SetValue(i, i + 1 == Chunk ? 0U : ~((1U << (i + 1)) - 1U));
        nonDiag.SetValue(i, ~(1U << i));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    for (uint32_t col = 0; col < Chunk; ++col) {
        AscendC::Adds(gatherIdx[col * Chunk], base, static_cast<int32_t>(col * sizeof(float)), Chunk);
    }
    AscendC::Duplicate(zeros8, 0.0F, 8);
    AscendC::Duplicate(ones8, 1.0F, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool ScoreEventSet = false>
__aicore__ inline void SolveScore32Fast(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                        AscendC::LocalTensor<float> score, AscendC::LocalTensor<float> beta,
                                        AscendC::LocalTensor<float> inverse,
                                        AscendC::LocalTensor<float> negativeLowerByColumn,
                                        AscendC::LocalTensor<float> coefficients, AscendC::LocalTensor<float> rowCopy,
                                        AscendC::LocalTensor<float> tmpA, AscendC::LocalTensor<float> gathered,
                                        AscendC::LocalTensor<float> negativeBeta, AscendC::LocalTensor<bfloat16_t> mOut,
                                        AscendC::LocalTensor<bfloat16_t> aOut)
{
    auto gatherIdx = ub.GetWithOffset<uint32_t>(Chunk * Chunk, VUb);
    auto lowerTri = ub.GetWithOffset<uint8_t>(128, VUb + 4 * KiB);
    auto strictLowerCol = ub.GetWithOffset<uint8_t>(128, VUb + 4 * KiB + 128);
    auto nonDiag = ub.GetWithOffset<uint8_t>(128, VUb + 4 * KiB + 256);
    auto zeros8 = ub.GetWithOffset<float>(8, VUb + 4 * KiB + 384);
    auto ones8 = ub.GetWithOffset<float>(8, VUb + 4 * KiB + 416);
    if constexpr (!ScoreEventSet) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    }
    AscendC::Muls(negativeBeta, beta, -1.0F, Chunk);
    AscendC::Duplicate(negativeLowerByColumn, 0.0F, Chunk * Chunk);
    AscendC::SetCmpMask(ones8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint8_t, AscendC::MaskMode::COUNTER>(0, Chunk * Chunk);
    AscendC::Select(inverse, nonDiag, negativeLowerByColumn, uint8_t(1), AscendC::BinaryRepeatParams{});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetCmpMask(zeros8);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(tmpA, lowerTri, score[Chunk * Chunk], uint8_t(1), AscendC::BinaryRepeatParams{});
    AscendC::Select(coefficients, lowerTri, score, uint8_t(1), AscendC::BinaryRepeatParams{});
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(aOut, tmpA, AscendC::RoundMode::CAST_RINT, Chunk * Chunk);
    AscendC::Gather(gathered, coefficients, gatherIdx, 0, Chunk * Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmpA, gathered, negativeBeta, Chunk, Chunk, {1, 1, 1, 4, 4, 0});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint8_t, AscendC::MaskMode::COUNTER>(0, Chunk * Chunk);
    AscendC::Select(negativeLowerByColumn, strictLowerCol, tmpA, uint8_t(1), AscendC::BinaryRepeatParams{});
    AscendC::ResetMask();
    AscendC::SetMaskNorm();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(coefficients, negativeLowerByColumn, 4 * (Chunk - 1), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    InvertUnitLower32(inverse, negativeLowerByColumn, coefficients, rowCopy);
    AscendC::Cast(mOut, inverse, AscendC::RoundMode::CAST_RINT, Chunk * Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}
}  // namespace KdaForward::Arch22::Chunk32

namespace KdaForward::Arch22::Chunk32::PersistentCommon {
template <class T>
__aicore__ inline void PackRows(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR input, GM_ADDR destination,
                                const Job& job, uint32_t realHeads)
{
    auto tile = ub.GetWithOffset<T>(32 * 128, WorkUb);
    AscendC::GlobalTensor<T> source, target;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination));
    AscendC::Duplicate(tile, static_cast<T>(0), 32 * 128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::DataCopyExtParams copy{uint16_t(job.rows), uint32_t(128 * sizeof(T)),
                                    uint32_t((realHeads - 1) * 128 * sizeof(T)), 0, 0};
    AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
    AscendC::DataCopyPad(tile, source[(uint64_t(job.token) * realHeads + job.head) * 128], copy, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::DataCopy(target, tile, 32 * 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
}

__aicore__ inline void PackRawTail(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                   GM_ADDR g, GM_ADDR beta, GM_ADDR record, const Job& job, uint32_t realHeads)
{
    PackRows<bfloat16_t>(ub, q, record + RawQ, job, realHeads);
    PackRows<bfloat16_t>(ub, k, record + RawK, job, realHeads);
    PackRows<bfloat16_t>(ub, v, record + RawV, job, realHeads);
    PackRows<float>(ub, g, record + RawG, job, realHeads);
    auto raw = ub.GetWithOffset<float>(32 * realHeads, WorkUb + 16 * KiB);
    auto index = ub.GetWithOffset<uint32_t>(32, WorkUb + 18 * KiB);
    auto packed = ub.GetWithOffset<float>(32, WorkUb + 20 * KiB);
    AscendC::Duplicate(raw, 0.0F, 32 * realHeads);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::GlobalTensor<float> source, target;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(record + RawBeta));
    AscendC::DataCopyExtParams copy{1, uint32_t(job.rows * realHeads * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad{true, 0, uint8_t((8 - (job.rows * realHeads) % 8) % 8), 0.0F};
    AscendC::DataCopyPad(raw, source[uint64_t(job.token) * realHeads], copy, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for (uint32_t row = 0; row < 32; ++row) index.SetValue(row, (row * realHeads + job.head) * sizeof(float));
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::Gather(packed, raw, index, 0, 32);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(target, packed, 32);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

__aicore__ inline void ExportCanonical(GM_ADDR canonical, GM_ADDR final, GM_ADDR config, uint32_t realHeads,
                                       uint32_t activeAic, GM_ADDR ckptOffsets = nullptr)
{
    const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    const auto* offsets = reinterpret_cast<const __gm__ int64_t*>(ckptOffsets);
    const uint32_t states = uint32_t(packet->sequences) * realHeads, worker = AscendC::GetBlockIdx();
    const uint32_t total = 2 * states;
    if (worker >= total) return;
    const uint32_t lane = worker & 1U, stride = 2 * activeAic;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arena;
    uint32_t emitted = 0;
    if (packet->state.valueFirst) {
        pipe.InitBuffer(arena, 160 * KiB);
        auto indices = arena.Get<int32_t>();
        auto bf0 = arena.GetWithOffset<bfloat16_t>(8192, 32 * KiB),
             bf1 = arena.GetWithOffset<bfloat16_t>(8192, 48 * KiB);
        auto fp = arena.GetWithOffset<float>(8192, 64 * KiB);
        auto out0 = arena.GetWithOffset<float>(8192, 96 * KiB), out1 = arena.GetWithOffset<float>(8192, 128 * KiB);
        FlashKdaC32StateIO::InitTranspose128x64Indices(indices, arena.GetWithOffset<int32_t>(128, 64 * KiB));
        auto idxU32 = indices.ReinterpretCast<uint32_t>();
        const AscendC::DataCopyParams halfRows{128, 4, 4, 0};
        for (uint32_t task = worker; task < total; task += stride) {
            const uint32_t state = task >> 1;
            if (offsets != nullptr && offsets[state / realHeads] <= 0) continue;
            const uint32_t s = emitted & 1U;
            auto bf = s == 0 ? bf0 : bf1;
            auto out = s == 0 ? out0 : out1;
            AscendC::GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(canonical) + uint64_t(state) * 16384);
            AscendC::GlobalTensor<float> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final) + uint64_t(state) * 16384 + lane * 8192);
            if (emitted >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::DataCopy(bf, source[lane * 64], halfRows);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            }
            if (emitted > 0) AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(fp, bf, AscendC::RoundMode::CAST_NONE, 8192);
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::PipeBarrier<PIPE_V>();
            if (emitted >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            }
            AscendC::Gather(out, fp, idxU32, 0, 8192);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            }
            AscendC::DataCopy(destination, out, 8192);
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            ++emitted;
        }
    } else {
        pipe.InitBuffer(arena, 96 * KiB);
        auto bf0 = arena.Get<bfloat16_t>(), bf1 = arena.GetWithOffset<bfloat16_t>(8192, 16 * KiB);
        auto out0 = arena.GetWithOffset<float>(8192, 32 * KiB), out1 = arena.GetWithOffset<float>(8192, 64 * KiB);
        for (uint32_t task = worker; task < total; task += stride) {
            const uint32_t state = task >> 1;
            if (offsets != nullptr && offsets[state / realHeads] <= 0) continue;
            const uint32_t s = emitted & 1U;
            auto bf = s == 0 ? bf0 : bf1;
            auto out = s == 0 ? out0 : out1;
            AscendC::GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(canonical) + uint64_t(state) * 16384);
            AscendC::GlobalTensor<float> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final) + uint64_t(state) * 16384 + lane * 8192);
            if (emitted >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::DataCopy(bf, source[lane * 8192], 8192);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            }
            if (emitted >= 2) {
                if (s == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            }
            AscendC::Cast(out, bf, AscendC::RoundMode::CAST_NONE, 8192);
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            if (s == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            }
            AscendC::DataCopy(destination, out, 8192);
            if (s == 0)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            else
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            ++emitted;
        }
    }
    if (emitted >= 1) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    if (emitted >= 2) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }
    if (emitted > 0) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
}  // namespace KdaForward::Arch22::Chunk32::PersistentCommon
#endif
