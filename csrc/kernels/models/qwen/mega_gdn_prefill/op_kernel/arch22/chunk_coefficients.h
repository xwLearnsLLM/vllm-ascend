// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "prepare_activations.h"
#include "../block_tiling.h"

namespace mega_gdn {
template <uint32_t scratch = 120 * 1024>
__aicore__ inline void StoreBfTile(GM_ADDR target, uint32_t offset, LocalTensor<float> value, uint32_t count)
{
    auto rounded = UbTensor<bfloat16_t>(scratch, count);
    Cast(rounded, value, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(target)[offset], rounded, count);
    WaitPipe<HardEvent::MTE3_V>();
}

template <bool compact = false>
__aicore__ inline void ChunkCoefficients(GM_ADDR gram, GM_ADDR logDecay, GM_ADDR beta, GM_ADDR coeff, GM_ADDR ep,
                                         uint32_t rows, uint32_t k, uint32_t v, uint32_t worker, uint32_t workers,
                                         GM_ADDR qkv, GM_ADDR weighted, ChunkRows map = {},
                                         uint32_t limit = 0xffffffffU)
{
    constexpr uint32_t b = kChunkRows;
    // The state owner keeps its four FP32 state slices in UB [64,192) KiB.
    // Compact storage reuses KK after Gather, and the column broadcasts after the solve.
    auto kk = UbTensor<float>(0, b * b), qk = UbTensor<float>(4096, b * b);
    auto a = UbTensor<float>(compact ? 8192 : 12288, b * b);
    auto prefix = UbTensor<float>(compact ? 12288 : 24576, b), negative = UbTensor<float>(compact ? 12416 : 24704, b);
    auto factors = UbTensor<float>(compact ? 12544 : 24832, 2 * b);
    auto matrixDecay = UbTensor<float>(compact ? 28 * 1024 : 40 * 1024, b * b);
    auto prefixBlocks = UbTensor<float>(compact ? 13 * 1024 : 44 * 1024, 8 * b);
    auto betaBlocks = UbTensor<float>(compact ? 14 * 1024 : 45 * 1024, 8 * b);
    auto headBeta = UbTensor<float>(compact ? 15 * 1024 : 46 * 1024, b);
    auto transpose = UbTensor<uint32_t>(compact ? 20 * 1024 : 32768, b * b);
    auto lower = UbTensor<float>(compact ? 16 * 1024 : 53 * 1024, b * b);

    auto identity = UbTensor<float>(compact ? 24 * 1024 : 172 * 1024, b * b);
    Duplicate(identity, 0.0f, b * b);
    WaitPipe<HardEvent::V_S>();
    for (uint32_t row = 0; row < b; ++row) identity.SetValue(row * b + row, 1.0f);
    WaitPipe<HardEvent::S_V>();
    Duplicate(lower, 0.0f, b * b);
    for (uint32_t r = 0; r < b; ++r) {
        Duplicate(lower[r * b], 1.0f, r + 1);
    }
    for (uint32_t col = 0; col < b; ++col) transpose.SetValue(col, col * b * sizeof(float));
    WaitPipe<HardEvent::S_V>();
    for (uint32_t row = 1; row < b; ++row) {
        Adds(transpose[row * b].ReinterpretCast<int32_t>(), transpose.ReinterpretCast<int32_t>(),
             static_cast<int32_t>(row * sizeof(float)), b);
    }
    PipeBarrier<PIPE_V>();
    const uint32_t tasks = ((rows + b - 1) / b) * v;
    const uint32_t end = tasks < limit ? tasks : limit;
    if constexpr (!compact) {
        const uint32_t ratio = v / k;
        if ((ratio % 2U == 0) && (end % 2U == 0)) {
            constexpr uint32_t kb = 1024;
            // Two sibling V-heads share the exact same keyHead (kk, qk, qkv loaded once per pair)
            // and run their 31-step triangular solves back-to-back per barrier to halve PIPE_V stalls.
            auto kkS = UbTensor<float>(0, b * b);
            auto qkS = UbTensor<float>(4 * kb, b * b);
            auto srcS = UbTensor<bfloat16_t>(8 * kb, b * kHeadDim);
            auto prefixP = UbTensor<float>(16 * kb, 2 * b);
            auto negP = UbTensor<float>(16 * kb + 256, 2 * b);
            auto factorsP = UbTensor<float>(16 * kb + 512, 4 * b);
            auto betaP = UbTensor<float>(17 * kb, 2 * b);
            auto prefixBlocks0 = UbTensor<float>(18 * kb, 8 * b);
            auto prefixBlocks1 = UbTensor<float>(19 * kb, 8 * b);
            auto betaBlocks0 = UbTensor<float>(20 * kb, 8 * b);
            auto betaBlocks1 = UbTensor<float>(21 * kb, 8 * b);
            auto aP = UbTensor<float>(24 * kb, 2 * b * b);
            auto mdP = UbTensor<float>(32 * kb, 2 * b * b);
            auto qkP = UbTensor<float>(40 * kb, 2 * b * b);
            auto kkP = UbTensor<float>(48 * kb, 2 * b * b);
            auto invP = UbTensor<float>(56 * kb, 2 * b * b);
            auto cols0 = UbTensor<float>(64 * kb, b * b * 8);
            auto cols1 = UbTensor<float>(96 * kb, b * b * 8);
            auto coeffBfP = UbTensor<bfloat16_t>(128 * kb, 2 * b * b);
            auto aBfP = UbTensor<bfloat16_t>(132 * kb, 2 * b * b);
            auto keyBfP = UbTensor<bfloat16_t>(136 * kb, 2 * b * kHeadDim);
            auto keyF = UbTensor<float>(152 * kb, b * kHeadDim);
            auto bcF = UbTensor<float>(168 * kb, 8 * b);
            auto idP = UbTensor<float>(172 * kb, b * b);
            auto lowerP = UbTensor<float>(176 * kb, b * b);
            auto transP = UbTensor<uint32_t>(180 * kb, b * b);
            // Copy initialized constants into high UB [172..184) KiB (identity is already at 172 KiB).
            Adds(lowerP, lower, 0.0f, b * b);
            Adds(transP.ReinterpretCast<int32_t>(), transpose.ReinterpretCast<int32_t>(), 0, b * b);
            PipeBarrier<PIPE_V>();
            const uint32_t pairs = end / 2U;
            const uint32_t c = (2 * k + v) * kHeadDim;
            for (uint32_t pair = worker; pair < pairs; pair += workers) {
                if (pair > worker) {
                    WaitPipe<HardEvent::V_MTE2>();
                    WaitPipe<HardEvent::MTE3_V>();
                }
                const uint32_t task0 = pair * 2U;
                const uint32_t chunk = task0 / v, head0 = task0 % v, keyHead = head0 / ratio;
                const uint32_t valid = map.Valid(chunk * b, rows);
                const uint32_t gramOffset = 2 * (chunk * k + keyHead) * b * b;
                const uint32_t size = valid * kHeadDim;
                DataCopy(kkS, GlobalView<float>(gram)[gramOffset], b * b);
                DataCopy(qkS, GlobalView<float>(gram)[gramOffset + b * b], b * b);
                DataCopy(prefixP, GlobalView<float>(logDecay)[task0 * b], 2 * b);
                DataCopy(betaP, GlobalView<float>(beta)[task0 * b], 2 * b);
                DataCopy(srcS, GlobalView<bfloat16_t>(qkv)[chunk * b * c + 2 * keyHead * b * kHeadDim], size);
                WaitPipe<HardEvent::MTE2_V>();
                Muls(betaP, betaP, -1.0f, 2 * b);
                WaitPipe<HardEvent::MTE2_S>();
                const float sum0 = prefixP.GetValue(valid - 1);
                const float sum1 = prefixP.GetValue(b + valid - 1);
                Duplicate(factorsP, 0.0f, 4 * b);
                Muls(negP, prefixP, -1.0f, 2 * b);
                PipeBarrier<PIPE_V>();
                Exp(factorsP, prefixP, valid);
                Exp(factorsP[2 * b], prefixP[b], valid);
                Adds(factorsP[b], negP, sum0, valid);
                Adds(factorsP[3 * b], negP[b], sum1, valid);
                PipeBarrier<PIPE_V>();
                Exp(factorsP[b], factorsP[b], valid);
                Exp(factorsP[3 * b], factorsP[3 * b], valid);
                Brcb(prefixBlocks0, prefixP, b / 8, {1, 8});
                Brcb(prefixBlocks1, prefixP[b], b / 8, {1, 8});
                Brcb(betaBlocks0, betaP, b / 8, {1, 8});
                Brcb(betaBlocks1, betaP[b], b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(mdP, prefixBlocks0, prefixP, b, valid, {1, 0, 1, 4, 1, 0});
                Sub(mdP[b * b], prefixBlocks1, prefixP[b], b, valid, {1, 0, 1, 4, 1, 0});
                PipeBarrier<PIPE_V>();
                Mins(mdP, mdP, 0.0f, b * valid);
                Mins(mdP[b * b], mdP[b * b], 0.0f, b * valid);
                PipeBarrier<PIPE_V>();
                Exp(mdP, mdP, b * valid);
                Exp(mdP[b * b], mdP[b * b], b * valid);
                PipeBarrier<PIPE_V>();
                Mul(qkP, qkS, mdP, b * valid);
                Mul(qkP[b * b], qkS, mdP[b * b], b * valid);
                Mul(mdP, mdP, betaBlocks0, b, valid, {1, 1, 0, 4, 4, 1});
                Mul(mdP[b * b], mdP[b * b], betaBlocks1, b, valid, {1, 1, 0, 4, 4, 1});
                PipeBarrier<PIPE_V>();
                Mul(kkP, kkS, mdP, b * valid);
                Mul(kkP[b * b], kkS, mdP[b * b], b * valid);
                PipeBarrier<PIPE_V>();
                Mul(aP, qkP, lowerP, b * b);
                Mul(aP[b * b], qkP[b * b], lowerP, b * b);
                Gather(qkP, kkP, transP, 0, b * b);
                Gather(qkP[b * b], kkP[b * b], transP, 0, b * b);
                Adds(invP, idP, 0.0f, b * b);
                Adds(invP[b * b], idP, 0.0f, b * b);
                PipeBarrier<PIPE_V>();
                Brcb(cols0, qkP, b * b / 8, {1, 8});
                Brcb(cols1, qkP[b * b], b * b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 1; i < valid; ++i) {
                    MulAddDst(invP[i * b], invP[(i - 1) * b], cols0[((i - 1) * b + i) * 8], b, valid - i,
                              {1, 1, 0, 4, 0, 1});
                    MulAddDst(invP[b * b + i * b], invP[b * b + (i - 1) * b], cols1[((i - 1) * b + i) * 8], b,
                              valid - i, {1, 1, 0, 4, 0, 1});
                    PipeBarrier<PIPE_V>();
                }
                auto w = weighted + 2 * chunk * v * b * (b + kHeadDim);
                Cast(coeffBfP, invP, RoundMode::CAST_RINT, 2 * b * b);
                Cast(aBfP, aP, RoundMode::CAST_RINT, 2 * b * b);
                WaitPipe<HardEvent::V_MTE3>();
                DataCopy(GlobalView<bfloat16_t>(coeff)[task0 * b * b], coeffBfP, 2 * b * b);
                DataCopy(GlobalView<bfloat16_t>(w)[head0 * b * b], aBfP, 2 * b * b);
                DataCopy(GlobalView<float>(ep)[2 * task0 * b], factorsP, 4 * b);
                // Scale shared key for both heads while coeff/a/ep MTE3 stores drain.
                Cast(keyF, srcS, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                RowProduct(keyF, keyF, factorsP[b], bcF, valid);
                Cast(keyBfP, keyF, RoundMode::CAST_RINT, size);
                PipeBarrier<PIPE_V>();
                Cast(keyF, srcS, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                RowProduct(keyF, keyF, factorsP[3 * b], bcF, valid);
                Cast(keyBfP[b * kHeadDim], keyF, RoundMode::CAST_RINT, size);
                WaitPipe<HardEvent::V_MTE3>();
                if (valid == b) {
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head0 * b * kHeadDim], keyBfP, 2 * size);
                } else {
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head0 * b * kHeadDim], keyBfP, size);
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[(head0 + 1) * b * kHeadDim],
                             keyBfP[b * kHeadDim], size);
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        } else if ((ratio == 3U) && (end % 3U == 0)) {
            constexpr uint32_t kb = 1024;
            // For 27B (V/K = 3), three sibling V-heads share the exact same keyHead (kk, qk, qkv loaded once
            // per 3-head group = -67% MTE2 loads). Heads 0 & 1 run paired; head 2 reuses the loaded key/Gram.
            auto kkS = UbTensor<float>(0, b * b);
            auto qkS = UbTensor<float>(4 * kb, b * b);
            auto srcS = UbTensor<bfloat16_t>(8 * kb, b * kHeadDim);
            auto prefixP = UbTensor<float>(16 * kb, 3 * b);
            auto negP = UbTensor<float>(16 * kb + 384, 3 * b);
            auto factorsP = UbTensor<float>(16 * kb + 768, 6 * b);
            auto betaP = UbTensor<float>(17 * kb + 512, 3 * b);
            auto prefixBlocks0 = UbTensor<float>(18 * kb, 8 * b);
            auto prefixBlocks1 = UbTensor<float>(19 * kb, 8 * b);
            auto betaBlocks0 = UbTensor<float>(20 * kb, 8 * b);
            auto betaBlocks1 = UbTensor<float>(21 * kb, 8 * b);
            auto aP = UbTensor<float>(24 * kb, 2 * b * b);
            auto mdP = UbTensor<float>(32 * kb, 2 * b * b);
            auto qkP = UbTensor<float>(40 * kb, 2 * b * b);
            auto kkP = UbTensor<float>(48 * kb, 2 * b * b);
            auto invP = UbTensor<float>(56 * kb, 2 * b * b);
            auto cols0 = UbTensor<float>(64 * kb, b * b * 8);
            auto cols1 = UbTensor<float>(96 * kb, b * b * 8);
            auto coeffBfP = UbTensor<bfloat16_t>(128 * kb, 2 * b * b);
            auto aBfP = UbTensor<bfloat16_t>(132 * kb, 2 * b * b);
            auto keyBfP = UbTensor<bfloat16_t>(136 * kb, 2 * b * kHeadDim);
            auto keyF = UbTensor<float>(152 * kb, b * kHeadDim);
            auto bcF = UbTensor<float>(168 * kb, 8 * b);
            auto idP = UbTensor<float>(172 * kb, b * b);
            auto lowerP = UbTensor<float>(176 * kb, b * b);
            auto transP = UbTensor<uint32_t>(180 * kb, b * b);
            Adds(lowerP, lower, 0.0f, b * b);
            Adds(transP.ReinterpretCast<int32_t>(), transpose.ReinterpretCast<int32_t>(), 0, b * b);
            PipeBarrier<PIPE_V>();
            const uint32_t groups = end / 3U;
            const uint32_t c = (2 * k + v) * kHeadDim;
            for (uint32_t g = worker; g < groups; g += workers) {
                if (g > worker) {
                    WaitPipe<HardEvent::V_MTE2>();
                    WaitPipe<HardEvent::MTE3_V>();
                }
                const uint32_t task0 = g * 3U;
                const uint32_t chunk = task0 / v, head0 = task0 % v, keyHead = head0 / 3U;
                const uint32_t valid = map.Valid(chunk * b, rows);
                const uint32_t gramOffset = 2 * (chunk * k + keyHead) * b * b;
                const uint32_t size = valid * kHeadDim;
                DataCopy(kkS, GlobalView<float>(gram)[gramOffset], b * b);
                DataCopy(qkS, GlobalView<float>(gram)[gramOffset + b * b], b * b);
                DataCopy(prefixP, GlobalView<float>(logDecay)[task0 * b], 3 * b);
                DataCopy(betaP, GlobalView<float>(beta)[task0 * b], 3 * b);
                DataCopy(srcS, GlobalView<bfloat16_t>(qkv)[chunk * b * c + 2 * keyHead * b * kHeadDim], size);
                WaitPipe<HardEvent::MTE2_V>();
                Muls(betaP, betaP, -1.0f, 3 * b);
                WaitPipe<HardEvent::MTE2_S>();
                const float sum0 = prefixP.GetValue(valid - 1);
                const float sum1 = prefixP.GetValue(b + valid - 1);
                const float sum2 = prefixP.GetValue(2 * b + valid - 1);
                Duplicate(factorsP, 0.0f, 6 * b);
                Muls(negP, prefixP, -1.0f, 3 * b);
                PipeBarrier<PIPE_V>();
                Exp(factorsP, prefixP, valid);
                Exp(factorsP[2 * b], prefixP[b], valid);
                Exp(factorsP[4 * b], prefixP[2 * b], valid);
                Adds(factorsP[b], negP, sum0, valid);
                Adds(factorsP[3 * b], negP[b], sum1, valid);
                Adds(factorsP[5 * b], negP[2 * b], sum2, valid);
                PipeBarrier<PIPE_V>();
                Exp(factorsP[b], factorsP[b], valid);
                Exp(factorsP[3 * b], factorsP[3 * b], valid);
                Exp(factorsP[5 * b], factorsP[5 * b], valid);
                // Heads 0 & 1 paired.
                Brcb(prefixBlocks0, prefixP, b / 8, {1, 8});
                Brcb(prefixBlocks1, prefixP[b], b / 8, {1, 8});
                Brcb(betaBlocks0, betaP, b / 8, {1, 8});
                Brcb(betaBlocks1, betaP[b], b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(mdP, prefixBlocks0, prefixP, b, valid, {1, 0, 1, 4, 1, 0});
                Sub(mdP[b * b], prefixBlocks1, prefixP[b], b, valid, {1, 0, 1, 4, 1, 0});
                PipeBarrier<PIPE_V>();
                Mins(mdP, mdP, 0.0f, b * valid);
                Mins(mdP[b * b], mdP[b * b], 0.0f, b * valid);
                PipeBarrier<PIPE_V>();
                Exp(mdP, mdP, b * valid);
                Exp(mdP[b * b], mdP[b * b], b * valid);
                PipeBarrier<PIPE_V>();
                Mul(qkP, qkS, mdP, b * valid);
                Mul(qkP[b * b], qkS, mdP[b * b], b * valid);
                Mul(mdP, mdP, betaBlocks0, b, valid, {1, 1, 0, 4, 4, 1});
                Mul(mdP[b * b], mdP[b * b], betaBlocks1, b, valid, {1, 1, 0, 4, 4, 1});
                PipeBarrier<PIPE_V>();
                Mul(kkP, kkS, mdP, b * valid);
                Mul(kkP[b * b], kkS, mdP[b * b], b * valid);
                PipeBarrier<PIPE_V>();
                Mul(aP, qkP, lowerP, b * b);
                Mul(aP[b * b], qkP[b * b], lowerP, b * b);
                Gather(qkP, kkP, transP, 0, b * b);
                Gather(qkP[b * b], kkP[b * b], transP, 0, b * b);
                Adds(invP, idP, 0.0f, b * b);
                Adds(invP[b * b], idP, 0.0f, b * b);
                PipeBarrier<PIPE_V>();
                Brcb(cols0, qkP, b * b / 8, {1, 8});
                Brcb(cols1, qkP[b * b], b * b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 1; i < valid; ++i) {
                    MulAddDst(invP[i * b], invP[(i - 1) * b], cols0[((i - 1) * b + i) * 8], b, valid - i,
                              {1, 1, 0, 4, 0, 1});
                    MulAddDst(invP[b * b + i * b], invP[b * b + (i - 1) * b], cols1[((i - 1) * b + i) * 8], b,
                              valid - i, {1, 1, 0, 4, 0, 1});
                    PipeBarrier<PIPE_V>();
                }
                auto w = weighted + 2 * chunk * v * b * (b + kHeadDim);
                Cast(coeffBfP, invP, RoundMode::CAST_RINT, 2 * b * b);
                Cast(aBfP, aP, RoundMode::CAST_RINT, 2 * b * b);
                WaitPipe<HardEvent::V_MTE3>();
                DataCopy(GlobalView<bfloat16_t>(coeff)[task0 * b * b], coeffBfP, 2 * b * b);
                DataCopy(GlobalView<bfloat16_t>(w)[head0 * b * b], aBfP, 2 * b * b);
                DataCopy(GlobalView<float>(ep)[2 * task0 * b], factorsP, 6 * b);
                // Scale key for heads 0 & 1 while coeff/a/ep MTE3 stores drain.
                Cast(keyF, srcS, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                RowProduct(keyF, keyF, factorsP[b], bcF, valid);
                Cast(keyBfP, keyF, RoundMode::CAST_RINT, size);
                PipeBarrier<PIPE_V>();
                Cast(keyF, srcS, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                RowProduct(keyF, keyF, factorsP[3 * b], bcF, valid);
                Cast(keyBfP[b * kHeadDim], keyF, RoundMode::CAST_RINT, size);
                WaitPipe<HardEvent::V_MTE3>();
                if (valid == b) {
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head0 * b * kHeadDim], keyBfP, 2 * size);
                } else {
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head0 * b * kHeadDim], keyBfP, size);
                    DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[(head0 + 1) * b * kHeadDim],
                             keyBfP[b * kHeadDim], size);
                }
                // Head 2 reuses already-loaded kkS, qkS, srcS with zero extra MTE2 reads.
                Brcb(prefixBlocks0, prefixP[2 * b], b / 8, {1, 8});
                Brcb(betaBlocks0, betaP[2 * b], b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(mdP, prefixBlocks0, prefixP[2 * b], b, valid, {1, 0, 1, 4, 1, 0});
                PipeBarrier<PIPE_V>();
                Mins(mdP, mdP, 0.0f, b * valid);
                PipeBarrier<PIPE_V>();
                Exp(mdP, mdP, b * valid);
                PipeBarrier<PIPE_V>();
                Mul(qkP, qkS, mdP, b * valid);
                Mul(mdP, mdP, betaBlocks0, b, valid, {1, 1, 0, 4, 4, 1});
                PipeBarrier<PIPE_V>();
                Mul(kkP, kkS, mdP, b * valid);
                PipeBarrier<PIPE_V>();
                Mul(aP, qkP, lowerP, b * b);
                Gather(qkP, kkP, transP, 0, b * b);
                Adds(invP, idP, 0.0f, b * b);
                PipeBarrier<PIPE_V>();
                Brcb(cols0, qkP, b * b / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 1; i < valid; ++i) {
                    MulAddDst(invP[i * b], invP[(i - 1) * b], cols0[((i - 1) * b + i) * 8], b, valid - i,
                              {1, 1, 0, 4, 0, 1});
                    PipeBarrier<PIPE_V>();
                }
                WaitPipe<HardEvent::MTE3_V>();
                Cast(coeffBfP, invP, RoundMode::CAST_RINT, b * b);
                Cast(aBfP, aP, RoundMode::CAST_RINT, b * b);
                WaitPipe<HardEvent::V_MTE3>();
                DataCopy(GlobalView<bfloat16_t>(coeff)[(task0 + 2U) * b * b], coeffBfP, b * b);
                DataCopy(GlobalView<bfloat16_t>(w)[(head0 + 2U) * b * b], aBfP, b * b);
                Cast(keyF, srcS, RoundMode::CAST_NONE, size);
                PipeBarrier<PIPE_V>();
                RowProduct(keyF, keyF, factorsP[5 * b], bcF, valid);
                Cast(keyBfP, keyF, RoundMode::CAST_RINT, size);
                WaitPipe<HardEvent::V_MTE3>();
                DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[(head0 + 2U) * b * kHeadDim], keyBfP, size);
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }
    for (uint32_t task = worker; task < end; task += workers) {
        if (task > worker) {
            WaitPipe<HardEvent::V_MTE2>();
            WaitPipe<HardEvent::MTE3_V>();
            if constexpr (compact) WaitPipe<HardEvent::MTE3_MTE2>();
        }
        uint32_t chunk = task / v, head = task % v, keyHead = head / (v / k);
        uint32_t valid = map.Valid(chunk * b, rows);
        uint32_t gramOffset = 2 * (chunk * k + keyHead) * b * b;
        const uint32_t size = valid * kHeadDim;
        const uint32_t c = (2 * k + v) * kHeadDim;
        DataCopy(kk, GlobalView<float>(gram)[gramOffset], b * b);
        DataCopy(qk, GlobalView<float>(gram)[gramOffset + b * b], b * b);
        DataCopy(prefix, GlobalView<float>(logDecay)[task * b], b);
        DataCopy(headBeta, GlobalView<float>(beta)[task * b], b);
        if constexpr (!compact) {
            auto srcPre = UbTensor<bfloat16_t>(64 * 1024, b * kHeadDim);
            DataCopy(srcPre, GlobalView<bfloat16_t>(qkv)[chunk * b * c + 2 * keyHead * b * kHeadDim], size);
        }
        WaitPipe<HardEvent::MTE2_V>();
        Muls(headBeta, headBeta, -1.0f, valid);
        WaitPipe<HardEvent::MTE2_S>();
        const float sum = prefix.GetValue(valid - 1);
        Duplicate(factors, 0.0f, 2 * b);
        Muls(negative, prefix, -1.0f, valid);
        PipeBarrier<PIPE_V>();
        Exp(factors, prefix, valid);
        Adds(factors[b], negative, sum, valid);
        PipeBarrier<PIPE_V>();
        Exp(factors[b], factors[b], valid);
        Brcb(prefixBlocks, prefix, b / 8, {1, 8});
        Brcb(betaBlocks, headBeta, b / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(matrixDecay, prefixBlocks, prefix, b, valid, {1, 0, 1, 4, 1, 0});
        PipeBarrier<PIPE_V>();
        // Only lower entries are consumed; cap the exponent on the other side.
        Mins(matrixDecay, matrixDecay, 0.0f, b * valid);
        PipeBarrier<PIPE_V>();
        Exp(matrixDecay, matrixDecay, b * valid);
        PipeBarrier<PIPE_V>();
        Mul(qk, qk, matrixDecay, b * valid);
        Mul(matrixDecay, matrixDecay, betaBlocks, b, valid, {1, 1, 0, 4, 4, 1});
        PipeBarrier<PIPE_V>();
        Mul(kk, kk, matrixDecay, b * valid);
        PipeBarrier<PIPE_V>();
        Mul(a, qk, lower, b * b);
        PipeBarrier<PIPE_V>();
        Gather(qk, kk, transpose, 0, b * b);
        WaitPipe<HardEvent::V_MTE3>();
        auto inverse = UbTensor<float>(compact ? 0 : 128 * 1024, b * b),
             cols = UbTensor<float>(compact ? 32 * 1024 : 136 * 1024, b * b * 8);
        if constexpr (compact) PipeBarrier<PIPE_V>();
        Adds(inverse, identity, 0.0f, b * b);
        Brcb(cols, qk, b * b / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < valid; ++i) {
            MulAddDst(inverse[i * b], inverse[(i - 1) * b], cols[((i - 1) * b + i) * 8], b, valid - i,
                      {1, 1, 0, 4, 0, 1});
            PipeBarrier<PIPE_V>();
        }
        if constexpr (compact) {
            // Overlap qkv MTE2 load with coeff/a/ep MTE3 stores using disjoint scratch [28..32) and [0..8) KiB.
            auto src = UbTensor<bfloat16_t>(32 * 1024, b * kHeadDim);
            auto key = UbTensor<float>(40 * 1024, b * kHeadDim), bc = UbTensor<float>(56 * 1024, 8 * b);
            auto w = weighted + 2 * chunk * v * b * (b + kHeadDim);
            auto coeffBf = UbTensor<bfloat16_t>(28 * 1024, b * b);
            auto aBf = UbTensor<bfloat16_t>(30 * 1024, b * b);
            auto keyBf = UbTensor<bfloat16_t>(0, b * kHeadDim);
            WaitPipe<HardEvent::V_MTE2>();
            DataCopy(src, GlobalView<bfloat16_t>(qkv)[chunk * b * c + 2 * keyHead * b * kHeadDim], size);
            Cast(coeffBf, inverse, RoundMode::CAST_RINT, b * b);
            Cast(aBf, a, RoundMode::CAST_RINT, b * b);
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(coeff)[task * b * b], coeffBf, b * b);
            DataCopy(GlobalView<bfloat16_t>(w)[head * b * b], aBf, b * b);
            DataCopy(GlobalView<float>(ep)[2 * task * b], factors, 2 * b);
            WaitPipe<HardEvent::MTE2_V>();
            Cast(key, src, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            RowProduct(key, key, factors[b], bc, valid);
            Cast(keyBf, key, RoundMode::CAST_RINT, size);
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head * b * kHeadDim], keyBf, size);
        } else {
            // Non-compact path: overlap coeff/a/ep MTE3 stores with key scaling using disjoint scratch [104..120) KiB.
            auto coeffBf = UbTensor<bfloat16_t>(104 * 1024, b * b);
            auto aBf = UbTensor<bfloat16_t>(108 * 1024, b * b);
            auto keyBf = UbTensor<bfloat16_t>(112 * 1024, b * kHeadDim);
            auto src = UbTensor<bfloat16_t>(64 * 1024, b * kHeadDim);
            auto key = UbTensor<float>(80 * 1024, b * kHeadDim), bc = UbTensor<float>(100 * 1024, 8 * b);
            auto w = weighted + 2 * chunk * v * b * (b + kHeadDim);
            Cast(coeffBf, inverse, RoundMode::CAST_RINT, b * b);
            Cast(aBf, a, RoundMode::CAST_RINT, b * b);
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(coeff)[task * b * b], coeffBf, b * b);
            DataCopy(GlobalView<bfloat16_t>(w)[head * b * b], aBf, b * b);
            DataCopy(GlobalView<float>(ep)[2 * task * b], factors, 2 * b);
            Cast(key, src, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            RowProduct(key, key, factors[b], bc, valid);
            Cast(keyBf, key, RoundMode::CAST_RINT, size);
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(w + 2 * v * b * b)[head * b * kHeadDim], keyBf, size);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace mega_gdn
