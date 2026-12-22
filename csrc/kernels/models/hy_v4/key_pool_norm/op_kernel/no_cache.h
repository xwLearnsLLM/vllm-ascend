// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
//
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"

namespace NoCache {
using namespace AscendC;
constexpr uint32_t D = 128;
constexpr uint32_t GROUP = 4;
constexpr uint32_t ROWS = 16;
constexpr uint32_t GROUPS = ROWS / GROUP;
constexpr uint32_t ROPE_PAIRS = 32;
constexpr uint32_t HALF_TILE = ROWS / 2 * D;
constexpr FixpipeConfig UB_ND = {CO2Layout::ROW_MAJOR, true};

__aicore__ inline void CopyMatrix(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t rows, uint32_t pitch)
{
    Nd2NzParams params{};
    params.ndNum = 1;
    params.nValue = rows;
    params.dValue = D;
    params.srcDValue = D;
    params.dstNzC0Stride = pitch;
    params.dstNzNStride = 1;
    DataCopy(dst, src, params);
}

__aicore__ inline void LoadMatrix(LocalTensor<float> dst, LocalTensor<float> src, uint32_t rows)
{
    LoadData2DParamsV2 params{};
    params.mStep = rows / 16;
    params.kStep = D / 8;
    params.srcStride = params.mStep;
    params.dstStride = params.mStep;
    LoadData(dst, src, params);
}

__aicore__ inline void Project(GM_ADDR input, GM_ADDR wk, GM_ADDR gate, LocalTensor<float> ub, uint32_t seq,
                               uint32_t count)
{
    // The cache-free entry bypasses TPipe initialization. Select FP32 on every Cube core.
    SetHF32Mode(HF32Mode::DISABLE);
    GlobalTensor<float> x, kWeight, gWeight;
    x.SetGlobalBuffer((__gm__ float*)input);
    kWeight.SetGlobalBuffer((__gm__ float*)wk);
    gWeight.SetGlobalBuffer((__gm__ float*)gate);
    LocalTensor<float> a1(TPosition::A1, 0, ROWS * D);
    LocalTensor<float> k1(TPosition::B1, ROWS * D * sizeof(float), D * D);
    LocalTensor<float> g1(TPosition::B1, (ROWS + D) * D * sizeof(float), D * D);
    LocalTensor<float> a(TPosition::A2, 0, ROWS * D);
    LocalTensor<float> b(TPosition::B2, 0, D * D);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * ROWS * D);
    CopyMatrix(k1, kWeight, D, D);
    CopyMatrix(g1, gWeight, D, D);
    for (uint32_t first = GetBlockIdx() * GROUPS; first < count; first += GetBlockNum() * GROUPS) {
        uint32_t groups = min(GROUPS, count - first);
        if (seq % GROUP == 0) {
            CopyMatrix(a1, x[first * GROUP * D], groups * GROUP, ROWS);
        } else {
            // Keep the original batch stride while packing complete groups into L1.
            uint32_t perBatch = seq / GROUP;
            for (uint32_t i = 0; i < groups; ++i) {
                uint64_t row = (first + i) * GROUP + uint64_t((first + i) / perBatch) * (seq % GROUP);
                CopyMatrix(a1[i * GROUP * 8], x[row * D], GROUP, ROWS);
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        LoadMatrix(a, a1, ROWS);
        for (uint32_t i = 0; i < 2; ++i) {
            LoadMatrix(b, i == 0 ? k1 : g1, D);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mm{};
            mm.m = ROWS;
            mm.n = D;
            mm.k = D;
            mm.cmatrixInitVal = true;
            Mmad(c[i * ROWS * D], a, b, mm);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> params{};
        params.mSize = ROWS;
        params.nSize = D;
        params.srcStride = ROWS;
        params.dstStride = D;
        params.dualDstCtl = 1;
        params.params.ndNum = 1;
        Fixpipe<float, float, UB_ND>(ub, c, params);
        Fixpipe<float, float, UB_ND>(ub[HALF_TILE], c[ROWS * D], params);
        CrossCoreSetFlag<2, PIPE_FIX>(0);
        if (first + GetBlockNum() * GROUPS < count) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

namespace Vec {
using namespace AscendC::Reg;
__simd_vf__ inline void Pool(__ubuf__ float* data, __ubuf__ float* ape, __ubuf__ float* gamma, __ubuf__ float* out,
                             float eps, bool rms, __ubuf__ float* cosine, __ubuf__ float* sine, bool rotate)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t part = 0; part < 2; ++part) {
        auto k = data + part * 64;
        auto g = k + HALF_TILE;
        auto bias = ape + part * 64;
        RegTensor<float> a, b, c, d, tmp, maximum, denominator, sum;
        LoadAlign(a, g);
        LoadAlign(b, g + D);
        LoadAlign(c, g + 2 * D);
        LoadAlign(d, g + 3 * D);
        LoadAlign(tmp, bias);
        Add(a, a, tmp, mask);
        LoadAlign(tmp, bias + D);
        Add(b, b, tmp, mask);
        LoadAlign(tmp, bias + 2 * D);
        Add(c, c, tmp, mask);
        LoadAlign(tmp, bias + 3 * D);
        Add(d, d, tmp, mask);
        Max(maximum, a, b, mask);
        Max(tmp, c, d, mask);
        Max(maximum, maximum, tmp, mask);
        Sub(a, a, maximum, mask);
        Sub(b, b, maximum, mask);
        Sub(c, c, maximum, mask);
        Sub(d, d, maximum, mask);
        Exp(a, a, mask);
        Exp(b, b, mask);
        Exp(c, c, mask);
        Exp(d, d, mask);
        Add(denominator, a, b, mask);
        Add(tmp, c, d, mask);
        Add(denominator, denominator, tmp, mask);
        LoadAlign(tmp, k);
        Mul(sum, tmp, a, mask);
        LoadAlign(tmp, k + D);
        Mul(tmp, tmp, b, mask);
        Add(sum, sum, tmp, mask);
        LoadAlign(tmp, k + 2 * D);
        Mul(tmp, tmp, c, mask);
        Add(sum, sum, tmp, mask);
        LoadAlign(tmp, k + 3 * D);
        Mul(tmp, tmp, d, mask);
        Add(sum, sum, tmp, mask);
        Div(sum, sum, denominator, mask);
        StoreAlign(out + part * 64, sum, mask);
    }
    if (rms) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> lo, hi, tmp, square, total, scale;
        LoadAlign(lo, out);
        LoadAlign(hi, out + 64);
        Mul(square, lo, lo, mask);
        Mul(tmp, hi, hi, mask);
        Add(square, square, tmp, mask);
        Reduce<ReduceType::SUM, float, float>(total, square, mask);
        Duplicate(scale, total, mask);
        Muls(scale, scale, 1.0f / D, mask);
        Adds(scale, scale, eps, mask);
        Sqrt(scale, scale, mask);
        Div(lo, lo, scale, mask);
        Div(hi, hi, scale, mask);
        LoadAlign(tmp, gamma);
        Mul(lo, lo, tmp, mask);
        LoadAlign(tmp, gamma + 64);
        Mul(hi, hi, tmp, mask);
        StoreAlign(out, lo, mask);
        if (rotate) {
            // HY V4 pairs adjacent channels and stores the real half before the imaginary half.
            RegTensor<float> even, odd, cosVal, sinVal, real, imag, product;
            MaskReg pairs = CreateMask<float, MaskPattern::VL32>();
            DeInterleave(even, odd, hi, hi);
            LoadAlign(cosVal, cosine);
            LoadAlign(sinVal, sine);
            Mul(real, even, cosVal, pairs);
            Mul(product, odd, sinVal, pairs);
            Sub(real, real, product, pairs);
            Mul(imag, odd, cosVal, pairs);
            Mul(product, even, sinVal, pairs);
            Add(imag, imag, product, pairs);
            StoreAlign(out + 64, real, pairs);
            StoreAlign(out + 64 + ROPE_PAIRS, imag, pairs);
        } else {
            StoreAlign(out + 64, hi, mask);
        }
    }
}
}  // namespace Vec

__aicore__ inline void PoolAndStore(LocalTensor<float> ub, GM_ADDR ape, GM_ADDR weight, GM_ADDR cos, GM_ADDR sin,
                                    GM_ADDR output, uint32_t count, float eps)
{
    GlobalTensor<float> bias, gamma, result;
    GlobalTensor<bfloat16_t> bfResult;
    bias.SetGlobalBuffer((__gm__ float*)ape);
    result.SetGlobalBuffer((__gm__ float*)output);
    bfResult.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    auto pos = ub[2 * HALF_TILE];
    auto scale = pos[GROUP * D];
    auto pooled = scale[D];
    auto cast = pooled[2 * D].ReinterpretCast<bfloat16_t>();
    // The two BF16 rows occupy D floats. Pad both factor buffers for full-vector LoadAlign on row 2.
    auto cosUb = pooled[3 * D];
    auto sinUb = cosUb[D];
    const bool rotate = cos != nullptr;
    GlobalTensor<float> cosGm, sinGm;
    if (rotate) {
        cosGm.SetGlobalBuffer((__gm__ float*)cos);
        sinGm.SetGlobalBuffer((__gm__ float*)sin);
    }
    DataCopy(pos, bias, GROUP * D);
    if (weight != nullptr) {
        gamma.SetGlobalBuffer((__gm__ float*)weight);
        DataCopy(scale, gamma, D);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t first = GetBlockIdx() / 2 * GROUPS; first < count; first += GetBlockNum() * GROUPS) {
        uint32_t start = first + GetSubBlockIdx() * 2;
        uint32_t groups = start < count ? min(2U, count - start) : 0;
        if (rotate && groups > 0) {
            DataCopy(cosUb, cosGm[start * ROPE_PAIRS], groups * ROPE_PAIRS);
            DataCopy(sinUb, sinGm[start * ROPE_PAIRS], groups * ROPE_PAIRS);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        CrossCoreWaitFlag<2, PIPE_V>(0);
        if (groups > 0) {
            for (uint32_t i = 0; i < groups; ++i) {
                Vec::Pool((__ubuf__ float*)ub.GetPhyAddr() + i * GROUP * D, (__ubuf__ float*)pos.GetPhyAddr(),
                          (__ubuf__ float*)scale.GetPhyAddr(), (__ubuf__ float*)pooled.GetPhyAddr() + i * D, eps,
                          weight != nullptr, (__ubuf__ float*)cosUb.GetPhyAddr() + i * ROPE_PAIRS,
                          (__ubuf__ float*)sinUb.GetPhyAddr() + i * ROPE_PAIRS, rotate);
            }
            if (weight != nullptr) {
                PipeBarrier<PIPE_V>();
                Cast(cast, pooled, RoundMode::CAST_RINT, groups * D);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (weight != nullptr) {
                DataCopy(bfResult[start * D], cast, groups * D);
            } else {
                DataCopy(result[start * D], pooled, groups * D);
            }
        }
        if (first + GetBlockNum() * GROUPS < count) {
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<2, PIPE_V>(1);
        }
    }
}
}  // namespace NoCache
