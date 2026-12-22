// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "prepare_activations.h"

namespace mega_gdn {
// Spatial Vector peers process four consecutive rows from one chunk. The
// gain and Gather byte offsets stay live for the entire gate stage.
__aicore__ inline void OpenSpatialGate(GM_ADDR gamma, uint32_t heads)
{
    constexpr uint32_t d = kHeadDim;
    auto source = UbTensor<bfloat16_t>(96 * 1024, d);
    auto gain = UbTensor<float>(80 * 1024, d);
    auto index = UbTensor<uint32_t>(90 * 1024, heads);
    DataCopy(source, GlobalView<bfloat16_t>(gamma), d);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gain, source, RoundMode::CAST_NONE, d);
    WaitPipe<HardEvent::V_MTE2>();
    for (uint32_t head = 0; head < heads; ++head) index.SetValue(head, head * 32);
    WaitPipe<HardEvent::S_V>();
}
__aicore__ inline void Open397Gate(GM_ADDR gamma)
{
    constexpr uint32_t d = kHeadDim, v = 8, b = kChunkRows;
    auto source = UbTensor<bfloat16_t>(96 * 1024, d);
    auto gain = UbTensor<float>(80 * 1024, d);
    auto index = UbTensor<uint32_t>(90 * 1024, v);
    DataCopy(source, GlobalView<bfloat16_t>(gamma), d);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gain, source, RoundMode::CAST_NONE, d);
    WaitPipe<HardEvent::V_MTE2>();
    for (uint32_t head = 0; head < v; ++head) index.SetValue(head, head * 2 * b * 4);
    WaitPipe<HardEvent::S_V>();
}
__aicore__ inline void LoadSpatialDecay(GM_ADDR decays, LocalTensor<float> target, uint32_t chunk, uint32_t heads,
                                        uint32_t first)
{
    // Each head stores two 32-row decay vectors. Transfer one 32-byte
    // block from the first vector; four-row groups never cross its boundary.
    const uint32_t offset = 2 * chunk * heads * kChunkRows + first / 8 * 8;
    DataCopy(target, GlobalView<float>(decays)[offset], DataCopyParams{static_cast<uint16_t>(heads), 1, 7, 0});
    WaitPipe<HardEvent::MTE2_V>();
}
__aicore__ inline void GateChunk(GM_ADDR local, GM_ADDR predictions, GM_ADDR ep, GM_ADDR z, GM_ADDR gamma,
                                 GM_ADDR gated, GM_ADDR oq, GM_ADDR os, uint32_t chunk, uint32_t firstRow,
                                 uint32_t endRow, const BlockTiling& t, uint32_t packRows, uint32_t paddingRows = 0,
                                 bool spatial = false)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim;
    const uint32_t v = t.valueHeads, width = v * d;
    auto result = UbTensor<float>(0, width), pred = UbTensor<float>(16 * 1024, width);
    auto rounded = UbTensor<bfloat16_t>(30 * 1024, width);
    auto gate = UbTensor<float>(32 * 1024, width), tmp = UbTensor<float>(48 * 1024, width);
    auto pair = UbTensor<float>(64 * 1024, width), gain = UbTensor<float>(80 * 1024, d);
    auto factors = UbTensor<float>(82 * 1024, 2 * b * v);
    auto idx = UbTensor<uint32_t>(90 * 1024, v);
    auto scales = UbTensor<float>(91 * 1024, v), broadcast = UbTensor<float>(92 * 1024, 8 * v);
    auto bf = UbTensor<bfloat16_t>(96 * 1024, width);
    if (spatial) {
        LoadSpatialDecay(ep, factors, chunk, v, firstRow);
    } else {
        DataCopy(factors, GlobalView<float>(ep)[2 * chunk * v * b], 2 * v * b);
        DataCopy(bf, GlobalView<bfloat16_t>(gamma), d);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gain, bf, RoundMode::CAST_NONE, d);
        WaitPipe<HardEvent::V_MTE2>();
        for (uint32_t h = 0; h < v; ++h) idx.SetValue(h, h * 2 * b * 4);
        WaitPipe<HardEvent::S_V>();
    }
    DataCopyParams heads{static_cast<uint16_t>(v), d / 8, (b - 1) * d / 8, 0};
    for (uint32_t r = firstRow; r < endRow; ++r) {
        uint32_t row = chunk * b + r - paddingRows;
        DataCopy(result, GlobalView<float>(local)[r * d], heads);
        DataCopy(pred, GlobalView<float>(predictions)[b * d + r * d],
                 DataCopyParams{static_cast<uint16_t>(v), d / 8, (2 * b - 1) * d / 8, 0});
        WaitPipe<HardEvent::MTE2_V>();
        Gather(scales, factors, idx, (spatial ? r % 8 : r) * 4, v);
        PipeBarrier<PIPE_V>();
        RowProduct(pred, pred, scales, broadcast, v);
        Add(result, result, pred, width);
        PipeBarrier<PIPE_V>();
        Muls(result, result, 0.08838834764831845f, width);
        PipeBarrier<PIPE_V>();
        Cast(bf, result, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(result, bf, RoundMode::CAST_NONE, width);
        WaitPipe<HardEvent::V_MTE2>();
        DataCopy(bf, GlobalView<bfloat16_t>(z)[row * width], width);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gate, bf, RoundMode::CAST_NONE, width);
        Mul(tmp, result, result, width);
        PipeBarrier<PIPE_V>();
        Add(pair, tmp, tmp[64], 64, v, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, pair, 64, v, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.0f / d, v);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, t.eps, v);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, scales, v);
        Duplicate(tmp, 1.0f, v);
        PipeBarrier<PIPE_V>();
        Div(scales, tmp, scales, v);
        PipeBarrier<PIPE_V>();
        RowProduct(result, result, scales, broadcast, v);
        ChannelProduct(result, result, gain, v);
        Muls(tmp, gate, -1.0f, width);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, width);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, width);
        PipeBarrier<PIPE_V>();
        Div(gate, gate, tmp, width);
        PipeBarrier<PIPE_V>();
        Mul(result, result, gate, width);
        PipeBarrier<PIPE_V>();
        Cast(rounded, result, RoundMode::CAST_RINT, width);
        if (t.quantMask & 4) {
            PipeBarrier<PIPE_V>();
            QuantizeRow(rounded, GlobalView<int8_t>(oq), GlobalView<float>(os), row, width, packRows);
        } else {
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(gated)[row * width], rounded, width);
        }
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}

// Alternate row input banks while Vector computes RMS, SiLU, and either BF16 or INT8 quantized O input.
template <bool quantizeO = false>
__aicore__ inline void GateRowsSpatial(GM_ADDR local, GM_ADDR predictions, GM_ADDR ep, GM_ADDR z, GM_ADDR gated,
                                       GM_ADDR oq, GM_ADDR os, uint32_t chunk, uint32_t firstRow, uint32_t endRow,
                                       const BlockTiling& t)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim;
    const uint32_t v = t.valueHeads, width = v * d;
    auto result = UbTensor<float>(0, width), pred = UbTensor<float>(16 * 1024, width);
    auto rounded = UbTensor<bfloat16_t>(104 * 1024, width);
    auto gate = UbTensor<float>(32 * 1024, width), tmp = UbTensor<float>(48 * 1024, width);
    auto pair = UbTensor<float>(64 * 1024, width), gain = UbTensor<float>(80 * 1024, d);
    auto factors = UbTensor<float>(82 * 1024, 2 * b * v);
    auto idx = UbTensor<uint32_t>(90 * 1024, v);
    auto scales = UbTensor<float>(91 * 1024, v), broadcast = UbTensor<float>(92 * 1024, 8 * v);
    auto bf = UbTensor<bfloat16_t>(96 * 1024, width);
    LoadSpatialDecay(ep, factors, chunk, v, firstRow);
    DataCopyParams heads{static_cast<uint16_t>(v), d / 8, (b - 1) * d / 8, 0};
    auto gateTmp = UbTensor<float>(160 * 1024, width);
    for (uint32_t bank = 0; bank < 2; ++bank) {
        SetFlag<HardEvent::V_MTE2>(4 + bank);
        if constexpr (quantizeO) {
            SetFlag<HardEvent::MTE3_V>(4 + bank);
            SetFlag<HardEvent::MTE3_S>(6 + bank);
        }
    }
    for (uint32_t it = 0; it <= endRow - firstRow; ++it) {
        uint32_t r = firstRow + it;
        if (r < endRow) {
            uint32_t bank = it % 2;
            auto nextResult = UbTensor<float>(bank ? 112 * 1024 : 0, width);
            auto nextPred = UbTensor<float>((bank ? 128 : 16) * 1024, width);
            auto nextZ = UbTensor<bfloat16_t>((144 + 8 * bank) * 1024, width);
            WaitFlag<HardEvent::V_MTE2>(4 + bank);
            DataCopy(nextResult, GlobalView<float>(local)[r * d], heads);
            DataCopy(nextPred, GlobalView<float>(predictions)[b * d + r * d],
                     DataCopyParams{uint16_t(v), d / 8, (2 * b - 1) * d / 8, 0});
            DataCopy(nextZ, GlobalView<bfloat16_t>(z)[(chunk * b + r) * width], width);
            SetFlag<HardEvent::MTE2_V>(4 + bank);
        }
        if (!it) continue;
        --r;
        uint32_t bank = (it - 1) % 2, row = chunk * b + r;
        result = UbTensor<float>(bank ? 112 * 1024 : 0, width);
        pred = UbTensor<float>((bank ? 128 : 16) * 1024, width);
        auto inputZ = UbTensor<bfloat16_t>((144 + 8 * bank) * 1024, width);
        WaitFlag<HardEvent::MTE2_V>(4 + bank);
        Gather(scales, factors, idx, (r % 8) * 4, v);
        PipeBarrier<PIPE_V>();
        RowProduct(pred, pred, scales, broadcast, v);
        Add(result, result, pred, width);
        PipeBarrier<PIPE_V>();
        Muls(result, result, 0.08838834764831845f, width);
        Cast(gate, inputZ, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        Muls(gateTmp, gate, -1.f, width);
        Mul(tmp, result, result, width);
        PipeBarrier<PIPE_V>();
        Exp(gateTmp, gateTmp, width);
        Add(pair, tmp, tmp[64], 64, v, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        Adds(gateTmp, gateTmp, 1.f, width);
        WholeReduceSum(scales, pair, 64, v, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Div(gate, gate, gateTmp, width);
        Muls(scales, scales, 1.0f / d, v);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, t.eps, v);
        PipeBarrier<PIPE_V>();
        Rsqrt(scales, scales, v);
        PipeBarrier<PIPE_V>();
        RowProduct(result, result, scales, broadcast, v);
        ChannelProduct(result, result, gain, v);
        Mul(result, result, gate, width);
        PipeBarrier<PIPE_V>();
        if constexpr (!quantizeO) {
            WaitPipe<HardEvent::MTE3_V>();
            Cast(rounded, result, RoundMode::CAST_RINT, width);
            SetFlag<HardEvent::V_MTE2>(4 + bank);
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(gated)[row * width], rounded, width);
        } else {
            Abs(tmp, result, width);
            PipeBarrier<PIPE_V>();
            const uint32_t groups = width / 64;
            WholeReduceMax(pair, tmp, 64, groups, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            auto peak = pair[96];
            WholeReduceMax(peak, pair, groups, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Maxs(peak, peak, 1.0e-12f, 1);
            WaitPipe<HardEvent::V_S>();
            const float sc = peak.GetValue(0) / 127.0f;
            auto packed = UbTensor<int8_t>((176 + 4 * bank) * 1024, width);
            auto scaleUb = UbTensor<float>((184 + bank) * 1024, 8);
            Muls(tmp, result, 1.0f / sc, width);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(4 + bank);
            auto fp16 = gate.ReinterpretCast<half>();
            Cast(fp16, tmp, RoundMode::CAST_ODD, width);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(4 + bank);
            WaitFlag<HardEvent::MTE3_S>(6 + bank);
            Cast(packed, fp16, RoundMode::CAST_RINT, width);
            scaleUb.SetValue(0, sc);
            WaitPipe<HardEvent::V_MTE3>();
            WaitPipe<HardEvent::S_MTE3>();
            DataCopy(GlobalView<int8_t>(oq)[static_cast<uint64_t>(row) * width], packed, width);
            DataCopyPad(GlobalView<float>(os)[row], scaleUb, DataCopyExtParams{1, sizeof(float), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(4 + bank);
            SetFlag<HardEvent::MTE3_S>(6 + bank);
        }
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(4 + bank);
        if constexpr (quantizeO) {
            WaitFlag<HardEvent::MTE3_V>(4 + bank);
            WaitFlag<HardEvent::MTE3_S>(6 + bank);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// 4-row vectorized gate + INT8 dynamic quantization specifically for 397B (v=8, width=1024).
// Processes 4 rows (4096 elements) per vector pipeline pass and emits contiguous 4 KiB oq / 16 B os bursts.
__aicore__ inline void GateRows397Quant(GM_ADDR local, GM_ADDR predictions, GM_ADDR ep, GM_ADDR z, GM_ADDR oq,
                                        GM_ADDR os, uint32_t chunk, uint32_t firstRow, uint32_t endRow,
                                        const BlockTiling& t)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim, v = 8, width = v * d, batch = 4;
    auto result = UbTensor<float>(0, batch * width), pred = UbTensor<float>(16 * 1024, batch * width);
    auto gate = UbTensor<float>(32 * 1024, batch * width), tmp = UbTensor<float>(48 * 1024, batch * width);
    auto pair = UbTensor<float>(64 * 1024, batch * width / 2), gain = UbTensor<float>(80 * 1024, d);
    auto factors = UbTensor<float>(82 * 1024, 2 * b * v);
    auto idx = UbTensor<uint32_t>(90 * 1024, v);
    auto scales = UbTensor<float>(91 * 1024, batch * v), broadcast = UbTensor<float>(92 * 1024, batch * 8 * v);
    auto bf = UbTensor<bfloat16_t>(96 * 1024, batch * width), rounded = UbTensor<bfloat16_t>(104 * 1024, batch * width);
    auto gateTmp = UbTensor<float>(112 * 1024, batch * width);
    auto packed = UbTensor<int8_t>(128 * 1024, batch * width);
    auto scaleUb = UbTensor<float>(136 * 1024, 8), peak = UbTensor<float>(140 * 1024, batch * 8);
    LoadSpatialDecay(ep, factors, chunk, v, firstRow);
    const DataCopyParams headsLocal{v, d / 8, (b - 1) * d / 8, 0};
    const DataCopyParams headsPred{v, d / 8, (2 * b - 1) * d / 8, 0};
    for (uint32_t r = firstRow; r < endRow; r += batch) {
        const uint32_t n = endRow - r < batch ? endRow - r : batch;
        const uint32_t total = n * width, headRows = n * v, row0 = chunk * b + r;
        if (r > firstRow) WaitPipe<HardEvent::V_MTE2>();
        for (uint32_t i = 0; i < n; ++i) {
            DataCopy(result[i * width], GlobalView<float>(local)[(r + i) * d], headsLocal);
            DataCopy(pred[i * width], GlobalView<float>(predictions)[b * d + (r + i) * d], headsPred);
        }
        DataCopy(bf, GlobalView<bfloat16_t>(z)[row0 * width], total);
        WaitPipe<HardEvent::MTE2_V>();
        for (uint32_t i = 0; i < n; ++i) Gather(scales[i * v], factors, idx, ((r + i) % 8) * 4, v);
        Cast(gate, bf, RoundMode::CAST_NONE, total);
        PipeBarrier<PIPE_V>();
        RowProduct(pred, pred, scales, broadcast, headRows);
        Add(result, result, pred, total);
        Muls(gateTmp, gate, -1.0f, total);
        PipeBarrier<PIPE_V>();
        Muls(result, result, 0.08838834764831845f, total);
        Exp(gateTmp, gateTmp, total);
        PipeBarrier<PIPE_V>();
        Adds(gateTmp, gateTmp, 1.0f, total);
        Mul(tmp, result, result, total);
        PipeBarrier<PIPE_V>();
        Div(gate, gate, gateTmp, total);
        Add(pair, tmp, tmp[64], 64, headRows, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, pair, 64, headRows, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.0f / d, headRows);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, t.eps, headRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(scales, scales, headRows);
        PipeBarrier<PIPE_V>();
        RowProduct(result, result, scales, broadcast, headRows);
        ChannelProduct(result, result, gain, headRows);
        Mul(result, result, gate, total);
        PipeBarrier<PIPE_V>();
        Abs(tmp, result, total);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(pair, tmp, 64, n * (width / 64), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < n; ++i)
            WholeReduceMax(peak[i * 8], pair[i * (width / 64)], width / 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Maxs(peak, peak, 1.0e-12f, n * 8);
        WaitPipe<HardEvent::V_S>();
        WaitPipe<HardEvent::MTE3_S>();
        for (uint32_t i = 0; i < n; ++i) {
            const float sc = peak.GetValue(i * 8) / 127.0f;
            scaleUb.SetValue(i, sc);
            Muls(tmp[i * width], result[i * width], 1.0f / sc, width);
        }
        PipeBarrier<PIPE_V>();
        auto fp16 = gate.ReinterpretCast<half>();
        Cast(fp16, tmp, RoundMode::CAST_ODD, total);
        PipeBarrier<PIPE_V>();
        WaitPipe<HardEvent::MTE3_V>();
        Cast(packed, fp16, RoundMode::CAST_RINT, total);
        WaitPipe<HardEvent::V_MTE3>();
        WaitPipe<HardEvent::S_MTE3>();
        DataCopy(GlobalView<int8_t>(oq)[static_cast<uint64_t>(row0) * width], packed, total);
        DataCopyPad(GlobalView<float>(os)[row0], scaleUb,
                    DataCopyExtParams{1, n * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
    }
    PipeBarrier<PIPE_ALL>();
}

// 4-row vectorized gate + BF16 gated output specifically for 397B (v=8, width=1024).
// Eliminates per-tile PIPE_ALL and emits contiguous 8 KiB gated bursts.
__aicore__ inline void GateRows397Bf(GM_ADDR local, GM_ADDR predictions, GM_ADDR ep, GM_ADDR z, GM_ADDR gated,
                                     uint32_t chunk, uint32_t firstRow, uint32_t endRow, const BlockTiling& t)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim, v = 8, width = v * d, batch = 4;
    auto result = UbTensor<float>(0, batch * width), pred = UbTensor<float>(16 * 1024, batch * width);
    auto gate = UbTensor<float>(32 * 1024, batch * width), tmp = UbTensor<float>(48 * 1024, batch * width);
    auto pair = UbTensor<float>(64 * 1024, batch * width / 2), gain = UbTensor<float>(80 * 1024, d);
    auto factors = UbTensor<float>(82 * 1024, 2 * b * v);
    auto idx = UbTensor<uint32_t>(90 * 1024, v);
    auto scales = UbTensor<float>(91 * 1024, batch * v), broadcast = UbTensor<float>(92 * 1024, batch * 8 * v);
    auto bf = UbTensor<bfloat16_t>(96 * 1024, batch * width), rounded = UbTensor<bfloat16_t>(104 * 1024, batch * width);
    auto gateTmp = UbTensor<float>(112 * 1024, batch * width);
    LoadSpatialDecay(ep, factors, chunk, v, firstRow);
    const DataCopyParams headsLocal{v, d / 8, (b - 1) * d / 8, 0};
    const DataCopyParams headsPred{v, d / 8, (2 * b - 1) * d / 8, 0};
    for (uint32_t r = firstRow; r < endRow; r += batch) {
        const uint32_t n = endRow - r < batch ? endRow - r : batch;
        const uint32_t total = n * width, headRows = n * v, row0 = chunk * b + r;
        if (r > firstRow) WaitPipe<HardEvent::V_MTE2>();
        for (uint32_t i = 0; i < n; ++i) {
            DataCopy(result[i * width], GlobalView<float>(local)[(r + i) * d], headsLocal);
            DataCopy(pred[i * width], GlobalView<float>(predictions)[b * d + (r + i) * d], headsPred);
        }
        DataCopy(bf, GlobalView<bfloat16_t>(z)[row0 * width], total);
        WaitPipe<HardEvent::MTE2_V>();
        for (uint32_t i = 0; i < n; ++i) Gather(scales[i * v], factors, idx, ((r + i) % 8) * 4, v);
        Cast(gate, bf, RoundMode::CAST_NONE, total);
        PipeBarrier<PIPE_V>();
        RowProduct(pred, pred, scales, broadcast, headRows);
        Add(result, result, pred, total);
        Muls(gateTmp, gate, -1.0f, total);
        PipeBarrier<PIPE_V>();
        Muls(result, result, 0.08838834764831845f, total);
        Exp(gateTmp, gateTmp, total);
        PipeBarrier<PIPE_V>();
        Adds(gateTmp, gateTmp, 1.0f, total);
        Mul(tmp, result, result, total);
        PipeBarrier<PIPE_V>();
        Div(gate, gate, gateTmp, total);
        Add(pair, tmp, tmp[64], 64, headRows, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, pair, 64, headRows, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.0f / d, headRows);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, t.eps, headRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(scales, scales, headRows);
        PipeBarrier<PIPE_V>();
        RowProduct(result, result, scales, broadcast, headRows);
        ChannelProduct(result, result, gain, headRows);
        Mul(result, result, gate, total);
        PipeBarrier<PIPE_V>();
        WaitPipe<HardEvent::MTE3_V>();
        Cast(rounded, result, RoundMode::CAST_RINT, total);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(gated)[static_cast<uint64_t>(row0) * width], rounded, total);
    }
    PipeBarrier<PIPE_ALL>();
}
template <class Tiling>
__aicore__ inline void GateTile(GM_ADDR ws, GM_ADDR z, const Tiling& t, uint32_t j, uint32_t h, uint32_t n,
                                uint32_t sub)
{
    constexpr uint32_t d = kHeadDim, b = kChunkRows, e = b * d, kb = 1024;
    uint32_t first = sub * 16;
    if (n <= first) return;
    uint32_t rows = n - first < 16 ? n - first : 16, sz = rows * d, v = t.valueHeads, width = v * d, tile = j * v + h;
    const auto& w = t.workspace;
    auto value = UbTensor<float>(16 * kb, 16 * d), pred = UbTensor<float>(24 * kb, 16 * d),
         gate = UbTensor<float>(32 * kb, 16 * d);
    auto tmp = UbTensor<float>(40 * kb, 16 * d), pair = UbTensor<float>(48 * kb, 16 * 64);
    auto bf = UbTensor<bfloat16_t>(56 * kb, 16 * d), zb = UbTensor<bfloat16_t>(60 * kb, 16 * d);
    auto gain = UbTensor<float>(113 * kb, d), sum = UbTensor<float>(65 * kb, 16), decay = UbTensor<float>(66 * kb, 16),
         bc = UbTensor<float>(68 * kb, 16 * 8);
    DataCopy(value, GlobalView<float>(ws + w.localOutput)[tile * e + first * d], sz);
    DataCopy(pred, GlobalView<float>(ws + w.predictions)[(2 * tile + 1) * e + first * d], sz);
    DataCopy(decay, GlobalView<float>(ws + w.decays)[2 * tile * b + first], 16);
    DataCopy(zb, GlobalView<bfloat16_t>(z)[(j * b + first) * width + h * d],
             DataCopyParams{uint16_t(rows), d / 16, uint16_t((width - d) / 16), 0});
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gate, zb, RoundMode::CAST_NONE, sz);
    RowProduct(pred, pred, decay, bc, rows);
    Add(value, value, pred, sz);
    Muls(tmp, gate, -1.0f, sz);
    PipeBarrier<PIPE_V>();
    Muls(value, value, 0.08838834764831845f, sz);
    Exp(tmp, tmp, sz);
    PipeBarrier<PIPE_V>();
    Cast(bf, value, RoundMode::CAST_RINT, sz);
    Adds(tmp, tmp, 1.0f, sz);
    PipeBarrier<PIPE_V>();
    Div(gate, gate, tmp, sz);
    Cast(value, bf, RoundMode::CAST_NONE, sz);
    PipeBarrier<PIPE_V>();
    Mul(tmp, value, value, sz);
    PipeBarrier<PIPE_V>();
    Add(pair, tmp, tmp[64], 64, rows, {1, 1, 1, 8, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, pair, 64, rows, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Muls(sum, sum, 1.0f / d, rows);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, t.eps, rows);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, rows);
    Duplicate(tmp, 1.0f, rows);
    PipeBarrier<PIPE_V>();
    Div(sum, tmp, sum, rows);
    PipeBarrier<PIPE_V>();
    RowProduct(value, value, sum, bc, rows);
    ChannelProduct(value, value, gain, rows);
    Mul(value, value, gate, sz);
    PipeBarrier<PIPE_V>();
    Cast(bf, value, RoundMode::CAST_RINT, sz);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(ws + w.gated)[(j * b + first) * width + h * d], bf,
             DataCopyParams{uint16_t(rows), d / 16, 0, uint16_t((width - d) / 16)});
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LoadGateGain(GM_ADDR gamma)
{
    auto bf = UbTensor<bfloat16_t>(112 * 1024, kHeadDim);
    auto gain = UbTensor<float>(113 * 1024, kHeadDim);
    DataCopy(bf, GlobalView<bfloat16_t>(gamma), kHeadDim);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gain, bf, RoundMode::CAST_NONE, kHeadDim);
    PipeBarrier<PIPE_V>();
}
template <class Tiling>
__aicore__ inline void GatePanels(GM_ADDR ws, GM_ADDR z, GM_ADDR gamma, const Tiling& t, uint32_t rows, uint32_t worker,
                                  uint32_t workers)
{
    LoadGateGain(gamma);
    for (uint32_t task = worker; task < ((rows + 31) / 32) * t.valueHeads * 2; task += workers) {
        uint32_t j = task / (2 * t.valueHeads), h = task / 2 % t.valueHeads,
                 n = rows - j * 32 < 32 ? rows - j * 32 : 32;
        GateTile(ws, z, t, j, h, n, task % 2);
    }
}
}  // namespace mega_gdn
