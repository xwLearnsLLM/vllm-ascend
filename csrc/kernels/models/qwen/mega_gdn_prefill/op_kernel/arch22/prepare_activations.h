// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "quantize.h"
#include "chunk_rows.h"

namespace mega_gdn {
template <class Tiling>
__aicore__ inline uint32_t ProjectionPanelWidth(const Tiling& t)
{
    // Each complete 128-row group contains independent contiguous 256-column panels.
    return t.valueHeads == 32 && t.keyHeads == 16 && (t.quantMask & 1U) != 0 && t.workspace.rows % 128 == 0 &&
                   t.tokens >= 2304
               ? 256
               : 0;
}

// Dedicated prepare-stage UB. The largest transfer here is a single head.
__aicore__ inline void LoadBf(LocalTensor<float> dst, GM_ADDR source, uint64_t offset, uint32_t count)
{
    auto tmp = UbTensor<bfloat16_t>(8192, count);
    DataCopyPad(tmp, GlobalView<bfloat16_t>(source)[offset], DataCopyExtParams{1, count * 2, 0, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    WaitPipe<HardEvent::MTE2_V>();
    Cast(dst, tmp, RoundMode::CAST_NONE, count);
    WaitPipe<HardEvent::V_MTE2>();
}

__aicore__ inline void RoundBf(LocalTensor<float> x, uint32_t count)
{
    auto tmp = UbTensor<bfloat16_t>(9216, count);
    Cast(tmp, x, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(x, tmp, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StoreBf(GM_ADDR dest, uint64_t offset, LocalTensor<float> x, uint32_t count)
{
    auto tmp = UbTensor<bfloat16_t>(9216, count);
    Cast(tmp, x, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopyPad(GlobalView<bfloat16_t>(dest)[offset], tmp, DataCopyExtParams{1, count * 2, 0, 0, 0});
    WaitPipe<HardEvent::MTE3_V>();
}

__aicore__ inline void ReadProjection(LocalTensor<float> out, GM_ADDR accum, uint32_t offset, bool quantized,
                                      LocalTensor<float> weightScales, float tokenScale, uint32_t count)
{
    auto raw = UbTensor<int32_t>(10240, count);
    DataCopy(raw, GlobalView<int32_t>(accum)[offset], count);
    WaitPipe<HardEvent::MTE2_V>();
    if (quantized) {
        Cast(out, raw, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Muls(out, out, tokenScale, count);
        PipeBarrier<PIPE_V>();
        Mul(out, out, weightScales, count);
    } else {
        Adds(out, raw.ReinterpretCast<float>(), 0.0f, count);
    }
    WaitPipe<HardEvent::V_MTE2>();
    RoundBf(out, count);
}

__aicore__ inline uint32_t PackedHead(uint32_t flat, uint32_t k, uint32_t v, bool interleaved)
{
    if (!interleaved) return flat;
    uint32_t ratio = v / k;
    if (flat < k) return flat * (2 + 2 * ratio);
    if (flat < 2 * k) return (flat - k) * (2 + 2 * ratio) + 1;
    uint32_t value = flat - 2 * k;
    return (value / ratio) * (2 + 2 * ratio) + 2 + value % ratio;
}

__aicore__ inline LocalTensor<float> LoadTokenScales(GM_ADDR addr, uint32_t rows, bool quantized)
{
    auto scales = UbTensor<float>(160 * 1024, kWindowRows);
    if (quantized) {
        DataCopyPad(scales, GlobalView<float>(addr), DataCopyExtParams{1, rows * 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        WaitPipe<HardEvent::MTE2_S>();
    }
    return scales;
}

// Plane has 128 FP32 channels per token. Broadcast either one channel
// vector or one scalar per row in two 64-lane instructions.
__aicore__ inline void ChannelProduct(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> weight,
                                      uint32_t rows)
{
    for (uint32_t i = 0; i < 128; i += 64) Mul(dst[i], src[i], weight[i], 64, rows, {1, 1, 1, 16, 16, 0});
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RowProduct(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> scalars,
                                  LocalTensor<float> broadcast, uint32_t rows)
{
    Brcb(broadcast, scalars, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < 128; i += 64) Mul(dst[i], src[i], broadcast, 64, rows, {1, 1, 0, 16, 16, 1});
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PrefetchConvPanel(GM_ADDR projection, uint32_t end, uint32_t projectedWidth, uint32_t packed,
                                         bool quantized, uint32_t row, uint32_t bank, GM_ADDR tokenScales,
                                         uint32_t panelWidth)
{
    constexpr uint32_t b = 2 * kChunkRows, d = kHeadDim;
    uint16_t n = end - row < b ? end - row : b;
    if (quantized) {
        auto tf = UbTensor<float>(5120 + bank * 256, b);
        DataCopyPad(tf, GlobalView<float>(tokenScales)[row], DataCopyExtParams{1, n * 4U, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        auto in = UbTensor<int32_t>((124 + 32 * bank) * 1024, b * d);
        const uint32_t physical = panelWidth
                                      ? (row / 128) * 128 * projectedWidth + (packed / panelWidth) * 128 * panelWidth +
                                            (row % 128) * panelWidth + packed % panelWidth
                                      : row * projectedWidth + packed;
        DataCopy(in, GlobalView<int32_t>(projection)[physical],
                 DataCopyParams{n, d / 8, uint16_t(((panelWidth ? panelWidth : projectedWidth) - d) / 8), 0});
    } else {
        auto in = UbTensor<bfloat16_t>((124 + 32 * bank) * 1024, b * d);
        DataCopy(in, GlobalView<bfloat16_t>(projection)[row * projectedWidth + packed],
                 DataCopyParams{n, d / 16, uint16_t((projectedWidth - d) / 16), 0});
    }
}

template <class Tiling>
__aicore__ inline void PrepareConv(GM_ADDR projection, GM_ADDR tokenScales, GM_ADDR channelScales, GM_ADDR convWeight,
                                   GM_ADDR convCache, GM_ADDR halo, GM_ADDR nextHalo, GM_ADDR qkv, const Tiling& t,
                                   uint64_t slot, uint32_t rows, bool lastWindow, bool readHistory, uint32_t worker,
                                   uint32_t workers, uint32_t headFirst = 0, uint32_t headEnd = 0xffffffffU)
{
    constexpr uint32_t d = kHeadDim, b = 2 * kChunkRows;
    const uint32_t heads = 2 * t.keyHeads + t.valueHeads, c = heads * d;
    const bool quantized = (t.quantMask & 1) != 0;
    auto weights = UbTensor<float>(2048, 4 * d), scales = UbTensor<float>(4096, d);
    auto history = UbTensor<float>(6 * 1024, 3 * d);
    auto raw = UbTensor<float>(10 * 1024, (b + 3) * d), acc = UbTensor<float>(44 * 1024, b * d);
    auto tmp = UbTensor<float>(76 * 1024, b * d), pair = raw[3 * d];
    auto rounded = UbTensor<bfloat16_t>(108 * 1024, b * d);
    auto ints = UbTensor<int32_t>(124 * 1024, 3 * d);
    auto sums = UbTensor<float>(0, b);
    auto broadcast = UbTensor<float>(8 * 1024, 8 * b);
    const uint32_t hEnd = headEnd < heads ? headEnd : heads;
    if (headFirst >= hEnd) return;
    const uint32_t activeHeads = hEnd - headFirst;
    const uint32_t segmentRows = (rows >= 2048 && activeHeads >= 8) ? 256U : 128U;
    const uint32_t projectedWidth = c + t.valueHeads * d, panelWidth = ProjectionPanelWidth(t);
    const uint32_t segments = (rows + segmentRows - 1) / segmentRows;
    // In a single warm window the first segment reads the same physical
    // history that the final segment overwrites. Assign both to the same AIV.
    const uint32_t finalTask = (segments - 1) * activeHeads;
    const bool inPlace = readHistory && lastWindow && halo == convCache + 2UL * slot * t.convSlotStride;
    const uint32_t finalStart = inPlace ? (finalTask + workers - 1) / workers * workers : finalTask;
    for (uint32_t task = worker; task < finalStart + activeHeads; task += workers) {
        if (task >= finalTask && task < finalStart) continue;
        const uint32_t logical = task < finalTask ? task : finalTask + (task - finalStart);
        const uint32_t head = headFirst + logical % activeHeads, first = logical / activeHeads * segmentRows;
        const uint32_t end = first + segmentRows < rows ? first + segmentRows : rows;
        uint32_t flat = head * d, packed = PackedHead(head, t.keyHeads, t.valueHeads, t.interleaved) * d;
        // Workspace panels per chunk: K0,Q0,K1,Q1,...,V0,V1,... .
        uint32_t panel = head;
        if (head < t.keyHeads)
            panel = head * 2 + 1;
        else if (head < 2 * t.keyHeads)
            panel = 2 * (head - t.keyHeads);
        if (quantized) LoadBf(scales, channelScales, packed, d);
        DataCopy(rounded, GlobalView<bfloat16_t>(convWeight)[flat],
                 DataCopyParams{4, d / 16, uint16_t((c - d) / 16), 0});
        WaitPipe<HardEvent::MTE2_V>();
        Cast(weights, rounded, RoundMode::CAST_NONE, 4 * d);
        WaitPipe<HardEvent::V_MTE2>();
        if (first == 0) {
            if (readHistory) {
                DataCopy(rounded, GlobalView<bfloat16_t>(halo)[flat],
                         DataCopyParams{3, d / 16, uint16_t((c - d) / 16), 0});
                WaitPipe<HardEvent::MTE2_V>();
                Cast(raw, rounded, RoundMode::CAST_NONE, 3 * d);
                WaitPipe<HardEvent::V_MTE2>();
            } else {
                Duplicate(raw, 0.0f, 3 * d);
                PipeBarrier<PIPE_V>();
            }
        } else {
            const uint32_t r0 = first - 3;
            uint32_t off = panelWidth ? (r0 / 128) * 128 * projectedWidth + (packed / panelWidth) * 128 * panelWidth +
                                            (r0 % 128) * panelWidth + packed % panelWidth
                                      : r0 * projectedWidth + packed;
            if (quantized) {
                auto scales3 = UbTensor<float>(4608, 8);
                DataCopy(ints, GlobalView<int32_t>(projection)[off],
                         DataCopyParams{3, d / 8, uint16_t(((panelWidth ? panelWidth : projectedWidth) - d) / 8), 0});
                DataCopyPad(scales3, GlobalView<float>(tokenScales)[first - 3], DataCopyExtParams{1, 12, 0, 0, 0},
                            DataCopyPadExtParams<float>{true, 0, 5, 0});
                WaitPipe<HardEvent::MTE2_V>();
                Cast(acc, ints, RoundMode::CAST_RINT, 3 * d);
                PipeBarrier<PIPE_V>();
                RowProduct(acc, acc, scales3, broadcast, 3);
                ChannelProduct(acc, acc, scales, 3);
                Cast(rounded, acc, RoundMode::CAST_RINT, 3 * d);
                PipeBarrier<PIPE_V>();
            } else {
                DataCopy(rounded, GlobalView<bfloat16_t>(projection)[off],
                         DataCopyParams{3, d / 16, uint16_t((projectedWidth - d) / 16), 0});
                WaitPipe<HardEvent::MTE2_V>();
            }
            Cast(raw, rounded, RoundMode::CAST_NONE, 3 * d);
            WaitPipe<HardEvent::V_MTE2>();
        }
        // Use two 32 KiB input banks. The next transfer runs while the current
        // 64-token panel consumes its four-tap convolution and normalization.
        PrefetchConvPanel(projection, end, projectedWidth, packed, quantized, first, 0, tokenScales, panelWidth);
        for (uint32_t r = first; r < end; r += b) {
            uint32_t count = end - r;
            if (count > b) count = b;
            uint32_t size = count * d;
            uint32_t bank = ((r - first) / b) % 2;
            WaitPipe<HardEvent::MTE2_V>();
            if (r + b < end)
                PrefetchConvPanel(projection, end, projectedWidth, packed, quantized, r + b, 1 - bank, tokenScales,
                                  panelWidth);
            if (quantized) {
                auto in = UbTensor<int32_t>((124 + 32 * bank) * 1024, b * d);
                Cast(raw[3 * d], in, RoundMode::CAST_RINT, size);
                PipeBarrier<PIPE_V>();
                RowProduct(raw[3 * d], raw[3 * d], UbTensor<float>(5120 + bank * 256, b), broadcast, count);
                WaitPipe<HardEvent::V_MTE2>();
                ChannelProduct(raw[3 * d], raw[3 * d], scales, count);
            } else {
                auto in = UbTensor<bfloat16_t>((124 + 32 * bank) * 1024, b * d);
                Cast(raw[3 * d], in, RoundMode::CAST_NONE, size);
                WaitPipe<HardEvent::V_MTE2>();
                PipeBarrier<PIPE_V>();
            }
            ChannelProduct(acc, raw, weights, count);
            for (uint32_t j = 1; j < 4; ++j) {
                for (uint32_t off = 0; off < d; off += 64)
                    MulAddDst(acc[off], raw[j * d + off], weights[j * d + off], 64, count, {1, 1, 1, 16, 16, 0});
                PipeBarrier<PIPE_V>();
            }
            Muls(tmp, acc, -1.0f, size);
            Adds(history, raw[count * d], 0.f, 3 * d);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, size);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, size);
            PipeBarrier<PIPE_V>();
            Div(acc, acc, tmp, size);
            PipeBarrier<PIPE_V>();
            if (head < 2 * t.keyHeads) {
                Mul(tmp, acc, acc, size);
                PipeBarrier<PIPE_V>();
                Add(pair, tmp, tmp[64], 64, count, {1, 1, 1, 8, 16, 16});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sums, pair, 64, count, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Maxs(sums, sums, 1.e-12f, count);
                PipeBarrier<PIPE_V>();
                Rsqrt(sums, sums, count);
                PipeBarrier<PIPE_V>();
                RowProduct(acc, acc, sums, broadcast, count);
            }
            Cast(rounded, acc, RoundMode::CAST_RINT, size);
            WaitPipe<HardEvent::V_MTE3>();
            const uint32_t part = count < kChunkRows ? count : kChunkRows;
            DataCopy(GlobalView<bfloat16_t>(qkv)[r * c + panel * kChunkRows * d], rounded, part * d);
            if (count > part)
                DataCopy(GlobalView<bfloat16_t>(qkv)[(r + part) * c + panel * kChunkRows * d], rounded[part * d],
                         (count - part) * d);
            WaitPipe<HardEvent::MTE3_V>();
            Adds(raw, history, 0.f, 3 * d);
            PipeBarrier<PIPE_V>();
        }
        if (end == rows) {
            for (uint32_t j = 0; j < 3; ++j) {
                if (!lastWindow)
                    StoreBf(nextHalo, j * c + flat, raw[j * d], d);
                else
                    StoreBf(convCache, slot * t.convSlotStride + j * c + flat, raw[j * d], d);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}

// Each group in a source row has skip leading channels followed by width/groups
// output channels. Z uses this for either packing layout. O is one dense group.
__aicore__ inline void CopyProjectionRows(GM_ADDR accum, GM_ADDR tokenScales, GM_ADDR weightScales, GM_ADDR out,
                                          uint32_t rows, uint32_t width, uint32_t groups, uint32_t skip, bool quantized,
                                          uint32_t worker, uint32_t workers)
{
    const uint32_t stride = width + groups * skip;
    const uint32_t groupWidth = width / groups;
    DataCopyParams bfGroups{static_cast<uint16_t>(groups), static_cast<uint16_t>(groupWidth / 16),
                            static_cast<uint16_t>(skip / 16), 0};
    DataCopyParams intGroups{static_cast<uint16_t>(groups), static_cast<uint16_t>(groupWidth / 8),
                             static_cast<uint16_t>(skip / 8), 0};
    auto token = LoadTokenScales(tokenScales, rows, quantized);
    auto rounded = UbTensor<bfloat16_t>(0, width);
    auto channel = UbTensor<float>(16 * 1024, width);
    auto raw = UbTensor<int32_t>(36 * 1024, width);
    auto value = UbTensor<float>(56 * 1024, width);
    if (quantized) {
        DataCopy(rounded, GlobalView<bfloat16_t>(weightScales)[skip], bfGroups);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(channel, rounded, RoundMode::CAST_NONE, width);
        WaitPipe<HardEvent::V_MTE2>();
    }
    for (uint32_t row = worker; row < rows; row += workers) {
        const uint32_t offset = row * stride + skip;
        if (quantized) {
            DataCopy(raw, GlobalView<int32_t>(accum)[offset], intGroups);
            WaitPipe<HardEvent::MTE2_V>();
            Cast(value, raw, RoundMode::CAST_RINT, width);
            PipeBarrier<PIPE_V>();
            Muls(value, value, token.GetValue(row), width);
            PipeBarrier<PIPE_V>();
            Mul(value, value, channel, width);
            PipeBarrier<PIPE_V>();
            Cast(rounded, value, RoundMode::CAST_RINT, width);
            WaitPipe<HardEvent::V_MTE3>();
        } else {
            DataCopy(rounded, GlobalView<bfloat16_t>(accum)[offset], bfGroups);
            WaitPipe<HardEvent::MTE2_MTE3>();
        }
        DataCopy(GlobalView<bfloat16_t>(out)[row * width], rounded, width);
        PipeBarrier<PIPE_ALL>();
    }
}

template <class Tiling>
__aicore__ inline void PrepareGates(GM_ADDR projection, GM_ADDR tokenScales, GM_ADDR channelScales, GM_ADDR aLog,
                                    GM_ADDR dtBias, GM_ADDR logDecay, GM_ADDR beta, const Tiling& t, uint32_t rows,
                                    uint32_t worker, uint32_t workers, ChunkRows map = {}, uint32_t baPanel = 0)
{
    constexpr uint32_t batch = 32;
    const uint32_t v = t.valueHeads, ratio = v / t.keyHeads;
    const bool quantized = t.quantMask & 2;
    auto raw = UbTensor<float>(0, 2 * batch * v), a = UbTensor<float>(8 * 1024, batch * v),
         b = UbTensor<float>(12 * 1024, batch * v);
    auto negExp = UbTensor<float>(16 * 1024, v), bias = UbTensor<float>(17 * 1024, v);
    auto y = UbTensor<float>(18 * 1024, batch * v), u = UbTensor<float>(22 * 1024, batch * v),
         corr = UbTensor<float>(26 * 1024, batch * v);
    auto bi = UbTensor<uint32_t>(30 * 1024, batch * v), ai = UbTensor<uint32_t>(34 * 1024, batch * v);
    auto scales = UbTensor<float>(38 * 1024, 2 * v);
    auto ts = LoadTokenScales(tokenScales, rows, quantized && !map.ends);
    if (quantized) {
        LoadBf(scales, channelScales, 0, 2 * v);
        WaitPipe<HardEvent::MTE2_V>();
    }
    DataCopy(negExp, GlobalView<float>(aLog), v);
    DataCopy(bias, GlobalView<float>(dtBias), v);
    WaitPipe<HardEvent::MTE2_V>();
    Exp(negExp, negExp, v);
    PipeBarrier<PIPE_V>();
    Muls(negExp, negExp, -1.0f, v);
    for (uint32_t h = 0; h < v; ++h) {
        uint32_t off = t.interleaved ? (h / ratio) * 2 * ratio + h % ratio : h;
        bi.SetValue(h, off * 4 * (baPanel ? batch : 1));
        ai.SetValue(h, (off + (t.interleaved ? ratio : v)) * 4 * (baPanel ? batch : 1));
    }
    WaitPipe<HardEvent::S_V>();
    for (uint32_t r = 1; r < batch; ++r) {
        Adds(bi[r * v].ReinterpretCast<int32_t>(), bi.ReinterpretCast<int32_t>(), (int32_t)((baPanel ? 4 : 8 * v) * r),
             v);
        Adds(ai[r * v].ReinterpretCast<int32_t>(), ai.ReinterpretCast<int32_t>(), (int32_t)((baPanel ? 4 : 8 * v) * r),
             v);
    }
    auto transpose = UbTensor<uint32_t>(60 * 1024, batch * v);
    auto headLog = UbTensor<float>(64 * 1024, batch * v), headBeta = UbTensor<float>(68 * 1024, batch * v);
    for (uint32_t i = 0; i < batch; ++i) transpose.SetValue(i, i * v * 4);
    WaitPipe<HardEvent::S_V>();
    for (uint32_t h = 1; h < v; ++h)
        Adds(transpose[h * batch].ReinterpretCast<int32_t>(), transpose.ReinterpretCast<int32_t>(),
             static_cast<int32_t>(h * 4), batch);
    auto inputs = UbTensor<int32_t>(40 * 1024, 2 * batch * v);
    auto rounded = UbTensor<bfloat16_t>(48 * 1024, 2 * batch * v);
    auto scalarBlock = UbTensor<float>(53 * 1024, batch * 8);
    for (uint32_t r = worker * batch; r < rows; r += workers * batch) {
        uint32_t n = map.Valid(r, rows), size = n * v;
        // A transposed BA panel retains a 32-row stride even in the final partial chunk.
        const uint32_t projectedElements = baPanel ? 2 * batch * v : 2 * size;
        const uint32_t inputRow = r - map.Padding();
        if (baPanel)
            DataCopy(inputs,
                     GlobalView<int32_t>(projection)[(inputRow / baPanel) * baPanel * 2 * v + inputRow % baPanel],
                     DataCopyParams{uint16_t(2 * v), 4, uint16_t((baPanel - batch) / 8), 0});
        else
            DataCopy(inputs, GlobalView<int32_t>(projection)[inputRow * 2 * v], size * 2);
        WaitPipe<HardEvent::MTE2_V>();
        if (quantized) {
            if (baPanel) {
                Cast(raw, inputs, RoundMode::CAST_RINT, projectedElements);
                PipeBarrier<PIPE_V>();
                Mul(raw, raw, ts[r], n, 2 * v, {1, 1, 1, batch / 8, batch / 8, 0});
                Brcb(scalarBlock, scales, (2 * v + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul(raw, raw, scalarBlock, n, 2 * v, {1, 1, 0, batch / 8, batch / 8, 1});
                PipeBarrier<PIPE_V>();
            } else {
                Cast(raw, inputs, RoundMode::CAST_RINT, 2 * size);
                if (map.ends) {
                    DataCopyPad(ts, GlobalView<float>(tokenScales)[inputRow], DataCopyExtParams{1, n * 4, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                    WaitPipe<HardEvent::MTE2_V>();
                }
                Brcb(scalarBlock, ts[map.ends ? 0 : r], (n + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                uint8_t stride = 2 * v / 8;
                Mul(raw, raw, scalarBlock, 2 * v, n, {1, 1, 0, stride, stride, 1});
                PipeBarrier<PIPE_V>();
                Mul(raw, raw, scales, 2 * v, n, {1, 1, 1, stride, stride, 0});
                PipeBarrier<PIPE_V>();
            }
        } else {
            Adds(raw, inputs.ReinterpretCast<float>(), 0.0f, projectedElements);
            PipeBarrier<PIPE_V>();
        }
        Cast(rounded, raw, RoundMode::CAST_RINT, projectedElements);
        PipeBarrier<PIPE_V>();
        Cast(raw, rounded, RoundMode::CAST_NONE, projectedElements);
        PipeBarrier<PIPE_V>();
        Gather(a, raw, ai, 0, size);
        Gather(b, raw, bi, 0, size);
        PipeBarrier<PIPE_V>();
        uint8_t stride = v / 8;
        Add(a, a, bias, v, n, {1, 1, 1, stride, stride, 0});
        Muls(b, b, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Exp(b, b, size);
        Abs(y, a, size);
        PipeBarrier<PIPE_V>();
        Adds(b, b, 1.0f, size);
        Muls(y, y, -1.0f, size);
        Duplicate(corr, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Div(b, corr, b, size);
        Exp(y, y, size);
        Maxs(a, a, 0.0f, size);
        PipeBarrier<PIPE_V>();
        Adds(u, y, 1.0f, size);
        PipeBarrier<PIPE_V>();
        Adds(corr, u, -1.0f, size);
        PipeBarrier<PIPE_V>();
        Sub(corr, y, corr, size);
        PipeBarrier<PIPE_V>();
        Div(corr, corr, u, size);
        Ln(y, u, size);
        PipeBarrier<PIPE_V>();
        Add(y, y, corr, size);
        PipeBarrier<PIPE_V>();
        Add(a, a, y, size);
        PipeBarrier<PIPE_V>();
        Mul(a, a, negExp, v, n, {1, 1, 1, stride, stride, 0});
        Cast(rounded, b, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        Cast(b, rounded, RoundMode::CAST_NONE, size);
        if (n < batch) {
            Duplicate(a[size], 0.f, (batch - n) * v);
            Duplicate(b[size], 0.f, (batch - n) * v);
        }
        PipeBarrier<PIPE_V>();
        // Inclusive scan all value heads together with the model's FP32 addition order.
        const uint32_t width = batch * v;
        auto src = UbTensor<float>(76 * 1024, 2 * width), dst = UbTensor<float>(84 * 1024, 2 * width);
        Duplicate(src, 0.f, width);
        Duplicate(dst, 0.f, width);
        Adds(src[width], a, 0.f, width);
        PipeBarrier<PIPE_V>();
        for (uint32_t step = 1; step < batch; step *= 2) {
            Add(dst[width], src[width], src[width - step * v], width);
            PipeBarrier<PIPE_V>();
            auto old = src;
            src = dst;
            dst = old;
        }
        Gather(headLog, src[width], transpose, 0, width);
        Gather(headBeta, b, transpose, 0, width);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<float>(logDecay)[r * v], headLog, width);
        DataCopy(GlobalView<float>(beta)[r * v], headBeta, width);
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace mega_gdn
