// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "prepare_activations.h"

namespace mega_gdn {
// Consume one physical channel panel from 32 successive token rows. Spatial
// workers can overlap DMA with vector dequantization in two 16/32 KiB banks.
template <bool overlap = false>
__aicore__ inline void PanelDequant(GM_ADDR accum, GM_ADDR token, GM_ADDR channel, GM_ADDR out, uint32_t rows,
                                    uint32_t width, uint32_t groups, uint32_t skip, uint32_t worker, uint32_t workers,
                                    uint32_t layoutWidth = 0)
{
    constexpr uint32_t panel = 256, b = 32, kb = 1024;
    const uint32_t stride = width + skip * groups, groupWidth = width / groups, tiles = width / panel;
    const uint32_t jobs = ((rows + b - 1) / b) * tiles;
    if (worker >= jobs) return;
    auto f = UbTensor<float>(32 * kb, b * panel);
    auto gain = UbTensor<float>(81 * kb, panel), bc = UbTensor<float>(83 * kb, b * 8);
    if constexpr (overlap) {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            SetFlag<HardEvent::V_MTE2>(4 + bank);
            SetFlag<HardEvent::MTE3_V>(4 + bank);
        }
    }
    uint32_t readJob = worker;
    for (uint32_t job = worker, i = 0; job < jobs; ++i) {
        if (readJob < jobs) {
            const uint32_t row = readJob / tiles * b, col = readJob % tiles * panel;
            const uint32_t src = col + (col / groupWidth + 1) * skip;
            const uint16_t count = rows - row < b ? rows - row : b;
            const uint32_t loc = layoutWidth ? (row / 128) * 128 * stride + (src / layoutWidth) * 128 * layoutWidth +
                                                   (row % 128) * layoutWidth + src % layoutWidth
                                             : row * stride + src;
            const uint32_t bank = overlap ? i % 2 : 0;
            auto ints = UbTensor<int32_t>((bank ? 88 : 0) * kb, b * panel);
            auto bf = UbTensor<bfloat16_t>((bank ? 136 : 80) * kb, panel);
            auto scale = UbTensor<float>((bank ? 137 : 82) * kb, b);
            if constexpr (overlap) WaitFlag<HardEvent::V_MTE2>(4 + bank);
            DataCopy(ints, GlobalView<int32_t>(accum)[loc],
                     DataCopyParams{count, panel / 8,
                                    static_cast<uint16_t>(((layoutWidth ? layoutWidth : stride) - panel) / 8), 0});
            DataCopy(bf, GlobalView<bfloat16_t>(channel)[src], panel);
            DataCopyPad(scale, GlobalView<float>(token)[row],
                        DataCopyExtParams{1, static_cast<uint32_t>(count) * 4, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            if constexpr (overlap)
                SetFlag<HardEvent::MTE2_V>(4 + bank);
            else
                WaitPipe<HardEvent::MTE2_V>();
            readJob += workers;
        }
        if constexpr (overlap) {
            if (!i) continue;
        }
        const uint32_t index = overlap ? i - 1 : i, bank = overlap ? index % 2 : 0;
        const uint32_t row = job / tiles * b, col = job % tiles * panel;
        const uint16_t count = rows - row < b ? rows - row : b;
        auto ints = UbTensor<int32_t>((bank ? 88 : 0) * kb, b * panel);
        auto bf = UbTensor<bfloat16_t>((bank ? 136 : 80) * kb, panel);
        auto scale = UbTensor<float>((bank ? 137 : 82) * kb, b);
        auto store = UbTensor<bfloat16_t>((bank ? 120 : 64) * kb, b * panel);
        if constexpr (overlap) WaitFlag<HardEvent::MTE2_V>(4 + bank);
        Cast(gain, bf, RoundMode::CAST_NONE, panel);
        Cast(f, ints, RoundMode::CAST_RINT, count * panel);
        Brcb(bc, scale, (count + 7) / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        if constexpr (overlap) SetFlag<HardEvent::V_MTE2>(4 + bank);
        for (uint32_t p = 0; p < panel; p += 64) Mul(f[p], f[p], bc, 64, count, {1, 1, 0, panel / 8, panel / 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < panel; p += 64)
            Mul(f[p], f[p], gain[p], 64, count, {1, 1, 1, panel / 8, panel / 8, 0});
        PipeBarrier<PIPE_V>();
        if constexpr (overlap) WaitFlag<HardEvent::MTE3_V>(4 + bank);
        Cast(store, f, RoundMode::CAST_RINT, count * panel);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(out)[row * width + col], store,
                 DataCopyParams{count, panel / 16, 0, static_cast<uint16_t>((width - panel) / 16)});
        if constexpr (overlap)
            SetFlag<HardEvent::MTE3_V>(4 + bank);
        else
            PipeBarrier<PIPE_ALL>();
        job += workers;
    }
    if constexpr (overlap) {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            WaitFlag<HardEvent::V_MTE2>(4 + bank);
            WaitFlag<HardEvent::MTE3_V>(4 + bank);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Contiguous full-row double-buffered INT32 -> BF16 dequantizer for O projection outputs.
// Loads channel scale once per AIV core and streams contiguous row bursts with zero Brcb.
template <uint32_t width, uint32_t rowsPerPass>
__aicore__ inline void DequantContiguousRows(GM_ADDR accum, GM_ADDR token, GM_ADDR channel, GM_ADDR out, uint32_t rows,
                                             uint32_t worker, uint32_t workers)
{
    const uint32_t jobs = (rows + rowsPerPass - 1) / rowsPerPass;
    if (worker >= jobs) return;
    constexpr uint32_t gainBytes = width * 4;
    constexpr uint32_t fOff = gainBytes;
    constexpr uint32_t fBytes = rowsPerPass * width * 4;
    constexpr uint32_t storeBytes = rowsPerPass * width * 2;
    constexpr uint32_t bankBytes = ((fBytes + storeBytes + 64 + 255) / 256) * 256;
    constexpr uint32_t bank0Off = fOff + fBytes;
    auto gain = UbTensor<float>(0, width);
    auto f = UbTensor<float>(fOff, rowsPerPass * width);
    {
        auto chBf = UbTensor<bfloat16_t>(fOff, width);
        DataCopy(chBf, GlobalView<bfloat16_t>(channel), width);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gain, chBf, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        WaitPipe<HardEvent::V_MTE2>();
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        SetFlag<HardEvent::V_MTE2>(4 + bank);
        SetFlag<HardEvent::S_MTE2>(6 + bank);
        SetFlag<HardEvent::MTE3_V>(4 + bank);
    }
    uint32_t readJob = worker;
    for (uint32_t job = worker, i = 0; job < jobs; ++i) {
        if (readJob < jobs) {
            const uint32_t row = readJob * rowsPerPass;
            const uint32_t count = rows - row < rowsPerPass ? rows - row : rowsPerPass;
            const uint32_t bank = i % 2;
            const uint32_t base = bank0Off + bank * bankBytes;
            auto ints = UbTensor<int32_t>(base, rowsPerPass * width);
            auto scale = UbTensor<float>(base + fBytes + storeBytes, 8);
            WaitFlag<HardEvent::V_MTE2>(4 + bank);
            WaitFlag<HardEvent::S_MTE2>(6 + bank);
            DataCopy(ints, GlobalView<int32_t>(accum)[static_cast<uint64_t>(row) * width], count * width);
            DataCopyPad(scale, GlobalView<float>(token)[row],
                        DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(4 + bank);
            SetFlag<HardEvent::MTE2_S>(6 + bank);
            readJob += workers;
        }
        if (!i) continue;
        const uint32_t bank = (i - 1) % 2;
        const uint32_t row = job * rowsPerPass;
        const uint32_t count = rows - row < rowsPerPass ? rows - row : rowsPerPass;
        const uint32_t base = bank0Off + bank * bankBytes;
        auto ints = UbTensor<int32_t>(base, rowsPerPass * width);
        auto store = UbTensor<bfloat16_t>(base + fBytes, rowsPerPass * width);
        auto scale = UbTensor<float>(base + fBytes + storeBytes, 8);
        WaitFlag<HardEvent::MTE2_V>(4 + bank);
        WaitFlag<HardEvent::MTE2_S>(6 + bank);
        Cast(f, ints, RoundMode::CAST_RINT, count * width);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(4 + bank);
        for (uint32_t r = 0; r < count; ++r) {
            const float s = scale.GetValue(r);
            Muls(f[r * width], f[r * width], s, width);
        }
        SetFlag<HardEvent::S_MTE2>(6 + bank);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < count; ++r) Mul(f[r * width], f[r * width], gain, width);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(4 + bank);
        Cast(store, f, RoundMode::CAST_RINT, count * width);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(out)[static_cast<uint64_t>(row) * width], store, count * width);
        SetFlag<HardEvent::MTE3_V>(4 + bank);
        job += workers;
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(4 + bank);
        WaitFlag<HardEvent::S_MTE2>(6 + bank);
        WaitFlag<HardEvent::MTE3_V>(4 + bank);
    }
    PipeBarrier<PIPE_ALL>();
}

// Double-buffered strided-input -> contiguous-output dequantizer for 397B Z (width=1024, skip=1536).
// Loads qkvzScale[skip..skip+width] once per AIV and emits contiguous 8 KiB Z bursts with zero Brcb.
template <uint32_t width, uint32_t skip, uint32_t rowsPerPass = 4>
__aicore__ inline void DequantStridedToContiguous(GM_ADDR accum, GM_ADDR token, GM_ADDR channel, GM_ADDR out,
                                                  uint32_t rows, uint32_t worker, uint32_t workers)
{
    const uint32_t jobs = (rows + rowsPerPass - 1) / rowsPerPass;
    if (worker >= jobs) return;
    constexpr uint32_t stride = width + skip;
    constexpr uint32_t gainBytes = width * 4;
    constexpr uint32_t fOff = gainBytes;
    constexpr uint32_t fBytes = rowsPerPass * width * 4;
    constexpr uint32_t storeBytes = rowsPerPass * width * 2;
    constexpr uint32_t bankBytes = ((fBytes + storeBytes + 64 + 255) / 256) * 256;
    constexpr uint32_t bank0Off = fOff + fBytes;
    auto gain = UbTensor<float>(0, width);
    auto f = UbTensor<float>(fOff, rowsPerPass * width);
    {
        auto chBf = UbTensor<bfloat16_t>(fOff, width);
        DataCopy(chBf, GlobalView<bfloat16_t>(channel)[skip], width);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gain, chBf, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        WaitPipe<HardEvent::V_MTE2>();
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        SetFlag<HardEvent::V_MTE2>(4 + bank);
        SetFlag<HardEvent::S_MTE2>(6 + bank);
        SetFlag<HardEvent::MTE3_V>(4 + bank);
    }
    uint32_t readJob = worker;
    for (uint32_t job = worker, i = 0; job < jobs; ++i) {
        if (readJob < jobs) {
            const uint32_t row = readJob * rowsPerPass;
            const uint32_t count = rows - row < rowsPerPass ? rows - row : rowsPerPass;
            const uint32_t bank = i % 2;
            const uint32_t base = bank0Off + bank * bankBytes;
            auto ints = UbTensor<int32_t>(base, rowsPerPass * width);
            auto scale = UbTensor<float>(base + fBytes + storeBytes, 8);
            WaitFlag<HardEvent::V_MTE2>(4 + bank);
            WaitFlag<HardEvent::S_MTE2>(6 + bank);
            DataCopy(ints, GlobalView<int32_t>(accum)[static_cast<uint64_t>(row) * stride + skip],
                     DataCopyParams{static_cast<uint16_t>(count), static_cast<uint16_t>(width / 8),
                                    static_cast<uint16_t>(skip / 8), 0});
            DataCopyPad(scale, GlobalView<float>(token)[row],
                        DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(4 + bank);
            SetFlag<HardEvent::MTE2_S>(6 + bank);
            readJob += workers;
        }
        if (!i) continue;
        const uint32_t bank = (i - 1) % 2;
        const uint32_t row = job * rowsPerPass;
        const uint32_t count = rows - row < rowsPerPass ? rows - row : rowsPerPass;
        const uint32_t base = bank0Off + bank * bankBytes;
        auto ints = UbTensor<int32_t>(base, rowsPerPass * width);
        auto store = UbTensor<bfloat16_t>(base + fBytes, rowsPerPass * width);
        auto scale = UbTensor<float>(base + fBytes + storeBytes, 8);
        WaitFlag<HardEvent::MTE2_V>(4 + bank);
        WaitFlag<HardEvent::MTE2_S>(6 + bank);
        Cast(f, ints, RoundMode::CAST_RINT, count * width);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(4 + bank);
        for (uint32_t r = 0; r < count; ++r) {
            const float s = scale.GetValue(r);
            Muls(f[r * width], f[r * width], s, width);
        }
        SetFlag<HardEvent::S_MTE2>(6 + bank);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < count; ++r) Mul(f[r * width], f[r * width], gain, width);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(4 + bank);
        Cast(store, f, RoundMode::CAST_RINT, count * width);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(out)[static_cast<uint64_t>(row) * width], store, count * width);
        SetFlag<HardEvent::MTE3_V>(4 + bank);
        job += workers;
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(4 + bank);
        WaitFlag<HardEvent::S_MTE2>(6 + bank);
        WaitFlag<HardEvent::MTE3_V>(4 + bank);
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace mega_gdn
