// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hisparse_resolver_kernel.h"

namespace {
// The cooperative phase has released its UB. Use one AIV per request to keep
// duplicate slots local. Only the compact Miss prefix needs a first-owner test.
__aicore__ inline void PublishCopyPlan(const HiSparseArch22Descriptor &d, AscendC::TPipe &pipe)
{
    constexpr int K = 2048;
    constexpr int C = 32768;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 12 * K * sizeof(int32_t));
    auto data = buffer.Get<int32_t>();
    auto ids = data[0], code = data[K], tmp = data[2 * K], slot = data[3 * K];
    auto selected = data[4 * K], slots = data[5 * K], scratch = data[6 * K];
    auto zeros = data[7 * K], seen = data[8 * K];
    auto miss = data[9 * K].ReinterpretCast<uint8_t>();
    auto hit = data[9 * K + 64].ReinterpretCast<uint8_t>();
    auto valid = data[9 * K + 128].ReinterpretCast<uint8_t>();
    auto scalar = data[10 * K];
    GlobalTensor<int32_t> logicalG, routeG, residentG;
    logicalG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
    routeG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
    residentG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
    const int width = d.geometry[12];
    GatherMaskParams params;
    params.repeatTimes = 1;
    params.src0BlockStride = 1;
    params.src0RepeatStride = 8;
    params.src1RepeatStride = 8;
    const DataCopyPadExtParams<int32_t> noPad{false, 0, 0, 0};
    // A legacy grid is sized by T, but the Copy-SFA path assigns blocks
    // by request. Clear the graph tail even if it has no corresponding request.
    const int activeRows = Read<int32_t>(d.pointers[18]);
    if (activeRows >= 0 && activeRows + GetBlockIdx() < d.geometry[0]) {
        Sync<HardEvent::S_V>();
        Duplicate(tmp, int32_t(-1), K);
        Sync<HardEvent::V_S>();
        scalar.SetValue(0, 0);
        for (int r = activeRows + GetBlockIdx(); r < int(d.geometry[0]); r += GetBlockNum()) {
            Store(d.pointers[8], int64_t(r) * K, tmp, K);
            Store(d.pointers[10], int64_t(r) * K, tmp, K);
            Store(d.pointers[11], r, scalar, 1);
            Duplicate(scratch, int32_t(0), 8);
            Sync<HardEvent::V_S>();
            Store(d.pointers[17], int64_t(r) * 8, scratch, 8);
        }
    }
    for (int b = GetBlockIdx(); b < int(d.geometry[7]); b += GetBlockNum()) {
        // The fallback path committed the state inline. Invalidate any previous graph replay.
        if (d.post) {
            scalar.SetValue(0, 0);
            Store(d.post, int64_t(b) * (8 + d.geometry[2] / 32), scalar, 1);
        }
        int first = Read<int32_t>(d.pointers[24], b);
        int end = Read<int32_t>(d.pointers[24], b + 1);
        int state = Read<int32_t>(d.pointers[2], b);
        const bool active = first >= 0 && first < end && end <= int(d.geometry[0]) && unsigned(state) < d.geometry[11];
        if (!active) {
            scalar.SetValue(0, 0);
            Store(d.pointers[22], b, scalar, 1);
            Sync<HardEvent::S_V>();
            Duplicate(ids, int32_t(d.geometry[15]), K);
            Duplicate(tmp, int32_t(-1), K);
            Sync<HardEvent::V_S>();
            for (int col = 0; col < width; col += K)
                Store(d.pointers[23], int64_t(b) * width + col, ids, width - col < K ? width - col : K);
            for (int r = first; r >= 0 && r < end && r < activeRows; ++r) {
                Store(d.pointers[8], int64_t(r) * K, tmp, K);
                Store(d.pointers[10], int64_t(r) * K, tmp, K);
                Store(d.pointers[11], r, scalar, 1);
            }
            continue;
        }
        // Source and Hot already use batch order. Only Resident is state-indexed.
        for (int col = 0; col < width; col += K) {
            uint32_t n = width - col < K ? width - col : K;
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(ids, residentG[int64_t(state) * d.geometry[13] + col],
                        DataCopyExtParams{1, n * 4, 0, 0, 0}, noPad);
            Sync<HardEvent::MTE2_S>();
            Store(d.pointers[23], int64_t(b) * width + col, ids, n);
        }
        int count = 0;
        Sync<HardEvent::S_V>();
        Duplicate(seen, int32_t(0), C / 32);
        Duplicate(zeros, int32_t(-2), K);
        PipeBarrier<PIPE_V>();
        for (int r = first; r < end; ++r) {
            int64_t offset = int64_t(r) * K;
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(ids, logicalG[int64_t(r) * d.geometry[4]],
                        DataCopyExtParams{1, K * 4, 0, 0, 0}, noPad);
            DataCopy(code, routeG[offset], K);
            Sync<HardEvent::MTE2_V>();
            // Hot hit = -2-slot, Miss = -32770-slot. Nonnegative entries
            // are Resident physical rows and -1 denotes an invalid selection.
            Cast(tmp.ReinterpretCast<float>(), code, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_V>();
            CompareScalar(miss, tmp.ReinterpretCast<float>(), -32770.0f, CMPMODE::LE, K);
            CompareScalar(valid, tmp.ReinterpretCast<float>(), -1.0f, CMPMODE::NE, K);
            Sub(slot, zeros, code, K);
            PipeBarrier<PIPE_V>();
            Not(hit.ReinterpretCast<uint16_t>(), miss.ReinterpretCast<uint16_t>(), K / 16);
            Maxs(slot, slot, int32_t(-1), K);
            PipeBarrier<PIPE_V>();
            And(hit.ReinterpretCast<uint16_t>(), hit.ReinterpretCast<uint16_t>(),
                valid.ReinterpretCast<uint16_t>(), K / 16);
            Adds(tmp, slot, int32_t(-32768), K);
            PipeBarrier<PIPE_V>();
            Select(slot.ReinterpretCast<float>(), miss, tmp.ReinterpretCast<float>(),
                   slot.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, K);
            PipeBarrier<PIPE_V>();
            int pos = 0;
            for (int pass = 0; pass < 2; ++pass) {
                auto mask = (pass == 0 ? miss : hit).ReinterpretCast<uint32_t>();
                uint64_t n = 0, nslots = 0;
                Sync<HardEvent::S_V>();
                GatherMask(selected, ids, mask, true, uint32_t(K), params, n);
                GatherMask(slots, slot, mask, true, uint32_t(K), params, nslots);
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_S>();
                Store(d.pointers[10], offset + pos, selected, n);
                Store(d.pointers[8], offset + pos, slots, n);
                pos += int(n);
                if (pass == 0) {
                    scalar.SetValue(0, int(n));
                    Store(d.pointers[11], r, scalar, 1);
                    int added = 0;
                    for (int j = 0; j < int(n); ++j) {
                        int v = slots.GetValue(j);
                        uint32_t bit = 1U << (v & 31);
                        uint32_t word = seen.GetValue(v >> 5);
                        if (word & bit) continue;
                        seen.SetValue(v >> 5, int32_t(word | bit));
                        scratch.SetValue(added, selected.GetValue(j));
                        tmp.SetValue(added++, v);
                    }
                    Store(d.pointers[20], int64_t(b) * C + count, scratch, added);
                    Store(d.pointers[21], int64_t(b) * C + count, tmp, added);
                    count += added;
                }
            }
            if (pos < K) {
                Sync<HardEvent::S_V>();
                Duplicate(tmp, int32_t(-1), K);
                Sync<HardEvent::V_S>();
                Store(d.pointers[10], offset + pos, tmp, K - pos);
                Store(d.pointers[8], offset + pos, tmp, K - pos);
            }
        }
        scalar.SetValue(0, count);
        Store(d.pointers[22], b, scalar, 1);
    }
}
}  // namespace
