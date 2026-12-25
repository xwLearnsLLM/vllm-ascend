// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "qlih_arch22_kernel.h"

namespace qlih22 {

constexpr uint32_t kHotKeyLimit = 16384;
constexpr uint32_t kHotKeyOffset = kPlan - kHotKeyLimit / 2;
constexpr uint32_t kHotScoreTile = 32768;
constexpr uint32_t kHotAggregateTile = 16384;
constexpr uint32_t kHotDenseSlots = 8192;
constexpr uint32_t kHotScorePadding = 16;
constexpr uint32_t kHotSlotTile = 1024;
constexpr uint32_t kMaxHotParts = 8;
constexpr uint16_t kInvalidHotKey = UINT16_MAX;

// Exact unsigned min on packed 16-bit score keys. A3's integer logic
// supports the borrow calculation directly; interpreting keys as FP16
// for an arithmetic min would misorder negative values and NaNs.
__aicore__ inline void MinHotKeys(LocalTensor<uint16_t> keys, LocalTensor<uint16_t> candidate,
                                 LocalTensor<uint16_t> scratch, uint32_t count)
{
    auto a = keys.ReinterpretCast<int16_t>();
    auto b = candidate.ReinterpretCast<int16_t>();
    auto t0 = scratch.ReinterpretCast<int16_t>();
    auto t1 = t0[kHotSlotTile];
    auto t2 = t1[kHotSlotTile];
    Not(t0, a, count);
    PipeBarrier<PIPE_V>();
    And(t1, t0, b, count);
    Or(t0, t0, b, count);
    Sub(t2, a, b, count);
    PipeBarrier<PIPE_V>();
    And(t0, t0, t2, count);
    PipeBarrier<PIPE_V>();
    Or(t0, t0, t1, count);
    PipeBarrier<PIPE_V>();
    ShiftRight(t0, t0, static_cast<int16_t>(15), count);
    PipeBarrier<PIPE_V>();
    And(a, a, t0, count);
    Not(t0, t0, count);
    PipeBarrier<PIPE_V>();
    And(b, b, t0, count);
    PipeBarrier<PIPE_V>();
    Or(a, a, b, count);
    PipeBarrier<PIPE_V>();
}

// In the common causal prefix all routes use the same source offsets.
// The only differences in their visible lengths are at the last Q-1 tokens.
__aicore__ inline void HotOffsets(LocalTensor<int32_t> indices, LocalTensor<int32_t> clamp,
                                   LocalTensor<int32_t> owners, uint32_t start, uint32_t count, uint32_t n)
{
    Adds(indices, owners, -static_cast<int32_t>(start), n);
    PipeBarrier<PIPE_V>();
    Maxs(indices, indices, -1, n);
    PipeBarrier<PIPE_V>();
    Mins(indices, indices, static_cast<int32_t>(count), n);
    PipeBarrier<PIPE_V>();
    Mins(clamp, indices, 0, n);
    PipeBarrier<PIPE_V>();
    Muls(clamp, clamp, -static_cast<int32_t>(count + 1U), n);
    PipeBarrier<PIPE_V>();
    Add(indices, indices, clamp, n);
    PipeBarrier<PIPE_V>();
    auto bytes = indices.ReinterpretCast<uint32_t>();
    ShiftLeft(bytes, bytes, 1U, n);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ReadHotScoreTile(LocalTensor<uint16_t> tile, GlobalTensor<uint16_t> source,
                                        uint32_t valid, uint32_t count)
{
    SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    DataCopyPad(tile, source, DataCopyExtParams{1, valid * 2U, 0, 0, 0},
                DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    // At most Q-1 causal entries plus the out-of-tile sentinel.
    for (uint32_t i = valid; i <= count; ++i) tile.SetValue(i, kInvalidHotKey);
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
}

// Each AIV processes an aligned range of Hot Slots. Gather copies the raw
// halfword representation from score tiles in UB. Invalid or out-of-tile
// source IDs gather an appended 0xffff sentinel and never affect the min.
__aicore__ inline void PublishHotKeys(TPipe &pipe, const QlihTilingData &t, IO &io,
                                       GM_ADDR reverseAddr, GM_ADDR scoreAddr, int active)
{
    if (!t.hasReverse || active <= 0 || t.bitmapWords > kHotKeyLimit / 32) return;

    // All owner AIVs have finished planning before any peer reads their
    // snapshot. FE runs after the whole QLIH kernel, so disjoint suffix
    // slices may be written concurrently.
    SyncAll();
    const uint32_t slots = t.bitmapWords * 32U;
    const uint32_t lanes = 2U * GetBlockNum();
    const uint32_t partLimit = t.sourceCapacity > 131072U ? 2U : kMaxHotParts;
    const uint32_t parts = Min(t.bitmapWords, Max(1U, Min(partLimit, lanes / uint32_t(active))));
    if (parts == 0) return;
    const uint32_t maxLocalSlots = ((t.bitmapWords + parts - 1U) / parts) * 32U;
    const bool cacheOffsets = maxLocalSlots < kHotDenseSlots;
    const uint32_t keyWords = maxLocalSlots;
    const uint32_t scoreWords = keyWords + maxLocalSlots / 2U;
    // One large tile for sparse gathering, or two smaller tiles for dense
    // source aggregation. The same allocation also covers single-route jobs.
    constexpr uint32_t scoreArenaWords = (kHotScoreTile + 2U * kHotScorePadding) / 2U;
    static_assert(2U * (kHotAggregateTile + kHotScorePadding) <= 2U * scoreArenaWords);
    const uint32_t indexWords = scoreWords + scoreArenaWords;
    const uint32_t clampWords = indexWords + (cacheOffsets ? maxLocalSlots : kHotSlotTile);
    const uint32_t candidateWords = clampWords + kHotSlotTile;
    const uint32_t scratchWords = candidateWords + kHotSlotTile / 2;
    const uint32_t words = scratchWords + 3 * kHotSlotTile / 2;
    static_assert((kHotKeyLimit + kHotKeyLimit / 2U + scoreArenaWords + 4U * kHotSlotTile)
                  * sizeof(int32_t) < 192 * 1024);
    static_assert((kHotDenseSlots * 5U / 2U + scoreArenaWords + 3U * kHotSlotTile)
                  * sizeof(int32_t) < 192 * 1024);

    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, words * sizeof(int32_t));
    auto local = buf.Get<int32_t>();
    auto owners = local;
    auto keys = local[keyWords].ReinterpretCast<uint16_t>();
    auto scoreTile = local[scoreWords].ReinterpretCast<uint16_t>();
    auto indices = local[indexWords];
    auto clamp = local[clampWords];
    auto candidate = local[candidateWords].ReinterpretCast<uint16_t>();
    auto scratch = local[scratchWords].ReinterpretCast<uint16_t>();
    auto reverse = Ints(reverseAddr);
    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(scoreAddr));

    for (uint32_t job = GetBlockIdx(); job < uint32_t(active) * parts; job += lanes) {
        const uint32_t b = job / parts;
        const uint32_t part = job % parts;
        const uint64_t snap = uint64_t(b) * qlih_v1::SNAPSHOT_WIDTH;
        const int q = io.snap.GetValue(snap + 3);
        if (io.snap.GetValue(snap) != Steady || q < 1 || q > kRoutes ||
            (io.snap.GetValue(snap + 6) & ~qlih_v1::HOT_KEY_FLAG) != (1 << q) - 1) continue;
        const int row = io.snap.GetValue(snap + 1);
        const int capacity = io.snap.GetValue(snap + 5);
        const int actual = io.snap.GetValue(snap + 4);
        if (row < 0 || row >= int(t.poolSize) || capacity <= 0 || capacity > int(slots) ||
            actual < q || actual > int(t.sourceCapacity)) continue;

        const uint32_t begin = (uint32_t(t.bitmapWords) * part / parts) * 32U;
        const uint32_t end = (uint32_t(t.bitmapWords) * (part + 1U) / parts) * 32U;
        const uint32_t localSlots = end - begin;
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        Read(owners, reverse[uint64_t(row) * slots + begin], localSlots);
        Duplicate(keys, kInvalidHotKey, localSlots);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        PipeBarrier<PIPE_V>();

        const uint64_t base = uint64_t(b) * t.scoreRoutes * t.sourceCapacity;
        const bool aggregate = q > 1 && !cacheOffsets;
        const uint32_t tileSize = aggregate ? kHotAggregateTile : kHotScoreTile;
        auto routeTile = scoreTile[kHotAggregateTile + kHotScorePadding];
        for (uint32_t start = 0; start < uint32_t(actual); start += tileSize) {
            const uint32_t count = Min(tileSize, uint32_t(actual) - start);
            if (cacheOffsets) {
                // Few Hot Slots per AIV: avoid dense reduction of cold keys,
                // but build the offsets just once for every route in this tile.
                for (uint32_t offset = 0; offset < localSlots; offset += kHotSlotTile) {
                    const uint32_t n = Min(kHotSlotTile, localSlots - offset);
                    HotOffsets(indices[offset], clamp, owners[offset], start, count, n);
                }
            }
            if (aggregate) {
                // Dense Hot Slot ranges: reduce source keys first, so each
                // Hot Slot is gathered only once per source tile.
                ReadHotScoreTile(scoreTile, scores[base + uint64_t(q - 1) * t.sourceCapacity + start],
                                 count, count);
                for (int r = 0; r < q - 1; ++r) {
                    const uint32_t visible = actual - q + 1 + r;
                    const uint32_t valid = start < visible ? Min(count, visible - start) : 0U;
                    if (!valid) continue;
                    ReadHotScoreTile(routeTile, scores[base + uint64_t(r) * t.sourceCapacity + start], valid, count);
                    for (uint32_t i = 0; i < count; i += kHotSlotTile) {
                        MinHotKeys(scoreTile[i], routeTile[i], scratch, Min(kHotSlotTile, count - i));
                    }
                }
            }
            for (int r = 0; r < (aggregate ? 1 : q); ++r) {
                if (!aggregate) {
                    const uint32_t visible = actual - q + 1 + r;
                    const uint32_t valid = start < visible ? Min(count, visible - start) : 0U;
                    if (!valid) continue;
                    ReadHotScoreTile(scoreTile, scores[base + uint64_t(r) * t.sourceCapacity + start], valid, count);
                }
                for (uint32_t offset = 0; offset < localSlots; offset += kHotSlotTile) {
                    const uint32_t n = Min(kHotSlotTile, localSlots - offset);
                    auto tileIndices = cacheOffsets ? indices[offset] : indices;
                    if (!cacheOffsets) HotOffsets(tileIndices, clamp, owners[offset], start, count, n);
                    Gather(candidate.ReinterpretCast<half>(), scoreTile.ReinterpretCast<half>(),
                           tileIndices.ReinterpretCast<uint32_t>(), 0U, n);
                    PipeBarrier<PIPE_V>();
                    MinHotKeys(keys[offset], candidate, scratch, n);
                }
            }
        }
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        Store(io.copyDst[uint64_t(b) * kPlan + kHotKeyOffset + begin / 2],
              keys.ReinterpretCast<int32_t>(), localSlots / 2);
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        if (part == 0U) {
            // Other parts accept the flag while preparing their disjoint
            // slices. FE only observes this snapshot at kernel completion.
            local.SetValue(0, ((1 << q) - 1) | qlih_v1::HOT_KEY_FLAG);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(io.snap[snap + 6], local, 1);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    }
}

} // namespace qlih22
