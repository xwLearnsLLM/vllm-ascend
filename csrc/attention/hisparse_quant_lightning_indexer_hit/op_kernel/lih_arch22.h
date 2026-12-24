// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "lih_tiling.h"
#include "../../hisparse_fused_quant_lightning_indexer_hit/op_kernel/arch22/qlih_score.h"
#include "../../hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_arch22_plan.h"

namespace demand22 {
using namespace AscendC;
using namespace LIMtpC8Kernel;
using LIMtpC8ServiceVec::SetWaitFlag;
using qlih22::kTop;
using qlih22::kUnion;
using qlih22::kPlan;

struct ScoreType : LIType<int8_t, int8_t, bfloat16_t, int32_t, true, LI_LAYOUT::TND, LI_LAYOUT::PA_BSND> {
    static constexpr bool deferredSlots = true;
};

__aicore__ inline GlobalTensor<int32_t> Ints(GM_ADDR base)
{
    GlobalTensor<int32_t> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base));
    return x;
}

__aicore__ inline void Read(LocalTensor<int32_t> x, GlobalTensor<int32_t> g, int n)
{
    if (n) DataCopyPad(x, g, DataCopyExtParams{1, uint32_t(n) * 4U, 0, 0, 0},
                       DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

__aicore__ inline void Write(GlobalTensor<int32_t> g, LocalTensor<int32_t> x, int n)
{
    if (n) DataCopyPad(g, x, DataCopyExtParams{1, uint32_t(n) * 4U, 0, 0, 0});
}

// After the score reduction each AIV owns a complete query. The subsequent
// owner of each request reads only its sorted Miss prefixes on the usual path.
struct Selector {
    static constexpr int kTile = 65536;
    static constexpr int kWords = 22 * kTop + 32;
    static constexpr int kScratch = 4 * kUnion;
    static constexpr int kCounts = 22 * kTop;
    static_assert(kWords * sizeof(int) < 192 * 1024);
    static_assert(5 * kTop + kTile / 2 + 16 <= kCounts);
    GlobalTensor<int32_t> ends, meta, empty, src, dst, counts, copySrc, copyDst, copies;
    GlobalTensor<int16_t> slots;
    LocalTensor<int32_t> ub;
    int pitch, depth;

    // One DMA for a 64K slot map. Sentinels just outside each tile make
    // out-of-tile indices contribute -2 to Max. Keep padding at -1.
    __aicore__ inline void Lookup(int b, int length)
    {
        auto ids = ub;
        auto offset = ub[kTop];
        auto found = ub[2 * kTop].ReinterpretCast<int16_t>();
        auto tileResult = found[kTop];
        auto window = ub[5 * kTop].ReinterpretCast<int16_t>();
        Duplicate(found, int16_t(-2), kTop);
        for (int base = 0; base < length; base += kTile) {
            int n = length - base < kTile ? length - base : kTile;
            int aligned = (n + 15) & ~15;
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            DataCopy(window[16], slots[uint64_t(b) * pitch + base], aligned);
            Duplicate(window, int16_t(base ? -2 : -1), 16);
            Duplicate(window[16 + aligned], int16_t(-2), 16);
            Adds(offset, ids, 16 - base, kTop);
            PipeBarrier<PIPE_V>();
            Maxs(offset, offset, 0, kTop);
            PipeBarrier<PIPE_V>();
            Mins(offset, offset, 16 + aligned, kTop);
            PipeBarrier<PIPE_V>();
            Muls(offset, offset, 2, kTop);
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            PipeBarrier<PIPE_V>();
            Gather(tileResult.ReinterpretCast<uint16_t>(), window.ReinterpretCast<uint16_t>(),
                   offset.ReinterpretCast<uint32_t>(), 0U, uint32_t(kTop));
            PipeBarrier<PIPE_V>();
            Max(found, found, tileResult, kTop);
            PipeBarrier<PIPE_V>();
        }
        auto tmp = ub[3 * kTop].ReinterpretCast<float>();
        Cast(tmp, found, RoundMode::CAST_NONE, kTop);
        PipeBarrier<PIPE_V>();
        Cast(offset, tmp, RoundMode::CAST_RINT, kTop);
        PipeBarrier<PIPE_V>();
    }

    // Keep hit order. Sort just the compacted prefix. The index fits
    // exactly into float for all supported sequence lengths.
    __aicore__ inline void Partition(int row)
    {
        auto mask = ub[2 * kTop].ReinterpretCast<uint8_t>();
        auto misses = ub[3 * kTop];
        auto hits = ub[4 * kTop];
        auto targets = ub[5 * kTop];
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        CompareScalar(mask, ub[kTop], -2, CMPMODE::EQ, kTop);
        PipeBarrier<PIPE_V>();
        uint64_t size = 0;
        GatherMask(misses, ub, mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
        PipeBarrier<PIPE_V>();
        const int n = static_cast<int>(size);
        if (n < kTop) {
            Not(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), kTop / 16);
            PipeBarrier<PIPE_V>();
            GatherMask(hits, ub, mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
            GatherMask(targets, ub[kTop], mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTop), params, size);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(src[row * kTop + n], hits, kTop - n);
            Write(dst[row * kTop + n], targets, kTop - n);
        }
        if (n) {
            const int m = n <= 128 ? 128 : (n <= 512 ? 512 : kTop);
            auto keys = ub[6 * kTop].ReinterpretCast<float>();
            auto pairs = ub[7 * kTop].ReinterpretCast<float>();
            auto tmp = ub[9 * kTop].ReinterpretCast<float>();
            auto payload = misses.ReinterpretCast<uint32_t>();
            Duplicate(keys, -1.0e20f, m);
            PipeBarrier<PIPE_V>();
            Cast(keys, misses, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Muls(keys, keys, -1.0f, n);
            PipeBarrier<PIPE_V>();
            LIMtpC8ServiceVec::SortAll(pairs, keys, payload, tmp, m);
            LIMtpC8ServiceVec::ExtractIndex(ub.ReinterpretCast<uint32_t>(), pairs.ReinterpretCast<uint32_t>(), m);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(src[row * kTop], ub, n);
        }
        Count(counts[row], n);
    }

    __aicore__ inline void Count(GlobalTensor<int32_t> out, int n)
    {
        ub.SetValue(kCounts, n);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        Write(out, ub[kCounts], 1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Row(int row, int b)
    {
        if (b < 0 || !meta.GetValue(6 * b + 5)) {
            Duplicate(ub, -1, kTop);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            if (b < 0) Write(src[row * kTop], ub, kTop);
            Write(dst[row * kTop], ub, kTop);
            Count(counts[row], 0);
            return;
        }
        Read(ub, src[row * kTop], kTop);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        Lookup(b, meta.GetValue(6 * b + 4));
        Partition(row);
    }

    // Empty slots have already been invalidated. Protect hits only when
    // the union overflows the reserve. The overflow scan ignores scores.
    __aicore__ inline bool Spill(qlih22::Merge &plan, int begin, int used, int n)
    {
        auto scratch = ub[kScratch];
        Duplicate(scratch, 0, qlih22::kWords);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        plan.used = reinterpret_cast<__ubuf__ uint32_t *>(scratch.GetPhyAddr());
        for (int i = 0; i < used; ++i) plan.Protect(plan.dest[i]);
        auto row = scratch[qlih22::kWords];
        for (int r = 0; r < plan.routes; ++r) {
            if (plan.lengths[r] == kTop) continue;
            Read(row, dst[(begin + r) * kTop], kTop);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (int i = plan.lengths[r]; i < kTop; ++i) {
                const int slot = row.GetValue(i);
                if (slot >= plan.capacity) return false;
                if (slot >= 0) plan.Protect(slot);
            }
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
        for (int j = 0; used < n && j < plan.capacity; ++j) {
            if (!plan.Test(plan.used, j)) plan.dest[used++] = j;
        }
        return used == n;
    }

    __aicore__ inline int Allocate(int b, int begin, int q)
    {
        int capacity = meta.GetValue(b * 6 + 1);
        int free = meta.GetValue(b * 6 + 2);
        if (capacity < 0 || capacity > depth || free < 0 || free > capacity) return -1;
        qlih22::Merge plan;
        auto base = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
        plan.sources = base;
        plan.slots = base + kUnion;
        plan.ids = base + 2 * kUnion;
        plan.dest = base + 3 * kUnion;
        plan.routes = q;
        plan.capacity = capacity;
        Read(ub[kCounts], counts[begin], q);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        int sum = 0;
        for (int r = 0; r < q; ++r) {
            int len = ub.GetValue(kCounts + r);
            if (len < 0 || len > kTop) return -1;
            plan.lengths[r] = len;
            sum += len;
            Read(ub[r * kTop], src[(begin + r) * kTop], len);
        }
        if (!sum) return 0;
        // The sum bounds the union. Prefetch these slots while loading
        // the prefixes, including the cold case where every slot is free.
        Read(ub[3 * kUnion], empty[uint64_t(b) * depth], free < sum ? free : sum);
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        int n = plan.MergePrefixes(meta.GetValue(b * 6 + 4));
        if (n < 0 || n > capacity || (n > free && !Spill(plan, begin, free, n))) return -1;
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
        Write(copySrc[uint64_t(b) * kPlan], ub[2 * kUnion], n);
        Write(copyDst[uint64_t(b) * kPlan], ub[3 * kUnion], n);
        // Convert per-route union ranks back into actual slots.
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        for (int r = 0; r < q; ++r) {
            const int len = plan.lengths[r];
            if (!len) continue;
            auto offsets = ub[r * kTop].ReinterpretCast<uint32_t>();
            auto ranks = ub[kUnion + r * kTop];
            ShiftLeft(offsets, ranks.ReinterpretCast<uint32_t>(), 2U, len);
            PipeBarrier<PIPE_V>();
            Gather(ranks.ReinterpretCast<float>(), ub[3 * kUnion].ReinterpretCast<float>(), offsets, 0U, len);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Write(dst[(begin + r) * kTop], ranks, len);
        }
        return n;
    }

    __aicore__ inline void Process(TPipe &pipe, int active, int batch, int total)
    {
        TBuf<TPosition::VECCALC> buf;
        pipe.InitBuffer(buf, kWords * sizeof(int32_t));
        ub = buf.Get<int32_t>();
        int lane = GetBlockIdx(), step = 2 * GetBlockNum();
        int b = 0;
        for (int i = lane; i < total; i += step) {
            while (b < active && i >= ends.GetValue(b)) ++b;
            Row(i, b < active ? b : -1);
        }
        SyncAll();
        for (int i = lane; i < batch; i += step) {
            int begin = i && i < active ? ends.GetValue(i - 1) : 0;
            int n = i < active ? Allocate(i, begin, ends.GetValue(i) - begin) : 0;
            Count(copies[i], n);
        }
    }
};

__aicore__ inline void Run(TPipe &pipe, const LihTilingData &t, GM_ADDR weights, GM_ADDR qs, GM_ADDR query,
    GM_ADDR ks, GM_ADDR key, GM_ADDR table, GM_ADDR ends, GM_ADDR lengths, GM_ADDR valid, GM_ADDR slots,
    GM_ADDR empty, GM_ADDR meta, GM_ADDR scores, GM_ADDR src, GM_ADDR dst, GM_ADDR counts,
    GM_ADDR copySrc, GM_ADDR copyDst, GM_ADDR copies, GM_ADDR workspace)
{
    const auto end = Ints(ends);
    const auto info = Ints(meta);
    int active = Ints(valid).GetValue(0);
    int last = 0;
    bool ok = active >= 0 && uint32_t(active) <= t.batchSize;
    for (int i = 0; ok && i < active; ++i) {
        int e = end.GetValue(i);
        int length = Ints(lengths).GetValue(i);
        ok = e > last && e - last <= 4 && uint32_t(e) <= t.totalQueryRows && length >= e - last &&
             uint32_t(length) <= t.sourceCapacity && uint32_t(length) <= t.slotPitch &&
             length == info.GetValue(i * 6 + 4) && e - last == info.GetValue(i * 6 + 3);
        last = e;
    }
    if (!ok) active = 0;
    if (active) {
        QlihTilingData data{};
        data.usedCoreNum = t.usedCoreNum;
        data.batchSize = t.batchSize;
        data.totalQueryRows = t.totalQueryRows;
        data.indexHeads = t.indexHeads;
        data.maxBlockNumPerBatch = t.maxBlockNumPerBatch;
        data.sourceCapacity = t.sourceCapacity;
        data.weightStride = t.weightStride;
        data.keyStride = t.keyStride;
        data.scaleStride = t.scaleStride;
        data.queryTileSize = t.queryTileSize;
        data.kvBlockSize = qlih::BLOCK_SIZE;
        data.scoreRoutes = qlih::SMALL_ROUTES;
        LIMtpC8Preload<ScoreType> li;
        li.Init(query, key, weights, qs, ks, nullptr, nullptr, ends, lengths,
                nullptr, nullptr, nullptr, nullptr, table, nullptr, src, dst, scores, nullptr,
                workspace, &data, active, last, &pipe);
        li.Process();
    }
    if ASCEND_IS_AIV {
        SyncAll();
        pipe.Reset();
        Selector op;
        op.ends = end;
        op.meta = info;
        op.empty = Ints(empty);
        op.slots.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(slots));
        op.src = Ints(src);
        op.dst = Ints(dst);
        op.counts = Ints(counts);
        op.copySrc = Ints(copySrc);
        op.copyDst = Ints(copyDst);
        op.copies = Ints(copies);
        op.depth = t.depth;
        op.pitch = t.slotPitch;
        op.Process(pipe, active, t.batchSize, t.totalQueryRows);
    }
}
} // namespace demand22
