// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "layout.h"
#include "simd_primitives.h"

namespace copy_sfa_pipeline {
// The scalar pipeline copies whole delay entries, including drain bubbles.
// Keep the sentinel first and both 64-bit words naturally aligned.
struct alignas(8) TileTask {
    int tile = -1, query = 0, valid = 0;
    uint8_t state = 0, parity = 0;
    bool first = false, last = false;
};
static_assert(sizeof(TileTask) == 16);

template <class Context, class Refiller, int QueryHeads = Heads>
class VectorPipeline {
    // Both AIVs still prepare 32 KV rows per half. Only the query head
    // dimension of the dual-destination QK/PV and softmax changes.
    static constexpr int Rows = QueryHeads / 2;
    const Context& a;
    int core, sub, kvCursor = 0, probabilityCursor = 0, tick = 0;
    TileTask delay[DelayDepth];
    Refiller refill;

    __aicore__ inline int OutputWidth() const
    {
        return QueryHeads == 32 ? a.heads : QueryHeads;
    }
    __aicore__ inline int OutputRows() const
    {
        return Max(0, Min(Rows, OutputWidth() - sub * Rows));
    }

    __aicore__ inline void Gather16(__ubuf__ uint8_t* raw, int lock, __gm__ int32_t* physical)
    {
        // Each aligned map stripe contains (low row, row gap) pairs.
        auto pairs = reinterpret_cast<__gm__ const uint64_t*>(physical);
        asc_lock(PIPE_MTE2, lock);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            auto dst = raw + i * 2 * RawPitch;
            const uint64_t pair = pairs[i];
            auto src = a.hbm + int64_t(uint32_t(pair)) * RowBytes;
            // The 39-bit DMA field excludes the first row. Check in row
            // units, independent of address arithmetic; zero wraps out.
            constexpr uint64_t MaxGapRows = 1 + ((1ULL << 39) - 1) / RowBytes;
            const uint64_t gapRows = pair >> 32;
            const uint64_t gap = gapRows * RowBytes;
            if (gapRows - 1 < MaxGapRows) {
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(dst, src, 2, RowBytes, 0, 0, false, uint8_t(0), gap,
                                                           RawPitch);
            } else {
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(dst, src, 1, RowBytes, 0, 0, false, uint8_t(0), uint64_t(0),
                                                           0);
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(dst + RawPitch, src + gap, 1, RowBytes, 0, 0, false,
                                                           uint8_t(0), uint64_t(0), 0);
            }
        }
        asc_unlock(PIPE_MTE2, lock);
    }

    __aicore__ inline void PrepareKvHalf(const TileTask& task, int half)
    {
        const int rawLock = 3 + half;
        auto raw = Raw(half);
        auto rows = a.physicalRows + int64_t(core + PlanRow(a, task.query)) * TopK + task.tile * TileRows + half * 64 +
                    sub * 32;
        Gather16(raw, rawLock, rows);
        Gather16(raw + 16 * RawPitch, rawLock, rows + 16);
        asc_lock(PIPE_V, rawLock);
        asc_lock(PIPE_V, 5);
        simd::Dequant16(raw, Dequant(0));
        asc_unlock(PIPE_V, 5);
        asc_unlock(PIPE_V, rawLock);
        const int ready = half * KvDepth + kvCursor;
        asc_sync_intra_wait(PIPE_MTE3, ready);
        asc_lock(PIPE_MTE3, 5);
        asc_copy_ub2l1(Kv(half, kvCursor) + sub * 512, Dequant(0), 36, 16, 1, 48);
        asc_unlock(PIPE_MTE3, 5);
        asc_lock(PIPE_V, rawLock);
        asc_lock(PIPE_V, 6);
        simd::Dequant16(raw + 16 * RawPitch, Dequant(1));
        asc_unlock(PIPE_V, 6);
        asc_unlock(PIPE_V, rawLock);
        asc_lock(PIPE_MTE3, 6);
        asc_copy_ub2l1(Kv(half, kvCursor) + (sub * 2 + 1) * 256, Dequant(1), 36, 16, 1, 48);
        asc_unlock(PIPE_MTE3, 6);
        asc_sync_intra_arrive(PIPE_MTE3, ready);
    }

    __aicore__ inline void Softmax(const TileTask& task)
    {
        auto maximum = MaxState(task.state);
        auto sum = SumState(task.state);
        auto correction = Correction(task.parity);
        asc_sync_intra_wait(PIPE_V, 14);
        asc_lock(PIPE_V, 2);
        if (task.valid == TileRows) {
            if (task.first)
                simd::OnlineSoftmax<Rows, true, false>(Scores(), maximum, sum, correction, Probability(), a.scale,
                                                       task.valid);
            else
                simd::OnlineSoftmax<Rows, false, false>(Scores(), maximum, sum, correction, Probability(), a.scale,
                                                        task.valid);
        } else {
            if (task.first)
                simd::OnlineSoftmax<Rows, true, true>(Scores(), maximum, sum, correction, Probability(), a.scale,
                                                      task.valid);
            else
                simd::OnlineSoftmax<Rows, false, true>(Scores(), maximum, sum, correction, Probability(), a.scale,
                                                       task.valid);
        }
        asc_unlock(PIPE_V, 2);
        asc_sync_intra_arrive(PIPE_V, 14);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int event = 6 + half * KvDepth + probabilityCursor;
            asc_sync_intra_wait(PIPE_MTE3, event);
            asc_lock(PIPE_MTE3, 2);
            // Softmax stores 8 NZ columns of pitch 33 blocks in UB. Pack
            // the two AIVs' rows together at a pitch of QueryHeads in L1.
            asc_copy_ub2l1(Kv(half, probabilityCursor) + ProbabilityOffset + sub * Rows * 16,
                           Probability() + half * 2112, 4, Rows, 33 - Rows, Rows);
            asc_unlock(PIPE_MTE3, 2);
            asc_sync_intra_arrive(PIPE_MTE3, event);
        }
        probabilityCursor = (probabilityCursor + 1) % KvDepth;
    }

    __aicore__ inline void Update(const TileTask& task)
    {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            // The first PV already occupies the accumulator. Its consumer
            // only needs to release the event for the next (+8192) PV.
            asc_sync_intra_wait(PIPE_V, 12 + half);
            if (task.last) {
                asc_lock(PIPE_V, half);
                auto sum = SumState(task.state);
                if (task.first)
                    simd::Accumulate<Rows, true, true>(Pv(half), Correction(task.parity), sum);
                else
                    simd::Accumulate<Rows, false, true>(Pv(half), Correction(task.parity), sum);
                asc_unlock(PIPE_V, half);
                asc_lock(PIPE_MTE3, half);
                // Even a subcore with no output heads gathers KV and must
                // release the PV event. Only suppress its GM store.
                if (OutputRows())
                    cannbotdsl_92::cannbotdsl_copy_ub2gm_align(
                        a.output + (int64_t(task.query) * OutputWidth() + sub * Rows) * ValueDim + half * 256,
                        (__ubuf__ bfloat16_t*)Pv(half) + 16384, OutputRows(), 512, uint8_t(4), uint64_t(1024), 1024);
                asc_unlock(PIPE_MTE3, half);
                asc_sync_intra_arrive(PIPE_MTE3, 12 + half);
            } else {
                if (!task.first) {
                    asc_lock(PIPE_V, half);
                    simd::Accumulate<Rows, false, false>(Pv(half), Correction(task.parity), SumState(task.state));
                    asc_unlock(PIPE_V, half);
                }
                asc_sync_intra_arrive(PIPE_V, 12 + half);
            }
        }
    }

    __aicore__ inline void ZeroQuery(int query)
    {
        // Dedicated scratch above the refill buffer; no tile state or
        // cube events belong to an empty query.
        auto row = Ub<bfloat16_t>(250624);
        asc_lock(PIPE_V, 8);
        simd::ZeroOutputRow(row);
        asc_unlock(PIPE_V, 8);
        asc_lock(PIPE_MTE3, 8);
        for (int head = 0; head < OutputRows(); ++head)
            cannbotdsl_92::cannbotdsl_copy_ub2gm_align(
                a.output + (int64_t(query) * OutputWidth() + sub * Rows + head) * ValueDim, row, 1, 1024, uint8_t(0),
                uint64_t(0), 0);
        asc_unlock(PIPE_MTE3, 8);
    }

    __aicore__ inline void Step(TileTask task)
    {
        // Read the retiring tile before recycling its slot. Default tasks
        // are bubbles, so startup and drain follow the same schedule.
        const auto output = delay[tick % DelayDepth];
        delay[tick % DelayDepth] = task;
        const auto dequant = delay[(tick + DelayDepth - 1) % DelayDepth];
        const auto softmax = delay[(tick + DelayDepth - 3) % DelayDepth];
        const bool hasKv = dequant.tile >= 0;
        if (hasKv) PrepareKvHalf(dequant, 0);
        if (softmax.tile >= 0) Softmax(softmax);
        if (hasKv) {
            PrepareKvHalf(dequant, 1);
            kvCursor = (kvCursor + 1) % KvDepth;
            if (refill.enabled) refill.Submit(refill.budget);
        }
        if (output.tile >= 0) Update(output);
        if (hasKv && refill.enabled) refill.Complete();
        ++tick;
    }

public:
    __aicore__ inline VectorPipeline(const Context& args, int coreId, int subId)
        : a(args), core(coreId), sub(subId), refill(args, coreId * 2 + subId)
    {
    }
    __aicore__ inline void Run(QueryRange range)
    {
        asc_sync_intra_arrive(PIPE_V, 14);
        asc_sync_intra_arrive(PIPE_V, 13);
        asc_sync_intra_arrive(PIPE_V, 12);
        MapQueries(a, range, core, sub);
        int state = 0;
        for (int query = range.begin; query < range.end; ++query) {
            int valid = ValidCount(a, query);
            if (!valid) {
                ZeroQuery(query);
                continue;
            }
            int tiles = (valid + TileRows - 1) / TileRows;
            int misses = refill.QueryMisses(query);
            int tile = Min(tiles, (misses + TileRows - 1) / TileRows);
            if (tile == tiles) tile = 0;
            for (int index = 0; index < tiles; ++index) {
                TileTask task;
                task.query = query;
                task.tile = tile;
                task.parity = tick % 2;
                task.state = state % 2;
                task.valid = Min(TileRows, valid - tile * TileRows);
                task.first = index == 0;
                task.last = index == tiles - 1;
                Step(task);
                // Step only gathers the preceding tile. Drain after its
                // independent work, before the next tick consumes this tile.
                if (refill.enabled && tile * TileRows < misses) refill.Finish();
                if (++tile == tiles) tile = 0;
            }
            ++state;
        }
        for (int i = 0; i < DelayDepth; ++i) Step(TileTask{});
        // Idle AIVs must also publish/drain union copies and join the barrier.
        if (refill.enabled) refill.Finish();
#pragma unroll
        for (int id = 0; id < 12; ++id) asc_sync_intra_wait(PIPE_MTE3, id);
    }
};
}  // namespace copy_sfa_pipeline
