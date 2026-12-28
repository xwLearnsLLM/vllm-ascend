// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_schedule.h"
#include "qlih_score_cube.h"
#include "qlih_score_pool.h"
#include "qlih_score_vector.h"
#include "qlih_ld.h"
#include "../qlih_query_rows.h"
#include "qlih_slots.h"
#include "qlih_wide_plan.h"

namespace qlih::demand {
template <typename T>
__aicore__ inline AscendC::GlobalTensor<T> GM(GM_ADDR ptr)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return tensor;
}

// Match the first AIV's eviction policy on 910C. TopK still uses every
// query, but only one score row per request crosses the operator boundary.
__simt_vf__ __launch_bounds__(LANES) inline void PoolScores(__gm__ const uint16_t* in, __gm__ uint16_t* out,
                                                            uint32_t length, uint32_t q, uint32_t pitch, uint32_t start,
                                                            uint32_t part, uint32_t parts)
{
    const uint32_t first = length - q + 1U;
    for (uint32_t i = start + part * LANES + threadIdx.x; i < length; i += parts * LANES) {
        uint16_t key = i < first ? L2Load(in + i) : 65535U;
        if (q >= 3U && i <= first) {
            const uint16_t next = L2Load(in + pitch + i);
            if (i == first || next > key) key = next;
        }
        L2Store(out + i, key);
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void Invalidate(__gm__ int* src, __gm__ int* dst, __gm__ int* counts, int q)
{
    for (int i = threadIdx.x; i < q; i += LANES) L2Store(counts + i, 0);
    for (int i = threadIdx.x; i < q * TOPK; i += LANES) {
        L2Store(src + i, -1);
        L2Store(dst + i, -1);
    }
    asc_threadfence();
}

// Use the same cache-bypassing store as DemandPlan and WidePlan. Scalar
// stores from different AIVs can overwrite adjacent counts on replay.
__simt_vf__ __launch_bounds__(LANES) inline void PublishCount(__gm__ int* out, int value)
{
    if (!threadIdx.x) L2Store(out, value);
    asc_threadfence();
}

struct Inputs {
    __gm__ int *ends, *lengths, *meta, *empty;
    __gm__ int16_t* slots;
    __gm__ int *topSrc, *topDst, *topCounts, *copySrc, *copyDst, *copyCounts;
};

struct Segment {
    uint32_t b, begin, q, a;
};

// Reuse QLIv2 scoring, histogram TopK and split reductions. There is no
// prior generation, reverse-pool prefetch, fill mode or candidate schedule.
class Kernel {
public:
    Inputs x;
    LihTilingData t;

    __aicore__ inline void Run(AscendC::TPipe* pipe, QueryRows rows, GM_ADDR weights, GM_ADDR qScale, GM_ADDR query,
                               GM_ADDR kScale, GM_ADDR key, GM_ADDR table, GM_ADDR scores, GM_ADDR ws)
    {
        aiv = g_coreType == AscendC::AIV;
        core = AscendC::GetBlockIdx() / (aiv ? 2U : 1U);
        lane = AscendC::GetBlockIdx();
        tile = t.queryTileSize;
        pipe->InitBuffer(buffer, UB_BYTES);
        arena = buffer.Get<uint8_t>();
        const uint32_t active = rows.active, last = rows.last, maxQ = rows.maxQ;
        const bool wide = maxQ > SMALL_ROUTES;
        requestShards = !wide && active > 1U && maxQ > 1U;
        groups = wide ? (maxQ + tile - 1U) / tile : SMALL_ROUTES / tile;
        pairEnabled = t.indexHeads == 32U && !requestShards;
        GlobalSchedule schedule;
        // Balance wide tiles by row cost first. If a split cannot retain a
        // full causal TopK on each side, retry with equal page weights.
        const bool global = !requestShards && (TryGlobalSchedule(schedule, active, wide) ||
                                               (wide && TryGlobalSchedule(schedule, active, false)));
        // One long Q1 row per MIX group allows both AIVs to cooperate
        // without creating additional S2 shards or reading Key twice.
        const bool splitSingleQuery = global && !schedule.count && maxQ == 1U && t.indexHeads == 32U &&
                                      active == t.usedCoreNum && schedule.maxVisible <= 2U * SINGLE_PASS_TOKENS;
        Segment req;
        if (active) {
            auto blocks = GM<int32_t>(table);
            payload = GM<uint32_t>(ws);
            const uint32_t slots =
                t.usedCoreNum <= A5_GLOBAL_MAX_CORES ? A5_GLOBAL_SLOT_MULTIPLIER * t.usedCoreNum : t.usedCoreNum;
            keys = GM<uint16_t>(ws + slots * SMALL_ROUTES * TOPK * sizeof(uint32_t));
            scoreOutput = scores;
            scoreScratch = ws + uint64_t(slots) * SMALL_ROUTES * TOPK * (sizeof(uint32_t) + sizeof(uint16_t));
            QliV2ScoreVectorLayout layout;
            BuildScoreVectorLayout(t.indexHeads, tile, layout);
            const bool disableKeyL2 = active > 1U && !HasSharedKeyPages(blocks, active);
            if (aiv) {
                vec.Init(arena, layout, t.indexHeads, tile, lane, t.weightStride, t.scaleStride, t.maxBlockNumPerBatch,
                         t.sourceCapacity, GM<bfloat16_t>(weights), GM<float>(qScale), GM<float>(kScale), blocks,
                         GM<uint16_t>(scoreOutput), disableKeyL2);
                vec.AllocEvents();
            } else {
                cube.Init(pipe, arena, t.indexHeads, tile, pairEnabled, t.keyStride, t.maxBlockNumPerBatch,
                          GM<fp8_e4m3fn_t>(query), GM<fp8_e4m3fn_t>(key), blocks, disableKeyL2);
                cube.AllocEvents();
            }
            const uint32_t jobs = active * groups;
            Shard s;
            stripes = Stripes{t.usedCoreNum, jobs};
            balanced = !global && groups == 1 && jobs < t.usedCoreNum && jobs * 7 >= t.usedCoreNum &&
                       t.usedCoreNum % jobs != 0;
            for (uint32_t b = 0; balanced && b < active; ++b) {
                balanced = x.lengths[b] >= Stripes::UNITS * TOPK + SMALL_ROUTES - 1;
            }
            const bool dense = balanced && !stripes.Compact();
            if (splitSingleQuery) {
                Read(req, core);
                ProcessSingleQuery(req);
            } else if (global) {
                uint32_t split = 0;
                for (uint32_t job = schedule.firstJob; job <= schedule.lastJob; ++job) {
                    while (split < schedule.count && schedule.tasks[split].job < job) ++split;
                    if (split < schedule.count && schedule.tasks[split].job == job) {
                        schedule.Assign(s, split, core);
                        Process(s, false, 0, true, schedule.FirstSlot(split));
                    } else {
                        s = Shard{job, core, 1U, 1U, 0U, 0U};
                        Process(s, false, 0, true);
                    }
                }
            } else if (balanced) {
                // All partials die at the AIV barrier before allocating slots.
                static_assert(Stripes::PARTS * SMALL_ROUTES * TOPK <= PLAN);
                if (dense) {
                    payload = GM<uint32_t>((GM_ADDR)x.copySrc);
                    keys = GM<uint16_t>((GM_ADDR)x.copyDst);
                } else {
                    // C+B <= 1.5C int32 payload slots in ws (3B < C)
                    // and <= 8B uint16 score slots in copySrc (C <= 7B).
                    static_assert(8 * SMALL_ROUTES * TOPK * sizeof(uint16_t) <= PLAN * sizeof(int));
                    keys = GM<uint16_t>((GM_ADDR)x.copySrc);
                }
                uint32_t end = stripes.Boundary(core + 1);
                for (s.job = stripes.Boundary(core) / Stripes::UNITS; s.job * Stripes::UNITS < end; ++s.job)
                    Process(s, false);
            } else {
                s.Assign(core, t.usedCoreNum, jobs);
                for (; s.job < jobs; s.job += t.usedCoreNum) Process(s, false);
            }
            if (!aiv) {
                cube.FreeEvents();
                return;
            }
            vec.FreeEvents();
            AivPhaseBarrier();
            if (splitSingleQuery) {
                // Each AIV reads one contiguous half after both producers
                // have written the alternating score pages.
                vec.SelectSingleQueryHalf(req.a, uint64_t(core) * 2U * TOPK, payload, keys);
                GlobalWritePipeBarrier();
                AivPhaseBarrier();
                if (lane < active) {
                    Read(req, lane);
                    Bind(req);
                    ld.Init(arena);
                    ld.MergeRow(payload, keys, uint64_t(lane) * 2U * TOPK, 2U);
                    vec.Sink().Publish(arena, ld.SelectedPayload(), req.begin);
                }
                GlobalWritePipeBarrier();
                AivPhaseBarrier();
            } else if (global) {
                if (schedule.mergeRows) {
                    MergeGlobal(schedule);
                    GlobalWritePipeBarrier();
                    AivPhaseBarrier();
                }
            } else if (jobs < t.usedCoreNum) {
                ld.Init(arena);
                if (balanced) {
                    for (uint32_t i = lane; i < jobs * tile; i += 2 * t.usedCoreNum) {
                        s.job = i % jobs;
                        Process(s, true, i / jobs);
                    }
                } else {
                    s.Assign(core, t.usedCoreNum, jobs);
                    Process(s, true);
                }
                GlobalWritePipeBarrier();
                AivPhaseBarrier();
            }
        }
        if (!aiv) return;
        // All score stores are visible after the preceding TopK barrier.
        const uint32_t workers = 2U * t.usedCoreNum;
        if (active) {
            for (uint32_t b = lane % active; b < active; b += workers) {
                if (!Read(req, b) || !x.meta[uint64_t(b) * META_WIDTH + OFFLOAD_COUNT]) continue;
                // For an inline prefix only one AIV handles the Q-1 tail:
                // row one's last key (Q >= 3), then protected tokens. This
                // also covers tails beyond the first query tile's last page.
                const bool inlinePrefix = InlineScorePrefix(req);
                if (inlinePrefix && (req.q == 1U || lane >= active)) continue;
                const uint32_t first = req.a - req.q + 1U;
                uint32_t start = inlinePrefix ? first : 0U;
                const uint32_t part = lane / active;
                const uint32_t parts = active >= workers ? 1U : 1U + (workers - 1U - b) / active;
                if (tile == 2U && req.q >= 3U && first > TOPK) {
                    const uint32_t vectors = first / VECTOR_U16_LANES;
                    PoolScorePrefix(arena, GM<uint16_t>(scoreScratch)[uint64_t(req.begin) * t.sourceCapacity],
                                    GM<uint16_t>(scoreOutput)[uint64_t(b) * t.sourceCapacity], t.sourceCapacity,
                                    vectors, part, parts);
                    // Leave the partial vector and causal suffix to one AIV.
                    static_assert((VECTOR_U16_LANES - 1) + (MAX_ROUTES - 1) <= LANES);
                    if (part != 0U) continue;
                    start = vectors * VECTOR_U16_LANES;
                }
                asc_vf_call<PoolScores>(
                    dim3(LANES),
                    reinterpret_cast<__gm__ uint16_t*>(scoreScratch) + uint64_t(req.begin) * t.sourceCapacity,
                    reinterpret_cast<__gm__ uint16_t*>(scoreOutput) + uint64_t(b) * t.sourceCapacity, req.a, req.q,
                    t.sourceCapacity, start, part, parts);
                VectorPipeBarrier();
            }
        }
        if (!lane && last < t.totalQueryRows) ClearRange(last, t.totalQueryRows);
        for (uint32_t b = lane; b < t.batchSize; b += 2U * t.usedCoreNum) {
            const bool present = b < active && Read(req, b);
            if (present && x.meta[uint64_t(b) * META_WIDTH + OFFLOAD_COUNT]) {
                Allocate(req);
            } else {
                asc_vf_call<PublishCount>(dim3(LANES), x.copyCounts + b, b < active && !present ? -1 : 0);
                VectorPipeBarrier();
            }
        }
        GlobalWritePipeBarrier();
    }

private:
    __aicore__ inline void ClearRange(uint32_t begin, uint32_t end)
    {
        uint64_t offset = uint64_t(begin) * TOPK;
        asc_vf_call<Invalidate>(dim3(LANES), x.topSrc + offset, x.topDst + offset, x.topCounts + begin,
                                int(end - begin));
        VectorPipeBarrier();
    }

    __aicore__ inline bool Read(Segment& r, uint32_t b)
    {
        r.b = b;
        r.begin = b ? x.ends[b - 1] : 0U;
        r.q = x.ends[b] - r.begin;
        r.a = x.lengths[b];
        return r.q && r.q <= t.scoreRoutes && r.a >= r.q && r.a <= t.sourceCapacity && r.a <= t.slotPitch;
    }

    __aicore__ inline bool HasSharedKeyPages(const AscendC::GlobalTensor<int32_t>& blocks, uint32_t active)
    {
        if (active < 2U) return false;
        Segment first;
        if (!Read(first, 0U)) return false;
        const int32_t firstBlock = blocks.GetValue(0U);
        if (firstBlock < 0) return false;
        for (uint32_t b = 1U; b < active; ++b) {
            const uint64_t row = uint64_t(b) * t.maxBlockNumPerBatch;
            if (blocks.GetValue(row) != firstBlock) return false;
            Segment request;
            if (!Read(request, b)) return false;
            // Probe the common visible prefix without scanning the block table.
            const uint32_t commonLength = request.a < first.a ? request.a : first.a;
            const uint32_t last = (commonLength - 1U) / BLOCK_SIZE;
            if (last >= t.maxBlockNumPerBatch) return false;
            const uint32_t probes[] = {last / 2U, last};
            for (uint32_t page : probes) {
                if (page == 0U) continue;
                const int32_t physical = blocks.GetValue(page);
                if (physical < 0 || blocks.GetValue(row + page) != physical) return false;
            }
        }
        return true;
    }

    __aicore__ inline bool ReadGlobalTasks(GlobalSchedule& schedule, uint32_t active, bool place)
    {
        for (uint32_t b = 0; b < active; ++b) {
            Segment r;
            if (!Read(r, b)) return false;
            for (uint32_t route = 0; route < r.q; route += tile) {
                uint32_t rows = r.q - route < tile ? r.q - route : tile;
                uint32_t visible = r.a - r.q + route + rows;
                const uint32_t job = b * groups + route / tile;
                if (place) {
                    const uint64_t end = schedule.position + (visible + BLOCK_SIZE - 1U) / BLOCK_SIZE;
                    if (!schedule.Place({job, rows, 0, 0, schedule.position, end}, core)) return false;
                } else if (!schedule.Add(job, visible, rows)) {
                    return false;
                }
            }
        }
        return true;
    }

    __aicore__ inline bool TryGlobalSchedule(GlobalSchedule& schedule, uint32_t active, bool weighted)
    {
        schedule.Reset(weighted);
        if (!active || t.usedCoreNum > A5_GLOBAL_MAX_CORES || !ReadGlobalTasks(schedule, active, false) ||
            !schedule.Begin(t.usedCoreNum))
            return false;
        if (schedule.taskCount <= A5_GLOBAL_MAX_CORES) {
            // Place copies of the cached tiles; compacting the split list
            // only overwrites entries already consumed by this pass.
            for (uint32_t i = 0; i < schedule.taskCount; ++i) {
                if (!schedule.Place(schedule.tasks[i], core)) return false;
            }
        } else if (!ReadGlobalTasks(schedule, active, true)) {
            return false;
        }
        return schedule.Finish();
    }

    __aicore__ inline uint32_t MergeGroups(uint32_t parts)
    {
        // Each first-level reducer fits one full LD window.
        return (parts + PARTIAL_TOPK_PARTS_PER_ITERATION - 1U) / PARTIAL_TOPK_PARTS_PER_ITERATION;
    }

    __aicore__ inline void MergeGlobalRows(const GlobalSchedule& schedule, uint32_t index, uint32_t rowBegin,
                                           uint32_t rowEnd, uint32_t groupCount = 1, uint32_t groupIndex = 0,
                                           bool finalLevel = false)
    {
        const auto& task = schedule.tasks[index];
        Segment r;
        if (!Read(r, task.job / groups)) return;
        const uint32_t route = (task.job % groups) * tile;
        const uint32_t parts = task.last - task.first + 1U;
        const uint32_t width = (parts + groupCount - 1U) / groupCount;
        ld.Init(arena);
        if (groupCount == 1 || finalLevel) Bind(r);
        for (uint32_t row = rowBegin; row < rowEnd; ++row) {
            const uint64_t base = PartialRowOffset(schedule.FirstSlot(index), parts, tile, row);
            if (groupCount > 1 && !finalLevel) {
                const uint32_t first = groupIndex * width;
                const uint32_t count = parts - first < width ? parts - first : width;
                const uint64_t offset = base + static_cast<uint64_t>(first) * TOPK;
                ld.MergeRow(payload, keys, offset, count, 1U, true);
                ld.StorePartial(payload, keys, offset);
            } else {
                ld.MergeRow(payload, keys, base, finalLevel ? groupCount : parts, finalLevel ? width : 1U);
                vec.Sink().Publish(arena, ld.SelectedPayload(), r.begin + route + row);
            }
        }
    }

    __aicore__ inline void MergeGlobal(const GlobalSchedule& schedule)
    {
        const uint32_t aivs = 2U * t.usedCoreNum;
        uint32_t load = 0, parallelWorkers = 0;
        for (uint32_t i = 0; i < schedule.count; ++i) {
            const auto& task = schedule.tasks[i];
            const uint32_t parts = task.last - task.first + 1U;
            load += parts * task.rows;
            parallelWorkers += MergeGroups(parts) * task.rows;
        }
        constexpr uint32_t firstMergeLane = 0;
        const uint32_t workers = aivs - firstMergeLane;
        // Only add the second reduction phase when all first-level groups
        // can be processed concurrently. Otherwise keep a single reduction.
        const bool parallel = parallelWorkers > schedule.mergeRows && parallelWorkers <= workers;
        const uint32_t targetLoad = (load + workers - 1U) / workers;
        uint32_t spare = workers - schedule.count;
        uint32_t nextLane = firstMergeLane;
        for (uint32_t i = 0; i < schedule.count; ++i) {
            const auto& task = schedule.tasks[i];
            const uint32_t parts = task.last - task.first + 1U;
            if (parallel) {
                const uint32_t groupCount = MergeGroups(parts);
                const uint32_t lanes = groupCount * task.rows;
                if (lane >= nextLane && lane - nextLane < lanes) {
                    uint32_t local = lane - nextLane;
                    uint32_t row = local / groupCount;
                    MergeGlobalRows(schedule, i, row, row + 1U, groupCount, local % groupCount);
                }
                nextLane += lanes;
                continue;
            }

            // LIM's load-weighted assignment: reserve one AIV for each
            // split tile, then share the remaining budget by merge work.
            uint32_t desired = parts * task.rows / targetLoad;
            if (!desired) desired = 1U;
            uint32_t rowsPerAiv = (task.rows + desired - 1U) / desired;
            uint32_t lanes = (task.rows + rowsPerAiv - 1U) / rowsPerAiv;
            if (lanes > spare + 1U) lanes = spare + 1U;
            if (lane >= nextLane && lane - nextLane < lanes) {
                uint32_t local = lane - nextLane;
                uint32_t begin = local * rowsPerAiv;
                uint32_t end = local + 1U == lanes ? task.rows : begin + rowsPerAiv;
                MergeGlobalRows(schedule, i, begin, end);
            }
            spare -= lanes - 1U;
            nextLane += lanes;
        }
        if (parallel) {
            // Each group has overwritten only its own first fragment slot.
            // Keep the original group order for equal-score tie selection.
            GlobalWritePipeBarrier();
            AivPhaseBarrier();
            nextLane = firstMergeLane;
            for (uint32_t i = 0; i < schedule.count; ++i) {
                const auto& task = schedule.tasks[i];
                const uint32_t parts = task.last - task.first + 1U;
                const uint32_t groupCount = MergeGroups(parts);
                const uint32_t lanes = groupCount * task.rows;
                if (groupCount > 1U && lane >= nextLane && lane - nextLane < lanes) {
                    uint32_t local = lane - nextLane;
                    if (local % groupCount == 0U) {
                        uint32_t row = local / groupCount;
                        MergeGlobalRows(schedule, i, row, row + 1U, groupCount, 0U, true);
                    }
                }
                nextLane += lanes;
            }
        }
    }

    __aicore__ inline void Bind(const Segment& r)
    {
        auto& sink = vec.Sink();
        sink.slots =
            x.meta[uint64_t(r.b) * META_WIDTH + OFFLOAD_COUNT] ? x.slots + uint64_t(r.b) * t.slotPitch : nullptr;
        sink.src = x.topSrc;
        sink.dst = x.topDst;
        sink.counts = x.topCounts;
    }

    __aicore__ inline bool InlineScorePrefix(const Segment& r) const
    {
        // With four-row tiles, Q3+ places rows zero and one on the same
        // AIV. Q3+ on two-row tiles still needs cross-AIV pooling. Short
        // groups can bypass score generation and keep their original path.
        return (r.q <= 2U || tile == SMALL_ROUTES) && r.a - r.q + 1U > TOPK;
    }

    __aicore__ inline uint64_t BindScores(const Segment& r, uint32_t group)
    {
        // Only the owner of query zero publishes the prefix. Interleaved
        // Q1 uses both AIVs. Later tiles still write independent TopK rows.
        const bool publish = group == 0U && InlineScorePrefix(r) && (r.q == 1U || !(lane & 1U)) &&
                             x.meta[uint64_t(r.b) * META_WIDTH + OFFLOAD_COUNT];
        const uint32_t length = publish ? r.a - r.q + 1U : 0U;
        const bool direct = publish && r.q <= 2U;
        vec.SetScoreStorage(GM<uint16_t>(direct ? scoreOutput : scoreScratch), direct ? length : 0U,
                            direct ? 0U : length);
        return uint64_t(direct ? r.b : r.begin) * t.sourceCapacity;
    }

    __aicore__ inline void ProcessSingleQuery(const Segment& r)
    {
        constexpr uint32_t pairTokens = 2U * BLOCK_SIZE;
        const uint32_t fullPairs = r.a / pairTokens;
        const uint32_t pages = (r.a + BLOCK_SIZE - 1U) / BLOCK_SIZE;
        const uint32_t pairs = (pages + 1U) / 2U;
        if (aiv) {
            vec.BeginSingleQuery(r.b, r.begin, BindScores(r, 0U));
        } else {
            cube.LoadQuery(uint64_t(r.begin) * t.indexHeads * HEAD_DIM, t.indexHeads);
            cube.PrefetchKeyPair(r.b, 0U, r.a);
            if (pairs > 1U) cube.PrefetchKeyPair(r.b, 2U, r.a);
        }
        for (uint32_t pair = 0; pair < fullPairs; ++pair) {
            const uint32_t slot = cursor++ & 1U;
            if (aiv) {
                vec.ComputeSingleQueryPair(pair, fullPairs, r.a, slot);
            } else {
                if (pair + 2U < pairs) cube.PrefetchKeyPair(r.b, 2U * (pair + 2U), r.a);
                cube.ComputeQKPair(slot, true);
                cube.ReleaseKeyPair();
            }
        }
        for (uint32_t s2 = 2U * fullPairs; s2 < pages; ++s2) {
            const uint32_t slot = cursor++ & 1U;
            if (aiv) {
                vec.ComputeSingleQueryTail(s2, r.a, slot);
            } else {
                const uint32_t remaining = r.a - s2 * BLOCK_SIZE;
                const uint32_t count = remaining < BLOCK_SIZE ? remaining : BLOCK_SIZE;
                cube.ComputeQK(s2 % 2U, count, slot, s2 % 2U == 0U, true);
            }
        }
        if (!aiv) {
            if (pages != 2U * fullPairs) cube.ReleaseKeyPair();
            cube.ReleaseQuery();
        }
    }

    __aicore__ inline void Process(Shard& s, bool merge, uint32_t row = 0, bool global = false,
                                   uint32_t partialBase = 0)
    {
        Segment r;
        uint32_t group = s.job % groups;
        uint32_t route = group * tile;
        if (!Read(r, s.job / groups) || route >= r.q) return;
        uint32_t active = r.q - route < tile ? r.q - route : tile;
        uint32_t visible = r.a - r.q + route + active;
        if (!global) {
            if (balanced)
                stripes.Split(s, merge ? stripes.Last(s.job * Stripes::UNITS + 1) : core, visible, active);
            else
                s.Split(core, visible, active);
            partialBase = balanced ? stripes.FirstSlot(s) : s.base;
        } else if (s.parts == 1U) {
            s.end = (visible + BLOCK_SIZE - 1U) / BLOCK_SIZE;
        }
        if (merge) {
            if (s.parts < 2) return;
            Bind(r);
            uint32_t first = global || balanced ? row : lane - 2 * s.base;
            uint32_t stride = global || balanced ? tile : 2 * s.span;
            for (uint32_t i = first; i < active; i += stride) {
                ld.MergeRow(payload, keys, PartialRowOffset(partialBase, s.parts, tile, i), s.parts);
                vec.Sink().Publish(arena, ld.SelectedPayload(), r.begin + route + i);
            }
            return;
        }
        if (core - s.base >= s.parts) return;
        if (aiv) {
            Bind(r);
            vec.BeginGroup(r.b, r.begin, group, active, BindScores(r, group) + uint64_t(route) * t.sourceCapacity,
                           s.parts > 1U ? s.end - s.begin : 0U);
        }
        if (visible <= TOPK) {
            if (aiv) vec.PublishShortRows(r.q, r.a, payload, keys);
            return;
        }
        uint32_t pairBegin = s.begin / 2, pairEnd = (s.end + 1) / 2;
        if (!aiv) {
            cube.LoadQuery(uint64_t(r.begin + route) * t.indexHeads * HEAD_DIM, active * t.indexHeads);
            cube.PrefetchKeyPair(r.b, pairBegin * 2, r.a);
            if (pairBegin + 1 < pairEnd) cube.PrefetchKeyPair(r.b, pairBegin * 2 + 2, r.a);
        }
        for (uint32_t pair = pairBegin; pair < pairEnd; ++pair) {
            if (!aiv && pair + 2 < pairEnd) cube.PrefetchKeyPair(r.b, pair * 2 + 4, r.a);
            // Keep each AIV's page/event sequence intact. The Cube alone
            // combines two complete pages for H32 query tiles.
            const bool fullPair =
                pairEnabled && pair * 2 >= s.begin && pair * 2 + 2 <= s.end && (pair * 2 + 2) * BLOCK_SIZE <= r.a;
            if (!aiv && fullPair) {
                cube.ComputeQKPair(cursor & 1U);
                cursor += 2;
                cube.ReleaseKeyPair();
                continue;
            }
            for (uint32_t page = 0; page < 2; ++page) {
                uint32_t k = pair * 2 + page;
                if (k < s.begin || k >= s.end) continue;
                uint32_t slot = cursor++ & 1U;
                if (aiv) {
                    vec.ComputeWeighted(k, s.begin, s.end, r.a, slot, requestShards);
                } else {
                    uint32_t inner = r.a - k * BLOCK_SIZE;
                    if (inner > BLOCK_SIZE) inner = BLOCK_SIZE;
                    cube.ComputeQK(page, inner, slot, !page || k == s.begin);
                }
            }
            if (!aiv) cube.ReleaseKeyPair();
        }
        if (aiv) {
            vec.SelectRows(r.q, s.begin, s.end, r.a, partialBase, s.parts, core - s.base, payload, keys);
        } else {
            cube.ReleaseQuery();
        }
    }

    __aicore__ inline void LoadMissPrefix(const Segment& r, AscendC::LocalTensor<int32_t> work, uint32_t offset,
                                          uint32_t route, uint32_t length)
    {
        if (!length) return;
        AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(length * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(work[offset + route * TOPK],
                             GM<int32_t>((GM_ADDR)x.topSrc)[uint64_t(r.begin + route) * TOPK], copy, pad);
    }

    __aicore__ inline void StageNarrow(const Segment& r, AscendC::LocalTensor<int32_t> work)
    {
        AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(r.q * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        // Read counts at an aligned UB offset; the narrow metadata is not
        // DMA-aligned and must not be overwritten by block padding.
        AscendC::DataCopyPad(work[STAGED_LENGTHS], GM<int32_t>((GM_ADDR)x.topCounts)[r.begin], copy, pad);
        SyncLocalPipe<AscendC::HardEvent::MTE2_S>(AscendC::HardEvent::MTE2_S);
        uint32_t total = 0, nonempty = 0;
        uint32_t validRoutes[SMALL_ROUTES] = {};
        AscendC::MrgSort4Info params;
        for (uint32_t i = 0; i < SMALL_ROUTES; ++i) params.elementLengths[i] = 0;
        for (uint32_t i = 0; i < SMALL_ROUTES; ++i) {
            int len = i < r.q ? work.GetValue(STAGED_LENGTHS + i) : 0;
            if (len < 0 || len > TOPK) {
                work.SetValue(STAGED_TOTAL, -1);
                SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
                return;
            }
            work.SetValue(ROUTE_LENGTHS + i, len);
            total += len;
            if (len) {
                // Compact the source queues so validBit always describes
                // contiguous lanes, even when intermediate routes have no misses.
                validRoutes[nonempty] = i;
                params.elementLengths[nonempty++] = static_cast<uint32_t>(len);
                LoadMissPrefix(r, work, TEMP, i, static_cast<uint32_t>(len));
            }
        }
        work.SetValue(STAGED_TOTAL, nonempty > 1 ? static_cast<int>(total) : 0);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        if (nonempty <= 1) return;
        params.ifExhaustedSuspension = false;
        params.validBit = (1U << nonempty) - 1U;
        params.repeatTimes = 1U;
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        asc_vf_call<PackNarrowPairs>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), static_cast<int>(r.q));
        VectorPipeBarrier();
        auto pairs = work.ReinterpretCast<float>();
        AscendC::MrgSortSrcList<float> inputs;
        inputs.src1 = pairs[2 * TOPK * validRoutes[0]];
        inputs.src2 = pairs[2 * TOPK * validRoutes[1]];
        inputs.src3 = pairs[2 * TOPK * validRoutes[2]];
        inputs.src4 = pairs[2 * TOPK * validRoutes[3]];
        AscendC::MrgSort<float>(pairs[NARROW_PAIRS], inputs, params);
        VectorPipeBarrier();
        asc_vf_call<CollectNarrowHeads>((__ubuf__ uint32_t*)work[NARROW_HEADS].GetPhyAddr(),
                                        (__ubuf__ uint32_t*)work[NARROW_PAIRS].GetPhyAddr(), total);
        const uint32_t unique = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(uint32_t);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        work.SetValue(NARROW_UNIQUE, static_cast<int32_t>(unique));
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
    }

    __aicore__ inline void PublishNarrow(const Segment& r, AscendC::LocalTensor<int32_t> work)
    {
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        const uint64_t base = uint64_t(r.b) * PLAN;
        const uint32_t count = work.GetValue(PLAN_DMA_COPIES);
        if (!count) return;
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopyExtParams ranges{1U, static_cast<uint32_t>(count * sizeof(int)), 0U, 0U, 0U};
        AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copySrc)[base], work, ranges);
        AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copyDst)[base], work[DEST], ranges);
        for (uint32_t route = 0; route < r.q; ++route) {
            uint32_t n = work.GetValue(ROUTE_LENGTHS + route);
            if (!n) continue;
            AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
            AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.topDst)[uint64_t(r.begin + route) * TOPK],
                                 work[STAGED_DST + route * TOPK], copy);
        }
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }

    __aicore__ inline bool TryCompactWide(const Segment& r, AscendC::LocalTensor<int32_t> work)
    {
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(r.q * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(work[COMPACT_LENGTHS], GM<int32_t>((GM_ADDR)x.topCounts)[r.begin], copy, pad);
        SyncLocalPipe<AscendC::HardEvent::MTE2_S>(AscendC::HardEvent::MTE2_S);
        uint32_t total = 0;
        for (uint32_t i = 0; i < r.q; ++i) {
            const int len = work.GetValue(COMPACT_LENGTHS + i);
            if (len < 0 || len > TOPK) return false;
            total += len;
        }
        if (total > COMPACT_MISSES) return false;
        if (total) {
            for (uint32_t i = 0; i < r.q; ++i) {
                LoadMissPrefix(r, work, COMPACT_RAW, i, work.GetValue(COMPACT_LENGTHS + i));
            }
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            const uint32_t bucket = qlih_sort::SortLength(total);
            asc_vf_call<PackWideMisses>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), int(r.q), int(total),
                                        int(bucket));
            VectorPipeBarrier();
            auto pairs = work.ReinterpretCast<float>();
            qlih_sort::SortAll(pairs, pairs[COMPACT_SCRATCH], bucket);
            VectorPipeBarrier();
        }
        // Zero misses still validate capacity and free count, without scanning S2.
        const uint64_t b = r.b;
        asc_vf_call<CompactWidePlan>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), x.meta + b * META_WIDTH,
                                     x.empty + b * t.depth, x.topDst + uint64_t(r.begin) * TOPK, x.copySrc + b * PLAN,
                                     x.copyDst + b * PLAN, x.copyCounts + b, int(r.q), int(t.depth), int(total));
        VectorPipeBarrier();
        return true;
    }

    __aicore__ inline void Allocate(const Segment& r)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        const uint64_t b = r.b;
        if (r.q > SMALL_ROUTES) {
            if (TryCompactWide(r, work)) return;
            const uint64_t row = uint64_t(r.begin) * TOPK;
            asc_vf_call<WidePlan>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), x.meta + b * META_WIDTH,
                                  x.empty + b * t.depth, x.topSrc + row, x.topDst + row, x.topCounts + r.begin,
                                  x.copySrc + b * PLAN, x.copyDst + b * PLAN, x.copyCounts + b, int(r.q), int(t.depth));
            VectorPipeBarrier();
            return;
        }
        StageNarrow(r, work);
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        asc_vf_call<DemandPlan>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), x.meta + b * META_WIDTH,
                                x.empty + b * t.depth, x.topDst + uint64_t(r.begin) * TOPK, x.copyCounts + b, int(r.q),
                                int(t.depth));
        VectorPipeBarrier();
        PublishNarrow(r, work);
    }

    GM_ADDR scoreOutput;
    GM_ADDR scoreScratch;
    Stripes stripes;
    bool balanced = false;
    bool pairEnabled = false;
    bool requestShards = false;
    bool aiv;
    uint32_t lane, core, tile, groups, cursor = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::LocalTensor<uint8_t> arena;
    AscendC::GlobalTensor<uint32_t> payload;
    AscendC::GlobalTensor<uint16_t> keys;
    QliV2ScoreVectorImpl<SlotSink> vec;
    QliV2ScoreCube cube;
    QliV2Ld ld;
};
}  // namespace qlih::demand

namespace demand35 {
__aicore__ inline void Run(AscendC::TPipe& pipe, const LihTilingData& data, GM_ADDR weights, GM_ADDR qs, GM_ADDR query,
                           GM_ADDR ks, GM_ADDR key, GM_ADDR table, GM_ADDR ends, GM_ADDR lengths, GM_ADDR valid,
                           GM_ADDR slots, GM_ADDR empty, GM_ADDR meta, GM_ADDR scores, GM_ADDR src, GM_ADDR dst,
                           GM_ADDR counts, GM_ADDR copySrc, GM_ADDR copyDst, GM_ADDR copies, GM_ADDR workspace)
{
    qlih::demand::Kernel kernel;
    kernel.t = data;
    kernel.x = {(__gm__ int*)ends,      (__gm__ int*)lengths, (__gm__ int*)meta,  (__gm__ int*)empty,
                (__gm__ int16_t*)slots, (__gm__ int*)src,     (__gm__ int*)dst,   (__gm__ int*)counts,
                (__gm__ int*)copySrc,   (__gm__ int*)copyDst, (__gm__ int*)copies};
    const auto rows = qlih::demand::ReadRows(data, valid, ends, lengths, meta);
    kernel.Run(&pipe, rows, weights, qs, query, ks, key, table, scores, workspace);
}
}  // namespace demand35
