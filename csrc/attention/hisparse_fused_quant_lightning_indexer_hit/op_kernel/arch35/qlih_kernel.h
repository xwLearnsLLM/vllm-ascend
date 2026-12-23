#pragma once
#include "qlih_schedule.h"
#include "qli_v2_score_cube.h"
#include "qli_v2_score_vector.h"
#include "qli_v2_ld.h"
#include "qlih_demand.h"
#include "qlih_hot_keys.h"

namespace qlih {
template<typename T>
__aicore__ inline AscendC::GlobalTensor<T> GM(GM_ADDR ptr)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

__simt_vf__ __launch_bounds__(LANES) inline void Skip(
    __gm__ int *snap, __gm__ int *count, int mode)
{
    if (threadIdx.x < 8) L2Store(snap + threadIdx.x, threadIdx.x ? 0 : mode);
    if (!threadIdx.x) L2Store(count, 0);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void Invalidate(
    __gm__ int *src, __gm__ int *dst, __gm__ int *counts, int q)
{
    ClearQueries(src, dst, counts, q);
}

struct Inputs {
    __gm__ int *resident, *hot, *ends, *lengths, *first, *rows, *pool, *epochs;
    __gm__ int *state, *slots, *counts, *bits, *snap;
    __gm__ int *topSrc, *topDst, *topCounts, *copySrc, *copyDst, *copyCounts;
    __gm__ const int *reverse;
};

__simt_vf__ __launch_bounds__(LANES) inline void PublishResidentPlan(
    uint32_t row, uint32_t epoch, uint32_t routes, uint32_t length, uint32_t first,
    uint32_t words, __gm__ int *bitmap,
    __gm__ int *snapshot, __gm__ int *copyCount)
{
    const uint32_t tid = threadIdx.x;
    if (first) {
        for (uint32_t i = tid; i < words; i += LANES) L2Store(bitmap + i, 0);
    }
    if (tid == 0) {
        L2Store(copyCount, 0);
    }
    if (tid < SNAPSHOT_WIDTH) {
        const int fields[SNAPSHOT_WIDTH] = {first ? MODE_CLEAR : MODE_SKIP,
            static_cast<int>(row), static_cast<int>(epoch), static_cast<int>(routes),
            static_cast<int>(length), 0, 0, 0};
        L2Store(snapshot + tid, fields[tid]);
    }
    asc_threadfence();
}

class Kernel {
public:
    Inputs x;
    QlihTilingData t;

    __aicore__ inline void Run(AscendC::TPipe *pipe, int valid, GM_ADDR weights, GM_ADDR qScale,
        GM_ADDR query, GM_ADDR kScale, GM_ADDR key, GM_ADDR table, GM_ADDR scores, GM_ADDR ws)
    {
        aiv = g_coreType == AscendC::AIV;
        core = AscendC::GetBlockIdx() / (aiv ? 2U : 1U);
        lane = AscendC::GetBlockIdx();
        tile = t.queryTileSize;
        pipe->InitBuffer(buffer, UB_BYTES);
        arena = buffer.Get<uint8_t>();
        uint32_t maxQ = 0;
        bool validBatch = ValidEnds(t, x.ends, valid, maxQ);
        uint32_t active = validBatch ? valid : 0;
        const bool maySmall = t.scoreRoutes <= SMALL_ROUTES ||
            t.totalQueryRows <= uint64_t(t.batchSize) * SMALL_ROUTES;
        const bool smallBatch = maxQ <= SMALL_ROUTES;
        // Use the reference's per-request grid and page-level scoring for
        // small-MTP batches. Keep the dedicated single-query and wide paths.
        requestShards = active > 1U && maxQ > 1U && smallBatch;
        groups = SMALL_ROUTES / tile;
        if (maxQ > groups * tile) groups = (maxQ + tile - 1) / tile;
        pairEnabled = t.indexHeads == 32U && !requestShards;
        GlobalSchedule schedule;
        const bool global = !requestShards && (!smallBatch || maySmall) &&
            PrepareGlobalSchedule(schedule, active, !smallBatch);
        // One long Q1 row per MIX group allows both AIVs to cooperate
        // without creating additional S2 shards or reading Key twice.
        const bool splitSingleQuery = global && !schedule.count && maxQ == 1U &&
            t.indexHeads == 32U && active == t.usedCoreNum &&
            schedule.maxVisible <= 2U * SINGLE_PASS_TOKENS;
        prefetch = t.hasReverse && active && active <= t.usedCoreNum &&
                   t.bitmapWords <= HOT_LIMIT / WARP;
        if (prefetch) {
            // A valid steady request must have an active Hot prefix. Empty
            // Hot tables and first fills cannot consume prefetched keys.
            bool maySteady = false;
            uint32_t previous = 0;
            for (uint32_t b = 0; b < active; ++b) {
                const uint32_t end = x.ends[b];
                if (!x.first[b] && end - previous <= SMALL_ROUTES && HasHotPrefix(b)) {
                    maySteady = true;
                    break;
                }
                previous = end;
            }
            prefetch = maySteady;
        }
        if (splitSingleQuery && !globalHasSteady) prefetch = false;
        Request req;
        bool prepared = false;
        bool earlyScore = false;
        if (active) {
            auto blocks = GM<int32_t>(table);
            payload = GM<uint32_t>(ws);
            const uint32_t slots = t.usedCoreNum <= A5_GLOBAL_MAX_CORES
                ? A5_GLOBAL_SLOT_MULTIPLIER * t.usedCoreNum : t.usedCoreNum;
            keys = GM<uint16_t>(ws + slots * SMALL_ROUTES * TOPK * sizeof(uint32_t));
            QliV2ScoreVectorLayout layout;
            BuildScoreVectorLayout(t.indexHeads, tile, layout);
            const bool disableKeyL2 = active > 1U && !HasSharedKeyPages(blocks, active);
            if (aiv) {
                vec.Init(arena, layout, t.indexHeads, tile, lane, t.weightStride, t.scaleStride,
                    t.maxBlockNumPerBatch, t.sourceCapacity, GM<bfloat16_t>(weights),
                    GM<float>(qScale), GM<float>(kScale), blocks, GM<uint16_t>(scores), disableKeyL2);
                vec.AllocEvents();
            } else {
                cube.Init(pipe, arena, t.indexHeads, tile,
                    pairEnabled, t.keyStride, t.maxBlockNumPerBatch,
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
            // Dense stripes borrow both copy outputs. Compact stripes keep
            // the original mask layout in copyDst, untouched by partials.
            const bool dense = balanced && !stripes.Compact();
            protection = dense ? (__gm__ int *)ws : x.copyDst + MASK_START;
            protectionStride = dense ? CAP : PLAN;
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
                // All partials die at the AIV barrier before Plan (including first fill).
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
                if (prefetch) {
                    GlobalWritePipeBarrier();
                    AivPhaseBarrier();
                }
            } else if (global) {
                if (schedule.mergeRows) {
                    MergeGlobal(schedule, active, req, prepared, earlyScore, scores);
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
                if (groups == 1 && t.usedCoreNum >= 3U * active) {
                    const bool uniform = t.usedCoreNum % active == 0;
                    if (balanced) {
                        // Striped merges already use row-major lanes. Rotate
                        // the first idle row into the allocation role.
                        if (lane < SMALL_ROUTES * active) lane += active;
                        else if (lane < (SMALL_ROUTES + 1) * active) lane -= SMALL_ROUTES * active;
                    } else {
                        lane = s.AllocationLane(lane, active, uniform);
                    }
                    // Keep the existing uniform schedule. For uneven shards
                    // require enough idle readers for every request.
                    const bool readers = uniform ? s.span == 4 : t.usedCoreNum >= 4U * active;
                    earlyScore = prefetch && readers && t.bitmapWords >= EARLY_WORDS;
                    if (earlyScore && lane / active > SMALL_ROUTES && lane / active <= SMALL_ROUTES + EARLY_PARTS) {
                        PrefetchEarlyScore(lane % active, lane / active - SMALL_ROUTES - 1, scores);
                    }
                    prepared = PrepareEarly(req, active);
                }
                GlobalWritePipeBarrier();
                AivPhaseBarrier();
            }
        }
        if (!aiv) return;
        // One AIV per active request allocates slots. The others may
        // reduce the scores of old, unprotected slots in parallel.
        if (prefetch && lane >= active) {
            Request r;
            uint32_t b, part, available;
            AssignHotReader(active, maxQ, b, part, available);
            if (Read(r, b) && CanPrefetch(r) && !IsResidentOnly(r)) {
                const uint32_t startWord = earlyScore ? EarlyWordCount(r) : 0;
                const uint32_t parts = HotReaders(available, r.q, startWord);
                if (part < parts) GatherKeys(r, (__gm__ const uint16_t *)scores, startWord, part, parts);
            }
        }
        // Capture can pad tokens independently of the request dimension.
        uint32_t end = active ? x.ends[active - 1] : 0;
        if (!lane && end < t.totalQueryRows) ClearRange(end, t.totalQueryRows);
        for (uint32_t b = lane; b < t.batchSize; b += 2 * t.usedCoreNum) {
            bool ok = b < active && (prepared || (Read(req, b) && req.OwnsRow(x.rows, active)));
            if (!ok) {
                // Unbound requests share only the reserved scratch row.
                bool unbound = b < active && t.poolEpochs && uint32_t(x.rows[b]) == t.poolSize - 1 &&
                    x.epochs[t.poolSize - 1] == -1;
                int mode = !validBatch || (!ok && b < active && !unbound) ? -1 : 0;
                if (b < active) ClearRange(b ? x.ends[b - 1] : 0, x.ends[b]);
                asc_vf_call<Skip>(dim3(LANES), x.snap + b * SNAPSHOT_WIDTH, x.copyCounts + b, mode);
            } else if (t.demand) {
                AllocateDemand(req);
            } else if (IsResidentOnly(req)) {
                asc_vf_call<PublishResidentPlan>(dim3(LANES), req.row, req.epoch, req.q, req.a, req.first,
                    t.bitmapWords,
                    x.bits + uint64_t(req.row) * t.bitmapWords,
                    x.snap + uint64_t(b) * SNAPSHOT_WIDTH, x.copyCounts + b);
                VectorPipeBarrier();
            } else {
                if (!prepared) Configure(req, false);
                Allocate(req);
            }
        }
        GlobalWritePipeBarrier();
    }

private:
    __aicore__ inline bool HasHotPrefix(uint32_t b) const
    {
        return t.hotBlocks && x.hot[uint64_t(b) * t.hotBlocks] != t.nullBlock;
    }

    __aicore__ inline bool IsResidentOnly(const Request &r) const
    {
        return (r.a + t.kvBlockSize - 1U) / t.kvBlockSize <= PAGE_LIMIT &&
            GM<int32_t>((GM_ADDR)protection).GetValue(uint64_t(r.b) * protectionStride + t.bitmapWords) ==
                RESIDENT_ONLY;
    }

    __aicore__ inline void ClearRange(uint32_t begin, uint32_t end)
    {
        uint64_t offset = uint64_t(begin) * TOPK;
        asc_vf_call<Invalidate>(dim3(LANES), x.topSrc + offset, x.topDst + offset,
            x.topCounts + begin, int(end - begin));
        VectorPipeBarrier();
    }

    __aicore__ inline bool Read(Request &r, uint32_t b)
    {
        return r.Read(b, t, x.ends, x.lengths, x.rows, x.first, x.epochs) &&
            (r.a + t.kvBlockSize - 1) / t.kvBlockSize <= t.residentBlocks;
    }

    __aicore__ inline bool HasSharedKeyPages(
        const AscendC::GlobalTensor<int32_t> &blocks, uint32_t active)
    {
        if (active < 2U) return false;
        Request first;
        if (!Read(first, 0U)) return false;
        const int32_t firstBlock = blocks.GetValue(0U);
        if (firstBlock < 0) return false;
        for (uint32_t b = 1U; b < active; ++b) {
            const uint64_t row = uint64_t(b) * t.maxBlockNumPerBatch;
            if (blocks.GetValue(row) != firstBlock) return false;
            Request request;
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

    __aicore__ inline bool ReadGlobalTasks(GlobalSchedule &schedule, uint32_t active, bool place)
    {
        for (uint32_t b = 0; b < active; ++b) {
            Request r;
            if (!Read(r, b)) return false;
            if (!place && !r.first) globalHasSteady = true;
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

    __aicore__ inline bool TryGlobalSchedule(GlobalSchedule &schedule, uint32_t active, bool weighted)
    {
        schedule.Reset(weighted);
        if (!active || t.usedCoreNum > A5_GLOBAL_MAX_CORES ||
            !ReadGlobalTasks(schedule, active, false) || !schedule.Begin(t.usedCoreNum)) return false;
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

    __aicore__ inline bool PrepareGlobalSchedule(GlobalSchedule &schedule, uint32_t active, bool weighted)
    {
        if (TryGlobalSchedule(schedule, active, weighted)) return true;
        // Some weighted boundaries cannot leave a full causal TopK on
        // both sides. Retain the original page-balanced schedule then.
        return weighted && TryGlobalSchedule(schedule, active, false);
    }

    __aicore__ inline bool PrepareEarly(Request &req, uint32_t active)
    {
        if (t.demand || lane >= active || !Read(req, lane) || req.q > SMALL_ROUTES ||
            req.first || !HasHotPrefix(req.b) || req.a > 32 * UNION_WORDS ||
            t.bitmapWords > 2 * CAP / WARP || !req.OwnsRow(x.rows, active)) return false;
        Configure(req, true);
        return true;
    }

    __aicore__ inline void AssignHotReader(uint32_t active, uint32_t maxQ,
        uint32_t &b, uint32_t &part, uint32_t &available)
    {
        const uint32_t rows = x.ends[active - 1U];
        // Each request keeps one Plan lane and at least one score reader.
        // Divide spare readers by query count, retaining the round-robin
        // assignment for uniform batches.
        if (static_cast<uint64_t>(maxQ) * active == rows || !rows) {
            b = lane % active;
            part = lane / active - 1U;
            available = (2U * t.usedCoreNum - 1U - b) / active;
            return;
        }
        const uint32_t extra = 2U * (t.usedCoreNum - active);
        const uint32_t reader = lane - active;
        uint32_t lo = 0, hi = active;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2U;
            const uint32_t end = mid + 1U + static_cast<uint64_t>(extra) * x.ends[mid] / rows;
            if (reader < end) hi = mid;
            else lo = mid + 1U;
        }
        b = lo;
        const uint32_t begin = b ? b + static_cast<uint64_t>(extra) * x.ends[b - 1U] / rows : 0;
        const uint32_t end = b + 1U + static_cast<uint64_t>(extra) * x.ends[b] / rows;
        part = reader - begin;
        available = end - begin;
    }

    __aicore__ inline uint32_t HotReaders(uint32_t available, uint32_t q, uint32_t startWord)
    {
        // Account for multi-route score gathers and the prepared prefix.
        uint32_t wanted = 1;
        const uint32_t work = (t.bitmapWords - startWord) * WARP * q;
        while (wanted < HOT_PREFETCH_MAX_AIVS && work > wanted * HOT_PREFETCH_SLOTS_PER_READER) {
            wanted *= 2U;
        }
        return available < wanted ? available : wanted;
    }

    __aicore__ inline uint32_t EarlyWordCount(const Request &r)
    {
        // Hit protection is not yet available in the speculative pass.
        // Bound the prefix by half the slot budget left after the maximum
        // possible TopK hits. The regular pass covers the rest exactly.
        const uint32_t possibleHits = r.q * TOPK / WARP;
        if (t.bitmapWords <= possibleHits) return 0;
        const uint32_t slack = (t.bitmapWords - possibleHits) / 2U;
        return slack < EARLY_WORDS ? slack : EARLY_WORDS;
    }

    template<int Q>
    __aicore__ inline void RunEarlyScore(const Request &r, uint32_t part, uint32_t words, GM_ADDR scores)
    {
        auto rev = x.reverse + uint64_t(r.row) * t.bitmapWords * WARP;
        auto output = (__gm__ uint16_t *)(x.copyDst + uint64_t(r.b) * PLAN + HOT_START);
        asc_vf_call<EarlyScore<Q>>(dim3(LANES), rev,
            (__gm__ const uint16_t *)scores + uint64_t(r.b) * t.scoreRoutes * t.sourceCapacity,
            output, words * WARP, t.sourceCapacity, r.a, part, EARLY_PARTS);
        VectorPipeBarrier();
    }

    __aicore__ inline void PrefetchEarlyScore(uint32_t b, uint32_t part, GM_ADDR scores)
    {
        Request r;
        if (!Read(r, b) || !CanPrefetch(r)) return;
        const uint32_t words = EarlyWordCount(r);
        if (part * LANES >= words * WARP) return;
        switch (r.q) {
            case 1: RunEarlyScore<1>(r, part, words, scores); break;
            case 2: RunEarlyScore<2>(r, part, words, scores); break;
            case 3: RunEarlyScore<3>(r, part, words, scores); break;
            case 4: RunEarlyScore<4>(r, part, words, scores); break;
        }
    }

    __aicore__ inline uint32_t MergeGroups(uint32_t parts)
    {
        // Each first-level reducer fits one full LD window.
        return (parts + PARTIAL_TOPK_PARTS_PER_ITERATION - 1U) / PARTIAL_TOPK_PARTS_PER_ITERATION;
    }

    __aicore__ inline void MergeGlobalRows(const GlobalSchedule &schedule, uint32_t index,
        uint32_t rowBegin, uint32_t rowEnd, uint32_t groupCount = 1,
        uint32_t groupIndex = 0, bool finalLevel = false)
    {
        const auto &task = schedule.tasks[index];
        Request r;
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
                ld.MergeRow(payload, keys, base, finalLevel ? groupCount : parts,
                            finalLevel ? width : 1U);
                vec.Sink().Publish(arena, ld.SelectedPayload(), r.begin + route + row);
            }
        }
    }

    __aicore__ inline void MergeGlobal(const GlobalSchedule &schedule, uint32_t active,
        Request &req, bool &prepared, bool &earlyScore, GM_ADDR scores)
    {
        const uint32_t aivs = 2U * t.usedCoreNum;
        uint32_t load = 0, parallelWorkers = 0;
        for (uint32_t i = 0; i < schedule.count; ++i) {
            const auto &task = schedule.tasks[i];
            const uint32_t parts = task.last - task.first + 1U;
            load += parts * task.rows;
            parallelWorkers += MergeGroups(parts) * task.rows;
        }
        // Reserve Plan owners when the actual merge work fits beside them.
        // This also overlaps metadata preparation for larger batches with
        // just a few split tiles, without sacrificing parallel reducers.
        const bool reservePlan = !t.demand && groups * tile <= SMALL_ROUTES &&
            active < aivs && schedule.mergeRows <= aivs - active &&
            (parallelWorkers <= aivs - active || parallelWorkers > aivs);
        const uint32_t firstMergeLane = reservePlan ? active : 0;
        const uint32_t workers = aivs - firstMergeLane;
        // Only add the second reduction phase when all first-level groups
        // can be processed concurrently. Otherwise keep a single reduction.
        const bool parallel = parallelWorkers > schedule.mergeRows && parallelWorkers <= workers;
        const uint32_t targetLoad = (load + workers - 1U) / workers;
        uint32_t spare = workers - schedule.count;
        uint32_t nextLane = firstMergeLane;
        for (uint32_t i = 0; i < schedule.count; ++i) {
            const auto &task = schedule.tasks[i];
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
        if (reservePlan) {
            prepared = PrepareEarly(req, active);
        }

        // Only completely idle merge lanes may speculate on the old slots.
        // The regular readers will still cover the entire remaining suffix.
        const uint32_t earlyBase = nextLane;
        const bool uniform = t.usedCoreNum % active == 0;
        const bool readers = uniform ? t.usedCoreNum / active == 4U : t.usedCoreNum >= 4U * active;
        earlyScore = reservePlan && schedule.taskCount == active && readers && prefetch &&
            t.bitmapWords >= EARLY_WORDS && aivs >= 5U * active &&
            earlyBase + EARLY_PARTS * active <= aivs;
        if (earlyScore && lane >= earlyBase && lane < earlyBase + EARLY_PARTS * active) {
            uint32_t worker = lane - earlyBase;
            PrefetchEarlyScore(worker % active, worker / active, scores);
        }

        if (parallel) {
            // Each group has overwritten only its own first fragment slot.
            // Keep the original group order for equal-score tie selection.
            GlobalWritePipeBarrier();
            AivPhaseBarrier();
            nextLane = firstMergeLane;
            for (uint32_t i = 0; i < schedule.count; ++i) {
                const auto &task = schedule.tasks[i];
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

    __aicore__ inline void Bind(const Request &r)
    {
        auto &sink = vec.Sink();
        sink.resident = x.resident + uint64_t(r.b) * t.residentBlocks;
        sink.pool = x.pool + (t.demand ? uint64_t(r.b) * (t.sourceCapacity / 2)
                                       : uint64_t(r.row) * t.sourceCapacity);
        sink.src = x.topSrc;
        sink.dst = x.topDst;
        sink.counts = x.topCounts;
        sink.start = r.begin;
        sink.protection = protection + uint64_t(r.b) * protectionStride;
        sink.words = t.demand ? 0 : t.bitmapWords;
        sink.kvBlock = t.kvBlockSize;
        sink.pages = (r.a + t.kvBlockSize - 1) / t.kvBlockSize;
        sink.nullBlock = t.nullBlock;
        sink.first = r.first;
        sink.wide = r.q > SMALL_ROUTES;
    }

    __aicore__ inline void ProcessSingleQuery(const Request &r)
    {
        constexpr uint32_t pairTokens = 2U * BLOCK_SIZE;
        const uint32_t fullPairs = r.a / pairTokens;
        const uint32_t pages = (r.a + BLOCK_SIZE - 1U) / BLOCK_SIZE;
        const uint32_t pairs = (pages + 1U) / 2U;
        if (aiv) {
            vec.BeginSingleQuery(r.b, r.begin, uint64_t(r.b) * t.scoreRoutes * t.sourceCapacity);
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

    __aicore__ inline void Process(Shard &s, bool merge, uint32_t row = 0,
        bool global = false, uint32_t partialBase = 0)
    {
        Request r;
        uint32_t group = s.job % groups;
        uint32_t route = group * tile;
        if (!Read(r, s.job / groups) || route >= r.q) return;
        uint32_t active = r.q - route < tile ? r.q - route : tile;
        uint32_t visible = r.a - r.q + route + active;
        if (!global) {
            if (balanced) stripes.Split(s, merge ? stripes.Last(s.job * Stripes::UNITS + 1) : core, visible, active);
            else s.Split(core, visible, active);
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
            vec.BeginGroup(r.b, r.begin, group, active,
                (uint64_t(r.b) * t.scoreRoutes + route) * t.sourceCapacity,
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
            const bool fullPair = pairEnabled &&
                pair * 2 >= s.begin && pair * 2 + 2 <= s.end &&
                (pair * 2 + 2) * BLOCK_SIZE <= r.a;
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

    __aicore__ inline bool CanPrefetch(const Request &r) const
    {
        return prefetch && r.q <= SMALL_ROUTES && !r.first && HasHotPrefix(r.b) &&
               r.WrittenMask(tile) == (1U << r.q) - 1U;
    }

    template<int Q>
    __aicore__ inline void GatherTiled(const Request &r, __gm__ const int *rev,
        __gm__ const uint16_t *scores, __gm__ uint16_t *keysOut, __gm__ const int *masks, uint32_t slots)
    {
        auto work = arena.ReinterpretCast<uint16_t>();
        auto indices = arena.ReinterpretCast<int32_t>();
        auto source = GM<uint16_t>((GM_ADDR)scores);
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        AscendC::DataCopy(indices, GM<int32_t>((GM_ADDR)rev), slots);
        AscendC::Duplicate(work[DMA_RESULT], static_cast<uint16_t>(65535), slots);
        VectorPipeBarrier();
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        asc_vf_call<MaskTiledReverse<Q>>(dim3(LANES), (__ubuf__ int *)indices.GetPhyAddr(),
                                    masks, t.bitmapWords);
        VectorPipeBarrier();
        for (uint32_t first = 0; first < r.a; first += DMA_SCORE_TILE) {
            // The source stride is a multiple of BLOCK_SIZE. Rounding
            // the final tile to a DMA block stays inside each row.
            const uint32_t remaining = r.a - first;
            const uint32_t count = remaining < DMA_SCORE_TILE ? remaining : DMA_SCORE_TILE;
            const uint32_t aligned = (count + 15U) & ~15U;
            AscendC::DataCopyExtParams copy{Q, aligned * 2U, (t.sourceCapacity - aligned) * 2U,
                (DMA_SCORE_TILE - aligned) / 16U, 0U};
            AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(work[DMA_SCORES], source[first], copy, pad);
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            const uint32_t tail0 = Q - 1U;
            const uint32_t tail1 = Q >= 3 ? Q - 2U : 0U;
            const uint16_t n0 = remaining < tail0 ? 0 : remaining - tail0 < count ? remaining - tail0 : count;
            const uint16_t n1 = remaining < tail1 ? 0 : remaining - tail1 < count ? remaining - tail1 : count;
            const uint16_t n2 = remaining - 1 < count ? remaining - 1 : count;
            GatherScoreTile<Q>((__ubuf__ uint32_t *)indices.GetPhyAddr(),
                (__ubuf__ uint16_t *)work[DMA_SCORES].GetPhyAddr(),
                (__ubuf__ uint16_t *)work[DMA_RESULT].GetPhyAddr(), slots, first,
                static_cast<uint16_t>(count), n0, n1, n2);
            VectorPipeBarrier();
            SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        }
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopy(GM<uint16_t>((GM_ADDR)keysOut), work[DMA_RESULT], slots);
    }

    template<int Q>
    __aicore__ inline void GatherKeysTyped(const Request &r, __gm__ const uint16_t *scores,
        uint32_t startWord, uint32_t part, uint32_t parts)
    {
        const uint64_t b = r.b;
        auto rev = x.reverse + uint64_t(r.row) * t.bitmapWords * WARP;
        auto keysOut = (__gm__ uint16_t *)(x.copyDst + b * PLAN + HOT_START);
        auto scoreRows = scores + b * t.scoreRoutes * t.sourceCapacity;
        auto masks = protection + b * protectionStride;
        const uint32_t slots = t.bitmapWords * WARP;
        // Preserve the established dense Q4 path for very dense scores.
        // Other cases use full-score DMA when only one reader is assigned;
        // never replicate the same score scan across reader lanes.
        const bool tiled = !startWord && ((parts == 1U &&
            r.a <= DMA_MAX_SOURCE_PER_HOT_SLOT * slots) ||
            (Q == SMALL_ROUTES && parts <= 3U && r.a <= DMA_MULTI_READER_SOURCE_PER_SLOT * slots));
        if (tiled && slots % VECTOR_U16_LANES == 0 && slots <= DMA_MAX_SLOTS &&
            r.a <= UNION_WORDS * WARP) {
            if (!part) GatherTiled<Q>(r, rev, scoreRows, keysOut, masks, slots);
            return;
        }
        const uint32_t remaining = t.bitmapWords - startWord;
        const uint32_t begin = startWord + remaining * part / parts;
        const uint32_t end = startWord + remaining * (part + 1U) / parts;
        const uint32_t count = (end - begin) * WARP;
        if (!count) return;
        auto indices = arena.ReinterpretCast<int32_t>();
        auto packed = arena[HOT_LIMIT * sizeof(int32_t)].ReinterpretCast<uint16_t>();
        auto scratch = arena[HOT_LIMIT * (sizeof(int32_t) + sizeof(uint16_t))].ReinterpretCast<int32_t>();
        static_assert(HOT_LIMIT * (sizeof(int32_t) + sizeof(uint16_t)) + BIT_WORDS * sizeof(int32_t) <= UB_BYTES);
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        AscendC::DataCopy(indices, GM<int32_t>((GM_ADDR)rev)[begin * WARP], count);
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        asc_vf_call<StageScore<Q>>(dim3(LANES), (__ubuf__ int *)scratch.GetPhyAddr(),
            (__ubuf__ const int *)indices.GetPhyAddr(), scoreRows, (__ubuf__ uint16_t *)packed.GetPhyAddr(),
            masks, t.bitmapWords, t.sourceCapacity, r.a, begin, end - begin);
        VectorPipeBarrier();
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopy(GM<uint16_t>((GM_ADDR)keysOut)[begin * WARP], packed, count);
    }

    __aicore__ inline void GatherKeys(const Request &r, __gm__ const uint16_t *scores,
        uint32_t startWord, uint32_t part, uint32_t parts)
    {
        switch (r.q) {
            case 1: GatherKeysTyped<1>(r, scores, startWord, part, parts); break;
            case 2: GatherKeysTyped<2>(r, scores, startWord, part, parts); break;
            case 3: GatherKeysTyped<3>(r, scores, startWord, part, parts); break;
            case 4: GatherKeysTyped<4>(r, scores, startWord, part, parts); break;
        }
    }

    __aicore__ inline void Configure(const Request &r, bool early)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        auto cfg = work[CONFIG];
        const uint32_t pages = (r.a + t.kvBlockSize - 1U) / t.kvBlockSize;
        const uint32_t alignedPages = (pages + 7U) & ~7U;
        // The normal narrow Plan does not use the early preparation
        // scratch. Stage its immutable page metadata there once by DMA.
        const bool wide = r.q > SMALL_ROUTES;
        const uint32_t layoutBase = wide ? WIDE_LAYOUT : PREVIOUS;
        const uint32_t layoutWords = wide ? WIDE_LAYOUT_WORDS : STAGED_DST - PREVIOUS;
        const bool stagedLayout = !early &&
            uint64_t(alignedPages) + ((uint64_t(t.hotBlocks) + 7U) & ~7ULL) <= layoutWords;
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        cfg.SetValue(CFG_ROW, r.row);
        cfg.SetValue(CFG_EPOCH, r.epoch);
        cfg.SetValue(CFG_ROUTES, r.q);
        cfg.SetValue(CFG_LENGTH, r.a);
        cfg.SetValue(CFG_FIRST, r.first);
        cfg.SetValue(CFG_KV_BLOCK, t.kvBlockSize);
        cfg.SetValue(CFG_NULL_BLOCK, t.nullBlock);
        cfg.SetValue(CFG_HOT_BLOCKS, t.hotBlocks);
        cfg.SetValue(CFG_BITMAP_WORDS, t.bitmapWords);
        cfg.SetValue(CFG_SCORE_MASK, r.WrittenMask(tile));
        cfg.SetValue(CFG_HOT_FLAG, CanPrefetch(r) ? HOT_KEY_FLAG : 0);
        cfg.SetValue(CFG_PREPARED, early ? 1 : 0);
        cfg.SetValue(CFG_LAYOUT_STAGED, stagedLayout ? 1 : 0);
        cfg.SetValue(CFG_LAYOUT_HOT_OFFSET, stagedLayout ? layoutBase + alignedPages : layoutBase);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        uint64_t b = r.b, p = r.row;
        // Only the short-sequence union and <= 16K slots leave the
        // candidate window unused throughout the later scratch reuse.
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        if (!r.first && (wide || (r.a <= 32 * UNION_WORDS && t.bitmapWords <= 2 * CAP / WARP))) {
            AscendC::DataCopy(work[wide ? WIDE_CANDIDATES : CANDIDATES],
                GM<int32_t>((GM_ADDR)x.slots)[p * CANDIDATE_COUNT], CANDIDATE_COUNT);
        }
        if (stagedLayout) {
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(work[layoutBase], GM<int32_t>((GM_ADDR)x.resident)[b * t.residentBlocks],
                {1U, static_cast<uint32_t>(pages * sizeof(int32_t)), 0U, 0U, 0U}, pad);
            AscendC::DataCopyPad(work[layoutBase + alignedPages], GM<int32_t>((GM_ADDR)x.hot)[b * t.hotBlocks],
                {1U, static_cast<uint32_t>(t.hotBlocks * sizeof(int32_t)), 0U, 0U, 0U}, pad);
        }
        if (early) {
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            asc_vf_call<PreparePlan>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
                x.resident + b * t.residentBlocks, x.hot + b * t.hotBlocks,
                x.state + p * STATE_WIDTH, x.counts + p, x.bits + p * t.bitmapWords,
                x.snap + b * SNAPSHOT_WIDTH, x.copyCounts + b);
            VectorPipeBarrier();
        }
    }

    // Prepare only the wide request's sorted occurrences. Plan still owns
    // hit protection, allocation, fill/append and snapshot publication.
    __aicore__ inline void LoadMissPrefix(const Request &r, AscendC::LocalTensor<int32_t> work,
        uint32_t offset, uint32_t route, uint32_t length)
    {
        if (!length) return;
        AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(length * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(work[offset + route * TOPK],
            GM<int32_t>((GM_ADDR)x.topSrc)[uint64_t(r.begin + route) * TOPK], copy, pad);
    }

    __aicore__ inline void StageWide(const Request &r, AscendC::LocalTensor<int32_t> work)
    {
        static_assert(COMPACT_MISSES == qlih_sort::CAPACITY);
        AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(r.q * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(work[STAGED_LENGTHS], GM<int32_t>((GM_ADDR)x.topCounts)[r.begin], copy, pad);
        SyncLocalPipe<AscendC::HardEvent::MTE2_S>(AscendC::HardEvent::MTE2_S);
        int total = 0;
        for (uint32_t i = 0; i < r.q; ++i) {
            int len = work.GetValue(STAGED_LENGTHS + i);
            if (len < 0 || len > TOPK) {
                total = -1;
                break;
            }
            total += len;
            LoadMissPrefix(r, work, WIDE_RAW, i, static_cast<uint32_t>(len));
        }
        work.SetValue(STAGED_TOTAL, total);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        if (total <= 0 || total > COMPACT_MISSES) return;
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        uint32_t bucket = qlih_sort::SortLength(total);
        asc_vf_call<PackWideMisses>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
                                    static_cast<int>(r.q), total, static_cast<int>(bucket));
        VectorPipeBarrier();
        auto scratch = work.ReinterpretCast<float>();
        qlih_sort::SortAll(scratch[WIDE_PAIRS], scratch, bucket);
        VectorPipeBarrier();
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
    }

    // The source rows are already sorted by Classify. Feed their valid
    // prefixes to the same four-way merge primitive as LIM.
    __aicore__ inline void StageNarrow(const Request &r, AscendC::LocalTensor<int32_t> work)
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
        asc_vf_call<PackNarrowPairs>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(), static_cast<int>(r.q));
        VectorPipeBarrier();
        auto pairs = work.ReinterpretCast<float>();
        AscendC::MrgSortSrcList<float> inputs;
        inputs.src1 = pairs[2 * TOPK * validRoutes[0]];
        inputs.src2 = pairs[2 * TOPK * validRoutes[1]];
        inputs.src3 = pairs[2 * TOPK * validRoutes[2]];
        inputs.src4 = pairs[2 * TOPK * validRoutes[3]];
        AscendC::MrgSort<float>(pairs[NARROW_PAIRS], inputs, params);
        VectorPipeBarrier();
        asc_vf_call<CollectNarrowHeads>((__ubuf__ uint32_t *)work[NARROW_HEADS].GetPhyAddr(),
            (__ubuf__ uint32_t *)work[NARROW_PAIRS].GetPhyAddr(), total);
        const uint32_t unique = AscendC::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(uint32_t);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        work.SetValue(NARROW_UNIQUE, static_cast<int32_t>(unique));
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
    }

    // Steady narrow plans keep their source/destination lists and every
    // route's remapped miss prefix in UB. Publish the contiguous ranges
    // without touching each route's hit suffix or the Hot Key suffix.
    __aicore__ inline void PublishNarrow(const Request &r, AscendC::LocalTensor<int32_t> work)
    {
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        int mode = work.GetValue(PLAN_DMA_MODE);
        if (mode <= MODE_SKIP) return;
        const uint64_t base = uint64_t(r.b) * PLAN;
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        if (mode == MODE_STEADY) {
            uint32_t n = work.GetValue(PLAN_DMA_COPIES);
            if (n) {
                AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
                AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copySrc)[base], work[CAP / 2], copy);
                AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copyDst)[base], work[t.demand ? CANDIDATES : CAP / 2 + CAP], copy);
            }
        }
        if (mode >= MODE_FILL) {
            for (uint32_t route = 0; route < r.q; ++route) {
                uint32_t n = work.GetValue(ROUTE_LENGTHS + route);
                if (!n) continue;
                AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
                AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.topDst)[uint64_t(r.begin + route) * TOPK],
                                    work[STAGED_DST + route * TOPK], copy);
            }
        }
        if (!t.demand) {
            AscendC::DataCopyExtParams bitmapCopy{
                1U, static_cast<uint32_t>(t.bitmapWords * sizeof(int32_t)), 0U, 0U, 0U};
            AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.bits)[uint64_t(r.row) * t.bitmapWords],
                                work[PROTECTED], bitmapCopy);
        }
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }

    __aicore__ inline void PublishWide(const Request &r, AscendC::LocalTensor<int32_t> work)
    {
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        int mode = work.GetValue(PLAN_DMA_MODE);
        if (mode <= MODE_SKIP) return;
        const uint64_t base = uint64_t(r.b) * PLAN;
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        if (mode == MODE_STEADY && work.GetValue(STAGED_TOTAL) <= COMPACT_MISSES) {
            uint32_t n = work.GetValue(PLAN_DMA_COPIES);
            if (n) {
                AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
                AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copySrc)[base], work[WIDE_RAW], copy);
                AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.copyDst)[base], work[WIDE_DMA_DST], copy);
                uint32_t prefix = 0;
                for (uint32_t route = 0; route < r.q; ++route) {
                    uint32_t length = work.GetValue(STAGED_LENGTHS + route);
                    if (length) {
                        AscendC::DataCopyExtParams rowCopy{
                            1U, static_cast<uint32_t>(length * sizeof(int32_t)), 0U, 0U, 0U};
                        AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.topDst)[uint64_t(r.begin + route) * TOPK],
                            work[WIDE_DMA_PREFIX + prefix], rowCopy);
                    }
                    prefix += (length + 7U) & ~7U;
                }
            }
        }
        AscendC::DataCopyExtParams bitmapCopy{
            1U, static_cast<uint32_t>(t.bitmapWords * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(GM<int32_t>((GM_ADDR)x.bits)[uint64_t(r.row) * t.bitmapWords],
                            work[PROTECTED], bitmapCopy);
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }

    __aicore__ inline void AllocateDemand(const Request &r)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        StageNarrow(r, work);
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        const uint64_t b = r.b, depth = t.bitmapWords * 32;
        asc_vf_call<DemandPlan>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            x.state + b * STATE_WIDTH, x.slots + b * depth, x.topDst + uint64_t(r.begin) * TOPK,
            x.snap + b * SNAPSHOT_WIDTH, x.copyCounts + b, int(r.row), int(r.q), int(r.a),
            int(r.WrittenMask(tile)), int(depth));
        VectorPipeBarrier();
        PublishNarrow(r, work);
    }

    __aicore__ inline void Allocate(const Request &r)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        uint64_t b = r.b, p = r.row, start = uint64_t(r.begin) * TOPK;
        const bool wide = r.q > SMALL_ROUTES;
        if (wide) StageWide(r, work);
        else StageNarrow(r, work);
        // Once the union stage finishes, stage every route's hit map.
        AscendC::DataCopy(work[wide ? 0 : STAGED_DST], GM<int32_t>((GM_ADDR)protection)[b * protectionStride],
                          r.q * ((t.bitmapWords + 8) & ~7U));
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        if (wide) {
            // Tree-reduce the complete protection rows (including the
            // invalid-map word) with vector OR before the SIMT Plan.
            auto maps = work.ReinterpretCast<uint16_t>();
            const uint32_t pitch = 2U * ((t.bitmapWords + 8U) & ~7U);
            for (uint32_t step = 1; step < r.q; step *= 2U) {
                for (uint32_t route = 0; route + step < r.q; route += 2U * step) {
                    AscendC::Or(maps[route * pitch], maps[route * pitch],
                        maps[(route + step) * pitch], pitch);
                }
                VectorPipeBarrier();
            }
        }
        asc_vf_call<Plan>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            x.resident + b * t.residentBlocks, x.hot + b * t.hotBlocks, x.pool + p * t.sourceCapacity,
            x.state + p * STATE_WIDTH, x.slots + p * CANDIDATE_COUNT, x.counts + p, x.bits + p * t.bitmapWords,
            x.snap + b * SNAPSHOT_WIDTH, x.topDst + start, x.topCounts + r.begin,
            x.copySrc + b * PLAN, x.copyDst + b * PLAN, x.copyCounts + b, x.topSrc + start);
        VectorPipeBarrier();
        if (wide) PublishWide(r, work);
        else PublishNarrow(r, work);
    }

    __gm__ int *protection;
    uint32_t protectionStride;
    Stripes stripes;
    bool balanced = false;
    bool pairEnabled = false;
    bool requestShards = false;
    bool prefetch = false;
    bool globalHasSteady = false;
    bool aiv;
    uint32_t lane, core, tile, groups, cursor = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::LocalTensor<uint8_t> arena;
    AscendC::GlobalTensor<uint32_t> payload;
    AscendC::GlobalTensor<uint16_t> keys;
    QliV2ScoreVector vec;
    QliV2ScoreCube cube;
    QliV2Ld ld;
};
} // namespace qlih
