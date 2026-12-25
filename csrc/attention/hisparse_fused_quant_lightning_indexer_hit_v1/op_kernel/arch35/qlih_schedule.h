#pragma once
#include "../qlih_tiling.h"
#include "../qli_v2_contract.h"

namespace qlih_v1 {
// A decreasing cumulative length can make two query ranges alias. Reject
// the batch before any core writes the final TopK or enters a mixed barrier.
__aicore__ inline bool ValidEnds(const QlihTilingData &t, __gm__ const int *ends, int active, uint32_t &maxQ)
{
    if (active < 0 || uint32_t(active) > t.batchSize) return false;
    uint32_t prev = 0;
    for (int i = 0; i < active; ++i) {
        uint32_t end = ends[i];
        if (end < prev || end > t.totalQueryRows) return false;
        uint32_t q = end - prev;
        if (q <= t.scoreRoutes && q > maxQ) maxQ = q;
        prev = end;
    }
    return true;
}

// Grouped query tiles are independent. Each core that emits a partial TopK
// owns one workspace slot, even if the request only needs part of its group.
struct Shard {
    uint32_t job, base, span, parts, begin, end;

    __aicore__ inline void Assign(uint32_t core, uint32_t cores, uint32_t jobs)
    {
        if (jobs >= cores) {
            job = base = core;
            span = 1;
        } else {
            job = ((core + 1) * jobs - 1) / cores;
            base = (job * cores) / jobs;
            span = ((job + 1) * cores) / jobs - base;
        }
    }

    // With at least three AICs per request, the fifth AIV can prepare
    // slots while the first four merge TopK. Give each request one lane
    // in [0, jobs), then number all readers without gaps or duplicates.
    __aicore__ inline uint32_t AllocationLane(uint32_t lane, uint32_t jobs, bool uniform) const
    {
        const uint32_t local = lane - 2 * base;
        if (local == SMALL_ROUTES) return job;
        if (local < SMALL_ROUTES) return (local + 1) * jobs + job;
        if (uniform) return local * jobs + job;
        // Uneven shards have different numbers of extra readers. Preserve
        // their physical order, skipping the first five AIVs of each shard.
        return lane + (SMALL_ROUTES + 1) * (jobs - job - 1);
    }

    __aicore__ inline void Split(uint32_t core, uint32_t visible, uint32_t active)
    {
        // All split fragments, including the last causally clipped fragment,
        // contain at least TOPK values. No sentinel can win the final merge.
        uint32_t fullPages = (visible - active + 1) / BLOCK_SIZE;
        uint32_t limit = fullPages / (TOPK / BLOCK_SIZE);
        parts = limit == 0 ? 1 : (limit < span ? limit : span);
        uint32_t part = core - base;
        begin = fullPages * part / parts;
        end = part + 1 == parts ? (visible + BLOCK_SIZE - 1) / BLOCK_SIZE
                                : fullPages * (part + 1) / parts;
    }
};

// Assigning only whole cores to long requests can leave one of them
// with substantially more pages per core than the others. Instead,
// divide a long row into 32 equal units. A core can straddle two rows,
// with at most four fragments for dense batches and up to eight for
// small batches (between 1/7 and 1/3 row per core). Each unit has
// at least TOPK causal tokens. The bounds depend only on the request count.
struct Stripes {
    static constexpr uint32_t UNITS = 32;
    static constexpr uint32_t PARTS = 4;
    uint32_t cores, rows;

    __aicore__ inline bool Compact() const
    {
        return rows * 3U < cores;
    }

    __aicore__ inline uint32_t FirstSlot(const Shard &s) const
    {
        // In core order either the core index or the job index increases.
        // Within a job, core + job therefore enumerates consecutive slots.
        return Compact() ? s.base + s.job : PARTS * s.job;
    }

    __aicore__ inline uint32_t Boundary(uint32_t c) const
    {
        return c * rows * UNITS / cores;
    }

    __aicore__ inline uint32_t Last(uint32_t units) const
    {
        return (units * cores - 1) / (rows * UNITS);
    }

    __aicore__ inline void Split(Shard &s, uint32_t core, uint32_t visible, uint32_t active) const
    {
        const uint32_t origin = s.job * UNITS;
        s.base = Last(origin + 1);
        const uint32_t last = Last(origin + UNITS);
        s.parts = s.span = last + 1 - s.base;
        const uint32_t pages = (visible - active + 1) / BLOCK_SIZE;
        s.begin = core <= s.base ? 0 : pages * (Boundary(core) - origin) / UNITS;
        s.end = core >= last ? (visible + BLOCK_SIZE - 1) / BLOCK_SIZE :
                              pages * (Boundary(core + 1) - origin) / UNITS;
    }
};

// A flattened S2 pool, following LIM's boundary snapping. Every split
// fragment must contain TOPK tokens even after its causal tail is clipped.
struct GlobalSchedule {
    static constexpr uint32_t MIN_PAGES =
        (TOPK + (BLOCK_SIZE - 1U) + (SMALL_ROUTES - 1U) + BLOCK_SIZE - 1U) / BLOCK_SIZE;

    struct Task {
        uint32_t job, rows, first, last;
        uint64_t begin, end;
    };
    // Cache the first pass for small batches. During placement, compact
    // only split tiles into this array. At most used - 1 tiles can straddle
    // a core boundary, even when the number of requests exceeds the cores.
    Task tasks[A5_GLOBAL_MAX_CORES];
    uint64_t boundaries[A5_GLOBAL_MAX_CORES + 1U];
    uint64_t total = 0, position = 0;
    uint64_t totalWork = 0, workPosition = 0;
    uint32_t taskCount = 0, count = 0, used = 0, mergeRows = 0, next = 1, maxVisible = 0;
    uint32_t firstJob = UINT32_MAX, lastJob = 0;
    bool weighted = false;

    __aicore__ inline uint32_t TileWeight(uint32_t rows) const
    {
        // The slower AIV owns ceil(rows/2) rows, also matching the
        // Cube's two-AIV row padding. Include one fixed cost for Key traffic.
        return weighted ? 1U + (rows + 1U) / 2U : 1U;
    }

    __aicore__ inline void Reset(bool useWeights)
    {
        total = position = totalWork = workPosition = 0;
        taskCount = count = used = mergeRows = maxVisible = lastJob = 0;
        next = 1;
        firstJob = UINT32_MAX;
        weighted = useWeights;
    }

    __aicore__ inline bool Add(uint32_t job, uint32_t visible, uint32_t rows)
    {
        if (visible < A5_GLOBAL_MIN_TOKENS) return false;
        const uint64_t pages = (visible + BLOCK_SIZE - 1U) / BLOCK_SIZE;
        const uint64_t end = total + pages;
        if (taskCount < A5_GLOBAL_MAX_CORES) {
            tasks[taskCount] = {job, rows, 0, 0, total, end};
        }
        ++taskCount;
        totalWork += pages * TileWeight(rows);
        total = end;
        if (visible > maxVisible) maxVisible = visible;
        return true;
    }

    __aicore__ inline bool Begin(uint32_t cores)
    {
        if (!taskCount || !cores || cores > A5_GLOBAL_MAX_CORES) return false;
        const uint64_t possible = total / MIN_PAGES;
        used = possible < cores ? static_cast<uint32_t>(possible) : cores;
        if (!used) return false;
        boundaries[0] = 0;
        boundaries[used] = total;
        return true;
    }

    // LIM partitions the flattened S2 pool by page count, snapping a
    // boundary to a tile edge if it would create an undersized TopK.
    // Place tiles in order so no task-count-sized workspace is needed.
    __aicore__ inline bool Place(Task task, uint32_t core)
    {
        uint32_t first = next - 1U, last = first;
        const uint32_t weight = TileWeight(task.rows);
        const uint64_t workEnd = workPosition + (task.end - task.begin) * weight;
        for (; next < used; ++next) {
            const uint64_t rawWork = next * totalWork / used;
            if (rawWork > workEnd) break;
            // Translate the weighted boundary back into physical S2 pages.
            // All fragment size checks and TopK offsets stay in page units.
            const uint64_t raw = weighted ? task.begin + (rawWork - workPosition) / weight : rawWork;
            uint64_t adjusted = raw;
            if (raw - task.begin < MIN_PAGES) adjusted = task.begin;
            else if (task.end - raw < MIN_PAGES) adjusted = task.end;
            if (adjusted <= boundaries[next - 1U] ||
                adjusted - boundaries[next - 1U] < MIN_PAGES) return false;
            boundaries[next] = adjusted;
            if (adjusted == task.begin) first = next;
            last = adjusted == task.end ? next - 1U : next;
        }
        task.first = first;
        task.last = last;
        for (uint32_t c = first; c <= last; ++c) {
            const uint64_t left = boundaries[c] > task.begin ? boundaries[c] : task.begin;
            const uint64_t right = c == last ? task.end : boundaries[c + 1U];
            if (right <= left || right - left < MIN_PAGES) return false;
        }
        if (core >= first && core <= last) {
            if (firstJob == UINT32_MAX) firstJob = task.job;
            lastJob = task.job;
        }
        if (first != last) {
            mergeRows += task.rows;
            tasks[count++] = task;
        }
        position = task.end;
        workPosition = workEnd;
        return true;
    }

    __aicore__ inline bool Finish() const
    {
        return next == used && position == total && workPosition == totalWork &&
            total - boundaries[used - 1U] >= MIN_PAGES;
    }

    __aicore__ inline void Assign(Shard &s, uint32_t index, uint32_t core) const
    {
        const Task &task = tasks[index];
        s.job = task.job;
        s.base = task.first;
        s.span = s.parts = task.last - task.first + 1U;
        s.begin = boundaries[core] > task.begin ? boundaries[core] - task.begin : 0;
        s.end = (boundaries[core + 1] < task.end ? boundaries[core + 1] : task.end) - task.begin;
    }

    // A boundary core can own two adjacent split tiles. Adding the split
    // tile ordinal keeps partial slots disjoint within the existing 2C budget.
    __aicore__ inline uint32_t FirstSlot(uint32_t index) const
    {
        return tasks[index].first + index;
    }
};

struct Request {
    uint32_t b, begin, q, a, row, first, epoch;
    __aicore__ inline bool Read(uint32_t index, const QlihTilingData &t,
        __gm__ const int *ends, __gm__ const int *lengths, __gm__ const int *rows,
        __gm__ const int *reset, __gm__ const int *epochs)
    {
        b = index;
        begin = b ? ends[b - 1] : 0;
        uint32_t end = ends[b];
        q = end - begin;
        a = lengths[b];
        row = rows[b];
        first = reset[b];
        // Gather directly in the selector to avoid a per-group index_select.
        if (row >= t.poolSize) return false;
        const int generation = epochs[t.poolEpochs ? row : b];
        epoch = generation;
        return begin < end && end <= t.totalQueryRows && q <= (t.scoreRoutes ? t.scoreRoutes : SMALL_ROUTES) &&
               a >= q && a <= t.sourceCapacity && first <= 1 && generation >= 0;
    }

    __aicore__ inline bool OwnsRow(__gm__ const int *rows, uint32_t active) const
    {
        for (uint32_t i = 0; i < active; ++i) {
            if (i != b && uint32_t(rows[i]) == row) return false;
        }
        return true;
    }

    __aicore__ inline uint32_t WrittenMask(uint32_t tile) const
    {
        uint32_t mask = 0;
        for (uint32_t base = 0; base < q; base += tile) {
            uint32_t active = q - base < tile ? q - base : tile;
            if (a - q + base + active > TOPK) mask |= ((1U << active) - 1U) << base;
        }
        return mask;
    }
};
} // namespace qlih_v1
