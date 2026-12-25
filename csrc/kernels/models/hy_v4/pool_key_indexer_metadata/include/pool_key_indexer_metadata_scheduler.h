#pragma once
#include "../../common/pool_key_indexer_plan.h"

#include <stdint.h>

#define PKI_INLINE __aicore__ inline

namespace pki {
constexpr uint32_t kNoMerge = UINT32_MAX;

struct Header {
    uint32_t version, status, cores, batches;
    uint32_t tasks, merges, maxTasks, maxMerges;
    uint64_t partialBytes, totalRows;
    uint32_t qTile, kTile, reserved[2];
};

struct Batch {
    uint64_t qOffset, poolOffset;
    uint32_t rows, pools, start, splits;
};

struct Task {
    uint32_t batch, qBegin, rows, kBegin;
    uint32_t kEnd, split, merge, reserved;
};

static_assert(sizeof(Header) == 64 && sizeof(Batch) == 32 && sizeof(Task) == 32, "PKI plan ABI");

enum Status : uint32_t { Ready, BadConfig, BadLength, CapacityExceeded, Building };

PKI_INLINE uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    return x / y + (x % y != 0);
}
PKI_INLINE uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
PKI_INLINE uint32_t History(uint32_t position)
{
    return position / pki_plan::PoolTokens;
}
PKI_INLINE uint32_t CurrentCount(uint32_t position)
{
    return position % pki_plan::PoolTokens + 1;
}
PKI_INLINE uint32_t CurrentOffset(uint32_t position)
{
    return pki_plan::PoolTokens * Min(History(position), pki_plan::Slots - 1);
}

// Assign the incomplete wave to the shortest histories. The final shard
// absorbs the residue after aligning the other shards to the Cube tile.
template <class JobPtr>
PKI_INLINE void ScheduleWave(JobPtr jobs, uint32_t groups, uint32_t parts, uint32_t start, uint32_t cores)
{
    for (uint32_t group = 0; group < groups; ++group) {
        const uint32_t row = group * pki_plan::LaunchRows;
        const uint32_t end = History(start + row + pki_plan::LaunchRows - 1);
        const uint32_t stride = end / (parts * pki_plan::ShardAlignment) * pki_plan::ShardAlignment;
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t core = group * parts + part;
            jobs[core].row = row;
            jobs[core].begin = part * stride;
            jobs[core].count = part + 1 == parts ? end - part * stride : stride;
        }
    }
    for (uint32_t core = 0; core < cores; ++core) jobs[core].mergeRow = pki_plan::VectorLanesPerCore * core;
}

// The table stores contiguous ranges per core, so round up each range before summing.
PKI_INLINE uint32_t PrefillPacking(uint32_t launches, uint32_t cores)
{
    using namespace pki_plan;
    const uint32_t full = launches / cores, extra = launches % cores;
    for (uint32_t pack = 1; pack <= MaxLaunchesPerTask; pack *= 2) {
        if ((cores - extra) * PrefillTaskCount(full, pack) + extra * PrefillTaskCount(full + 1, pack) <= MaxTasks)
            return pack;
    }
    return 0;
}

// Give the groups with an extra launch shorter histories in the skewed case.
template <class OffsetPtr, class WordPtr>
PKI_INLINE uint32_t SchedulePrefill(OffsetPtr offsets, WordPtr tasks, uint32_t cores, uint32_t launches,
                                    uint32_t firstBlock, uint32_t perTask, uint32_t start, bool skew)
{
    using namespace pki_plan;
    const uint32_t full = launches / cores, extra = launches % cores;
    uint32_t issued = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        offsets[core] = issued;
        const uint32_t launchesOnCore = full + (core < extra);
        const uint32_t width = !skew ? cores : (core < extra ? extra : cores - extra);
        const uint32_t shift = skew && core >= extra ? extra * full : 0;
        for (uint32_t j = 0; j < launchesOnCore; j += perTask) {
            auto dst = tasks + issued++ * TaskWords;
            const uint32_t count = Min(launchesOnCore - j, perTask);
            const uint32_t first = firstBlock + core + shift + j * width;
            uint32_t policy = 0, end = 0;
            for (uint32_t l = 0; l < count; ++l) {
                const uint32_t row = (first + l * width) * LaunchRows;
                end = History(start + row + LaunchRows - 1);
                const uint32_t kind = end <= MaxPrefillPools ? Compact : end <= LongWindow ? Wide : Streaming;
                policy |= kind << (l * StrategyBits);
            }
            dst[BeginRow] = first * LaunchRows;
            dst[BeginPool] = skew ? width * LaunchRows : 0;
            dst[RowCount] = count * LaunchRows;
            dst[EndPool] = end;
            dst[Merge] = kNoMerge;
            dst[pki_plan::Reserved] = policy;
        }
    }
    offsets[cores] = issued;
    return issued;
}

// One cyclic launch per query block, with no per-core prefixes or task table.
template <class WordPtr>
PKI_INLINE void ScheduleBlocks(WordPtr words, uint32_t batchCount, uint32_t totalRows, uint32_t cores, bool paged,
                               uint32_t poolLimit, uint32_t rowLimit)
{
    // Also used when a dense B1 wave can't fit the task table, before
    // writing any dense-only fields into the initially cleared plan.
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < batchCount; ++i) {
        auto record = words + pki_plan::HeaderWords + i * pki_plan::BatchWords;
        blocks += CeilDiv(record[pki_plan::FastRows], pki_plan::LaunchRows);
        record[pki_plan::QueryBlockEnd] = blocks;
    }
    words[pki_plan::Version] = pki_plan::BlockVersion;
    words[pki_plan::Cores] = cores;
    words[pki_plan::Batches] = batchCount;
    words[pki_plan::Tasks] = blocks;
    words[pki_plan::TaskLimit] = pki_plan::MaxQueryBlocks;
    words[pki_plan::RowsLow] = totalRows;
    words[pki_plan::RowTile] = pki_plan::LaunchRows;
    words[pki_plan::PoolTile] = pki_plan::TilePools;
    words[pki_plan::BlockMode] = paged ? pki_plan::PagedBlocks : pki_plan::DenseBlocks;
    words[pki_plan::BlockCapacity] = poolLimit;
    words[pki_plan::BlockRowLimit] = rowLimit;
    words[pki_plan::Status] = Ready;
}

// B6, B7 and long B8 reserve four consecutive slots per request. Unused
// slots stay zero in the cleared plan and still join the AIV barrier.
template <class BatchPtr, class WordPtr>
PKI_INLINE void ScheduleFourWay(BatchPtr batches, WordPtr tasks, uint32_t batchCount)
{
    constexpr uint32_t slots = pki_plan::LocalShards;
    static_assert(pki_plan::LegacyCoreGroups == slots * pki_plan::DecodeBatch &&
                      pki_plan::LegacyMaxPools % pki_plan::ShardAlignment == 0 &&
                      pki_plan::MaxPools <= slots * pki_plan::LegacyMaxPools,
                  "four-way shard-local u16 IDs");
    for (uint32_t i = 0; i < batchCount; ++i) {
        const uint32_t pools = batches[i].pools, start = batches[i].start;
        const uint32_t stride = CeilDiv(pools ? pools : 1, slots * pki_plan::ShardAlignment) * pki_plan::ShardAlignment;
        const uint32_t end = History(start + pki_plan::DecodeRows - 1);
        // Row zero sees the shortest history. If its last shard cannot supply
        // 511 candidates, the first slot writes all six rows directly.
        const bool shardSafe = History(start) >= (slots - 1) * stride + pki_plan::Slots - 1;
        const uint32_t parts = shardSafe ? slots : 1;
        batches[i].splits = parts;
        for (uint32_t s = 0; s < parts; ++s) {
            auto dst = tasks + (i * slots + s) * pki_plan::TaskWords;
            dst[pki_plan::Request] = i;
            dst[pki_plan::RawKeys] = 0;
            dst[pki_plan::PoolStride] = stride;
            dst[pki_plan::ShardBegin] = s * stride;
            dst[pki_plan::ShardEnd] = s + 1 == parts ? end : Min(end, (s + 1) * stride);
            dst[pki_plan::Shards] = parts;
            dst[pki_plan::MergeRow] =
                parts > 1 && s * pki_plan::DecodeTile < pki_plan::DecodeRows ? s * pki_plan::DecodeTile : UINT32_MAX;
            dst[pki_plan::ShardId] = s;
        }
    }
}

// Reserve one group per request and spend the rest on the most expensive
// remaining tiles. Try a larger split only when every row can fill all lists.
template <class BatchPtr>
PKI_INLINE uint32_t BalanceDecode(BatchPtr batches, uint32_t batchCount, uint32_t cores)
{
    using namespace pki_plan;
    uint32_t counts[LargeBatch], pools[LargeBatch], starts[LargeBatch];
    for (uint32_t b = 0; b < batchCount; ++b) {
        counts[b] = 1;
        pools[b] = batches[b].pools;
        starts[b] = batches[b].start;
    }
    uint32_t used = batchCount;
    for (; used < cores; ++used) {
        uint32_t best = batchCount, cost = 0;
        for (uint32_t b = 0; b < batchCount; ++b) {
            const uint32_t n = counts[b], g = pools[b];
            if (g < 4096 || n >= MaxWaveParts || !SafeDecodeSplit(g, starts[b], n + 1)) continue;
            const uint32_t longest = DecodeStride(g, n);
            if (longest > cost) {
                best = b;
                cost = longest;
            }
        }
        if (best == batchCount) break;
        ++counts[best];
    }
    for (uint32_t b = 0; b < batchCount; ++b) batches[b].splits = counts[b];
    return used;
}

// Compact B8/Q6: always 24 tasks in request/row order and one task per
// working group, even when the last few MIX groups in the launch are idle.
template <class HeaderPtr, class BatchPtr, class OffsetPtr, class TaskPtr>
PKI_INLINE void ScheduleCompactDecode(HeaderPtr h, BatchPtr batches, OffsetPtr offsets, TaskPtr tasks)
{
    using namespace pki_plan;
    uint32_t issued = 0;
    for (uint32_t b = 0; b < DecodeBatch; ++b) {
        for (uint32_t row = 0; row < DecodeRows; row += DecodeTile, ++issued) {
            offsets[issued] = issued;
            tasks[issued].batch = b;
            tasks[issued].qBegin = row;
            tasks[issued].rows = DecodeTile;
            tasks[issued].kEnd = History(batches[b].start + row + DecodeTile - 1);
            tasks[issued].merge = kNoMerge;
        }
    }
    offsets[issued] = issued;
    h->cores = issued;
    h->tasks = issued;
    h->status = Ready;
}
}  // namespace pki
#undef PKI_INLINE
