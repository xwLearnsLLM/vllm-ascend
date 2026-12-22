#pragma once
#include "../../common/pool_key_indexer_plan.h"

#include <stdint.h>

#define PKI_INLINE __aicore__ inline

namespace pki {
constexpr uint32_t CandidateScoreBytes = sizeof(float), CandidateIdBytes = sizeof(uint32_t);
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

struct Merge {
    uint64_t partialOffset, outputRow;
    uint32_t splits, rows, batch, reserved;
};

static_assert(sizeof(Header) == 64 && sizeof(Batch) == 32 && sizeof(Task) == 32 && sizeof(Merge) == 32, "PKI plan ABI");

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
PKI_INLINE void ScheduleWave(JobPtr jobs, uint32_t groups, uint32_t parts, uint32_t start)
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
    for (uint32_t core = 0; core < pki_plan::CoreGroups; ++core)
        jobs[core].mergeRow = pki_plan::VectorLanesPerCore * core;
}

// Inputs are normalized lengths, never cumulative endpoints or physical PA capacity.
// The caller supplies physical row offsets (packed, padded or paged).
PKI_INLINE bool Normalize(Batch& b, int64_t rows, int64_t pools, int64_t tail, uint64_t qOffset, uint64_t poolOffset)
{
    if (rows < 0 || pools < 0 || pools > pki_plan::MaxPools || tail < 0 || tail >= pki_plan::PoolTokens ||
        rows > pki_plan::PoolTokens * pools + tail) {
        return false;
    }
    b = {qOffset,
         poolOffset,
         static_cast<uint32_t>(rows),
         static_cast<uint32_t>(pools),
         static_cast<uint32_t>(pki_plan::PoolTokens * pools + tail - rows),
         1};
    return true;
}

// B6, B7 and long B8 reserve four consecutive slots per request. Unused
// slots stay zero in the cleared plan and still join the AIV barrier.
template <class BatchPtr, class WordPtr>
PKI_INLINE void ScheduleFourWay(BatchPtr batches, WordPtr tasks, uint32_t batchCount)
{
    constexpr uint32_t slots = 4;
    static_assert(pki_plan::CoreGroups == slots * pki_plan::DecodeBatch &&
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

// Only small batches split. Keep at least minTiles K tiles per shard; zero
// history still needs one task to emit the current prefix without touching K.
PKI_INLINE uint32_t SplitCount(uint32_t tiles, uint32_t budget, uint32_t minTiles)
{
    uint32_t splits = 1;
    while (splits < pki_plan::MaxWaveParts && splits * 2 <= budget && splits * 2 <= tiles / minTiles) {
        splits *= 2;
    }
    return splits;
}

// Template address-space pointers keep the same code executable on CPU and AIV.
template <class HeaderPtr, class BatchPtr, class OffsetPtr, class TaskPtr, class MergePtr>
PKI_INLINE void Schedule(HeaderPtr h, BatchPtr batches, OffsetPtr offsets, TaskPtr tasks, MergePtr merges,
                         uint32_t minTiles)
{
    const uint32_t cores = h->cores;
    if (!cores || cores > pki_plan::CoreGroups || !minTiles || !h->batches) {
        h->status = BadConfig;
        return;
    }
    const uint32_t tile = h->qTile ? h->qTile : pki_plan::PrefillTile;
    uint64_t tiles = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        tiles += CeilDiv(batches[i].rows, tile);
    }
    const uint32_t budget = tiles && tiles < cores ? cores / static_cast<uint32_t>(tiles) : 1;
    uint64_t count = 0;
    uint32_t groups = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        const uint32_t rows = batches[i].rows;
        uint32_t splits = 1;
        if (rows && rows <= tile && budget > 1) {
            const uint32_t end = History(batches[i].start + rows - 1);
            splits = SplitCount(CeilDiv(end, pki_plan::TilePools), budget, minTiles);
        }
        batches[i].splits = splits;
        count += static_cast<uint64_t>(CeilDiv(rows, tile)) * splits;
        groups += splits > 1;
    }
    if (count > h->maxTasks || groups > h->maxMerges) {
        h->status = CapacityExceeded;
        return;
    }
    // Store round-robin issue order in contiguous per-core ranges. Each
    // compute group reads only its own [offsets[c], offsets[c+1]).
    const uint32_t n = static_cast<uint32_t>(count);
    for (uint32_t c = 0; c <= cores; ++c) {
        offsets[c] = (n / cores) * c + Min(c, n % cores);
    }
    uint32_t issued = 0, group = 0;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < h->batches; ++i) {
        const uint32_t splits = batches[i].splits;
        for (uint32_t q = 0; q < batches[i].rows; q += tile) {
            const uint32_t rows = Min(tile, batches[i].rows - q);
            const uint32_t end = History(batches[i].start + q + rows - 1);
            const uint32_t units = CeilDiv(end, pki_plan::TilePools);
            if (splits > 1) {
                merges[group].partialOffset = bytes;
                merges[group].outputRow = batches[i].qOffset + q;
                merges[group].splits = splits;
                merges[group].rows = rows;
                merges[group].batch = i;
                merges[group].reserved = 0;
                bytes +=
                    static_cast<uint64_t>(rows) * splits * pki_plan::Slots * (CandidateScoreBytes + CandidateIdBytes);
            }
            for (uint32_t j = 0; j < splits; ++j, ++issued) {
                const uint32_t slot = offsets[issued % cores] + issued / cores;
                tasks[slot].batch = i;
                tasks[slot].qBegin = q;
                tasks[slot].rows = rows;
                tasks[slot].kBegin = (units * j / splits) * pki_plan::TilePools;
                tasks[slot].kEnd = Min(end, (units * (j + 1) / splits) * pki_plan::TilePools);
                tasks[slot].split = j;
                tasks[slot].merge = splits > 1 ? group : kNoMerge;
                uint32_t policy = 0;
                if (h->batches == 1 && tile == pki_plan::PrefillTile && splits == 1 && rows == tile) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t history = end - (1 - half) * (pki_plan::LaunchRows / pki_plan::PoolTokens);
                        const uint32_t kind =
                            history <= pki_plan::MaxPrefillPools
                                ? pki_plan::Compact
                                : (history <= pki_plan::LongWindow ? pki_plan::Wide : pki_plan::Streaming);
                        policy |= kind << (half * pki_plan::StrategyBits);
                    }
                }
                tasks[slot].reserved = policy;
            }
            group += splits > 1;
        }
    }
    h->tasks = n;
    h->merges = groups;
    h->partialBytes = bytes;
    h->status = Ready;
}
}  // namespace pki
#undef PKI_INLINE
