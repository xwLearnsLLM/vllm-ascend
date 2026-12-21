// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef IRS_WEIGHTED_LOCAL_Q1_PLAN_HPP
#define IRS_WEIGHTED_LOCAL_Q1_PLAN_HPP

constexpr uint32_t LOCAL_Q1_REQUESTS = 128U;

// Q1 has one complete Q band per request. A cut may cross the Key-load
// component, but the unchanged K-major iterator always owns complete macros.
__aicore__ inline DeviceScoreCut LocalQ1Cut(const uint64_t* prefix, uint32_t requests, uint64_t target,
                                            uint32_t keyCost, uint32_t tileCost)
{
    const uint32_t first = SparseIndexer::Common::Block::FindScoreWorkItem(prefix, requests, target);
    if (first == requests) return {requests, 0U, 0U};
    const uint32_t cost = keyCost + tileCost;
    constexpr uint32_t width = PAGED_K_MACRO / PAGED_NR;
    const uint64_t fullCost = static_cast<uint64_t>(width) * cost;
    const uint64_t local = target - prefix[first];
    const uint64_t microtiles = (prefix[first + 1U] - prefix[first]) / cost;
    const uint32_t macros = static_cast<uint32_t>(microtiles / width + (microtiles % width != 0U));
    uint32_t macro = PagedMin(static_cast<uint32_t>(local / fullCost), macros - 1U);
    const uint64_t remaining = microtiles - static_cast<uint64_t>(macro) * width;
    const uint32_t activeWidth = remaining < width ? static_cast<uint32_t>(remaining) : width;
    if (local - static_cast<uint64_t>(macro) * fullCost > static_cast<uint64_t>(keyCost) * activeWidth) {
        ++macro;
    }
    return {first, macro, 0U};
}

__aicore__ inline ScorePartition SelectLocalScorePartition(const PagedTilingData& tiling, const uint64_t* prefix,
                                                           uint32_t pair, uint64_t gridPeak, ScoreWorkCosts costs)
{
    const uint32_t requests = tiling.numRequests;
    const uint64_t scanCost = 4U * tiling.usedCubeCores + (requests + 1U) / 2U;
    if (!PreferScoreCuts(prefix[requests], gridPeak, tiling.usedCubeCores, costs, scanCost)) {
        return {};
    }
    const auto range = SplitWideScoreWork(prefix[requests], tiling.usedCubeCores, pair);
    return {LocalQ1Cut(prefix, requests, range.first, costs.key, costs.tile),
            LocalQ1Cut(prefix, requests, range.end, costs.key, costs.tile), true};
}

// A complete request band ends at actualKvLength - 1 regardless of its Q row count.
// Keep Q1's shift-based scan and use the same rounded K512 load count for both planners.
__aicore__ inline bool BuildLocalScorePrefix(const PagedTilingData& tiling, GM_ADDR cu, GM_ADDR kv, uint32_t rows,
                                             uint32_t combined, uint64_t* prefix)
{
    const auto bounds = reinterpret_cast<__gm__ const int32_t*>(cu);
    const auto lengths = reinterpret_cast<__gm__ const int32_t*>(kv);
    if (bounds[0] != 0) return false;
    prefix[0U] = 0U;
    const bool shiftRegions = (tiling.regionSize & (tiling.regionSize - 1U)) == 0U;
    const uint32_t regionShift = static_cast<uint32_t>(__builtin_ctz(tiling.regionSize));
    const uint32_t maxMicrotiles = tiling.seqK / PAGED_NR + (tiling.seqK % PAGED_NR != 0U);
    for (uint32_t request = 0U; request < tiling.numRequests; ++request) {
        if (bounds[request + 1U] != static_cast<int32_t>((request + 1U) * rows)) return false;
        const int32_t length = lengths[request];
        const uint32_t position = length > 1 ? static_cast<uint32_t>(length - 1) : 0U;
        const uint32_t regions = shiftRegions ? position >> regionShift : position / tiling.regionSize;
        const uint32_t visible = PagedMin(tiling.seqK, regions);
        const uint32_t macros = visible / PAGED_K_MACRO + (visible % PAGED_K_MACRO != 0U);
        const uint32_t microtiles = PagedMin(macros * (PAGED_K_MACRO / PAGED_NR), maxMicrotiles);
        prefix[request + 1U] = prefix[request] + static_cast<uint64_t>(microtiles) * combined;
    }
    return true;
}

__aicore__ inline uint64_t LocalScoreGridPeak(const PagedTilingData& tiling, const uint64_t* prefix, uint32_t rows)
{
    const uint32_t qTiles = tiling.totalTokens / tiling.qTile + (tiling.totalTokens % tiling.qTile != 0U);
    const uint32_t rowsPerShard = (qTiles / tiling.qShardCount) * tiling.qTile;
    const uint32_t extraShards = qTiles % tiling.qShardCount;
    uint64_t peak = 0U;
    uint32_t begin = 0U;
    for (uint32_t shard = 0U; shard < PagedMin(qTiles, tiling.qShardCount); ++shard) {
        const uint32_t end =
            PagedMin(tiling.totalTokens, begin + rowsPerShard + (shard < extraShards ? tiling.qTile : 0U));
        const uint64_t work = prefix[end / rows] - prefix[begin / rows];
        peak = work > peak ? work : peak;
        begin = end;
    }
    return tiling.kShardCount == 1U ? peak : ShareScoreGridWork(peak, tiling.kShardCount);
}

// Return true only when every participant can solve the same Q1 problem from
// immutable input metadata. All other shapes retain the shared planner.
__aicore__ __attribute__((noinline)) static bool TryLocalQ1Partition(const PagedTilingData& tiling, GM_ADDR cu,
                                                                     GM_ADDR kv, uint32_t pair, ScoreWorkCosts costs,
                                                                     ScorePartition& partition, bool* prepare = nullptr)
{
    const uint32_t requests = tiling.numRequests;
    if (requests < 2U || requests > LOCAL_Q1_REQUESTS || tiling.totalTokens != requests || cu == nullptr ||
        kv == nullptr || tiling.usedCubeCores == 0U || pair >= tiling.usedCubeCores || tiling.qShardCount == 0U ||
        tiling.kShardCount == 0U || tiling.qTile == 0U || tiling.regionSize == 0U || tiling.seqK == 0U ||
        tiling.pageCols == 0U || (tiling.batchTokens != 0U && tiling.batchTokens < tiling.totalTokens)) {
        return false;
    }
    uint64_t prefix[LOCAL_Q1_REQUESTS + 1U];
    // Charge the actual one-row M16 geometry instead of the full qBand tile.
    const uint32_t tileCost = tiling.groups * ((tiling.headsPerGroup + 15U) / 16U);
    if (!BuildLocalScorePrefix(tiling, cu, kv, 1U, costs.key + tileCost, prefix)) return false;
    const uint64_t gridPeak = LocalScoreGridPeak(tiling, prefix, 1U);
    if (prepare != nullptr) {
        if (tiling.usedCubeCores <= 1U) {
            *prepare = false;
            partition = {};
            return true;
        }
        // Reproduce the dispatch prescreen separately from the local cut
        // decision. Its full-Q-band rounding and publication allowance differ.
        const auto bound = GetScorePlanningBound(tiling);
        const uint64_t fragments = bound.maxQ < requests ? bound.maxQ : requests;
        *prepare = bound.maxN * (costs.key * fragments + costs.tile * bound.maxQ) > bound.cost;
        if (*prepare && requests <= SCORE_METADATA_CHUNK / 4U) {
            *prepare = PreferScoreCuts(prefix[requests], gridPeak, tiling.usedCubeCores, costs, bound.cost);
        }
        if (!*prepare) {
            partition = {};
            return true;
        }
    }
    const ScoreWorkCosts actual{costs.key, tileCost};
    partition = SelectLocalScorePartition(tiling, prefix, pair, gridPeak, actual);
    return true;
}

// A complete one-band request needs only two scalar cuts per participant.
// Bound replicated metadata work by the existing single-window capacity.
__aicore__ __attribute__((noinline)) static bool TryLocalRequestPartition(const PagedTilingData& tiling, GM_ADDR cu,
                                                                          GM_ADDR kv, uint32_t qBand, uint32_t pair,
                                                                          ScoreWorkCosts costs,
                                                                          ScorePartition& partition)
{
    const uint32_t requests = tiling.numRequests;
    if (requests <= SCORE_METADATA_CHUNK / 4U || requests > SCORE_METADATA_CHUNK || cu == nullptr || kv == nullptr ||
        qBand == 0U || tiling.usedCubeCores == 0U || pair >= tiling.usedCubeCores || tiling.qShardCount == 0U ||
        tiling.kShardCount == 0U || tiling.regionSize == 0U || tiling.totalTokens % requests != 0U ||
        tiling.batchBegin != 0U || (tiling.batchTokens != 0U && tiling.batchTokens < tiling.totalTokens)) {
        return false;
    }
    const uint32_t rows = tiling.totalTokens / requests;
    if (rows == 0U || rows > qBand || tiling.qTile == 0U || tiling.qTile % rows != 0U) return false;
    uint64_t prefix[SCORE_METADATA_CHUNK + 1U];
    const DeviceWorkShape band{0U, rows, qBand, PAGED_K_MACRO, tiling.seqK, tiling.regionSize, 0, tiling.headsPerGroup};
    const uint32_t tileCost = TailBandCost(band, costs.tile);
    if (!BuildLocalScorePrefix(tiling, cu, kv, rows, costs.key + tileCost, prefix)) return false;
    const uint64_t gridPeak = LocalScoreGridPeak(tiling, prefix, rows);
    const ScoreWorkCosts actual{costs.key, tileCost};
    partition = SelectLocalScorePartition(tiling, prefix, pair, gridPeak, actual);
    return true;
}

#endif
