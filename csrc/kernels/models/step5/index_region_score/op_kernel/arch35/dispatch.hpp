// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef IRS_DEVICE_DISPATCH_HPP
#define IRS_DEVICE_DISPATCH_HPP
#include <type_traits>

namespace IndexerRegionScorePaged {

// Every participant reads the same immutable metadata and reaches the same branch.
// Only equal complete requests with matching grid boundaries are certified here.
__aicore__ inline bool IsUniformRequestGrid(const PagedTilingData& t, GM_ADDR cu, GM_ADDR kv,
                                            IndexerRegionScoreWeighted::ScoreUniformPrefix& prefix)
{
    if (t.numRequests == 0U || cu == nullptr || t.qShardCount == 0U || t.qTile == 0U ||
        t.totalTokens % t.numRequests != 0U || t.numRequests % t.qShardCount != 0U) {
        return false;
    }
    if (t.batchTokens != 0U && t.batchTokens < t.totalTokens) {
        return false;
    }
    const uint32_t rows = t.totalTokens / t.numRequests;
    // Only shard boundaries must align with whole requests.
    if (rows == 0U || (t.totalTokens / t.qShardCount) % t.qTile != 0U) {
        return false;
    }
    // Bound the replicated scan by one metadata window. Larger request lists
    // use the shared planner's parallel metadata loading.
    if (t.numRequests > IndexerRegionScoreWeighted::SCORE_METADATA_CHUNK) {
        return false;
    }
    const auto bounds = reinterpret_cast<__gm__ const int32_t*>(cu);
    const auto lengths = reinterpret_cast<__gm__ const int32_t*>(kv);
    if (bounds[0] != 0) {
        return false;
    }
    if (kv == nullptr) {
        return false;
    }
    const int32_t firstKv = lengths[0];
    uint32_t expected = 0U;
    uint32_t request = 0U;
    for (; request < t.numRequests; ++request) {
        expected += rows;
        if (bounds[request + 1U] != static_cast<int32_t>(expected) || lengths[request] != firstKv) {
            break;
        }
    }
    if (request == t.numRequests) {
        return true;
    }
    prefix = {request, rows, firstKv};
    return false;
}

// A validated local Q1 partition crosses one device helper boundary. Ordinary
// entries retain their default schedule construction and template instantiation.
template <typename Cache, typename Selection>
__aicore__ __attribute__((noinline)) static void RunPreparedQ1(
    GM_ADDR query, GM_ADDR weights, GM_ADDR key, GM_ADDR lengths, GM_ADDR table, GM_ADDR cu, GM_ADDR output,
    GM_ADDR ids, GM_ADDR gbsa, GM_ADDR workspace, const PagedTilingData& t,
    const IndexerRegionScoreWeighted::ScorePartition& partition, AscendC::TPipe* pipe)
{
    IndexerRegionScoreWeighted::RegionScoreRunner<Cache, Selection> runner;
    const ScoreArguments args{query, weights, key, lengths, table, cu, output, ids, gbsa, workspace, nullptr, pipe};
    runner.Run(args, t, &partition);
}

template <typename Selection>
struct PreparedQ1Entry {
    template <typename Cache>
    __aicore__ __attribute__((always_inline)) static inline void Run(
        const ScoreArguments& args, const PagedTilingData& t,
        const IndexerRegionScoreWeighted::ScorePartition& partition)
    {
        RunPreparedQ1<Cache, Selection>(args.query, args.weights, args.keySummary, args.actualKvLengths,
                                        args.blockTable, args.cuSeqLens, args.output, args.selectedRegionIds,
                                        args.gbsaIdx, args.workspace, t, partition, args.pipe);
    }
};

template <typename Selection>
__aicore__ __attribute__((always_inline)) inline void RunPreparedQ1Paged(
    const ScoreArguments& args, const PagedTilingData& t, const IndexerRegionScoreWeighted::ScorePartition& partition)
{
    using Entry = PreparedQ1Entry<Selection>;
    const bool strided = UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion, t.summariesPerPage, t.proxyDim,
                                                t.numPhysicalPages, t.seqK);
    if constexpr (sizeof(QkInputType) == 2U) {
        if (t.proxyDim == 128U) {
            IndexerRegionScorePaged::DispatchPagedCache<true, Entry>(strided, t.pageLoadMode, args, t, partition);
            return;
        }
    }
    IndexerRegionScorePaged::DispatchPagedCache<false, Entry>(strided, t.pageLoadMode, args, t, partition);
}

template <typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunWithStrategies(const ScoreArguments& args)
{
    PagedTilingData schedule;
    const auto words = reinterpret_cast<__gm__ const uint32_t*>(args.tiling);
    schedule.numRequests = words[offsetof(PagedTilingData, numRequests) / sizeof(uint32_t)];
    schedule.totalTokens = words[offsetof(PagedTilingData, totalTokens) / sizeof(uint32_t)];
    schedule.qShardCount = words[offsetof(PagedTilingData, qShardCount) / sizeof(uint32_t)];
    schedule.qTile = words[offsetof(PagedTilingData, qTile) / sizeof(uint32_t)];
    schedule.batchTokens = words[offsetof(PagedTilingData, batchTokens) / sizeof(uint32_t)];
    IndexerRegionScoreWeighted::ScoreUniformPrefix prefix{};
    if (IsUniformRequestGrid(schedule, args.cuSeqLens, args.actualKvLengths, prefix)) {
        return RunGridWithStrategies<SelectionStrategy>(args);
    }
    schedule.kShardCount = words[offsetof(PagedTilingData, kShardCount) / sizeof(uint32_t)];
    schedule.usedCubeCores = words[offsetof(PagedTilingData, usedCubeCores) / sizeof(uint32_t)];
    schedule.seqK = words[offsetof(PagedTilingData, seqK) / sizeof(uint32_t)];
    schedule.regionSize = words[offsetof(PagedTilingData, regionSize) / sizeof(uint32_t)];
    schedule.groups = words[offsetof(PagedTilingData, groups) / sizeof(uint32_t)];
    schedule.headsPerGroup = words[offsetof(PagedTilingData, headsPerGroup) / sizeof(uint32_t)];
    schedule.pageCols = words[offsetof(PagedTilingData, pageCols) / sizeof(uint32_t)];
    schedule.summariesPerPage = words[offsetof(PagedTilingData, summariesPerPage) / sizeof(uint32_t)];
    if (schedule.numRequests >= 2U && schedule.numRequests <= IndexerRegionScoreWeighted::LOCAL_Q1_REQUESTS &&
        schedule.totalTokens == schedule.numRequests &&
        (schedule.batchTokens == 0U || schedule.batchTokens >= schedule.totalTokens)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, localTiling, args.tiling);
        IndexerRegionScoreWeighted::ScorePartition localPartition;
        bool useLocalPlan = false;
        const auto costs = IndexerRegionScoreWeighted::GetScoreWorkCosts(
            localTiling, IndexerRegionScoreWeighted::ScoreQueryBand(localTiling));
        uint32_t pair = GetBlockIdx();
        if ASCEND_IS_AIV {
            pair /= GetTaskRation();
        }
        if (IndexerRegionScoreWeighted::TryLocalQ1Partition(localTiling, args.cuSeqLens, args.actualKvLengths, pair,
                                                            costs, localPartition, &useLocalPlan)) {
            if (!useLocalPlan) {
                RunGridWithStrategies<SelectionStrategy>(args);
            } else {
                RunPreparedQ1Paged<SelectionStrategy>(args, localTiling, localPartition);
            }
            return;
        }
    }
    if (!IndexerRegionScoreWeighted::ShouldPrepareScorePartition(schedule, args.cuSeqLens, args.actualKvLengths,
                                                                 IndexerRegionScoreWeighted::ScoreQueryBand(schedule),
                                                                 prefix)) {
        return RunGridWithStrategies<SelectionStrategy>(args);
    }
    if ASCEND_IS_AIC {
        IndexerRegionScoreWeighted::RunCoreWithStrategies<SelectionStrategy, true>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
    } else {
        IndexerRegionScoreWeighted::RunCoreWithStrategies<SelectionStrategy, false>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
    }
}
}  // namespace IndexerRegionScorePaged
#endif
