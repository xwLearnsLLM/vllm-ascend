// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Included inside each scheduler namespace to preserve entry symbols; parenthesized calls suppress ADL across them.
// Keep strategy selection shared with prepared schedules while the entry policy
// retains each caller's inline or isolated device-call boundary.
template <bool D128, typename Entry, typename... Args>
__aicore__ __attribute__((always_inline)) inline void DispatchPagedCache(
    bool strided, uint32_t pageLoadMode, const Args &...args)
{
    using Strided = typename std::conditional<D128,
        StridedPagedD128KeyCacheStrategy, StridedPagedCacheStrategy>::type;
    using Partial = typename std::conditional<D128,
        PartialPagedD128KeyCacheStrategy, PartialPagedCacheStrategy>::type;
    using Contiguous = typename std::conditional<D128,
        PagedD128KeyCacheStrategy, PagedCacheStrategy>::type;
    if (strided) {
        Entry::template Run<Strided>(args...);
    } else if (pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        Entry::template Run<Partial>(args...);
    } else {
        Entry::template Run<Contiguous>(args...);
    }
}

template <typename SelectionStrategy>
struct LoadedPagedEntry {
    template <typename CacheStrategy>
    __aicore__ __attribute__((always_inline)) static inline void Run(
        const ScoreArguments &args, const PagedTilingData &tiling)
    {
        RegionScoreRunner<CacheStrategy, SelectionStrategy> runner;
        runner.Run(args, tiling);
    }
};

template <typename CacheStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedInline(const ScoreArguments &args)
{
    // 在被选中的实现内部解析完整 POD 一次。
    PagedTilingData sharedTiling{};
    ReadPagedScoreTiling(sharedTiling, args.tiling);
    LoadedPagedEntry<SelectionStrategy>::template Run<CacheStrategy>(args, sharedTiling);
}

template <typename CacheStrategy, typename SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunPagedCubeWithStrategies(GM_ADDR query, GM_ADDR weights,
    GM_ADDR pagedKeySummary, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    const ScoreArguments args{query, weights, pagedKeySummary, actualKvLengths,
        blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe};
    (RunPagedInline<CacheStrategy, SelectionStrategy>)(args);
}

template <typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((always_inline)) inline void RunD128PagedInline(const ScoreArguments &args)
{
    PagedTilingData sharedTiling{};
    ReadPagedScoreTiling(sharedTiling, args.tiling);
    (DispatchPagedCache<true, LoadedPagedEntry<SelectionStrategy>>)(
        STRIDED, sharedTiling.pageLoadMode, args, sharedTiling);
}

template <typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((noinline)) void RunD128PagedCubeIsolated(GM_ADDR query, GM_ADDR weights,
    GM_ADDR key, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    const ScoreArguments args{query, weights, key, actualKvLengths,
        blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe};
    (RunD128PagedInline<SelectionStrategy, STRIDED>)(args);
}

template <typename SelectionStrategy>
struct PagedCubeEntry {
    template <typename CacheStrategy>
    __aicore__ __attribute__((always_inline)) static inline void Run(const ScoreArguments &args)
    {
        if constexpr (std::is_same<CacheStrategy, PagedCacheStrategy>::value) {
            (RunPagedInline<CacheStrategy, SelectionStrategy>)(args);
        } else {
            RunPagedCubeWithStrategies<CacheStrategy, SelectionStrategy>(
                args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
                args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
        }
    }
};

template <typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedCube(const ScoreArguments &args)
{
    const bool strided = UseStridedPagedKeyCopyFromTiling(args.tiling);
    auto global = reinterpret_cast<__gm__ uint64_t *>(args.tiling);
    const uint32_t pageLoadMode = strided ? 0U : global[offsetof(PagedTilingData, pageLoadMode) / sizeof(uint64_t)];
    (DispatchPagedCache<false, PagedCubeEntry<SelectionStrategy>>)(strided, pageLoadMode, args);
}

template <typename SelectionStrategy, bool CUBE>
__aicore__ __attribute__((always_inline)) inline void RunScoreEntry(const ScoreArguments &args)
{
    if constexpr (sizeof(QkInputType) == 2U) {
        const auto words = reinterpret_cast<__gm__ uint32_t *>(args.tiling);
        if (words[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)] == 128U) {
            if constexpr (CUBE) {
                if (UseStridedPagedKeyCopyFromTiling(args.tiling, 128U)) {
                    RunD128PagedCubeIsolated<SelectionStrategy, true>(args.query, args.weights,
                        args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens, args.output,
                        args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
                    return;
                }
                RunD128PagedCubeIsolated<SelectionStrategy>(args.query, args.weights,
                    args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens, args.output,
                    args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
            } else {
                (RunD128PagedInline<SelectionStrategy>)(args);
            }
            return;
        }
    }
    if constexpr (CUBE) {
        (RunPagedCube<SelectionStrategy>)(args);
    } else {
        (RunPagedInline<PagedCacheStrategy, SelectionStrategy>)(args);
    }
}
