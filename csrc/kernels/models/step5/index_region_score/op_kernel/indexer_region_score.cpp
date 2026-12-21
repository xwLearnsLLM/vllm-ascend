// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
// 按 TilingKey 分支解析对应的缓存 ABI。
#include "kernel_operator.h"
#include "arch35/score_arguments.hpp"
#include "arch35/indexer_region_score_pipeline.h"
#include "arch35/block/block_topk.hpp"
#include "arch35/weighted_pipeline.hpp"
#include "arch35/resident_score.hpp"
#include "arch35/resident_query_score.hpp"

using namespace IndexerRegionScorePaged;

namespace IndexerRegionScorePaged {
// Check page pitch before loading the rest of the tiling fields on the compact path.
__aicore__ inline bool UseStridedPagedKeyCopyFromTiling(GM_ADDR tiling, uint32_t dimension = 0U)
{
    auto words = reinterpret_cast<__gm__ uint32_t*>(tiling);
    auto wideWords = reinterpret_cast<__gm__ uint64_t*>(tiling);
    if (dimension == 0U) {
        dimension = words[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)];
    }
    const uint32_t pageRows = words[offsetof(PagedTilingData, summariesPerPage) / sizeof(uint32_t)];
    const uint64_t pageStride = wideWords[offsetof(PagedTilingData, cacheStridePage) / sizeof(uint64_t)];
    if (pageRows > kPagedKeyMacro / 2U || pageStride <= static_cast<uint64_t>(pageRows) * dimension) {
        return false;
    }
    const uint64_t regionStride = wideWords[offsetof(PagedTilingData, cacheStrideRegion) / sizeof(uint64_t)];
    const uint32_t physicalPages = words[offsetof(PagedTilingData, numPhysicalPages) / sizeof(uint32_t)];
    const uint32_t regions = words[offsetof(PagedTilingData, seqK) / sizeof(uint32_t)];
    return UseStridedPagedKeyCopy(pageStride, regionStride, pageRows, dimension, physicalPages, regions);
}

__aicore__ __attribute__((always_inline)) inline void ReadPagedScoreTiling(PagedTilingData& data, GM_ADDR tiling)
{
    auto local = reinterpret_cast<uint32_t*>(&data);
    const auto global = reinterpret_cast<__gm__ uint32_t*>(tiling);
    for (uint32_t i = 0U; i < sizeof(PagedTilingData) / sizeof(uint32_t); ++i) {
        local[i] = global[i];
    }
}

#include "arch35/score_paged_entry.inc"

template <typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunGridWithStrategies(const ScoreArguments& args)
{
    if ASCEND_IS_AIC {
        RunScoreEntry<SelectionStrategy, true>(args);
    } else {
        RunScoreEntry<SelectionStrategy, false>(args);
    }
}
}  // namespace IndexerRegionScorePaged

namespace IndexerRegionScoreWeighted {
#include "arch35/score_paged_entry.inc"

template <typename SelectionStrategy, bool Cube>
__aicore__ __attribute__((noinline)) void RunCoreWithStrategies(GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary,
                                                                GM_ADDR actualKvLengths, GM_ADDR blockTable,
                                                                GM_ADDR cuSeqLens, GM_ADDR output,
                                                                GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx,
                                                                GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe* pipe)
{
    const ScoreArguments args{query,  weights,           keySummary, actualKvLengths, blockTable, cuSeqLens,
                              output, selectedRegionIds, gbsaIdx,    workspace,       tiling,     pipe};
    IndexerRegionScoreWeighted::RunScoreEntry<SelectionStrategy, Cube>(args);
}
}  // namespace IndexerRegionScoreWeighted

#include "arch35/dispatch.hpp"
#include "arch35/block/score_schedule_registry.hpp"

namespace IndexerRegionScorePaged {

__aicore__ inline bool UseNativeSelection(uint32_t selection)
{
    return (selection & IndexerRegionScore::Block::kSelectionKeepMask) == IndexerRegionScore::FusedSelect::kNativeTopK;
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
// Select once at the Score/TopK boundary so the two selectors share all Score paths.
struct PagedCausalPolicy {
    template <class Tiling>
    __aicore__ static inline bool UsesFused(const Tiling& t)
    {
        return t.proxyDim != 256U || !UseNativeSelection(t.selectionConfig);
    }

    template <class Arguments>
    __aicore__ __attribute__((noinline)) static void Select(const Arguments& args)
    {
        if (UsesFused(args.tiling)) {
            FusedTopKPolicy::Select(args);
        } else {
            IdCompactBatchTopKPolicy::Select(args);
        }
    }
};
using PagedCausalTopK = IndexerRegionScore::Block::BlockTopK<PagedCausalPolicy>;
#endif

template <uint64_t Key>
__aicore__ __attribute__((always_inline)) inline void RunScoreSchedule(const ScoreArguments& args)
{
    using Schedule = ScoreScheduleFor<Key>;
    if constexpr (Schedule::kind == ScoreScheduleKind::GridOrWeighted) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
        if constexpr (sizeof(QkInputType) == 2U) {
            RunWithStrategies<PagedCausalTopK>(args);
            return;
        }
#endif
        RunWithStrategies<FusedTopKStrategy>(args);
    } else {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, data, args.tiling);
        constexpr bool forceQuery = Schedule::kind == ScoreScheduleKind::QueryResident;
#if defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT8_E4M3FN) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN)
        if constexpr (Schedule::kind == ScoreScheduleKind::ModelDecode || forceQuery) {
            ResidentScoreTrial::Run<forceQuery>(data, args.query, args.weights, args.keySummary, args.actualKvLengths,
                                                args.blockTable, args.cuSeqLens, args.output, args.selectedRegionIds,
                                                args.gbsaIdx, args.workspace, args.pipe);
        } else
#endif
        {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
            if (UseNativeSelection(data.selectionConfig)) {
                ResidentScore::Run<forceQuery, Native512TopKStrategy>(
                    data, args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable,
                    args.cuSeqLens, args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.pipe);
                return;
            }
#endif
            ResidentScore::Run<forceQuery>(data, args.query, args.weights, args.keySummary, args.actualKvLengths,
                                           args.blockTable, args.cuSeqLens, args.output, args.selectedRegionIds,
                                           args.gbsaIdx, args.workspace, args.pipe);
        }
    }
}
}  // namespace IndexerRegionScorePaged

extern "C" __global__ __aicore__ void fi_indexer_region_score(GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary,
                                                              GM_ADDR actualKvLengths, GM_ADDR blockTable,
                                                              GM_ADDR cuSeqLens, GM_ADDR output, GM_ADDR gbsaIdx,
                                                              GM_ADDR gbsaCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PagedTilingData);
    AscendC::TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GM_ADDR selectedRegionIds = gbsaCounts;
    if ASCEND_IS_AIC {
        gbsaIdx = nullptr;
    }

    // Keep numeric TILING_KEY_IS branches visible to the CANN precompiler.
    const ScoreArguments args{query,  weights,           keySummary, actualKvLengths, blockTable, cuSeqLens,
                              output, selectedRegionIds, gbsaIdx,    workspace,       tiling,     &pipe};
#define IRS_RUN_SCORE_SCHEDULE(Key) RunScoreSchedule<Key>(args)
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT)) {
        IRS_RUN_SCORE_SCHEDULE(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT);
        return;
    }
#if defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT8_E4M3FN) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN)
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE)) {
        IRS_RUN_SCORE_SCHEDULE(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE);
        return;
    }
#endif
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT)) {
        IRS_RUN_SCORE_SCHEDULE(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK)) {
        IRS_RUN_SCORE_SCHEDULE(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK);
        return;
    }
#undef IRS_RUN_SCORE_SCHEDULE
}
