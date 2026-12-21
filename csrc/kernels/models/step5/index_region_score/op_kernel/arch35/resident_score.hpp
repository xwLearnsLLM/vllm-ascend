// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_RESIDENT_SCORE_HPP

#include "resident_score_ops.hpp"

#include "block/block_schedule.hpp"
#include "block/score_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace IndexerRegionScorePaged::ResidentScore {

using namespace AscendC;
using namespace ResidentGeometry;
using Sync = RegionScoreSyncPolicy;
using Key = PagedCacheStrategy::Adapter;
using MmadBlock = RegionScoreBlockMmad;
using ReduceBlock = RegionScoreBlockReduceHead;

static_assert(kRowsPerCube == IndexerRegionScore::FP8_RESIDENT_QUERY_TILE_ROWS);
constexpr uint32_t kQueryBand = IndexerRegionScore::FP8_RESIDENT_QUERY_BAND_TILES * kRowsPerCube / kQkElementBytes;
constexpr uint32_t kPlanBandMax = 4U * kQueryBand;
constexpr uint32_t kWeightRows = kPlanBandMax / 2U;
constexpr uint32_t kMacroColumns = kPagedKeyMacro;
constexpr uint32_t kOperandSlots = PAGED_OPERAND_SLOTS;
static_assert((kSlots * (kQueryBand * kHeadCount + kMacroColumns)) * kDimension * kQkElementBytes <= 512U * 1024U);

#define IRS_ADAPTIVE_RESIDENT_WORK 1
#include "resident_score_work.inc"
#undef IRS_ADAPTIVE_RESIDENT_WORK

#define IRS_ADAPTIVE_RESIDENT_STAGES 1
#include "resident_score_stages.inc"
#undef IRS_ADAPTIVE_RESIDENT_STAGES

template <Residency Mode, class KeyAdapter = Key>
__aicore__ __attribute__((noinline)) inline void RunResidentCube(const PagedTilingData& t, GM_ADDR q, GM_ADDR k,
                                                                 GM_ADDR table, GM_ADDR cu, GM_ADDR kv, TPipe* pipe)
{
    CubeStages<Mode, KeyAdapter> stage(t, pipe);
    stage.Init(q, k, table, cu);
    using Policy = TaskPolicy<Mode>;
    SparseIndexer::Common::Block::BlockScheduler<Policy> tasks(Policy::Own(t, cu, kv, GetBlockIdx()));
    ProcessResidentBands<true>(t, tasks, stage);
}

template <Residency Mode>
__aicore__ __attribute__((noinline)) inline void RunResidentVector(const PagedTilingData& t, GM_ADDR weights,
                                                                   GM_ADDR output, GM_ADDR cu, GM_ADDR kv, TPipe* pipe)
{
    VectorStages stage(t, pipe);
    stage.Init(weights, output);
    using Policy = TaskPolicy<Mode>;
    SparseIndexer::Common::Block::BlockScheduler<Policy> tasks(Policy::Own(t, cu, kv, GetBlockIdx() / GetTaskRation()));
    ProcessResidentBands<false>(t, tasks, stage);
}

// Estimate source movement using the actual request boundaries. The short-Query
// family bypasses this scan at the device entry.
__aicore__ inline bool PreferKeyPriority(const PagedTilingData& t, GM_ADDR cuAddress, GM_ADDR kvAddress)
{
    const auto cu = reinterpret_cast<__gm__ const int32_t*>(cuAddress);
    const auto kv = reinterpret_cast<__gm__ const int32_t*>(kvAddress);
    uint64_t baselineBytes = 0U;
    uint64_t candidateBytes = 0U;
    uint64_t candidateMacros = 0U;
    const uint32_t endBatch =
        t.batchTokens == 0U ? t.totalTokens : t.batchBegin + PagedMin(t.batchTokens, t.totalTokens - t.batchBegin);
    for (uint32_t request = 0U; request < t.numRequests; ++request) {
        const int32_t start = cu[request];
        const int32_t stop = cu[request + 1U];
        if (start < 0 || stop <= start || static_cast<uint32_t>(stop) > t.totalTokens) {
            continue;
        }
        const uint32_t begin = PagedMax(static_cast<uint32_t>(start), t.batchBegin);
        const uint32_t end = PagedMin(static_cast<uint32_t>(stop), endBatch);
        if (begin >= end) {
            continue;
        }
        const uint32_t rows = end - begin;
        const int64_t lastPosition = static_cast<int64_t>(kv[request]) - (stop - start) + end - start - 1U;
        const uint32_t visible = ResidentVisible(t, lastPosition);
        const uint32_t macros = (visible + kMacroColumns - 1U) / kMacroColumns;
        uint32_t baselineRows = kQueryBand;
        if (t.numRequests == 1U && end - static_cast<uint32_t>(start) > kQueryBand && t.qShardCount != 0U) {
            const uint32_t rowsPerGroup = (endBatch - t.batchBegin - 1U) / t.qShardCount + 1U;
            baselineRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerGroup, kRowsPerCube));
        }
        const uint32_t baselineBands = (rows + baselineRows - 1U) / baselineRows;
        const uint32_t candidateBands = (rows + 2U * kQueryBand - 1U) / (2U * kQueryBand);
        const uint64_t keyBytes = static_cast<uint64_t>(macros) * kMacroColumns * kDimension;
        const uint64_t queryBytes = static_cast<uint64_t>(rows) * kHeadCount * kDimension;
        baselineBytes += baselineBands * keyBytes + queryBytes * (baselineRows > kQueryBand ? macros : 1U);
        candidateBytes += candidateBands * keyBytes + queryBytes;
        candidateMacros += static_cast<uint64_t>(candidateBands) * macros;
    }
    return candidateMacros >= t.usedCubeCores && candidateBytes < baselineBytes;
}

template <bool ForceQuery, class SelectionStrategy, class KeyAdapter = Key>
__aicore__ __attribute__((always_inline)) inline void RunResidentBatches(const PagedTilingData& tiling, GM_ADDR q,
                                                                         GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
                                                                         GM_ADDR table, GM_ADDR cu, GM_ADDR output,
                                                                         GM_ADDR ids, GM_ADDR gbsaIdx,
                                                                         GM_ADDR workspace, TPipe* pipe)
{
    Residency mode = Residency::Query;
    if constexpr (!ForceQuery) {
        mode = tiling.scoreSchedule == ScoreSchedule::Rotate
                   ? Residency::Rotate
                   : (PreferKeyPriority(tiling, cu, kv) ? Residency::Key : Residency::Query);
    }
    PagedTilingData t = tiling;
    uint32_t begin = 0U;
    do {
        BeginBatch(t, begin, workspace, output);
        if ASCEND_IS_AIC {
            if (mode == Residency::Rotate) {
                RunResidentCube<Residency::Rotate, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            } else if (mode == Residency::Key) {
                RunResidentCube<Residency::Key, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            } else {
                RunResidentCube<Residency::Query, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            }
        } else {
            if (mode == Residency::Key) {
                RunResidentVector<Residency::Key>(t, weights, output, cu, kv, pipe);
            } else {
                RunResidentVector<Residency::Query>(t, weights, output, cu, kv, pipe);
            }
        }
        SelectionStrategy::Run(output, kv, cu, ids, gbsaIdx, t, pipe);
    } while (AdvanceBatch(t, begin, pipe));
}

// Compile the strided Cube batch instantiation separately from the compact and AIV paths.
template <bool ForceQuery, class SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunStridedCubeBatches(const PagedTilingData& tiling, GM_ADDR q,
                                                                GM_ADDR weights, GM_ADDR key, GM_ADDR kv, GM_ADDR table,
                                                                GM_ADDR cu, GM_ADDR output, GM_ADDR ids,
                                                                GM_ADDR gbsaIdx, GM_ADDR workspace, TPipe* pipe)
{
    RunResidentBatches<ForceQuery, SelectionStrategy, StridedPagedCacheStrategy::Adapter>(
        tiling, q, weights, key, kv, table, cu, output, ids, gbsaIdx, workspace, pipe);
}

template <bool ForceQuery = false, class SelectionStrategy = FusedTopKStrategy>
__aicore__ inline void Run(const PagedTilingData& tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
                           GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR gbsaIdx, GM_ADDR workspace,
                           TPipe* pipe)
{
    if ASCEND_IS_AIC {
        if (UseStridedPagedKeyCopy(tiling.cacheStridePage, tiling.cacheStrideRegion, tiling.summariesPerPage,
                                   QkInputDim(tiling), tiling.numPhysicalPages, tiling.seqK)) {
            RunStridedCubeBatches<ForceQuery, SelectionStrategy>(tiling, q, weights, key, kv, table, cu, output, ids,
                                                                 gbsaIdx, workspace, pipe);
            return;
        }
    }
    RunResidentBatches<ForceQuery, SelectionStrategy>(tiling, q, weights, key, kv, table, cu, output, ids, gbsaIdx,
                                                      workspace, pipe);
}
}  // namespace IndexerRegionScorePaged::ResidentScore

#endif
