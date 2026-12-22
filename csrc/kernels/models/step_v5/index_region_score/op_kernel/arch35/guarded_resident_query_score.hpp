// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_GUARDED_QUERY_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_GUARDED_QUERY_RESIDENT_SCORE_HPP

#include "resident_score_ops.hpp"

#include "block/block_schedule.hpp"
#include "block/score_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial {

#define IRS_QUERY_RESIDENT_GUARDED 1
#include "resident_query_direct.inc"
#undef IRS_QUERY_RESIDENT_GUARDED

namespace SharedDma {

using Key = ScalarPagedKeyResidentBringup<false, true, false, true>;
__aicore__ inline uint32_t FullMacroEnd(const PagedTilingData& t, const Tasks::Coord& work)
{
    uint32_t end = work.endMacro;
    if (end > work.firstMacro && Extent(t, work.band, end - 1U) < kMacroColumns) {
        --end;
    }
    return end;
}

__aicore__ inline bool UseGeneralPageDmaMessages(const PagedTilingData& t)
{
    return sizeof(QkInputType) == 1U && QkInputDim(t) == kDimension && t.summariesPerPage == 16U && t.pageCols >= 32U &&
           t.blockTableStrideRequest % 8U == 0U &&
           UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion, t.summariesPerPage, QkInputDim(t),
                                  t.numPhysicalPages, t.seqK);
}

#define IRS_SPLIT_KEY_PAGE_DMA 0
#include "resident_page_table_dma.inc"
#undef IRS_SPLIT_KEY_PAGE_DMA

#define IRS_PACKED_KEY_STAGES 0
#include "resident_page_dma_stages.inc"
#undef IRS_PACKED_KEY_STAGES

}  // namespace SharedDma

}  // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial

#include "packed_key_score.hpp"

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial {

__aicore__ inline bool UsePackedKeyDma(const PagedTilingData& t, const Tasks::State& owner)
{
    // The measured crossover needs a sustained stream of complete K512
    // macros. Short streams cannot amortize the extra UB-to-L1 stage.
    return owner.maxBandRows == kDecodeRows && static_cast<uint64_t>(t.numRequests) * kDecodeRows == t.totalTokens &&
           t.usedCubeCores != 0U &&
           owner.fullMacroCount >= static_cast<uint64_t>(kMinFullMacrosPerPair) * t.usedCubeCores &&
           t.cacheStridePage >= 16U * kDimension && t.cacheStridePage - 16U * kDimension <= UINT32_MAX;
}

template <bool BalancedRows = false>
__aicore__ inline bool UseSharedDma(const PagedTilingData& t, const Tasks::State& owner)
{
    if constexpr (!BalancedRows) {
        // Model Decode shares page preparation only when the complete-macro
        // workload can amortize its Vector-side descriptor and staging costs.
        if (!UsePackedKeyDma(t, owner)) {
            return false;
        }
    }
    if ((!BalancedRows && UsePageDmaMessages(t, owner)) || owner.maxBandRows == 0U || owner.maxBandRows > kRowsPerVec ||
        owner.end - owner.first <= 1U) {
        return false;
    }
    if constexpr (BalancedRows) {
        // Use direct metadata handling below one ring plus half a ring per pair.
        // Keep the Q4 decode path and sustained macro streams on their existing route.
        constexpr uint32_t minFullMacrosPerPair = kPageDmaDepth + kPageDmaDepth / 2U;
        if (t.numRequests > 1U && owner.maxBandRows > kDecodeRows &&
            owner.fullMacroCount < static_cast<uint64_t>(minFullMacrosPerPair) * t.usedCubeCores) {
            return false;
        }
    }
    auto scan = owner;
    Tasks::Coord work;
    while (Tasks::Next(scan, work)) {
        if (SharedDma::FullMacroEnd(t, work) - work.firstMacro > 1U) {
            return true;
        }
    }
    return false;
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunResidentCube(const PagedTilingData& t, GM_ADDR q, GM_ADDR k,
                                                                 GM_ADDR table, GM_ADDR cu, GM_ADDR kv, TPipe* pipe)
{
    auto owner = Tasks::Own<!BalancedRows>(t, cu, kv, GetBlockIdx());
    if (UseSharedDma<BalancedRows>(t, owner)) {
        if constexpr (!BalancedRows) {
            // UseSharedDma<false> already requires Packed Key; there is no
            // unbalanced descriptor-only Shared DMA route.
            PackedKeyDma::RunSharedCube<3U, kDecodeRows>(t, q, k, table, cu, owner, pipe);
        } else {
            SharedDma::RunSharedCube(t, q, k, table, cu, owner, pipe);
        }
        return;
    }
    RunDirectCube<BalancedRows>(t, q, k, table, cu, owner, pipe);
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline auto RunResidentVector(const PagedTilingData& t, GM_ADDR weights,
                                                                   GM_ADDR output, GM_ADDR key, GM_ADDR cu, GM_ADDR kv,
                                                                   GM_ADDR table, TPipe* pipe,
                                                                   TopKRequestCosts* topk = nullptr)
{
    auto owner = Tasks::Own<!BalancedRows>(t, cu, kv, GetBlockIdx() / GetTaskRation(), topk);
    if (UseSharedDma<BalancedRows>(t, owner)) {
        if constexpr (!BalancedRows) {
            PackedKeyDma::RunSharedVector(t, weights, output, table, key, owner, pipe);
            return owner.uniformMacros != 0U;
        } else {
            SharedDma::RunSharedVector(t, weights, output, table, owner, pipe);
            return;
        }
    }
    return RunDirectVector<BalancedRows>(t, weights, output, table, owner, pipe);
}

}  // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial

#endif
