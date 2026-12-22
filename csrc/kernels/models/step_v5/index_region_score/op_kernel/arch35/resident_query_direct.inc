// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Included in the direct and guarded namespaces with their original policies.
// Shared and Packed DMA stages continue to own their separate slot protocols.

using namespace AscendC;
using namespace ResidentGeometry;
using Sync = RegionScoreSyncPolicy;
using Key = ScalarPagedKeyResidentBringup<false, true>;
using MmadBlock = RegionScoreBlockMmad;
using ReduceBlock = RegionScoreBlockReduceHead;

constexpr uint32_t kQueryBand = 4U * kRowsPerCube;
constexpr uint32_t kPlanBandMax = 4U * kQueryBand;
constexpr uint32_t kWeightRows = kPlanBandMax / 2U;
constexpr uint32_t kMacroColumns = 512U;
#if IRS_QUERY_RESIDENT_GUARDED
constexpr uint32_t kMinFullMacrosPerPair = 9U;
#endif
constexpr uint32_t kDecodeRows = 4U;
constexpr int64_t kDecodeHistory = 131072;
constexpr uint32_t kDecodeRegionSize = 8U;
constexpr uint32_t kDecodeColumns = static_cast<uint32_t>(kDecodeHistory) / kDecodeRegionSize;
static_assert((kSlots * (kQueryBand * kHeadCount + kMacroColumns)) * kDimension <= 512U * 1024U);

#define IRS_ADAPTIVE_RESIDENT_WORK 0
#include "resident_score_work.inc"
#undef IRS_ADAPTIVE_RESIDENT_WORK

#define IRS_ADAPTIVE_RESIDENT_STAGES 0
#include "resident_score_stages.inc"
#undef IRS_ADAPTIVE_RESIDENT_STAGES

// Both direct routes use the same stage lifetime and task traversal. Guarded
// scheduling retains its compile-time band extent and metadata specialization.
template <bool BalancedRows>
__aicore__ inline void RunDirectCube(const PagedTilingData& t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
                                    GM_ADDR cu, Tasks::State& owner, TPipe* pipe)
{
    CubeStages<BalancedRows> stage(t, pipe);
    stage.Init(q, k, table, cu, !BalancedRows && UsePageDmaMessages(t, owner));
    Scheduler tasks(owner);
    ProcessResidentBands<true, IRS_QUERY_RESIDENT_GUARDED>(t, tasks, stage);
}

template <bool BalancedRows>
__aicore__ inline auto RunDirectVector(const PagedTilingData& t, GM_ADDR weights, GM_ADDR output,
                                      GM_ADDR table, Tasks::State& owner, TPipe* pipe)
{
    if constexpr (!BalancedRows) {
        if (GetSubBlockIdx() == 1U && UsePageDmaMessages(t, owner)) {
            ProducePageDmaMessages(t, table, owner, pipe);
            return owner.uniformMacros != 0U;
        }
    }
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output);
    Scheduler tasks(owner);
    ProcessResidentBands<false, IRS_QUERY_RESIDENT_GUARDED>(t, tasks, stage);
    if constexpr (!BalancedRows) {
        return owner.uniformMacros != 0U;
    }
}
