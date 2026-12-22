// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Expand the shared Cube stage with page DMA and optional Packed Key staging.
#define IRS_PAGE_DMA_STAGES 1
#include "resident_cube_stages.inc"
#undef IRS_PAGE_DMA_STAGES

#define IRS_PAGE_DMA_STAGES 1
#include "resident_vector_stages.inc"
#undef IRS_PAGE_DMA_STAGES

#if IRS_PACKED_KEY_STAGES
template <uint32_t KeySlots, uint32_t QueryPanelTokens>
#endif
__aicore__ __attribute__((noinline)) inline void RunSharedCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, Tasks::State owner, TPipe *pipe)
{
#if IRS_PACKED_KEY_STAGES
    CubeStages<KeySlots, QueryPanelTokens> stage(t, pipe);
#else
    CubeStages stage(t, pipe);
#endif
    stage.Init(q, k, table, cu);
    Scheduler tasks(owner);
    ProcessResidentBands<true>(t, tasks, stage);
}

#if IRS_PACKED_KEY_STAGES
__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages stage(t, pipe);
    stage.Init(weights, output, table, key);
#else
__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages stage(t, pipe);
    stage.Init(weights, output, table);
#endif
    Scheduler tasks(owner);
    ProcessResidentBands<false>(t, tasks, stage);
}
