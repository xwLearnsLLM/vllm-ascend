/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//
// Ported from nanovllm-DSA-offload @ 4235e004 (branch origin/ops_copysfa_c8_hisparse).
// Source path: csrc/src/hisparse_fused_scatter_copy_quant_sparse_flash_attention/reference/
//   op_kernel/hisparse_fused_scatter_copy_quant_sparse_flash_attention.cpp
// Glue changes for flashinfer-ascend: the unused hbmKvAlias parameter is removed (the alias is the in-place input
//   hbm_kv_bytes); VLLM_HISPARSE_COPY_SFA_A3 is defined from __CCE_AICORE__ == 220 instead of the source build's -D
//   flag.

/*!
 * \file hisparse_fused_scatter_copy_quant_sparse_flash_attention.cpp
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_PREFETCH
#define HISPARSE_QUANT_SFA_PREFETCH 1
#endif
// flashinfer-ascend compiles this one entry for both SoC kernel sets. The source build passed
// -DVLLM_HISPARSE_COPY_SFA_A3=1 only for Ascend910C; select the same arch22 path here.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#define VLLM_HISPARSE_COPY_SFA_A3 1
#endif

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hisparse_template_tiling_key.h"
#include "hisparse_copy.h"

#if (__CCE_AICORE__ == 310)
using HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla =
    HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData;
#include "arch35/pipeline/kernel_entry.h"
#include "arch35/hisparse_kernel_mla.h"
static_assert(copy_sfa_pipeline::Cores == hisparse_detail::PIPELINE_CORES);
#elif (__CCE_AICORE__ == 220)
#include "arch22/hisparse_kernel_mla.h"
#endif

template <uint32_t ROUTE>
__global__ __aicore__ void hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    GM_ADDR query, GM_ADDR hbmKvBytes, GM_ADDR dramKvBytes, GM_ADDR sourceBlockTable, GM_ADDR residentBlockTable,
    GM_ADDR hotBlockTable, GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKey, GM_ADDR isFirstFill,
    GM_ADDR topkSrcIds, GM_ADDR topkDstSlots, GM_ADDR topkMissCounts, GM_ADDR copySrcIds, GM_ADDR copyDstSlots,
    GM_ADDR copyCounts, GM_ADDR queryRope, GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData, capacityTiling, tiling);
#if (__CCE_AICORE__ == 310)
    // Keep the specialized pipeline separate from the generic TPipe/UB allocation.
    if constexpr (ROUTE == hisparse_detail::PIPELINE_32 || ROUTE == hisparse_detail::PIPELINE_64) {
        const auto& td = capacityTiling;
        const auto& base = td.baseParams;
        copy_sfa_hisparse::LaunchParameters a{};
        a.query = reinterpret_cast<__gm__ bfloat16_t*>(query);
        if (td.ropeHeadStride != 0) {
            a.queryRope = reinterpret_cast<__gm__ bfloat16_t*>(queryRope);
            a.queryTokenStride = td.queryTokenStride;
            a.queryHeadStride = td.queryHeadStride;
            a.ropeTokenStride = td.ropeTokenStride;
            a.ropeHeadStride = td.ropeHeadStride;
        }
        a.hbm = hbmKvBytes;
        a.dram = dramKvBytes;
        a.sourceTable = reinterpret_cast<__gm__ int32_t*>(sourceBlockTable);
        a.residentTable = reinterpret_cast<__gm__ int32_t*>(residentBlockTable);
        a.hotTable = reinterpret_cast<__gm__ int32_t*>(hotBlockTable);
        a.queryEnds = reinterpret_cast<__gm__ int32_t*>(actualSeqLengthsQuery);
        a.kvLengths = reinterpret_cast<__gm__ int32_t*>(actualSeqLengthsKey);
        a.firstFill = reinterpret_cast<__gm__ int32_t*>(isFirstFill);
        a.sources = reinterpret_cast<__gm__ int32_t*>(topkSrcIds);
        a.slots = reinterpret_cast<__gm__ int32_t*>(topkDstSlots);
        a.queryMisses = reinterpret_cast<__gm__ int32_t*>(topkMissCounts);
        a.copySources = reinterpret_cast<__gm__ int32_t*>(copySrcIds);
        a.copyDestinations = reinterpret_cast<__gm__ int32_t*>(copyDstSlots);
        a.copyCounts = reinterpret_cast<__gm__ int32_t*>(copyCounts);
        a.output = reinterpret_cast<__gm__ bfloat16_t*>(attentionOut);
        a.physicalRows = reinterpret_cast<__gm__ int32_t*>(AscendC::GetUserWorkspace(workspace));
        a.capacityBatch = base.batchSize;
        a.capacityQueries = base.qSeqSize;
        a.heads = base.nNumOfQInOneGroup;
        a.groupShift = a.heads == 128;
        a.hbmBlocks = td.hbmPhysicalBlocks;
        a.dramBlocks = td.dramPhysicalBlocks;
        a.hbmPageStride = td.hbmPageStride;
        a.dramPageStride = td.dramPageStride;
        a.page = base.blockSize;
        a.pageShift = td.blockShift;
        a.rowPitch = td.hbmPageStride / hisparse_detail::PACKED_KV_ROW_BYTES;
        a.sourceWidth = td.sourceWidth;
        a.sourceStride = td.sourceTableStride;
        a.residentWidth = td.residentWidth;
        a.residentStride = td.residentTableStride;
        a.hotWidth = td.hotWidth;
        a.hotStride = td.hotTableStride;
        a.residentNull = td.residentNullValue;
        a.scale = base.scaleValue;
        copy_sfa_hisparse::RunPipeline<ROUTE == hisparse_detail::PIPELINE_32 ? 32 : 64>(a);
        return;
    }
    constexpr bool SPLIT_HEADS = ROUTE == hisparse_detail::GENERIC_SPLIT;
#endif
    auto tilingData = capacityTiling;
    AscendC::TPipe pipe;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    const auto route = hisparse_detail::GetCopyRoute(copyCounts, isFirstFill, topkMissCounts, actualSeqLengthsQuery,
                                                     actualSeqLengthsKey, tilingData);
    if (route.activeRequests == 0) return;
    // Keep the launch geometry and workspace from capacity tiling. Restrict both
    // the copy pass and the attention schedulers to the current replay's prefix.
    tilingData.baseParams.batchSize = route.activeRequests;
    tilingData.baseParams.qSeqSize = route.activeQueries;
    if (route.copyAll || route.hasFirstFill) {
        hisparse_detail::UnionCopy(pipe, hbmKvBytes, dramKvBytes, hotBlockTable, sourceBlockTable, copySrcIds,
                                   copyDstSlots, copyCounts, isFirstFill, route.copyAll, tilingData);
#if (__CCE_AICORE__ == 220)
        // Release the union-copy UB before allocating the arch22 vector-service buffers.
        pipe.Reset();
#endif
    }
    using QueryType = typename std::conditional<ORIG_DTYPE_QUERY == DT_BF16, bfloat16_t, half>::type;
#if (__CCE_AICORE__ == 310)
    using Cube = typename std::conditional<
        g_coreType == AscendC::AIC,
        BaseApi::QSFAMatmulService<QueryType, fp8_e4m3fn_t, float, QueryType, false, true, QSFA_LAYOUT::TND,
                                   QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>,
        BaseApi::QSFAMatmulServiceDummy<QueryType, fp8_e4m3fn_t, float, QueryType, false, true, QSFA_LAYOUT::TND,
                                        QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>>::type;
    using Vector = typename std::conditional<
        g_coreType == AscendC::AIC,
        BaseApi::QSFAVectorServiceDummy<QueryType, fp8_e4m3fn_t, float, QueryType, false, true, QSFA_LAYOUT::TND,
                                        QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>,
        BaseApi::QSFAVectorService<QueryType, fp8_e4m3fn_t, float, QueryType, false, true, QSFA_LAYOUT::TND,
                                   QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>>::type;
    BaseApi::HisparseFusedScatterCopyQuantSparseFlashAttentionMla<Cube, Vector> op;
    op.Init(query, hbmKvBytes, topkDstSlots, topkSrcIds, hotBlockTable, actualSeqLengthsQuery, actualSeqLengthsKey,
            attentionOut, userWorkspace, &tilingData, &pipe);
    op.InitSourceAwareGather(
        dramKvBytes, sourceBlockTable, residentBlockTable, topkMissCounts, isFirstFill, &tilingData, !route.copyAll,
        userWorkspace + hisparse_detail::AttentionWorkspaceBytes(tilingData.singleCoreParams.usedCoreNum));
    op.Process();
#elif (__CCE_AICORE__ == 220)
    using namespace hisparse_detail;
    const auto params = MakeArch22Tiling(tilingData);
    using Base = QSFAType<QueryType, int8_t, QueryType, false, QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, V_TEMPLATE>;
    KvQuantSparseFlashAttentionVllmMla<QSFAArch22Type<Base, Arch22Tiling, Arch22Gather>> op;
    if ASCEND_IS_AIV {
        op.Gather().Init(tilingData, hbmKvBytes, dramKvBytes, sourceBlockTable, residentBlockTable, hotBlockTable,
                         actualSeqLengthsQuery, isFirstFill, topkDstSlots, topkMissCounts, route.copyAll);
    }
    op.Init(query, hbmKvBytes, hbmKvBytes, topkSrcIds, nullptr, nullptr, hotBlockTable, actualSeqLengthsQuery,
            actualSeqLengthsKey, attentionOut, nullptr, nullptr, userWorkspace, &params, tiling, &pipe);
    op.Process(route.hasSteadyCopy && !route.copyAll);
#endif
}
