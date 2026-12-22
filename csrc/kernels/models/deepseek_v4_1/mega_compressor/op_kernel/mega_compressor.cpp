/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "arch22/mega_qw.h"
#include "arch22/mega_key.h"
#include "arch22/mega_tiling.h"
#include "arch22/mega_pool.h"
#else
#error "MegaCompressor Ascend C requires arch22"
#endif

extern "C" __global__ __aicore__ void fi_mega_compressor(
    GM_ADDR x, GM_ADDR qr, GM_ADDR wq_b_nz, GM_ADDR wq_b_scale, GM_ADDR w_w, GM_ADDR rope_sin, GM_ADDR rope_cos,
    GM_ADDR wkv, GM_ADDR wgate, GM_ADDR state_cache, GM_ADDR norm_weight, GM_ADDR w_k, GM_ADDR norm_weight_k,
    GM_ADDR cache_index, GM_ADDR index_kv_cache, GM_ADDR index_kv_descale_cache, GM_ADDR long_kv_cache,
    GM_ADDR state_block_table, GM_ADDR cu_seqlens, GM_ADDR seqused, GM_ADDR start_pos, GM_ADDR ape, GM_ADDR q,
    GM_ADDR q_descale, GM_ADDR weights, GM_ADDR state_cache_out, GM_ADDR index_kv_cache_out,
    GM_ADDR index_kv_descale_cache_out, GM_ADDR long_kv_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::MegaTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(optiling::MegaTiling, plan, tiling);
    GM_ADDR user = GetUserWorkspace(workspace);
    GM_ADDR latent = user + plan.latent;
    static_assert(sizeof(QuantGroupMatmulCustomTilingData) <= sizeof(plan.qw));
    static_assert(sizeof(optiling::IndexerPrologueKFullFusionTilingData) <= sizeof(plan.key));

    auto* qt = reinterpret_cast<QuantGroupMatmulCustomTilingData*>(plan.qw);
    const auto& b = plan.cmp.baseParams;
    const uint32_t split = b.usedCoreNum - qt->get_coreNum();
    uint32_t logical = GetBlockIdx();
    if ASCEND_IS_AIV {
        logical /= 2;
    }
    using namespace MegaPool;
    // For a split launch, the low-numbered groups compute Compressor. The
    // other groups run QW. All AIVs rendezvous after DQ / prefix snapshots;
    // both groups then meet at the same mixed barrier after their projections.
    if (logical >= split) {
        RunQW<MT_Prequant>(qr, user + plan.activation, wq_b_nz, wq_b_nz, wq_b_scale, user + plan.scales,
                           user + plan.projection, x, w_w, user + plan.wProjection, rope_sin, rope_cos, q, q_descale,
                           weights, user, qt);
    }
    if (split == 0) {
        SyncAll<false>();
        TPipe pipe;
        PoolKernel pool(&pipe, &plan.cmp);
        pool.Init(x, wkv, wgate, state_cache, norm_weight, ape, state_block_table, cu_seqlens, seqused, start_pos,
                  latent, user);
        pool.Process();
    } else if (logical < split) {
        // One M tile. Preserve the original D tile number for the cyclic
        // hidden-dimension traversal even when one core owns several tiles.
        TPipe pipe;
        PoolTools tools;
        tools.toolParams_.cmpRatio = b.cmpRatio;
        tools.Init(start_pos, seqused, cu_seqlens);
        ConstInfo ci{};
        ci.aiCoreIdx = logical;
        ci.usedCoreNum = split;
        ci.batchSize = b.batchSize;
        ci.batchConsistency = b.batchConsistency;
        ci.headDim = b.headDim;
        ci.hSize = b.hiddenSize;
        ci.cmpRatio = b.cmpRatio;
        ci.stateCacheStrideDim0 = b.stateCacheStrideDim0;
        ci.stateCacheSnapshotSize = plan.cmp.workspaceParams.stateCacheSnapshotSize;
        ci.blockSize = plan.cmp.blockSize;
        ci.mBaseSize = b.tokenSize;
        ci.dbSize = b.tokenSize * b.headDim;
        ci.coreGroupNum = 1;
        ci.dbWorkspaceRatio = 2;
        while (ci.batchSize && !tools.GetSeqLength(ci.batchSize - 1)) {
            --ci.batchSize;
        }
        ci.bIdxOfLastTc = ci.batchSize ? ci.batchSize - 1 : 0;
        bool uniform = ci.batchConsistency != BATCH_CONSISTENCY;
        uint32_t first = tools.GetSeqLength(0);
        Vec1RunInfo v{};
        for (uint32_t i = 0; i < ci.batchSize; ++i) {
            uint32_t len = tools.GetSeqLength(i);
            uniform = uniform && first == len;
            if (len) {
                v.dealTcNum += (len + (tools.GetStartPos(i) % b.cmpRatio) + b.cmpRatio - 1) / b.cmpRatio;
            }
        }
        while (v.bStart < ci.batchSize && !tools.GetSeqLength(v.bStart)) {
            ++v.bStart;
        }
        ci.dBasicBlockNum = uniform && b.usedCoreNum >= 16 ? 16 : 8;
        ci.dBaseSize = b.headDim / ci.dBasicBlockNum;
        GlobalTensor<float> kv, score, snapshot;
        auto* scratch = user + plan.pool;
        kv.SetGlobalBuffer((__gm__ float*)scratch);
        score.SetGlobalBuffer((__gm__ float*)scratch + ci.dbSize);
        snapshot.SetGlobalBuffer((__gm__ float*)(scratch + plan.cmp.workspaceParams.stateCacheSnapshotOffset));
        if ASCEND_IS_AIC {
            RunInfo r{};
            r.dealSeqCnt = b.tokenSize;
            r.bStart = v.bStart;
            PoolCube cube;
            cube.Init(x, wkv, wgate, state_cache, ape, state_block_table, cu_seqlens, seqused, start_pos, latent);
            cube.InitBuffers(&pipe);
            cube.InitGlobalBuffers(kv, score);
            cube.AllocEventID(&pipe);
            for (uint32_t tile = logical; tile < ci.dBasicBlockNum; tile += split) {
                ci.aiCoreIdx = tile;
                ci.dIdx = tile * ci.dBaseSize;
                cube.InitParams(ci, tools);
                cube.ComputeMm1(r);
            }
            cube.FreeEventID(&pipe);
            SyncAll<false>();
        } else {
            PoolVector vec;
            vec.InitParams(ci, plan.cmp.rmsNormParams, tools);
            vec.Init(x, wkv, wgate, state_cache, norm_weight, ape, state_block_table, cu_seqlens, seqused, start_pos,
                     latent);
            vec.InitBuffers(&pipe);
            vec.InitVec1GlobalTensor(kv, score, snapshot);
            vec.ZeroInvalidOutputRows(b.tokenSize);
            bool need = vec.IsPotentialStateCacheConflict();
            vec.SetStateCacheSnapshotEnabled(need);
            if (need && GetSubBlockIdx() && logical < ci.batchSize) {
                vec.SnapshotStateCache();
            }
            SyncAll<true>();
            SyncAll<false>();
            vec.ComputeVec1(v);
        }
    }
    // QW outputs and the unrotated BF16 latent are now fully published.
    SyncAll<false>();
    const auto* keyPlan = reinterpret_cast<optiling::IndexerPrologueKFullFusionTilingData*>(plan.key);
    if (logical >= static_cast<uint32_t>(keyPlan->usedCores)) {
        return;
    }
    KernelIndexerPrologueKFullFusion key;
    key.Init(latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, index_kv_cache_out,
             index_kv_descale_cache_out, long_kv_cache_out, user, *keyPlan);
    key.Process();
}
