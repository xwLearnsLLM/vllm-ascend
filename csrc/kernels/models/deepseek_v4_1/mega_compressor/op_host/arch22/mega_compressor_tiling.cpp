/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include <cmath>
#include <limits>
#include "../../op_kernel/arch22/mega_tiling.h"
#include "tiling/tiling_api.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "tiling/pad/broadcast_tiling.h"
#include "tiling/reduce/reduce_tiling.h"
#include "fi_host_checks.h"

using namespace ge;
namespace optiling {
namespace {
BEGIN_TILING_DATA_DEF(MegaQWTilingData)
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, groupNum);
TILING_DATA_FIELD_DEF(uint32_t, totalInGroup);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);
TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);
TILING_DATA_FIELD_DEF(uint32_t, parallNum);
TILING_DATA_FIELD_DEF(uint32_t, dqReduceTmpBytes);
TILING_DATA_FIELD_DEF(uint32_t, dqBroadcastTmpBytes);
TILING_DATA_FIELD_DEF(uint32_t, denseLayout);
TILING_DATA_FIELD_DEF(float, wScale);
TILING_DATA_FIELD_DEF_ARR(int32_t, 50, mmTilingData);
TILING_DATA_FIELD_DEF_ARR(int32_t, 50, wTilingData);
END_TILING_DATA_DEF;
BEGIN_TILING_DATA_DEF(IndexerPrologueKFullFusionTilingData)
TILING_DATA_FIELD_DEF(int32_t, totalRows);
TILING_DATA_FIELD_DEF(int32_t, numPage);
TILING_DATA_FIELD_DEF(int32_t, numBlock);
TILING_DATA_FIELD_DEF(int32_t, usedCores);
TILING_DATA_FIELD_DEF(int32_t, baseM);
TILING_DATA_FIELD_DEF(uint64_t, kvCacheBlockStride);
TILING_DATA_FIELD_DEF(uint64_t, kvCacheSlotStride);
TILING_DATA_FIELD_DEF(uint64_t, kvScaleBlockStride);
TILING_DATA_FIELD_DEF(uint64_t, kvScaleSlotStride);
TILING_DATA_FIELD_DEF(uint64_t, longKvBlockStride);
TILING_DATA_FIELD_DEF(uint64_t, longKvSlotStride);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(int32_t, normIsFp32);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTiling);
END_TILING_DATA_DEF;
constexpr uint32_t BEST_BASE_M = 128;
constexpr uint32_t BEST_BASE_N = 256;
constexpr uint32_t BEST_BASE_K = 128;
constexpr uint32_t Q_ELEMS = 4096;
constexpr uint32_t K_ELEMS = 1280;
constexpr uint32_t W_ELEMS = 32;
constexpr uint32_t X_ELEMS = 5120;
constexpr uint64_t TILING_KEY = 0;
constexpr int64_t DQ_ROWS_PER_TILE = 4;

bool GenerateQTiling(MegaQWTilingData& data)
{
    optiling::TCubeTiling tilingData;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return false;
    }
    matmul_tiling::MultiCoreMatmulTiling tilingApi(*platform);
    tilingApi.SetDim(1);
    tilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8,
                       false);
    tilingApi.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::NZ, matmul_tiling::DataType::DT_INT8,
                       false);
    tilingApi.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    tilingApi.SetBias(false);
    tilingApi.SetOrgShape(BEST_BASE_M, data.get_n(), data.get_k());
    tilingApi.SetShape(BEST_BASE_M, data.get_n(), data.get_k());
    tilingApi.SetFixSplit(BEST_BASE_M, BEST_BASE_N, BEST_BASE_K);
    if (tilingApi.GetTiling(tilingData) == -1) {
        return false;
    }
    tilingData.set_dbL0C(1);
    tilingData.set_stepKa(4);
    tilingData.set_stepKb(4);
    tilingData.set_depthA1(8);
    tilingData.set_depthB1(8);
    tilingData.set_stepM(1);
    tilingData.set_stepN(1);
    tilingData.SaveToBuffer(data.get_mmTilingData(), tilingData.GetDataSize());
    return true;
}

bool GenerateWTiling(MegaQWTilingData& data, uint32_t wCoreNum)
{
    optiling::TCubeTiling tilingData;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return false;
    }
    matmul_tiling::MultiCoreMatmulTiling tilingApi(*platform);
    tilingApi.SetDim(wCoreNum);
    tilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                       false);
    tilingApi.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                       true);
    tilingApi.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    tilingApi.SetBias(false);
    tilingApi.SetOrgShape(data.get_totalInGroup(), W_ELEMS, X_ELEMS);
    tilingApi.SetShape(data.get_totalInGroup(), W_ELEMS, X_ELEMS);
    tilingApi.SetBufferSpace(-1, -1, -1);
    if (tilingApi.GetTiling(tilingData) == -1) {
        return false;
    }
    if (tilingData.get_usedCoreNum() <= 0 || tilingData.get_singleCoreM() <= 0 || tilingData.get_singleCoreN() <= 0) {
        return false;
    }
    tilingData.SaveToBuffer(data.get_wTilingData(), tilingData.GetDataSize());
    return true;
}

constexpr int64_t INPUT_DIM = 512;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t ROPE_DIM = 64;
constexpr int32_t BASE_M = 16;
constexpr int32_t BASE_K = 64;
constexpr int32_t SMALL_BASE_M = 4;
constexpr int32_t SMALL_BASE_K = 32;
constexpr uint64_t TILE_BYTES = BASE_M * HEAD_DIM * sizeof(uint16_t);

int32_t SelectBaseM(int64_t tokens, uint64_t aicNum)
{
    // One AIC wave: use the small-M path only when every tile fits on an AIC.
    // Keep the K post-processing wave short at 81..160 tokens on 20 AICs.
    if (tokens > SMALL_BASE_M * aicNum && tokens <= 8 * aicNum) return 8;
    return (tokens + SMALL_BASE_M - 1) / SMALL_BASE_M <= static_cast<int64_t>(aicNum) ? SMALL_BASE_M : BASE_M;
}

ge::graphStatus PlanQW(gert::TilingContext* context, MegaTiling& plan, uint32_t tokens, uint32_t blockDim, float scale)
{
    MegaQWTilingData data;
    data.set_groupNum(1);
    data.set_totalInGroup(tokens);
    data.set_k(K_ELEMS);
    data.set_n(Q_ELEMS);
    data.set_ubCalSize(24 * BEST_BASE_N);
    data.set_ubRestBytes(118784);
    data.set_parallNum(4);
    data.set_wScale(scale / std::sqrt(static_cast<double>(W_ELEMS)));
    const uint32_t taskBlocks =
        ((tokens + BEST_BASE_M - 1) / BEST_BASE_M) * ((Q_ELEMS + BEST_BASE_N - 1) / BEST_BASE_N);
    const uint32_t wCoreNum = std::min(blockDim, taskBlocks);
    data.set_coreNum(blockDim);

    uint32_t rmMax = 0;
    uint32_t rmMin = 0;
    uint32_t bcMax = 0;
    uint32_t bcMin = 0;
    const ge::Shape reduceShape(std::vector<int64_t>{DQ_ROWS_PER_TILE, K_ELEMS});
    AscendC::GetReduceMaxMaxMinTmpSize(reduceShape, ge::DT_FLOAT, AscendC::ReducePattern::AR, true, false, rmMax,
                                       rmMin);
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    OP_CHECK_NULL_WITH_CONTEXT(context, platform);
    const ge::Shape bcastSrc(std::vector<int64_t>{1, 1});
    const ge::Shape bcastDst(std::vector<int64_t>{1, K_ELEMS});
    AscendC::GetBroadCastMaxMinTmpSize(*platform, bcastSrc, bcastDst, sizeof(float), false, bcMax, bcMin);
    const uint32_t dqWorkBytes = 24 * BEST_BASE_N * sizeof(float);
    OP_CHECK_IF(rmMin == 0 || rmMin > dqWorkBytes || rmMin + bcMin > 2 * dqWorkBytes,
                OP_LOGE(context->GetNodeName(), "invalid DQ temporary sizes %u/%u", rmMin, bcMin),
                return ge::GRAPH_FAILED);
    data.set_dqReduceTmpBytes(rmMin);
    data.set_dqBroadcastTmpBytes(bcMin);
    data.set_denseLayout(0);
    OP_CHECK_IF(!GenerateQTiling(data), OP_LOGE(context->GetNodeName(), "failed to generate Q cube tiling"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!GenerateWTiling(data, wCoreNum), OP_LOGE(context->GetNodeName(), "failed to generate W cube tiling"),
                return ge::GRAPH_FAILED);

    if (data.GetDataSize() > sizeof(plan.qw)) return ge::GRAPH_FAILED;
    data.SaveToBuffer(plan.qw, sizeof(plan.qw));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PlanKey(gert::TilingContext* context, MegaTiling& plan, int64_t tokens,
                        platform_ascendc::PlatformAscendC& platform, uint32_t aicNum, const float* eps)
{
    int64_t nb, ns;
    uint64_t keyBlockStride, keySlotStride, scaleBlockStride, scaleSlotStride, longKvBlockStride, longKvSlotStride;
    const auto& cache = context->GetInputShape(14)->GetStorageShape();
    const auto& scale = context->GetInputShape(15)->GetStorageShape();
    const auto& longKv = context->GetInputShape(16)->GetStorageShape();
    const bool cacheValid = (cache.GetDimNum() == 3 && cache.GetDim(2) == HEAD_DIM) ||
                            (cache.GetDimNum() == 4 && cache.GetDim(2) == 1 && cache.GetDim(3) == HEAD_DIM);
    OP_CHECK_IF(!cacheValid, OP_LOGE(context->GetNodeName(), "kv_cache must be [P,B,128] or [P,B,1,128]"),
                return ge::GRAPH_FAILED);
    nb = cache.GetDim(0);
    ns = cache.GetDim(1);
    const bool scaleValid =
        (scale.GetDimNum() == 3 && scale.GetDim(0) == nb && scale.GetDim(1) == ns && scale.GetDim(2) == 1) ||
        (scale.GetDimNum() == 4 && scale.GetDim(0) == nb && scale.GetDim(1) == ns && scale.GetDim(2) == 1 &&
         scale.GetDim(3) == 1);
    OP_CHECK_IF(!scaleValid, OP_LOGE(context->GetNodeName(), "kv_scale_cache must be [P,B,1] or [P,B,1,1]"),
                return ge::GRAPH_FAILED);
    const bool longKvValid = (longKv.GetDimNum() == 3 && longKv.GetDim(0) == nb && longKv.GetDim(1) == ns &&
                              longKv.GetDim(2) == INPUT_DIM) ||
                             (longKv.GetDimNum() == 4 && longKv.GetDim(0) == nb && longKv.GetDim(1) == ns &&
                              longKv.GetDim(2) == 1 && longKv.GetDim(3) == INPUT_DIM);
    OP_CHECK_IF(!longKvValid, OP_LOGE(context->GetNodeName(), "long_kv_cache must be [P,B,512] or [P,B,1,512]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tokens <= 0 || nb < 0 || ns < 0 || tokens > std::numeric_limits<int32_t>::max() ||
                    nb > std::numeric_limits<int32_t>::max() || ns > std::numeric_limits<int32_t>::max(),
                OP_LOGE(context->GetNodeName(), "invalid T/NB/NS for current full-fusion tiling"),
                return ge::GRAPH_FAILED);

    // Never infer a contiguous layout when stride metadata is missing: a lost
    // view flag may still carry non-contiguous cache strides. Both caches must
    // expose real metadata; a non-view/contiguous tensor still has the default
    // strides supplied by the ACL tensor descriptor.
    const auto* keyStrides = context->GetInputStride(14);
    const auto* scaleStrides = context->GetInputStride(15);
    const auto* longKvStrides = context->GetInputStride(16);
    OP_CHECK_IF(keyStrides == nullptr || scaleStrides == nullptr || longKvStrides == nullptr,
                OP_LOGE(context->GetNodeName(), "K cache stride metadata is required"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        keyStrides->GetDimNum() != cache.GetDimNum() || keyStrides->GetStride(cache.GetDimNum() - 1) != 1 ||
            keyStrides->GetStride(0) < 0 || keyStrides->GetStride(1) < 0,
        OP_LOGE(context->GetNodeName(), "kv_cache requires matching nonnegative strides and contiguous last axis"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleStrides->GetDimNum() != scale.GetDimNum() || scaleStrides->GetStride(scale.GetDimNum() - 1) != 1 ||
                    scaleStrides->GetStride(0) < 0 || scaleStrides->GetStride(1) < 0,
                OP_LOGE(context->GetNodeName(),
                        "kv_scale_cache requires matching nonnegative strides and contiguous last axis"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        longKvStrides->GetDimNum() != longKv.GetDimNum() || longKvStrides->GetStride(longKv.GetDimNum() - 1) != 1 ||
            longKvStrides->GetStride(0) < 0 || longKvStrides->GetStride(1) < 0,
        OP_LOGE(context->GetNodeName(), "long_kv_cache requires matching nonnegative strides and contiguous last axis"),
        return ge::GRAPH_FAILED);
    keyBlockStride = static_cast<uint64_t>(keyStrides->GetStride(0));
    keySlotStride = static_cast<uint64_t>(keyStrides->GetStride(1));
    scaleBlockStride = static_cast<uint64_t>(scaleStrides->GetStride(0));
    scaleSlotStride = static_cast<uint64_t>(scaleStrides->GetStride(1));
    longKvBlockStride = static_cast<uint64_t>(longKvStrides->GetStride(0));
    longKvSlotStride = static_cast<uint64_t>(longKvStrides->GetStride(1));
    OP_CHECK_IF((nb > 1 && keyBlockStride == 0) || (ns > 1 && keySlotStride == 0) ||
                    (nb > 1 && scaleBlockStride == 0) || (ns > 1 && scaleSlotStride == 0),
                OP_LOGE(context->GetNodeName(), "cache block and slot strides must be positive"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((nb > 1 && longKvBlockStride == 0) || (ns > 1 && longKvSlotStride == 0),
                OP_LOGE(context->GetNodeName(), "long KV cache block and slot strides must be positive"),
                return ge::GRAPH_FAILED);
    const int32_t baseM = SelectBaseM(tokens, aicNum);
    const int32_t baseK = baseM == SMALL_BASE_M ? SMALL_BASE_K : BASE_K;
    const int32_t totalTiles = static_cast<int32_t>((tokens + baseM - 1) / baseM);
    const int32_t usedCores = std::min(totalTiles, static_cast<int32_t>(aicNum));
    OP_CHECK_IF(usedCores <= 0, OP_LOGE(context->GetNodeName(), "invalid zero core count for full fusion"),
                return ge::GRAPH_FAILED);
    matmul_tiling::MultiCoreMatmulTiling mmTilingApi(platform);
    mmTilingApi.SetDim(1);
    mmTilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                         false);
    mmTilingApi.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                         true);
    mmTilingApi.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
    mmTilingApi.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                            matmul_tiling::DataType::DT_FLOAT);
    mmTilingApi.SetOrgShape(baseM, HEAD_DIM, INPUT_DIM);
    mmTilingApi.SetShape(baseM, HEAD_DIM, INPUT_DIM);
    mmTilingApi.EnableBias(false);
    mmTilingApi.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTM);
    mmTilingApi.SetFixSplit(baseM, HEAD_DIM, baseK);
    mmTilingApi.SetBufferSpace(-1, -1, -1);

    IndexerPrologueKFullFusionTilingData tilingData;
    OP_CHECK_IF(mmTilingApi.GetTiling(tilingData.mmTiling) == -1,
                OP_LOGE(context->GetNodeName(), "Matmul tiling generation failed"), return ge::GRAPH_FAILED);
    tilingData.mmTiling.set_usedCoreNum(usedCores);
    OP_CHECK_IF(tilingData.mmTiling.get_usedCoreNum() != usedCores || tilingData.mmTiling.get_singleCoreM() != baseM ||
                    tilingData.mmTiling.get_singleCoreN() != HEAD_DIM ||
                    tilingData.mmTiling.get_singleCoreK() != INPUT_DIM,
                OP_LOGE(context->GetNodeName(), "unexpected Matmul tiling for full fusion"), return ge::GRAPH_FAILED);

    tilingData.set_totalRows(static_cast<int32_t>(tokens));
    tilingData.set_numPage(static_cast<int32_t>(nb));
    tilingData.set_numBlock(static_cast<int32_t>(ns));
    tilingData.set_usedCores(usedCores);
    tilingData.set_baseM(baseM);
    tilingData.set_kvCacheBlockStride(keyBlockStride);
    tilingData.set_kvCacheSlotStride(keySlotStride);
    tilingData.set_kvScaleBlockStride(scaleBlockStride);
    tilingData.set_kvScaleSlotStride(scaleSlotStride);
    tilingData.set_longKvBlockStride(longKvBlockStride);
    tilingData.set_longKvSlotStride(longKvSlotStride);
    tilingData.set_eps(*eps);
    tilingData.set_normIsFp32(context->GetInputDesc(12)->GetDataType() == ge::DT_FLOAT ? 1 : 0);

    if (tilingData.GetDataSize() > sizeof(plan.key)) return ge::GRAPH_FAILED;
    tilingData.SaveToBuffer(plan.key, sizeof(plan.key));
    return ge::GRAPH_SUCCESS;
}

}  // namespace

ge::graphStatus TilingMegaCompressor(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAic();
    if (!cores || cores > CMP_MAX_AIC_CORE_NUM || platform.GetCoreNumAiv() < cores * 2 ||
        platform.GetCurNpuArch() != NpuArch::DAV_2201)
        return ge::GRAPH_FAILED;
    auto* data = context->GetTilingData<MegaTiling>();
    auto* sizes = context->GetWorkspaceSizes(1);
    auto* attrs = context->GetAttrs();
    if (!data || !sizes || !attrs) return ge::GRAPH_FAILED;
    const auto* ratio = attrs->GetAttrPointer<int>(0);
    const auto* coff = attrs->GetAttrPointer<int>(1);
    const auto* mode = attrs->GetAttrPointer<int>(2);
    const auto* grad = attrs->GetAttrPointer<bool>(3);
    const auto* scale = attrs->GetAttrPointer<float>(4);
    const auto* eps = attrs->GetAttrPointer<float>(5);
    if (!ratio || *ratio != 2 || !coff || *coff != 1 || !mode || *mode != 2 || !grad || *grad || !scale || !eps ||
        !std::isfinite(*scale) || !std::isfinite(*eps) || *eps <= 0)
        return ge::GRAPH_FAILED;

    for (size_t i = 0; i < 19; ++i) {
        if (!context->GetInputShape(i) || !context->GetInputDesc(i)) return ge::GRAPH_FAILED;
    }
    const auto& state = context->GetInputShape(9)->GetStorageShape();
    const auto* stride = context->GetInputStride(9);
    const auto& cu = context->GetInputShape(18)->GetStorageShape();
    const auto& x = context->GetInputShape(0)->GetStorageShape();
    if (x.GetDimNum() != 2 || cu.GetDimNum() != 1 || state.GetDimNum() != 3 || !stride || stride->GetDimNum() != 3 ||
        stride->GetStride(2) != 1 || stride->GetStride(1) != 1024 || state.GetDim(0) <= 0 || state.GetDim(1) < 2 ||
        state.GetDim(1) > 1024 || stride->GetStride(0) < state.GetDim(1) * 1024)
        return ge::GRAPH_FAILED;
    const int64_t T = x.GetDim(0);
    const int64_t B = cu.GetDim(0) - 1;
    const int64_t N = state.GetDim(0);
    const int64_t R = state.GetDim(1);
    if (T < 1 || T > 1048576 || B < 1 || B > 4096) return ge::GRAPH_FAILED;
    const auto matches = [&](size_t i, std::initializer_list<int64_t> dims) {
        const auto* shape = i < 19 ? context->GetInputShape(i) : context->GetOptionalInputShape(i);
        if (!shape) return i >= 19;
        const auto& actual = shape->GetStorageShape();
        if (actual.GetDimNum() != dims.size()) return false;
        size_t j = 0;
        for (auto dim : dims)
            if (actual.GetDim(j++) != dim) return false;
        return true;
    };
    if (!matches(0, {T, 5120}) || !matches(1, {T, 1280}) || !matches(3, {4096}) || !matches(4, {32, 5120}) ||
        !matches(5, {T, 64}) || !matches(6, {T, 64}) || !matches(7, {512, 5120}) || !matches(8, {512, 5120}) ||
        !matches(9, {N, R, 1024}) || !matches(10, {512}) || !matches(11, {128, 512}) || !matches(12, {128}) ||
        !matches(13, {T, 2}) || !matches(17, {B}) || !matches(19, {B}) || !matches(20, {B}) || !matches(21, {2, 512}))
        return ge::GRAPH_FAILED;

    *data = MegaTiling{};
    // Short rows prioritize Compressor. Larger one-wave projections
    // use eight AICs for QW so that all sixteen Q tiles fit in two rounds.
    const uint32_t poolCores = T <= 16 ? 16 : 12;
    const bool parallel = cores >= poolCores + 4 && T <= 128 && B <= 128;
    const uint32_t qwCores = parallel ? cores - poolCores : cores;
    if (PlanQW(context, *data, T, qwCores, *scale) != ge::GRAPH_SUCCESS ||
        PlanKey(context, *data, T, platform, cores, eps) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    auto& c = data->cmp;
    auto& b = c.baseParams;
    b.batchSize = B;
    b.tokenSize = T;
    b.hiddenSize = X_ELEMS;
    b.headDim = INPUT_DIM;
    b.cmpRatio = *ratio;
    b.usedCoreNum = cores;
    b.stateCacheStrideDim0 = stride->GetStride(0);
    b.batchConsistency = context->GetDeterministicLevel();
    c.blockSize = R;
    c.mBaseSize = 256;
    auto& w = c.workspaceParams;
    w.dbWorkspaceRatio = 2;
    w.stateCacheSnapshotOffset = parallel ? 2ULL * b.tokenSize * b.headDim * sizeof(float) : 4ULL * 1024 * 1024 * cores;
    w.stateCacheSnapshotSize = T >= R ? B * 2 * INPUT_DIM * sizeof(float) : 0;
    auto& rms = c.rmsNormParams;
    rms.width = b.headDim;
    rms.epsilon = CMP_RMS_NORM_EPSILON;
    std::vector<int64_t> dims = {1, 1, INPUT_DIM};
    AscendC::TensorShape shape(dims);
    uint32_t maxTmp = 0;
    if (!AscendC::GetRmsNormMaxMinTmpSize(shape, sizeof(float), maxTmp, rms.tmpBufferSize) ||
        rms.tmpBufferSize > CMP_RMS_NORM_TMP_BYTES ||
        !AscendC::GetRmsNormTilingInfo(shape, shape, rms.tmpBufferSize, sizeof(float), rms.tiling))
        return ge::GRAPH_FAILED;

    // Concurrent projections require disjoint scratch. K reuses the QW region after the join.
    uint64_t end = 4ULL * BEST_BASE_N * BEST_BASE_M * sizeof(int32_t) * qwCores;
    auto reserve = [&](uint64_t bytes) {
        const auto start = end;
        end += (bytes + 511) & ~511ULL;
        return start;
    };
    data->activation = reserve(T * K_ELEMS);
    data->scales = reserve(T * sizeof(float));
    data->projection = reserve(T * Q_ELEMS * sizeof(uint16_t));
    data->wProjection = reserve(T * W_ELEMS * sizeof(uint16_t));
    data->pool = qwCores == cores ? 0 : end;
    end = std::max(end, data->pool + w.stateCacheSnapshotOffset + w.stateCacheSnapshotSize);
    data->latent = reserve(T * INPUT_DIM * sizeof(uint16_t));
    sizes[0] = platform.GetLibApiWorkSpaceSize() + end;
    context->SetBlockDim(cores);
    context->SetScheduleMode(1);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
