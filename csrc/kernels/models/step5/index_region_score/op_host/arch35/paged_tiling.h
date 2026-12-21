/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include <cmath>
#include <cstring>
#include "tiling_plan.h"
#include "key_layout.h"
#include <limits>
#include "../host_checks.h"
#include "../selection_outputs.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../include/arch35/tiling_data_def.h"

namespace optiling {
namespace {
constexpr uint32_t kWeightsInput = 1U;
constexpr uint32_t kSeqKAttr = 3U;
constexpr uint32_t kRegionSizeAttr = 4U;
constexpr uint32_t kHeadsMin = 4;
constexpr uint32_t kHeadsMax = 128;
constexpr uint32_t kHeadsAlign = 4;
constexpr uint32_t kMaxSummariesPerPage = 1024;
inline bool SupportedQkDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

inline uint32_t GetPagedWeightDtype(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            return 0U;
        case ge::DT_BF16:
            return 1U;
        case ge::DT_FLOAT16:
            return 2U;
        default:
            return UINT32_MAX;
    }
}

using IndexerRegionScoreHost::kProxyDim;
using IndexerRegionScoreHost::PagedShardPlan;
using IndexerRegionScoreHost::QkShardPlan;
using IndexerRegionScoreHost::SelectPagedRequestShardPlan;

ge::graphStatus ValidatePagedShapes(gert::TilingContext* context, const gert::Shape& q, const gert::Shape& w,
                                    const gert::Shape& cache, const gert::Shape& table,
                                    const gert::Shape& cuSeqLensShape)
{
    const int64_t totalTokens = q.GetDim(0);
    const int64_t groups = q.GetDim(1);
    const int64_t heads = q.GetDim(2);
    const int64_t pageCols = table.GetDim(1);
    OP_CHECK_IF(totalTokens <= 0 || groups <= 0 || (groups != 1 && groups % 4 != 0) || table.GetDim(0) <= 0 ||
                    pageCols <= 0 || heads < kHeadsMin || heads > kHeadsMax || heads % kHeadsAlign != 0 ||
                    (q.GetDim(3) != 128 && q.GetDim(3) != kProxyDim) || w.GetDim(0) != totalTokens ||
                    w.GetDim(1) != groups || w.GetDim(2) != heads || cache.GetDim(0) <= 0 || cache.GetDim(2) != 1 ||
                    cache.GetDim(3) != q.GetDim(3) || cuSeqLensShape.GetDim(0) != table.GetDim(0) + 1,
                OP_LOGE(context,
                        "paged shape contract: Q[T,G,H,D], W[T,G,H], cache[NB,BS,1,D], "
                        "table[N,pageCols], cu_seq_lens[N+1], G=1 or a positive multiple of 4, "
                        "4 <= H <= 128, H divisible by 4"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cache.GetDim(0) > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "key_summary num_blocks exceeds uint32 tiling limit"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePagedLengths(gert::TilingContext* context, const gert::StorageShape* actualKvLengths,
                                     int64_t requestCount)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, actualKvLengths);
    const auto& actual = actualKvLengths->GetOriginShape();
    OP_CHECK_IF(actual.GetDimNum() != 1 || actual.GetDim(0) != requestCount,
                OP_LOGE(context, "actual_kv_lengths must have shape [N]"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePagedRegionExtent(gert::TilingContext* context, int64_t summariesPerCachePage,
                                          int64_t maxRegionLen, int64_t regionSize, int64_t pageCols,
                                          const gert::Shape& out, int64_t groups, int64_t totalTokens, bool topkOnly)
{
    OP_CHECK_IF(summariesPerCachePage <= 0 || maxRegionLen < 0 || regionSize <= 0 ||
                    pageCols > std::numeric_limits<int64_t>::max() / summariesPerCachePage ||
                    maxRegionLen > pageCols * summariesPerCachePage ||
                    (!topkOnly && (out.GetDimNum() != 3 || out.GetDim(0) != groups || out.GetDim(1) != totalTokens ||
                                   out.GetDim(2) < maxRegionLen)),
                OP_LOGE(context,
                        "mask_mode must be 3; key_summary.shape[1] must be positive, "
                        "0 <= max_region_len <= pageCols*key_summary.shape[1], region_size > 0, "
                        "and output [G,T,R_out] with R_out >= max_region_len"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePagedTilingLimits(gert::TilingContext* context, int64_t pageCols, int64_t summariesPerCachePage,
                                          int64_t maxRegionLen, int64_t regionSize, int64_t totalTokens, int64_t groups,
                                          int64_t requestCount)
{
    // cu_seq_lens and actual_kv_lengths are INT32, so both token and logical-K
    // extents must remain representable even though the tiling POD uses uint32.
    OP_CHECK_IF(
        pageCols > std::numeric_limits<uint32_t>::max() / summariesPerCachePage ||
            maxRegionLen > std::numeric_limits<int32_t>::max() || regionSize > std::numeric_limits<int32_t>::max() ||
            totalTokens > std::numeric_limits<int32_t>::max() || groups > std::numeric_limits<uint32_t>::max() ||
            requestCount > std::numeric_limits<uint32_t>::max(),
        OP_LOGE(context, "paged shape exceeds prototype uint32 tiling limits"), return ge::GRAPH_FAILED);
    // Partial first/last pages are clipped by the paged L1 adapter.
    OP_CHECK_IF(summariesPerCachePage > kMaxSummariesPerPage,
                OP_LOGE(context, "key_summary.shape[1] must be in [1, 1024]"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexerRegionScorePagedTiling(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::StorageShape* output = context->GetOutputShape(0);
    const bool topkOnly = output == nullptr;

    // Fixed OpDef IR indices: Q0, W1, Key2, actual3, table4, cu5.
    const gert::StorageShape* indexQ = context->GetInputShape(0);
    const gert::StorageShape* weights = context->GetInputShape(kWeightsInput);
    const gert::StorageShape* keySummary = context->GetInputShape(2);
    const gert::StorageShape* blockTable = context->GetOptionalInputShape(4);
    const gert::StorageShape* cuSeqLens = context->GetOptionalInputShape(5);
    const gert::StorageShape* actualKvLengths = context->GetOptionalInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexQ);
    OP_CHECK_NULL_WITH_CONTEXT(context, weights);
    OP_CHECK_NULL_WITH_CONTEXT(context, keySummary);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockTable);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuSeqLens);
    const auto* weightsDesc = context->GetInputDesc(kWeightsInput);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightsDesc);
    const ge::DataType weightsDtype = weightsDesc->GetDataType();
    const auto* queryDesc = context->GetInputDesc(0);
    const auto* cacheDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, queryDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheDesc);
    OP_CHECK_IF(!SupportedQkDtype(queryDesc->GetDataType()) || queryDesc->GetDataType() != cacheDesc->GetDataType(),
                OP_LOGE(context, "query and paged key dtype must match (FP8, FP16 or BF16)"), return ge::GRAPH_FAILED);
    const uint32_t kKeyTile = queryDesc->GetDataType() == ge::DT_FLOAT8_E4M3FN ? 512U : 256U;
    const uint32_t weightDtype = GetPagedWeightDtype(weightsDtype);
    OP_CHECK_IF(weightDtype == UINT32_MAX, OP_LOGE(context, "weights must be FP16, BF16 or FP32"),
                return ge::GRAPH_FAILED);
    const auto& q = indexQ->GetOriginShape();
    const auto& w = weights->GetOriginShape();
    const auto& cache = keySummary->GetOriginShape();
    const auto& table = blockTable->GetOriginShape();
    const auto& cuSeqLensShape = cuSeqLens->GetOriginShape();
    OP_CHECK_IF(q.GetDimNum() != 4 || w.GetDimNum() != 3 || cache.GetDimNum() != 4 || table.GetDimNum() != 2 ||
                    cuSeqLensShape.GetDimNum() != 1,
                OP_LOGE(context, "paged rank contract failed: Q=%zu W=%zu Key=%zu table=%zu cu=%zu bounded=%d",
                        q.GetDimNum(), w.GetDimNum(), cache.GetDimNum(), table.GetDimNum(), cuSeqLensShape.GetDimNum(),
                        static_cast<int>(topkOnly)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(queryDesc->GetDataType() == ge::DT_FLOAT8_E4M3FN && q.GetDim(3) != 256,
                OP_LOGE(context, "FP8 query supports D=256; 16-bit query supports D=128/256"), return ge::GRAPH_FAILED);
    const int64_t totalTokens = q.GetDim(0);
    const int64_t groups = q.GetDim(1);
    const int64_t heads = q.GetDim(2);
    const int64_t pageCols = table.GetDim(1);
    const int64_t summariesPerCachePage = cache.GetDim(1);
    if (ValidatePagedShapes(context, q, w, cache, table, cuSeqLensShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const float* headScale = attrs->GetAttrPointer<float>(1);
    const int64_t* maxRegionLen = attrs->GetAttrPointer<int64_t>(kSeqKAttr);
    const int64_t* regionSize = attrs->GetAttrPointer<int64_t>(kRegionSizeAttr);
    const int64_t* topK = attrs->GetAttrPointer<int64_t>(5);
    const int64_t* sortMode = attrs->GetAttrPointer<int64_t>(6);
    OP_CHECK_NULL_WITH_CONTEXT(context, headScale);
    OP_CHECK_IF(!std::isfinite(*headScale), OP_LOGE(context, "head_scale must be finite"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxRegionLen);
    OP_CHECK_NULL_WITH_CONTEXT(context, regionSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, topK);
    OP_CHECK_NULL_WITH_CONTEXT(context, sortMode);
    if (IndexerRegionScoreHost::ValidateSelectionConfig(context, *topK, *sortMode, *maxRegionLen, groups,
                                                        totalTokens) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidatePagedLengths(context, actualKvLengths, table.GetDim(0)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape emptyOutput;
    const auto& out = output == nullptr ? emptyOutput : output->GetOriginShape();
    OP_CHECK_IF(out.GetDimNum() == 3 && out.GetDim(2) > UINT32_MAX,
                OP_LOGE(context, "TopK output score stride exceeds uint32"), return ge::GRAPH_FAILED);
    if (IndexerRegionScoreHost::ValidateSelectionOutputs(context, *topK, groups, totalTokens) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidatePagedRegionExtent(context, summariesPerCachePage, *maxRegionLen, *regionSize, pageCols, out, groups,
                                  totalTokens, topkOnly) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidatePagedTilingLimits(context, pageCols, summariesPerCachePage, *maxRegionLen, *regionSize, totalTokens,
                                  groups, table.GetDim(0)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t aicNum = platform.GetCoreNumAic();
    const uint32_t aivNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(aicNum == 0 || aivNum < 2U, OP_LOGE(context, "invalid Ascend platform core counts"),
                return ge::GRAPH_FAILED);

    const uint32_t requestCount = static_cast<uint32_t>(table.GetDim(0));
    const uint32_t keyRangeCount = (static_cast<uint32_t>(*maxRegionLen) + kKeyTile - 1U) / kKeyTile;
    const uint32_t pairCapacity = aicNum < aivNum / 2U ? aicNum : aivNum / 2U;
    const bool native16 = queryDesc->GetDataType() != ge::DT_FLOAT8_E4M3FN;
    const bool balancedRequestGrid = q.GetDim(3) == 128 && native16;
    const PagedShardPlan requestPlan = SelectPagedRequestShardPlan(
        static_cast<uint32_t>(totalTokens), requestCount, keyRangeCount, pairCapacity, static_cast<uint32_t>(groups),
        static_cast<uint32_t>(summariesPerCachePage), static_cast<uint32_t>(heads), kKeyTile, balancedRequestGrid);
    const uint32_t qMicroTile = requestPlan.qMicroTile;
    const uint32_t queryRangeCount = (static_cast<uint32_t>(totalTokens) + qMicroTile - 1U) / qMicroTile;
    QkShardPlan shardPlan = requestPlan.shards;
    if (native16) {
        shardPlan =
            IndexerRegionScoreHost::FillPagedQueryShards(shardPlan, queryRangeCount, keyRangeCount, pairCapacity);
    }
    const uint32_t usedCubeCores = shardPlan.qShards * shardPlan.kShards;
    // One mixed task consists of one AIC and two AIVs.  Partition the packed
    // token axis in dynamic micro units satisfying
    // qMicroTile*groupTile*heads <= 128 so large single-request batches can
    // use every physical AIC reported by the platform.  Each device pair
    // intersects its global Q range with cu_seq_lens at runtime;
    // therefore no compute tile crosses a request boundary.
    context->SetBlockDim(platform.CalcTschBlockDim(usedCubeCores * 2U, aicNum, aivNum));
    context->SetScheduleMode(1);
    // Compile-time cache, mask and TopK selection strategies are encoded in the key.
    uint64_t tilingKey = INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK;
    auto scoreSchedule = IndexerRegionScorePaged::ScoreSchedule::Auto;
    const bool fp8CausalResident = queryDesc->GetDataType() == ge::DT_FLOAT8_E4M3FN;
    const bool fp8CausalQ4 = fp8CausalResident && totalTokens == 4LL * requestCount;
    constexpr uint32_t fp8CausalQ4MaxRequests = 128U;
    const bool residentBatch = requestCount <= IndexerRegionScore::FP8_RESIDENT_MAX_REQUESTS ||
                               (fp8CausalQ4 && requestCount <= fp8CausalQ4MaxRequests);
    const uint32_t residentMacroCols = native16 ? 256U : IndexerRegionScore::FP8_RESIDENT_KEY_MACRO_COLUMNS;
    // New dtype/mask routes require at least two logical K macros to reuse Q.
    // FP8 causal preserves the original short-K and model Decode dispatch.
    const bool residentWork = fp8CausalResident || static_cast<uint64_t>(*maxRegionLen) > residentMacroCols;
    if (residentWork && groups == 1 && heads == 4 && q.GetDim(3) == 256 && weightDtype == 0U &&
        summariesPerCachePage == 16 && requestCount > 0U && residentBatch) {
        constexpr uint32_t queryRows = IndexerRegionScore::FP8_RESIDENT_QUERY_TILE_ROWS;
        const uint32_t macroCols = residentMacroCols;
        const uint32_t bandTiles = IndexerRegionScore::FP8_RESIDENT_QUERY_BAND_TILES / (native16 ? 2U : 1U);
        const uint64_t tokens = static_cast<uint64_t>(totalTokens);
        const uint64_t regions = static_cast<uint64_t>(*maxRegionLen);
        const uint64_t queryTiles = (tokens + queryRows - 1U) / queryRows;
        const uint64_t keyMacros = (regions + macroCols - 1U) / macroCols;
        if (tokens <= static_cast<uint64_t>(requestCount) * queryRows) {
            tilingKey |= IndexerRegionScore::TILING_KEY_QUERY_RESIDENT;
        } else {
            const uint64_t fullQueryWave = static_cast<uint64_t>(usedCubeCores) * bandTiles;
            const bool useFullQueryBands = requestCount == 1U && queryTiles > fullQueryWave / 2U &&
                                           queryTiles <= fullQueryWave && keyMacros >= 2U * bandTiles;
            const bool regularGrid =
                requestCount == 1U &&
                (regions <= IndexerRegionScore::FP8_RESIDENT_KEY_MICRO_COLUMNS ||
                 (keyMacros == 1U && queryTiles <= usedCubeCores) ||
                 (keyMacros <= bandTiles && keyMacros > 1U && queryTiles > fullQueryWave) ||
                 (regions % macroCols == 0U && queryTiles >= fullQueryWave && keyMacros >= queryTiles));
            if (!regularGrid) {
                const bool rotate = requestCount == 1U && keyMacros == 1U;
                tilingKey |= useFullQueryBands ? IndexerRegionScore::TILING_KEY_QUERY_RESIDENT
                                               : IndexerRegionScore::TILING_KEY_ADAPTIVE_RESIDENT;
                if (rotate) {
                    scoreSchedule = IndexerRegionScorePaged::ScoreSchedule::Rotate;
                }
            }
        }
    }
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    const uint64_t libraryBytes = platform.GetLibApiWorkSpaceSize();
    workspace[0] = libraryBytes;

    IndexerRegionScorePaged::PagedTilingData data{};
    data.scoreSchedule = scoreSchedule;
    data.totalTokens = static_cast<uint32_t>(totalTokens);
    data.weightDtype = weightDtype;
    data.groups = static_cast<uint32_t>(groups);
    data.headsPerGroup = static_cast<uint32_t>(heads);
    data.proxyDim = static_cast<uint32_t>(q.GetDim(3));
    data.numRequests = requestCount;
    data.pageCols = static_cast<uint32_t>(pageCols);
    data.summariesPerPage = static_cast<uint32_t>(summariesPerCachePage);
    data.seqK = static_cast<uint32_t>(*maxRegionLen);
    data.qTile = qMicroTile;
    data.kTile = kKeyTile;
    data.pageLoadMode = kKeyTile % data.summariesPerPage == 0U ? IndexerRegionScorePaged::PAGE_LOAD_ALIGNED
                                                               : IndexerRegionScorePaged::PAGE_LOAD_WITH_OFFSET;
    data.usedCubeCores = usedCubeCores;
    data.maskMode = 3U;
    data.headScale = *headScale;
    data.keyPagesPerMacro = kKeyTile % data.summariesPerPage == 0U
                                ? kKeyTile / data.summariesPerPage
                                : (kKeyTile + data.summariesPerPage - 1U) / data.summariesPerPage + 1U;
    data.qShardCount = shardPlan.qShards;
    data.kShardCount = shardPlan.kShards;
    data.numPhysicalPages = static_cast<uint32_t>(cache.GetDim(0));
    data.qStrideHead = data.proxyDim;
    data.qStrideToken = static_cast<uint64_t>(groups) * heads * data.proxyDim;
    data.qStrideGroup = static_cast<uint64_t>(heads) * data.proxyDim;
    data.weightStrideToken = static_cast<uint64_t>(groups) * heads;
    data.weightStrideGroup = static_cast<uint64_t>(heads);
    data.cacheStrideRegion = data.proxyDim;
    data.cacheStridePage = static_cast<uint64_t>(data.summariesPerPage) * data.proxyDim;
    const auto* strides = context->GetRequiredInputStride(2);
    if (strides == nullptr) {
        strides = context->GetInputStride(2);
    }
    if (strides != nullptr || context->InputIsView(2)) {
        OP_CHECK_IF(
            strides == nullptr || strides->GetDimNum() != 4 ||
                !IndexerRegionScoreHost::IsPagedInnerContiguous(cache.GetDim(0), cache.GetDim(1), cache.GetDim(3),
                                                                strides->GetStride(0), strides->GetStride(1),
                                                                strides->GetStride(3)),
            OP_LOGE(context, "paged key view requires contiguous block contents and block stride >= block_size*D"),
            return ge::GRAPH_FAILED);
        int64_t offset = context->GetRequiredInputOffset(2);
        if (offset < 0) {
            offset = context->GetInputOffset(2);
        }
        // Ordinary non-view descriptors may expose strides but no offset.
        if (offset < 0 && !context->InputIsView(2)) {
            offset = 0;
        }
        const int64_t elementBytes = queryDesc->GetDataType() == ge::DT_FLOAT8_E4M3FN ? 1 : 2;
        OP_CHECK_IF(!IndexerRegionScoreHost::IsPagedCopyAligned(strides->GetStride(0), offset, elementBytes) ||
                        !IndexerRegionScoreHost::IsPagedSpanValid(cache.GetDim(0), cache.GetDim(1), cache.GetDim(3),
                                                                  strides->GetStride(0), offset, elementBytes),
                    OP_LOGE(context, "paged key page stride and view offset must be 32-byte aligned"),
                    return ge::GRAPH_FAILED);
        data.cacheStridePage = static_cast<uint64_t>(strides->GetStride(0));
    }
    // T == 4B is a shape filter. The device validates request boundaries in cu_seq_lens.
    if (tilingKey == INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT && fp8CausalQ4 && requestCount <= 32U &&
        *regionSize == 8 && *topK == 512 && pageCols >= 32 && pageCols % 8 == 0 &&
        data.cacheStridePage > static_cast<uint64_t>(summariesPerCachePage) * data.proxyDim) {
        tilingKey = IndexerRegionScore::MakeTilingKey(1U, 3U, IndexerRegionScore::SpecOpt::ModelDecode);
    }
    context->SetTilingKey(tilingKey);
    data.blockTableStrideRequest = data.pageCols;
    data.regionSize = static_cast<uint32_t>(*regionSize);
    if (topkOnly) {
        IndexerRegionScoreHost::BoundedWorkspacePlan bounded;
        OP_CHECK_IF(
            !IndexerRegionScoreHost::PlanBoundedScoreWorkspace(
                IndexerRegionScoreHost::kTopKOnlyWorkspaceBudgetBytes, libraryBytes, data.groups, data.totalTokens,
                data.seqK, static_cast<uint32_t>(*topK), qMicroTile, data.numRequests, usedCubeCores, bounded),
            OP_LOGE(context, "internal workspace budget cannot fit the minimum TopK-only batch"),
            return ge::GRAPH_FAILED);
        data.batchTokens = bounded.batchTokens;
        data.scorePoolOffset = bounded.scorePoolOffset;
        data.reservedStride0 = bounded.scratchOffset;
        data.outputStrideToken = bounded.regionStride;
        data.outputStrideGroup = uint64_t(data.batchTokens) * bounded.regionStride;
        workspace[0] = static_cast<size_t>(bounded.totalBytes);
    } else {
        data.outputStrideToken = static_cast<uint64_t>(out.GetDim(2));
        data.outputStrideGroup = static_cast<uint64_t>(data.totalTokens) * data.outputStrideToken;
    }
    data.selectionConfig = static_cast<uint32_t>(*topK);
    if (!topkOnly) {
        const uint64_t planBytes = IndexerRegionScore::ScorePlanWorkspaceBytes(data.numRequests, usedCubeCores,
                                                                               data.totalTokens, data.batchTokens);
        OP_CHECK_IF(planBytes > SIZE_MAX - workspace[0], OP_LOGE(context, "score plan workspace size overflow"),
                    return ge::GRAPH_FAILED);
        workspace[0] += static_cast<size_t>(planBytes);
    }
    if (tilingKey == INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE && groups == 1 && *topK == 512 &&
        usedCubeCores % 2U == 0U && requestCount > usedCubeCores / 2U && requestCount <= usedCubeCores &&
        usedCubeCores <= 60U && (data.batchTokens == 0U || data.batchTokens >= data.totalTokens) &&
        workspace[0] <= SIZE_MAX - 255U) {
        const uint64_t aligned = (static_cast<uint64_t>(workspace[0]) + 127U) & ~uint64_t(127U);
        if (!topkOnly || aligned + 128U <= IndexerRegionScoreHost::kTopKOnlyWorkspaceBudgetBytes -
                                               IndexerRegionScoreHost::kBoundedExecutorReserve) {
            data.reservedStride0 = aligned - libraryBytes;
            data.selectionConfig |= IndexerRegionScore::kSelectionRequestPlan;
            workspace[0] = static_cast<size_t>(aligned + 128U);
        }
    }
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    OP_CHECK_IF(raw->GetCapacity() < sizeof(data), OP_LOGE(context, "paged tiling buffer too small"),
                return ge::GRAPH_FAILED);
    std::memcpy(raw->GetData(), &data, sizeof(data));
    raw->SetDataSize(sizeof(data));
    return ge::GRAPH_SUCCESS;
}
}  // namespace
}  // namespace optiling
