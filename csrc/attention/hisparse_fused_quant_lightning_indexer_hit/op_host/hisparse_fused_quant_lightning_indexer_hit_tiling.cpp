/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include <algorithm>
#include <initializer_list>
#include <limits>

#include "qlih_shapes.h"
#ifdef VLLM_HISPARSE_QLIH_ARCH22
#include "../op_kernel/arch22/qlih_workspace.h"
#else
#include "../op_kernel/arch35/qlih_constants.h"
#endif
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
namespace {
using namespace qlih;
using namespace qlih::demand;

bool Matches(const gert::Shape &shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t index = 0;
    for (int64_t d : dims) {
        if (shape.GetDim(index++) != d) return false;
    }
    return true;
}

bool ReadShapes(gert::TilingContext *context, LihTilingData &data)
{
#ifdef VLLM_HISPARSE_QLIH_ARCH22
    constexpr ge::DataType quantTypes[] = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_INT8};
#else
    constexpr ge::DataType quantTypes[] = {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN,
                                          ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN};
#endif
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        const auto *desc = context->GetInputDesc(i);
        if (!desc || !context->GetInputShape(i) ||
            desc->GetDataType() != (i < INDEX_TABLE ? quantTypes[i] : (i == SLOTS ? ge::DT_INT16 : ge::DT_INT32)))
            return false;
    }
    const auto shape = [context](size_t i) -> const gert::Shape & {
        return context->GetInputShape(i)->GetStorageShape();
    };
    if (shape(QUERY).GetDimNum() != 3 || shape(KEY).GetDimNum() != 4 ||
        shape(INDEX_TABLE).GetDimNum() != 2 || shape(SLOTS).GetDimNum() != 2 ||
        shape(EMPTY_SLOTS).GetDimNum() != 2) return false;
    const int64_t b = shape(INDEX_TABLE).GetDim(0), columns = shape(INDEX_TABLE).GetDim(1);
    const int64_t t = shape(QUERY).GetDim(0), h = shape(QUERY).GetDim(1), n = shape(KEY).GetDim(0);
    const int64_t depth = shape(EMPTY_SLOTS).GetDim(1), pitch = shape(SLOTS).GetDim(1);
    if (b < 1 || b > INT32_MAX / MAX_ROUTES || t < 1 || t > MAX_ROUTES * b || h < 1 || h > 64 ||
        columns < 1 || columns > MAX_SOURCE_TOKENS / BLOCK_SIZE || pitch < BLOCK_SIZE || pitch > MAX_SOURCE_TOKENS ||
        pitch % BLOCK_SIZE || n < 1 || n > INT32_MAX || depth < BLOCK_SIZE || depth > MAX_HOT_SLOTS || depth % BLOCK_SIZE)
        return false;
    const int64_t s = columns * BLOCK_SIZE;
    if (!Matches(shape(WEIGHTS), {t, h}) || !Matches(shape(QUERY_SCALE), {t, h}) ||
        !Matches(shape(QUERY), {t, h, HEAD_DIM}) || !Matches(shape(KEY_SCALE), {n, BLOCK_SIZE, 1}) ||
        !Matches(shape(KEY), {n, BLOCK_SIZE, 1, HEAD_DIM}) || !Matches(shape(VALID_ROWS), {1}) ||
        !Matches(shape(QUERY_ENDS), {b}) || !Matches(shape(KEY_LENGTHS), {b}) ||
        !Matches(shape(SLOTS), {b, pitch}) || !Matches(shape(EMPTY_SLOTS), {b, depth}) ||
        !Matches(shape(META), {b, META_WIDTH})) return false;
    const auto output = [context](Output i, std::initializer_list<int64_t> dims) {
        const auto *desc = context->GetOutputDesc(i);
        const auto *out = context->GetOutputShape(i);
        return desc && out && desc->GetDataType() == (i == SCORE_KEYS ? ge::DT_UINT16 : ge::DT_INT32) &&
               Matches(out->GetStorageShape(), dims);
    };
    const auto *attrs = context->GetAttrs();
    if (!attrs) return false;
    const auto *routes = attrs->GetAttrPointer<int64_t>(3);
    if (!routes || *routes < SMALL_ROUTES || *routes > MAX_ROUTES || t > b * *routes) return false;
    data.scoreRoutes = static_cast<uint32_t>(*routes);
    if (!output(SCORE_KEYS, {b, *routes, s}) || !output(TOPK_SRC, {t, 1, TOPK}) ||
        !output(TOPK_DST, {t, 1, TOPK}) || !output(TOPK_COUNTS, {t}) ||
        !output(MISS_SRC, {b, PLAN_CAPACITY}) || !output(MISS_DST, {b, PLAN_CAPACITY}) ||
        !output(MISS_COUNTS, {b})) return false;
    data.batchSize = static_cast<uint32_t>(b);
    data.totalQueryRows = static_cast<uint32_t>(t);
    data.sourceCapacity = static_cast<uint32_t>(s);
    // The two native Cube layouts are shared by both devices. Only smaller
    // or uneven TP shards need an aligned, zero-weight suffix.
    data.inputHeads = static_cast<uint32_t>(h);
    data.indexHeads = h <= 32 ? 32U : 64U;
    data.scaleBytes = quantTypes[1] == ge::DT_FLOAT ? 4U : 2U;
    const uint64_t bytes = uint64_t(t) * data.indexHeads * (HEAD_DIM + 2U + data.scaleBytes);
    data.packBytes = data.inputHeads == data.indexHeads ? 0 : ((bytes + 511U) & ~511ULL);
    data.maxBlockNumPerBatch = static_cast<uint32_t>(columns);
    data.queryTileSize = data.indexHeads == 32 ? 4U : 2U;
    data.depth = static_cast<uint32_t>(depth);
    data.slotPitch = static_cast<uint32_t>(pitch);
    return true;
}

bool ReadAttrs(gert::TilingContext *context, LihTilingData &data)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) return false;
    const auto *key = attrs->GetAttrPointer<int64_t>(0);
    const auto *scale = attrs->GetAttrPointer<int64_t>(1);
    const auto *weight = attrs->GetAttrPointer<int64_t>(2);
    constexpr int64_t maxStride = std::numeric_limits<uint32_t>::max();
    if (!key || !scale || !weight ||
        *key < BLOCK_SIZE * HEAD_DIM || *key > maxStride || *scale < BLOCK_SIZE || *scale > maxStride ||
        *weight < data.inputHeads || *weight > maxStride)
        return false;
    data.keyStride = static_cast<uint32_t>(*key);
    data.scaleStride = static_cast<uint32_t>(*scale);
    data.weightStride = static_cast<uint32_t>(*weight);
    return true;
}

ge::graphStatus TileHit(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    auto *data = context->GetTilingData<LihTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!data || !workspace || !ReadShapes(context, *data) || !ReadAttrs(context, *data))
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
#ifdef VLLM_HISPARSE_QLIH_ARCH22
    const uint32_t aic = platform.GetCoreNumAic(), aiv = platform.GetCoreNumAiv();
    if (!aic || !aiv) return ge::GRAPH_FAILED;
    data->usedCoreNum = platform.CalcTschBlockDim(std::min(aiv, 2U * aic), aic, aiv);
    if (!data->usedCoreNum) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize() +
        MtpC8Workspace::LiWorkspaceBytes(data->usedCoreNum, data->indexHeads, data->scoreRoutes);
    context->SetBlockDim(data->usedCoreNum);
#else
    const uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2U);
    if (cores == 0U) return ge::GRAPH_FAILED;
    data->usedCoreNum = cores;
    // A flattened TopK schedule may
    // cross request boundaries, so reserve one slot for each fragment.
    const uint32_t slots = cores <= A5_GLOBAL_MAX_CORES
        ? A5_GLOBAL_SLOT_MULTIPLIER * cores : cores;
    workspace[0] = platform.GetLibApiWorkSpaceSize() +
        static_cast<uint64_t>(slots) * SMALL_ROUTES * TOPK *
        (sizeof(uint16_t) + sizeof(uint32_t)) +
        // Histogram TopK rereads scores. Resident rows use private scratch.
        static_cast<uint64_t>(data->totalQueryRows) * data->sourceCapacity * sizeof(uint16_t);
    context->SetBlockDim(platform.CalcTschBlockDim(cores * 2U, cores, cores * 2U));
    context->SetScheduleMode(1);
    // 256 KiB UB minus 32 KiB SIMT DCache and 8 KiB runtime storage.
    if (context->SetLocalMemorySize(UB_BYTES) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
#endif
    workspace[0] += data->packBytes;
    return ge::GRAPH_SUCCESS;
}

struct HitCompileInfo {};
ge::graphStatus PrepareHit(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
} // namespace

IMPL_OP_OPTILING(HisparseFusedQuantLightningIndexerHit)
    .Tiling(TileHit)
    .TilingParse<HitCompileInfo>(PrepareHit);
} // namespace optiling
