/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include <algorithm>
#include <initializer_list>
#include <limits>

#include "../op_kernel/qlih_tiling.h"
#include "qlih_shapes.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#ifdef VLLM_HISPARSE_QLIH_ARCH22
#include "../op_kernel/arch22/qlih_workspace.h"
#endif

namespace optiling {
namespace {
using namespace qlih;

bool Matches(const gert::Shape &shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t index = 0;
    for (int64_t d : dims) {
        if (shape.GetDim(index++) != d) return false;
    }
    return true;
}

bool ReadShapes(gert::TilingContext *context, QlihTilingData &data)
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
            desc->GetDataType() != (i < INDEX_TABLE ? quantTypes[i] : ge::DT_INT32))
            return false;
    }
    const auto shape = [context](size_t i) -> const gert::Shape & {
        return context->GetInputShape(i)->GetStorageShape();
    };
    if (shape(QUERY).GetDimNum() != 3 || shape(KEY).GetDimNum() != 4 ||
        shape(INDEX_TABLE).GetDimNum() != 2 || shape(RESIDENT_TABLE).GetDimNum() != 2 ||
        shape(HOT_TABLE).GetDimNum() != 2 || shape(FORWARD).GetDimNum() != 2 ||
        shape(USED_BITMAP).GetDimNum() != 2) return false;

    const int64_t t = shape(QUERY).GetDim(0);
    const int64_t h = shape(QUERY).GetDim(1);
    const int64_t b = shape(INDEX_TABLE).GetDim(0);
    const int64_t columns = shape(INDEX_TABLE).GetDim(1);
    const int64_t n = shape(KEY).GetDim(0);
    const int64_t p = shape(FORWARD).GetDim(0);
    const int64_t words = shape(USED_BITMAP).GetDim(1);
    const int64_t resident = shape(RESIDENT_TABLE).GetDim(1);
    const int64_t hot = shape(HOT_TABLE).GetDim(1);
    constexpr int64_t maxIndex = std::numeric_limits<int32_t>::max();
    if (b < 1 || b > maxIndex / MAX_ROUTES || t < 1 || t > MAX_ROUTES * b ||
        (h != 32 && h != 64) || columns < 1 || columns > MAX_SOURCE / BLOCK_SIZE ||
        n < 1 || n > maxIndex || p < 1 || p > maxIndex || words < 1 || words > MAX_PLAN / 32 ||
        resident < 1 || resident > maxIndex || hot < 1 || hot > maxIndex)
        return false;

    const int64_t s = columns * BLOCK_SIZE;
#ifdef VLLM_HISPARSE_QLIH_ARCH22
    constexpr bool demand = false;
#else
    // A5 supplies two signed 16-bit entries per ACL int32 word.
    const bool demand = shape(FORWARD).GetDim(1) == s / 2;
    data.demand = demand;
#endif
    if (demand && (p != b || shape(EPOCHS).GetDimNum() != 1 ||
        shape(EPOCHS).GetDim(0) < b || shape(EPOCHS).GetDim(0) > maxIndex)) return false;
    const int64_t poolRows = demand ? shape(EPOCHS).GetDim(0) : p;
    if (!Matches(shape(WEIGHTS), {t, h}) || !Matches(shape(QUERY_SCALE), {t, h}) ||
        !Matches(shape(QUERY), {t, h, HEAD_DIM}) || !Matches(shape(KEY_SCALE), {n, BLOCK_SIZE, 1}) ||
        !Matches(shape(KEY), {n, BLOCK_SIZE, 1, HEAD_DIM}) || !Matches(shape(RESIDENT_TABLE), {b, resident}) ||
        !Matches(shape(HOT_TABLE), {b, hot}) || !Matches(shape(VALID_ROWS), {1}) ||
        !Matches(shape(FORWARD), {p, demand ? s / 2 : s}) || !Matches(shape(ROW_STATE), {p, STATE_WIDTH}) ||
        !Matches(shape(EVICT_SLOTS), {p, demand ? words * 32 : CANDIDATE_COUNT}) || !Matches(shape(EVICT_COUNTS), {p}) ||
        !Matches(shape(USED_BITMAP), {p, words})) return false;
    // Absent reverse maps reuse the [P,4] row state. A real row is at least 32 slots.
    const bool hasReverse = Matches(shape(SLOT_SRC_POOL), {p, words * 32});
    if (!hasReverse && !Matches(shape(SLOT_SRC_POOL), {p, STATE_WIDTH})) return false;
    if (demand && hasReverse) return false;
    data.poolEpochs = poolRows > b && Matches(shape(EPOCHS), {poolRows});
    if (!data.poolEpochs && !Matches(shape(EPOCHS), {b})) return false;
    for (size_t i : {QUERY_ENDS, KEY_LENGTHS, FIRST_FILL, POOL_ROWS}) {
        if (!Matches(shape(i), {b})) return false;
    }

    const auto output = [context](Output i, std::initializer_list<int64_t> dims) {
        const auto *desc = context->GetOutputDesc(i);
        const auto *out = context->GetOutputShape(i);
        return desc && out && desc->GetDataType() == (i == SCORE_KEYS ? ge::DT_UINT16 : ge::DT_INT32) &&
               Matches(out->GetStorageShape(), dims);
    };
    const auto *attrs = context->GetAttrs();
    if (!attrs) return false;
    const auto *routes = attrs->GetAttrPointer<int64_t>(SCORE_ROUTES);
    if (!routes || (demand && *routes != SMALL_ROUTES) || *routes < SMALL_ROUTES || *routes > MAX_ROUTES || t > b * *routes) return false;
    data.scoreRoutes = static_cast<uint32_t>(*routes);
    if (!output(BITMAP_OUT, {p, words}) || !output(SCORE_KEYS, {b, *routes, s}) ||
        !output(SNAPSHOT, {b, SNAPSHOT_WIDTH}) || !output(TOPK_SRC, {t, 1, TOPK}) ||
        !output(TOPK_DST, {t, 1, TOPK}) || !output(TOPK_COUNTS, {t}) ||
        !output(MISS_SRC, {b, MAX_PLAN}) || !output(MISS_DST, {b, MAX_PLAN}) ||
        !output(MISS_COUNTS, {b})) return false;
    data.batchSize = static_cast<uint32_t>(b);
    data.totalQueryRows = static_cast<uint32_t>(t);
    data.poolSize = static_cast<uint32_t>(poolRows);
    data.sourceCapacity = static_cast<uint32_t>(s);
    data.indexHeads = static_cast<uint32_t>(h);
    data.maxBlockNumPerBatch = static_cast<uint32_t>(columns);
    data.queryTileSize = h == 32 ? 4U : 2U;
    data.residentBlocks = static_cast<uint32_t>(resident);
    data.hotBlocks = static_cast<uint32_t>(hot);
    data.bitmapWords = static_cast<uint32_t>(words);
    data.hasReverse = static_cast<uint32_t>(hasReverse);
    return true;
}

bool ReadAttrs(gert::TilingContext *context, QlihTilingData &data)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) return false;
    const auto *block = attrs->GetAttrPointer<int64_t>(KV_BLOCK_SIZE);
    const auto *nullBlock = attrs->GetAttrPointer<int64_t>(NULL_BLOCK);
    const auto *key = attrs->GetAttrPointer<int64_t>(KEY_STRIDE);
    const auto *scale = attrs->GetAttrPointer<int64_t>(SCALE_STRIDE);
    const auto *weight = attrs->GetAttrPointer<int64_t>(WEIGHT_STRIDE);
    constexpr int64_t maxStride = std::numeric_limits<uint32_t>::max();
    if (!block || !nullBlock || !key || !scale || !weight ||
        *block < 1 || *block > 4096 || (*block & (*block - 1)) != 0 ||
        *nullBlock < std::numeric_limits<int32_t>::min() ||
        *nullBlock > std::numeric_limits<int32_t>::max() ||
        *key < BLOCK_SIZE * HEAD_DIM || *key > maxStride || *scale < BLOCK_SIZE || *scale > maxStride ||
        *weight < data.indexHeads || *weight > maxStride)
        return false;
    data.kvBlockSize = static_cast<uint32_t>(*block);
    data.nullBlock = static_cast<int32_t>(*nullBlock);
    data.keyStride = static_cast<uint32_t>(*key);
    data.scaleStride = static_cast<uint32_t>(*scale);
    data.weightStride = static_cast<uint32_t>(*weight);
    return true;
}

#ifdef VLLM_HISPARSE_QLIH_ARCH22
// Route counts follow the per-route hit maps. Scores are caller-owned.
uint64_t Arch22WorkspaceBytes(const QlihTilingData &data)
{
    const uint64_t rows = data.totalQueryRows;
    const uint64_t batch = data.batchSize;
    const uint64_t counts = MtpC8Workspace::RouteCountOffset(data.usedCoreNum, data.indexHeads,
                                                            batch, data.scoreRoutes);
    return counts + MtpC8Workspace::RouteCountBytes(rows) +
        MtpC8Workspace::METADATA_FIELDS * MtpC8Workspace::MetadataStride(batch) * sizeof(int32_t) +
        batch * MtpC8Workspace::OffloadBitmapStride(data.sourceCapacity, data.kvBlockSize) * sizeof(uint32_t);
}
#endif

ge::graphStatus TileHit(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    auto *data = context->GetTilingData<QlihTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!data || !workspace || !ReadShapes(context, *data) || !ReadAttrs(context, *data))
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
#ifdef VLLM_HISPARSE_QLIH_ARCH22
    const uint32_t aic = platform.GetCoreNumAic();
    const uint32_t aiv = platform.GetCoreNumAiv();
    // Some A3 platforms report the shared arch22 family ID.
    // The build and operator registration still target ascend910_93 only.
    const auto soc = platform.GetSocVersion();
    if ((soc != platform_ascendc::SocVersion::ASCEND910_93 &&
         soc != platform_ascendc::SocVersion::ASCEND910B) || !aic || !aiv)
        return ge::GRAPH_FAILED;
    data->usedCoreNum = platform.CalcTschBlockDim(std::min(aiv, 2U * aic), aic, aiv);
    if (!data->usedCoreNum) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + Arch22WorkspaceBytes(*data);
    context->SetBlockDim(data->usedCoreNum);
#else
    const uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2U);
    if (cores == 0U) return ge::GRAPH_FAILED;
    data->usedCoreNum = cores;
    // Only split TopK fragments use private GM. A flattened schedule may
    // cross request boundaries, so reserve one slot for each fragment.
    const uint32_t slots = cores <= A5_GLOBAL_MAX_CORES
        ? A5_GLOBAL_SLOT_MULTIPLIER * cores : cores;
    workspace[0] = platform.GetLibApiWorkSpaceSize() +
        static_cast<uint64_t>(slots) * SMALL_ROUTES * TOPK *
        (sizeof(uint16_t) + sizeof(uint32_t));
    context->SetBlockDim(platform.CalcTschBlockDim(cores * 2U, cores, cores * 2U));
    context->SetScheduleMode(1);
    // 256 KiB UB minus 32 KiB SIMT DCache and 8 KiB runtime storage.
    if (context->SetLocalMemorySize(UB_BYTES) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
#endif
    return ge::GRAPH_SUCCESS;
}

struct HitCompileInfo {};
ge::graphStatus PrepareHit(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
} // namespace

IMPL_OP_OPTILING(HisparseFusedQuantLightningIndexerHit)
    .Tiling(TileHit)
    .TilingParse<HitCompileInfo>(PrepareHit);
} // namespace optiling
