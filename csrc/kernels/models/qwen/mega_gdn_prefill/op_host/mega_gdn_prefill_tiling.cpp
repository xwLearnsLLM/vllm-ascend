// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>
#include "register/op_impl_registry.h"
#include <cstdio>
#define OP_LOGE(node, ...) std::fprintf(stderr, __VA_ARGS__)
#include "tiling/platform/platform_ascendc.h"
#include "workspace.h"
#include "../op_kernel/spatial_workspace.h"

namespace optiling {
namespace {
using namespace mega_gdn;
enum InputId : unsigned {
    X,
    QKVZ,
    QKVZ_SCALE,
    BA,
    BA_SCALE,
    CONV_WEIGHT,
    A_LOG,
    DT_BIAS,
    GATED_NORM,
    OUT,
    OUT_SCALE,
    CONV_CACHE,
    SSM_CACHE,
    SLOTS,
    INITIAL,
    OFFSETS
};
constexpr const char* names[] = {
    "x",         "qkvz_weight",   "qkvz_scale",        "ba_weight",       "ba_scale",       "conv_weight",
    "a_log",     "dt_bias",       "gated_norm_weight", "out_proj_weight", "out_proj_scale", "conv_cache",
    "ssm_cache", "state_indices", "has_initial_state", "query_start_loc"};

bool Check(gert::TilingContext* ctx, InputId id, ge::DataType dtype, std::initializer_list<int64_t> dims)
{
    const auto* desc = ctx->GetOptionalInputDesc(id);
    const auto* shape = ctx->GetOptionalInputShape(id);
    if (!desc || !shape || desc->GetDataType() != dtype || desc->GetStorageFormat() != ge::FORMAT_ND ||
        shape->GetStorageShape().GetDimNum() != dims.size()) {
        OP_LOGE(ctx->GetNodeName(), "%s: missing or invalid dtype, format or rank", names[id]);
        return false;
    }
    size_t axis = 0;
    for (const auto expected : dims) {
        const auto value = shape->GetStorageShape().GetDim(axis++);
        if (value <= 0 || (expected >= 0 && value != expected)) {
            OP_LOGE(ctx->GetNodeName(), "%s: invalid extent at axis %zu", names[id], axis - 1);
            return false;
        }
    }
    return true;
}

bool CheckProjection(gert::TilingContext* ctx, InputId weight, InputId scale, int64_t i, int64_t j, uint32_t bit,
                     uint32_t& quantMask)
{
    const auto* desc = ctx->GetOptionalInputDesc(weight);
    if (desc && desc->GetDataType() == ge::DT_INT8) {
        quantMask |= 1u << bit;
        return Check(ctx, weight, ge::DT_INT8, {i, j}) && Check(ctx, scale, ge::DT_BF16, {j});
    }
    return Check(ctx, weight, ge::DT_BF16, {j, i});
}

bool CheckRequests(gert::TilingContext* ctx, int64_t requests, int64_t slots, int64_t tokens)
{
    const auto* si = ctx->GetOptionalInputTensor(SLOTS);
    const auto* qs = ctx->GetOptionalInputTensor(OFFSETS);
    const auto* indices =
        si && gert::TensorPlacementUtils::IsOnHost(si->GetPlacement()) ? si->GetData<int32_t>() : nullptr;
    const auto* starts =
        qs && gert::TensorPlacementUtils::IsOnHost(qs->GetPlacement()) ? qs->GetData<int32_t>() : nullptr;
    if (!indices || !starts) {
        // Device-resident metadata (graph-capture-safe): skip host value inspection.
        return true;
    }
    if (starts[0] != 0 || starts[requests] > tokens) {
        OP_LOGE(ctx->GetNodeName(), "query_start_loc must start at 0 and end at <= S");
        return false;
    }
    std::unordered_set<int64_t> selected;
    for (int64_t n = 0; n < requests; ++n) {
        if (starts[n] > starts[n + 1]) {
            OP_LOGE(ctx->GetNodeName(), "query_start_loc must be non-decreasing at request %ld", n);
            return false;
        }
        if (starts[n] == starts[n + 1]) continue;
        if (indices[n] < 0 || indices[n] >= slots || !selected.insert(indices[n]).second) {
            OP_LOGE(ctx->GetNodeName(), "state_indices must contain distinct valid slots at request %ld", n);
            return false;
        }
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetAttrs() || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    auto* data = ctx->GetTilingData<BlockTiling>();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (!data || !workspace) return ge::GRAPH_FAILED;
    if (!Check(ctx, X, ge::DT_BF16, {-1, -1}) || !Check(ctx, CONV_CACHE, ge::DT_BF16, {-1, -1, -1}) ||
        !Check(ctx, SLOTS, ge::DT_INT32, {-1}))
        return ge::GRAPH_FAILED;

    const auto& x = ctx->GetOptionalInputShape(X)->GetStorageShape();
    const auto& cache = ctx->GetOptionalInputShape(CONV_CACHE)->GetStorageShape();
    const auto s = x.GetDim(0), h = x.GetDim(1), m = cache.GetDim(0), length = cache.GetDim(1);
    const auto n = ctx->GetOptionalInputShape(SLOTS)->GetStorageShape().GetDim(0);
    auto attrs = ctx->GetAttrs();
    auto kPtr = attrs->GetInt(0), vPtr = attrs->GetInt(1);
    auto layout = attrs->GetStr(2);
    auto eps = attrs->GetFloat(3);
    if (!kPtr || !vPtr) {
        OP_LOGE(ctx->GetNodeName(), "num_k_heads and num_v_heads required");
        return ge::GRAPH_FAILED;
    }
    const auto k = *kPtr, v = *vPtr;
    if (!((h == 2048 && k == 16 && v == 32) || (h == 4096 && k == 2 && v == 8) || (h == 5120 && k == 8 && v == 24))) {
        OP_LOGE(ctx->GetNodeName(), "unsupported (hidden_size,num_k_heads,num_v_heads)=(%ld,%ld,%ld)", h, k, v);
        return ge::GRAPH_FAILED;
    }
    if (!layout || (std::strcmp(layout, "flat") && std::strcmp(layout, "interleaved")) || !eps ||
        !std::isfinite(*eps) || *eps <= 0) {
        OP_LOGE(ctx->GetNodeName(), "qkvz_layout must be flat or interleaved and eps must be finite and positive");
        return ge::GRAPH_FAILED;
    }
    if (s > std::numeric_limits<int32_t>::max() || n > s || n > m || length < 3) {
        OP_LOGE(ctx->GetNodeName(), "require INT32-addressable S, N <= min(S,M), conv_cache length >= 3");
        return ge::GRAPH_FAILED;
    }
    {
        const auto* desc = ctx->GetOutputDesc(0);
        const auto* shape = ctx->GetOutputShape(0);
        if (!desc || !shape || desc->GetDataType() != ge::DT_BF16 || desc->GetStorageFormat() != ge::FORMAT_ND ||
            shape->GetStorageShape().GetDimNum() != 2 || shape->GetStorageShape().GetDim(0) != s ||
            shape->GetStorageShape().GetDim(1) != h) {
            OP_LOGE(ctx->GetNodeName(), "attention_out must have BF16 ND shape [S,H]");
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t z = v * kHeadDim, c = (2 * k + v) * kHeadDim;
    const uint64_t minConvStride = static_cast<uint64_t>(length) * static_cast<uint64_t>(c);
    const uint64_t minSsmStride = static_cast<uint64_t>(v) * kHeadDim * kHeadDim;
    auto convStridePtr = attrs->GetInt(4), ssmStridePtr = attrs->GetInt(5);
    const int64_t rawConvStride = convStridePtr ? *convStridePtr : 0;
    const int64_t rawSsmStride = ssmStridePtr ? *ssmStridePtr : 0;
    if (rawConvStride < 0 || rawSsmStride < 0) {
        OP_LOGE(ctx->GetNodeName(), "conv_slot_stride and ssm_slot_stride must be non-negative");
        return ge::GRAPH_FAILED;
    }
    const uint64_t convSlotStride = rawConvStride ? static_cast<uint64_t>(rawConvStride) : minConvStride;
    const uint64_t ssmSlotStride = rawSsmStride ? static_cast<uint64_t>(rawSsmStride) : minSsmStride;
    if (convSlotStride < minConvStride || (m > 1 && convSlotStride % 16 != 0) || ssmSlotStride < minSsmStride ||
        (m > 1 && ssmSlotStride % 8 != 0)) {
        OP_LOGE(ctx->GetNodeName(), "invalid cache slot stride: conv=%lu (min=%lu), ssm=%lu (min=%lu)",
                static_cast<unsigned long>(convSlotStride), static_cast<unsigned long>(minConvStride),
                static_cast<unsigned long>(ssmSlotStride), static_cast<unsigned long>(minSsmStride));
        return ge::GRAPH_FAILED;
    }
    uint32_t mask = 0;
    if (!CheckProjection(ctx, QKVZ, QKVZ_SCALE, h, c + z, 0, mask) ||
        !CheckProjection(ctx, BA, BA_SCALE, h, 2 * v, 1, mask) ||
        !CheckProjection(ctx, OUT, OUT_SCALE, z, h, 2, mask) || !Check(ctx, CONV_WEIGHT, ge::DT_BF16, {4, c}) ||
        !Check(ctx, A_LOG, ge::DT_FLOAT, {v}) || !Check(ctx, DT_BIAS, ge::DT_FLOAT, {v}) ||
        !Check(ctx, GATED_NORM, ge::DT_BF16, {kHeadDim}) || !Check(ctx, CONV_CACHE, ge::DT_BF16, {m, length, c}) ||
        !Check(ctx, SSM_CACHE, ge::DT_FLOAT, {m, v, kHeadDim, kHeadDim}) || !Check(ctx, INITIAL, ge::DT_BOOL, {n}) ||
        !Check(ctx, OFFSETS, ge::DT_INT32, {n + 1}) || !CheckRequests(ctx, n, m, s))
        return ge::GRAPH_FAILED;
    const platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const auto cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    if (!cores || platform.GetCurNpuArch() != NpuArch::DAV_2201) {
        OP_LOGE(ctx->GetNodeName(), "MegaGdnPrefill requires A2/A3 mixed Cube/Vector cores");
        return ge::GRAPH_FAILED;
    }
    uint32_t windowRows = 0;
    if (v == 24 && (mask == 0 || mask == 7) && n == 2 && cores <= 32) {
        windowRows = static_cast<uint32_t>(std::min<int64_t>(s, kWindowRows));
    }
    const bool flat397 = cores >= 4 && v == 8 && k == 2;
    const bool flatBf = flat397;
    if (flat397) {
        windowRows = static_cast<uint32_t>(std::min<int64_t>(s, s <= 16384 ? 8192 : 7168));
    }
    const bool packOutputWeight =
        (cores > spatial_batch::kOwners && v == 24 && mask == 7 && n >= 3 && s >= 8192) || (flat397 && s >= 2048);
    // Paired or per-request scheduling avoids a mostly empty final spatial window
    // per request when several short requests barely spill into a second window.
    // For 35B interleaved, prefer 384 rows when O-projection tiles (24) and
    // QKVZ lockstep row-tile bands (144, 48 per row) divide projection cores
    // evenly; otherwise use 256 rows (16 O-tiles, 96 QKVZ tiles) when exact,
    // keeping rings L2-resident and eliminating tail-wave imbalance.
    const uint32_t projCores35 = cores > spatial_batch::kSingleOwners ? cores - spatial_batch::kSingleOwners : 0U;
    const bool use256For35 =
        v == 32 && k == 16 && projCores35 > 0 &&
        !((24U % projCores35 == 0) && (144U % projCores35 == 0) && (48U % (144U / projCores35) == 0)) &&
        ((16U % projCores35 == 0) && (96U % projCores35 == 0) && (48U % (96U / projCores35) == 0));
    // For 27B, 448 rows (14 chunks) gives 112 ChunkGrams tasks (exact for 14 projection cores);
    // when 112 does not divide projection cores (e.g. 18 on 24-core A3), use 256 rows to cut ring
    // footprint by ~41% (keeping rings L2-resident) and align full M=256/128 GEMM tiles.
    const uint32_t projCores27 = cores > spatial_batch::kOwners ? cores - spatial_batch::kOwners : 0U;
    const bool use256For27 = v == 24 && k == 8 && projCores27 > 0 && (112U % projCores27 != 0);
    const uint32_t defaultCap =
        v == 32 ? (use256For35 ? 256U : spatial_batch::kSingleRows)
                : (use256For27 ? 256U : ((v == 24 && !(mask & 1U) && s >= 3072) ? 384U : spatial_batch::kRows));
    uint32_t spatialRows = defaultCap;
    if (v == 24 && (mask & 1U) && !use256For27 && n >= 3 && s >= 4096) {
        const uint64_t baseLen = static_cast<uint64_t>(((s / n) / 64) * 64);
        const uint64_t tailLen = baseLen > 0 ? static_cast<uint64_t>(s) - static_cast<uint64_t>(n - 1) * baseLen
                                             : static_cast<uint64_t>((s + n - 1) / n);
        uint64_t bestCost = std::numeric_limits<uint64_t>::max();
        for (uint32_t cand : {384U, 416U, 448U, 480U}) {
            const uint64_t totalWin =
                baseLen > 0 ? static_cast<uint64_t>(n - 1) * ((baseLen + cand - 1) / cand) + (tailLen + cand - 1) / cand
                            : static_cast<uint64_t>(n) * ((tailLen + cand - 1) / cand);
            const uint64_t cost = totalWin * (cand + 64U);
            if (cost < bestCost) {
                bestCost = cost;
                spatialRows = cand;
            }
        }
    }
    auto spatialUseful = [&]() {
        if (s < 896 || (n == 1 && s < 1536) || (v == 32 && n == 2 && s < 1536)) return false;
        if (n < 3 || s > 2 * n * defaultCap) return true;
        return 10 * s >= 7 * n * defaultCap;
    };
    const bool spatial35 = cores > spatial_batch::kSingleOwners && v == 32 && k == 16 && spatialUseful();
    const bool spatial27 = cores > spatial_batch::kOwners && v == spatial_batch::kValues && spatialUseful();
    uint32_t tailPadding = 0;
    if (!spatial27 && v == 24 && mask == 7 && n >= 3 && cores <= 32 && s >= 1024) {
        // At most one partial chunk per active request can occur in a window.
        tailPadding = static_cast<uint32_t>(std::min<int64_t>(n, kMaxBatchRequests)) * (kChunkRows - 1);
    }
    auto layoutWorkspace =
        spatial35   ? spatial_batch::Layout<true>(0, spatial_batch::PackResidentWeight(s), spatialRows, mask)
        : spatial27 ? spatial_batch::Layout(0, true, spatialRows, mask)
                    : MakeWorkspace(h, k, v, static_cast<uint32_t>(s), windowRows, tailPadding, packOutputWeight, false,
                                    flatBf && (n > 1 || windowRows > 2048), flatBf);
    *data = {layoutWorkspace,
             static_cast<uint64_t>(m),
             static_cast<uint64_t>(length),
             convSlotStride,
             ssmSlotStride,
             static_cast<uint32_t>(s),
             static_cast<uint32_t>(n),
             static_cast<uint32_t>(h),
             static_cast<uint32_t>(k),
             static_cast<uint32_t>(v),
             cores,
             static_cast<uint32_t>(std::strcmp(layout, "flat") != 0),
             mask,
             *eps,
             (spatial35 || spatial27) ? static_cast<uint32_t>((spatial35 ? 2 : 1) + (spatialRows != defaultCap ? 2 : 0))
                                      : 0U};
    *workspace = platform.GetLibApiWorkSpaceSize() + data->workspace.bytes;
    ctx->SetBlockDim(cores);
    uint64_t tilingKey = kTilingGeneric;
    if (flat397) {
        tilingKey = (mask & 4U) ? kTiling397Int8O : kTiling397BfO;
    } else if (spatial35) {
        tilingKey = (mask & 1U) ? kTiling35SpatialInt8Q : kTiling35SpatialBfQ;
    } else if (spatial27) {
        tilingKey = (mask & 1U) ? kTiling27SpatialInt8Q : kTiling27SpatialBfQ;
    } else if (v == 24 && (mask & 7U) == 7U && n > 2 && s >= 1024 && cores <= 32) {
        tilingKey = kTilingRequestBatch;
    }
    ctx->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_OPTILING(MegaGdnPrefill).Tiling(Tile).TilingInputsDataDependency({SLOTS, OFFSETS});
}  // namespace optiling
