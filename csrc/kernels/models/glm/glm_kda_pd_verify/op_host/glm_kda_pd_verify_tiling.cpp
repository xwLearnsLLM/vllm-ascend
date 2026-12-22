// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <utility>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/glm_kda_pd_verify_tiling_data.h"
#include "../op_kernel/arch22/window_layout.h"

namespace {
bool Shape(gert::TilingContext* ctx, size_t index, std::initializer_list<int64_t> dims)
{
    const auto* input = ctx->GetInputShape(index);
    if (!input || input->GetOriginShape().GetDimNum() != dims.size()) return false;
    size_t axis = 0;
    for (auto dim : dims) {
        if (input->GetOriginShape().GetDim(axis++) != dim) return false;
    }
    return true;
}

template <size_t Rank>
bool ExtractStridedCache(gert::TilingContext* ctx, size_t index, const std::array<int64_t, Rank>& dims,
                         uint64_t elemBytes, std::array<uint64_t, Rank>& outStrides)
{
    const auto* strides = ctx->GetInputStride(index);
    if (strides == nullptr) {
        uint64_t acc = 1;
        for (size_t i = Rank; i-- > 0;) {
            outStrides[i] = acc;
            if (dims[i] <= 0 || acc > std::numeric_limits<uint64_t>::max() / uint64_t(dims[i])) return false;
            acc *= uint64_t(dims[i]);
        }
    } else {
        if (strides->GetDimNum() != Rank) return false;
        for (size_t i = 0; i < Rank; ++i) {
            const int64_t s = strides->GetStride(i);
            if (s < 0) return false;
            outStrides[i] = uint64_t(s);
        }
    }
    if (outStrides[Rank - 1] != 1ULL) return false;
    std::array<std::pair<uint64_t, uint64_t>, Rank> axes{};
    size_t count = 0;
    for (size_t i = 0; i < Rank; ++i) {
        if (dims[i] <= 0) return false;
        if (dims[i] <= 1) continue;
        if (outStrides[i] == 0) return false;
        axes[count++] = {outStrides[i], uint64_t(dims[i] - 1)};
    }
    std::sort(axes.begin(), axes.begin() + count);
    const uint64_t maxElems = uint64_t(std::numeric_limits<int64_t>::max()) / elemBytes;
    uint64_t occupied = 1;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t stride = axes[i].first;
        const uint64_t steps = axes[i].second;
        if (stride < occupied) return false;
        if (stride > (maxElems - occupied) / steps) return false;
        occupied += steps * stride;
    }
    return true;
}

ge::graphStatus TilingFiGlmKdaPdVerify(gert::TilingContext* ctx)
{
    constexpr uint32_t heads = 64, width = 128, channels = 3 * heads * width;
    for (size_t i = 0; i < 17; ++i) {
        if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    }
    const auto& qkv = ctx->GetInputShape(0)->GetOriginShape();
    const auto& history = ctx->GetInputShape(5)->GetOriginShape();
    const auto& pages = ctx->GetInputShape(11)->GetOriginShape();
    const auto& records = ctx->GetInputShape(13)->GetOriginShape();
    if (qkv.GetDimNum() != 2 || history.GetDimNum() != 3 || pages.GetDimNum() != 1 || records.GetDimNum() != 4)
        return ge::GRAPH_FAILED;
    const int64_t t = qkv.GetDim(0), p = history.GetDim(0), b = pages.GetDim(0), r = records.GetDim(0);
    if (t <= 0 || t > INT32_MAX / width || p <= 0 || p > INT32_MAX || b <= 0 || b > INT32_MAX / heads || r < b ||
        r > INT32_MAX || !Shape(ctx, 0, {t, channels}) || !Shape(ctx, 1, {t, heads, width}) ||
        !Shape(ctx, 2, {t, heads}) || !Shape(ctx, 3, {t, heads, width}) || !Shape(ctx, 4, {4, channels}) ||
        !Shape(ctx, 5, {p, 8, channels}) || !Shape(ctx, 6, {heads}) || !Shape(ctx, 7, {heads * width}) ||
        !Shape(ctx, 8, {width}) || !Shape(ctx, 9, {p, heads, width, width}) || !Shape(ctx, 10, {b + 1}) ||
        !Shape(ctx, 12, {b}) || !Shape(ctx, 13, {r, heads, 6, width}) || !Shape(ctx, 14, {r, heads, 6, 2 * width}) ||
        !Shape(ctx, 15, {r, heads, 6, width}) || !Shape(ctx, 16, {r, heads, 6, width}))
        return ge::GRAPH_FAILED;

    std::array<uint64_t, 3> histStrides{};
    std::array<uint64_t, 4> stateStrides{}, corrStrides{}, kgStrides{}, decayStrides{}, nkStrides{};
    if (!ExtractStridedCache<3>(ctx, 5, {p, 8, channels}, 2, histStrides) ||
        !ExtractStridedCache<4>(ctx, 9, {p, heads, width, width}, 2, stateStrides) ||
        !ExtractStridedCache<4>(ctx, 13, {r, heads, 6, width}, 4, corrStrides) ||
        !ExtractStridedCache<4>(ctx, 14, {r, heads, 6, 2 * width}, 2, kgStrides) ||
        !ExtractStridedCache<4>(ctx, 15, {r, heads, 6, width}, 2, decayStrides) ||
        !ExtractStridedCache<4>(ctx, 16, {r, heads, 6, width}, 2, nkStrides))
        return ge::GRAPH_FAILED;
    // Nd2NzParams::srcDValue is uint16_t (1..65535) for CATLASS GM->L1 B-tile copy.
    if (stateStrides[2] < width || stateStrides[2] > 65535ULL) return ge::GRAPH_FAILED;

    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetFloat(0) || !attrs->GetFloat(1)) return ge::GRAPH_FAILED;
    const float lower = *attrs->GetFloat(0), eps = *attrs->GetFloat(1);
    if (!(lower >= -5.0f && lower < 0.0f && std::isfinite(eps) && eps > 0.0f)) return ge::GRAPH_FAILED;

    FiGlmKdaPdVerifyTiling d{};
    d.tokens = t;
    d.batch = b;
    d.heads = heads;
    d.slots = p;
    d.lower = lower;
    d.eps = eps;
    d.historyPageStride = histStrides[0];
    d.historyRowStride = histStrides[1];
    d.statePageStride = stateStrides[0];
    d.stateHeadStride = stateStrides[1];
    d.stateVStride = stateStrides[2];
    d.corrStrideR = corrStrides[0];
    d.corrStrideH = corrStrides[1];
    d.corrStrideS = corrStrides[2];
    d.kgStrideR = kgStrides[0];
    d.kgStrideH = kgStrides[1];
    d.kgStrideS = kgStrides[2];
    d.decayStrideR = decayStrides[0];
    d.decayStrideH = decayStrides[1];
    d.decayStrideS = decayStrides[2];
    d.nkStrideR = nkStrides[0];
    d.nkStrideH = nkStrides[1];
    d.nkStrideS = nkStrides[2];

    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t tasks = d.batch * heads, blocks = std::min(tasks, platform.GetCoreNumAic());
    if (!blocks || ctx->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    d.groupTasks = 0;
    d.windowSlots = 2 * blocks * glm_pd::TasksPerStep * glm_pd::WindowPipelineDepth;
    d.localCoeffSlots = glm_pd::TasksPerStep * glm_pd::WindowPipelineDepth;
    d.windowStride = glm_pd::BasisBytes + glm_pd::ProductBytes;
    auto raw = ctx->GetRawTilingData();
    if (!raw || raw->GetCapacity() < sizeof(d)) return ge::GRAPH_FAILED;
    raw->SetDataSize(sizeof(d));
    std::memcpy(raw->GetData(), &d, sizeof(d));
    ctx->SetBlockDim(blocks);
    ctx->SetTilingKey(0);
    ctx->GetWorkspaceSizes(1)[0] = uint64_t(d.windowSlots) * d.windowStride + platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
}  // namespace
