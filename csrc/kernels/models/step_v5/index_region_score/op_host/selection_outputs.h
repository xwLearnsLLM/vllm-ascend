// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include "host_checks.h"
#include "exe_graph/runtime/tiling_context.h"
#include <cstdint>

namespace IndexerRegionScoreHost {
inline int64_t GbsaIndexWidth(int64_t topK)
{
    return (topK + 8) / 8 * 8;
}

inline ge::graphStatus ValidateSelectionConfig(gert::TilingContext* context, int64_t topK, int64_t sortMode,
                                               int64_t regions, int64_t groups, int64_t tokens)
{
    OP_CHECK_IF(topK <= 0 || topK > 4096 || sortMode != 0 || regions > 16777216 ||
                    static_cast<uint64_t>(groups) * static_cast<uint64_t>(tokens) > UINT32_MAX,
                OP_LOGE(context, "invalid TopK/Sort configuration or row/region extent"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus ValidateSelectionOutputs(gert::TilingContext* context, int64_t topK, int64_t groups,
                                                int64_t tokens)
{
    const auto* index = context->GetOutputShape(1);
    const auto* counts = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, index);
    OP_CHECK_NULL_WITH_CONTEXT(context, counts);
    const auto& is = index->GetOriginShape();
    const auto& cs = counts->GetOriginShape();
    OP_CHECK_IF(is.GetDimNum() != 3 || is.GetDim(0) != groups || is.GetDim(1) != tokens ||
                    is.GetDim(2) != GbsaIndexWidth(topK) || cs.GetDimNum() != 2 || cs.GetDim(0) != groups ||
                    cs.GetDim(1) != tokens,
                OP_LOGE(context, "invalid indices or counts output"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
}  // namespace IndexerRegionScoreHost
