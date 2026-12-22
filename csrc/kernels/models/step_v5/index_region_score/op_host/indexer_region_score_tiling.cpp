/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
// The paged tiler is a declaration-only implementation header.  Do not include
// a .cpp here: op-host sources are compiled as separate translation units.
#include "arch35/paged_tiling.h"

namespace optiling {
ge::graphStatus FiIndexerRegionScoreTiling(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* cacheMode = attrs->GetAttrPointer<int64_t>(2);
    const auto* maskMode = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheMode);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskMode);
    OP_CHECK_IF(*cacheMode != 1 || *maskMode != 3, OP_LOGE(context, "IRS requires cache_mode=1 and mask_mode=3"),
                return ge::GRAPH_FAILED);
    return IndexerRegionScorePagedTiling(context);
}
}  // namespace optiling
