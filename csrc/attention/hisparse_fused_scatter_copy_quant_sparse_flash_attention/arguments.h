// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pipeline/layout.h"
#include "api.h"

namespace copy_sfa_hisparse {
using copy_sfa_pipeline::Min;
using copy_sfa_pipeline::Max;
using copy_sfa_pipeline::QueryRange;

struct Arguments {
    __gm__ bfloat16_t *query, *queryRope, *output;
    __gm__ uint8_t *hbm, *dram;
    __gm__ int32_t *physicalRows, *queryPlan, *copySources, *copyDestinations, *copyCounts;
    int64_t queryTokenStride, ropeTokenStride, pageStride, indexStride;
    int32_t queryHeadStride, ropeHeadStride, queries;
    uint32_t hostRows, deviceRows, span;
    float scale;
};

__aicore__ inline QueryRange Partition(const Arguments& a, int core) {
    int perCore = (a.queries + 31) / 32;
    int begin = Min(core * perCore, a.queries);
    return QueryRange(begin, Min(begin + perCore, a.queries));
}
__aicore__ inline int ValidCount(const Arguments& a, int query) {
    return Min(copy_sfa_pipeline::TopK, Max(0, a.queryPlan[2 * query + 1]));
}
__aicore__ inline int NextQuery(const Arguments& a, int begin, int end) {
    while (begin < end && !ValidCount(a, begin)) ++begin;
    return begin;
}
__aicore__ inline int64_t PhysicalRowOffset(const Arguments& a, int row, int fallback) {
    // Resolve has already included the HMA page stride in attention indices.
    if (row < 0) row = fallback;
    return unsigned(row) < a.span ? int64_t(row) * copy_sfa_pipeline::RowBytes : 0;
}
}  // namespace copy_sfa_hisparse
