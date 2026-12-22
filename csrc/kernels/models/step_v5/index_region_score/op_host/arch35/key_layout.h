// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef INDEXER_REGION_SCORE_KEY_LAYOUT_H
#define INDEXER_REGION_SCORE_KEY_LAYOUT_H
#include <cstddef>
#include <cstdint>
#include <limits>
namespace IndexerRegionScoreHost {
// Element strides. Singleton dimensions do not constrain their unused stride.
inline bool IsPagedInnerContiguous(int64_t pages, int64_t summaries, int64_t dim, int64_t pageStride,
                                   int64_t regionStride, int64_t dimStride)
{
    if (pages <= 0 || summaries <= 0 || dim <= 0 || dimStride != 1 || (summaries > 1 && regionStride != dim) ||
        summaries > INT64_MAX / dim) {
        return false;
    }
    const int64_t pageElements = summaries * dim;
    return pageStride >= pageElements && (pages == 1 || pageStride <= (INT64_MAX - pageElements) / (pages - 1));
}
// Conservatively restrict zero-copy views to 32-byte aligned page/base
// addresses in this first implementation; materialize other views.
inline bool IsPagedCopyAligned(int64_t pageStride, int64_t offset, int64_t elementBytes)
{
    return elementBytes > 0 && 32 % elementBytes == 0 && offset >= 0 && pageStride % (32 / elementBytes) == 0 &&
           offset % (32 / elementBytes) == 0;
}
inline bool IsPagedSpanValid(int64_t pages, int64_t summaries, int64_t dim, int64_t pageStride, int64_t offset,
                             int64_t elementBytes)
{
    if (pages <= 0 || summaries <= 0 || dim <= 0 || pageStride <= 0 || offset < 0 || elementBytes <= 0 ||
        summaries > INT64_MAX / dim) {
        return false;
    }
    const int64_t maxElements = INT64_MAX / elementBytes;
    const int64_t pageElements = summaries * dim;
    return pageElements <= maxElements && offset <= maxElements - pageElements &&
           pages - 1 <= (maxElements - pageElements - offset) / pageStride;
}

}  // namespace IndexerRegionScoreHost
#endif
