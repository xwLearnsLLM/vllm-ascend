// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef INDEXER_REGION_SCORE_DETAIL_REQUEST_HPP
#define INDEXER_REGION_SCORE_DETAIL_REQUEST_HPP

#include <cstdint>
#include "kernel_operator.h"

namespace IndexerRegionScorePaged {

// actualKvLengths 是包含本批 Query 的有效 KV token 数；减去完整 request 的 Q 数得到零基首位置。
__aicore__ inline int64_t RequestFirstTokenPosition(int32_t actualKvLength, uint32_t requestBegin, uint32_t requestEnd)
{
    return static_cast<int64_t>(actualKvLength) - static_cast<int64_t>(requestEnd - requestBegin);
}

__aicore__ inline uint32_t VisibleCompleteRegions(int64_t position, uint32_t regionSize, uint32_t limit)
{
    if (position <= 0) return 0U;
    const uint64_t regions = static_cast<uint64_t>(position) / regionSize;
    return regions < limit ? static_cast<uint32_t>(regions) : limit;
}

}  // namespace IndexerRegionScorePaged

#endif
