// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_SCORE_SCHEDULE_REGISTRY_HPP
#define FLASHINFER_IRS_SCORE_SCHEDULE_REGISTRY_HPP

#include <cstdint>

#include "arch35/tiling_data_def.h"

namespace IndexerRegionScorePaged {

enum class ScoreScheduleKind { GridOrWeighted, QueryResident, AdaptiveResident, ModelDecode };

// No default: a device entry must register its schedule when a new key is added.
template <uint64_t Key>
struct ScoreScheduleFor;

template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK> {
    static constexpr auto kind = ScoreScheduleKind::GridOrWeighted;
};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT> {
    static constexpr auto kind = ScoreScheduleKind::QueryResident;
};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT> {
    static constexpr auto kind = ScoreScheduleKind::AdaptiveResident;
};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE> {
    static constexpr auto kind = ScoreScheduleKind::ModelDecode;
};

}  // namespace IndexerRegionScorePaged

#endif
