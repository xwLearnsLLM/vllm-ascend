// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef INDEXER_REGION_SCORE_BLOCK_SCHEDULER_HPP
#define INDEXER_REGION_SCORE_BLOCK_SCHEDULER_HPP

#include "block/block_schedule.hpp"
#include "block/score_schedule.hpp"

namespace IndexerRegionScorePaged {

#define IRS_SCORE_SCHEDULER_WEIGHTED 0
#include "block_scheduler.inc"
#undef IRS_SCORE_SCHEDULER_WEIGHTED

}  // namespace IndexerRegionScorePaged

#endif
