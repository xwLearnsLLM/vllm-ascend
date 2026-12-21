// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef IRS_WEIGHTED_BLOCK_SCHEDULER_HPP
#define IRS_WEIGHTED_BLOCK_SCHEDULER_HPP

#include "block/block_schedule.hpp"
#include "device_score_plan.hpp"

namespace IndexerRegionScoreWeighted {

#define IRS_SCORE_SCHEDULER_WEIGHTED 1
#include "../block/block_scheduler.inc"
#undef IRS_SCORE_SCHEDULER_WEIGHTED

}  // namespace IndexerRegionScoreWeighted

#endif
