/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#ifndef FLASHINFER_SPARSE_INDEXER_BLOCK_BLOCK_SCHEDULE_HPP
#define FLASHINFER_SPARSE_INDEXER_BLOCK_BLOCK_SCHEDULE_HPP

#include <cstdint>

#include "catlass/detail/macros.hpp"

namespace SparseIndexer::Common::Block {

/**
 * Generic scheduler over a variant-owned schedule policy. The policy owns the
 * cursor state and the mapping to its own Coord type; the scheduler never
 * guesses a pipeline-specific work item.
 */
template <class SchedulePolicy_>
class BlockScheduler {
public:
    using SchedulePolicy = SchedulePolicy_;
    using State = typename SchedulePolicy::State;
    using Coord = typename SchedulePolicy::Coord;

    CATLASS_DEVICE
    explicit BlockScheduler(State const& state) : state_(state) {}

    template <class... Sources>
    CATLASS_DEVICE bool Next(Coord& coord, Sources&... sources)
    {
        return SchedulePolicy::Next(state_, coord, sources...);
    }

private:
    State state_{};
};

}  // namespace SparseIndexer::Common::Block

#endif  // FLASHINFER_SPARSE_INDEXER_BLOCK_BLOCK_SCHEDULE_HPP
