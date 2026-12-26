// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "launch_arguments.h"
#include "mapping.h"
#include "refill.h"
#include "pipeline/cube.h"
#include "pipeline/vector.h"

namespace copy_sfa_hisparse {
template<int QueryHeads>
__aicore__ inline void RunPipeline(const LaunchParameters& input) {
    using namespace copy_sfa_pipeline;
    InitializeSoc();
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    asc_dci();
    Arguments a(input);
    SelectActivePrefix(a);
    if (!a.batch) return; // identical decision on every core; no outstanding events
    int core = block_idx;
    auto range = Partition(a, core);
    if ASCEND_IS_AIC { CubePipeline<Arguments, QueryHeads>(a).Run(range); }
    if ASCEND_IS_AIV {
        int sub = get_subblockid();
        PrepareRequests(a, core * 2 + sub);
        VectorPipeline<Arguments, Refill, QueryHeads>(a, core, sub).Run(range);
    }
}
}  // namespace copy_sfa_hisparse
