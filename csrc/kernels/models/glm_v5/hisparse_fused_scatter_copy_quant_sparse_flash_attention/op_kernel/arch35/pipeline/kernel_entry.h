// SPDX-License-Identifier: Apache-2.0
#pragma once

// Ported from ops_copysfa_c8_hisparse at 359aa263. FlashInfer supplies the
// launch parameters through ACLNN tiling instead of a second shared library.
#include "arguments.h"
#include "mapping.h"
#include "refill.h"
#include "cube.h"
#include "vector.h"

namespace copy_sfa_hisparse {
template <int QueryHeads>
__aicore__ inline void RunPipeline(const LaunchParameters& input)
{
    using namespace copy_sfa_pipeline;
    InitializeSoc();
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    // ACLNN passes tensor pointers separately. DCI alone discards dirty stack
    // lines holding spilled arguments. Clean them before invalidating stale metadata.
    asc_dcci_entire_out();
    Arguments a(input);
    SelectActivePrefix(a);
    if (!a.batch) return;  // identical decision on every core; no outstanding events
    int core = block_idx;
    auto range = Partition(a, core);
    if ASCEND_IS_AIC {
        CubePipeline<Arguments, QueryHeads>(a).Run(range);
    }
    if ASCEND_IS_AIV {
        int sub = get_subblockid();
        PrepareRequests(a, core * 2 + sub);
        VectorPipeline<Arguments, Refill, QueryHeads>(a, core, sub).Run(range);
    }
}
}  // namespace copy_sfa_hisparse
