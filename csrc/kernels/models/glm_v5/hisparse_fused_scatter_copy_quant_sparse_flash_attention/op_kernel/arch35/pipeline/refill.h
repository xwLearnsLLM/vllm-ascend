// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Each phase stripes the caller's request-level plan across its participating AIVs.
// Steady misses are already deduplicated by LIM; per-query counts only
// decide when attention must wait for the Hot rows to become visible.
class Refill {
    const Arguments& a;
    int request = -1, column, pending = 0, requestRows = 0;
    int stride = copy_sfa_pipeline::Cores * 2;
    static constexpr int Group = 4;
    int lane = 0;
    int64_t destinations[16];
    bool preCopy, published = false;
    __aicore__ inline void Normalize()
    {
        // Each AIV traverses requests in order. Read each plan length once,
        // not on every source row submitted from the same request.
        while (column >= requestRows) {
            column -= requestRows;
            if (++request >= a.batch) break;
            const bool beforeAttention = a.copyAll || a.firstFill[request];
            requestRows = beforeAttention == preCopy ? a.copyCounts[request] : 0;
        }
    }
    __aicore__ inline void PublishIfDone()
    {
        if (!published && request == a.batch && pending == 0) {
            ffts_cross_core_sync(PIPE_MTE3, 0x1 + (15 << 8));
            published = true;
        }
    }

public:
    int budget = 1;
    bool enabled = false;
    __aicore__ inline Refill(const Arguments& args, int worker, bool pre = false)
        : a(args), column(worker), preCopy(pre)
    {
        const int64_t total = pre ? a.preRows : a.steadyRows;
        enabled = total > 0;
        if (!enabled) return;
        // Assign small steady refills to idle AIVs only when each has
        // at most 64 rows. Larger plans share the load across all AIVs.
        constexpr int MinIdleCores = 8;
        constexpr int RowsPerWorker = 64;
        const int64_t idle = int64_t(copy_sfa_pipeline::Cores) - a.queries;
        const bool spare = idle >= MinIdleCores;
        const int64_t idleRows = idle * 2 * RowsPerWorker;
        budget = total > (spare ? idleRows : 2048) ? 2 : 1;
        if (!pre && spare && total <= idleRows) {
            // Partition assigns one query per core in this range. Keep
            // every AIV in the publication barrier, even with no rows.
            const int active = int(a.queries) * 2;
            if (worker < active) {
                request = a.batch;
                PublishIfDone();
                return;
            }
            column -= active;
            stride -= active;
        }
        // Keep consecutive plan entries together across submits. A group
        // can span requests, so track the lane independently of column.
        column *= Group;
        stride = (stride - 1) * Group + 1;
        Normalize();
        // Empty workers must still publish and join the phase barrier.
        PublishIfDone();
    }
    __aicore__ inline int QueryMisses(int query) const
    {
        return enabled && !a.firstFill[RequestOf(a, query)] ? a.queryMisses[PlanRow(a, query)] : 0;
    }
    __aicore__ inline void Submit(int rows)
    {
        using namespace copy_sfa_pipeline;
        if (published) return;
        int loaded = 0;
        asc_lock(PIPE_MTE2, RefillLock);
        while (loaded < rows && request < a.batch) {
            const int64_t p = int64_t(request) * CopyCapacity + column;
            const int src = a.copySources[p];
            const int dst = a.copyDestinations[p];
            int64_t from = CopyOffset(a, true, request, src);
            int64_t to = CopyOffset(a, false, request, dst);
            destinations[loaded] = from >= 0 && to >= 0 ? to : -1;
            if (destinations[loaded] >= 0)
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(RefillBuffer() + loaded * RawPitch, a.dram + from, 1,
                                                           RowBytes, 0, 0, false, uint8_t(0), uint64_t(0), 0);
            ++loaded;
            if (++lane == Group) {
                column += stride;
                lane = 0;
            } else {
                ++column;
            }
            Normalize();
        }
        asc_unlock(PIPE_MTE2, RefillLock);
        pending = loaded;
    }
    __aicore__ inline void Complete()
    {
        using namespace copy_sfa_pipeline;
        if (pending) {
            asc_lock(PIPE_MTE3, RefillLock);
            for (int i = 0; i < pending; ++i)
                if (destinations[i] >= 0)
                    cannbotdsl_92::cannbotdsl_copy_ub2gm_align(a.hbm + destinations[i], RefillBuffer() + i * RawPitch,
                                                               1, RowBytes, uint8_t(0), uint64_t(0), 0);
            asc_unlock(PIPE_MTE3, RefillLock);
            pending = 0;
        }
        PublishIfDone();
    }
    __aicore__ inline void Finish()
    {
        Complete();
        while (request < a.batch) {
            Submit(16);
            Complete();
        }
        asc_sync_block_wait(PIPE_S, 15);
        enabled = false;
    }
};

__aicore__ inline void PrepareRequests(const Arguments& a, int worker)
{
    // Only first-fill / large plans publish HBM data before attention.
    // A pure steady batch has no intermediate workspace plan to publish.
    if (!a.preRows) return;
    Refill preCopy(a, worker, true);
    preCopy.Finish();
    asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    // The local launch arguments must survive the pre-copy barrier.
    asc_dcci_entire_out();
}
}  // namespace copy_sfa_hisparse
