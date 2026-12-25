// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Resolve packs the request union into consecutive TopK-sized swap chunks.
// A query may wait for many misses even when its own swap chunk is empty.
class Refill {
    const Arguments& a;
    int chunk = -1, column, pending = 0, chunkRows = 0;
    static constexpr int Group = 4;
    int lane = 0;
    int stride = copy_sfa_pipeline::Cores * 2;
    int64_t destinations[16];
    bool published = false, visible = false;
    __aicore__ inline int Count(int row) const {
        return Min(copy_sfa_pipeline::TopK, Max(0, a.copyCounts[row]));
    }
    __aicore__ inline void Normalize() {
        // Cache each chunk length across submissions. Empty MTP chunks
        // consume no lanes, even if a group spans two requests.
        while (column >= chunkRows) {
            column -= chunkRows;
            if (++chunk >= a.queries) break;
            chunkRows = Count(chunk);
        }
    }
    __aicore__ inline void PublishIfDone() {
        if (!published && chunk == a.queries && pending == 0) {
            ffts_cross_core_sync(PIPE_MTE3, 0x1 + (15 << 8));
            published = true;
        }
    }
public:
    int budget = 1;
    bool enabled = false;
    __aicore__ inline Refill(const Arguments& args, int worker)
        : a(args), column(worker) {
        int total = 0;
        bool large = false;
        for (int row = 0; row < a.queries; ++row) {
            int n = Count(row);
            total += n;
            // The first chunk is min(request_union, 2048), so this test also
            // detects a >2048 union without reading request boundaries.
            large = large || n > 1024;
        }
        if (!total) { visible = true; return; }
        enabled = !large;
        // Budget up to four 16-row bursts per idle AIV. This limit applies
        // to the whole batch, independently of the per-request 1024 gate.
        constexpr int MinIdleCores = 8;
        constexpr int RowsPerWorker = 64;
        const int idle = copy_sfa_pipeline::Cores - a.queries;
        const bool spare = idle >= MinIdleCores;
        const int64_t idleRows = int64_t(idle) * 2 * RowsPerWorker;
        budget = total > (spare ? idleRows : 2048) ? 2 : 1;
        if (enabled && spare && total <= idleRows) {
            const int active = a.queries * 2;
            if (worker < active) {
                chunk = a.queries;
                return;
            }
            column -= active;
            stride -= active;
        }
        // Four contiguous rows per worker, striped over the flattened union.
        column *= Group;
        stride = (stride - 1) * Group + 1;
        Normalize();
    }
    __aicore__ inline void Prepare() {
        // Even AIVs without assigned rows must publish once and join the
        // visibility barrier in Finish() before consuming refilled rows.
        if (enabled) PublishIfDone();
        else if (!visible) {
            Finish();
            asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
            asc_dci();
        }
    }
    __aicore__ inline int QueryMisses(int query) const {
        return enabled ? a.queryPlan[2 * query] : 0;
    }
    __aicore__ inline void Submit(int rows) {
        using namespace copy_sfa_pipeline;
        if (visible || published) return;
        int loaded = 0;
        asc_lock(PIPE_MTE2, RefillLock);
        while (loaded < rows && chunk < a.queries) {
            const int64_t p = int64_t(chunk) * TopK + column;
            const int src = a.copySources[p];
            const int dst = a.copyDestinations[p];
            int64_t from = unsigned(src) < a.hostRows ? int64_t(src) * RowBytes : -1;
            int64_t to = unsigned(dst) < a.deviceRows
                ? int64_t(dst >> 7) * a.pageStride + int64_t(dst & 127) * RowBytes : -1;
            destinations[loaded] = from >= 0 && to >= 0 ? to : -1;
            if (destinations[loaded] >= 0)
                cannbotdsl_92::cannbotdsl_copy_gm2ub_align(RefillBuffer() + loaded * RawPitch,
                    a.dram + from, 1, RowBytes, 0, 0, false, uint8_t(0), uint64_t(0), 0);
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
    __aicore__ inline void Complete() {
        using namespace copy_sfa_pipeline;
        if (pending) {
            asc_lock(PIPE_MTE3, RefillLock);
            for (int i = 0; i < pending; ++i)
                if (destinations[i] >= 0)
                    cannbotdsl_92::cannbotdsl_copy_ub2gm_align(a.hbm + destinations[i],
                        RefillBuffer() + i * RawPitch, 1, RowBytes, uint8_t(0), uint64_t(0), 0);
            asc_unlock(PIPE_MTE3, RefillLock);
            pending = 0;
        }
        PublishIfDone();
    }
    __aicore__ inline void Finish() {
        if (visible) return;
        Complete();
        while (chunk < a.queries) { Submit(16); Complete(); }
        asc_sync_block_wait(PIPE_S, 15);
        visible = true;
        enabled = false;
    }
};

}  // namespace copy_sfa_hisparse
