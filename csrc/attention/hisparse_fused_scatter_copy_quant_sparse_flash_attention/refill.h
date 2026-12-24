// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Resolve packs the request union into consecutive TopK-sized swap chunks.
// A query may wait for many misses even when its own swap chunk is empty.
class Refill {
    const Arguments& a;
    int chunk = 0, column, pending = 0;
    int stride = copy_sfa_pipeline::Cores * 2;
    int64_t destinations[16];
    bool published = false, visible = false;
    __aicore__ inline int Count(int row) const {
        return Min(copy_sfa_pipeline::TopK, Max(0, a.copyCounts[row]));
    }
    __aicore__ inline void Normalize() {
        while (chunk < a.queries && column >= Count(chunk)) {
            column -= Count(chunk);
            ++chunk;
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
        // With at least eight spare cores, 16 idle AIVs can drain a small
        // batch while the others compute. This limit counts aggregate
        // steady rows, independently of the per-request pre-copy gate.
        constexpr int MinIdleCores = 8;
        constexpr int IdleRows = 1024;
        const bool spare = a.queries <= copy_sfa_pipeline::Cores - MinIdleCores;
        budget = total > (spare ? IdleRows : 2048) ? 2 : 1;
        if (enabled && spare && total <= IdleRows) {
            // Partition assigns one query per core in this range. Keep
            // every AIV in the publication barrier, even with no rows.
            const int active = int(a.queries) * 2;
            if (worker < active) {
                chunk = a.queries;
            } else {
                column -= active;
                stride -= active;
            }
        }
        Normalize();
    }
    __aicore__ inline void Prepare() {
        // Even AIVs without assigned rows must publish once and join the
        // visibility barrier in Finish() before consuming refilled rows.
        if (enabled) PublishIfDone();
        else Finish();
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
            column += stride;
            Normalize();
        }
        asc_unlock(PIPE_MTE2, RefillLock);
        pending = loaded;
        PublishIfDone();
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
        PublishIfDone();
        asc_sync_block_wait(PIPE_S, 15);
        visible = true;
    }
};

}  // namespace copy_sfa_hisparse
