// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "qlih_tiling.h"
#include "qlih_contract.h"

namespace qlih::demand {
struct QueryRows {
    uint32_t active, last, maxQ, offloaded;
};

// A captured graph can contain extra request and query rows. Only the
// prefix published by Prepare owns slots. Never schedule its padded tail.
__aicore__ inline QueryRows ReadRows(const LihTilingData &t, GM_ADDR valid, GM_ADDR ends,
    GM_ADDR lengths, GM_ADDR meta)
{
    const uint32_t active = *reinterpret_cast<__gm__ uint32_t *>(valid);
    if (active > t.batchSize) return {};
    const auto *end = reinterpret_cast<__gm__ uint32_t *>(ends);
    const auto *len = reinterpret_cast<__gm__ uint32_t *>(lengths);
    const auto *info = reinterpret_cast<__gm__ uint32_t *>(meta);
    QueryRows rows{active, 0, 0, 0};
    for (uint32_t b = 0; b < active; ++b) {
        const uint32_t e = end[b], q = e - rows.last, n = len[b];
        const auto row = info + uint64_t(b) * META_WIDTH;
        if (e <= rows.last || e > t.totalQueryRows || q > t.scoreRoutes || n < q ||
            n > t.sourceCapacity || n > t.slotPitch || row[QUERY_COUNT] != q || row[SEQ_LENGTH] != n) {
            return {};
        }
        if (row[OFFLOAD_COUNT]) ++rows.offloaded;
        if (q > rows.maxQ) rows.maxQ = q;
        rows.last = e;
    }
    return rows;
}
} // namespace qlih::demand
