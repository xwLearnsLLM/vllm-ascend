// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "lih_tiling.h"

namespace qlih::demand {
struct QueryRows {
    uint32_t active, last, maxQ;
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
    QueryRows rows{active, 0, 0};
    for (uint32_t b = 0; b < active; ++b) {
        const uint32_t e = end[b], q = e - rows.last, n = len[b];
        if (e <= rows.last || e > t.totalQueryRows || q > 4 || n < q ||
            n > t.sourceCapacity || n > t.slotPitch || info[6 * b + 3] != q || info[6 * b + 4] != n) {
            return {};
        }
        if (q > rows.maxQ) rows.maxQ = q;
        rows.last = e;
    }
    return rows;
}
} // namespace qlih::demand
