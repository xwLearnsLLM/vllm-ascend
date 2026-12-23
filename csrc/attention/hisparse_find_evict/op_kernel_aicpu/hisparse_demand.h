// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>

namespace hisparse::demand {
// One row of scratch per request. The empty-slot list is dead after LIH.
// Reuse it for (score, slot) pairs, with slot as the deterministic tie-break.
struct Batch {
    int rows, pool, pitch, routes, depth, pages, width, target;
    const int32_t *snap;
    const uint16_t *scores;
    const int32_t *src, *dst, *counts, *source, *inverse;
    int32_t *tags;
    uint32_t *scratch;
};

inline bool Commit(const Batch &b, int i)
{
    const auto *s = b.snap + 8LL * i;
    if (!s[0]) return true;
    const int row = s[1], empty = s[2], q = s[3], length = s[4], cap = s[5];
    const int count = b.counts[i];
    if (s[0] != 1 || row < 0 || row >= b.pool || q < 1 || q > b.routes ||
        length < q || length > b.pitch || cap < 0 || cap > b.depth || empty < 0 || empty > cap ||
        count < 0 || count > cap || count > 2048 * q || s[7] < 0 || s[7] > length) return false;
    for (int j = 0; j < b.rows; ++j) {
        if (j != i && b.snap[8LL * j] && b.snap[8LL * j + 1] == row) return false;
    }
    const auto *src = b.src + 32768LL * i;
    const auto *dst = b.dst + 32768LL * i;
    const auto *pages = b.source + int64_t(i) * b.width;
    const auto *inverse = b.inverse + int64_t(i) * b.pages;
    auto *tags = b.tags + int64_t(row) * b.depth;
    for (int j = 0; j < count; ++j) {
        const int t = src[j], slot = dst[j];
        if (t < 0 || t >= length || t / 128 >= b.width || slot < 0 || slot >= cap) return false;
        const int page = pages[t / 128];
        if (page <= 0 || page >= b.pages || inverse[page] != t - t % 128) return false;
        tags[slot] = page * 128 + t % 128;
    }

    // Missing score rows (short queries) never participate in eviction.
    const int remaining = std::max(empty - count, 0);
    const int need = std::min(cap, b.target) - remaining;
    if (s[7] <= cap || need <= 0 || s[6] != (1 << q) - 1) return true;
    const auto *score = b.scores + int64_t(i) * b.routes * b.pitch;
    auto *keys = b.scratch + int64_t(i) * b.depth;
    int n = 0;
    for (int slot = 0; slot < cap; ++slot) {
        const int tag = tags[slot];
        if (tag < 0) continue;
        if (tag / 128 >= b.pages) return false;
        const int base = inverse[tag / 128];
        const int token = base + tag % 128;
        if (base < 0 || token >= length) return false;
        // A token important to any visible query should survive a low score
        // on another route. Do not consume stale scores in the causal tail.
        uint16_t key = score[(q - 1) * b.pitch + token];
        for (int r = 0; r < q - 1; ++r) {
            if (token <= length - q + r) key = std::max(key, score[r * b.pitch + token]);
        }
        keys[n++] = (uint32_t(key) << 16) | uint32_t(slot);
    }
    if (n < need) return false;
    if (need < n) std::nth_element(keys, keys + need, keys + n);
    for (int j = 0; j < need; ++j) tags[keys[j] & 0xffffU] = -1;
    return true;
}
}  // namespace hisparse::demand
