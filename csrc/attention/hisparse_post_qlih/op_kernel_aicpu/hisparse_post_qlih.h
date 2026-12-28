// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include "../../hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_contract.h"
#include <cstdint>
#include <cstring>

namespace hisparse::demand {
namespace contract = qlih::demand;
constexpr int kFullScanGroupSize = 3;
constexpr int kMinSample = 256;
constexpr int kSampleMultiplier = 2;
constexpr int kKeyShift = 16;
constexpr uint32_t kSlotMask = (1U << kKeyShift) - 1;
constexpr uint32_t kRotationHash = 0x9e3779b9U;
static_assert(contract::MAX_HOT_SLOTS <= (1 << kKeyShift));
// One row of scratch per request. The empty-slot list is dead after LIH.
// Reuse it for (score, slot) pairs, with slot as the deterministic tie-break.
struct Batch {
    int rows, pool, pitch, depth, pages, width, target;
    const int32_t *meta;
    const uint16_t *scores;
    const int32_t *src, *dst, *counts, *source, *inverse;
    int32_t *tags;
    uint32_t *scratch;
    int groupSize = 1;
    int kvBlockSize = qlih::BLOCK_SIZE;
};

// Bound tag decoding and score prefetch to one tile per worker.
constexpr int kScoreTile = 128;
constexpr int kQ1PrefetchRows = 32;
struct Scan {
    int cap = 0, need = 0, sample = 0, start = 0, length = 0;
    int32_t *tags = nullptr;
};

inline bool Prepare(const Batch &b, int i, Scan &scan)
{
    const auto *s = b.meta + int64_t(contract::META_WIDTH) * i;
    const int row = s[contract::POOL_ROW], cap = s[contract::HOT_CAPACITY], empty = s[contract::FREE_COUNT];
    const int q = s[contract::QUERY_COUNT], length = s[contract::SEQ_LENGTH];
    const int offloaded = s[contract::OFFLOAD_COUNT];
    if (row < 0) return b.counts[i] == 0;
    const int count = b.counts[i];
    const int block = b.kvBlockSize;
    const unsigned shift = __builtin_ctz(static_cast<unsigned>(block));
    const int mask = block - 1;
    if (row >= b.pool || q < 1 || q > qlih::MAX_ROUTES ||
        length < q || length > b.pitch || cap < 0 || cap > b.depth || empty < 0 || empty > cap ||
        count < 0 || count > cap || count > qlih::TOPK * q || offloaded < 0 || offloaded > length) return false;
    for (int j = 0; j < b.rows; ++j) {
        if (j != i && b.meta[int64_t(contract::META_WIDTH) * j + contract::POOL_ROW] == row) return false;
    }
    const auto *src = b.src + int64_t(qlih::PLAN_CAPACITY) * i;
    const auto *dst = b.dst + int64_t(qlih::PLAN_CAPACITY) * i;
    const auto *pages = b.source + int64_t(i) * b.width;
    const auto *inverse = b.inverse + int64_t(i) * b.pages;
    auto *tags = b.tags + int64_t(row) * b.depth;
    for (int j = 0; j < count; ++j) {
        const int t = src[j], slot = dst[j];
        if (t < 0 || t >= length || (t >> shift) >= b.width || slot < 0 || slot >= cap) return false;
        const int page = pages[t >> shift];
        if (page <= 0 || page >= b.pages || inverse[page] != (t & ~mask)) return false;
        tags[slot] = page * block + (t & mask);
    }

    // Missing score rows (short queries) never participate in eviction.
    const int remaining = std::max(empty - count, 0);
    const int need = std::min(cap, b.target) - remaining;
    if (offloaded <= cap || need <= 0 || length - q + 1 <= qlih::TOPK) return true;
    // Long groups can hide a full scan and reuse each refill across layers.
    // Short groups have less overlap. Rotate their sample on each step.
    const int sample = b.groupSize >= kFullScanGroupSize ? cap : std::max(kMinSample, kSampleMultiplier * need);
    const int start = sample >= cap ? 0 : (uint32_t(length) * kRotationHash) % uint32_t(cap);
    scan = {cap, need, sample, start, length, tags};
    return true;
}

// Each shard compacts into its own part of the dead empty-slot workspace.
inline int ScoreRange(const Batch &b, int i, const Scan &scan, int begin, int end, bool prefetchQ1 = false)
{
    const auto &[cap, need, sample, start, length, tags] = scan;
    const auto *score = b.scores + int64_t(i) * b.pitch;
    const auto *inverse = b.inverse + int64_t(i) * b.pages;
    const unsigned shift = __builtin_ctz(static_cast<unsigned>(b.kvBlockSize));
    const int mask = b.kvBlockSize - 1;
    auto *keys = b.scratch + int64_t(i) * b.depth + begin;
    // Only large rotating samples share the tiled Q2+ reader. Keep direct
    // Q1 loads when the sample covers the entire slot range.
    if (b.meta[int64_t(i) * contract::META_WIDTH + contract::QUERY_COUNT] == 1 &&
        (!prefetchQ1 || sample >= cap)) {
        int n = 0;
        for (int j = begin; j < end && n < sample; ++j) {
            const int slot = start + j < cap ? start + j : start + j - cap;
            const int tag = tags[slot];
            if (tag < 0) continue;
            const int page = tag >> shift;
            if (page >= b.pages) return -1;
            const int base = inverse[page];
            if (base < 0 || base >= length) return -1;
            const int token = base + (tag & mask);
            if (token >= length) return -1;
            keys[n++] = (uint32_t(score[token]) << kKeyShift) | uint32_t(slot);
        }
        return n;
    }

    // Reuse each tile as a tag queue, then overwrite it with logical IDs.
    // Limit the lookahead to the requested number of *live* slots, even
    // when a rotating sample crosses zero or contains many holes.
    int tokens[kScoreTile];
    int n = 0, cursor = begin;
    while (cursor < end && n < sample) {
        const int limit = std::min(kScoreTile, sample - n);
        int size = 0;
        while (cursor < end && size < limit) {
            int slot = start + cursor;
            if (slot >= cap) slot -= cap;
            const int span = std::min({cap - slot, end - cursor, limit - size});
            cursor += span;
            for (int j = 0; j < span; ++j) {
                const int tag = tags[slot + j];
                if (tag < 0) continue;
                const int page = tag >> shift;
                if (page >= b.pages) return -1;
                __builtin_prefetch(inverse + page, 0, 1);
                tokens[size] = tag;
                keys[n + size] = uint32_t(slot + j);
                ++size;
            }
        }
        if (!size) break;
        for (int j = 0; j < size; ++j) {
            const int tag = tokens[j];
            const int base = inverse[tag >> shift];
            if (base < 0 || base >= length) return -1;
            const int token = base + (tag & mask);
            if (token >= length) return -1;
            tokens[j] = token;
            __builtin_prefetch(score + token, 0, 1);
        }
        for (int j = 0; j < size; ++j)
            keys[n + j] |= uint32_t(score[tokens[j]]) << kKeyShift;
        n += size;
    }
    return n;
}

inline bool Finish(const Batch &b, int i, const Scan &scan, int n)
{
    if (n < scan.need) return false;
    auto *keys = b.scratch + int64_t(i) * b.depth;
    if (scan.need < n) std::nth_element(keys, keys + scan.need, keys + n);
    for (int j = 0; j < scan.need; ++j) scan.tags[keys[j] & kSlotMask] = -1;
    return true;
}

inline bool Commit(const Batch &b, int i, bool prefetchQ1 = false)
{
    Scan scan;
    if (!Prepare(b, i, scan)) return false;
    return !scan.need || Finish(b, i, scan, ScoreRange(b, i, scan, 0, scan.cap, prefetchQ1));
}

inline bool PrefetchSampledQ1(const Batch &b)
{
    if (b.groupSize >= kFullScanGroupSize || b.rows < kQ1PrefetchRows) return false;
    // Count bound requests once per batch so graph padding cannot trigger prefetch.
    int active = 0;
    for (int i = 0; i < b.rows; ++i) {
        if (b.meta[int64_t(i) * contract::META_WIDTH + contract::POOL_ROW] >= 0 &&
            ++active == kQ1PrefetchRows) return true;
    }
    return false;
}

constexpr int kMaxShards = 8;
constexpr int kMinShardSlots = 4096;
constexpr int kMaxSplitRows = 32;

inline bool AllSingleQuery(const Batch &b)
{
    for (int i = 0; i < b.rows; ++i) {
        const auto *s = b.meta + int64_t(i) * contract::META_WIDTH;
        if (s[contract::POOL_ROW] >= 0 && s[contract::QUERY_COUNT] != 1) return false;
    }
    return true;
}

// ParallelFor is synchronous. Never nest it, and select victims globally
// only after all shards have finished reading the committed tags.
template <typename Parallel>
inline bool Run(const Batch &b, Parallel parallel)
{
    // Q1 can scan and select in one task per request. Padding still passes
    // through Commit for count validation. Mixed batches retain slot sharding.
    if (b.groupSize < kFullScanGroupSize || b.rows > kMaxSplitRows ||
        b.depth < 2 * kMinShardSlots || AllSingleQuery(b)) {
        const bool prefetchQ1 = PrefetchSampledQ1(b);
        return parallel(b.rows, [&](int i) { return Commit(b, i, prefetchQ1); });
    }

    Scan scans[kMaxSplitRows]{};
    int sizes[kMaxSplitRows][kMaxShards]{};
    if (!parallel(b.rows, [&](int i) { return Prepare(b, i, scans[i]); })) return false;
    int parts = 0;
    for (int i = 0; i < b.rows; ++i)
        if (scans[i].need) parts = std::max(parts, std::clamp(scans[i].cap / kMinShardSlots, 1, kMaxShards));
    if (!parts) return true;
    if (!parallel(b.rows * parts, [&](int job) {
        const int i = job / parts, part = job % parts;
        const Scan &s = scans[i];
        if (!s.need) return true;
        sizes[i][part] = ScoreRange(b, i, s, s.cap * part / parts, s.cap * (part + 1) / parts);
        return sizes[i][part] >= 0;
    })) return false;
    return parallel(b.rows, [&](int i) {
        const Scan &s = scans[i];
        if (!s.need) return true;
        auto *keys = b.scratch + int64_t(i) * b.depth;
        int n = 0;
        for (int part = 0; part < parts; ++part) {
            const int begin = s.cap * part / parts;
            const int count = sizes[i][part];
            if (begin != n && count)
                std::memmove(keys + n, keys + begin, count * sizeof(*keys));
            n += count;
        }
        return Finish(b, i, s, n);
    });
}
}  // namespace hisparse::demand
