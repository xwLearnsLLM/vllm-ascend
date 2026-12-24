// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <algorithm>
#include <cstdint>

namespace hisparse_slots {
constexpr int32_t kBlockSize = 128;
constexpr int32_t kNullBlock = 0;
constexpr int64_t kMaxHotPages = 32640 / kBlockSize;

struct Table {
    const int32_t *data;
    int64_t width;
    int64_t stride;
};

struct Batch {
    int64_t rows;
    int64_t capacity;
    int64_t tokenRows;
    int64_t width;
    int32_t pageStride;
    const int32_t *starts;
    const int32_t *requestIds;
    const int32_t *lengths;
    const int32_t *states;
    Table source;
    Table resident;
    Table hot;
    int32_t *lastHot;
    int32_t *lastPages;
    int32_t *lastSeq;
    int32_t *tables;
    int32_t *valid;
    int32_t *ends;
};

// AICPU writes directly into the persistent group buffers. All indices are
// in blocks. A strided C8 view already accounts for its physical page pitch.
inline void CopyRow(int32_t *dst, int64_t width, const Table &input, int64_t row, int32_t scale)
{
    const auto *src = input.data + row * input.stride;
    if (scale == 1) {
        std::copy_n(src, input.width, dst);
    } else {
        for (int64_t i = 0; i < input.width; ++i) {
            dst[i] = static_cast<int32_t>(static_cast<uint32_t>(src[i]) * static_cast<uint32_t>(scale));
        }
    }
    std::fill(dst + input.width, dst + width, kNullBlock);
}

// The native tags are Host physical rows, never logical token IDs.
// Only tags survive between steps. All scratch below is in current batch order.
struct Demand {
    int depth;
    int pitch;
    int hostPages;
    int32_t *tags;
    int32_t *inverse;
    int16_t *slots;
    int32_t *empty;
    int32_t *meta;  // [state row, capacity, empty count, Q, length, offloaded tokens]
};

constexpr int16_t kResident = -1;
constexpr int16_t kMiss = -2;

// Each active state row has exactly one writer. Skip padded rows even when
// their state happens to refer to a live request.
inline bool PrepareRow(const Batch &b, const Demand &d, int64_t i)
{
    auto *meta = d.meta + i * 6;
    const int row = meta[0], length = meta[4];
    if (row < 0) return true;
    if (row >= b.capacity || length <= 0 || length > d.pitch) return false;
    for (int64_t j = 0; j < b.rows; ++j) {
        if (j != i && row == d.meta[j * 6]) return false;
    }

    const auto plane = b.capacity * b.width;
    const auto *source = b.tables + i * b.width;
    const auto *resident = source + plane;
    const auto *hot = resident + plane;
    const int pages = (length - 1) / kBlockSize + 1;
    if (pages > b.width) return false;
    auto *tags = d.tags + int64_t(row) * d.depth;
    auto *slot = d.slots + i * d.pitch;
    auto *empty = d.empty + i * d.depth;
    auto *inverse = d.inverse + i * d.hostPages;

    int blocks = 0;
    while (blocks < b.hot.width && hot[blocks] > 0) ++blocks;
    const int capacity = blocks * kBlockSize;
    if (capacity > d.depth || blocks > kMaxHotPages) return false;
    if (meta[1]) std::fill_n(tags, d.depth, -1);
    int offloaded = 0;
    if (capacity) {
        std::fill_n(inverse, d.hostPages, -1);
        for (int page = 0; page < pages; ++page) {
            const bool off = resident[page] == kNullBlock;
            std::fill_n(slot + page * kBlockSize, kBlockSize, off ? kMiss : kResident);
            if (!off) continue;
            const int id = source[page];
            if (id <= 0 || id >= d.hostPages || inverse[id] >= 0 ||
                (page + 1) * kBlockSize > length) return false;
            inverse[id] = page * kBlockSize;
            offloaded += kBlockSize;
        }
    } else {
        if (b.lastPages[row] > 0) return false;
        std::fill_n(slot, length, kResident);
    }

    int n = 0;
    for (int s = 0; s < capacity; ++s) {
        const int tag = tags[s];
        const int base = tag >= 0 && tag / kBlockSize < d.hostPages ? inverse[tag / kBlockSize] : -1;
        if (base < 0) {
            tags[s] = -1;
            empty[n++] = s;
        } else {
            auto &entry = slot[base + tag % kBlockSize];
            if (entry != kMiss) return false;
            entry = static_cast<int16_t>(s);
        }
    }
    meta[1] = capacity;
    meta[2] = n;
    meta[5] = offloaded;
    return true;
}

inline bool Prepare(const Batch &b, const Demand &d)
{
    const int64_t plane = b.capacity * b.width;
    const int32_t tokens = b.starts[b.rows];
    if (b.starts[0] != 0 || tokens < 0 || tokens > b.tokenRows) return false;
    const int64_t budget = std::min(b.hot.width, kMaxHotPages);
    int32_t valid = 0;
    for (int64_t i = 0; i < b.rows; ++i) {
        const int32_t begin = b.starts[i];
        if (begin < 0 || begin > b.starts[i + 1] || b.lengths[i] < 0) {
            return false;
        }
        const int32_t req = begin < tokens ? b.requestIds[begin] : -1;
        if (req >= b.capacity) return false;
        const int32_t state = req < 0 ? -1 : b.states[req];
        if (state >= b.capacity) return false;
        const bool bound = state >= 0;
        valid += bound;
        const int32_t row = std::max(state, 0);
        auto *source = b.tables + i * b.width;
        auto *resident = source + plane;
        auto *hot = resident + plane;
        const int64_t pages = (static_cast<int64_t>(b.lengths[i]) + kBlockSize - 1) / kBlockSize;
        const int64_t limit = bound ? std::min(pages, b.resident.width) : 0;
        const auto *src = b.resident.data + row * b.resident.stride;
        int32_t misses = 0;
        for (int64_t j = 0; j < limit; ++j) {
            misses += src[j] == kNullBlock;
        }
        if (bound) {
            CopyRow(source, b.width, b.source, i, 1);
            CopyRow(resident, b.width, b.resident, row, b.pageStride);
        } else {
            std::fill_n(source, b.width, kNullBlock);
            std::fill_n(resident, b.width, kNullBlock);
        }
        if (bound && misses > 0) {
            CopyRow(hot, b.width, b.hot, i, b.pageStride);
            std::fill(hot + budget, hot + b.hot.width, kNullBlock);
        } else {
            std::fill_n(hot, b.width, kNullBlock);
        }

        const bool reset = bound && (b.lastPages[row] < 0 ||
            !std::equal(hot, hot + budget, b.lastHot + row * b.hot.width) || b.lastSeq[row] > b.lengths[i] ||
            b.lastPages[row] > misses);
        auto *meta = d.meta + i * 6;
        meta[0] = bound ? row : -1;
        meta[1] = reset;  // Scratch until the row worker publishes capacity.
        meta[3] = bound ? b.starts[i + 1] - begin : 0;
        meta[4] = bound ? b.lengths[i] : 0;
        if (!bound) meta[2] = meta[5] = 0;
        if (bound && (meta[3] < 1 || meta[3] > 4 || meta[3] > meta[4] || valid != i + 1)) return false;
        // Use the unpublished output for scratch so this task needs no heap.
        b.ends[i] = misses;
    }

    // Read all old histories before scattering. Absent rows must reset even
    // if they return with the same hot pages. Padding shares one sink.
    std::fill_n(b.lastPages, b.capacity, -1);
    for (int64_t i = 0; i < b.rows; ++i) {
        const int32_t entry = d.meta[i * 6];
        if (entry < 0) {
            b.ends[i] = b.starts[valid];
            continue;
        }
        std::copy_n(b.tables + 2 * plane + i * b.width, b.hot.width, b.lastHot + entry * b.hot.width);
        b.lastPages[entry] = b.ends[i];
        b.lastSeq[entry] = b.lengths[i];
        b.ends[i] = b.starts[std::min<int64_t>(i + 1, valid)];
    }
    *b.valid = valid;
    return true;
}
}  // namespace hisparse_slots
