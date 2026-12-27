// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <algorithm>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace hisparse_slots {
constexpr int32_t kMaxSlots = 32768;
constexpr int32_t kMaxRoutes = 14;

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
    int32_t *tables;
    int32_t *valid;
    int32_t *ends;
    int32_t block = 128;
    int32_t nullPage = 0;
};

// AICPU writes directly into the persistent group buffers. All indices are
// in blocks. A strided C8 view already accounts for its physical page pitch.
inline bool CopyRow(int32_t *dst, int64_t width, const Table &input, int64_t row, int32_t scale, int32_t nullPage)
{
    const auto *src = input.data + row * input.stride;
    if (scale == 1) {
        std::copy_n(src, input.width, dst);
    } else {
        for (int64_t i = 0; i < input.width; ++i) {
            const int64_t page = int64_t(src[i]) * scale;
            if (src[i] != nullPage && (page < 0 || page > INT32_MAX || page == nullPage)) return false;
            dst[i] = src[i] == nullPage ? nullPage : static_cast<int32_t>(page);
        }
    }
    std::fill(dst + input.width, dst + width, nullPage);
    return true;
}

// The native tags are Host physical rows, never logical token IDs.
// Tags are authoritative. Selected groups retain a disposable projection in batch order.
// Other groups share slots, so always rebuild those rows.
struct Demand {
    int depth;
    int pitch;
    int hostPages;
    int32_t *tags;
    int32_t *inverse;
    int16_t *slots;
    int32_t *empty;
    int32_t *meta;  // [state row, capacity, empty count, Q, length, offloaded tokens]
    // Optional [state row, 3 + depth]. Only the projection is disposable.
    int32_t *projection = nullptr;

    int32_t *History(int row) const
    {
        return projection ? projection + int64_t(row) * (depth + 3) : nullptr;
    }
};

constexpr int16_t kResident = -1;
constexpr int16_t kMiss = -2;

inline void FillSlots(int16_t *slots, int count, int16_t value)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    // AICPU's scalar halfword loop is costly for long rows. Write one
    // cache line at a time, preserving the untouched tail of a partial page.
    const auto v = vdupq_n_s16(value);
    while (count >= 32) {
        vst1q_s16(slots, v);
        vst1q_s16(slots + 8, v);
        vst1q_s16(slots + 16, v);
        vst1q_s16(slots + 24, v);
        slots += 32;
        count -= 32;
    }
#endif
    std::fill_n(slots, count, value);
}

// Reuse only when the offloaded page count and every physical-to-logical
// page pair still match. A new resident tail needs no inverse entries.
inline bool SamePages(const Batch &b, const Demand &d, int pages, int length,
                      const int32_t *resident, const int32_t *source, const int32_t *inverse)
{
    if (pages > b.resident.width) return false;
    for (int p = 0; p < pages; ++p) {
        if (resident[p] != b.nullPage) continue;
        const int id = source[p];
        if (id <= 0 || id >= d.hostPages || inverse[id] != p * b.block ||
            (p + 1) * b.block > length) return false;
    }
    return true;
}

// Once roughly a quarter of the tags change, two scattered edits per
// replacement cost more than a fresh map. Sample short contiguous spans;
// this choice affects only cost, both paths derive the same ordered slots.
inline bool SparseChanges(const int32_t *tags, const int32_t *previous, int capacity)
{
    constexpr int spans = 8, span = 32;
    if (capacity < spans * span) return true;
    int changes = 0;
    for (int i = 0; i < spans; ++i) {
        const int start = i * capacity / spans;
        for (int j = start; j < start + span; ++j) changes += tags[j] != previous[j];
    }
    return changes < spans * span / 4;
}

// Compare physical tags before decoding them: the page map has already been
// checked. Keep the ordered free list at the front and changed live slots at
// the back. Each slot contributes to at most one list. Erase before installing
// so swaps and a token moving to a lower slot cannot destroy its new mapping.
inline bool UpdateSlots(int capacity, int block, int length, int hostPages, const int32_t *inverse, int32_t *tags,
                        int32_t *previous, int16_t *slot, int32_t *empty, int &n)
{
    const unsigned shift = __builtin_ctz(static_cast<unsigned>(block));
    const int mask = block - 1;
    int tail = capacity;
    for (int s = 0; s < capacity; ++s) {
        int tag = tags[s];
        const int old = previous[s];
        if (tag != old) {
            if (old >= 0) {
                const int page = old >> shift;
                if (page >= hostPages || inverse[page] < 0 || inverse[page] > length - block) return false;
                slot[inverse[page] + (old & mask)] = kMiss;
            }
            if (tag >= 0 && (tag >> shift) < hostPages && inverse[tag >> shift] >= 0) {
                if (inverse[tag >> shift] > length - block) return false;
                empty[--tail] = s;
            } else {
                tag = tags[s] = -1;
            }
            previous[s] = tag;
        }
        if (tag < 0) empty[n++] = s;
    }
    for (int k = tail; k < capacity; ++k) {
        const int s = empty[k], tag = tags[s];
        auto &entry = slot[inverse[tag >> shift] + (tag & mask)];
        if (entry != kMiss) return false;
        entry = static_cast<int16_t>(s);
    }
    return true;
}

inline bool StageTables(const Batch &b, int64_t i, int row, int &offloadPages)
{
    const int64_t plane = b.capacity * b.width;
    const int64_t budget = std::min(b.hot.width, int64_t(kMaxSlots / b.block));
    auto *source = b.tables + i * b.width;
    auto *resident = source + plane;
    auto *hot = resident + plane;
    const int64_t pages = (static_cast<int64_t>(b.lengths[i]) + b.block - 1) / b.block;
    if (pages > b.resident.width || pages > b.source.width) return false;
    const auto *src = b.resident.data + row * b.resident.stride;
    offloadPages = std::count(src, src + pages, b.nullPage);
    if (!CopyRow(source, b.width, b.source, i, 1, 0) ||
        !CopyRow(resident, b.width, b.resident, row, b.pageStride, b.nullPage)) return false;
    if (offloadPages) {
        if (!CopyRow(hot, b.width, b.hot, i, b.pageStride, b.nullPage)) return false;
        std::fill(hot + budget, hot + b.hot.width, b.nullPage);
    } else {
        std::fill_n(hot, b.width, b.nullPage);
    }
    return true;
}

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

    int offloadPages;
    if (!StageTables(b, i, row, offloadPages)) return false;
    const auto plane = b.capacity * b.width;
    const auto *source = b.tables + i * b.width;
    const auto *resident = source + plane;
    const auto *hot = resident + plane;
    const int pages = (length - 1) / b.block + 1;
    if (pages > b.width) return false;
    auto *tags = d.tags + int64_t(row) * d.depth;
    auto *slot = d.slots + i * d.pitch;
    auto *empty = d.empty + i * ((d.depth + 127) / 128 * 128);
    auto *inverse = d.inverse + i * d.hostPages;

    int blocks = 0;
    while (blocks < b.hot.width && hot[blocks] != b.nullPage) ++blocks;
    // Core rounds Hot storage up to pages, but keeps exactly one tag per configured slot.
    if (blocks > (d.depth + b.block - 1) / b.block) return false;
    const int capacity = std::min(blocks * b.block, d.depth);
    auto *history = d.History(row);
    const int previousLength = history && meta[5] == offloadPages &&
        history[2] == i && history[1] <= length ? history[1] : 0;
    // A full rebuild and a delta both publish the current projection only
    // after the row has been validated. Invalidating it never clears live KV.
    auto publish = [&](int count) {
        if (history) {
            history[1] = length;
            history[2] = static_cast<int>(i);
            history[0] = offloadPages;
        }
        meta[1] = capacity;
        meta[2] = count;
        meta[5] = offloadPages * b.block;
        return true;
    };
    if (previousLength > 0 && SparseChanges(tags, history + 3, capacity) &&
        SamePages(b, d, pages, length, resident, source, inverse)) {
        FillSlots(slot + previousLength, length - previousLength, kResident);
        int n = 0;
        if (!UpdateSlots(capacity, b.block, length, d.hostPages, inverse, tags, history + 3, slot, empty, n))
            return false;
        return publish(n);
    }
    if (capacity) {
        std::fill_n(inverse, d.hostPages, -1);
        for (int page = 0; page < pages; ++page) {
            const bool off = resident[page] == b.nullPage;
            FillSlots(slot + page * b.block, std::min(b.block, length - page * b.block), off ? kMiss : kResident);
            if (!off) continue;
            const int id = source[page];
            if (id <= 0 || id >= d.hostPages || inverse[id] >= 0 ||
                (page + 1) * b.block > length) return false;
            inverse[id] = page * b.block;
        }
    } else {
        if (offloadPages > 0) return false;
        FillSlots(slot, length, kResident);
    }

    int n = 0;
    for (int s = 0; s < capacity; ++s) {
        const int tag = tags[s];
        const int base = tag >= 0 && tag / b.block < d.hostPages ? inverse[tag / b.block] : -1;
        if (base < 0) {
            tags[s] = -1;
            empty[n++] = s;
        } else {
            auto &entry = slot[base + tag % b.block];
            if (entry != kMiss) return false;
            entry = static_cast<int16_t>(s);
        }
    }
    if (history) std::copy_n(tags, capacity, history + 3);
    return publish(n);
}

inline bool Prepare(const Batch &b, const Demand &d)
{
    if (b.block < 1 || b.block > 4096 || (b.block & (b.block - 1))) return false;
    const int32_t tokens = b.starts[b.rows];
    if (b.starts[0] != 0 || tokens < 0 || tokens > b.tokenRows) return false;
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
        auto *meta = d.meta + i * 6;
        meta[0] = bound ? state : -1;
        meta[1] = meta[2] = 0;
        meta[3] = bound ? b.starts[i + 1] - begin : 0;
        meta[4] = bound ? b.lengths[i] : 0;
        // Stage the old count before invalidating absent projections. A request
        // can return at the same batch index after its scratch was overwritten.
        meta[5] = bound && d.projection ? d.History(state)[0] : 0;
        if (bound && (meta[3] < 1 || meta[3] > kMaxRoutes || meta[3] > meta[4] || valid != i + 1)) return false;
        b.ends[i] = b.starts[valid];
        if (!bound) {
            for (int plane = 0; plane < 3; ++plane)
                std::fill_n(b.tables + (plane * b.capacity + i) * b.width, b.width, plane ? b.nullPage : 0);
        }
    }
    if (d.projection) {
        for (int row = 0; row < b.capacity; ++row) d.History(row)[0] = -1;
    }
    *b.valid = valid;
    return true;
}
}  // namespace hisparse_slots
