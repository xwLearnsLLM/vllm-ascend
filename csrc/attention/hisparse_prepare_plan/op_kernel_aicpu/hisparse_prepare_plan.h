// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <algorithm>
#include <cstdint>
#if defined(VLLM_HISPARSE_PREPARE_A3) && defined(__aarch64__) && defined(__ARM_NEON)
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
    int32_t *lastHot;
    int32_t *lastPages;
    int32_t *lastSeq;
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

inline int32_t MissingPages(const int32_t *pages, int64_t count, int32_t nullPage)
{
    int64_t i = 0;
    int32_t misses = 0;
#if defined(VLLM_HISPARSE_PREPARE_A3) && defined(__aarch64__) && defined(__ARM_NEON)
    const auto empty = vdupq_n_s32(nullPage);
    auto sums = vdupq_n_u32(0);
    for (; i + 4 <= count; i += 4) {
        // Each matching lane is all ones. Subtracting the mask counts it once.
        sums = vsubq_u32(sums, vceqq_s32(vld1q_s32(pages + i), empty));
    }
    misses = static_cast<int32_t>(vaddvq_u32(sums));
#endif
    for (; i < count; ++i) misses += pages[i] == nullPage;
    return misses;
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
    const int capacity = blocks * b.block;
    if (capacity > d.depth || blocks > int64_t(kMaxSlots / b.block)) return false;
    if (meta[1]) std::fill_n(tags, d.depth, -1);
    int offloaded = 0;
    if (capacity) {
        std::fill_n(inverse, d.hostPages, -1);
        for (int page = 0; page < pages; ++page) {
            const bool off = resident[page] == b.nullPage;
            std::fill_n(slot + page * b.block, std::min(b.block, length - page * b.block), off ? kMiss : kResident);
            if (!off) continue;
            const int id = source[page];
            if (id <= 0 || id >= d.hostPages || inverse[id] >= 0 ||
                (page + 1) * b.block > length) return false;
            inverse[id] = page * b.block;
            offloaded += b.block;
        }
    } else {
        if (b.lastPages[row] > 0) return false;
#ifndef VLLM_HISPARSE_PREPARE_A3
        // A3 QLIH publishes resident rows directly and skips Lookup when
        // OFFLOAD_COUNT is zero. A later transition rewrites the full row.
        std::fill_n(slot, length, kResident);
#endif
    }

    int n = 0;
#ifdef VLLM_HISPARSE_PREPARE_A3
    // Prepare validates power-of-two block sizes before entering the row workers.
    const int shift = __builtin_ctz(static_cast<unsigned>(b.block));
#endif
    for (int s = 0; s < capacity; ++s) {
        const int tag = tags[s];
#ifdef VLLM_HISPARSE_PREPARE_A3
        const int page = tag >> shift;
        const int base = tag >= 0 && page < d.hostPages ? inverse[page] : -1;
        const int offset = tag & (b.block - 1);
#else
        const int base = tag >= 0 && tag / b.block < d.hostPages ? inverse[tag / b.block] : -1;
        const int offset = tag % b.block;
#endif
        if (base < 0) {
            tags[s] = -1;
            empty[n++] = s;
        } else {
            auto &entry = slot[base + offset];
            if (entry != kMiss) return false;
            entry = static_cast<int16_t>(s);
        }
    }
    meta[1] = capacity;
    meta[2] = n;
    meta[5] = offloaded;
    return true;
}

template <typename Schedule>
inline bool Prepare(const Batch &b, const Demand &d, Schedule schedule)
{
    if (b.block < 1 || b.block > 4096 || (b.block & (b.block - 1))) return false;
    const int64_t plane = b.capacity * b.width;
    const int32_t tokens = b.starts[b.rows];
    if (b.starts[0] != 0 || tokens < 0 || tokens > b.tokenRows) return false;
    const int64_t budget = std::min(b.hot.width, int64_t(kMaxSlots / b.block));
    // Only read shared history in the parallel phase. Each task owns a
    // batch row regardless of the request's position in the state pool.
    auto stage = [&](int64_t i) {
        const int32_t begin = b.starts[i];
        if (begin < 0 || begin > b.starts[i + 1] || b.starts[i + 1] > tokens || b.lengths[i] < 0) {
            return false;
        }
        const int32_t req = begin < tokens ? b.requestIds[begin] : -1;
        if (req >= b.capacity) return false;
        const int32_t state = req < 0 ? -1 : b.states[req];
        if (state >= b.capacity) return false;
        const bool bound = state >= 0;
        const int32_t row = std::max(state, 0);
        auto *source = b.tables + i * b.width;
        auto *resident = source + plane;
        auto *hot = resident + plane;
        const int64_t pages = (static_cast<int64_t>(b.lengths[i]) + b.block - 1) / b.block;
        const int64_t limit = bound ? std::min(pages, b.resident.width) : 0;
        const auto *src = b.resident.data + row * b.resident.stride;
        const int32_t misses = MissingPages(src, limit, b.nullPage);
        if (bound) {
            if (!CopyRow(source, b.width, b.source, i, 1, 0)) return false;
            if (!CopyRow(resident, b.width, b.resident, row, b.pageStride, b.nullPage)) return false;
        } else {
            std::fill_n(source, b.width, 0);
            std::fill_n(resident, b.width, b.nullPage);
        }
        if (bound && misses > 0) {
            if (!CopyRow(hot, b.width, b.hot, i, b.pageStride, b.nullPage)) return false;
            std::fill(hot + budget, hot + b.hot.width, b.nullPage);
        } else {
            std::fill_n(hot, b.width, b.nullPage);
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
        if (bound && (meta[3] < 1 || meta[3] > kMaxRoutes || meta[3] > meta[4])) return false;
        // Use the unpublished output for scratch so this task needs no heap.
        b.ends[i] = misses;
        return true;
    };
    if (!schedule(b.rows, stage)) return false;
    int32_t valid = 0;
    for (int64_t i = 0; i < b.rows; ++i) {
        if (d.meta[i * 6] >= 0 && ++valid != i + 1) return false;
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

inline bool Prepare(const Batch &b, const Demand &d)
{
    return Prepare(b, d, [](int64_t rows, auto stage) {
        for (int64_t i = 0; i < rows; ++i)
            if (!stage(i)) return false;
        return true;
    });
}
}  // namespace hisparse_slots
