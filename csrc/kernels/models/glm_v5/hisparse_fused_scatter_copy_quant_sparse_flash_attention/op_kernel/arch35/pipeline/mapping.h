// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Temporary UB: two 8192-entry tables, source/slot rows, then striped output.
// Workspace stores pairs of HMA row IDs and gaps, in row units.
__simd_vf__ inline void MapRows(__ubuf__ int32_t* resident, __ubuf__ int32_t* hot, __ubuf__ int32_t* sources,
                                __ubuf__ int32_t* slots, __ubuf__ int32_t* output, int valid, int shift, int page,
                                int nullValue, int residentWidth, int hotWidth, int blocks, int pitch)
{
    vector_bool all = asc_create_mask_b32(PAT_ALL), predicate;
    vector_int32_t lanes, mask;
    asc_arange(lanes, 0);
    // Store (lower physical row, row gap) for each two-row DMA. The
    // resulting pair order is shared by QK and PV; padding repeats the
    // last valid row, so even a partial final pair stays in bounds.
    vector_int32_t one, adjacent, parity;
    vector_bool even;
    asc_duplicate_scalar(one, 1);
    asc_xor(adjacent, lanes, one, all);
    asc_and(parity, lanes, one, all);
    asc_eq_scalar(even, parity, 0, all);
    asc_duplicate_scalar(mask, page - 1);
    // MTE2 has already packed this AIV's stripes contiguously. Repeat
    // the last valid pair in padding, including an odd final DMA pair.
    vector_int32_t lastSrc, lastDst;
    asc_loadalign_brc(lastSrc, sources + valid - 1);
    asc_loadalign_brc(lastDst, slots + valid - 1);
    for (int tile = 0; tile < 16; ++tile) {
        vector_int32_t src, dst, rp, hp, logical, safe, block, token, row;
        asc_loadalign(src, sources + tile * 64);
        asc_loadalign(dst, slots + tile * 64);
        asc_lt_scalar(predicate, lanes, valid - tile * 64, all);
        asc_select(src, src, lastSrc, predicate);
        asc_select(dst, dst, lastDst, predicate);
        asc_shiftright_scalar(logical, src, shift, all);
        asc_min_scalar(safe, logical, residentWidth - 1, all);
        asc_gather(rp, resident, (vector_uint32_t&)safe, all);
        // A masked-off comparison clears its lane. Intersect predicates
        // without serializing three selects on the Resident page ID.
        asc_lt_scalar(predicate, logical, residentWidth, all);
        asc_ne_scalar(predicate, rp, nullValue, predicate);
        asc_lt_scalar(predicate, rp, blocks, predicate);
        asc_ge_scalar(predicate, rp, 0, predicate);
        // Resident dst=-1 must never become an out-of-range UB gather.
        asc_shiftright_scalar(logical, dst, shift, all);
        asc_max_scalar(safe, logical, 0, all);
        asc_min_scalar(safe, safe, hotWidth - 1, all);
        asc_gather(hp, hot, (vector_uint32_t&)safe, all);
        // Resident and Hot share the same HBM page pitch.
        asc_select(block, rp, hp, predicate);
        asc_select(token, src, dst, predicate);
        asc_mul_scalar(block, block, pitch, all);
        asc_and(token, token, mask, all);
        asc_add(row, block, token, all);
        vector_int32_t neighbor, low, high, gap, pair;
        asc_gather(neighbor, row, (vector_uint32_t&)adjacent);
        asc_min(low, row, neighbor, all);
        asc_max(high, row, neighbor, all);
        asc_sub(gap, high, low, all);
        asc_select(pair, low, gap, even);
        asc_storealign(output + tile * 64, pair, all);
    }
}

__aicore__ inline void MapQueries(const Arguments& a, QueryRange range, int core, int sub)
{
    using namespace copy_sfa_pipeline;
    auto resident = Ub<int32_t>(0), hot = Ub<int32_t>(32768);
    auto sources = Ub<int32_t>(65536), slots = Ub<int32_t>(69632), output = Ub<int32_t>(73728);
    int loadedRequest = -1;
    for (int query = range.begin; query < range.end; ++query) {
        // H128 has two H64 tasks per plan. Share only within this core:
        // if a pair straddles the partition, each core maps its own row.
        const int plan = PlanRow(a, query);
        if (query != range.begin && plan == PlanRow(a, query - 1)) continue;
        int request = RequestOf(a, query), valid = ValidCount(a, query);
        if (!valid) continue;
        // Only fetch the 32 rows in each 64-row half owned by this AIV.
        // An entirely masked subcore still needs a safe row to repeat.
        const int offset = valid <= 32 ? 0 : sub * 32;
        const int localValid = (valid / 64) * 32 + Min(32, Max(0, valid % 64 - offset));
        const int64_t start = int64_t(plan) * TopK + offset;
        asc_lock(PIPE_MTE2, 3);
        if (request != loadedRequest) {
            cannbotdsl_92::cannbotdsl_copy_gm2ub_align(resident, a.residentTable + request * a.residentStride, 1,
                                                       a.residentWidth * 4, 0, 0, false, uint8_t(0), uint64_t(0), 0);
            cannbotdsl_92::cannbotdsl_copy_gm2ub_align(hot, a.hotTable + request * a.hotStride, 1, a.hotWidth * 4, 0, 0,
                                                       false, uint8_t(0), uint64_t(0), 0);
            loadedRequest = request;
        }
        cannbotdsl_92::cannbotdsl_copy_gm2ub_align(sources, a.sources + start, TopK / 64, 128, 0, 0, false, uint8_t(0),
                                                   uint64_t(256), 128);
        cannbotdsl_92::cannbotdsl_copy_gm2ub_align(slots, a.slots + start, TopK / 64, 128, 0, 0, false, uint8_t(0),
                                                   uint64_t(256), 128);
        asc_unlock(PIPE_MTE2, 3);
        asc_lock(PIPE_V, 3);
        asc_lock(PIPE_V, 4);
        MapRows(resident, hot, sources, slots, output, localValid, a.pageShift, a.page, a.residentNull, a.residentWidth,
                a.hotWidth, a.hbmBlocks, a.rowPitch);
        asc_unlock(PIPE_V, 4);
        asc_unlock(PIPE_V, 3);
        asc_lock(PIPE_MTE3, 4);
        cannbotdsl_92::cannbotdsl_copy_ub2gm_align(a.physicalRows + int64_t(core + plan) * TopK + sub * 32, output,
                                                   TopK / 64, 128, uint8_t(0), uint64_t(256), 128);
        asc_unlock(PIPE_MTE3, 4);
    }
    asc_sync();
}
}  // namespace copy_sfa_hisparse
