"""Token/block TopK selection stage (Ascend BF16 selector).

Production kernel for the QLI main path; it is not a slow CPU oracle.

Selection ranks entries by descending bfloat16 score; ties at the selection
cutoff follow the ascending virtual scan order even when the returned indices
are sorted. Output can optionally carry the selected scores, and an index map
can restore logical token indices after selection. Only the 512 and 4096
tiers (k=512 and k=2048 respectively) are represented. Padding uses -1/-inf
and the GM ABI carries clamped visible lengths.
"""

from functools import lru_cache

import catlass.tla as tla

from .kernels import bind_metadata_kernel, metadata_device, metadata_stream

_PAGE = 2048
_TILE = 8 * _PAGE
_STAGES = 3
_THREADS = 128
_MAX_WIDTH = 1 << 21
_NAN_INDEX = 0x3F3F3F3F

_DEEPSELECT_SIMD_C = r"""
#include <cstdint>
#include <c_api/asc_simd.h>
#include <kernel_operator.h>

static constexpr uint32_t DS_NUM_BF16_PER_VEC = 128;
static constexpr uint32_t DS_NUM_U32_PER_VEC = 64;
static constexpr uint32_t DS_HIST_BYTES_PER_ROUND = 256;
static constexpr uint32_t DS_ALIGN_ELEMS = 16;
static constexpr uint32_t DS_SHUFFLE_PAGE_BITS = 11;

static __aicore__ inline uint32_t ds_aligned_u32(uint32_t a, uint32_t b) {
    return ((a + b - 1) / b) * b;
}

template <bool IS_HIGH_BYTE, bool DESCENDING>
static __simd_callee__ inline void ds_accumulate_histogram(
    vector_uint16_t& hist_low, vector_uint16_t& hist_high,
    __ubuf__ bfloat16_t* values, uint32_t count, vector_uint8_t prefix) {
    vector_bool mask_u8 = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t positive_flip, negative_flip;
    asc_duplicate_scalar(positive_flip, uint8_t(DESCENDING ? 0x7f : 0x80), mask_u8);
    asc_duplicate_scalar(negative_flip, uint8_t(DESCENDING ? 0x00 : 0xff), mask_u8);
    vector_uint8_t raw_prefix;
    vector_bool negative_prefix;
    if constexpr (!IS_HIGH_BYTE) {
        asc_lt_scalar(negative_prefix, prefix, uint8_t(0x80), mask_u8);
        vector_uint8_t prefix_flip;
        asc_select(prefix_flip, negative_flip, positive_flip, negative_prefix);
        asc_xor(raw_prefix, prefix, prefix_flip, mask_u8);
    }
    const uint32_t full_rounds = count / DS_HIST_BYTES_PER_ROUND;
    uint32_t remaining = count - full_rounds * DS_HIST_BYTES_PER_ROUND;
    auto* source = reinterpret_cast<__ubuf__ uint8_t*>(values);
    for (uint32_t round = 0; round < full_rounds; ++round) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv_postupdate(low_byte, high_byte, source, 2 * DS_HIST_BYTES_PER_ROUND);
        if constexpr (IS_HIGH_BYTE) {
            vector_bool nonnegative;
            asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0), mask_u8);
            vxor(high_byte, high_byte, positive_flip, nonnegative, MODE_MERGING);
            asc_cumulative_histogram_bin0(hist_low, high_byte, mask_u8);
            asc_cumulative_histogram_bin1(hist_high, high_byte, mask_u8);
        } else {
            vxor(low_byte, low_byte, negative_flip, negative_prefix, MODE_MERGING);
            vector_bool selected;
            asc_eq(selected, high_byte, raw_prefix, mask_u8);
            asc_cumulative_histogram_bin0(hist_low, low_byte, selected);
            asc_cumulative_histogram_bin1(hist_high, low_byte, selected);
        }
    }
    if (remaining != 0u) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv_postupdate(low_byte, high_byte, source, 2 * DS_HIST_BYTES_PER_ROUND);
        vector_bool active = asc_update_mask_b8(remaining);
        if constexpr (IS_HIGH_BYTE) {
            vector_bool nonnegative;
            asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0), mask_u8);
            vxor(high_byte, high_byte, positive_flip, nonnegative, MODE_MERGING);
            asc_cumulative_histogram_bin0(hist_low, high_byte, active);
            asc_cumulative_histogram_bin1(hist_high, high_byte, active);
        } else {
            vxor(low_byte, low_byte, negative_flip, negative_prefix, MODE_MERGING);
            vector_bool selected;
            asc_eq(selected, high_byte, raw_prefix, active);
            asc_cumulative_histogram_bin0(hist_low, low_byte, selected);
            asc_cumulative_histogram_bin1(hist_high, low_byte, selected);
        }
    }
}

static __simd_callee__ inline void ds_find_bucket(
    vector_uint16_t& bucket, vector_uint16_t hist_low, vector_uint16_t hist_high,
    vector_uint16_t rank) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bool found_low, found_high;
    asc_ge(found_low, hist_low, rank, mask);
    asc_ge(found_high, hist_high, rank, mask);
    vector_int16_t index_low_s16, index_high_s16;
    asc_arange(index_low_s16, int16_t(0));
    asc_arange(index_high_s16, int16_t(128));
    vector_uint16_t not_found, candidate_low, candidate_high, candidate;
    asc_duplicate_scalar(not_found, uint16_t(0xffff), mask);
    asc_select(candidate_low, reinterpret_cast<vector_uint16_t&>(index_low_s16), not_found, found_low);
    asc_select(candidate_high, reinterpret_cast<vector_uint16_t&>(index_high_s16), not_found, found_high);
    asc_min(candidate, candidate_low, candidate_high, mask);
    asc_reduce_min(bucket, candidate, mask);
    asc_duplicate(bucket, bucket, mask);
}

template <bool IS_INITIALIZE>
static __simd_callee__ inline void ds_accumulate_nan(
    __ubuf__ uint32_t* nan_lane_count, __ubuf__ bfloat16_t* values, uint32_t count) {
    vector_bool full_mask = asc_create_mask_b16(PAT_ALL);
    vector_bool acc_is_nan_mask = asc_create_mask_b16(PAT_ALLF);
    uint32_t remaining = count;
    auto* values_ptr = values;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += DS_NUM_BF16_PER_VEC) {
        vector_bool active_mask = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, values_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
        vector_bool is_nan_mask;
        asc_ne(is_nan_mask, value, value, active_mask);
        asc_or(acc_is_nan_mask, acc_is_nan_mask, is_nan_mask, full_mask);
    }
    vector_uint16_t nan_as_u16;
    asc_duplicate_scalar(nan_as_u16, uint16_t(1), acc_is_nan_mask);
    vector_uint32_t current_nan_lane_count;
    asc_reduce_sum(current_nan_lane_count, nan_as_u16, full_mask);
    if constexpr (!IS_INITIALIZE) {
        vector_uint32_t old_nan_lane_count;
        asc_loadalign(old_nan_lane_count, nan_lane_count);
        asc_add(current_nan_lane_count, current_nan_lane_count, old_nan_lane_count, full_mask);
    }
    asc_storealign_1st(nan_lane_count, current_nan_lane_count);
}

extern "C" [aicore] __attribute__((always_inline)) void ds_build_high_hist_vf(
    uint64_t high_hist_addr, uint64_t nan_addr, uint64_t values_addr,
    int32_t count_i, int32_t keep_count_i, int32_t is_init) {
    uint32_t count = static_cast<uint32_t>(count_i);
    uint32_t keep_count = static_cast<uint32_t>(keep_count_i);
    auto* histogram = reinterpret_cast<__ubuf__ uint16_t*>(high_hist_addr);
    auto* nan_ptr = reinterpret_cast<__ubuf__ uint32_t*>(nan_addr);
    auto* values = reinterpret_cast<__ubuf__ bfloat16_t*>(values_addr);
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    if (is_init) {
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
        ds_accumulate_nan<true>(nan_ptr, values, count);
    } else {
        asc_loadalign(hist_low, histogram);
        asc_loadalign(hist_high, histogram + 128);
        ds_accumulate_nan<false>(nan_ptr, values, count);
    }
    vector_uint8_t unused_prefix;
    ds_accumulate_histogram<true, true>(hist_low, hist_high, values, count, unused_prefix);
    asc_min_scalar(hist_low, hist_low, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min_scalar(hist_high, hist_high, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram + 128, hist_high, mask_u16);
}

extern "C" [aicore] __attribute__((always_inline)) void ds_select_candidates_vf(
    uint64_t data_addr, uint64_t low_id_addr, uint64_t high_id_addr,
    uint64_t high_hist_addr, uint64_t low_hist_addr, uint64_t threshold_addr,
    uint64_t state_addr, uint64_t temp_pos_addr, uint64_t stage_addr,
    int32_t keep_count_i, int32_t warmup_count_i, int32_t filter_count_i,
    int32_t filter_index_base_i, int32_t trigger_i, int32_t is_warmup, int32_t is_finalize) {
    uint32_t keep_count = static_cast<uint32_t>(keep_count_i);
    uint32_t warmup_count = static_cast<uint32_t>(warmup_count_i);
    uint32_t filter_count = static_cast<uint32_t>(filter_count_i);
    uint32_t filter_index_base = static_cast<uint32_t>(filter_index_base_i);
    uint32_t trigger = static_cast<uint32_t>(trigger_i);
    auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(data_addr);
    auto* low_id = reinterpret_cast<__ubuf__ uint16_t*>(low_id_addr);
    auto* high_id = reinterpret_cast<__ubuf__ uint16_t*>(high_id_addr);
    auto* high_hist = reinterpret_cast<__ubuf__ uint16_t*>(high_hist_addr);
    auto* low_hist = reinterpret_cast<__ubuf__ uint16_t*>(low_hist_addr);
    auto* threshold_ptr = reinterpret_cast<__ubuf__ uint16_t*>(threshold_addr);
    auto* state_ptr = reinterpret_cast<__ubuf__ uint32_t*>(state_addr);
    auto* temp_pos = reinterpret_cast<__ubuf__ uint16_t*>(temp_pos_addr);
    auto* filter_source = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_addr);
    auto* nan_ptr = state_ptr + 8;

    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    uint32_t source_count = warmup_count;
    if (!is_warmup) {
        source_count = state_ptr[0];
        const uint32_t destination_count = source_count;
        auto* index_low_output = low_id + destination_count;
        vector_store_unalign index_low_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t threshold_bits;
        asc_loadalign_brc(threshold_bits, threshold_ptr);
        auto* filter_source_ptr = filter_source;
        vector_uint16_t index_low0, index_low1, packed_low;
        asc_arange(reinterpret_cast<vector_int16_t&>(index_low0), static_cast<int16_t>(filter_index_base));
        asc_arange(reinterpret_cast<vector_int16_t&>(index_low1), static_cast<int16_t>(filter_index_base + DS_NUM_BF16_PER_VEC));
        uint32_t full_end = filter_count & ~(DS_NUM_BF16_PER_VEC - 1u);
        uint32_t offset_f = 0u;
        for (; offset_f + 2u * DS_NUM_BF16_PER_VEC <= full_end; offset_f += 2u * DS_NUM_BF16_PER_VEC) {
            vector_bfloat16_t v0, v1;
            vector_bool le0, le1, sel0, sel1;
            asc_loadalign_postupdate(v0, filter_source_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            asc_loadalign_postupdate(v1, filter_source_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            asc_le(le0, v0, reinterpret_cast<vector_bfloat16_t&>(threshold_bits), mask_u16);
            asc_le(le1, v1, reinterpret_cast<vector_bfloat16_t&>(threshold_bits), mask_u16);
            asc_not(sel0, le0, mask_u16);
            asc_not(sel1, le1, mask_u16);
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low0, sel0);
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low1, sel1);
            asc_add_scalar(index_low0, index_low0, static_cast<uint16_t>(2u * DS_NUM_BF16_PER_VEC), mask_u16);
            asc_add_scalar(index_low1, index_low1, static_cast<uint16_t>(2u * DS_NUM_BF16_PER_VEC), mask_u16);
        }
        if (offset_f < full_end) {
            vector_bfloat16_t value;
            vector_bool less_equal, selected;
            asc_loadalign_postupdate(value, filter_source_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            asc_le(less_equal, value, reinterpret_cast<vector_bfloat16_t&>(threshold_bits), mask_u16);
            asc_not(selected, less_equal, mask_u16);
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low0, selected);
            asc_add_scalar(index_low0, index_low0, static_cast<uint16_t>(DS_NUM_BF16_PER_VEC), mask_u16);
        }
        uint32_t filter_rem = filter_count - full_end;
        if (filter_rem != 0u) {
            vector_bool active = asc_update_mask_b16(filter_rem);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, filter_source_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            vector_bool less_equal, selected;
            asc_le(less_equal, value, reinterpret_cast<vector_bfloat16_t&>(threshold_bits), mask_u16);
            asc_not(selected, less_equal, mask_u16);
            asc_and(selected, selected, active, mask_u16);
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low0, selected);
        }
        asc_squeeze_and_storeunalign_finalize(index_low_output, index_low_state);
        asc_mem_bar(VST_VLD);
        auto* count_scratch = reinterpret_cast<__ubuf__ uint32_t*>(low_hist);
        asc_storealign_squeeze_status(count_scratch);
        asc_mem_bar(VST_LD);

        source_count = destination_count + count_scratch[0] / sizeof(uint16_t);
        uint32_t remaining = source_count - destination_count;
        vector_uint16_t base_lo_vec, index_high;
        asc_duplicate_scalar(base_lo_vec, static_cast<uint16_t>(filter_index_base), mask_u16);
        asc_duplicate_scalar(index_high, static_cast<uint16_t>(filter_index_base >> 16), mask_u16);

        auto* index_low_in_ptr = low_id + destination_count;
        auto* dest_value_out_ptr = data + destination_count;
        auto* dest_high_out_ptr = high_id + destination_count;
        uint32_t offset = destination_count;
        for (; remaining >= DS_NUM_BF16_PER_VEC;
             offset += DS_NUM_BF16_PER_VEC, remaining -= DS_NUM_BF16_PER_VEC) {
            vector_uint16_t current_index_low, local_pos;
            vector_bfloat16_t gathered_value;
            asc_loadalign_postupdate(current_index_low, index_low_in_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            asc_sub(local_pos, current_index_low, base_lo_vec, mask_u16);
            asc_gather(gathered_value, filter_source, local_pos, mask_u16);
            asc_storealign_postupdate(dest_value_out_ptr, gathered_value, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask_u16);
            asc_storealign_postupdate(dest_high_out_ptr, index_high, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask_u16);
        }
        if (remaining != 0) {
            uint32_t aligned_remaining = ds_aligned_u32(remaining, DS_ALIGN_ELEMS);
            vector_bool tail = asc_update_mask_b16(remaining);
            vector_bool aligned_tail = asc_update_mask_b16(aligned_remaining);
            vector_uint16_t current_index_low, local_pos, padding_value;
            vector_bfloat16_t gathered_value;
            asc_loadalign(current_index_low, low_id + offset);
            asc_sub(local_pos, current_index_low, base_lo_vec, tail);
            asc_gather(gathered_value, filter_source, local_pos, tail);
            asc_duplicate_scalar(padding_value, uint16_t(0xff80), mask_u16);
            asc_select(reinterpret_cast<vector_uint16_t&>(gathered_value),
                       reinterpret_cast<vector_uint16_t&>(gathered_value), padding_value, tail);
            asc_storealign(data + offset, gathered_value, aligned_tail);
            asc_storealign(high_id + offset, index_high, tail);
            source_count = ds_aligned_u32(source_count, DS_ALIGN_ELEMS);
        }
    }

    if (is_warmup || source_count > trigger || is_finalize) {
        if (!is_warmup)
            asc_mem_bar(VST_VLD);
        vector_uint16_t hist_low, hist_high;
        asc_loadalign(hist_low, high_hist);
        asc_loadalign(hist_high, high_hist + 128);
        if (!is_warmup) {
            const uint32_t histogram_begin = ds_aligned_u32(keep_count, DS_ALIGN_ELEMS);
            if (source_count > histogram_begin) {
                vector_uint8_t unused_prefix;
                ds_accumulate_histogram<true, true>(
                    hist_low, hist_high, data + histogram_begin,
                    source_count - histogram_begin, unused_prefix);
                ds_accumulate_nan<false>(nan_ptr, data + histogram_begin, source_count - histogram_begin);
                asc_min_scalar(hist_low, hist_low, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_min_scalar(hist_high, hist_high, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_storealign(high_hist, hist_low, mask_u16);
                asc_storealign(high_hist + 128, hist_high, mask_u16);
            }
        }

        vector_uint16_t rank, high_bucket;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        ds_find_bucket(high_bucket, hist_low, hist_high, rank);

        vector_uint16_t previous_count, zero, one, lane_mask, scratch, bucket_lane;
        asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
        asc_duplicate_scalar(one, uint16_t(1), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(127), mask_u16);
        asc_add_scalar(bucket_lane, high_bucket, uint16_t(-1), mask_u16);
        asc_and(bucket_lane, bucket_lane, lane_mask, mask_u16);
        vector_bool bucket_condition;
        asc_le_scalar(bucket_condition, high_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        previous_count = asc_gather(scratch, bucket_lane);
        asc_eq_scalar(bucket_condition, high_bucket, uint16_t(0), mask_u16);
        asc_select(previous_count, zero, previous_count, bucket_condition);
        asc_sub(rank, rank, previous_count, mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xff), mask_u16);
        asc_sub(high_bucket, scratch, high_bucket, mask_u16);

        vector_uint8_t high_prefix, unused_high_byte;
        asc_deintlv(high_prefix, unused_high_byte,
                    reinterpret_cast<vector_uint8_t&>(high_bucket),
                    reinterpret_cast<vector_uint8_t&>(high_bucket));
        asc_xor(hist_low, hist_low, hist_low, mask_u16);
        asc_xor(hist_high, hist_high, hist_high, mask_u16);
        ds_accumulate_histogram<false, false>(hist_low, hist_high, data, source_count, high_prefix);

        vector_uint16_t low_bucket, threshold_key, high_bucket_count;
        asc_duplicate_highest(high_bucket_count, hist_high, mask_u16);
        asc_sub(rank, high_bucket_count, rank, mask_u16);
        asc_add(rank, rank, one, mask_u16);
        ds_find_bucket(low_bucket, hist_low, hist_high, rank);

        vector_uint16_t pivot_low_count, greater_count, equal_limit;
        asc_and(bucket_lane, low_bucket, lane_mask, mask_u16);
        asc_lt_scalar(bucket_condition, low_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        pivot_low_count = asc_gather(scratch, bucket_lane);

        asc_sub(rank, high_bucket_count, pivot_low_count, mask_u16);
        asc_add(greater_count, previous_count, rank, mask_u16);
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        asc_sub(equal_limit, rank, greater_count, mask_u16);

        asc_shiftleft_scalar(threshold_key, high_bucket, int16_t(8), mask_u16);
        asc_or(threshold_key, threshold_key, low_bucket, mask_u16);
        asc_ge_scalar(bucket_condition, high_bucket, uint16_t(0x80), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(0x8000), mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xffff), mask_u16);
        asc_select(scratch, lane_mask, scratch, bucket_condition);
        asc_xor(threshold_key, threshold_key, scratch, mask_u16);
        asc_storealign_1st(threshold_ptr, threshold_key);

        vector_bool threshold_negative;
        asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_key), int16_t(0), mask_u16);
        vector_uint16_t compare_mask, negative_compare_mask;
        asc_duplicate_scalar(compare_mask, uint16_t(0), mask_u16);
        asc_duplicate_scalar(negative_compare_mask, uint16_t(0x7fff), mask_u16);
        asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
        vector_uint16_t threshold_compare;
        asc_xor(threshold_compare, threshold_key, compare_mask, mask_u16);

        vector_uint16_t equal_seen = zero;
        auto* position_output = temp_pos;
        vector_store_unalign position_state;
        asc_squeeze_and_storeunalign_init();
        uint32_t remaining = source_count;
        auto* source_value_ptr = data;
        vector_uint16_t position;
        asc_arange(reinterpret_cast<vector_int16_t&>(position), static_cast<int16_t>(0));
        #pragma unroll 1
        for (uint32_t offset = 0; offset < source_count; offset += DS_NUM_BF16_PER_VEC) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, source_value_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            vector_uint16_t value_compare;
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool is_greater, is_equal;
            asc_gt(is_greater, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_eq(is_equal, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            vector_uint16_t equal_prefix = zero;
            asc_unsqueeze(equal_prefix, is_equal);
            vadd(equal_prefix, equal_prefix, one, is_equal, MODE_MERGING);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u16);
            vector_bool take_equal, selected;
            asc_ge(take_equal, equal_limit, equal_prefix, is_equal);
            asc_or(selected, is_greater, take_equal, active);
            vector_uint16_t packed_position;
            asc_squeeze_and_storeunalign(position_output, packed_position, position_state, position, selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u16);
            asc_add_scalar(position, position, static_cast<uint16_t>(DS_NUM_BF16_PER_VEC), mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(position_output, position_state);
        asc_mem_bar(VST_VLD);

        remaining = keep_count;
        vector_uint16_t index_high;
        if (is_warmup) {
            asc_duplicate_scalar(index_high, uint16_t(0), mask_u16);
        }
        auto* temp_pos_ptr = temp_pos;
        auto* keep_val_ptr = data;
        auto* keep_low_ptr = low_id;
        auto* keep_high_ptr = high_id;
        for (uint32_t offset = 0; offset < keep_count; offset += DS_NUM_BF16_PER_VEC) {
            vector_bool mask = asc_update_mask_b16(remaining);
            vector_uint16_t idx_pos;
            asc_loadalign_postupdate(idx_pos, temp_pos_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            vector_bfloat16_t value;
            asc_gather(value, data, idx_pos, mask);
            asc_storealign_postupdate(keep_val_ptr, value, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask_u16);
            if (!is_warmup) {
                index_high = asc_gather(high_id, idx_pos, mask);
                idx_pos = asc_gather(low_id, idx_pos, mask);
            }
            asc_storealign_postupdate(keep_low_ptr, idx_pos, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask_u16);
            asc_storealign_postupdate(keep_high_ptr, index_high, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask_u16);
        }
        asc_mem_bar(VST_VLD);
        source_count = ds_aligned_u32(keep_count, DS_ALIGN_ELEMS);
    }
    state_ptr[0] = source_count;
}

extern "C" [aicore] __attribute__((always_inline)) void ds_prepare_short_row_vf(
    uint64_t stage_addr, uint64_t data_addr, uint64_t out_idx_addr,
    uint64_t nan_addr, int32_t valid_count_i, int32_t topk_i, int32_t return_value) {
    uint32_t valid_count = static_cast<uint32_t>(valid_count_i);
    uint32_t topk = static_cast<uint32_t>(topk_i);
    auto* stage = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_addr);
    auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(data_addr);
    auto* out_idx = reinterpret_cast<__ubuf__ int32_t*>(out_idx_addr);
    auto* nan_ptr = reinterpret_cast<__ubuf__ uint32_t*>(nan_addr);
    vector_bool full_mask = asc_create_mask_b16(PAT_ALL);
    ds_accumulate_nan<true>(nan_ptr, stage, valid_count);
    if (return_value) {
        auto* src_ptr = stage;
        auto* dst_ptr = data;
        vector_uint16_t index;
        vector_bfloat16_t fill_vec;
        asc_arange(reinterpret_cast<vector_int16_t&>(index), int16_t(0));
        asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(fill_vec), uint16_t(0xff80));
        #pragma unroll 1
        for (uint32_t offset = 0; offset < topk; offset += DS_NUM_BF16_PER_VEC) {
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, src_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
            vector_bool need_fill;
            asc_ge_scalar(need_fill, index, static_cast<uint16_t>(valid_count), full_mask);
            asc_add_scalar(index, index, static_cast<uint16_t>(DS_NUM_BF16_PER_VEC), full_mask);
            asc_select(value, fill_vec, value, need_fill);
            asc_storealign_postupdate(dst_ptr, value, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), full_mask);
        }
    }
    vector_bool full_mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index_lane, fill_idx_vec;
    asc_arange(index_lane, int32_t(0));
    asc_duplicate_scalar(fill_idx_vec, int32_t(-1), full_mask_b32);
    auto* dst_idx_ptr = out_idx;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += DS_NUM_U32_PER_VEC) {
        vector_int32_t index;
        vector_bool need_fill;
        asc_ge_scalar(need_fill, index_lane, static_cast<int32_t>(valid_count), full_mask_b32);
        asc_select(index, fill_idx_vec, index_lane, need_fill);
        asc_add_scalar(index_lane, index_lane, static_cast<int32_t>(DS_NUM_U32_PER_VEC), full_mask_b32);
        asc_storealign_postupdate(dst_idx_ptr, index, static_cast<int32_t>(DS_NUM_U32_PER_VEC), full_mask_b32);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void ds_restore_index_vf(
    uint64_t low_id_addr, uint64_t high_id_addr, uint64_t page_map_addr,
    uint64_t out_idx_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    constexpr int16_t PAGE_ID_HIGH_SHIFT = 16 - DS_SHUFFLE_PAGE_BITS;
    auto* index_low_ptr = reinterpret_cast<__ubuf__ uint16_t*>(low_id_addr);
    auto* index_high_ptr = reinterpret_cast<__ubuf__ uint16_t*>(high_id_addr);
    auto* shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(page_map_addr);
    auto* destination = reinterpret_cast<__ubuf__ int32_t*>(out_idx_addr);
    vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask_b16_false = asc_create_mask_b16(PAT_ALLF);
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += DS_NUM_BF16_PER_VEC) {
        vector_bool mask = asc_update_mask_b16(remaining);
        vector_uint16_t index_low, index_high;
        asc_loadalign_postupdate(index_low, index_low_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));
        asc_loadalign_postupdate(index_high, index_high_ptr, static_cast<int32_t>(DS_NUM_BF16_PER_VEC));

        vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
        asc_shiftright_scalar(page_in_low, index_low, static_cast<int16_t>(DS_SHUFFLE_PAGE_BITS), mask);
        asc_shiftleft_scalar(page_from_high, index_high, PAGE_ID_HIGH_SHIFT, mask);
        asc_or(virtual_page_id, page_from_high, page_in_low, mask);
        physical_page_id = asc_gather(shuffle_page_ids, virtual_page_id, mask);
        asc_shiftleft_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);
        asc_shiftright_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);

        vector_uint16_t zero, offset0, offset1, base0, base1;
        asc_duplicate_scalar(zero, uint16_t(0), mask);
        asc_intlv(offset0, offset1, index_low, zero);
        asc_intlv(base0, base1, physical_page_id, zero);

        vector_uint32_t result0, result1;
        asc_shiftleft_scalar(result0, reinterpret_cast<vector_uint32_t&>(base0), int16_t(7), mask_b32);
        asc_shiftleft_scalar(result1, reinterpret_cast<vector_uint32_t&>(base1), int16_t(7), mask_b32);
        asc_add(result0, result0, reinterpret_cast<vector_uint32_t&>(offset0), mask_b32);
        asc_add(result1, result1, reinterpret_cast<vector_uint32_t&>(offset1), mask_b32);

        vector_bool mask0, mask1;
        asc_intlv_b16(mask0, mask1, mask, mask_b16_false);
        asc_storealign(destination + offset, reinterpret_cast<vector_int32_t&>(result0), mask0);
        asc_storealign(destination + offset + 64, reinterpret_cast<vector_int32_t&>(result1), mask1);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void ds_get_sorted_value_vf(
    uint64_t src_val_addr, uint64_t dst_val_addr, uint64_t perm_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    auto* source_value = reinterpret_cast<__ubuf__ bfloat16_t*>(src_val_addr);
    auto* destination_value = reinterpret_cast<__ubuf__ bfloat16_t*>(dst_val_addr);
    auto* permutation_ptr = reinterpret_cast<__ubuf__ uint16_t*>(perm_addr);
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += DS_NUM_BF16_PER_VEC) {
        vector_bool mask = asc_update_mask_b16(remaining);
        vector_uint16_t position, unused_high_half;
        asc_loadalign_deintlv_postupdate(position, unused_high_half, permutation_ptr, 2 * DS_NUM_BF16_PER_VEC);
        vector_bfloat16_t value;
        asc_gather(value, source_value, position, mask);
        asc_storealign_postupdate(destination_value, value, static_cast<int32_t>(DS_NUM_BF16_PER_VEC), mask);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void ds_fill_nan_sentinel_vf(
    uint64_t dst_addr, int32_t count_i) {
    uint32_t count = static_cast<uint32_t>(count_i);
    auto* destination = reinterpret_cast<__ubuf__ int32_t*>(dst_addr);
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t sentinel;
    asc_duplicate_scalar(sentinel, int32_t(0x3F3F3F3F), mask);
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += DS_NUM_U32_PER_VEC) {
        vector_bool active_mask = asc_update_mask_b32(remaining);
        asc_storealign_postupdate(destination, sentinel, static_cast<int32_t>(DS_NUM_U32_PER_VEC), active_mask);
    }
}
"""

_DEEPSELECT_SORT_C = r"""
#include <cstdint>
#include <c_api/asc_simd.h>
#include <adv_api/sort/sort.h>
#include <kernel_operator.h>

extern "C" [aicore] __attribute__((always_inline)) void ds_sort_indices(
    uint64_t src_addr, uint64_t dst_addr, uint64_t perm_addr, uint64_t tmp_addr, int32_t k_i) {
    uint32_t k = static_cast<uint32_t>(k_i);
    AscendC::LocalTensor<int32_t> src(AscendC::TPosition::VECCALC, static_cast<uint32_t>(src_addr), k);
    AscendC::LocalTensor<int32_t> dst(AscendC::TPosition::VECCALC, static_cast<uint32_t>(dst_addr), k);
    AscendC::LocalTensor<uint32_t> perm(AscendC::TPosition::VECCALC, static_cast<uint32_t>(perm_addr), k);
    AscendC::LocalTensor<uint8_t> tmp(AscendC::TPosition::VECCALC, static_cast<uint32_t>(tmp_addr), 512 + 11 * k);
    AscendC::Sort<int32_t, true, AscendC::DEFAULT_SORT_CONFIG>(dst, perm, src, tmp, k);
}

/*
 * Candidate fast path (width <= 65536, no value output, no index restore):
 * the k element ids are reconstructed as uint16 (id < width fits 16 bits),
 * radix sorted with the value-only AscendC::Sort<uint16_t> (2 byte-rounds
 * instead of the int32 path's 4 rounds + permutation bookkeeping), then
 * widened and stored ascending. Output is identical to
 * ds_restore_index_vf + ds_sort_indices.
 */
extern "C" [aicore] __attribute__((always_inline)) void ds_restore_u16_vf(
    uint64_t low_id_addr, uint64_t high_id_addr, uint64_t page_map_addr,
    uint64_t src16_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    constexpr int16_t PAGE_ID_HIGH_SHIFT = 16 - 11;
    constexpr int32_t VEC = 128;
    auto* index_low_ptr = reinterpret_cast<__ubuf__ uint16_t*>(low_id_addr);
    auto* index_high_ptr = reinterpret_cast<__ubuf__ uint16_t*>(high_id_addr);
    auto* shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(page_map_addr);
    auto* src16 = reinterpret_cast<__ubuf__ uint16_t*>(src16_addr);

    vector_bool mask_b16_false = asc_create_mask_b16(PAT_ALLF);
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += VEC) {
        vector_bool mask = asc_update_mask_b16(remaining);
        vector_uint16_t index_low, index_high;
        asc_loadalign_postupdate(index_low, index_low_ptr, VEC);
        asc_loadalign_postupdate(index_high, index_high_ptr, VEC);

        vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
        asc_shiftright_scalar(page_in_low, index_low, int16_t(11), mask);
        asc_shiftleft_scalar(page_from_high, index_high, PAGE_ID_HIGH_SHIFT, mask);
        asc_or(virtual_page_id, page_from_high, page_in_low, mask);
        physical_page_id = asc_gather(shuffle_page_ids, virtual_page_id, mask);
        asc_shiftleft_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);
        asc_shiftright_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);

        vector_uint16_t id;
        asc_shiftleft_scalar(id, physical_page_id, int16_t(7), mask);
        asc_add(id, id, index_low, mask);
        asc_storealign_postupdate(src16, id, VEC, mask);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void ds_sort_u16(
    uint64_t src16_addr, uint64_t dst16_addr, uint64_t tmp_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    __ubuf__ uint8_t* scratch = reinterpret_cast<__ubuf__ uint8_t*>(tmp_addr);
    AscendC::LocalTensor<uint16_t> src_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(src16_addr)), topk);
    AscendC::LocalTensor<uint16_t> dst_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst16_addr)), topk);
    AscendC::LocalTensor<uint8_t> tmp_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(scratch)), 512 + 9 * topk);
    AscendC::Sort<uint16_t, true, AscendC::DEFAULT_SORT_CONFIG>(dst_t, src_t, tmp_t, topk);
}

extern "C" [aicore] __attribute__((always_inline)) void ds_widen_u16_vf(
    uint64_t dst16_addr, uint64_t out_idx_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    constexpr int32_t VEC = 128;
    auto* dst16 = reinterpret_cast<__ubuf__ uint16_t*>(dst16_addr);
    auto* destination = reinterpret_cast<__ubuf__ int32_t*>(out_idx_addr);
    vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask_b16_false = asc_create_mask_b16(PAT_ALLF);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), asc_create_mask_b16(PAT_ALL));
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += VEC) {
        vector_bool mask = asc_update_mask_b16(remaining);
        vector_uint16_t id;
        asc_loadalign_postupdate(id, dst16, VEC);
        vector_uint16_t inter0, inter1;
        asc_intlv(inter0, inter1, id, zero);
        vector_bool mask0, mask1;
        asc_intlv_b16(mask0, mask1, mask, mask_b16_false);
        asc_storealign(destination + offset, reinterpret_cast<vector_int32_t&>(inter0), mask0);
        asc_storealign(destination + offset + 64, reinterpret_cast<vector_int32_t&>(inter1), mask1);
    }
}

/*
 * Pillar E1: Fused restore + asc_scatter bitmap sort + widen for unique block IDs
 * (valid <= 16384, no value output, no index restore). Replaces ds_restore_u16_vf +
 * AscendC::Sort<uint16_t> + ds_widen_u16_vf + 3 pipe_barrier(ALL) calls in one VF.
 */
extern "C" [aicore] __attribute__((always_inline)) void ds_restore_bitmap_sort_vf(
    uint64_t low_id_addr, uint64_t high_id_addr, uint64_t page_map_addr,
    uint64_t dst32_addr, uint64_t mark_addr, uint64_t tmp16_addr,
    int32_t topk_i, int32_t valid_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    uint32_t valid = static_cast<uint32_t>(valid_i);
    constexpr int16_t PAGE_ID_HIGH_SHIFT = 16 - 11;
    constexpr int32_t VEC = 128;
    auto* index_low_ptr = reinterpret_cast<__ubuf__ uint16_t*>(low_id_addr);
    auto* index_high_ptr = reinterpret_cast<__ubuf__ uint16_t*>(high_id_addr);
    auto* shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(page_map_addr);
    auto* dst32 = reinterpret_cast<__ubuf__ int32_t*>(dst32_addr);
    auto* mark = reinterpret_cast<__ubuf__ uint16_t*>(mark_addr);
    auto* tmp16 = reinterpret_cast<__ubuf__ uint16_t*>(tmp16_addr);

    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask_b16_false = asc_create_mask_b16(PAT_ALLF);
    vector_uint16_t zero, one;
    asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
    asc_duplicate_scalar(one, uint16_t(1), mask_u16);

    // 1. Zero mark[0..valid-1] (2x unrolled)
    auto* mp = mark;
    uint32_t w_aligned = (valid + 127u) & ~127u;
    uint32_t off = 0u;
    for (; off + 256u <= w_aligned; off += 256u) {
        asc_storealign_postupdate(mp, zero, VEC, mask_u16);
        asc_storealign_postupdate(mp, zero, VEC, mask_u16);
    }
    if (off < w_aligned) {
        asc_storealign_postupdate(mp, zero, VEC, mask_u16);
    }
    asc_mem_bar(VST_VLD);

    // 2. Restore physical block IDs and scatter 1 directly into mark[id]
    uint32_t rem = topk;
    for (uint32_t offset = 0; offset < topk; offset += VEC) {
        vector_bool mask = asc_update_mask_b16(rem);
        vector_uint16_t index_low, index_high;
        asc_loadalign_postupdate(index_low, index_low_ptr, VEC);
        asc_loadalign_postupdate(index_high, index_high_ptr, VEC);

        vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
        asc_shiftright_scalar(page_in_low, index_low, int16_t(11), mask);
        asc_shiftleft_scalar(page_from_high, index_high, PAGE_ID_HIGH_SHIFT, mask);
        asc_or(virtual_page_id, page_from_high, page_in_low, mask);
        physical_page_id = asc_gather(shuffle_page_ids, virtual_page_id, mask);
        asc_shiftleft_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);
        asc_shiftright_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);

        vector_uint16_t id;
        asc_shiftleft_scalar(id, physical_page_id, int16_t(7), mask);
        asc_add(id, id, index_low, mask);
        asc_scatter(mark, one, id, mask);
    }
    asc_mem_bar(VST_VLD);

    // 3. Sweep mark[0..valid-1] ascending and squeeze into tmp16 (2x unrolled)
    auto* out16 = tmp16;
    vector_store_unalign st;
    asc_squeeze_and_storeunalign_init();
    vector_uint16_t idx0, idx1, packed;
    asc_arange(reinterpret_cast<vector_int16_t&>(idx0), int16_t(0));
    asc_arange(reinterpret_cast<vector_int16_t&>(idx1), int16_t(128));
    auto* rp = mark;
    uint32_t full_end = valid & ~127u;
    uint32_t o2 = 0u;
    for (; o2 + 256u <= full_end; o2 += 256u) {
        vector_uint16_t m0, m1;
        vector_bool s0, s1;
        asc_loadalign_postupdate(m0, rp, VEC);
        asc_loadalign_postupdate(m1, rp, VEC);
        asc_ne_scalar(s0, m0, uint16_t(0), mask_u16);
        asc_ne_scalar(s1, m1, uint16_t(0), mask_u16);
        asc_squeeze_and_storeunalign(out16, packed, st, idx0, s0);
        asc_squeeze_and_storeunalign(out16, packed, st, idx1, s1);
        asc_add_scalar(idx0, idx0, uint16_t(256), mask_u16);
        asc_add_scalar(idx1, idx1, uint16_t(256), mask_u16);
    }
    if (o2 < full_end) {
        vector_uint16_t m0;
        vector_bool s0;
        asc_loadalign_postupdate(m0, rp, VEC);
        asc_ne_scalar(s0, m0, uint16_t(0), mask_u16);
        asc_squeeze_and_storeunalign(out16, packed, st, idx0, s0);
        asc_add_scalar(idx0, idx0, uint16_t(128), mask_u16);
    }
    uint32_t tail_rem = valid - full_end;
    if (tail_rem != 0u) {
        vector_bool active = asc_update_mask_b16(tail_rem);
        vector_uint16_t m0;
        vector_bool s0;
        asc_loadalign_postupdate(m0, rp, VEC);
        asc_ne_scalar(s0, m0, uint16_t(0), active);
        asc_squeeze_and_storeunalign(out16, packed, st, idx0, s0);
    }
    asc_squeeze_and_storeunalign_finalize(out16, st);
    asc_mem_bar(VST_VLD);

    // 4. Widen sorted uint16 tmp16[0..topk-1] -> int32 dst32[0..topk-1]
    auto* tp = tmp16;
    uint32_t wrem = topk;
    for (uint32_t i = 0; i < topk; i += VEC) {
        vector_bool mask = asc_update_mask_b16(wrem);
        vector_uint16_t id, inter0, inter1;
        asc_loadalign_postupdate(id, tp, VEC);
        asc_intlv(inter0, inter1, id, zero);
        vector_bool m0, m1;
        asc_intlv_b16(m0, m1, mask, mask_b16_false);
        asc_storealign(dst32 + i, reinterpret_cast<vector_int32_t&>(inter0), m0);
        asc_storealign(dst32 + i + 64, reinterpret_cast<vector_int32_t&>(inter1), m1);
    }
}

/*
 * Pillar E2: 17-bit token TopK sort (k == 512, width <= 131072).
 * Restores both full int32 indices and low-16-bit keys, runs 2-round uint16
 * radix sort with permutation, then partitions bit-16 in registers and gathers
 * sorted indices + optional bf16 values in one VF. Bit-identical to 4-round int32 sort.
 */
extern "C" [aicore] __attribute__((always_inline)) void ds_restore_index_lo16_vf(
    uint64_t low_id_addr, uint64_t high_id_addr, uint64_t page_map_addr,
    uint64_t out_idx_addr, uint64_t out_lo16_addr, int32_t topk_i) {
    uint32_t topk = static_cast<uint32_t>(topk_i);
    constexpr int16_t PAGE_ID_HIGH_SHIFT = 16 - 11;
    constexpr int32_t VEC = 128;
    auto* index_low_ptr = reinterpret_cast<__ubuf__ uint16_t*>(low_id_addr);
    auto* index_high_ptr = reinterpret_cast<__ubuf__ uint16_t*>(high_id_addr);
    auto* shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(page_map_addr);
    auto* destination = reinterpret_cast<__ubuf__ int32_t*>(out_idx_addr);
    auto* lo16_out = reinterpret_cast<__ubuf__ uint16_t*>(out_lo16_addr);
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
    for (uint32_t offset = 0; offset < topk; offset += VEC) {
        vector_uint16_t index_low, index_high;
        asc_loadalign_postupdate(index_low, index_low_ptr, VEC);
        asc_loadalign_postupdate(index_high, index_high_ptr, VEC);

        vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
        asc_shiftright_scalar(page_in_low, index_low, int16_t(11), mask_u16);
        asc_shiftleft_scalar(page_from_high, index_high, PAGE_ID_HIGH_SHIFT, mask_u16);
        asc_or(virtual_page_id, page_from_high, page_in_low, mask_u16);
        physical_page_id = asc_gather(shuffle_page_ids, virtual_page_id, mask_u16);
        asc_shiftleft_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask_u16);
        asc_shiftright_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask_u16);

        vector_uint16_t offset0, offset1, base0, base1;
        asc_intlv(offset0, offset1, index_low, zero);
        asc_intlv(base0, base1, physical_page_id, zero);

        vector_uint32_t result0, result1;
        asc_shiftleft_scalar(result0, reinterpret_cast<vector_uint32_t&>(base0), int16_t(7), mask_b32);
        asc_shiftleft_scalar(result1, reinterpret_cast<vector_uint32_t&>(base1), int16_t(7), mask_b32);
        asc_add(result0, result0, reinterpret_cast<vector_uint32_t&>(offset0), mask_b32);
        asc_add(result1, result1, reinterpret_cast<vector_uint32_t&>(offset1), mask_b32);

        asc_storealign(destination + offset, reinterpret_cast<vector_int32_t&>(result0), mask_b32);
        asc_storealign(destination + offset + 64, reinterpret_cast<vector_int32_t&>(result1), mask_b32);

        vector_uint16_t lo16, hi16_unused;
        asc_deintlv(lo16, hi16_unused,
                    reinterpret_cast<vector_uint16_t&>(result0),
                    reinterpret_cast<vector_uint16_t&>(result1));
        asc_storealign_postupdate(lo16_out, lo16, VEC, mask_u16);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void ds_sort_u16_with_perm(
    uint64_t lo16_addr, uint64_t dst16_addr, uint64_t perm_addr, uint64_t tmp_addr, int32_t k_i) {
    uint32_t k = static_cast<uint32_t>(k_i);
    AscendC::LocalTensor<uint16_t> src_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lo16_addr)), k);
    AscendC::LocalTensor<uint16_t> dst_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst16_addr)), k);
    AscendC::LocalTensor<uint32_t> perm_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(perm_addr)), k);
    AscendC::LocalTensor<uint8_t> tmp_t(
        AscendC::TPosition::VECCALC, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(tmp_addr)), 512 + 11 * k);
    AscendC::Sort<uint16_t, true, AscendC::DEFAULT_SORT_CONFIG>(dst_t, perm_t, src_t, tmp_t, k);
}

extern "C" [aicore] __attribute__((always_inline)) void ds_split_bit16_512_vf(
    uint64_t orig32_addr, uint64_t src_val_addr, uint64_t perm32_addr,
    uint64_t dst32_addr, uint64_t dst_val_addr, uint64_t tmp16_addr, int32_t return_value) {
    auto* orig32 = reinterpret_cast<__ubuf__ int32_t*>(orig32_addr);
    auto* orig16 = reinterpret_cast<__ubuf__ uint16_t*>(orig32_addr);
    auto* src_val = reinterpret_cast<__ubuf__ bfloat16_t*>(src_val_addr);
    auto* pin = reinterpret_cast<__ubuf__ uint16_t*>(perm32_addr);
    auto* dst32 = reinterpret_cast<__ubuf__ int32_t*>(dst32_addr);
    auto* dst_val = reinterpret_cast<__ubuf__ bfloat16_t*>(dst_val_addr);
    auto* final_perm = reinterpret_cast<__ubuf__ uint16_t*>(tmp16_addr);

    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, uint16_t(0), mask_u16);

    auto* p_out = final_perm;
    vector_store_unalign st;
    asc_squeeze_and_storeunalign_init();
    vector_uint16_t pos0, pos1, pos2, pos3, unused, hi_idx, hi0, hi1, hi2, hi3, packed;
    vector_bool is_lo0, is_lo1, is_lo2, is_lo3, is_hi0, is_hi1, is_hi2, is_hi3;
    asc_loadalign_deintlv_postupdate(pos0, unused, pin, 256);
    asc_loadalign_deintlv_postupdate(pos1, unused, pin, 256);
    asc_loadalign_deintlv_postupdate(pos2, unused, pin, 256);
    asc_loadalign_deintlv_postupdate(pos3, unused, pin, 256);
    asc_shiftleft_scalar(hi_idx, pos0, int16_t(1), mask_u16); asc_add_scalar(hi_idx, hi_idx, uint16_t(1), mask_u16); hi0 = asc_gather(orig16, hi_idx, mask_u16);
    asc_shiftleft_scalar(hi_idx, pos1, int16_t(1), mask_u16); asc_add_scalar(hi_idx, hi_idx, uint16_t(1), mask_u16); hi1 = asc_gather(orig16, hi_idx, mask_u16);
    asc_shiftleft_scalar(hi_idx, pos2, int16_t(1), mask_u16); asc_add_scalar(hi_idx, hi_idx, uint16_t(1), mask_u16); hi2 = asc_gather(orig16, hi_idx, mask_u16);
    asc_shiftleft_scalar(hi_idx, pos3, int16_t(1), mask_u16); asc_add_scalar(hi_idx, hi_idx, uint16_t(1), mask_u16); hi3 = asc_gather(orig16, hi_idx, mask_u16);
    asc_eq_scalar(is_lo0, hi0, uint16_t(0), mask_u16);
    asc_eq_scalar(is_lo1, hi1, uint16_t(0), mask_u16);
    asc_eq_scalar(is_lo2, hi2, uint16_t(0), mask_u16);
    asc_eq_scalar(is_lo3, hi3, uint16_t(0), mask_u16);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos0, is_lo0);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos1, is_lo1);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos2, is_lo2);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos3, is_lo3);
    asc_not(is_hi0, is_lo0, mask_u16);
    asc_not(is_hi1, is_lo1, mask_u16);
    asc_not(is_hi2, is_lo2, mask_u16);
    asc_not(is_hi3, is_lo3, mask_u16);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos0, is_hi0);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos1, is_hi1);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos2, is_hi2);
    asc_squeeze_and_storeunalign(p_out, packed, st, pos3, is_hi3);
    asc_squeeze_and_storeunalign_finalize(p_out, st);
    asc_mem_bar(VST_VLD);

    auto* fp = final_perm;
    auto* dv = dst_val;
    for (uint32_t i = 0; i < 512u; i += 128u) {
        vector_uint16_t pos, p32_0, p32_1;
        asc_loadalign_postupdate(pos, fp, 128);
        if (return_value) {
            vector_bfloat16_t val;
            asc_gather(val, src_val, pos, mask_u16);
            asc_storealign_postupdate(dv, val, 128, mask_u16);
        }
        asc_intlv(p32_0, p32_1, pos, zero16);
        vector_int32_t idx0, idx1;
        asc_gather(idx0, orig32, reinterpret_cast<vector_uint32_t&>(p32_0), mask_b32);
        asc_gather(idx1, orig32, reinterpret_cast<vector_uint32_t&>(p32_1), mask_b32);
        asc_storealign(dst32 + i, idx0, mask_b32);
        asc_storealign(dst32 + i + 64, idx1, mask_b32);
    }
}
"""


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_build_high_hist_vf")
def _ds_build_high_hist_vf(
    high_hist: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    nan_ptr: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    values: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    count: tla.Int32,
    keep_count: tla.Int32,
    is_init: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_select_candidates_vf")
def _ds_select_candidates_vf(
    data: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    low_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_hist: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    low_hist: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    threshold_ptr: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_ptr: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    temp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    stage: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    keep_count: tla.Int32,
    warmup_count: tla.Int32,
    filter_count: tla.Int32,
    filter_index_base: tla.Int32,
    trigger: tla.Int32,
    is_warmup: tla.Int32,
    is_finalize: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_prepare_short_row_vf")
def _ds_prepare_short_row_vf(
    stage: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    data: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    nan_ptr: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    valid_count: tla.Int32,
    topk: tla.Int32,
    return_value: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_restore_index_vf")
def _ds_restore_index_vf(
    low_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    page_map: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_get_sorted_value_vf")
def _ds_get_sorted_value_vf(
    src_val: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst_val: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    perm: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SIMD_C, name="ds_fill_nan_sentinel_vf")
def _ds_fill_nan_sentinel_vf(
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    count: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_sort_indices")
def _ds_sort_indices(
    src: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    perm: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    tmp: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    k: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_restore_u16_vf")
def _ds_restore_u16_vf(
    low_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    page_map: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    src16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_sort_u16")
def _ds_sort_u16(
    src16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    tmp: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_widen_u16_vf")
def _ds_widen_u16_vf(
    dst16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_restore_bitmap_sort_vf")
def _ds_restore_bitmap_sort_vf(
    low_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    page_map: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    mark: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    tmp16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    topk: tla.Int32,
    valid: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_restore_index_lo16_vf")
def _ds_restore_index_lo16_vf(
    low_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    high_id: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    page_map: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out_idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    out_lo16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    topk: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_sort_u16_with_perm")
def _ds_sort_u16_with_perm(
    lo16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    perm: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    tmp: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    k: tla.Int32,
) -> None: ...


@tla.extern(source=_DEEPSELECT_SORT_C, name="ds_split_bit16_512_vf")
def _ds_split_bit16_512_vf(
    orig32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    src_val: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    perm32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    dst32: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    dst_val: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    tmp16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    return_value: tla.Int32,
) -> None: ...


@tla.jit
def _window(pointer, size):
    return tla.make_tensor(pointer, tla.make_layout(tla.make_shape(size), tla.make_stride(1)))


@tla.jit
def _view(arena, offset, size, dtype):
    return _window(tla.recast_ptr(arena + offset, dtype=dtype), size)


@tla.jit
def _load(dst, src, count, capacity):
    layout = tla.make_layout(tla.make_shape(capacity), tla.make_stride(1), origin_shape=tla.make_shape(count))
    tla.copy(
        tla.make_tensor(dst, layout),
        tla.make_tensor(src, layout),
        cache_policy=tla.params.CachePolicy.DISABLE,
    )


@tla.jit
def _page_range(logical, length, pages, seed0, seed1, warm):
    start = logical * _PAGE
    count = min(_PAGE, length - start)
    if pages > warm:
        tail = ((length - _PAGE + 127) // 128) * 128
        if logical == warm - 1:
            start = tail
            count = length - tail
        elif logical == pages - 1:
            start = (pages - 2) * _PAGE
            count = tail - start
        else:
            n = pages - 2
            slot = logical
            if logical >= warm:
                slot = slot - 1
            a = (slot * 65537 + seed0) % n
            a = (seed1 + n - a) % n
            start = ((a * 65521 + seed1) % n) * _PAGE
            count = tla.Int32(_PAGE)
    return start, count


@tla.jit
def _load_full(dst, src):
    layout = tla.make_layout(tla.make_shape(_PAGE), tla.make_stride(1), origin_shape=tla.make_shape(_PAGE))
    tla.copy(
        tla.make_tensor(dst, layout),
        tla.make_tensor(src, layout),
        cache_policy=tla.params.CachePolicy.DISABLE,
    )


@tla.jit
def _issue_block_fast(logits, page_map, staging, offset, cur_p, delta_p, n_perm, block, free, full):
    # Pillar D: Zero-division affine recurrence for all non-final blocks (8 full pages, 0 hw divs).
    tla.wait_flag(free)
    p = cur_p
    for page in tla.range_constexpr(8):
        _load_full(staging.ptr + page * _PAGE, logits.ptr + offset + (p * _PAGE).to(tla.Int64))
        page_map[(block + 1) * 8 + page] = (p * 16).to(tla.Int16)
        p = p + delta_p
        if p >= n_perm:
            p = p - n_perm
    tla.set_flag(full)
    return p


@tla.jit
def _issue_block_tail(logits, page_map, staging, offset, valid, pages, seed0, seed1, warm, block, free, full):
    tla.wait_flag(free)
    for page in tla.range(8):
        logical = warm + block * 8 + page
        if logical < pages:
            start, n = _page_range(logical, valid, pages, seed0, seed1, warm)
            _load(staging.ptr + page * _PAGE, logits.ptr + offset + start.to(tla.Int64), n, _PAGE)
            page_map[(block + 1) * 8 + page] = (start // 128).to(tla.Int16)
    tla.set_flag(full)


@tla.jit
def _issue_block(
    logits,
    page_map,
    staging,
    offset,
    valid,
    pages,
    seed0,
    seed1,
    warm,
    block,
    scan_blocks,
    cur_p,
    delta_p,
    n_perm,
    free,
    full,
):
    next_p = cur_p
    if block + 1 < scan_blocks:
        next_p = _issue_block_fast(logits, page_map, staging, offset, cur_p, delta_p, n_perm, block, free, full)
    else:
        _issue_block_tail(logits, page_map, staging, offset, valid, pages, seed0, seed1, warm, block, free, full)
    return next_p


@tla.jit
def _consume_block(
    data,
    low_id,
    high_id,
    staging,
    high_hist,
    low_hist,
    threshold,
    state,
    temp_pos,
    count,
    block,
    scan_blocks,
    free,
    full,
    trigger,
    k,
):
    tla.wait_flag(full)
    is_final = tla.Int32(0)
    if block + 1 == scan_blocks:
        is_final = tla.Int32(1)
    with tla.vec.func(mode="simd"):
        _ds_select_candidates_vf(
            data.ptr,
            low_id.ptr,
            high_id.ptr,
            high_hist.ptr,
            low_hist.ptr,
            threshold.ptr,
            state.ptr,
            temp_pos.ptr,
            staging.ptr,
            tla.Int32(k),
            tla.Int32(0),
            count,
            (block + 1) * _TILE,
            trigger,
            tla.Int32(0),
            is_final,
        )
    tla.set_flag(free)


@tla.jit
def _writeback(
    data,
    low_id,
    high_id,
    page_map,
    overlay,
    indices,
    values,
    index_map,
    nan,
    row,
    offset,
    valid,
    pages,
    warm,
    k,
    width,
    return_value,
    sorted_index,
    restore,
    page_map_ready,
    nan_ready,
    output_ready,
    output_done,
):
    source = _view(overlay, 0, k, tla.Int32)
    sorted_idx = _view(overlay, k * 4, k, tla.Int32)
    perm = _view(overlay, 2 * k * 4, k, tla.Int32)
    sort_tmp = overlay + 3 * k * 4
    out_data_sorted = _window(tla.recast_ptr(high_id.ptr, dtype=tla.Int16), k)

    did_sort = tla.Int32(0)
    if valid > k:
        tla.set_flag(page_map_ready)
        tla.wait_flag(page_map_ready)
        if tla.const_expr(sorted_index and not return_value and not restore and width <= 16384):
            # Pillar E1: Fused asc_scatter bitmap sort for unique IDs in [0, valid-1], valid <= 16384.
            if pages > warm:
                with tla.vec.func(mode="simd"):
                    _ds_restore_bitmap_sort_vf(
                        low_id.ptr,
                        high_id.ptr,
                        page_map.ptr,
                        sorted_idx.ptr,
                        tla.recast_ptr(overlay + 16384, dtype=tla.Int16),
                        tla.recast_ptr(overlay, dtype=tla.Int16),
                        tla.Int32(k),
                        valid,
                    )
                did_sort = tla.Int32(1)
            else:
                with tla.vec.func(mode="simd"):
                    _ds_restore_index_vf(low_id.ptr, high_id.ptr, page_map.ptr, source.ptr, tla.Int32(k))
        elif tla.const_expr(sorted_index and not return_value and not restore and width <= 65536):
            if pages > warm:
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    _ds_restore_u16_vf(
                        low_id.ptr, high_id.ptr, page_map.ptr, tla.recast_ptr(sort_tmp, dtype=tla.Int16), tla.Int32(k)
                    )
                _ds_sort_u16(
                    tla.recast_ptr(sort_tmp, dtype=tla.Int16),
                    tla.recast_ptr(sort_tmp + 2 * k, dtype=tla.Int16),
                    sort_tmp + 4 * k,
                    tla.Int32(k),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    _ds_widen_u16_vf(tla.recast_ptr(sort_tmp + 2 * k, dtype=tla.Int16), sorted_idx.ptr, tla.Int32(k))
                did_sort = tla.Int32(1)
            else:
                with tla.vec.func(mode="simd"):
                    _ds_restore_index_vf(low_id.ptr, high_id.ptr, page_map.ptr, source.ptr, tla.Int32(k))
        elif tla.const_expr(sorted_index and not restore and k == 512 and width <= 131072):
            # Pillar E2: 17-bit token TopK sort (2-round uint16 radix + register bit-16 partition).
            if pages > warm:
                lo16_ptr = tla.recast_ptr(sort_tmp, dtype=tla.Int16)
                dst16_ptr = tla.recast_ptr(sort_tmp + 1024, dtype=tla.Int16)
                radix_tmp = sort_tmp + 2048
                with tla.vec.func(mode="simd"):
                    _ds_restore_index_lo16_vf(
                        low_id.ptr, high_id.ptr, page_map.ptr, source.ptr, lo16_ptr, tla.Int32(512)
                    )
                tla.pipe_barrier(tla.pipes.ALL)
                _ds_sort_u16_with_perm(lo16_ptr, dst16_ptr, perm.ptr, radix_tmp, tla.Int32(512))
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    _ds_split_bit16_512_vf(
                        source.ptr,
                        data.ptr,
                        perm.ptr,
                        sorted_idx.ptr,
                        out_data_sorted.ptr,
                        lo16_ptr,
                        tla.Int32(1) if tla.const_expr(return_value) else tla.Int32(0),
                    )
                did_sort = tla.Int32(1)
            else:
                with tla.vec.func(mode="simd"):
                    _ds_restore_index_vf(low_id.ptr, high_id.ptr, page_map.ptr, source.ptr, tla.Int32(k))
        else:
            with tla.vec.func(mode="simd"):
                _ds_restore_index_vf(low_id.ptr, high_id.ptr, page_map.ptr, source.ptr, tla.Int32(k))
            if tla.const_expr(sorted_index):
                if pages > warm:
                    tla.pipe_barrier(tla.pipes.ALL)
                    _ds_sort_indices(source.ptr, sorted_idx.ptr, perm.ptr, sort_tmp, tla.Int32(k))
                    tla.pipe_barrier(tla.pipes.ALL)
                    did_sort = tla.Int32(1)
                    if tla.const_expr(return_value):
                        with tla.vec.func(mode="simd"):
                            _ds_get_sorted_value_vf(data.ptr, out_data_sorted.ptr, perm.ptr, tla.Int32(k))

    if tla.const_expr(restore == 2):
        cache = _view(overlay, 49152, 2048, tla.Int32)
        loaded = tla.flag("blocks_loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=5)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(cache, _window(index_map.ptr + row * 2048, 2048))
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simt", thread_block_dim=256):
            tid, _, _ = tla.arch.thread_idx()
            for i in tla.range(tid, min(valid, k), 256):
                if did_sort != 0:
                    pos = sorted_idx[i].to(tla.Int32)
                    sorted_idx[i] = cache[pos >> 3].to(tla.Int32) * 8 + (pos & 7)
                else:
                    local = source[i].to(tla.Int32)
                    source[i] = cache[local >> 3].to(tla.Int32) * 8 + (local & 7)
        tla.pipe_barrier(tla.pipes.ALL)
    elif tla.const_expr(restore == 1):
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for i in tla.range(tid, min(valid, k), _THREADS):
                if did_sort != 0:
                    sorted_idx[i] = index_map[offset + sorted_idx[i].to(tla.Int64)]
                else:
                    source[i] = index_map[offset + source[i].to(tla.Int64)]
        tla.pipe_barrier(tla.pipes.ALL)

    tla.set_flag(output_ready)
    tla.wait_flag(output_ready)
    dst = row.to(tla.Int64) * tla.Int64(k)
    if did_sort != 0:
        if tla.const_expr(return_value):
            tla.copy(_window(values.ptr + dst, k), out_data_sorted)
        tla.copy(_window(indices.ptr + dst, k), sorted_idx)
    else:
        if tla.const_expr(return_value):
            tla.copy(_window(values.ptr + dst, k), _window(data.ptr, k))
        tla.copy(_window(indices.ptr + dst, k), source)

    tla.set_flag(nan_ready)
    tla.wait_flag(nan_ready)
    if nan[0] != tla.Int32(0):
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            _ds_fill_nan_sentinel_vf(source.ptr, tla.Int32(k))
        tla.set_flag(output_ready)
        tla.wait_flag(output_ready)
        tla.copy(_window(indices.ptr + dst, k), source)

    tla.set_flag(output_done)
    tla.wait_flag(output_done)


@tla.kernel
def _finish(
    lengths: tla.Tensor,
    indices: tla.Tensor,
    values: tla.Tensor,
    index_map: tla.Tensor,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    k: tla.Constexpr[int],
    sorted_index: tla.Constexpr[bool],
    return_value: tla.Constexpr[bool],
    restore: tla.Constexpr[bool],
):
    arena = tla.allocate(6 * k, tla.UInt8, tla.AddressSpace.ub, 256)
    ids = _view(arena, 0, k, tla.Int32)
    bits = _view(arena, 4 * k, k, tla.Int16)
    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), tla.arch.block_num(), tla.arch.block_num()):
            valid = min(max(lengths[row], 0), width)
            dst = row.to(tla.Int64) * tla.Int64(k)
            src = row.to(tla.Int64) * tla.Int64(width)
            tla.copy(ids, _window(indices.ptr + dst, k))
            if tla.const_expr(return_value):
                tla.copy(bits, _window(values.ptr + dst, k))
            tla.pipe_barrier(tla.pipes.ALL)
            if ids[0] != _NAN_INDEX:
                if tla.const_expr(sorted_index):
                    if valid > (2 if k == 512 else 4) * _PAGE:
                        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
                            tid, _, _ = tla.arch.thread_idx()
                            for span in tla.range(1, 10 if k == 512 else 12):
                                for step in tla.range(span):
                                    delta = tla.Int32(1) << (span - 1 - step)
                                    for pair in tla.range(tid, k // 2, _THREADS):
                                        a = (pair // delta) * (2 * delta) + pair % delta
                                        b = a + delta
                                        left = ids[a]
                                        right = ids[b]
                                        ascending = (a >> span) % 2 == 0
                                        if (left > right and ascending) or (left < right and not ascending):
                                            ids[a] = right
                                            ids[b] = left
                                            if tla.const_expr(return_value):
                                                val = bits[a]
                                                bits[a] = bits[b]
                                                bits[b] = val
                                    tla.arch.sync_threads()
                        tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(restore):
                    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
                        tid, _, _ = tla.arch.thread_idx()
                        for i in tla.range(tid, min(valid, k), _THREADS):
                            ids[i] = index_map[src + ids[i].to(tla.Int64)]
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(_window(indices.ptr + dst, k), ids)
                if tla.const_expr(return_value):
                    tla.copy(_window(values.ptr + dst, k), bits)
                tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _run_select_row(
    arena,
    logits,
    lengths,
    indices,
    values,
    index_map,
    row,
    width: tla.Constexpr[int],
    k: tla.Constexpr[int],
    map_size: tla.Constexpr[int],
    stages: tla.Constexpr[int],
    return_value: tla.Constexpr[bool],
    sorted_index: tla.Constexpr[bool],
    restore: tla.Constexpr[int],
    free0,
    free1,
    free2,
    full0,
    full1,
    full2,
    sample_full,
    page_map_ready,
    nan_ready,
    output_ready,
    output_done,
):
    if tla.const_expr(k == 512):
        tier, warm, split, short_extra, long_extra = 512, 2, 32832, 4096, 1536
    else:
        tier, warm, split, short_extra, long_extra = 4096, 4, 10432, 2560, 3072
    capacity = tier + _TILE + max(short_extra, long_extra) + 256
    part = 2 * capacity
    metadata = 3 * part
    temp_bytes = ((k * 2 + 31) // 32) * 32
    overlay_offset = metadata + 1120 + temp_bytes + 2 * map_size

    data = _view(arena, 0, capacity, tla.Int16)
    low_id = _view(arena, part, capacity, tla.Int16)
    high_id = _view(arena, 2 * part, capacity, tla.Int16)
    high_hist = _view(arena, metadata, 256, tla.Int16)
    low_hist = _view(arena, metadata + 512, 256, tla.Int16)
    threshold = _view(arena, metadata + 1024, 16, tla.Int16)
    state = _view(arena, metadata + 1056, 16, tla.Int32)
    nan = _view(arena, metadata + 1088, 8, tla.Int32)
    temp_pos = _view(arena, metadata + 1120, temp_bytes // 2, tla.Int16)
    page_map = _view(arena, metadata + 1120 + temp_bytes, map_size, tla.Int16)
    overlay = arena + overlay_offset
    stage0 = _view(overlay, 0, _TILE, tla.Int16)
    stage1 = _view(overlay, _TILE * 2, _TILE, tla.Int16)
    stage2 = _view(overlay, _TILE * 4, _TILE, tla.Int16)

    valid = min(max(lengths[row], 0), width)
    offset = row.to(tla.Int64) * tla.Int64(width)
    pages = (valid + _PAGE - 1) // _PAGE
    if valid <= k:
        if valid > 0:
            _load(stage0.ptr, logits.ptr + offset, valid, k)
            tla.set_flag(sample_full)
            tla.wait_flag(sample_full)
        with tla.vec.func(mode="simd"):
            _ds_prepare_short_row_vf(
                stage0.ptr,
                data.ptr,
                tla.recast_ptr(overlay, dtype=tla.Int32),
                nan.ptr,
                valid,
                tla.Int32(k),
                tla.Int32(1) if tla.const_expr(return_value) else tla.Int32(0),
            )
    else:
        seed0 = logits[offset].to(tla.Int32) & 65535
        seed0 = seed0 ^ (valid % 65536)
        seed1 = logits[offset + tla.Int64(1)].to(tla.Int32) & 65535
        n_perm = max(pages - 2, 1)
        seed1 = (seed1 ^ (valid // 65536)) % n_perm
        # 1. Batch ALL warmup MTE2 page loads before waiting once.
        n_sample = tla.Int32(0)
        for sample in tla.range_constexpr(warm):
            if sample < pages:
                start, n = _page_range(tla.Int32(sample), valid, pages, seed0, seed1, warm)
                _load(data.ptr + sample * _PAGE, logits.ptr + offset + start.to(tla.Int64), n, _PAGE)
                page_map[sample] = (start // 128).to(tla.Int16)
                n_sample = n_sample + n
        tla.set_flag(sample_full)
        tla.wait_flag(sample_full)

        scan_blocks = (max(0, pages - warm) + 7) // 8
        # Precompute zero-division affine recurrence parameters ONCE per row!
        cur_p = tla.Int32(0)
        delta_p = tla.Int32(0)
        if scan_blocks > 1:
            a0 = ((warm - 1) * 65537 + seed0) % n_perm
            a0 = (seed1 + n_perm - a0) % n_perm
            cur_p = (a0 * 65521 + seed1) % n_perm
            step_a = 65537 % n_perm
            step_b = 65521 % n_perm
            delta_p = (n_perm - (step_a * step_b) % n_perm) % n_perm

        tla.set_flag(free0)
        if tla.const_expr(stages >= 2):
            tla.set_flag(free1)
        if tla.const_expr(stages == 3):
            tla.set_flag(free2)

        # 2. Pre-issue initial scan blocks into stage0 (and stage1 when stages == 3) so MTE2 overlaps warmup SIMD!
        if 0 < scan_blocks:
            cur_p = _issue_block(
                logits,
                page_map,
                stage0,
                offset,
                valid,
                pages,
                seed0,
                seed1,
                warm,
                tla.Int32(0),
                scan_blocks,
                cur_p,
                delta_p,
                n_perm,
                free0,
                full0,
            )
        if tla.const_expr(stages == 3):
            if 1 < scan_blocks:
                cur_p = _issue_block(
                    logits,
                    page_map,
                    stage1,
                    offset,
                    valid,
                    pages,
                    seed0,
                    seed1,
                    warm,
                    tla.Int32(1),
                    scan_blocks,
                    cur_p,
                    delta_p,
                    n_perm,
                    free1,
                    full1,
                )

        # 3. Single combined warmup high-hist + warmup candidate selection (separate SIMD VFs for UB barrier).
        with tla.vec.func(mode="simd"):
            _ds_build_high_hist_vf(high_hist.ptr, nan.ptr, data.ptr, n_sample, tla.Int32(k), tla.Int32(1))
        with tla.vec.func(mode="simd"):
            _ds_select_candidates_vf(
                data.ptr,
                low_id.ptr,
                high_id.ptr,
                high_hist.ptr,
                low_hist.ptr,
                threshold.ptr,
                state.ptr,
                temp_pos.ptr,
                stage0.ptr,
                tla.Int32(k),
                n_sample,
                tla.Int32(0),
                tla.Int32(0),
                tla.Int32(0),
                tla.Int32(1),
                tla.Int32(0),
            )

        trigger = tla.Int32(tier + short_extra)
        if valid > split:
            trigger = tla.Int32(tier + long_extra)

        # 4. True multi-stage pipelined scan loop: issue (block + lookahead) MTE2 before consuming (block) SIMD!
        lookahead = stages - 1
        for block in tla.range(scan_blocks):
            if tla.const_expr(stages >= 2):
                p_blk = block + lookahead
                if p_blk < scan_blocks:
                    if p_blk % stages == 0:
                        cur_p = _issue_block(
                            logits,
                            page_map,
                            stage0,
                            offset,
                            valid,
                            pages,
                            seed0,
                            seed1,
                            warm,
                            p_blk,
                            scan_blocks,
                            cur_p,
                            delta_p,
                            n_perm,
                            free0,
                            full0,
                        )
                    elif p_blk % stages == 1:
                        cur_p = _issue_block(
                            logits,
                            page_map,
                            stage1,
                            offset,
                            valid,
                            pages,
                            seed0,
                            seed1,
                            warm,
                            p_blk,
                            scan_blocks,
                            cur_p,
                            delta_p,
                            n_perm,
                            free1,
                            full1,
                        )
                    else:
                        if tla.const_expr(stages == 3):
                            cur_p = _issue_block(
                                logits,
                                page_map,
                                stage2,
                                offset,
                                valid,
                                pages,
                                seed0,
                                seed1,
                                warm,
                                p_blk,
                                scan_blocks,
                                cur_p,
                                delta_p,
                                n_perm,
                                free2,
                                full2,
                            )
            blk_cnt = tla.Int32(_TILE)
            if block + 1 == scan_blocks:
                blk_cnt = valid - n_sample - block * _TILE
            if block % stages == 0:
                _consume_block(
                    data,
                    low_id,
                    high_id,
                    stage0,
                    high_hist,
                    low_hist,
                    threshold,
                    state,
                    temp_pos,
                    blk_cnt,
                    block,
                    scan_blocks,
                    free0,
                    full0,
                    trigger,
                    k,
                )
            elif block % stages == 1:
                if tla.const_expr(stages >= 2):
                    _consume_block(
                        data,
                        low_id,
                        high_id,
                        stage1,
                        high_hist,
                        low_hist,
                        threshold,
                        state,
                        temp_pos,
                        blk_cnt,
                        block,
                        scan_blocks,
                        free1,
                        full1,
                        trigger,
                        k,
                    )
            else:
                if tla.const_expr(stages == 3):
                    _consume_block(
                        data,
                        low_id,
                        high_id,
                        stage2,
                        high_hist,
                        low_hist,
                        threshold,
                        state,
                        temp_pos,
                        blk_cnt,
                        block,
                        scan_blocks,
                        free2,
                        full2,
                        trigger,
                        k,
                    )
            if tla.const_expr(stages == 1):
                if block + 1 < scan_blocks:
                    cur_p = _issue_block(
                        logits,
                        page_map,
                        stage0,
                        offset,
                        valid,
                        pages,
                        seed0,
                        seed1,
                        warm,
                        block + 1,
                        scan_blocks,
                        cur_p,
                        delta_p,
                        n_perm,
                        free0,
                        full0,
                    )

        tla.wait_flag(free0)
        if tla.const_expr(stages >= 2):
            tla.wait_flag(free1)
        if tla.const_expr(stages == 3):
            tla.wait_flag(free2)

    _writeback(
        data,
        low_id,
        high_id,
        page_map,
        overlay,
        indices,
        values,
        index_map,
        nan,
        row,
        offset,
        valid,
        pages,
        warm,
        k,
        width,
        return_value,
        sorted_index,
        restore,
        page_map_ready,
        nan_ready,
        output_ready,
        output_done,
    )


def _select_ub_bytes(k, map_size, stages, width=0):
    tier = 512 if k == 512 else 4096
    max_extra = 4096 if k == 512 else 3072
    capacity = tier + _TILE + max_extra + 256
    part = 2 * capacity
    metadata = 3 * part
    temp_bytes = ((k * 2 + 31) // 32) * 32
    overlay_offset = metadata + 1120 + temp_bytes + 2 * map_size
    overlay_need = stages * _TILE * 2
    if width > 0 and width <= 16384:
        overlay_need = max(overlay_need, 16384 + 2 * ((width + 127) & ~127))
    return overlay_offset + overlay_need


@tla.kernel
def _select(
    logits: tla.Tensor,
    lengths: tla.Tensor,
    indices: tla.Tensor,
    values: tla.Tensor,
    index_map: tla.Tensor,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    k: tla.Constexpr[int],
    map_size: tla.Constexpr[int],
    return_value: tla.Constexpr[bool],
    sorted_index: tla.Constexpr[bool],
    restore: tla.Constexpr[int],
):
    stages = 2 if (k == 512 and restore) else _STAGES
    arena = tla.allocate(_select_ub_bytes(k, map_size, stages, width), tla.UInt8, tla.AddressSpace.ub, 32)

    free0 = tla.flag("stage0_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
    free1 = tla.flag("stage1_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    free2 = tla.flag("stage2_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
    full0 = tla.flag("stage0_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    full1 = tla.flag("stage1_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    full2 = tla.flag("stage2_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
    sample_full = tla.flag("sample_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=4)
    page_map_ready = tla.flag("page_map_ready", tla.pipes.SCALAR, tla.pipes.VECTOR, id=0)
    nan_ready = tla.flag("nan_ready", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
    output_ready = tla.flag("output_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    output_done = tla.flag("output_done", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)

    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), tla.arch.block_num(), tla.arch.block_num()):
            _run_select_row(
                arena,
                logits,
                lengths,
                indices,
                values,
                index_map,
                row,
                width,
                k,
                map_size,
                stages,
                return_value,
                sorted_index,
                restore,
                free0,
                free1,
                free2,
                full0,
                full1,
                full2,
                sample_full,
                page_map_ready,
                nan_ready,
                output_ready,
                output_done,
            )


@tla.kernel
def _select_dual(
    logits: tla.Tensor,
    visible: tla.Tensor,
    tok_indices: tla.Tensor,
    tok_values: tla.Tensor,
    block_scores: tla.Tensor,
    block_counts: tla.Tensor,
    blk_indices: tla.Tensor,
    num_rows: tla.Int32,
    width_tok: tla.Constexpr[int],
    k_tok: tla.Constexpr[int],
    map_tok: tla.Constexpr[int],
    stages_tok: tla.Constexpr[int],
    width_blk: tla.Constexpr[int],
    k_blk: tla.Constexpr[int],
    map_blk: tla.Constexpr[int],
    stages_blk: tla.Constexpr[int],
    return_value: tla.Constexpr[bool],
):
    ub_bytes = max(
        _select_ub_bytes(k_tok, map_tok, stages_tok, width_tok),
        _select_ub_bytes(k_blk, map_blk, stages_blk, width_blk),
    )
    arena = tla.allocate(ub_bytes, tla.UInt8, tla.AddressSpace.ub, 32)

    free0 = tla.flag("stage0_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
    free1 = tla.flag("stage1_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    free2 = tla.flag("stage2_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
    full0 = tla.flag("stage0_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    full1 = tla.flag("stage1_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    full2 = tla.flag("stage2_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
    sample_full = tla.flag("sample_full", tla.pipes.MTE2, tla.pipes.VECTOR, id=4)
    page_map_ready = tla.flag("page_map_ready", tla.pipes.SCALAR, tla.pipes.VECTOR, id=0)
    nan_ready = tla.flag("nan_ready", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
    output_ready = tla.flag("output_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    output_done = tla.flag("output_done", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)

    with tla.vector():
        p = tla.arch.block_idx()
        P = tla.arch.block_num()
        T = num_rows
        q_t = T // P
        r_t = T % P
        t_start = p * q_t + min(p, r_t)
        t_cnt = q_t + (tla.Int32(1) if p < r_t else tla.Int32(0))
        for ti in tla.range(t_start, t_start + t_cnt):
            _run_select_row(
                arena,
                logits,
                visible,
                tok_indices,
                tok_values,
                tok_indices,
                ti,
                width_tok,
                k_tok,
                map_tok,
                stages_tok,
                return_value,
                True,
                0,
                free0,
                free1,
                free2,
                full0,
                full1,
                full2,
                sample_full,
                page_map_ready,
                nan_ready,
                output_ready,
                output_done,
            )

        V = T + r_t
        base_b = V // P
        rem_b = V % P
        lo_n = P - r_t
        b_start = tla.Int32(0)
        b_cnt = tla.Int32(0)
        if p < r_t:
            extra_before = max(tla.Int32(0), min(lo_n + p, rem_b) - lo_n)
            b_start = p * (base_b - 1) + extra_before
            b_cnt = (base_b - 1) + (tla.Int32(1) if lo_n + p < rem_b else tla.Int32(0))
        else:
            hi_total = r_t * (base_b - 1) + max(tla.Int32(0), rem_b - lo_n)
            j = p - r_t
            b_start = hi_total + j * base_b + min(j, rem_b)
            b_cnt = base_b + (tla.Int32(1) if j < rem_b else tla.Int32(0))

        for bi in tla.range(b_start, b_start + b_cnt):
            _run_select_row(
                arena,
                block_scores,
                block_counts,
                blk_indices,
                block_scores,
                blk_indices,
                bi,
                width_blk,
                k_blk,
                map_blk,
                stages_blk,
                False,
                True,
                0,
                free0,
                free1,
                free2,
                full0,
                full1,
                full2,
                sample_full,
                page_map_ready,
                nan_ready,
                output_ready,
                output_done,
            )


@lru_cache(maxsize=32)
def _artifact(device, rows, width, k, return_value, sorted_index, restore):
    page_map = (((width + _PAGE - 1) // _PAGE + 8 + 15) // 16) * 16
    options = "--npu-arch 3510"
    if k == 512 and restore:
        options += " --cce-disable-asc-reserved-ubuf"
    artifact = tla.compile(
        _select,
        tla.make_fake_tensor(tla.Int16, rows * width, 1),
        tla.make_fake_tensor(tla.Int32, rows, 1),
        tla.make_fake_tensor(tla.Int32, rows * k, 1),
        tla.make_fake_tensor(tla.Int16, rows * k if return_value else 1, 1),
        tla.make_fake_tensor(tla.Int32, rows * (2048 if restore == 2 else width) if restore else 1, 1),
        rows,
        width,
        k,
        page_map,
        return_value,
        sorted_index,
        restore,
        options=options,
    )
    return bind_metadata_kernel(artifact, 5)


@lru_cache(maxsize=32)
def _finish_artifact(device, rows, width, k, sorted_index, return_value, restore):
    artifact = tla.compile(
        _finish,
        tla.make_fake_tensor(tla.Int32, rows, 1),
        tla.make_fake_tensor(tla.Int32, rows * k, 1),
        tla.make_fake_tensor(tla.Int16, rows * k if return_value else 1, 1),
        tla.make_fake_tensor(tla.Int32, rows * (2048 if restore == 2 else width) if restore else 1, 1),
        rows,
        width,
        k,
        sorted_index,
        return_value,
        restore,
        options="--npu-arch 3510",
    )
    return bind_metadata_kernel(artifact, 4)


def select_logits(
    logits,
    visible_lengths,
    *,
    topk=512,
    return_value=True,
    index_map=None,
    sorted_index=True,
    candidate_blocks=None,
    out_indices=None,
    out_values=None,
):
    """Return ``(indices, values)`` from the BF16 path.

    Cutoff ties follow *virtual scan order*, even with sorted output. If a
    visible NaN is detected, replace the index row with the reference's
    non-aborting sentinel; values on those rows should not be consumed.
    ``candidate_blocks`` optionally supplies 2048 eight-token block IDs per row.
    ``index_map``, when supplied, maps local indices after selection and sort.
    """
    import torch

    if type(topk) is not int or topk not in (512, 2048):
        raise ValueError("topk must be 512 or 2048")
    if type(return_value) is not bool or type(sorted_index) is not bool:
        raise ValueError("return_value and sorted_index must be bools")
    if logits.ndim != 2 or logits.dtype != torch.bfloat16 or not logits.is_contiguous():
        raise ValueError("logits must be contiguous BF16 [rows, width]")
    rows, width = logits.shape
    if width >= _MAX_WIDTH:
        raise ValueError("logits width must be less than 2 Mi elements")
    if visible_lengths.shape != (rows,) or visible_lengths.dtype != torch.int32 or not visible_lengths.is_contiguous():
        raise ValueError("visible_lengths must be contiguous int32 [rows]")
    device = logits.device
    if device.type != "npu" or visible_lengths.device != device:
        raise ValueError("logits and visible_lengths must be on the same NPU")
    restore = index_map is not None
    if restore and (
        index_map.shape != logits.shape
        or index_map.dtype != torch.int32
        or index_map.device != device
        or not index_map.is_contiguous()
    ):
        raise ValueError("index_map must be contiguous int32 with logits shape and device")
    if candidate_blocks is not None:
        if (
            restore
            or topk != 512
            or width != 16384
            or candidate_blocks.shape != (rows, 2048)
            or candidate_blocks.device != device
            or candidate_blocks.dtype != torch.int32
            or not candidate_blocks.is_contiguous()
        ):
            raise ValueError("expected int32 [rows, 2048] candidate blocks for TopK-512")
        index_map = candidate_blocks
        restore = 2
    if out_indices is not None:
        if (
            out_indices.shape != (rows, topk)
            or out_indices.dtype != torch.int32
            or out_indices.device != device
            or not out_indices.is_contiguous()
        ):
            raise ValueError("out_indices must be contiguous int32 [rows, topk] on the logits device")
        indices = out_indices
    if not width:
        if out_indices is None:
            indices = torch.full((rows, topk), -1, device=device, dtype=torch.int32)
        else:
            indices.fill_(-1)
        if return_value:
            if out_values is None:
                values = torch.full((rows, topk), float("-inf"), device=device, dtype=torch.bfloat16)
            else:
                if (
                    out_values.shape != (rows, topk)
                    or out_values.dtype != torch.bfloat16
                    or out_values.device != device
                    or not out_values.is_contiguous()
                ):
                    raise ValueError("out_values must be contiguous bfloat16 [rows, topk] on the logits device")
                out_values.fill_(float("-inf"))
                values = out_values
        else:
            values = None
        return indices, values
    if out_indices is None:
        indices = torch.empty((rows, topk), device=device, dtype=torch.int32)
    if return_value:
        if out_values is None:
            values = torch.empty((rows, topk), device=device, dtype=torch.bfloat16)
        else:
            if (
                out_values.shape != (rows, topk)
                or out_values.dtype != torch.bfloat16
                or out_values.device != device
                or not out_values.is_contiguous()
            ):
                raise ValueError("out_values must be contiguous bfloat16 [rows, topk] on the logits device")
            values = out_values
    else:
        values = None
    if rows:
        with metadata_device(device):
            launch = dict(block_num=rows, stream=metadata_stream(device))
            value_arg = values if return_value else logits
            map_arg = index_map if restore else indices
            page_slots = (((width + _PAGE - 1) // _PAGE + 8 + 15) // 16) * 16
            fused_finish = (not restore) or (topk == 512 and page_slots <= 128)
            artifact = _artifact(
                device,
                max(384, rows),
                width,
                topk,
                return_value,
                sorted_index and fused_finish,
                int(restore) if fused_finish else 0,
            )
            artifact(logits, visible_lengths, indices, value_arg, map_arg, **launch)
            if not fused_finish and (restore or (sorted_index and width > (2 if topk == 512 else 4) * _PAGE)):
                finish = _finish_artifact(device, max(384, rows), width, topk, sorted_index, return_value, restore)
                finish(visible_lengths, indices, value_arg, map_arg, **launch)
    return indices, values


@lru_cache(maxsize=32)
def _dual_artifact(device, width_tok, k_tok, width_blk, k_blk, return_value):
    map_tok = (((width_tok + _PAGE - 1) // _PAGE + 8 + 15) // 16) * 16
    map_blk = (((width_blk + _PAGE - 1) // _PAGE + 8 + 15) // 16) * 16
    stages_tok = 1 if width_tok <= 2 * _PAGE + _TILE else (2 if width_tok <= 2 * _PAGE + 2 * _TILE else 3)
    stages_blk = 1 if width_blk <= 4 * _PAGE + _TILE else (2 if width_blk <= 4 * _PAGE + 2 * _TILE else 3)
    extent = 4096
    artifact = tla.compile(
        _select_dual,
        tla.make_fake_tensor(tla.Int16, extent * width_tok, 1),
        tla.make_fake_tensor(tla.Int32, extent, 1),
        tla.make_fake_tensor(tla.Int32, extent * k_tok, 1),
        tla.make_fake_tensor(tla.Int16, extent * k_tok if return_value else 1, 1),
        tla.make_fake_tensor(tla.Int16, extent * width_blk, 1),
        tla.make_fake_tensor(tla.Int32, extent, 1),
        tla.make_fake_tensor(tla.Int32, extent * k_blk, 1),
        tla.Int32(extent),
        width_tok,
        k_tok,
        map_tok,
        stages_tok,
        width_blk,
        k_blk,
        map_blk,
        stages_blk,
        return_value,
        options="--npu-arch 3510",
    )
    return bind_metadata_kernel(artifact, 8)


def select_dual_logits(
    logits,
    visible,
    block_scores,
    block_counts,
    *,
    topk_tok=512,
    topk_blk=2048,
    return_value=True,
    out_indices=None,
    out_values=None,
    out_candidates=None,
):
    """Fused OR-LPT dual-stage TopK: runs token TopK and block TopK in one 64-AIV launch."""
    import torch

    rows, width_tok = logits.shape
    _, width_blk = block_scores.shape
    device = logits.device
    if (
        rows == 0
        or width_tok == 0
        or width_blk == 0
        or rows > 4096
        or width_tok >= _MAX_WIDTH
        or width_blk >= _MAX_WIDTH
    ):
        cands, _ = select_logits(
            block_scores, block_counts, topk=topk_blk, return_value=False, out_indices=out_candidates
        )
        idx, val = select_logits(
            logits, visible, topk=topk_tok, return_value=return_value, out_indices=out_indices, out_values=out_values
        )
        return idx, val, cands

    indices = (
        out_indices if out_indices is not None else torch.empty((rows, topk_tok), device=device, dtype=torch.int32)
    )
    values = (
        (out_values if out_values is not None else torch.empty((rows, topk_tok), device=device, dtype=torch.bfloat16))
        if return_value
        else None
    )
    candidates = (
        out_candidates
        if out_candidates is not None
        else torch.empty((rows, topk_blk), device=device, dtype=torch.int32)
    )

    aivs = 2 * int(torch.npu.get_device_properties(device).cube_core_num)
    grid = min(aivs, 2 * rows)
    with metadata_device(device):
        artifact = _dual_artifact(device, width_tok, topk_tok, width_blk, topk_blk, return_value)
        val_arg = values if return_value else logits
        artifact(
            logits,
            visible,
            indices,
            val_arg,
            block_scores,
            block_counts,
            candidates,
            rows,
            block_num=grid,
            stream=metadata_stream(device),
        )
    return indices, values, candidates
