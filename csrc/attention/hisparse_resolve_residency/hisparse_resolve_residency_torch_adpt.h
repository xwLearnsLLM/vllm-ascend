// SPDX-License-Identifier: Apache-2.0
#ifndef HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H
#define HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H

#include <ATen/ATen.h>
#include <dlfcn.h>
#include <climits>
#include <string>

#include <acl/acl_base_rt.h>
#include <tiling/platform/platform_ascendc.h>

#include "op_kernel/resolver_scratch.h"

namespace vllm_ascend::hisparse {

// Symbol lookup can search several OPP installations. Require the marker
// and both halves of the selected ACLNN entry to come from the same library.
inline bool resolver_has_marker(const char* marker_name)
{
    Dl_info marker{}, query{}, run{};
    auto lookup = [](const char* name, Dl_info& info) {
        void* addr = GetOpApiFuncAddr(name);
        return addr != nullptr && dladdr(addr, &info) != 0;
    };
    return lookup(marker_name, marker) &&
           lookup("aclnnHisparseResolveResidencyGetWorkspaceSize", query) &&
           lookup("aclnnHisparseResolveResidency", run) &&
           marker.dli_fbase == query.dli_fbase && marker.dli_fbase == run.dli_fbase;
}

inline bool resolver_supports_unified_plan()
{
    static const bool supported = resolver_has_marker("vllmAscendHisparseUnifiedV2");
    return supported;
}

inline bool is_arch22_soc()
{
    // Runtime SoC dispatch, the same pattern as the tiling stage; the only
    // registered non-arch22 target is the Ascend950 SIMT family.
    const char* socName = aclrtGetSocName();
    return (socName == nullptr) || (std::string(socName).find("Ascend950") == std::string::npos);
}

inline void validate_resolver_scratch(int64_t hot, int64_t union_rows)
{
    // Fail fast at workspace construction; the tiling stage enforces the same
    // platform-specific UB budget again at launch time. One body serves both
    // targets: the scratch formulas are constexpr and selected by the runtime
    // SoC name, exactly like the tiling dispatch.
    TORCH_CHECK(union_rows > 0 && union_rows <= hot && hot <= 32768,
                "HiSparse union must fit the hot cache and int16 LRU slots");
    uint64_t platform_ub_bytes = 0;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
    TORCH_CHECK(platform != nullptr, "HiSparse failed to query the target UB capacity");
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, platform_ub_bytes);
    const bool arch22 = is_arch22_soc();
    const uint64_t budget = arch22 ? resolver_arch22_ub_budget(platform_ub_bytes)
                                   : resolver_simt_ub_budget(platform_ub_bytes);
    TORCH_CHECK(budget != 0, "HiSparse platform UB does not cover the resolver reserve.");
    const uint64_t minimum_bytes = arch22 ? resolver_arch22_scratch_bytes(hot, union_rows + 1)
                                          : resolver_scratch_bytes(hot, union_rows + 1);
    TORCH_CHECK(minimum_bytes <= budget,
                "HiSparse hot_size=", hot, ", max_union_rows=", union_rows,
                " needs at least ", minimum_bytes,
                " UB bytes; the target allows ", budget,
                ". Lower device_buffer_size or speculative tokens.");
}

/**
 * Unified HiSparse residency resolution. All outputs are caller-owned and
 * mutated in place; the adapter maps the torch op arguments onto a shared
 * ACLNN wrapper signature (inputs, attributes, outputs). Invalidation runs as
 * the shared Triton kernel on every SoC, so it never reaches this aclnn wrapper.
 * - num_requests == 0: legacy Hash path on A5 (keys 0/2) or arch22 Legacy/Coop
 *   (keys 0/1).
 * - num_requests > 0: A5 fused multi-core planning path (keys 3..8) using
 *   cached_tokens and CANN-managed workspace. Valid entries in output and
 *   attention are compacted in place (non-overlap resolved is ignored), and
 *   active requests must map to disjoint state indices.
 */
template<bool kOverlap>
inline void resolve_impl(
    const at::Tensor &logical, const at::Tensor &hot_table,
    const std::optional<at::Tensor> &requests, const std::optional<at::Tensor> &states,
    const std::optional<at::Tensor> &source, const std::optional<at::Tensor> &resident,
    const std::optional<at::Tensor> &valid_rows, const at::Tensor &dgi,
    const at::Tensor &lru, const at::Tensor &output, const at::Tensor &resolved,
    const at::Tensor &errors, const std::optional<at::Tensor> &attention,
    const std::optional<at::Tensor> &counts, const std::optional<at::Tensor> &swap_host,
    const std::optional<at::Tensor> &swap_device, const std::optional<at::Tensor> &swap_counts,
    const std::optional<at::Tensor> &miss_mask, const std::optional<at::Tensor> &stats,
    int64_t host_rows, int64_t hot_block_size, int64_t source_block_size,
    int64_t resident_block_size, int64_t resident_null_block,
    int64_t attention_block_stride, int64_t union_rows, int64_t attention_capacity,
    const std::optional<at::Tensor> &cached_tokens, const std::optional<at::Tensor> &query_start_loc,
    const std::optional<at::Tensor> &seq_lens, const std::optional<at::Tensor> &slot_mapping,
    int64_t num_requests, int64_t hot_rows,
    const at::Tensor &copy_src, const at::Tensor &copy_dst, const at::Tensor &copy_counts,
    const at::Tensor &batch_resident)
{
    TORCH_CHECK(logical.dim() == 2, "HiSparse logical indices must be 2-D");
    const int64_t topk = logical.size(1);
    // EXEC_NPU_CMD binds arguments to non-const lvalue references, so every
    // argument must be a named local instead of a temporary.
    const at::Tensor requests_t = requests.value_or(at::Tensor());
    const at::Tensor states_t = states.value_or(at::Tensor());
    const at::Tensor source_t = source.value_or(at::Tensor());
    const at::Tensor resident_t = resident.value_or(at::Tensor());
    const at::Tensor valid_rows_t = valid_rows.value_or(at::Tensor());
    const at::Tensor query_start_loc_t = query_start_loc.value_or(at::Tensor());
    const at::Tensor seq_lens_t = seq_lens.value_or(at::Tensor());
    const at::Tensor slot_mapping_t = slot_mapping.value_or(at::Tensor());
    const at::Tensor attention_t = attention.value_or(at::Tensor());
    const at::Tensor counts_t = counts.value_or(at::Tensor());
    const at::Tensor swap_host_t = swap_host.value_or(at::Tensor());
    const at::Tensor swap_device_t = swap_device.value_or(at::Tensor());
    const at::Tensor swap_counts_t = swap_counts.value_or(at::Tensor());
    const at::Tensor miss_mask_t = miss_mask.value_or(at::Tensor());
    const at::Tensor stats_t = stats.value_or(at::Tensor());
    const at::Tensor cached_tokens_t = cached_tokens.value_or(at::Tensor());
    const int64_t logical_stride = logical.stride(0);
    const int64_t source_stride = source ? source->stride(0) : 0;
    const int64_t resident_stride = resident ? resident->stride(0) : 0;
    const int64_t hot_table_stride = hot_table.stride(0);
    const int64_t attention_stride = attention ? attention->stride(0) : topk;
    const int64_t counts_stride = counts ? counts->stride(0) : 1;
    const int64_t miss_mask_bytes = kOverlap ? kRefillPlanMode :
        static_cast<int64_t>(miss_mask.has_value() && miss_mask->element_size() == 1);
    const bool arch22 = is_arch22_soc();
    TORCH_CHECK(resolver_supports_unified_plan(),
                "Rebuild the HiSparse OPP to match the unified HisparseResolveResidency ABI");
    TORCH_CHECK(num_requests >= 0 && num_requests <= INT32_MAX,
                "HiSparse num_requests must be a non-negative int32");
    if constexpr (kOverlap) {
        const bool has_swap = swap_host_t.defined();
        TORCH_CHECK(has_swap == swap_device_t.defined() && has_swap == swap_counts_t.defined(),
                    "HiSparse overlap requires all three compact swap outputs together");
        TORCH_CHECK(!arch22 && attention_capacity > 0 && attention_t.defined() && !miss_mask_t.defined() &&
                    resolved.is_contiguous() && resolved.scalar_type() == at::kInt &&
                    resolved.dim() == 2 && resolved.size(0) == logical.size(0) &&
                    (is_overlap_bitmap_width(topk, resolved.size(1)) || is_gather_plan_width(topk, resolved.size(1))),
                    "HiSparse overlap requires A5 compact attention and a contiguous K + 8 bitmap plan or a gather plan");
    }
    if (num_requests > 0) {
        TORCH_CHECK(!arch22, "HiSparse fused multi-core planning requires Ascend 950");
        const auto device = logical.device();
        auto check_matrix = [device](const at::Tensor& matrix) {
            TORCH_CHECK(matrix.device() == device && matrix.scalar_type() == at::kInt && matrix.dim() == 2 &&
                            matrix.stride(1) == 1 && matrix.stride(0) >= matrix.size(1),
                        "HiSparse fused plan requires int32 matrix views with contiguous columns on one NPU");
        };
        auto check = [device](const at::Tensor& tensor, at::ScalarType dtype) {
            TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous(),
                        "Expected contiguous HiSparse fused plan buffer of type ", dtype, " on ", device);
        };
        TORCH_CHECK(cached_tokens.has_value() && query_start_loc.has_value() && requests.has_value() &&
                        states.has_value() && source.has_value(),
                    "HiSparse fused plan requires cached_tokens, query_start_loc, requests, states, and source tensors");
        TORCH_CHECK(!miss_mask.has_value(),
                    "HiSparse fused plan does not support miss_mask");
        if constexpr (kOverlap) {
            TORCH_CHECK(is_overlap_bitmap_width(topk, resolved.size(1)),
                        "HiSparse fused plan overlap requires a contiguous K + 8 bitmap plan");
        }
        for (const auto* matrix : {&logical, &source_t, &hot_table}) {
            check_matrix(*matrix);
        }
        if (resident_t.defined()) {
            check_matrix(resident_t);
        }
        if (attention_t.defined()) {
            check_matrix(attention_t);
            TORCH_CHECK(attention_t.sizes() == logical.sizes(), "Attention view must match logical TopK shape");
        }
        if (counts_t.defined()) {
            const bool valid_counts_layout =
                counts_t.device() == device && counts_t.scalar_type() == at::kInt && counts_t.stride(0) >= 1 &&
                ((counts_t.dim() == 1 && counts_t.size(0) >= logical.size(0)) ||
                 (counts_t.dim() == 2 && counts_t.size(0) >= logical.size(0) && counts_t.size(1) == 1 &&
                  counts_t.stride(1) == 1));
            TORCH_CHECK(valid_counts_layout, "HiSparse valid_counts must be int32 [rows] or [rows, 1] on ", device);
        }
        for (const auto* tensor :
             {&query_start_loc_t, &states_t, &requests_t, &dgi, &cached_tokens_t, &output, &errors}) {
            check(*tensor, at::kInt);
        }
        if (valid_rows_t.defined()) {
            check(valid_rows_t, at::kInt);
            TORCH_CHECK(valid_rows_t.numel() == 1, "HiSparse valid_rows must contain one int32 element");
        }
        check(lru, at::kShort);
        TORCH_CHECK(dgi.dim() == 2 && dgi.sizes() == cached_tokens_t.sizes() && dgi.sizes() == lru.sizes() &&
                        topk >= 1 && topk <= 2048 && dgi.size(1) >= topk && dgi.size(1) <= 32768,
                    "HiSparse fused plan requires 1 <= TopK <= 2048 and matching Hot state with TopK..32K slots");
        TORCH_CHECK(union_rows >= topk && union_rows <= dgi.size(1),
                    "HiSparse fused plan requires TopK <= union_rows <= Hot capacity");
        TORCH_CHECK(hot_block_size >= 1 && hot_block_size <= INT32_MAX &&
                        source_block_size == hot_block_size &&
                        (resident_t.defined()
                             ? (resident_block_size == hot_block_size)
                             : (resident_block_size == 0 || resident_block_size == hot_block_size)),
                    "HiSparse fused plan requires matching positive int32 block sizes");
        TORCH_CHECK(hot_rows >= hot_block_size && hot_rows <= INT32_MAX && hot_rows % hot_block_size == 0 &&
                        attention_block_stride >= hot_block_size && attention_block_stride <= INT32_MAX &&
                        (hot_rows / hot_block_size - 1) * attention_block_stride + hot_block_size - 1 <= INT32_MAX &&
                        (attention_capacity == 0 ||
                         (hot_rows / hot_block_size - 1) * attention_block_stride + hot_block_size - 1 <
                             attention_capacity),
                    "HiSparse fused plan requires valid int32-addressable Hot and Attention geometry");
        TORCH_CHECK(output.sizes() == logical.sizes(), "Physical output must match logical TopK shape");
        TORCH_CHECK(errors.dim() == 2 && errors.size(0) == logical.size(0) && errors.size(1) == 8,
                    "HiSparse errors buffer must have shape [rows, 8]");
        const bool has_swap = swap_host_t.defined();
        TORCH_CHECK(has_swap == swap_device_t.defined() && has_swap == swap_counts_t.defined(),
                    "All three compact HiSparse swap outputs must be provided together");
        if (has_swap) {
            check(swap_host_t, at::kInt);
            check(swap_device_t, at::kInt);
            check(swap_counts_t, at::kInt);
            TORCH_CHECK(swap_host_t.sizes() == logical.sizes() && swap_device_t.sizes() == logical.sizes() &&
                            swap_counts_t.dim() == 1 && swap_counts_t.size(0) == logical.size(0),
                        "HiSparse swap outputs must match TopK rows");
        }
        if (stats_t.defined()) {
            check(stats_t, at::kLong);
            TORCH_CHECK(stats_t.dim() == 1 && stats_t.size(0) == 2, "HiSparse stats must have shape [2]");
        }
        TORCH_CHECK(seq_lens_t.defined() == slot_mapping_t.defined(),
                    "Provide both seq_lens and slot_mapping");
        if (slot_mapping_t.defined()) {
            check(seq_lens_t, at::kInt);
            check(slot_mapping_t, slot_mapping_t.scalar_type() == at::kLong ? at::kLong : at::kInt);
        }
    }
    const bool may_alloc_coop_workspace =
        hot_block_size == 128 && source_block_size == 128 && resident_block_size == 128 &&
        resolver_coop_topk(topk) && resolver_coop_hot(dgi.size(1)) &&
        source.has_value() && resident.has_value() &&
        attention.has_value() && swap_host.has_value() && (!miss_mask || copy_src.defined()) &&
        resident_null_block >= 0 && resident_null_block < 16777216;
    if ((arch22 && (stats_t.defined() || may_alloc_coop_workspace)) || num_requests > 0) {
        // Submit queued side-stream waits before EXEC_NPU_CMD or arch22 stats reduction allocates graph temporaries.
        c10_npu::getCurrentNPUStream().stream();
    }
    EXEC_NPU_CMD(
        aclnnHisparseResolveResidency,
        logical, hot_table,
        requests_t, states_t,
        source_t, resident_t,
        valid_rows_t,
        query_start_loc_t, seq_lens_t, slot_mapping_t,
        host_rows, hot_block_size, source_block_size, resident_block_size,
        resident_null_block, attention_block_stride, union_rows, attention_capacity,
        logical_stride, source_stride,
        resident_stride, hot_table_stride,
        attention_stride, counts_stride,
        miss_mask_bytes, num_requests, hot_rows,
        dgi, lru, output, resolved, errors,
        attention_t, counts_t,
        swap_host_t, swap_device_t,
        swap_counts_t, miss_mask_t,
        stats_t, cached_tokens_t, copy_src, copy_dst, copy_counts, batch_resident);
    if (stats_t.defined() && arch22) {
        // arch22 DMA atomics cannot carry between the words of an INT64 counter.
        // Reduce per-request counts on the same stream, including during replay.
        stats_t.add_(errors.slice(1, 1, 3).sum(at::IntArrayRef{0}, false, at::kLong));
    }
}

template<bool kOverlap>
inline void resolve_residency(
    const at::Tensor &logical, const at::Tensor &hot_table,
    const std::optional<at::Tensor> &requests, const std::optional<at::Tensor> &states,
    const std::optional<at::Tensor> &source, const std::optional<at::Tensor> &resident,
    const std::optional<at::Tensor> &valid_rows, const at::Tensor &dgi,
    const at::Tensor &lru, const at::Tensor &output, const at::Tensor &resolved,
    const at::Tensor &errors, const std::optional<at::Tensor> &attention,
    const std::optional<at::Tensor> &counts, const std::optional<at::Tensor> &swap_host,
    const std::optional<at::Tensor> &swap_device, const std::optional<at::Tensor> &swap_counts,
    const std::optional<at::Tensor> &miss_mask, const std::optional<at::Tensor> &stats,
    int64_t host_rows, int64_t hot_block_size, int64_t source_block_size,
    int64_t resident_block_size, int64_t resident_null_block,
    int64_t attention_block_stride, int64_t union_rows, int64_t attention_capacity,
    const std::optional<at::Tensor> &cached_tokens, const std::optional<at::Tensor> &query_start_loc,
    const std::optional<at::Tensor> &seq_lens, const std::optional<at::Tensor> &slot_mapping,
    int64_t num_requests, int64_t hot_rows)
{
    resolve_impl<kOverlap>(logical, hot_table, requests, states, source, resident, valid_rows, dgi, lru, output,
        resolved, errors, attention, counts, swap_host, swap_device, swap_counts, miss_mask, stats, host_rows,
        hot_block_size, source_block_size, resident_block_size, resident_null_block, attention_block_stride,
        union_rows, attention_capacity, cached_tokens, query_start_loc, seq_lens, slot_mapping, num_requests,
        hot_rows, {}, {}, {}, {});
}

// The three old swap buffers and the attention buffer are scratch, never consumed by a follower.
// The caller owns all seven outputs, so capture and eager share exactly the same tensor contract.
inline void resolve_copy_sfa(
    const at::Tensor &logical, const at::Tensor &requests, const at::Tensor &states,
    const at::Tensor &source, const at::Tensor &resident, const at::Tensor &hot,
    const at::Tensor &starts, const at::Tensor &lengths, const at::Tensor &write_slots,
    const at::Tensor &dgi, const at::Tensor &lru, const std::optional<at::Tensor> &stats,
    const std::optional<at::Tensor> &cached_tokens, const at::Tensor &errors,
    const at::Tensor &work, const at::Tensor &swap_host, const at::Tensor &swap_device, const at::Tensor &swaps,
    const at::Tensor &src, const at::Tensor &dst, const at::Tensor &misses, const at::Tensor &copy_src,
    const at::Tensor &copy_dst, const at::Tensor &copies, const at::Tensor &batch_resident,
    int64_t host_rows, int64_t hot_rows, int64_t block, int64_t union_rows, int64_t resident_null,
    const std::optional<at::Tensor> &post_mask)
{
    const auto device = logical.device();
    auto matrix = [device](const at::Tensor &x) {
        return x.dim() == 2 && x.device() == device && x.scalar_type() == at::kInt &&
               x.stride(1) == 1 && x.stride(0) >= x.size(1) && x.size(1) > 0;
    };
    TORCH_CHECK(matrix(logical) && logical.size(1) == 2048 && matrix(hot) && matrix(source) && matrix(resident),
                "Copy-SFA expects int32 TopK-2048 and page tables with dense columns");
    const int64_t t = logical.size(0), b = source.size(0);
    auto check = [device](const at::Tensor &x, at::IntArrayRef shape, at::ScalarType dtype = at::kInt) {
        TORCH_CHECK(x.device() == device && x.scalar_type() == dtype && x.sizes() == shape && x.is_contiguous(),
                    "Invalid Copy-SFA resolver tensor, expected contiguous ", dtype, " ", shape, " on ", device);
    };
    TORCH_CHECK(b > 0 && t > 0 && b <= t && t <= b * 16 && hot.size(0) == b && block >= 1 && block <= 4096 &&
                !(block & (block - 1)) && dgi.dim() == 2 && dgi.size(1) >= union_rows && union_rows >= 2048 &&
                dgi.size(1) <= 32768 && hot.size(1) * block >= dgi.size(1) && resident.size(0) == dgi.size(0) &&
                host_rows > 0 && hot_rows > 0 && host_rows <= INT32_MAX && hot_rows <= INT32_MAX &&
                hot_rows % block == 0 && host_rows % block == 0, "Invalid Copy-SFA request or cache geometry");
    check(dgi, dgi.sizes());
    check(lru, dgi.sizes(), at::kShort);
    if (stats) check(*stats, {2}, at::kLong);
    if (cached_tokens) check(*cached_tokens, dgi.sizes());
    check(requests, {t});
    check(states, {b});
    check(starts, {b + 1});
    check(lengths, {b});
    check(write_slots, {t}, write_slots.scalar_type() == at::kLong ? at::kLong : at::kInt);
    check(errors, {t, 8});
    for (const auto *scratch : {&work, &swap_host, &swap_device}) check(*scratch, {t, 2048});
    check(swaps, {t});
    for (const auto *x : {&src, &dst}) check(*x, {t, 1, 2048});
    check(misses, {t});
    for (const auto *x : {&copy_src, &copy_dst}) check(*x, {b, 1, 32768});
    check(copies, {b});
    check(batch_resident, {b, resident.size(1)});
    if (post_mask) {
        TORCH_CHECK(is_arch22_soc() && !cached_tokens && block == 128 && resolver_coop_hot(dgi.size(1)) &&
                        resolver_has_marker("aclnnHisparsePostResolve"),
                    "Deferred Copy-SFA requires an A3 resolver with PostResolve");
        check(*post_mask, {b, 8 + dgi.size(1) / 32});
    }
    resolve_impl<false>(logical, hot, requests, states, source, resident, starts.slice(0, b, b + 1),
        dgi, lru, dst.squeeze(1), src.squeeze(1), errors, work, misses, swap_host, swap_device, swaps,
        post_mask, stats, host_rows, block, block, block, resident_null, block, union_rows, 0,
        cached_tokens, starts, lengths, write_slots, cached_tokens ? b : 0, hot_rows,
        copy_src.squeeze(1), copy_dst.squeeze(1), copies, batch_resident);
}

inline void post_resolve(const at::Tensor &mask, const at::Tensor &src, const at::Tensor &dst,
                         const at::Tensor &counts, const at::Tensor &source,
                         const at::Tensor &tags, const at::Tensor &lru)
{
    TORCH_CHECK(tags.dim() == 2 && tags.size(0) > 0 && resolver_coop_hot(tags.size(1)) &&
                    mask.dim() == 2 && mask.size(0) > 0 && mask.size(1) == 8 + tags.size(1) / 32 &&
                    lru.sizes() == tags.sizes() && source.dim() == 2 && source.size(0) == mask.size(0),
                "Invalid A3 post-resolve state");
    for (const auto *t : {&mask, &src, &dst, &counts, &source, &tags, &lru}) {
        TORCH_CHECK(t->device() == tags.device() && t->scalar_type() == (t == &lru ? at::kShort : at::kInt) &&
                        (t == &source || t->is_contiguous()), "Invalid A3 post-resolve tensor");
    }
    const auto table = source.contiguous();
    EXEC_NPU_CMD(aclnnHisparsePostResolve, mask, src, dst, counts, table, tags, lru);
}

}  // namespace vllm_ascend::hisparse

#endif  // HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H
