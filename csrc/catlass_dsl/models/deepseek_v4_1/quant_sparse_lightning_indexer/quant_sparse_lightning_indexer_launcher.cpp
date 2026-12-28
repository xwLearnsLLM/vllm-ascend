// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.

// Host-side binding for the fused paged Decode schedule. The Python compiler
// checks the flat kernel ABI before exposing a handle to these entry points.
#include <array>
#include <cstdint>

#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace {
using at::Tensor;
using Word = std::uintptr_t;
constexpr int kCapacity = 2048;
constexpr int kWidth = 16384;
constexpr int kHeads = 32;
constexpr int kPage = 128;
constexpr int kTopK = 512;

Word address(const Tensor& t)
{
    return reinterpret_cast<Word>(t.data_ptr());
}

template <size_t N>
void submit(Word handle, int grid, aclrtStream stream, std::array<Word, N> args)
{
    static_assert(sizeof(Word) == 8);
    TORCH_CHECK(handle && grid > 0, "Invalid QSLI kernel or grid");
    auto status = aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(handle), grid, stream, nullptr,
                                                args.data(), sizeof(args), nullptr, 0);
    TORCH_CHECK(status == ACL_SUCCESS, "QSLI launch failed with ACL status ", status);
}

bool matches(const Tensor& t, at::Device device, at::ScalarType dtype, at::IntArrayRef shape)
{
    return t.layout() == at::kStrided && t.device() == device && t.scalar_type() == dtype && t.sizes().equals(shape) &&
           t.is_contiguous();
}

// A compact, lossless dispatch key for the five standard, contiguous
// model operands. Reject alternate strides even on singleton dimensions.
pybind11::object profile(const Tensor& q, const Tensor& sf, const Tensor& kv, const Tensor& weights, const Tensor& meta)
{
    const auto device = c10_npu::getCurrentNPUStream().device();
    if (q.dim() != 4 || kv.dim() != 4 || meta.dim() != 1 || q.size(0) <= 0 || kv.size(0) <= 0) {
        return pybind11::none();
    }
    const int64_t rows = q.size(0);
    if (!matches(q, device, at::kChar, {rows, 1, kHeads, 64}) ||
        !matches(sf, device, at::kShort, {rows, 1, kHeads, 2}) ||
        !matches(kv, device, at::kByte, {kv.size(0), kPage, 1, 68}) ||
        !matches(weights, device, at::kBFloat16, {rows, kHeads}) || !matches(meta, device, at::kByte, {meta.numel()})) {
        return pybind11::none();
    }
    for (const auto* t : {&q, &sf, &kv, &weights, &meta}) {
        int64_t stride = 1;
        for (int d = t->dim() - 1; d >= 0; --d) {
            if (t->stride(d) != stride) return pybind11::none();
            stride *= t->size(d);
        }
    }
    using at_npu::native::get_npu_format;
    return pybind11::make_tuple(device.index(), rows, kv.size(0), meta.numel(), get_npu_format(q), get_npu_format(sf),
                                get_npu_format(kv), get_npu_format(weights), get_npu_format(meta));
}

// Only consume the exact layout of the fused planner. Keep each call's
// allocations independent so multiple live snapshots never share storage.
pybind11::object prepare(Word kernel, int cores, int64_t records, int64_t physical_words, const Tensor& contexts,
                         const Tensor& requests, const Tensor& candidates, const Tensor& table, const Tensor& lengths)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.device();
    const int64_t rows = candidates.size(0);
    if (rows <= 0 || rows > 384 || table.dim() != 2 || table.stride(1) != 1 || table.stride(0) >= (1LL << 32) ||
        !matches(lengths, device, at::kInt, {rows}) || !matches(contexts, device, at::kInt, {rows}) ||
        !matches(requests, device, at::kInt, {rows}) || !matches(candidates, device, at::kInt, {rows, kCapacity}) ||
        !matches(table, device, at::kInt, {rows, 1024})) {
        return pybind11::none();
    }
    const auto options = candidates.options();
    const int segments = 2 * cores;
    // One fresh, aligned arena per invocation. Publish the planner
    // before constructing the Python-visible typed views of its outputs.
    const int64_t map_words = rows * (kCapacity / 2);  // Two uint16 entries per word.
    const int64_t ranges_at = map_words;
    const int64_t splits_at = (ranges_at + segments * 2 + 7) & ~7LL;
    const int64_t physical_at = (splits_at + records * 10 + 7) & ~7LL;
    const int64_t stats_at = physical_at + physical_words;
    const int64_t costs_at = stats_at + ((rows * 4 + 7) & ~7LL);
    auto arena = at::empty({costs_at + 2 * segments}, options);
    auto base = address(arena);
    submit<11>(kernel, segments, stream,
               {address(contexts), address(requests), address(candidates), address(table), base + 4 * stats_at,
                base + 4 * costs_at, base + 4 * ranges_at, base + 4 * physical_at, base, base + 4 * splits_at,
                static_cast<Word>(rows)});
    auto mapping = arena.as_strided({rows, kCapacity / 2}, {kCapacity / 2, 1}, 0).view(at::kUInt16);
    auto ranges = arena.as_strided({segments, 2}, {2, 1}, ranges_at);
    auto splits = arena.as_strided({records, 10}, {10, 1}, splits_at);
    auto physical = arena.as_strided({physical_words}, {1}, physical_at);
    auto stats = arena.as_strided({rows, 4}, {4, 1}, stats_at);
    auto costs = arena.as_strided({2 * segments}, {1}, costs_at).view(at::kLong);
    auto words = at::empty({physical_words * 8 * 17}, options);
    return pybind11::make_tuple(mapping, ranges, splits, physical, stats, costs, words);
}

// For indices-only Decode, reuse the raw addresses of packed operands. Their
// Python dtype/shape views would have the same data pointers. No pointers or
// stream handles survive this invocation.
pybind11::object decode(Word ring, Word select, int rows, int cores, bool first, int64_t records,
                        int64_t physical_words, const Tensor& q, const Tensor& sf, const Tensor& kv,
                        const Tensor& weights, const Tensor& candidates, const Tensor& lengths, const Tensor& mapping,
                        const Tensor& physical, const Tensor& ranges, const Tensor& splits, const Tensor& words)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.device();
    if (!matches(q, device, at::kChar, {rows, 1, kHeads, 64}) ||
        !matches(sf, device, at::kShort, {rows, 1, kHeads, 2}) ||
        !matches(weights, device, at::kBFloat16, {rows, kHeads}) || kv.dim() != 4 || kv.size(0) <= 0 ||
        kv.numel() / 4 >= (1LL << 31) || !matches(kv, device, at::kByte, {kv.size(0), kPage, 1, 68}) ||
        kv.stride(0) != kPage * 68 || kv.stride(1) != 68 || kv.stride(3) != 1 || (address(kv) & 3) ||
        !matches(candidates, device, at::kInt, {rows, kCapacity}) || !matches(lengths, device, at::kInt, {rows}) ||
        !matches(mapping, device, at::kUInt16, {rows, kCapacity}) ||
        !matches(ranges, device, at::kInt, {2 * cores, 2}) || !matches(physical, device, at::kInt, {physical_words}) ||
        !matches(splits, device, at::kInt, {records, 10}) ||
        !matches(words, device, at::kInt, {physical_words * 8 * 17})) {
        return pybind11::none();
    }
    auto logits = at::empty({rows, kWidth}, weights.options());
    auto indices = at::empty({rows, kTopK}, candidates.options());
    const auto raw = first ? address(kv) : address(ranges);
    const auto raw_stream = stream.stream();
    submit<12>(
        ring, cores, raw_stream,
        {address(q), address(sf), address(weights), raw, raw, address(physical), address(ranges), address(splits),
         address(mapping), address(words), address(logits), first ? static_cast<Word>(kPage * 68 / 4) : 0});
    submit<5>(select, rows, raw_stream,
              {address(logits), address(lengths), address(indices), address(logits), address(candidates)});
    return pybind11::cast(indices);
}
}  // namespace

PYBIND11_MODULE(_flashinfer_catlass_dsl_qsli, module)
{
    module.def("profile", &profile);
    module.def("prepare", &prepare);
    module.def("decode", &decode);
}
