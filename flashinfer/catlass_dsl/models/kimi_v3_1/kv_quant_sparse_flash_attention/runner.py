"""Compile and launch Kimi QSFA, including ranked KV access and the Python fallback."""

from copy import copy
from dataclasses import replace
from functools import lru_cache
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import struct
from struct import Struct


@lru_cache(maxsize=1)
def _device_kernels():
    from . import kernels

    return kernels


@lru_cache(maxsize=1)
def _supports_flat_abi():
    return version("ascend-catlass-dsl") == "2.2.1"


# Device properties

NPU_ARCH = "--npu-arch 3510"


@lru_cache(maxsize=None)
def _core_counts(device):
    import torch_npu

    props = torch_npu.npu.get_device_properties(device)
    vectors = int(props.vector_core_num)
    # Each mixed block pairs one Cube with two Vector sub-blocks.
    blocks = min(int(props.cube_core_num), vectors // 2)
    if blocks < 1:
        raise RuntimeError("QSFA requires one Cube and two Vector cores per mixed block")
    return blocks, vectors


# Flat bindings and cached launch descriptors.


def typed_binding(tensor):
    import catlass.tla as tla
    from catlass.tla.runtime import from_dlpack

    import torch

    # CATLASS 2.2.1 cannot import the FP8 DLPack code. Share the storage
    # through a byte view and explicitly bind the kernel operand as E4M3FN.
    if tensor.dtype == torch.float8_e4m3fn:
        return from_dlpack(
            tensor.view(torch.uint8),
            layout_tag=tla.arch.RowMajor,
            origin_shape=(tensor.numel(),),
            element_type=tla.Float8E4M3FN,
        ).mark_layout_dynamic()
    return from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)).mark_layout_dynamic()


class FlatBinding:
    __slots__ = ('tensor',)

    def __init__(self, tensor):
        self.tensor = tensor

    def build_memref_launch_fields(self):
        # data_ptr() already includes the current view's storage offset.
        tensor = self.tensor
        ptr, n = tensor.data_ptr(), tensor.numel()
        return (ptr, ptr, 0, n, 1, 1, 1, 1, 1, 1, 1, n, 1)


def warm_binding(tensor):
    import torch
    import torch_npu

    # Preserve the DLPack export checks for subclasses, non-base NPU formats,
    # autograd/views and layouts outside the measured inference path.
    if (
        type(tensor) is torch.Tensor
        and tensor.device.type == 'npu'
        and tensor.layout is torch.strided
        and tensor.is_contiguous()
        and not tensor.requires_grad
        and not tensor.is_conj()
        and not tensor.is_neg()
        and torch_npu.get_npu_format(tensor) in (0, 2)
    ):
        return FlatBinding(tensor)
    return typed_binding(tensor)


_POINTERS = Struct('<QQ')
_INTEGER = Struct('<i')
_FLOAT = Struct('<f')
_PREPARED_PLANS = {}


class _PayloadArgument:
    @staticmethod
    def generate_launch_payload(args):
        return args[0]


def _scalar_key(scalars):
    import catlass.tla as tla

    values = []
    for value in scalars:
        if type(value) is tla.Int32:
            values.append((0, _INTEGER.pack(value.value)))
        elif type(value) is tla.Float32:
            values.append((1, _FLOAT.pack(value.value)))
        else:
            return None
    return tuple(values)


class _LaunchPlan:
    def __init__(self, compiled, count):
        self.binder = compiled.execution_args
        runs = self.binder.abi_packer.memref_runs
        if (
            len(runs) != count
            or {r.logical_index for r in runs} != set(range(count))
            or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)
        ):
            raise ValueError('Unsupported flat launch ABI')
        self.offsets = tuple(r.start for r in sorted(runs, key=lambda r: r.logical_index))
        self.shapes = {}
        self.metadata = _batch_operator()
        self.executor = copy(compiled._get_executor())
        self.executor.jit_module = replace(self.executor.jit_module, execution_args=_PayloadArgument())

    def prepare_tensors(self, tensors, scalars):
        import torch

        if not all(type(tensor) is torch.Tensor for tensor in tensors):
            return None
        scalar_key = _scalar_key(scalars)
        if scalar_key is None:
            return None
        fields = self.metadata(tensors)
        if len(fields) != 2 * len(tensors):
            return None
        key = (scalar_key, tuple(fields[1::2]))
        template = self.shapes.get(key)
        if template is None:
            bindings = tuple(FlatBinding(tensor) for tensor in tensors)
            reference = self.binder.generate_launch_payload(bindings + scalars)
            template = bytearray(reference)
            for offset, pointer in zip(self.offsets, fields[::2]):
                if _POINTERS.unpack_from(reference, offset) != (pointer, pointer):
                    return None
                _POINTERS.pack_into(template, offset, 0, 0)
            if len(self.shapes) >= 16:
                self.shapes.clear()
            self.shapes[key] = bytes(template)
            return self.executor, (reference,)
        payload = bytearray(template)
        for offset, pointer in zip(self.offsets, fields[::2]):
            _POINTERS.pack_into(payload, offset, pointer, pointer)
        return self.executor, (bytes(payload),)


_META_SOURCE = r"""/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <ATen/ATen.h>
#include <torch/library.h>
#include <cstdint>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUFormat.h"

namespace
{
std::vector<int64_t> flat_metadata(at::TensorList tensors)
{
    std::vector<int64_t> result;
    result.reserve(2 * tensors.size());
    for (const auto &tensor : tensors)
    {
        if (tensor.device().type() != c10::DeviceType::PrivateUse1 || tensor.layout() != c10::kStrided ||
            !tensor.is_contiguous() || tensor.requires_grad() || tensor.is_conj() || tensor.is_neg())
        {
            return {};
        }
        const int64_t format = at_npu::native::get_npu_format(tensor);
        if (format != 0 && format != 2)
        {
            return {};
        }
        result.push_back(static_cast<int64_t>(reinterpret_cast<uintptr_t>(tensor.data_ptr())));
        result.push_back(tensor.numel());
    }
    return result;
}
} // namespace

TORCH_LIBRARY(QSFA_META_NS, m) { m.def("flat(Tensor[] tensors) -> int[]"); }

TORCH_LIBRARY_IMPL(QSFA_META_NS, CompositeExplicitAutograd, m) { m.impl("flat", &flat_metadata); }
"""


@lru_cache(maxsize=1)
def _batch_operator():
    import torch
    import torch_npu

    # This helper only reads host Tensor metadata. Device submission remains in
    # Catlass; every invocation validates all current formats and pointers anew.
    from torch.utils.cpp_extension import load

    signature = hashlib.sha256((_META_SOURCE + torch.__version__ + torch_npu.__version__).encode()).hexdigest()[:12]
    namespace = 'qsfa_launch_meta_' + signature
    npu = Path(torch_npu.__file__).resolve().parent
    directory = Path(os.environ.get('TORCH_EXTENSIONS_DIR', Path.home() / '.cache/torch_extensions')) / namespace
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'metadata.cpp'
    content = _META_SOURCE.replace('QSFA_META_NS', namespace)
    if not source.exists() or source.read_text(encoding='utf-8') != content:
        source.write_text(content, encoding='utf-8', newline='\n')
    includes = [str(npu / 'include'), str(npu.parent)]
    cann = os.environ.get('ASCEND_HOME_PATH')
    if cann:
        includes.append(str(Path(cann) / 'include'))
    load(
        name=namespace,
        sources=[str(source)],
        extra_include_paths=includes,
        extra_cflags=['-O3', '-std=c++20'],
        extra_ldflags=['-L' + str(npu / 'lib'), '-ltorch_npu', '-Wl,-rpath,' + str(npu / 'lib')],
        build_directory=str(directory),
        is_python_module=False,
        verbose=False,
    )
    return getattr(torch.ops, namespace).flat.default


def launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    import catlass.tla as tla

    cached = cache.get(key)
    if cached is not None:
        executor, bind = cached
        if _supports_flat_abi() and bind is warm_binding:
            if executor not in _PREPARED_PLANS:
                if len(_PREPARED_PLANS) >= 16:
                    _PREPARED_PLANS.clear()
                try:
                    plan = _LaunchPlan(executor, len(tensors))
                except (AttributeError, TypeError, ValueError):
                    plan = None
                _PREPARED_PLANS[executor] = plan
            plan = _PREPARED_PLANS[executor]
            if plan is not None:
                prepared = plan.prepare_tensors(tensors, scalars)
                if prepared is not None:
                    return prepared
        return executor, tuple(map(bind, tensors)) + scalars

    typed = tuple(map(typed_binding, tensors))
    args = typed + scalars
    executor = tla.compile(kernel, *args, *constants, options=arch)
    # Check the installed layout at every new specialization before enabling it.
    fast = _supports_flat_abi() and all(
        callable(getattr(binding, 'build_memref_launch_fields', None))
        and binding.build_memref_launch_fields() == FlatBinding(tensor).build_memref_launch_fields()
        for tensor, binding in zip(tensors, typed)
    )
    if limit is not None and len(cache) >= limit:
        cache.clear()
    cache[key] = (executor, warm_binding if fast else typed_binding)
    return executor, args


# Attention fallback can reuse the flat descriptor for repeated tensor shapes.
_PLANS = {}


_MAX_SHAPES = 16


class _Plan:
    def __init__(self, compiled, n_tensors):
        binder = compiled.execution_args
        runs = binder.abi_packer.memref_runs
        if (
            len(runs) != n_tensors
            or {r.logical_index for r in runs} != set(range(n_tensors))
            or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)
        ):
            raise ValueError('This specialization requires adjacent allocated and aligned pointers per input')
        self.offsets = tuple(r.start for r in sorted(runs, key=lambda r: r.logical_index))
        self.native = compiled
        self.binder = binder
        self.shapes = {}
        # Scope the descriptor adapter to this executor. Catlass still owns the
        # loaded binary, device checks, current stream, debug handling and submission.
        native_executor = compiled._get_executor()
        self.executor = copy(native_executor)
        self.executor.jit_module = replace(native_executor.jit_module, execution_args=_PayloadArgument())

    def prepare(self, bindings, scalars):
        # Each view's data_ptr already contains its storage offset. Distinct
        # streams and concurrent calls get distinct immutable payloads.
        tensors = tuple(b.tensor for b in bindings)
        sizes = tuple(t.numel() for t in tensors)
        key = (id(scalars), sizes)
        entry = self.shapes.get(key)
        pointers = tuple(t.data_ptr() for t in tensors)
        if entry is None or entry[0] is not scalars:
            reference = self.binder.generate_launch_payload(bindings + scalars)
            template = bytearray(reference)
            for offset, ptr in zip(self.offsets, pointers):
                if _POINTERS.unpack_from(reference, offset) != (ptr, ptr):
                    return self.native, bindings + scalars
                _POINTERS.pack_into(template, offset, 0, 0)
            entry = (scalars, bytes(template))
            if len(self.shapes) >= _MAX_SHAPES:
                self.shapes.clear()
            self.shapes[key] = entry
            return self.executor, (reference,)
        payload = bytearray(entry[1])
        for offset, ptr in zip(self.offsets, pointers):
            _POINTERS.pack_into(payload, offset, ptr, ptr)
        return self.executor, (bytes(payload),)


def attention_launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    compiled, args = launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit)
    n = len(tensors)
    if not _supports_flat_abi() or not all(type(b) is FlatBinding for b in args[:n]):
        return compiled, args
    if compiled not in _PLANS:
        if len(_PLANS) >= 16:
            _PLANS.clear()
        try:
            plan = _Plan(compiled, n)
        except (AttributeError, TypeError, ValueError):
            plan = None
        _PLANS[compiled] = plan
    plan = _PLANS[compiled]
    return plan.prepare(args[:n], scalars) if plan is not None else (compiled, args)


# Native multi-stage host dispatch.


class _Probe:
    def __init__(self, tensor, value):
        self.tensor, self.value = tensor, value

    def build_memref_launch_fields(self):
        fields = list(FlatBinding(self.tensor).build_memref_launch_fields())
        fields[3] = fields[11] = self.value
        return tuple(fields)


def _patch_slots(reference, changed, marker):
    positions = []
    start = 0
    while True:
        start = changed.find(marker, start)
        if start == -1:
            break
        if reference[start : start + len(marker)] != marker:
            positions.append(start)
        start += len(marker)
    restored = bytearray(changed)
    for position in positions:
        restored[position : position + len(marker)] = reference[position : position + len(marker)]
    if bytes(restored) != reference:
        raise ValueError("Unsupported flat ABI: nonlocal descriptor change")
    return positions


def _build(stage, tensors, values, constants):
    import catlass.tla as tla

    device = _device_kernels()
    kernels = dict(
        keys=device.kimi_physical_keys_kernel,
        gather=device.kimi_ranked_dma_kernel,
        attention=device.kimi_attention_kernel,
        attention96=device.kimi_attention_kernel_96,
    )
    bool_indices = dict(keys=(2, 3, 4), gather=(2,), attention=(2, 3, 5, 6, 7), attention96=(2, 3, 4, 7, 8, 10, 11))
    constants = tuple(
        bool(value) if index in bool_indices[stage] else int(value) for index, value in enumerate(constants)
    )
    scalars = tuple(
        tla.Float32(value) if stage.startswith("attention") and index == 0 else tla.Int32(int(value))
        for index, value in enumerate(values)
    )
    typed = tuple(map(typed_binding, tensors))
    bindings = tuple(map(FlatBinding, tensors))
    if not _supports_flat_abi() or any(
        t.build_memref_launch_fields() != b.build_memref_launch_fields() for t, b in zip(typed, bindings, strict=True)
    ):
        raise ValueError("Native complete entry requires checked Catlass 2.2.1 flat bindings")
    compiled = tla.compile(kernels[stage], *(typed + scalars + constants), options=NPU_ARCH)
    binder = compiled.execution_args
    reference = binder.generate_launch_payload(bindings + scalars)
    runs = sorted(binder.abi_packer.memref_runs, key=lambda run: run.logical_index)
    if (
        len(runs) != len(tensors)
        or [r.logical_index for r in runs] != list(range(len(tensors)))
        or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)
    ):
        raise ValueError("Unsupported native flat pointer ABI")
    pointers, sizes, scalar_slots = [], [], []
    template = bytearray(reference)
    for index, (run, tensor) in enumerate(zip(runs, tensors, strict=True)):
        pointer = tensor.data_ptr()
        if struct.unpack_from("<QQ", reference, run.start) != (pointer, pointer):
            raise ValueError("Flat pointer provenance differs from public serializer")
        pointers.append(run.start)
        struct.pack_into("<QQ", template, run.start, 0, 0)
        probe_value = 0x1546372810293140 + index
        changed = list(bindings + scalars)
        changed[index] = _Probe(tensor, probe_value)
        payload = binder.generate_launch_payload(tuple(changed))
        slots = _patch_slots(reference, payload, struct.pack("<Q", probe_value))
        sizes.append(slots)
        for slot in slots:
            struct.pack_into("<Q", template, slot, 0)
    for index, scalar in enumerate(scalars):
        floating = type(scalar) is tla.Float32
        value = 123.125 if floating else 0x31527340 + index
        changed = list(bindings + scalars)
        changed[len(tensors) + index] = tla.Float32(value) if floating else tla.Int32(value)
        payload = binder.generate_launch_payload(tuple(changed))
        slots = _patch_slots(reference, payload, struct.pack("<f" if floating else "<i", value))
        scalar_slots.append(slots)
        for slot in slots:
            template[slot : slot + 4] = bytes(4)
    # Prove reconstruction before this plan can submit a single device task.
    rebuilt = bytearray(template)
    for tensor, pointer, slots in zip(tensors, pointers, sizes, strict=True):
        struct.pack_into("<QQ", rebuilt, pointer, tensor.data_ptr(), tensor.data_ptr())
        for slot in slots:
            struct.pack_into("<Q", rebuilt, slot, tensor.numel())
    for scalar, slots in zip(scalars, scalar_slots, strict=True):
        for slot in slots:
            struct.pack_into("<f" if type(scalar) is tla.Float32 else "<i", rebuilt, slot, scalar.value)
    if bytes(rebuilt) != reference:
        raise ValueError("Native plan differs from original public launch serialization")
    executor = copy(compiled._get_executor())
    executor.jit_module = replace(executor.jit_module, execution_args=_PayloadArgument())
    return executor, bytes(template), sizes, pointers, scalar_slots


_SOURCE = r"""/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace py = pybind11;

namespace
{
using Tensors = std::vector<at::Tensor>;

bool flat(const at::Tensor &tensor)
{
    if (tensor.device().type() != c10::DeviceType::PrivateUse1 || tensor.layout() != c10::kStrided ||
        !tensor.is_contiguous() || tensor.requires_grad() || tensor.is_conj() || tensor.is_neg())
    {
        return false;
    }
    const auto format = at_npu::native::get_npu_format(tensor);
    return format == 0 || format == 2;
}

struct Plan
{
    py::object executor;
    std::string bytes;
    std::vector<std::vector<size_t>> sizes;
    std::vector<size_t> pointers;
    std::vector<std::vector<size_t>> scalars;

    explicit Plan(const py::tuple &value)
        : executor(value[0]), bytes(value[1].cast<std::string>()),
          sizes(value[2].cast<std::vector<std::vector<size_t>>>()), pointers(value[3].cast<std::vector<size_t>>()),
          scalars(value[4].cast<std::vector<std::vector<size_t>>>())
    {
        for (auto offset : pointers)
        {
            if (offset + 16 > bytes.size())
            {
                throw py::value_error("Invalid pointer patch offset");
            }
        }
        for (const auto &offsets : sizes)
        {
            for (auto offset : offsets)
            {
                if (offset + 8 > bytes.size())
                {
                    throw py::value_error("Invalid size patch offset");
                }
            }
        }
        for (const auto &offsets : scalars)
        {
            for (auto offset : offsets)
            {
                if (offset + 4 > bytes.size())
                {
                    throw py::value_error("Invalid scalar patch offset");
                }
            }
        }
    }
};

class Runner
{
  public:
    explicit Runner(py::object build) : build_(std::move(build)) {}

    py::object run(const at::Tensor &q, const at::Tensor &original_kv, const at::Tensor &original_ids,
                   const at::Tensor &original_table, const at::Tensor &original_lengths,
                   const std::optional<at::Tensor> &offsets, double scale,
                   bool causal, int64_t cores, int64_t vectors)
    {
        if (cores < 1 || cores > vectors / 2)
        {
            throw py::value_error("Invalid QSFA core counts");
        }
        // A rejected fast-path descriptor reaches the original Python validator.
        // No device allocation or submission has occurred at this point.
        if (q.dim() != 3 || q.scalar_type() != at::kBFloat16 || q.size(2) != 576 ||
            (q.size(1) != 6 && q.size(1) != 12 && q.size(1) != 96) || original_kv.dim() != 4 ||
            original_kv.size(1) != 128 || original_kv.size(2) != 1 || original_kv.size(3) != 656 ||
            original_kv.scalar_type() != at::kFloat8_e4m3fn ||
            original_table.dim() != 2 || original_table.size(0) < 1 || original_table.size(0) > 64 ||
            original_table.size(1) < 1 || original_table.size(1) > 8192)
        {
            return py::none();
        }
        const int64_t tokens = q.size(0), heads = q.size(1), batch = original_table.size(0);
        if (tokens < 1 || (!offsets && tokens % batch) || original_lengths.dim() != 1 ||
            original_lengths.size(0) != batch || (offsets && (offsets->dim() != 1 || offsets->size(0) != batch)) ||
            original_ids.dim() != 3 || original_ids.size(0) != tokens || original_ids.size(1) != 1)
        {
            return py::none();
        }
        const auto width = original_ids.size(-1);
        if (width != 2048 || original_kv.size(0) == 0)
        {
            return py::none();
        }
        Tensors metadata{original_ids, original_table, original_lengths};
        if (offsets)
        {
            metadata.push_back(*offsets);
        }
        if (!flat(q) || !flat(original_kv) || q.device() != original_kv.device())
        {
            return py::none();
        }
        for (const auto &tensor : metadata)
        {
            if (tensor.scalar_type() != at::kInt || tensor.device() != q.device() || !flat(tensor))
            {
                return py::none();
            }
        }

        // Tensor handles are local to this invocation. No input, workspace or
        // output is retained by the immutable launch-plan cache.
        const auto &kv = original_kv;
        // Keep the unsorted input for prefix lookup even after physical ranking.
        auto ids = original_ids;
        auto table = original_table;
        auto lengths = original_lengths;
        auto query_offsets = offsets;
        const bool large_pool = original_kv.numel() >= 8LL * 1024 * 1024 * 1024;
        const bool bucket_inplace = large_pool;
        const bool pre_resolved_96 = false;
        const bool staged = false;
        if (pre_resolved_96)
        {
            auto keys = at::empty({tokens, width}, original_ids.options());
            launch("keys",
                   {ids, table, query_offsets ? *query_offsets : lengths, lengths, original_ids, keys},
                   {double(tokens), double(batch), double(query_offsets ? 0 : tokens / batch), double(kv.size(0))},
                   {table.size(1), width, true, causal, false}, std::min(tokens, vectors));
            auto sorted = at::sort(keys, -1, false);
            ids = std::get<0>(sorted);
        }
        const int64_t stage_slots = std::min(cores, tokens);
        constexpr int64_t bytesPerSlot = 2048 * 656;
        auto records = staged ? at::empty({stage_slots * bytesPerSlot}, kv.options()) : kv;
        const bool q_window = tokens * heads >= 32;
        auto query = (heads == 96 || q_window) ? q : at::constant_pad_nd(q, {0, 0, 0, 16 - heads}, 0);
        auto output = at::empty({tokens, heads, 512}, q.options());
        auto stats = at::empty({1, tokens, heads}, q.options().dtype(at::kFloat));
        const auto new_batch = table.size(0);
        std::vector<int64_t> constants{table.size(1), width, true, causal};
        if (heads != 96)
        {
            constants.insert(constants.end(), {heads, q_window, staged, bucket_inplace});
            launch("attention",
                   {query, kv, ids, table, query_offsets ? *query_offsets : lengths, lengths, original_ids,
                    output, stats, records},
                   {scale, double(tokens), double(new_batch), double(query_offsets ? 0 : tokens / new_batch),
                    double(kv.size(0))},
                   constants, std::min(tokens, cores));
        }
        else
        {
            const int64_t h_splits_96 = (!staged && !pre_resolved_96 && tokens <= cores / 3) ? 3 : 1;
            const int64_t rem96 = tokens % cores;
            const int64_t max_tiles96 = std::max<int64_t>(1, width / 128);
            const int64_t k_splits_96 =
                (!staged && h_splits_96 == 1 && rem96 > 0 && rem96 <= cores / 2)
                    ? std::min<int64_t>({cores / rem96, max_tiles96, int64_t(8)})
                    : 1;
            const int64_t slots_96 = (k_splits_96 > 1) ? (rem96 * k_splits_96) : 0;
            const int64_t pages96 = kv.size(0);
            const bool reuse_l2_96 = (table.size(1) >= 16) && (pages96 <= 768) && (tokens * width >= pages96 * 512);
            const bool disable_cache_96 = pre_resolved_96 || ((table.size(1) >= 16) && !reuse_l2_96);
            constants.push_back(pre_resolved_96);
            constants.push_back(k_splits_96);
            constants.push_back(cores);
            constants.push_back(disable_cache_96);
            constants.push_back(staged);
            constants.push_back(h_splits_96);
            constants.push_back(bucket_inplace);
            // With no full token group, every block writes a Split-K partial.
            constants.push_back(k_splits_96 > 1 && tokens == rem96);
            auto partial_o = (k_splits_96 > 1) ? at::empty({slots_96, 96, 512}, q.options().dtype(at::kFloat)) : output;
            auto partial_stats = (k_splits_96 > 1) ? at::empty({2, slots_96, 96}, q.options().dtype(at::kFloat)) : stats;
            const int64_t blocks96 =
                (h_splits_96 > 1) ? (tokens * h_splits_96)
                                  : ((k_splits_96 > 1) ? std::max<int64_t>(tokens, slots_96) : tokens);
            launch("attention96",
                   {query, kv, ids, table, query_offsets ? *query_offsets : lengths, lengths, original_ids,
                    output, stats, partial_o, partial_stats, records},
                   {scale, double(tokens), double(new_batch), double(query_offsets ? 0 : tokens / new_batch),
                    double(kv.size(0))},
                   constants, std::min(blocks96, cores));
        }
        ++calls_;
        return py::make_tuple(output, stats);
    }

    py::dict stats() const
    {
        py::dict result;
        result["calls"] = calls_;
        result["launches"] = launches_;
        result["plans"] = plans_.size();
        return result;
    }

  private:
    void launch(const std::string &stage, const Tensors &tensors, const std::vector<double> &scalars,
                const std::vector<int64_t> &constants, int64_t blocks)
    {
        // The GIL protects this bounded cache. Never retain a map iterator
        // across the compile callback, which may release the GIL.
        std::string key = stage + ":" + std::to_string(tensors[0].device().index());
        for (auto value : constants)
        {
            key += ":" + std::to_string(value);
        }
        for (const auto &tensor : tensors)
        {
            key += ":" + std::to_string(tensor.numel()) + ":" + std::to_string(int(tensor.scalar_type()));
        }
        std::shared_ptr<Plan> plan;
        auto found = plans_.find(key);
        if (found != plans_.end())
        {
            plan = found->second;
        }
        else
        {
            auto value = build_(stage, tensors, scalars, constants).cast<py::tuple>();
            plan = std::make_shared<Plan>(value);
            if (plans_.size() >= 64)
            {
                plans_.clear();
            }
            plans_[key] = plan;
        }
        if (plan->pointers.size() != tensors.size() || plan->sizes.size() != tensors.size() ||
            plan->scalars.size() != scalars.size())
        {
            throw py::value_error("Launch-plan descriptor count changed");
        }
        auto payload = plan->bytes;
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const uint64_t pointer = reinterpret_cast<uintptr_t>(tensors[i].data_ptr());
            const int64_t size = tensors[i].numel();
            const auto offset = plan->pointers[i];
            std::memcpy(payload.data() + offset, &pointer, 8);
            std::memcpy(payload.data() + offset + 8, &pointer, 8);
            for (auto slot : plan->sizes[i])
            {
                std::memcpy(payload.data() + slot, &size, 8);
            }
        }
        for (size_t i = 0; i < scalars.size(); ++i)
        {
            if ((stage == "attention" || stage == "attention96") && i == 0)
            {
                const float value = static_cast<float>(scalars[i]);
                for (auto slot : plan->scalars[i])
                {
                    std::memcpy(payload.data() + slot, &value, 4);
                }
            }
            else
            {
                const int32_t value = static_cast<int32_t>(scalars[i]);
                for (auto slot : plan->scalars[i])
                {
                    std::memcpy(payload.data() + slot, &value, 4);
                }
            }
        }
        // Keep the public executor's per-invocation device, current-stream,
        // debug and submission path. No runtime handle is cached or bypassed.
        // Query after any queued Torch producers and on every launch. The
        // public executor keeps its device/debug/launch path and consumes
        // this explicit current stream through its public as_stream API.
        const auto stream = c10_npu::getCurrentNPUStream(tensors.front().get_device()).stream();
        plan->executor(py::bytes(payload), py::arg("stream") = reinterpret_cast<uintptr_t>(stream),
                       py::arg("block_num") = blocks);
        ++launches_;
    }

    py::object build_;
    std::unordered_map<std::string, std::shared_ptr<Plan>> plans_;
    int64_t calls_ = 0;
    int64_t launches_ = 0;
};
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    py::class_<Runner>(module, "Runner")
        .def(py::init<py::object>())
        .def("run", &Runner::run)
        .def("stats", &Runner::stats);
}
"""


@lru_cache(maxsize=1)
def _runner():
    import torch
    import torch_npu

    from torch.utils.cpp_extension import load

    signature = hashlib.sha256((_SOURCE + torch.__version__ + torch_npu.__version__).encode()).hexdigest()[:12]
    name = "qsfa_kimi_host_" + signature
    directory = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions")) / name
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "host.cpp"
    if not source.exists() or source.read_text(encoding="utf-8") != _SOURCE:
        source.write_text(_SOURCE, encoding="utf-8", newline="\n")
    npu = Path(torch_npu.__file__).resolve().parent
    includes = [str(npu / "include"), str(npu.parent)]
    if os.environ.get("ASCEND_HOME_PATH"):
        includes.append(str(Path(os.environ["ASCEND_HOME_PATH"]) / "include"))
    module = load(
        name=name,
        sources=[str(source)],
        extra_include_paths=includes,
        extra_cflags=["-O3", "-std=c++20"],
        extra_ldflags=["-L" + str(npu / "lib"), "-ltorch_npu", "-Wl,-rpath," + str(npu / "lib")],
        build_directory=str(directory),
        verbose=False,
    )
    return module.Runner(_build)


# Python fallback for tensor subclasses and other CATLASS versions.
_EXECUTORS = {}
_KEY_EXECUTORS = {}
_DMA_EXECUTORS = {}


def physical_keys(kv, indices, table, lengths, offsets, prefix_ids, causal, compact_slots=False):
    import torch
    import catlass.tla as tla

    tokens, width = indices.shape[0], indices.shape[-1]
    batch, table_width = table.shape
    keys = torch.empty((tokens, width), device=indices.device, dtype=torch.int32)
    tensors = (
        indices,
        table,
        lengths if offsets is None else offsets,
        lengths,
        prefix_ids,
        keys,
    )
    scalars = (
        tla.Int32(tokens),
        tla.Int32(batch),
        tla.Int32(tokens // batch if offsets is None else 0),
        tla.Int32(kv.shape[0]),
    )
    constants = (table_width, width, True, causal, compact_slots)
    executor, args = launch_args(
        _KEY_EXECUTORS,
        (str(indices.device), constants),
        _device_kernels().kimi_physical_keys_kernel,
        tensors,
        scalars,
        constants,
        NPU_ARCH,
        32,
    )
    executor(*args, block_num=min(tokens, _core_counts(indices.device)[1]))
    return keys


def gather_ranks(kv, ordered, order, width, emit_metadata=True):
    import torch

    slots = ordered.numel()
    output = torch.empty((slots, 656), device=kv.device, dtype=torch.uint8)
    inverse = torch.empty_like(ordered)
    table = ordered.new_empty((1, slots // 128)) if emit_metadata else ordered
    length = ordered.new_empty((1,)) if emit_metadata else ordered
    if order.dtype != torch.int64 or slots > 2**31 - 1:
        raise ValueError("Unexpected sparse sort permutation")
    args = (kv.view(torch.uint8), ordered, order.view(torch.int32), output, inverse, table, length)
    launch, bindings = launch_args(
        _DMA_EXECUTORS,
        (str(kv.device), slots, width, emit_metadata),
        _device_kernels().kimi_ranked_dma_kernel,
        args,
        (),
        (slots, width, emit_metadata),
        NPU_ARCH,
    )
    launch(*bindings, block_num=min(_core_counts(kv.device)[1], slots // 128))
    return output.view(-1, 128, 1, 656), inverse, table, length


def use_ranked_cache(q, kv):
    threshold = 8 if q.shape[1] == 96 else 9
    return q.shape[1] in (6, 12, 96) and q.shape[0] <= 128 and kv.numel() >= threshold * 1024**3


def compact_records(kv, keys):
    """Restore sparse slots using integer ranks while keeping 656-byte records in read order."""
    import torch

    ordered, order = torch.sort(keys, dim=-1)
    width = keys.shape[-1]
    ordered = ordered.flatten()
    if keys.device.type == 'npu':
        records, inverse, new_table, new_length = gather_ranks(kv, ordered, order, width)
        return records, inverse.view_as(keys), new_table, new_length
    else:
        addresses = ordered.clamp_min(0)
        opts = dict(device=keys.device, dtype=torch.int32)
        ranks = torch.arange(ordered.numel(), **opts)
        inverse = torch.empty_like(ranks)
        inverse.view_as(keys).scatter_(-1, order, torch.where(ordered >= 0, ranks, -1).view_as(keys))
        new_table = torch.arange(ordered.numel() // 128, **opts).view(1, -1)
        new_length = torch.full((1,), ordered.numel(), **opts)
    records = kv.view(torch.uint8).view(-1, 656).index_select(0, addresses)
    return records.view(-1, 128, 1, 656), inverse.view_as(keys), new_table, new_length


def compact_cache(kv, indices, table, lengths, offsets, prefix_ids, causal):
    return compact_records(kv, physical_keys(kv, indices, table, lengths, offsets, prefix_ids, causal))


@lru_cache(maxsize=64)
def _launch_scalars(scale_bits, tokens, batch, span, pages):
    import catlass.tla as tla

    (scale,) = struct.unpack("<d", scale_bits)
    return (tla.Float32(scale), tla.Int32(tokens), tla.Int32(batch), tla.Int32(span), tla.Int32(pages))


def _python_dispatch(q, kv, ids, table, lengths, offsets, prefix_ids, scale, causal):
    import torch
    from torch.nn.functional import pad

    device = _device_kernels()
    head_tile = device.HEAD_TILE
    tokens, heads, _ = q.shape
    cores, _ = _core_counts(q.device)
    large_pool = kv.numel() >= 8 * 1024**3
    bucket_inplace = large_pool
    pre_resolved_96 = False
    staged = False
    batch, width = table.shape
    padded = heads if heads == 96 else head_tile
    q_window = tokens * heads >= 2 * head_tile
    query = q if heads == padded or q_window else pad(q, (0, 0, 0, padded - heads))
    out = q.new_empty((tokens, heads, 512))
    stats = q.new_empty((1, tokens, heads), dtype=torch.float32)
    records = torch.empty((min(cores, tokens) * 2048 * 656,), device=kv.device, dtype=kv.dtype) if staged else kv
    span = tokens // batch if offsets is None else 0
    tensors = (
        query,
        kv,
        ids,
        table,
        lengths if offsets is None else offsets,
        lengths,
        prefix_ids,
        out,
        stats,
    )
    if heads == 96:
        h_splits = 3 if (not staged and not pre_resolved_96 and tokens <= cores // 3) else 1
        reuse_l2 = width >= 16 and kv.shape[0] <= 768 and tokens * ids.shape[-1] >= kv.shape[0] * 512
        disable_cache = pre_resolved_96 or (width >= 16 and not reuse_l2)
        tensors = tensors + (out, stats, records)
        constants = (
            width,
            ids.shape[-1],
            True,
            causal,
            pre_resolved_96,
            1,
            cores,
            disable_cache,
            staged,
            h_splits,
            bucket_inplace,
            False,  # Python dispatch does not split K.
        )
        blocks = tokens * h_splits
    else:
        tensors = tensors + (records,)
        constants = (width, ids.shape[-1], True, causal, heads, q_window, staged, bucket_inplace)
        blocks = tokens
    scalars = _launch_scalars(struct.pack("<d", scale), tokens, batch, span, kv.shape[0])
    kernel = device.kimi_attention_kernel_96 if heads == 96 else device.kimi_attention_kernel
    executor, args = attention_launch_args(
        _EXECUTORS,
        (str(q.device), heads, constants),
        kernel,
        tensors,
        scalars,
        constants,
        NPU_ARCH,
        64,
    )
    executor(*args, block_num=min(cores, blocks))
    return out, stats
