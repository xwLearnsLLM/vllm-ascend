# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CATLASS Vector epilogue for per-token E4M3FN KV cache writes.

Ported from step-kernel atten_prologue.
"""

from dataclasses import dataclass
from functools import lru_cache

import catlass.tla as tla
import torch
from catlass.tla.runtime import from_dlpack


@dataclass(frozen=True)
class FP8CacheLayout:
    capacity: tla.Constexpr[int]
    page_size: tla.Constexpr[int]
    k_stride: tla.Constexpr[int]
    v_stride: tla.Constexpr[int]
    ks_stride: tla.Constexpr[int]
    vs_stride: tla.Constexpr[int]


def bind_fp8_buffers(buffers, placeholder):
    """Bind the page bases. The kernel addresses each view using its own page stride."""
    if buffers is None:
        view = from_dlpack(placeholder, layout_tag=tla.arch.RowMajor)
        return (placeholder,) * 4, (view,) * 4, FP8CacheLayout(0, 1, 0, 0, 0, 0)

    key, _, _, _ = buffers
    pages, page_size = key.shape[:2]
    specs = ((tla.Float8E4M3FN, 192),) * 2 + ((tla.Float32, 1),) * 2
    views = tuple(
        tla.make_tensor(
            tla.make_ptr(dtype, tensor.data_ptr(), tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1, width), tla.make_stride(width, 1)),
        )
        for tensor, (dtype, width) in zip(buffers, specs, strict=True)
    )
    layout = FP8CacheLayout(pages * page_size, page_size, *(tensor.stride(0) for tensor in buffers))
    return buffers, views, layout


@tla.jit
def fp8_tile_buffers(slab, rows: tla.Constexpr[int], planes: tla.Constexpr[int]):
    """Reuse the Cube UB slab after its last read by the projection epilogue."""
    width = planes * 192
    fp8 = tla.make_tensor(
        tla.recast_ptr(slab, dtype=tla.Float8E4M3FN),
        tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1)),
    )
    scale_width = planes * 8
    scales = tla.make_tensor(
        slab + rows * width // 4, tla.make_layout(tla.make_shape(rows, scale_width), tla.make_stride(scale_width, 1))
    )
    return fp8, scales


@tla.jit
def quantize_fp8_rows(
    bf, fp8, scales, rows: tla.Constexpr[int], column: tla.Constexpr[int], scale_column: tla.Constexpr[int]
):
    unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32)
    widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
    round_nearest = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        tile = tla.make_shape(1, 64)
        for row in tla.range(rows):
            lane_max = tla.full(1e-10, dtype=tla.Float32)
            for chunk in tla.range_constexpr(3):
                coord = tla.make_coord(row, column // 64 + chunk)
                values = tla.tile_view(bf, tile, coord).load(unpack).to(tla.Float32, widen)
                lane_max = tla.max(lane_max, tla.abs(values, mask=mask), mask=mask)
            scale = tla.mul(lane_max.reduce(tla.ReductionOp.MAX, mask=mask), 1.0 / 448.0)
            tla.tile_view(scales, tla.make_shape(1, 1), tla.make_coord(row, scale_column)).store(scale)

            scale_vec = tla.full(scale, dtype=tla.Float32)
            for chunk in tla.range_constexpr(3):
                coord = tla.make_coord(row, column // 64 + chunk)
                values = tla.tile_view(bf, tile, coord).load(unpack).to(tla.Float32, widen)
                scaled = tla.div(values, scale_vec, mask=mask)
                clipped = tla.max(tla.min(scaled, 448.0, mask=mask), -448.0, mask=mask)
                rounded = clipped.to(tla.BFloat16, round_nearest).to(tla.Float32, widen)
                tla.tile_view(fp8, tile, coord).store(rounded.to(tla.Float8E4M3FN, round_nearest), pack)


@tla.jit
def store_fp8_row(
    cache,
    scale_cache,
    slot,
    fp8,
    scales,
    row,
    column: tla.Constexpr[int],
    scale_column: tla.Constexpr[int],
    page_size: tla.Constexpr[int],
    page_stride: tla.Constexpr[int],
    scale_stride: tla.Constexpr[int],
):
    page = slot // tla.Int64(page_size)
    offset = slot % tla.Int64(page_size)
    row_shape = tla.make_shape(1, 192)
    scale_shape = tla.make_shape(1, 1)
    dst = tla.make_tensor(
        cache.ptr + page * tla.Int64(page_stride) + offset * tla.Int64(192),
        tla.make_layout(row_shape, tla.make_stride(192, 1)),
    )
    dst_scale = tla.make_tensor(
        scale_cache.ptr + page * tla.Int64(scale_stride) + offset, tla.make_layout(scale_shape, tla.make_stride(1, 1))
    )
    tla.copy(dst, tla.get_tile(fp8, tla.make_coord(row, column), row_shape))
    tla.copy(dst_scale, tla.get_tile(scales, tla.make_coord(row, scale_column), scale_shape))


@tla.kernel
def _fp8_kv_writeback(
    k_addr: tla.Int64,
    v_addr: tla.Int64,
    slots_addr: tla.Int64,
    k_cache_addr: tla.Int64,
    v_cache_addr: tla.Int64,
    k_scale_addr: tla.Int64,
    v_scale_addr: tla.Int64,
    tokens: tla.Int32,
    pages: tla.Int64,
    slot_type: tla.Constexpr,
    page_size: tla.Constexpr[int],
    k_page_stride: tla.Constexpr[int],
    v_page_stride: tla.Constexpr[int],
    ks_page_stride: tla.Constexpr[int],
    vs_page_stride: tla.Constexpr[int],
):
    row_layout = tla.make_layout(tla.make_shape(1, 192), tla.make_stride(192, 1))
    scalar_layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1))
    slot_layout = tla.make_layout(tla.make_shape(tokens), tla.make_stride(1))
    slots = tla.make_tensor(tla.make_ptr(slot_type, slots_addr, tla.AddressSpace.gm), slot_layout)
    bf = tla.make_tensor(tla.allocate(192, tla.BFloat16, tla.AddressSpace.ub, 256), row_layout)
    fp8 = tla.make_tensor(tla.allocate(192, tla.Float8E4M3FN, tla.AddressSpace.ub, 256), row_layout)
    scale_ub = tla.make_tensor(tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 256), scalar_layout)
    input_ready = tla.mutex("kv_input", id=0)
    output_ready = tla.mutex("kv_output", id=1)
    capacity = pages * tla.Int64(page_size)

    with tla.vector():
        # A work item owns one 192-element K or V row and its scale. Total work is O(T * D).
        for task in tla.range(tla.arch.block_idx(), tokens * 2, tla.arch.block_num()):
            token = task // 2
            slot = slots[token].to(tla.Int64)
            nonnegative = slot >= tla.Int64(0)
            if nonnegative and slot < capacity:
                src_addr, dst_addr, scale_addr = v_addr, v_cache_addr, v_scale_addr
                page_stride, scale_stride = tla.Int64(v_page_stride), tla.Int64(vs_page_stride)
                if task % 2 == 0:
                    src_addr, dst_addr, scale_addr = k_addr, k_cache_addr, k_scale_addr
                    page_stride, scale_stride = tla.Int64(k_page_stride), tla.Int64(ks_page_stride)
                page, row = slot // tla.Int64(page_size), slot % tla.Int64(page_size)
                src = tla.make_ptr(tla.BFloat16, src_addr, tla.AddressSpace.gm)
                dst = tla.make_ptr(tla.Float8E4M3FN, dst_addr, tla.AddressSpace.gm)
                scale_dst = tla.make_ptr(tla.Float32, scale_addr, tla.AddressSpace.gm)
                src_row = tla.make_tensor(src + token.to(tla.Int64) * tla.Int64(192), row_layout)
                dst_row = tla.make_tensor(dst + page * page_stride + row * tla.Int64(192), row_layout)
                dst_scale = tla.make_tensor(scale_dst + page * scale_stride + row, scalar_layout)

                input_ready.lock(pipe=tla.pipes.MTE2)
                tla.copy(bf, src_row)
                input_ready.unlock(pipe=tla.pipes.MTE2)
                input_ready.lock(pipe=tla.pipes.VECTOR)
                output_ready.lock(pipe=tla.pipes.VECTOR)
                quantize_fp8_rows(bf, fp8, scale_ub, 1, 0, 0)
                output_ready.unlock(pipe=tla.pipes.VECTOR)
                input_ready.unlock(pipe=tla.pipes.VECTOR)

                output_ready.lock(pipe=tla.pipes.MTE3)
                tla.copy(dst_row, fp8)
                tla.copy(dst_scale, scale_ub)
                output_ready.unlock(pipe=tla.pipes.MTE3)


@lru_cache(maxsize=64)
def _compile(device, slot_dtype, page_size, k_stride, v_stride, ks_stride, vs_stride):
    slot_type = tla.Int32 if slot_dtype == torch.int32 else tla.Int64
    return tla.compile(
        _fp8_kv_writeback,
        *(tla.Int64(0) for _ in range(7)),
        tla.Int32(0),
        tla.Int64(0),
        slot_type,
        page_size,
        k_stride,
        v_stride,
        ks_stride,
        vs_stride,
        options="--npu-arch 3510",
    )


def write_fp8_kv(key, value, slots, k_cache, v_cache, k_scale, v_scale):
    """Enqueue FP8 cache and scale writes on the current stream."""
    tokens = key.shape[0]
    if not tokens:
        return
    device = key.device
    tensors = (key, value, slots, k_cache, v_cache, k_scale, v_scale)
    with torch.npu.device(device):
        artifact = _compile(
            device,
            slots.dtype,
            k_cache.shape[1],
            k_cache.stride(0),
            v_cache.stride(0),
            k_scale.stride(0),
            v_scale.stride(0),
        )
        stream = torch.npu.current_stream(device)
        blocks = min(2 * tokens, int(torch.npu.get_device_properties(device).vector_core_num))
        for tensor in tensors:
            tensor.record_stream(stream)
        artifact(
            *(tla.Int64(tensor.data_ptr()) for tensor in tensors),
            tla.Int32(tokens),
            tla.Int64(k_cache.shape[0]),
            block_num=blocks,
            stream=stream.npu_stream,
        )
