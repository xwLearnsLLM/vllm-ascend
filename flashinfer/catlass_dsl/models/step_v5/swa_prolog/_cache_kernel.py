"""CATLASS Vector epilogue for per-token E4M3FN KV cache writes.

Adapted from stepfun-ai/step-kernel a0512b0 (Apache-2.0).
See THIRD_PARTY_NOTICES.md at the repository root.
"""

from dataclasses import dataclass

import catlass.tla as tla


@dataclass(frozen=True)
class FP8CacheLayout:
    capacity: tla.Constexpr[int]
    page_size: tla.Constexpr[int]
    k_stride: tla.Constexpr[int]
    v_stride: tla.Constexpr[int]
    ks_stride: tla.Constexpr[int]
    vs_stride: tla.Constexpr[int]


def bind_fp8_buffers(buffers):
    """Bind the page bases. The kernel addresses each view using its own page stride."""
    pages, page_size = buffers[0].shape[:2]
    specs = ((tla.Float8E4M3FN, 192),) * 2 + ((tla.Float32, 1),) * 2
    views = tuple(
        tla.make_tensor(
            tla.make_ptr(dtype, tensor.data_ptr(), tla.AddressSpace.gm),
            tla.make_layout(tla.make_shape(1, width), tla.make_stride(width, 1)),
        )
        for tensor, (dtype, width) in zip(buffers, specs, strict=True)
    )
    layout = FP8CacheLayout(pages * page_size, page_size, *(tensor.stride(0) for tensor in buffers))
    return views, layout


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
