"""LightningIndexer for Ascend 950 (PR & DT). Public entry point: run."""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

import re
from contextvars import ContextVar
from functools import lru_cache
from threading import local as _thread_local

import catlass.tla as tla
import torch
from catlass.tla.runtime import from_dlpack

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

from ._base_kernels import (
    _li_band_scan,
    _li_collect,
    _li_find_inclusive_bin,
    _li_hist_row,
    _li_hist_row_inclusive,
    _li_medium_row_unrolled,
    _li_radix_byte,
    _li_refine_medium_row,
    _li_scan,
    _li_thr_from_bytes,
    _packed_li_collect_simd,
    _packed_li_radix_byte,
    li_drop_unique_min,
    li_emit_medium,
    li_exact,
    li_exact_medium_range,
    li_fma,
    li_native_window,
    li_refine,
    li_refine_compact_work,
    li_refine_short_pair,
    li_row_queues,
    li_scores,
    li_scores_medium_sampled,
    li_scores_packed,
    li_scores_short_fused,
    li_sel,
    li_sel_packed,
    li_sel_short_native,
    li_select_linear_medium,
    li_tight_medium,
    li_topk,
    li_visible_indices,
)

last_flags = None
last_band = None

_li_compiling = ContextVar("flashinfer_li_compiling", default=False)

_INTRINSICS = (
    "vsqueeze_float",
    "vsqueeze_int32_t",
    "histograms_frequency_bin0_u8",
    "histograms_frequency_bin1_u8",
    "histograms_accumulate_bin0_u8",
    "histograms_accumulate_bin1_u8",
)

_DECL = re.compile(
    r"(func\.func\s+private\s+@(" + "|".join(_INTRINSICS) + r")\([^\n]*?)"
    r"attributes\s*\{llvm\.emit_c_interface\}"
)


def _patch_mix_coretypes(path):
    try:
        with open(path, encoding="utf-8") as stream:
            text = stream.read()
    except OSError:
        return
    if "hivm.module_core_type<MIX>" not in text:
        return

    def add_attr(match):
        if "hivm.func_core_type" in match.group(0):
            return match.group(0)
        return (
            match.group(1) + "attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, " + "llvm.emit_c_interface}"
        )

    patched, count = _DECL.subn(add_attr, text)
    if count:
        try:
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(patched)
        except OSError:
            return


def install():
    try:
        import catlass.execution as execution
    except Exception:  # pragma: no cover - DSL always present in this project
        return
    original = getattr(execution, "_run_checked", None)
    if original is None or getattr(original, "_li_coretype_shim", False):
        return

    def run_checked(command, **kwargs):
        if (
            _li_compiling.get()
            and kwargs.get("label") == "hivmc-a5"
            and isinstance(command, (list, tuple))
            and len(command) > 1
        ):
            _patch_mix_coretypes(command[1])
        return original(command, **kwargs)

    run_checked._li_coretype_shim = True
    execution._run_checked = run_checked


install()


_CACHE = {}
_BAND = 1e-3  # |score - kth| band refined with the golden's FMA order
_BAND_MAX = 1024  # per-row band capacity
_CAND_MAX = 8192  # per-row candidate list capacity (histogram bin + above)
_SEG = 16384  # score-row scan segment


def _cut_slope_for(max_k, target=5000.0):
    """Slope of the provisional-cutoff estimate for a row of ``max_k`` keys.

    The packed score kernel estimates the selection cutoff from the mean of the
    per-lane running maxima (``upper_mean``) and minima (``lower_mean``), which
    for a roughly symmetric score distribution sits near the 16-sample maximum.
    A fixed slope of 1/64 admits ~4% of the row, i.e. a candidate count that
    grows with the row length: fine for a 100k row (~4k candidates) but ~32k for
    an 800k row, far past the 8k candidate list.  Calibrate the slope so the
    provisional cut targets a constant candidate count instead: for a Gaussian
    score, ``upper_mean - lower_mean ~ 2*1.766 sigma``, so
    ``slope = (z(1 - target/max_k) - 1.766) / 3.532``.
    """
    p = min(0.25, float(target) / float(max(1, max_k)))
    z = _inv_norm(1.0 - p)
    return max(1.0 / 64.0, (z - 1.766) / 3.532)


def _inv_norm(q):
    """Acklam's rational approximation of the standard normal quantile."""
    import math

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if q < plow:
        t = math.sqrt(-2.0 * math.log(q))
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / (
            (((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0
        )
    if q > phigh:
        t = math.sqrt(-2.0 * math.log(1.0 - q))
        return -(((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / (
            (((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0
        )
    t = q - 0.5
    r = t * t
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * t
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _tensor_arg(tensor, *, layout_tag):
    # Retain the PyTorch owner for queued submission and allocator stream tracking.
    return tensor, layout_tag


def _artifact(key, fn, args):
    key = (torch.npu.current_device(), *key)
    launch = _CACHE.get(key)
    if launch is None:
        token = _li_compiling.set(True)
        try:
            compiled = tla.compile(
                fn,
                *(from_dlpack(arg[0], layout_tag=arg[1]) if isinstance(arg, tuple) else arg for arg in args),
                options="--npu-arch 3510",
            )
        finally:
            _li_compiling.reset(token)
        prepared = PreparedLaunch(compiled)

        def launch(*buffers, block_num):
            owners = tuple(tensor for tensor, _ in buffers)
            prepared(owners, owners, block_num=block_num)

        _CACHE[key] = launch
    return launch


def _prepare(query, key, weights, klens, layout, rows, raw_keys=False, native_weights=False, key_offsets=None):
    """Prepare contiguous operands and per-sequence key offsets."""
    n_head = query.shape[-2]
    head_dim = query.shape[-1]
    q2d = query.reshape(-1, head_dim).contiguous()
    weights_flat = weights.reshape(rows, n_head)
    w2d = weights_flat.contiguous() if native_weights else weights_flat.float().contiguous()

    seg = 128
    if layout == 0:
        B, S2 = key.shape[0], key.shape[1]
        kpad = (S2 + seg - 1) // seg * seg
        if kpad == S2 or raw_keys:
            k2d = key.reshape(-1, head_dim).contiguous()
        else:
            padded_key = torch.nn.functional.pad(key.reshape(B, S2, head_dim), (0, 0, 0, kpad - S2))
            k2d = padded_key.reshape(-1, head_dim)
        key_stride = S2 if raw_keys else kpad
        kbase = [b * key_stride for b in range(B)]
    else:
        B = len(klens)
        src = key.reshape(-1, head_dim)
        if (
            key_offsets is not None
            and len(key_offsets) == B
            and all(lk >= 0 and lk % seg == 0 for lk in klens)
            and sum(klens) <= src.shape[0]
        ):
            # Every key segment already ends on a 128-key boundary: the score kernel
            # only ever reads ceil(visible/128) whole blocks from a segment start,
            # so the original tensor serves directly (no pad, copy or cat kernels).
            k2d = src.contiguous()
            kbase = list(key_offsets)
        else:
            parts = []
            kbase = []
            off = 0
            ko = 0
            for b in range(B):
                lk = klens[b]
                kpad = (lk + seg - 1) // seg * seg
                piece = torch.zeros((kpad, head_dim), dtype=key.dtype, device=key.device)
                if lk:
                    piece[:lk] = src[ko : ko + lk]
                parts.append(piece)
                kbase.append(off)
                off += kpad
                ko += lk
            k2d = torch.cat(parts, dim=0) if parts else src[:0]

    return q2d, k2d, w2d, kbase


@lru_cache(maxsize=16)
def _row_metadata(device, stream, layout, sparse_mode, rows, tile_rows, qlens, klens, kbase, skip_vis):
    # The device tensors are immutable. A stream-specific cache prevents another
    # stream observing the first transfer before it finishes.
    tile_koff, tile_vis = [], []
    vis_rows = []
    for b in range(len(qlens)):
        lq, lk = qlens[b], klens[b]
        if layout == 0:
            total = rows // len(qlens)  # padded S1: every row block must be emitted
        else:
            total = (lq + tile_rows - 1) // tile_rows * tile_rows
        ntile = total // tile_rows
        for t in range(ntile):
            vmax = 0
            for k in range(tile_rows):
                row_pos = t * tile_rows + k
                v = 0
                if row_pos < lq:
                    v = max(0, min(lk, row_pos + lk - lq + 1)) if sparse_mode == 3 else lk
                vis_rows.append(v)
                vmax = max(vmax, v)
            tile_koff.append(kbase[b])
            tile_vis.append(vmax)
    work = [i for i, visible in enumerate(tile_vis) if visible > skip_vis]

    def device_ints(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    return (
        device_ints(vis_rows),
        device_ints(tile_koff),
        device_ints(tile_vis),
        device_ints(work),
        len(tile_vis),
        len(work),
        work[0] if work else 0,
        min(tile_vis, default=0),
        0 in vis_rows,
    )


def _tile_buffer(workspace, name, rows, cols, device):
    if workspace is None:
        return torch.empty((rows, cols), dtype=torch.float32, device=device)
    if name not in workspace:
        workspace[name] = torch.empty((rows, cols), dtype=torch.float32, device=device)
    # The first tile needing this buffer is the largest; the tail can be shorter.
    return workspace[name][:rows]


@tla.jit
def _store18(slab, items, out, row):
    shape = tla.make_layout(tla.make_shape(1152), tla.make_stride(1))
    words = tla.make_tensor(tla.recast_ptr(slab, dtype=tla.Int32), shape)
    with tla.vec.func(mode="simt", thread_block_dim=128):
        lane = tla.arch.thread_idx()[0]
        high = tla.Int32(0)
        for pair in tla.range_constexpr(0, 8, 1):
            left = items[lane * 16 + pair * 2]
            right = items[lane * 16 + pair * 2 + 1]
            words[lane * 9 + pair] = (left & 65535) | ((right & 65535) << 16)
            high = high | (((left >> 16) & 3) << (pair * 4)) | (((right >> 16) & 3) << (pair * 4 + 2))
        words[lane * 9 + 8] = high
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(tla.make_tensor(out.ptr + row * 1152, shape), words)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _bank_store(slab, items, out, row, short: tla.Constexpr[bool] = False):
    if tla.const_expr(short):
        _store18(slab, items, out, row)
    else:
        # Eight 20-bit token indices occupy five 32-bit words.
        words = tla.make_tensor(
            tla.recast_ptr(slab, dtype=tla.Int32), tla.make_layout(tla.make_shape(1280), tla.make_stride(1))
        )
        with tla.vec.func(mode="simt", thread_block_dim=256):
            lane = tla.arch.thread_idx()[0]
            high = tla.Int32(0)
            for pair in tla.range_constexpr(0, 4, 1):
                a = items[lane * 8 + pair * 2]
                b = items[lane * 8 + pair * 2 + 1]
                words[lane * 5 + pair] = (a & 65535) | ((b & 65535) << 16)
                high = high | (((a >> 16) & 15) << (pair * 8)) | (((b >> 16) & 15) << (pair * 8 + 4))
            words[lane * 5 + 4] = high
        tla.pipe_barrier(tla.pipes.ALL)
        dest = tla.make_tensor(out.ptr + row * 1280, tla.make_layout(tla.make_shape(1280), tla.make_stride(1)))
        tla.copy(dest, words)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _bank_expand(out: tla.Tensor, interval: tla.Tensor):
    shape = tla.make_layout(tla.make_shape(1280), tla.make_stride(1))
    final = tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
    a = tla.make_tensor(tla.allocate(1280, tla.Int32, tla.AddressSpace.ub, 256), shape)
    b = tla.make_tensor(tla.allocate(2048, tla.Int32, tla.AddressSpace.ub, 256), final)
    with tla.vector():
        for row in tla.range(interval[0] + tla.arch.block_idx(), interval[1], tla.arch.block_num()):
            tla.copy(a, tla.make_tensor(out.ptr + row * 1280, shape))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                lane = tla.arch.thread_idx()[0]
                high = a[lane * 5 + 4]
                for pair in tla.range_constexpr(0, 4, 1):
                    lo = a[lane * 5 + pair]
                    b[lane * 8 + pair * 2] = (lo & 65535) | (((high >> (pair * 8)) & 15) << 16)
                    b[lane * 8 + pair * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pair * 8 + 4)) & 15) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + row * 2048, final), b)
            tla.pipe_barrier(tla.pipes.ALL)


@lru_cache(maxsize=8)
def _bank_intervals(dev, stream, rows):
    # Each destination interval begins above the last unread packed row.
    limits = []
    stop = rows
    while stop:
        first = min(stop - 1, (stop * 5 + 7) // 8)
        limits.append((first, stop))
        stop = first
    return torch.tensor(limits, dtype=torch.int32, device=dev).unbind()


@tla.jit
def _ring_score_offset(slot, rows: tla.Constexpr[int], stride: tla.Constexpr[int], packed_output: tla.Constexpr[bool]):
    # A block stores eight score rows in the upper half of its destination slab.
    if tla.const_expr(packed_output and stride == 16384):
        slab_rows = rows // 32
        pitch = 14336 if rows == 4096 and stride == 16384 and tla.arch.block_idx() < 3 else stride
        return (tla.arch.block_idx() * slab_rows * 2048 + slab_rows * 1024 + slot % 8 * pitch).to(tla.Int64)
    if tla.const_expr(rows == 16384 and stride == 16384):
        return (tla.arch.block_idx() * 8 + slot % 8).to(tla.Int64) * tla.Int64(stride)
    return slot.to(tla.Int64) * tla.Int64(stride)


@tla.jit
def _store_packed_indices(slab, indices, scores, row, rows: tla.Constexpr[int], flat: tla.Constexpr[bool] = False):
    slab_rows = rows // 32
    base = row * 1024 - rows * 1024 if flat else row // slab_rows * slab_rows * 2048 + row % slab_rows * 1024
    words = tla.make_tensor(
        tla.recast_ptr(slab, dtype=tla.Int32), tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    )
    dest = tla.make_tensor(
        tla.recast_ptr(scores.ptr, dtype=tla.Int32) + base, tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    )
    narrow = tla.make_tensor(
        tla.recast_ptr(slab, dtype=tla.UInt16), tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
    )
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        for g in tla.range(0, 32, 1):
            v = tla.tile_view(indices, tla.make_shape(64), tla.make_coord(g)).load()
            tla.tile_view(narrow, tla.make_shape(64), tla.make_coord(g)).store(v.bitcast(tla.UInt16), pack, mask=mask)
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(dest, words)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_expand_packed_indices(out: tla.Tensor, rows: tla.Constexpr[int]):
    # Each vector block expands its slab in reverse after reading a complete group.
    word = tla.Int32
    src = tla.allocate(16384, word, tla.AddressSpace.ub, 256)
    dst = tla.allocate(32768, word, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    with tla.vector():
        block = tla.arch.block_idx()
        for step in tla.range(0, rows // 512, 1):
            group = rows // 512 - 1 - step
            si = tla.make_tensor(out.ptr + block * (rows // 32 * 2048) + group * 16384, sl)
            do = tla.make_tensor(out.ptr + block * (rows // 32 * 2048) + group * 32768, dl)
            tla.copy(st, si)
            tla.pipe_barrier(tla.pipes.ALL)
            half = tla.make_tensor(
                tla.recast_ptr(src, dtype=tla.UInt16), tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
            )
            dist = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
            with tla.vec.func(mode="simd"):
                for it in tla.range(0, 512, 1):
                    v = tla.tile_view(half, tla.make_shape(64), tla.make_coord(it)).load(params=dist).bitcast(tla.Int32)
                    tla.tile_view(dt, tla.make_shape(64), tla.make_coord(it)).store(
                        tla.bitwise_and(v, tla.full(65535, tla.Int32))
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(do, dt)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _expand_dense_banks(out: tla.Tensor, rows: tla.Constexpr[int]):
    # Each vector block expands its slab in reverse after reading a complete group.
    word = tla.Int32
    src = tla.allocate(16384, word, tla.AddressSpace.ub, 256)
    dst = tla.allocate(32768, word, tla.AddressSpace.ub, 256)
    sl = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
    dl = tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
    st = tla.make_tensor(src, sl)
    dt = tla.make_tensor(dst, dl)
    with tla.vector():
        block = tla.arch.block_idx()
        bank_rows = rows // 128
        for step in tla.range(0, bank_rows // 8, 1):
            which = step // (bank_rows // 16)
            group = step % (bank_rows // 16)
            source = rows * 1024 + block * bank_rows * 2048 + which * bank_rows * 1024 + group * 16384
            target = which * rows * 1024 + block * bank_rows * 2048 + group * 32768
            si = tla.make_tensor(out.ptr + source, sl)
            do = tla.make_tensor(out.ptr + target, dl)
            tla.copy(st, si)
            tla.pipe_barrier(tla.pipes.ALL)
            half = tla.make_tensor(
                tla.recast_ptr(src, dtype=tla.UInt16), tla.make_layout(tla.make_shape(32768), tla.make_stride(1))
            )
            dist = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
            with tla.vec.func(mode="simd"):
                for it in tla.range(0, 512, 1):
                    v = tla.tile_view(half, tla.make_shape(64), tla.make_coord(it)).load(params=dist).bitcast(tla.Int32)
                    tla.tile_view(dt, tla.make_shape(64), tla.make_coord(it)).store(
                        tla.bitwise_and(v, tla.full(65535, tla.Int32))
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(do, dt)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def stream_li_select_linear_medium(
    slab,
    scores,
    row_vis,
    ranges,
    indices,
    flags,
    band_i,
    band_n,
    strict_n,
    query,
    weights,
    key,
    tile_koff,
    row,
    rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    sample_range: tla.Constexpr[bool],
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    inline_refine: tla.Constexpr[bool],
    zero_rows: tla.Constexpr[bool],
    packed_output: tla.Constexpr[bool] = False,
) -> None:
    """Locate a conservative FP32 cutoff interval in two linear histogram passes."""
    SEG = max_k_pad
    i32, f32 = tla.Int32, tla.Float32
    values = tla.recast_ptr(slab + 0, dtype=f32)
    strict = tla.recast_ptr(slab + 16384, dtype=i32)
    band = tla.recast_ptr(slab + 32768, dtype=i32)
    h16 = tla.recast_ptr(slab + 49152, dtype=tla.Int16)
    state = tla.recast_ptr(slab + 49280, dtype=i32)
    counter = tla.recast_ptr(slab + 49344, dtype=i32)
    kth_buf = tla.recast_ptr(slab + 49408, dtype=f32)
    proposal_v = tla.recast_ptr(slab + 49472, dtype=f32)
    proposal_i = tla.recast_ptr(slab + 49728, dtype=i32)
    sort_work = tla.recast_ptr(slab + 49984, dtype=f32)
    sort_mid = tla.recast_ptr(slab + 50496, dtype=f32)
    sort_out = tla.recast_ptr(slab + 51008, dtype=f32)
    seg_l = tla.make_layout(tla.make_shape(SEG), tla.make_stride(1))
    bin_l = tla.make_layout(tla.make_shape(256), tla.make_stride(1))
    small_l = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    short_l = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    band_l = tla.make_layout(tla.make_shape(band_max), tla.make_stride(1))
    val_t = tla.make_tensor(values, seg_l)
    strict_t = tla.make_tensor(strict, seg_l)
    band_t = tla.make_tensor(band, seg_l)
    h16_t = tla.make_tensor(h16, bin_l)
    st_t = tla.make_tensor(state, small_l)
    counter_t = tla.make_tensor(counter, small_l)
    kth_t = tla.make_tensor(kth_buf, small_l)
    rr = tla.make_tensor(ranges.ptr, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    ub_min = tla.make_tensor(
        tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_max = tla.make_tensor(
        tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )
    ub_state[0] = 0

    if tla.const_expr(sample_range):
        exact_bounds = tla.recast_ptr(slab + 51520, dtype=f32)
        exact_range = tla.make_tensor(exact_bounds, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))

    if tla.const_expr(inline_refine):
        dtype = key.ptr.dtype
        # Only the first topk strict slots remain live during exact refinement.
        refine_scratch = strict + 4096
        q_local = tla.recast_ptr(refine_scratch, dtype=dtype)
        k_local = tla.recast_ptr(refine_scratch + n_head * head_dim // 2, dtype=dtype)
        k_wide = tla.recast_ptr(refine_scratch + (n_head + 1) * head_dim // 2, dtype=f32)
        q_wide = k_wide + head_dim
        ws = q_wide + head_dim * 64
        products = ws + 64
        exact = products + 64
        q_l = tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1))
        k_l = tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1))
        q_t = tla.make_tensor(q_local, q_l)
        k_t = tla.make_tensor(k_local, k_l)
        kw_t = tla.make_tensor(k_wide, k_l)
        kw2d = tla.make_tensor(k_wide, tla.make_layout(tla.make_shape(1, head_dim), tla.make_stride(head_dim, 1)))
        q64_t = tla.make_tensor(q_wide, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
        ws_t = tla.make_tensor(ws, small_l)
        prod_t = tla.make_tensor(products, small_l)
        exact_t = tla.make_tensor(exact, band_l)
        wf = tla.make_tensor(weights.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
        oi_t = tla.make_tensor(indices.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    const_slot = 0
    if tla.const_expr(not inline_refine and zero_rows and 2 * topk <= max_k_pad):
        const_slot = 1
        with tla.vec.func(mode="simd"):
            neg1 = tla.full(-1, i32)
            for group in tla.range(0, topk // 64, 1):
                tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(topk // 64 + group)).store(neg1)
        tla.pipe_barrier(tla.pipes.ALL)
    vis = row_vis[row]
    out = tla.make_tensor(indices.ptr + row * topk, short_l)
    if vis <= topk:
        if tla.const_expr(const_slot == 0):
            with tla.vec.func(mode="simd"):
                bottom = tla.full(-1, i32)
                end = tla.full(vis, i32)
                for group in tla.range(0, topk // 64, 1):
                    x = tla.arange(group * 64, dtype=i32)
                    y = tla.where(tla.cmp(x, end, "lt"), x, bottom)
                    tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(group)).store(y)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
            tla.pipe_barrier(tla.pipes.ALL)
        else:
            if vis > 0:
                with tla.vec.func(mode="simd"):
                    bottom = tla.full(-1, i32)
                    end = tla.full(vis, i32)
                    for group in tla.range(0, topk // 64, 1):
                        x = tla.arange(group * 64, dtype=i32)
                        y = tla.where(tla.cmp(x, end, "lt"), x, bottom)
                        tla.tile_view(strict_t, tla.make_shape(64), tla.make_coord(group)).store(y)
                tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(const_slot)))
    else:
        lower = ub_min[row % 4] - delta
        span = ub_max[row % 4] + delta - lower
        if span > 0.0:
            source = tla.make_tensor(scores.ptr + _ring_score_offset(row % 256, rows, SEG, packed_output), seg_l)
            # Only the visible prefix [0, vis) is ever read by the
            # histogram/emit passes.  Copy it in fixed CHUNK tiles
            # instead of the whole padded row (max_k_pad can be 4x
            # larger than vis for small sequences), which cuts the
            # selector's HBM read volume.
            CHUNK = 2048 if packed_output else 8192
            chunks = (vis + CHUNK - 1) // CHUNK
            for ch in tla.range(0, chunks, 1):
                tla.copy(
                    tla.tile_view(val_t, tla.make_shape(CHUNK), tla.make_coord(ch)),
                    tla.tile_view(source, tla.make_shape(CHUNK), tla.make_coord(ch)),
                )
            tla.pipe_barrier(tla.pipes.ALL)
            use_native_window = False
            width = span / 255.0
            above_lo = lower
            if packed_output or vis % 256 == 0:
                li_native_window(
                    values,
                    tla.recast_ptr(h16, dtype=tla.UInt16),
                    state,
                    kth_buf,
                    vis.to(i32),
                    tla.Int32(topk),
                    rr[row, 0].to(f32),
                    rr[row, 1].to(f32),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                if st_t[0] > 0:
                    width = kth_t[1] - kth_t[0]
                    above_lo = kth_t[0] - delta * 0.25
                    use_native_window = True
            if not use_native_window:
                if tla.const_expr(sample_range):
                    li_exact_medium_range(exact_bounds, values, vis.to(i32))
                    tla.pipe_barrier(tla.pipes.ALL)
                    lower = exact_range[0] - delta
                    span = exact_range[64] + delta - lower
                    width = span / 255.0
                _li_hist_row_inclusive(val_t, source, h16_t, vis, lower, 255.0 / span, SEG, True)
                _li_find_inclusive_bin(h16_t, st_t, vis - topk + 1)
                above_lo = lower + st_t[0].to(f32) * width - delta * 0.25
            li_emit_medium(values, strict, band, counter, vis.to(i32), above_lo - delta, above_lo + width + 1.5 * delta)
            tla.pipe_barrier(tla.pipes.ALL)
            proposal_strict = counter_t[0]
            proposal_band = counter_t[1]
            if proposal_strict < topk and proposal_strict + proposal_band >= topk and proposal_band <= 256:
                li_tight_medium(
                    values,
                    strict,
                    band,
                    counter,
                    proposal_v,
                    proposal_i,
                    sort_work,
                    sort_mid,
                    sort_out,
                    tla.Int32(topk),
                    tla.Float32(delta),
                )
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                fine_span = width + delta * 0.5
                _li_hist_row_inclusive(val_t, source, h16_t, vis, above_lo, 255.0 / fine_span, SEG, True)
                _li_find_inclusive_bin(h16_t, st_t, vis - topk + 1)
                fine_width = fine_span / 255.0
                cut_lo = above_lo + st_t[0].to(f32) * fine_width - 1.125 * delta
                cut_hi = cut_lo + fine_width + 2.25 * delta
                li_emit_medium(values, strict, band, counter, vis.to(i32), cut_lo.to(f32), cut_hi.to(f32))
                tla.pipe_barrier(tla.pipes.ALL)
                coarse_strict = counter_t[0]
                coarse_band = counter_t[1]
                if coarse_strict < topk and coarse_strict + coarse_band > topk and coarse_band <= 16:
                    with tla.vec.func(mode="simt", thread_block_dim=256):
                        tid_cut = tla.arch.thread_idx()[0]
                        if tid_cut < coarse_band:
                            candidate_idx = band_t[tid_cut]
                            candidate_value = val_t[candidate_idx]
                            local_rank = tla.Int32(0)
                            for probe in tla.range(0, coarse_band, 1):
                                other_idx = band_t[probe]
                                other_value = val_t[other_idx]
                                if other_value > candidate_value:
                                    local_rank = local_rank + 1
                                else:
                                    if other_value == candidate_value and other_idx < candidate_idx:
                                        local_rank = local_rank + 1
                            if local_rank == topk - coarse_strict - 1:
                                kth_t[0] = candidate_value
                        tla.arch.sync_threads()
                        if tid_cut == 0:
                            approximate_kth = kth_t[0]
                            keep_strict = coarse_strict
                            keep_band = tla.Int32(0)
                            for lane in tla.range(0, coarse_band, 1):
                                key_idx = band_t[lane]
                                deviation = val_t[key_idx] - approximate_kth
                                if deviation > delta:
                                    strict_t[keep_strict] = key_idx
                                    keep_strict = keep_strict + 1
                                else:
                                    if deviation >= -delta:
                                        band_t[keep_band] = key_idx
                                        keep_band = keep_band + 1
                            counter_t[0] = keep_strict
                            counter_t[1] = keep_band
                    tla.pipe_barrier(tla.pipes.ALL)
            ns, nb = counter_t[0], counter_t[1]
            if ns <= topk and ns + nb >= topk and nb <= band_max:
                covered = ns + nb == topk
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    tid = tla.arch.thread_idx()[0]
                    if tid == 0:
                        flags[row] = 0
                        ub_state[0] = 0
                        band_n[row] = 0 if covered else nb
                        strict_n[row] = ns
                    if covered:
                        for pat in tla.range(tid, nb, 256):
                            strict_t[ns + pat] = band_t[pat]
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(not packed_output):
                    tla.copy(out, tla.tile_view(strict_t, tla.make_shape(topk), tla.make_coord(0)))
                if not covered:
                    if tla.const_expr(inline_refine):
                        gq = tla.make_tensor(query.ptr + row.to(tla.Int64) * tla.Int64(n_head * head_dim), q_l)
                        tla.copy(q_t, gq)
                        tla.pipe_barrier(tla.pipes.ALL)
                        result_indices = strict_t if packed_output else oi_t
                        _li_refine_medium_row(
                            q_t,
                            k_t,
                            k_local,
                            kw_t,
                            k_wide,
                            kw2d,
                            q64_t,
                            ws_t,
                            prod_t,
                            exact_t,
                            band_t,
                            wf,
                            key,
                            result_indices,
                            oi_t,
                            row,
                            nb,
                            ns,
                            tile_koff[row // tile_rows],
                            n_head,
                            head_dim,
                            topk,
                            True,
                            False,
                            packed_output,
                        )
                    else:
                        band_dst = band_i.ptr + row * band_max
                        if nb <= 64:
                            bo_first = tla.make_tensor(
                                band_dst, tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                            )
                            tla.copy(bo_first, tla.tile_view(band_t, tla.make_shape(64), tla.make_coord(0)))
                        else:
                            bo = tla.make_tensor(band_dst, band_l)
                            tla.copy(bo, tla.tile_view(band_t, tla.make_shape(band_max), tla.make_coord(0)))
                if tla.const_expr(packed_output):
                    _store_packed_indices(slab, strict_t, scores, row, rows)
            else:
                if tla.const_expr(sample_range):
                    li_exact_medium_range(exact_bounds, values, vis.to(i32))
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    if tla.arch.thread_idx()[0] == 0:
                        if tla.const_expr(sample_range):
                            rr[row, 0] = exact_range[0]
                            rr[row, 1] = exact_range[64]
                            ub_min[row % 4] = exact_range[0]
                            ub_max[row % 4] = exact_range[64]
                        flags[row] = 4
                        ub_state[0] = 4
                        band_n[row] = 0
                        strict_n[row] = 0
        else:
            if tla.const_expr(sample_range):
                source = tla.make_tensor(scores.ptr + _ring_score_offset(row % 256, rows, SEG, packed_output), seg_l)
                tla.copy(val_t, source)
                tla.pipe_barrier(tla.pipes.ALL)
                li_exact_medium_range(exact_bounds, values, vis.to(i32))
                tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                if tla.arch.thread_idx()[0] == 0:
                    if tla.const_expr(sample_range):
                        rr[row, 0] = exact_range[0]
                        rr[row, 1] = exact_range[64]
                        ub_min[row % 4] = exact_range[0]
                        ub_max[row % 4] = exact_range[64]
                    flags[row] = 4
                    ub_state[0] = 4
                    band_n[row] = 0
                    strict_n[row] = 0
        tla.pipe_barrier(tla.pipes.ALL)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def stream_li_topk(
    slab,
    scores,
    row_vis,
    row_range,
    out_idx,
    thr,
    dirty,
    r,
    max_k_pad: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    range_pad: tla.Constexpr[float],
    check_dirty: tla.Constexpr[int],
    one_row: tla.Constexpr[bool] = False,
    packed_output: tla.Constexpr[bool] = False,
    packed20: tla.Constexpr[bool] = False,
    packed16: tla.Constexpr[bool] = False,
) -> None:
    """Exact per-row TopK (topk largest visible scores, ties by ascending index).

    1 linear-bin histogram read -> 1 candidate collect read -> in-UB 4-level key
    radix for the exact k-th value -> SIMT compaction. O(vis) vector work with no
    per-element scalar scan; the only scalar work is O(candidates).
    """
    SEG = 4096
    MB = max(4096, topk)
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.recast_ptr(slab + 0, dtype=f32)
    hist16 = tla.recast_ptr(slab + 8192, dtype=tla.Int16)
    hist32 = tla.recast_ptr(slab + 8320, dtype=i32)
    sh = tla.recast_ptr(slab + 8576, dtype=i32)
    sh2 = tla.recast_ptr(slab + 8832, dtype=i32)
    cand_v = tla.recast_ptr(slab + 9088, dtype=f32)
    cand_i = tla.recast_ptr(slab + 13184, dtype=i32)
    stage_v = tla.recast_ptr(slab + 17280, dtype=f32)
    stage_i = tla.recast_ptr(slab + 19392, dtype=i32)
    cnt = tla.recast_ptr(slab + 21504, dtype=i32)
    sc = tla.recast_ptr(slab + 22528, dtype=i32)
    kf = tla.recast_ptr(slab + 22592, dtype=f32)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh_t = tla.make_tensor(sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh2_t = tla.make_tensor(sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cand_v_t = tla.make_tensor(cand_v, tla.make_layout(tla.make_shape(MB), tla.make_stride(1)))
    cand_i_t = tla.make_tensor(cand_i, tla.make_layout(tla.make_shape(MB), tla.make_stride(1)))
    stage_v_t = tla.make_tensor(stage_v, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    stage_i_t = tla.make_tensor(stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    kf_t = tla.make_tensor(kf, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    thr_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    ub_min = tla.make_tensor(
        tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_max = tla.make_tensor(
        tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )
    ub_thr = tla.make_tensor(
        tla.recast_ptr(slab + 54352, dtype=tla.Float32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )

    dt = tla.Int32(1)
    if tla.const_expr(check_dirty == 1):
        dt = ub_state[2]
    if dt != 0:
        vis = row_vis[r]
        if tla.const_expr(one_row):
            lo_v = row_range[r, 0] - range_pad
            hi_v = row_range[r, 1] + range_pad
        else:
            lo_v = ub_min[r % 4] - range_pad
            hi_v = ub_max[r % 4] + range_pad
        row_t = tla.make_tensor(
            scores.ptr
            + _ring_score_offset(
                tla.arch.block_idx() if one_row else tla.arch.block_idx() * 8 + r % 8, rows, max_k_pad, packed_output
            ),
            tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
        )
        with tla.vec.func(mode="simd"):
            pad_i = tla.full(-1, tla.Int32)
            pad_f = tla.full(float("-inf"), tla.Float32)
            for p in tla.range_constexpr(0, (topk + 63) // 64, 1):
                tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(pad_i)
                tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(pad_f)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT):
            tz = tla.arch.thread_idx()[0]
            if tz == 0:
                thr_t[r] = tla.Float32(float("nan"))
                ub_thr[0] = tla.Float32(float("nan"))
        tla.pipe_barrier(tla.pipes.ALL)

        span = hi_v - lo_v
        if vis <= topk:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tg = tla.arch.thread_idx()[0]
                for j in tla.range(tg, vis, SIMT):
                    stage_i_t[j] = j
                    stage_v_t[j] = row_t[j]
            tla.pipe_barrier(tla.pipes.ALL)
        else:
            if span <= 0.0:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tv = tla.arch.thread_idx()[0]
                    if tv == 0:
                        thr_t[r] = lo_v
                        ub_thr[0] = lo_v
                    for jc in tla.range(tv, topk, SIMT):
                        stage_i_t[jc] = jc
                        stage_v_t[jc] = lo_v
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                sc_a = 255.0 / span
                d_v = span / 255.0
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    ti0 = tla.arch.thread_idx()[0]
                    if ti0 == 0:
                        sc_t[20] = topk
                        sc_t[9] = topk
                        sc_t[8] = topk
                tla.pipe_barrier(tla.pipes.ALL)
                _li_hist_row(seg_t, row_t, hist16_t, hist32_t, vis, lo_v, sc_a, SEG)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    ts = tla.arch.thread_idx()[0]
                    if ts == 0:
                        sc_t[1] = topk
                    tla.arch.sync_threads()
                    _li_scan(hist32_t, sh_t, sh2_t, sc_t)
                tla.pipe_barrier(tla.pipes.ALL)
                thr0 = lo_v + (sc_t[0].to(tla.Float32) - 0.5) * d_v
                _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, thr0, SEG, SIMT, MB)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tm = tla.arch.thread_idx()[0]
                    if tm == 0:
                        sc_t[1] = topk
                        sc_t[9] = sc_t[20]
                tla.pipe_barrier(tla.pipes.ALL)
                if sc_t[20] > MB:
                    radix_seg_t = tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0))
                    for level1 in tla.range_constexpr(0, 4, 1):
                        _li_radix_byte(
                            cand_v_t, radix_seg_t, row_t, hist16_t, hist32_t, sh_t, sh2_t, sc_t, vis, level1, SEG, True
                        )
                    _li_thr_from_bytes(sc_t, kf_t)
                    _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, kf_t[0], SEG, SIMT, topk, 1)
                    _li_collect(seg_t, row_t, cand_v_t, cand_i_t, cnt_t, sc_t, vis, kf_t[0], SEG, SIMT, topk, 2)
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        if tla.arch.thread_idx()[0] == 0:
                            sc_t[20] = topk
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    for level2 in tla.range_constexpr(0, 4, 1):
                        _li_radix_byte(
                            cand_v_t, cand_v_t, row_t, hist16_t, hist32_t, sh_t, sh2_t, sc_t, vis, level2, MB, False
                        )
                    _li_thr_from_bytes(sc_t, kf_t)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tk2 = tla.arch.thread_idx()[0]
                    if tk2 == 0:
                        thr_t[r] = kf_t[0]
                        ub_thr[0] = kf_t[0]
                tla.pipe_barrier(tla.pipes.ALL)
                # compact winners into the staging buffers in index order
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    te = tla.arch.thread_idx()[0]
                    nc = sc_t[20]
                    if nc > MB:
                        nc = MB
                    per = (nc + SIMT - 1) // SIMT
                    b0 = te * per
                    e0 = b0 + per
                    if e0 > nc:
                        e0 = nc
                    thr_v = kf_t[0]
                    g1 = tla.Int32(0)
                    g2 = tla.Int32(0)
                    g3 = tla.Int32(0)
                    for ie in tla.range(b0, e0, 1):
                        xve = cand_v_t[ie]
                        if xve > thr_v:
                            g1 = g1 + 1
                        if xve == thr_v:
                            g2 = g2 + 1
                        if xve - thr_v <= 1.0e-3:
                            if xve - thr_v >= -1.0e-3:
                                g3 = g3 + 1
                    cnt_t[te] = g1
                    cnt_t[300 + te] = g2
                    cnt_t[600 + te] = g3
                    tla.arch.sync_threads()
                    for st in tla.range_constexpr(0, 8, 1):
                        step = 1 << st
                        v1 = tla.Int32(0)
                        v2 = tla.Int32(0)
                        if te >= step:
                            v1 = cnt_t[te - step]
                            v2 = cnt_t[300 + te - step]
                        v3 = tla.Int32(0)
                        if te >= step:
                            v3 = cnt_t[600 + te - step]
                        tla.arch.sync_threads()
                        cnt_t[te] = cnt_t[te] + v1
                        cnt_t[300 + te] = cnt_t[300 + te] + v2
                        cnt_t[600 + te] = cnt_t[600 + te] + v3
                        tla.arch.sync_threads()
                    tot_gt = cnt_t[SIMT - 1]
                    if te == 0:
                        # k-th value isolated by more than 1e-3? then no
                        # fp32 tie can flip the set: skip the exact pass.
                        if cnt_t[600 + SIMT - 1] <= 1:
                            thr_t[r] = tla.Float32(float("nan"))
                            ub_thr[0] = tla.Float32(float("nan"))
                    need = topk - tot_gt
                    qbase = cnt_t[300 + te] - g2
                    quota = need - qbase
                    if quota < 0:
                        quota = 0
                    if quota > g2:
                        quota = g2
                    p = cnt_t[te] - g1
                    q = tot_gt + qbase
                    for iw in tla.range(b0, e0, 1):
                        xvw = cand_v_t[iw]
                        if xvw > thr_v:
                            stage_v_t[p] = xvw
                            stage_i_t[p] = cand_i_t[iw]
                            p = p + 1
                        else:
                            if xvw == thr_v:
                                if quota > 0:
                                    stage_v_t[q] = xvw
                                    stage_i_t[q] = cand_i_t[iw]
                                    q = q + 1
                                    quota = quota - 1
                tla.pipe_barrier(tla.pipes.ALL)

        out_i = tla.make_tensor(
            out_idx.ptr + r * topk,
            tla.make_layout(tla.make_shape(topk), tla.make_stride(1)),
        )
        if tla.const_expr(packed20):
            _bank_store(slab, stage_i_t, out_idx, r, rows == 1024 and max_k_pad == 102400)
        elif tla.const_expr(packed16):
            words16 = tla.make_tensor(
                tla.recast_ptr(slab, dtype=tla.Int32), tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
            )
            with tla.vec.func(mode="simt", thread_block_dim=256):
                lane = tla.arch.thread_idx()[0]
                for pr in tla.range_constexpr(0, 4, 1):
                    a = stage_i_t[lane * 8 + pr * 2]
                    b = stage_i_t[lane * 8 + pr * 2 + 1]
                    words16[lane * 4 + pr] = (a & 65535) | ((b & 65535) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            dest16 = tla.make_tensor(
                out_idx.ptr + r.to(tla.Int64) * tla.Int64(1024),
                tla.make_layout(tla.make_shape(1024), tla.make_stride(1)),
            )
            tla.copy(dest16, words16)
        elif tla.const_expr(packed_output):
            _store_packed_indices(slab, stage_i_t, scores, r, rows, max_k_pad > 16384)
        else:
            tla.copy(
                tla.tile_view(out_i, tla.make_shape(topk), tla.make_coord(0)),
                tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)),
            )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def stream_li_exact(
    slab,
    q,
    w,
    key,
    scores,
    row_vis,
    thr,
    tko,
    blen,
    dirty,
    r,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    one_row: tla.Constexpr[bool] = False,
    packed_output: tla.Constexpr[bool] = False,
) -> None:
    SEG = band_max  # one scan window per band capacity keeps every match refinable
    SIMT = 256
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.recast_ptr(slab + 0, dtype=f32)
    q64 = tla.recast_ptr(slab + 2048, dtype=f32)
    k64 = tla.recast_ptr(slab + 10240, dtype=f32)
    acc_ub = tla.recast_ptr(slab + 18432, dtype=f32)
    wv_ub = tla.recast_ptr(slab + 18496, dtype=f32)
    prod_ub = tla.recast_ptr(slab + 18560, dtype=f32)
    band_i = tla.recast_ptr(slab + 18624, dtype=i32)
    band_v = tla.recast_ptr(slab + 19648, dtype=f32)
    cnt = tla.recast_ptr(slab + 20672, dtype=i32)
    sc = tla.recast_ptr(slab + 21312, dtype=i32)
    hist16 = tla.recast_ptr(slab + 21376, dtype=tla.Int16)
    hist32 = tla.recast_ptr(slab + 21504, dtype=i32)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    k64_t = tla.make_tensor(k64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    acc_t = tla.make_tensor(acc_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    band_i_t = tla.make_tensor(band_i, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    band_v_t = tla.make_tensor(band_v, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(600), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    qf = tla.make_tensor(q.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    kf = tla.make_tensor(key.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    blen_t = tla.make_tensor(blen.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    dirty_t = tla.make_tensor(dirty.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )
    ub_thr = tla.make_tensor(
        tla.recast_ptr(slab + 54352, dtype=tla.Float32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )

    vis = row_vis[r]
    t = ub_thr[0]
    row_t = tla.make_tensor(
        scores.ptr
        + _ring_score_offset(
            tla.arch.block_idx() if one_row else tla.arch.block_idx() * 8 + r % 8, rows, max_k_pad, packed_output
        ),
        tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        ti = tla.arch.thread_idx()[0]
        if ti == 0:
            blen_t[r] = 0
            dirty_t[r] = 0
            ub_state[2] = 0
    tla.pipe_barrier(tla.pipes.ALL)
    if t < 1.0e38:
        if vis > 0:
            kbase = tko_t[r // tile_rows]
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tw = tla.arch.thread_idx()[0]
                if tw < 64:
                    vw = tla.Float32(0.0)
                    if tw < n_head:
                        vw = wf[r * n_head + tw].to(tla.Float32)
                    wv_t[tw] = vw
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tb = tla.arch.thread_idx()[0]
                if tb < 64:
                    for d in tla.range(0, head_dim, 1):
                        v = tla.Float32(0.0)
                        if tb < n_head:
                            v = qf[(r * n_head + tb) * head_dim + d].to(f32)
                        q64_t[d * 64 + tb] = v
            tla.pipe_barrier(tla.pipes.ALL)

            for seg in tla.range(0, (vis + SEG - 1) // SEG, 1):
                _li_band_scan(
                    seg_t,
                    row_t,
                    band_i_t,
                    band_v_t,
                    cnt_t,
                    sc_t,
                    hist16_t,
                    hist32_t,
                    vis,
                    t,
                    seg,
                    SEG,
                    SIMT,
                    band_max,
                    delta,
                )
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    tn = tla.arch.thread_idx()[0]
                    if tn == 0:
                        blen_t[r] = blen_t[r] + sc_t[20]
                        nb = sc_t[20]
                        if nb > band_max:
                            nb = band_max
                        sc_t[9] = nb
                tla.pipe_barrier(tla.pipes.ALL)
                for jb in tla.range(0, sc_t[9], 1):
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tk = tla.arch.thread_idx()[0]
                        if tk < 64:
                            for d2 in tla.range(0, head_dim, 1):
                                v2 = tla.Float32(0.0)
                                if tk < n_head:
                                    v2 = kf[(kbase + band_i_t[jb]) * head_dim + d2].to(f32)
                                k64_t[d2 * 64 + tk] = v2
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        acc = tla.full(0.0, f32)
                        for d3 in tla.range(0, head_dim, 1):
                            a = tla.tile_view(q64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                            b = tla.tile_view(k64_t, tla.make_shape(64), tla.make_coord(d3)).load()
                            acc = li_fma(a, b, acc)
                        tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(0)).store(acc)
                    tla.pipe_barrier(tla.pipes.ALL)
                    # relu and x w in SIMD so the multiply rounds exactly once
                    # (a scalar mul+add would be contracted into an FMA and
                    # would not reproduce the golden's separate rounding).
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, f32)
                        m64, _ = tla.update_mask(64, f32)
                        a64 = tla.tile_view(acc_t, tla.make_shape(64), tla.make_coord(0)).load()
                        r64 = tla.max(a64, zero_f, mask=m64)
                        w64 = tla.tile_view(wv_t, tla.make_shape(64), tla.make_coord(0)).load()
                        p64 = tla.mul(r64, w64, mask=m64)
                        tla.tile_view(prod_t, tla.make_shape(64), tla.make_coord(0)).store(p64)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                        tr = tla.arch.thread_idx()[0]
                        if tr == 0:
                            a0 = tla.Float32(0.0)
                            a1 = tla.Float32(0.0)
                            for h in tla.range(0, n_head // 2, 1):
                                a0 = a0 + prod_t[h]
                            for h2 in tla.range(n_head // 2, n_head, 1):
                                a1 = a1 + prod_t[h2]
                            ex = a0 + a1
                            row_t[band_i_t[jb]] = ex
                            ac = tla.Int32(0)
                            if band_v_t[jb] > t:
                                ac = tla.Int32(2)
                            if band_v_t[jb] == t:
                                ac = tla.Int32(1)
                            ec = tla.Int32(0)
                            if ex > t:
                                ec = tla.Int32(2)
                            if ex == t:
                                ec = tla.Int32(1)
                            if ac != ec:
                                dirty_t[r] = tla.Int32(1)
                                ub_state[2] = tla.Int32(1)
                    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_ring16(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    rv: tla.Tensor,
    out: tla.Tensor,
    flags: tla.Tensor,
    bn: tla.Tensor,
    sn: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    blen: tla.Tensor,
    wf: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    sample_range: tla.Constexpr[bool],
    first_tile: tla.Constexpr[int],
    packed_output: tla.Constexpr[bool] = False,
) -> None:
    slab = tla.allocate(54400, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = tile_rows * n_head
    half_m = tile_m // 2
    rows_per_aiv = tile_rows // 2
    kblock = 128

    l1_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    raw_ub = (
        tla.recast_ptr(slab + 0, dtype=tla.Float32),
        tla.recast_ptr(slab + 16384, dtype=tla.Float32),
    )
    score_ub = (
        tla.recast_ptr(slab + 32768, dtype=tla.Float32),
        tla.recast_ptr(slab + 33280, dtype=tla.Float32),
    )
    w_ub = tla.recast_ptr(slab + 33792, dtype=tla.Float32)
    if tla.const_expr(w.ptr.dtype == tla.Float32):
        w_input = w_ub
    else:
        w_input = tla.recast_ptr(slab + 34048, dtype=w.ptr.dtype)
    mm_ub = tla.recast_ptr(slab + 34176, dtype=tla.Float32)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))

    m_l1q = tla.mutex(resource="li_l1q", id=0)
    m_l1k = (
        tla.mutex(resource="li_l1k0", id=1),
        tla.mutex(resource="li_l1k1", id=2),
    )
    m_l0q = tla.mutex(resource="li_l0q", id=3)
    m_l0k = (
        tla.mutex(resource="li_l0k0", id=4),
        tla.mutex(resource="li_l0k1", id=5),
    )
    m_l0c = (
        tla.mutex(resource="li_l0c0", id=6),
        tla.mutex(resource="li_l0c1", id=10),
    )
    m_w = tla.mutex(resource="li_w", id=7)
    m_score = (
        tla.mutex(resource="li_score0", id=8),
        tla.mutex(resource="li_score1", id=9),
    )

    ready = (
        tla.cross_flag("li_ready_0", mode=4),
        tla.cross_flag("li_ready_1", mode=4),
    )
    free = (
        tla.cross_flag("li_free_0", mode=4),
        tla.cross_flag("li_free_1", mode=4),
    )

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock),
        tla.make_stride(kblock, 1),
        layoutTag=tla.arch.RowMajor,
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        for tile_index in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_index
            if tla.const_expr(packed_output and ntiles == 512):
                core = tla.arch.block_idx()
                wave = tile_index // 32
                task = core * 16 + wave if core < 3 else 48 + core - 3 + wave * 29
            vis = tile_vis[task]
            koff = tile_koff[task]
            gm_q = tla.make_tensor(
                q.ptr + task * tile_m * head_dim,
                tla.make_layout(
                    tla.make_shape(tile_m, head_dim),
                    tla.make_stride(head_dim, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_q_t, gm_q)
            m_l1q.unlock(pipe=tla.pipes.MTE2)
            l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE1)
            m_l0q.lock(pipe=tla.pipes.MTE1)
            tla.copy(l0_q_t, l1_q_t)
            m_l0q.unlock(pipe=tla.pipes.MTE1)
            m_l1q.unlock(pipe=tla.pipes.MTE1)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    gm_k = tla.make_tensor(
                        k.ptr + (koff + kb * kblock) * head_dim,
                        tla.make_layout(
                            tla.make_shape(head_dim, kblock),
                            tla.make_stride(1, head_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_k_t, gm_k)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE2)

                    l0_k_t = tla.make_tensor_like(l0_k[slot], l1_k_t, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                    m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_k_t, l1_k_t)
                    m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE1)

                    m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                    m_l0q.lock(pipe=tla.pipes.CUBE)
                    m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                    tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=True)
                    m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                    m_l0q.unlock(pipe=tla.pipes.CUBE)
                    m_l0c[slot].unlock(pipe=tla.pipes.CUBE)

                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=1)
                    raw_t = tla.make_tensor(raw_ub[slot], raw_layout)
                    m_l0c[slot].lock(pipe=tla.pipes.FIX)
                    tla.copy(
                        raw_t,
                        c_t[slot],
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                    )
                    m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        for tile_index in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_index
            if tla.const_expr(packed_output and ntiles == 512):
                core = tla.arch.block_idx()
                wave = tile_index // 32
                task = core * 16 + wave if core < 3 else 48 + core - 3 + wave * 29
            vis = tile_vis[task]
            gm_w = tla.make_tensor(
                w.ptr + task * tile_m,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            w_t = tla.make_tensor(
                w_input,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                ),
            )
            m_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_t, gm_w)
            m_w.unlock(pipe=tla.pipes.MTE2)
            w_2d = tla.make_tensor(
                w_ub,
                tla.make_layout(
                    tla.make_shape(tile_rows, n_head),
                    tla.make_stride(n_head, 1),
                ),
            )
            with tla.vec.func(mode="simd"):
                pinf = tla.full(float("inf"), tla.Float32)
                ninf = tla.full(float("-inf"), tla.Float32)
                for rm in tla.range_constexpr(0, rows_per_aiv, 1):
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2)).store(pinf)
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2 + 1)).store(ninf)
            tla.pipe_barrier(tla.pipes.ALL)
            m_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(w.ptr.dtype != tla.Float32):
                cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    lane_w = tla.arch.thread_idx()[0]
                    for weight_pos in tla.range(lane_w, tile_m, 256):
                        cooked[weight_pos] = w_t[weight_pos].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                    raw_view = tla.make_tensor(
                        raw_ub[slot],
                        tla.make_layout(
                            tla.make_shape(half_m * kblock),
                            tla.make_stride(1),
                        ),
                    )
                    score_view = tla.make_tensor(
                        score_ub[slot],
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(kblock, 1),
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        half_h = n_head // 2
                        for r in tla.range_constexpr(0, rows_per_aiv, 1):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                            accb0 = tla.full(0.0, tla.Float32)
                            accb1 = tla.full(0.0, tla.Float32)
                            # Interleave independent half-head accumulators.
                            for head in tla.range(0, half_h, 1):
                                w_reg = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 0)
                                )
                                qk0 = tla.max(h0.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc0 = li_fma(qk0, w_reg, acc0)
                                else:
                                    acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                h1 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 1)
                                )
                                qk1 = tla.max(h1.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc1 = li_fma(qk1, w_reg, acc1)
                                else:
                                    acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                                head2 = head + half_h
                                w_regb = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 0)
                                )
                                qk0b = tla.max(h0b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb0 = li_fma(qk0b, w_regb, accb0)
                                else:
                                    accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                h1b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 1)
                                )
                                qk1b = tla.max(h1b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb1 = li_fma(qk1b, w_regb, accb1)
                                else:
                                    accb1 = tla.add(accb1, tla.mul(qk1b, w_regb, mask=mask64), mask=mask64)
                            acc0 = tla.add(acc0, accb0, mask=mask64)
                            acc1 = tla.add(acc1, accb1, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 0),
                            ).store(acc0, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 1),
                            ).store(acc1, mask=mask64)
                            if not sample_range or kb % 8 == 0:
                                bmin = tla.min(acc0, acc1, mask=mask64)
                                bmax = tla.max(acc0, acc1, mask=mask64)
                                pmax = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).load()
                                pmin = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).load()
                                tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).store(
                                    tla.min(bmin, pmin, mask=mask64)
                                )
                                tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).store(
                                    tla.max(bmax, pmax, mask=mask64)
                                )
                    m_score[slot].unlock(pipe=tla.pipes.VECTOR)
                    if pair + 1 < n_pairs:
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                    pitch = 14336 if packed_output and ntiles == 512 and tla.arch.block_idx() < 3 else max_k_pad
                    gm_score = tla.make_tensor(
                        scores.ptr
                        + _ring_score_offset(
                            (task % 32) * tile_rows + sub_id * rows_per_aiv, ntiles * 8, max_k_pad, packed_output
                        )
                        + kb * kblock,
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(pitch, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.MTE3)
                    tla.copy(gm_score, score_view)
                    m_score[slot].unlock(pipe=tla.pipes.MTE3)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mred, _ = tla.update_mask(64, tla.Float32)
                for rm3 in tla.range_constexpr(0, rows_per_aiv, 1):
                    mnv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).load()
                    mxv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).load()
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).store(
                        tla.full(mnv.reduce(tla.ReductionOp.MIN, mask=mred), tla.Float32)
                    )
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).store(
                        tla.full(mxv.reduce(tla.ReductionOp.MAX, mask=mred), tla.Float32)
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            ub_min = tla.make_tensor(
                tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            )
            ub_max = tla.make_tensor(
                tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            )
            ub_state = tla.make_tensor(
                tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
            )
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
                        ub_min[rm2] = mm_t[rm2 * 128]
                        ub_max[rm2] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
            for rsub in tla.range(0, rows_per_aiv, 1):
                ring_row = task * tile_rows + sub_id * rows_per_aiv + rsub
                stream_li_select_linear_medium(
                    slab,
                    scores,
                    rv,
                    row_range,
                    out,
                    flags,
                    flags,
                    bn,
                    sn,
                    q,
                    w,
                    k,
                    tile_koff,
                    ring_row,
                    ntiles * 8,
                    16384,
                    2048,
                    1024,
                    _BAND,
                    sample_range,
                    32,
                    128,
                    8,
                    True,
                    False,
                    packed_output,
                )
                tla.pipe_barrier(tla.pipes.ALL)
                if ub_state[0] != 0:
                    stream_li_topk(
                        slab,
                        scores,
                        rv,
                        row_range,
                        out,
                        thr,
                        dirty,
                        ring_row,
                        16384,
                        2048,
                        ntiles * 8,
                        0.0,
                        0,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    stream_li_exact(
                        slab,
                        q,
                        wf,
                        k,
                        scores,
                        rv,
                        thr,
                        tile_koff,
                        blen,
                        dirty,
                        ring_row,
                        32,
                        128,
                        8,
                        16384,
                        ntiles * 8,
                        1024,
                        _BAND,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    stream_li_topk(
                        slab,
                        scores,
                        rv,
                        row_range,
                        out,
                        thr,
                        dirty,
                        ring_row,
                        16384,
                        2048,
                        ntiles * 8,
                        _BAND,
                        1,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
            tla.pipe_barrier(tla.pipes.ALL)
            for last_slot in (0, 1):
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _init_direct16(raw: tla.Tensor, rows: tla.Constexpr[int]):
    tiles = rows // 8
    if tla.const_expr(rows == 4096):
        start = 262144 - 16384
        vis_pos = start
        flags_pos = start + rows
        rng_pos = start + 524288
        off_pos = rng_pos + 2 * rows
        end_pos = off_pos + tiles
    else:
        off_pos = rows * 2048 - 8 * rows - 2 * tiles
        end_pos = off_pos + tiles
        vis_pos = off_pos + 2 * tiles
        flags_pos = vis_pos + rows
    row_l = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
    tile_l = tla.make_layout(tla.make_shape(tiles), tla.make_stride(1))
    rv = tla.make_tensor(raw.ptr + vis_pos, row_l)
    flags = tla.make_tensor(raw.ptr + flags_pos, row_l)
    tile_koff = tla.make_tensor(raw.ptr + off_pos, tile_l)
    tile_vis = tla.make_tensor(raw.ptr + end_pos, tile_l)
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=256):
            i = tla.arch.block_idx() * 256 + tla.arch.thread_idx()[0]
            rv[i] = 16384 - rows + i + 1
            flags[i] = 0
            if i < tiles:
                tile_koff[i] = 0
                tile_vis[i] = 16384 - rows + i * 8 + 8


@tla.kernel
def _compute_direct16(q: tla.Tensor, k: tla.Tensor, w: tla.Tensor, raw: tla.Tensor, rows: tla.Constexpr[int]):
    tiles = rows // 8
    if tla.const_expr(rows == 4096):
        start = 262144 - 16384
        vis_pos = start
        flags_pos = start + rows
        bn_pos = start + 2 * rows
        sn_pos = start + 3 * rows
        thr_pos = start + 262144
        dirty_pos = thr_pos + rows
        blen_pos = thr_pos + 2 * rows
        rng_pos = start + 524288
        off_pos = rng_pos + 2 * rows
        end_pos = off_pos + tiles
    else:
        off_pos = rows * 2048 - 8 * rows - 2 * tiles
        end_pos = off_pos + tiles
        vis_pos = off_pos + 2 * tiles
        flags_pos = vis_pos + rows
        bn_pos = vis_pos + 2 * rows
        sn_pos = vis_pos + 3 * rows
        thr_pos = vis_pos + 4 * rows
        dirty_pos = vis_pos + 5 * rows
        blen_pos = vis_pos + 6 * rows
        rng_pos = off_pos - 2 * rows
    row_l = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
    tile_l = tla.make_layout(tla.make_shape(tiles), tla.make_stride(1))
    rv = tla.make_tensor(raw.ptr + vis_pos, row_l)
    flags = tla.make_tensor(raw.ptr + flags_pos, row_l)
    tile_koff = tla.make_tensor(raw.ptr + off_pos, tile_l)
    tile_vis = tla.make_tensor(raw.ptr + end_pos, tile_l)
    row_range = tla.make_tensor(
        tla.recast_ptr(raw.ptr + rng_pos, dtype=tla.Float32),
        tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)),
    )
    bn = tla.make_tensor(raw.ptr + bn_pos, row_l)
    sn = tla.make_tensor(raw.ptr + sn_pos, row_l)
    thr = tla.make_tensor(tla.recast_ptr(raw.ptr + thr_pos, dtype=tla.Float32), row_l)
    dirty = tla.make_tensor(raw.ptr + dirty_pos, row_l)
    blen = tla.make_tensor(raw.ptr + blen_pos, row_l)
    scores = tla.make_tensor(
        tla.recast_ptr(raw.ptr, dtype=tla.Float32), tla.make_layout(tla.make_shape(rows * 2048), tla.make_stride(1))
    )
    out = tla.make_tensor(raw.ptr, tla.make_layout(tla.make_shape(rows, 2048), tla.make_stride(2048, 1)))
    wf = w
    n_head = 32
    head_dim = 128
    tile_rows = 8
    max_k_pad = 16384
    ntiles = tiles
    sample_range = False
    first_tile = 0
    packed_output = True
    slab = tla.allocate(54400, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = tile_rows * n_head
    half_m = tile_m // 2
    rows_per_aiv = tile_rows // 2
    kblock = 128

    l1_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    raw_ub = (
        tla.recast_ptr(slab + 0, dtype=tla.Float32),
        tla.recast_ptr(slab + 16384, dtype=tla.Float32),
    )
    score_ub = (
        tla.recast_ptr(slab + 32768, dtype=tla.Float32),
        tla.recast_ptr(slab + 33280, dtype=tla.Float32),
    )
    w_ub = tla.recast_ptr(slab + 33792, dtype=tla.Float32)
    if tla.const_expr(w.ptr.dtype == tla.Float32):
        w_input = w_ub
    else:
        w_input = tla.recast_ptr(slab + 34048, dtype=w.ptr.dtype)
    mm_ub = tla.recast_ptr(slab + 34176, dtype=tla.Float32)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))

    m_l1q = tla.mutex(resource="li_l1q", id=0)
    m_l1k = (
        tla.mutex(resource="li_l1k0", id=1),
        tla.mutex(resource="li_l1k1", id=2),
    )
    m_l0q = tla.mutex(resource="li_l0q", id=3)
    m_l0k = (
        tla.mutex(resource="li_l0k0", id=4),
        tla.mutex(resource="li_l0k1", id=5),
    )
    m_l0c = (
        tla.mutex(resource="li_l0c0", id=6),
        tla.mutex(resource="li_l0c1", id=10),
    )
    m_w = tla.mutex(resource="li_w", id=7)
    m_score = (
        tla.mutex(resource="li_score0", id=8),
        tla.mutex(resource="li_score1", id=9),
    )

    ready = (
        tla.cross_flag("li_ready_0", mode=4),
        tla.cross_flag("li_ready_1", mode=4),
    )
    free = (
        tla.cross_flag("li_free_0", mode=4),
        tla.cross_flag("li_free_1", mode=4),
    )

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock),
        tla.make_stride(kblock, 1),
        layoutTag=tla.arch.RowMajor,
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        for tile_index in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_index
            if tla.const_expr(packed_output and ntiles == 512):
                core = tla.arch.block_idx()
                wave = tile_index // 32
                task = core * 16 + wave if core < 3 else 48 + core - 3 + wave * 29
            vis = tile_vis[task]
            koff = tile_koff[task]
            gm_q = tla.make_tensor(
                q.ptr + task * tile_m * head_dim,
                tla.make_layout(
                    tla.make_shape(tile_m, head_dim),
                    tla.make_stride(head_dim, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_q_t, gm_q)
            m_l1q.unlock(pipe=tla.pipes.MTE2)
            l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE1)
            m_l0q.lock(pipe=tla.pipes.MTE1)
            tla.copy(l0_q_t, l1_q_t)
            m_l0q.unlock(pipe=tla.pipes.MTE1)
            m_l1q.unlock(pipe=tla.pipes.MTE1)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    gm_k = tla.make_tensor(
                        k.ptr + (koff + kb * kblock) * head_dim,
                        tla.make_layout(
                            tla.make_shape(head_dim, kblock),
                            tla.make_stride(1, head_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_k_t, gm_k)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE2)

                    l0_k_t = tla.make_tensor_like(l0_k[slot], l1_k_t, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                    m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_k_t, l1_k_t)
                    m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE1)

                    m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                    m_l0q.lock(pipe=tla.pipes.CUBE)
                    m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                    tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=True)
                    m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                    m_l0q.unlock(pipe=tla.pipes.CUBE)
                    m_l0c[slot].unlock(pipe=tla.pipes.CUBE)

                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=1)
                    raw_t = tla.make_tensor(raw_ub[slot], raw_layout)
                    m_l0c[slot].lock(pipe=tla.pipes.FIX)
                    tla.copy(
                        raw_t,
                        c_t[slot],
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                    )
                    m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        for tile_index in tla.range(first_tile + tla.arch.block_idx(), ntiles, tla.arch.block_num()):
            task = tile_index
            if tla.const_expr(packed_output and ntiles == 512):
                core = tla.arch.block_idx()
                wave = tile_index // 32
                task = core * 16 + wave if core < 3 else 48 + core - 3 + wave * 29
            vis = tile_vis[task]
            gm_w = tla.make_tensor(
                w.ptr + task * tile_m,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            w_t = tla.make_tensor(
                w_input,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                ),
            )
            m_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_t, gm_w)
            m_w.unlock(pipe=tla.pipes.MTE2)
            w_2d = tla.make_tensor(
                w_ub,
                tla.make_layout(
                    tla.make_shape(tile_rows, n_head),
                    tla.make_stride(n_head, 1),
                ),
            )
            with tla.vec.func(mode="simd"):
                pinf = tla.full(float("inf"), tla.Float32)
                ninf = tla.full(float("-inf"), tla.Float32)
                for rm in tla.range_constexpr(0, rows_per_aiv, 1):
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2)).store(pinf)
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2 + 1)).store(ninf)
            tla.pipe_barrier(tla.pipes.ALL)
            m_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(w.ptr.dtype != tla.Float32):
                cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    lane_w = tla.arch.thread_idx()[0]
                    for weight_pos in tla.range(lane_w, tile_m, 256):
                        cooked[weight_pos] = w_t[weight_pos].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                    raw_view = tla.make_tensor(
                        raw_ub[slot],
                        tla.make_layout(
                            tla.make_shape(half_m * kblock),
                            tla.make_stride(1),
                        ),
                    )
                    score_view = tla.make_tensor(
                        score_ub[slot],
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(kblock, 1),
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        half_h = n_head // 2
                        for r in tla.range_constexpr(0, rows_per_aiv, 1):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                            accb0 = tla.full(0.0, tla.Float32)
                            accb1 = tla.full(0.0, tla.Float32)
                            # Interleave independent half-head accumulators.
                            for head in tla.range(0, half_h, 1):
                                w_reg = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 0)
                                )
                                qk0 = tla.max(h0.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc0 = li_fma(qk0, w_reg, acc0)
                                else:
                                    acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                h1 = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 1)
                                )
                                qk1 = tla.max(h1.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    acc1 = li_fma(qk1, w_reg, acc1)
                                else:
                                    acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                                head2 = head + half_h
                                w_regb = tla.tile_view(
                                    w_2d,
                                    tla.make_shape(1, 1),
                                    tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                ).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
                                h0b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 0)
                                )
                                qk0b = tla.max(h0b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb0 = li_fma(qk0b, w_regb, accb0)
                                else:
                                    accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                h1b = tla.tile_view(
                                    raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 1)
                                )
                                qk1b = tla.max(h1b.load(), zero_f)
                                if tla.const_expr(max_k_pad == 16384):
                                    accb1 = li_fma(qk1b, w_regb, accb1)
                                else:
                                    accb1 = tla.add(accb1, tla.mul(qk1b, w_regb, mask=mask64), mask=mask64)
                            acc0 = tla.add(acc0, accb0, mask=mask64)
                            acc1 = tla.add(acc1, accb1, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 0),
                            ).store(acc0, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 1),
                            ).store(acc1, mask=mask64)
                            if not sample_range or kb % 8 == 0:
                                bmin = tla.min(acc0, acc1, mask=mask64)
                                bmax = tla.max(acc0, acc1, mask=mask64)
                                pmax = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).load()
                                pmin = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).load()
                                tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).store(
                                    tla.min(bmin, pmin, mask=mask64)
                                )
                                tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).store(
                                    tla.max(bmax, pmax, mask=mask64)
                                )
                    m_score[slot].unlock(pipe=tla.pipes.VECTOR)
                    if pair + 1 < n_pairs:
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                    pitch = 14336 if packed_output and ntiles == 512 and tla.arch.block_idx() < 3 else max_k_pad
                    gm_score = tla.make_tensor(
                        scores.ptr
                        + _ring_score_offset(
                            (task % 32) * tile_rows + sub_id * rows_per_aiv, ntiles * 8, max_k_pad, packed_output
                        )
                        + kb * kblock,
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(pitch, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.MTE3)
                    tla.copy(gm_score, score_view)
                    m_score[slot].unlock(pipe=tla.pipes.MTE3)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mred, _ = tla.update_mask(64, tla.Float32)
                for rm3 in tla.range_constexpr(0, rows_per_aiv, 1):
                    mnv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).load()
                    mxv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).load()
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).store(
                        tla.full(mnv.reduce(tla.ReductionOp.MIN, mask=mred), tla.Float32)
                    )
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).store(
                        tla.full(mxv.reduce(tla.ReductionOp.MAX, mask=mred), tla.Float32)
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            ub_min = tla.make_tensor(
                tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            )
            ub_max = tla.make_tensor(
                tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            )
            ub_state = tla.make_tensor(
                tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
            )
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        row_range[rr2, 0] = mm_t[rm2 * 128]
                        row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
                        ub_min[rm2] = mm_t[rm2 * 128]
                        ub_max[rm2] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
            for rsub in tla.range(0, rows_per_aiv, 1):
                ring_row = task * tile_rows + sub_id * rows_per_aiv + rsub
                stream_li_select_linear_medium(
                    slab,
                    scores,
                    rv,
                    row_range,
                    out,
                    flags,
                    flags,
                    bn,
                    sn,
                    q,
                    w,
                    k,
                    tile_koff,
                    ring_row,
                    ntiles * 8,
                    16384,
                    2048,
                    1024,
                    _BAND,
                    sample_range,
                    32,
                    128,
                    8,
                    True,
                    False,
                    packed_output,
                )
                tla.pipe_barrier(tla.pipes.ALL)
                if ub_state[0] != 0:
                    stream_li_topk(
                        slab,
                        scores,
                        rv,
                        row_range,
                        out,
                        thr,
                        dirty,
                        ring_row,
                        16384,
                        2048,
                        ntiles * 8,
                        0.0,
                        0,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    stream_li_exact(
                        slab,
                        q,
                        wf,
                        k,
                        scores,
                        rv,
                        thr,
                        tile_koff,
                        blen,
                        dirty,
                        ring_row,
                        32,
                        128,
                        8,
                        16384,
                        ntiles * 8,
                        1024,
                        _BAND,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    stream_li_topk(
                        slab,
                        scores,
                        rv,
                        row_range,
                        out,
                        thr,
                        dirty,
                        ring_row,
                        16384,
                        2048,
                        ntiles * 8,
                        _BAND,
                        1,
                        False,
                        packed_output,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
            tla.pipe_barrier(tla.pipes.ALL)
            for last_slot in (0, 1):
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _li_ring_refine_row(
    slab,
    q: tla.Tensor,  # input dtype [rows, n_head, head_dim]
    w: tla.Tensor,  # fp32 [rows, n_head]
    key: tla.Tensor,  # input dtype [krows, head_dim]  (single key head)
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    tko: tla.Tensor,  # i32 [ntiles]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    flags: tla.Tensor,
    r,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    write_values: tla.Constexpr[bool],
    shared_band: tla.Constexpr[bool] = False,
    local_indices=None,
    local_band=None,
    local_counts=None,
) -> None:
    """Recompute the boundary band with the golden's FMA order and rank it.

    The key has a single head, so the per-dim key value broadcasts to every
    head lane; the query row is transposed once per row with a strided gather.
    """
    f32 = tla.Float32
    i32 = tla.Int32
    dtype = key.ptr.dtype

    q_ub = tla.recast_ptr(slab + 0, dtype=dtype)
    k_ub = tla.recast_ptr(slab + 2048, dtype=dtype)
    k32_ub = tla.recast_ptr(slab + 2112, dtype=f32)
    q64 = tla.recast_ptr(slab + 2240, dtype=f32)
    wv_ub = tla.recast_ptr(slab + 10432, dtype=f32)
    prod_ub = tla.recast_ptr(slab + 10496, dtype=f32)
    ex_ub = tla.recast_ptr(slab + 10560, dtype=f32)
    bi_ub = tla.recast_ptr(slab + 11584, dtype=i32)
    q_t = tla.make_tensor(q_ub, tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)))
    k_t = tla.make_tensor(k_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_t = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(head_dim), tla.make_stride(1)))
    k32_2d = tla.make_tensor(k32_ub, tla.make_layout(tla.make_shape(1, head_dim), tla.make_stride(head_dim, 1)))
    q64_t = tla.make_tensor(q64, tla.make_layout(tla.make_shape(head_dim * 64), tla.make_stride(1)))
    wv_t = tla.make_tensor(wv_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    prod_t = tla.make_tensor(prod_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    ex_t = tla.make_tensor(ex_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    bi_t = tla.make_tensor(bi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    wf = tla.make_tensor(w.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    tko_t = tla.make_tensor(tko.ptr, tla.make_layout(tla.make_shape(1 << 20), tla.make_stride(1)))
    oi_t = tla.make_tensor(out_idx.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))
    ov_t = tla.make_tensor(out_val.ptr, tla.make_layout(tla.make_shape(1 << 40), tla.make_stride(1)))

    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )
    local = local_counts is not None
    nb = local_counts[64] if local else ub_state[1]
    sn = local_counts[0] if local else ub_state[3]
    valid = nb <= band_max and sn < topk if local else ub_state[0] == 0
    if nb > 0 and valid:
        kbase = tko_t[r // tile_rows]
        if tla.const_expr(not local):
            band_input = band_i.ptr + (
                2 * tla.arch.block_idx() + tla.arch.sub_block_idx() if shared_band else tla.arch.block_idx() * 8 + r % 8
            ).to(tla.Int64) * tla.Int64(band_max)
            if nb <= 64:
                first_chunk = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
                tla.copy(tla.tile_view(bi_t, tla.make_shape(64), tla.make_coord(0)), first_chunk)
            else:
                gm_bi = tla.make_tensor(band_input, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
                tla.copy(bi_t, gm_bi)
        gm_q = tla.make_tensor(
            q.ptr + r.to(tla.Int64) * tla.Int64(n_head * head_dim),
            tla.make_layout(tla.make_shape(n_head * head_dim), tla.make_stride(1)),
        )
        tla.copy(q_t, gm_q)
        tla.pipe_barrier(tla.pipes.ALL)
        candidate_ids = local_band if local else bi_t
        destination = local_indices if local else oi_t
        _li_medium_row_unrolled(
            q_t,
            k_t,
            k_ub,
            k32_t,
            k32_ub,
            k32_2d,
            q64_t,
            wv_t,
            prod_t,
            ex_t,
            candidate_ids,
            wf,
            key,
            destination,
            ov_t,
            r,
            nb,
            sn,
            kbase,
            n_head,
            head_dim,
            topk,
            True,
            write_values,
            local,
        )


@tla.jit
def _li_local_append(
    local_row, cv, ci, base_t, sc, count, cut, cap: tla.Constexpr[int], initial, offset: tla.Constexpr[int]
):
    with tla.vec.func(mode="simd"):
        base = tla.full(initial, tla.Int32)
        lane = tla.arange(0, dtype=tla.Int32)
        z = tla.full(0, tla.Int32)
        one = tla.full(1, tla.Int32)
        all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for g in tla.range(0, (count + 63) // 64, 1):
            x = tla.tile_view(local_row, tla.make_shape(64), tla.make_coord(g)).load()
            i = tla.add(lane, g * 64)
            mask = tla.bitwise_and(tla.cmp(i, count, "lt"), tla.cmp(x, cut, "gt"))
            n = tla.full(tla.add(z, one, mask=mask).reduce(tla.ReductionOp.ADD, mask=all_lanes), tla.Int32)
            pos = tla.add(base, lane)
            within = tla.bitwise_and(tla.cmp(lane, n, "lt"), tla.cmp(pos, cap, "lt"))
            tla.scatter(cv, tla.squeeze(x, mask), pos.bitcast(tla.UInt32), mask=within)
            tla.scatter(ci, tla.squeeze(tla.add(i, offset), mask), pos.bitcast(tla.UInt32), mask=within)
            base = tla.add(base, n)
        tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(base)
    tla.pipe_barrier(tla.pipes.ALL)
    sc[20] = base_t[0]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def li_ring_select_packed(
    slab,
    query,
    weights,
    key,
    tko,
    r,
    scores: tla.Tensor,  # fp32 [rows, max_k_pad]
    row_vis: tla.Tensor,  # i32 [rows]
    row_range: tla.Tensor,  # f32 [rows, 2]
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # f32 [rows, topk]
    band_i: tla.Tensor,  # i32 [rows, band_max]
    band_n: tla.Tensor,  # i32 [rows]
    strict_n: tla.Tensor,  # i32 [rows]
    thr: tla.Tensor,  # f32 [rows]
    flags: tla.Tensor,  # i32 [rows]
    cuts: tla.Tensor,
    packed_values: tla.Tensor,
    packed_indices: tla.Tensor,
    overflow: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    capc: tla.Constexpr[int],
    band_max: tla.Constexpr[int],
    delta: tla.Constexpr[float],
    segn: tla.Constexpr[int],
    phase: tla.Constexpr[int] = 3,
    write_values: tla.Constexpr[bool] = True,
    compact_only: tla.Constexpr[bool] = False,
    packed_output: tla.Constexpr[bool] = False,
    packed20: tla.Constexpr[bool] = False,
    output_arena: tla.Constexpr[bool] = False,
) -> None:
    radix_start_t = tla.make_tensor(
        tla.recast_ptr(slab + 0, dtype=tla.Int32), tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    )
    # The first eight key blocks retain their 1024 uncompressed pilot scores.
    pack_width = 32 if max_k_pad <= 49152 or (compact_only and max_k_pad <= 262144) else 16
    pack_width = 16 if packed20 and max_k_pad == 262144 else pack_width
    short_list = compact_only and max_k_pad == 102400
    paired = compact_only and (
        output_arena and (max_k_pad == 114688 or max_k_pad == 262144) or short_list or max_k_pad >= 524288
    )
    pack_width = 32 if paired else pack_width
    wide = compact_only and max_k_pad == 32768 and rows == 12288
    pack_width = 64 if wide or short_list else pack_width
    block_keys = 1024 if short_list else ((512 if max_k_pad < 786432 else 1024) if paired else 128)
    if tla.const_expr(output_arena and compact_only and (max_k_pad == 114688 or max_k_pad == 262144)):
        block_keys = 256 if max_k_pad <= 114688 else (512 if max_k_pad <= 262144 else 1024)
        pack_width = 16 if max_k_pad >= 786432 else 32
    pack_prefix = 1024 - (1024 // block_keys) * pack_width
    pack_stride = (max_k_pad // block_keys) * pack_width + pack_prefix
    pack_shift = 6 if wide or short_list else (5 if pack_width == 32 else 4)
    SEG = segn
    SHORT_SCAN = topk <= 256 and SEG <= 4096
    SIMT = 256
    NPAD = (topk + 63) // 64
    f32 = tla.Float32
    i32 = tla.Int32

    seg_ub = tla.recast_ptr(slab + 64, dtype=f32)
    cand_v = tla.recast_ptr(slab + 8256, dtype=f32)
    cand_i = tla.recast_ptr(slab + (16448 if short_list else 24640), dtype=i32)
    base_ub = tla.recast_ptr(slab + (24664 if short_list else 41024), dtype=i32)
    stage_v = tla.recast_ptr(slab + (24704 if short_list else 41088), dtype=f32)
    stage_i = tla.recast_ptr(slab + (24768 if short_list else 41152), dtype=i32)
    bandi_ub = tla.recast_ptr(slab + (26880 if short_list else 43264), dtype=i32)
    hist16 = tla.recast_ptr(slab + (27904 if short_list else 44288), dtype=tla.Int16)
    hist32 = tla.recast_ptr(slab + (28032 if short_list else 44416), dtype=i32)
    sh = tla.recast_ptr(slab + (28288 if short_list else 44672), dtype=i32)
    sh2 = tla.recast_ptr(slab + (28544 if short_list else 44928), dtype=i32)
    cnt = tla.recast_ptr(slab + (28800 if short_list else 45184), dtype=i32)
    sc = tla.recast_ptr(slab + (28928 if short_list else 45312), dtype=i32)
    kf = tla.recast_ptr(slab + (28992 if short_list else 45376), dtype=f32)

    seg_t = tla.make_tensor(seg_ub, tla.make_layout(tla.make_shape(2 * SEG), tla.make_stride(1)))
    cand_v_t = tla.make_tensor(cand_v, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    cand_i_t = tla.make_tensor(cand_i, tla.make_layout(tla.make_shape(capc), tla.make_stride(1)))
    base_t = tla.make_tensor(base_ub, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    stage_v_t = tla.make_tensor(
        stage_v, tla.make_layout(tla.make_shape(topk + 64 if write_values else 64), tla.make_stride(1))
    )
    stage_i_t = tla.make_tensor(stage_i, tla.make_layout(tla.make_shape(topk + 64), tla.make_stride(1)))
    bandi_t = tla.make_tensor(bandi_ub, tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)))
    hist16_t = tla.make_tensor(hist16, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    hist32_t = tla.make_tensor(hist32, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh_t = tla.make_tensor(sh, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sh2_t = tla.make_tensor(sh2, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    cnt_t = tla.make_tensor(cnt, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    sc_t = tla.make_tensor(sc, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    kf_t = tla.make_tensor(kf, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    vis_t = tla.make_tensor(row_vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    bn_t = tla.make_tensor(band_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    sn_t = tla.make_tensor(strict_n.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    thr_t = tla.make_tensor(thr.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    fl_t = tla.make_tensor(flags.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
    ub_cut = tla.make_tensor(
        tla.recast_ptr(slab + 54208, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_ov = tla.make_tensor(
        tla.recast_ptr(slab + 54216, dtype=tla.Int32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_min = tla.make_tensor(
        tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_max = tla.make_tensor(
        tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )

    vis = vis_t[r]
    lo_v = ub_min[r % 4] - delta
    hi_v = ub_max[r % 4] + delta
    span = hi_v - lo_v
    row_t = tla.make_tensor(
        scores.ptr + _ring_score_offset(tla.arch.block_idx() * 8 + r % 8, rows, max_k_pad, packed_output),
        tla.make_layout(tla.make_shape(max_k_pad), tla.make_stride(1)),
    )
    gm_oi = tla.make_tensor(out_idx.ptr + r * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
    gm_ov = tla.make_tensor(out_val.ptr, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
    gm_bi = tla.make_tensor(
        band_i.ptr
        + (2 * tla.arch.block_idx() + tla.arch.sub_block_idx() if wide else tla.arch.block_idx() * 8 + r % 8).to(
            tla.Int64
        )
        * tla.Int64(band_max),
        tla.make_layout(tla.make_shape(band_max), tla.make_stride(1)),
    )
    if vis <= topk:
        with tla.vec.func(mode="simd"):
            neg1 = tla.full(-1, tla.Int32)
            ninf = tla.full(float("-inf"), tla.Float32)
            for p in tla.range_constexpr(0, NPAD, 1):
                tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(p)).store(neg1)
                if tla.const_expr(write_values):
                    tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(p)).store(ninf)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=SIMT):
        if tla.arch.thread_idx()[0] == 0:
            fl_t[r] = 0
            bn_t[r] = 0
            sn_t[r] = 0
            thr_t[r] = tla.Float32(float("nan"))
            ub_state[0] = 0
            ub_state[1] = 0
            ub_state[3] = 0
    tla.pipe_barrier(tla.pipes.ALL)
    if vis <= topk:
        if vis > 0:
            nseg = (vis + SEG - 1) // SEG
            for seg in tla.range(0, nseg, 1):
                tla.copy(
                    tla.tile_view(seg_t, tla.make_shape(SEG), tla.make_coord(0)),
                    tla.tile_view(row_t, tla.make_shape(SEG), tla.make_coord(seg)),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for g in tla.range_constexpr(0, NPAD, 1):
                        i0 = seg * SEG + g * 64
                        x = tla.tile_view(seg_t, tla.make_shape(64), tla.make_coord(g)).load()
                        idx = tla.arange(i0, dtype=tla.Int32)
                        m = tla.cmp(idx, vis, "lt")
                        if tla.const_expr(write_values):
                            tla.tile_view(stage_v_t, tla.make_shape(64), tla.make_coord(g)).store(x, mask=m)
                        tla.tile_view(stage_i_t, tla.make_shape(64), tla.make_coord(g)).store(idx, mask=m)
                tla.pipe_barrier(tla.pipes.ALL)
    else:
        if span <= 0.0:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    fl_t[r] = 3
                    ub_state[0] = 3
            tla.pipe_barrier(tla.pipes.ALL)
        thr0 = ub_cut[r % 4]
        pack_row = tla.make_tensor(
            packed_values.ptr + (tla.arch.block_idx() * 8 + r % 8).to(tla.Int64) * tla.Int64(pack_stride),
            tla.make_layout(tla.make_shape(pack_stride), tla.make_stride(1)),
        )
        plen = ((vis + block_keys - 1) // block_keys) * pack_width + pack_prefix
        mag = hi_v
        if -lo_v > mag:
            mag = -lo_v
        # Include the full score interval represented by the low index bits.
        pack_cut = thr0 - (0.00014 if paired else 0.00002) * mag - 1e-12
        if ub_ov[r % 4] > pack_width:
            _packed_li_collect_simd(seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc, tla.Int32(0))
        else:
            if tla.const_expr(short_list):
                pilot = tla.make_tensor(
                    packed_values.ptr + (tla.arch.block_idx() * 8 + r % 8) * 1024,
                    tla.make_layout(tla.make_shape(1024), tla.make_stride(1)),
                )
                _packed_li_collect_simd(
                    seg_t, pilot, cand_v_t, cand_i_t, base_t, sc_t, 1024, pack_cut, 1024, capc, tla.Int32(0)
                )
                retained = sc_t[20]
                local_row = tla.make_tensor(
                    slab + 36416 + (r % 4) * (pack_stride - 3072),
                    tla.make_layout(tla.make_shape(pack_stride - 3072), tla.make_stride(1)),
                )
                front = tla.make_tensor(
                    tla.recast_ptr(scores.ptr + (tla.arch.block_idx() * 8 + r % 8) * 2048, dtype=tla.Float32),
                    tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
                )
                tmp = tla.tile_view(seg_t, tla.make_shape(2048), tla.make_coord(0))
                tla.copy(tmp, front)
                tla.pipe_barrier(tla.pipes.ALL)
                _li_local_append(tmp, cand_v_t, cand_i_t, base_t, sc_t, 2048, pack_cut, capc, retained, 1024)
                after = sc_t[20]
                _li_local_append(local_row, cand_v_t, cand_i_t, base_t, sc_t, plen - 3072, pack_cut, capc, after, 3072)
            elif tla.const_expr(packed20 and not output_arena):
                row_slot = tla.arch.block_idx() * 8 + r % 8
                head = tla.make_tensor(
                    scores.ptr + row_slot * 24576, tla.make_layout(tla.make_shape(24576), tla.make_stride(1))
                )
                tail = tla.make_tensor(
                    packed_values.ptr + row_slot * (pack_stride - 24576),
                    tla.make_layout(tla.make_shape(pack_stride - 24576), tla.make_stride(1)),
                )
                _packed_li_collect_simd(
                    seg_t, head, cand_v_t, cand_i_t, base_t, sc_t, 24576, pack_cut, SEG, capc, tla.Int32(0)
                )
                collected = sc_t[20]
                _packed_li_collect_simd(
                    seg_t,
                    tail,
                    cand_v_t,
                    cand_i_t,
                    base_t,
                    sc_t,
                    plen - 24576,
                    pack_cut,
                    SEG,
                    capc,
                    tla.Int32(0),
                    collected,
                    24576,
                )
            else:
                _packed_li_collect_simd(
                    seg_t, pack_row, cand_v_t, cand_i_t, base_t, sc_t, plen, pack_cut, SEG, capc, tla.Int32(0)
                )
            # Only candidates from the last 128-key block can cross this row's causal end.
            # Compaction preserves block order and each block contributes at most pack_width entries.
            ntail = sc_t[20]
            if ntail > capc:
                ntail = capc
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tail_thread = tla.arch.thread_idx()[0]
                tail_pos = ntail - 1 - tail_thread
                if tail_thread < pack_width and tail_pos >= 0:
                    packed_tail = cand_i_t[tail_pos]
                    if packed_tail >= 1024:
                        tail_bits = cand_v_t[tail_pos].bitcast(tla.Int32)
                        tail_key = ((packed_tail - pack_prefix) // pack_width) * block_keys + (
                            tail_bits & (block_keys - 1)
                        )
                        if tail_key >= vis:
                            cand_v_t[tail_pos] = float("-inf")
            tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(short_list):
            sp_v = tla.make_tensor(slab + 53632, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
            sp_i = tla.make_tensor(
                tla.recast_ptr(slab + 53888, dtype=tla.Int32), tla.make_layout(tla.make_shape(256), tla.make_stride(1))
            )
            sp_count = tla.make_tensor(
                tla.recast_ptr(slab + 54144, dtype=tla.Int32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            )
            overflow_count = sp_count[r % 4]
            if overflow_count > 0:
                start = sc_t[20]
                with tla.vec.func(mode="simd"):
                    extra_x = tla.tile_view(sp_v, tla.make_shape(64), tla.make_coord(r % 4)).load()
                    extra_i = tla.tile_view(sp_i, tla.make_shape(64), tla.make_coord(r % 4)).load()
                    lane = tla.arange(0, dtype=tla.Int32)
                    actual = tla.add(
                        tla.shift_left(tla.shift_right(tla.sub(extra_i, pack_prefix), 6), 10),
                        tla.bitwise_and(extra_x.bitcast(tla.Int32), tla.full(1023, tla.Int32)),
                    )
                    keep = tla.bitwise_and(
                        tla.cmp(lane, overflow_count, "lt"),
                        tla.bitwise_and(tla.cmp(actual, vis, "lt"), tla.cmp(extra_x, pack_cut, "gt")),
                    )
                    zero = tla.full(0, tla.Int32)
                    one = tla.full(1, tla.Int32)
                    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                    n = tla.full(tla.add(zero, one, mask=keep).reduce(tla.ReductionOp.ADD, mask=mask), tla.Int32)
                    pos = tla.add(lane, start)
                    live = tla.bitwise_and(tla.cmp(lane, n, "lt"), tla.cmp(pos, capc, "lt"))
                    tla.scatter(cand_v_t, tla.squeeze(extra_x, keep), pos.bitcast(tla.UInt32), mask=live)
                    tla.scatter(cand_i_t, tla.squeeze(extra_i, keep), pos.bitcast(tla.UInt32), mask=live)
                    tla.tile_view(base_t, tla.make_shape(64), tla.make_coord(0)).store(tla.add(n, start))
                tla.pipe_barrier(tla.pipes.ALL)
                sc_t[20] = base_t[0]
                tla.pipe_barrier(tla.pipes.ALL)
        dense_repair = tla.Int32(0)
        if not compact_only and sc_t[20] < topk:
            thr0 = thr0 - (hi_v - lo_v) * 0.015
            _packed_li_collect_simd(seg_t, row_t, cand_v_t, cand_i_t, base_t, sc_t, vis, thr0, SEG, capc, tla.Int32(0))
            dense_repair = tla.Int32(1)
        if compact_only and sc_t[20] < topk:
            with tla.vec.func(mode="simt", thread_block_dim=64):
                if tla.arch.thread_idx()[0] == 0:
                    fl_t[r] = 4
                    ub_state[0] = 4
            tla.pipe_barrier(tla.pipes.ALL)
        else:
            nc = sc_t[20]
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                tf = tla.arch.thread_idx()[0]
                if tf == 0:
                    if nc > capc:
                        fl_t[r] = 1
                        ub_state[0] = 1
                    if nc < topk:
                        fl_t[r] = 4
                        ub_state[0] = 4
                    sc_t[9] = nc
                    if sc_t[9] > capc:
                        sc_t[9] = capc
                    sc_t[8] = sc_t[9]
                    sc_t[1] = topk
            tla.pipe_barrier(tla.pipes.ALL)
            if tla.const_expr(phase >= 3):
                with tla.vec.func(mode="simd"):
                    rf = tla.full(thr0, tla.Float32)
                    rb = rf.bitcast(tla.Int32)
                    rk = tla.where(
                        tla.cmp(rf, tla.full(0.0, tla.Float32), "lt"),
                        tla.bitwise_xor(rb, tla.full(-1, tla.Int32)),
                        tla.bitwise_or(rb, tla.full(-2147483648, tla.Int32)),
                    )
                    window_start = tla.sub(tla.bitwise_and(tla.shift_right(rk, 16), tla.full(65535, tla.Int32)), 1)
                    tla.tile_view(radix_start_t, tla.make_shape(64), tla.make_coord(0)).store(window_start)
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=64):
                    if tla.arch.thread_idx()[0] == 0:
                        sc_t[21] = radix_start_t[0]
                tla.pipe_barrier(tla.pipes.ALL)
                _packed_li_radix_byte(
                    cand_v_t, cand_v_t, row_t, hist16_t, hist32_t, sh_t, sh2_t, sc_t, vis, -1, capc, False, SHORT_SCAN
                )
                if sc_t[0] > 0 and sc_t[0] < 255:
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        if tla.arch.thread_idx()[0] == 0:
                            key16 = sc_t[21] + sc_t[0]
                            sc_t[4] = key16 // 256
                            sc_t[5] = key16 % 256
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        if tla.arch.thread_idx()[0] == 0:
                            sc_t[1] = topk
                            sc_t[8] = sc_t[9]
                    tla.pipe_barrier(tla.pipes.ALL)
                    for lv in tla.range_constexpr(0, 2, 1):
                        _packed_li_radix_byte(
                            cand_v_t,
                            cand_v_t,
                            row_t,
                            hist16_t,
                            hist32_t,
                            sh_t,
                            sh2_t,
                            sc_t,
                            vis,
                            lv,
                            capc,
                            False,
                            SHORT_SCAN,
                        )
                _packed_li_radix_byte(
                    cand_v_t, cand_v_t, row_t, hist16_t, hist32_t, sh_t, sh2_t, sc_t, vis, 2, capc, False, SHORT_SCAN
                )
                _li_thr_from_bytes(sc_t, kf_t, 3)
            kth_lower = kf_t[0]
            kth_upper = kf_t[64]
            if tla.const_expr(paired):
                radius = mag * 0.000123 + 1e-12
                kth_lower = kth_lower - radius
                kth_upper = kth_upper + radius
            ncl = sc_t[9]
            decode_flag = tla.Int32(0)
            if ub_ov[r % 4] <= pack_width and dense_repair == 0:
                decode_flag = tla.Int32(1)
            with tla.vec.func(mode="simd"):
                lane = tla.arange(0, dtype=i32)
                zero = tla.full(0, i32)
                one = tla.full(1, i32)
                live = tla.full(ncl, i32)
                m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=f32)
                strict_base = tla.full(0, i32)
                band_base = tla.full(0, i32)
                for group in tla.range(0, (ncl + 63) // 64, 1):
                    x = tla.tile_view(cand_v_t, tla.make_shape(64), tla.make_coord(group)).load()
                    i = tla.tile_view(cand_i_t, tla.make_shape(64), tla.make_coord(group)).load()
                    packed_i = i
                    mapped = tla.add(
                        tla.shift_left(
                            tla.shift_right(tla.sub(packed_i, pack_prefix), pack_shift),
                            (8 if block_keys == 256 else (9 if block_keys == 512 else 10)) if paired else 7,
                        ),
                        tla.bitwise_and(x.bitcast(tla.Int32), tla.full(block_keys - 1, tla.Int32)),
                    )
                    is_encoded = tla.bitwise_and(
                        tla.cmp(tla.full(decode_flag, i32), zero, "gt"), tla.cmp(packed_i, 1024, "ge")
                    )
                    i = tla.where(is_encoded, mapped, packed_i)
                    valid = tla.cmp(tla.add(lane, group * 64), live, "lt")
                    # Decode both endpoints before testing membership in the refinement band.
                    interval_bits = x.bitcast(tla.Int32)
                    endpoint_a = tla.bitwise_and(interval_bits, tla.full(-block_keys, tla.Int32)).bitcast(tla.Float32)
                    endpoint_b = tla.bitwise_or(interval_bits, tla.full(block_keys - 1, tla.Int32)).bitcast(tla.Float32)
                    least = tla.min(endpoint_a, endpoint_b)
                    most = tla.max(endpoint_a, endpoint_b)
                    definitely_above = tla.sub(least, kth_upper)
                    possibly_above = tla.sub(most, kth_lower)
                    strict = tla.bitwise_and(valid, tla.cmp(definitely_above, delta, "gt"))
                    band = tla.bitwise_and(
                        valid,
                        tla.bitwise_and(tla.cmp(definitely_above, delta, "le"), tla.cmp(possibly_above, -delta, "ge")),
                    )
                    strict_count = tla.full(
                        tla.add(zero, one, mask=strict).reduce(tla.ReductionOp.ADD, mask=m_all), i32
                    )
                    band_count = tla.full(tla.add(zero, one, mask=band).reduce(tla.ReductionOp.ADD, mask=m_all), i32)
                    strict_pos = tla.add(strict_base, lane)
                    band_pos = tla.add(band_base, lane)
                    keep_strict = tla.bitwise_and(tla.cmp(lane, strict_count, "lt"), tla.cmp(strict_pos, topk, "lt"))
                    keep_band = tla.bitwise_and(tla.cmp(lane, band_count, "lt"), tla.cmp(band_pos, band_max, "lt"))
                    if tla.const_expr(write_values):
                        tla.scatter(stage_v_t, tla.squeeze(x, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                    tla.scatter(stage_i_t, tla.squeeze(i, strict), strict_pos.bitcast(tla.UInt32), mask=keep_strict)
                    tla.scatter(bandi_t, tla.squeeze(i, band), band_pos.bitcast(tla.UInt32), mask=keep_band)
                    strict_base = tla.add(strict_base, strict_count)
                    band_base = tla.add(band_base, band_count)
                tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(0)).store(strict_base)
                tla.tile_view(cnt_t, tla.make_shape(64), tla.make_coord(1)).store(band_base)
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                if tla.arch.thread_idx()[0] == 0:
                    nstrict = cnt_t[0]
                    nband = cnt_t[64]
                    sn_t[r] = nstrict
                    bn_t[r] = nband
                    ub_state[3] = nstrict
                    ub_state[1] = nband
                    thr_t[r] = kth_lower
                    if kth_lower - thr0 <= delta:
                        fl_t[r] = 5
                        ub_state[0] = 5
                    if nband > band_max:
                        fl_t[r] = 2
                        ub_state[0] = 2
                    if nstrict + nband < topk:
                        fl_t[r] = 4
                        ub_state[0] = 4
            tla.pipe_barrier(tla.pipes.ALL)
            inline_band = False
            if tla.const_expr(not write_values):
                inline_band = cnt_t[0] + cnt_t[64] == topk and ub_state[0] == 0
            if inline_band:
                # The full band fits exactly. Its order cannot change the
                # TopK set and there is no requested score to recompute.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT):
                    lead = tla.arch.thread_idx()[0]
                    nstrict_emit = cnt_t[0]
                    nband_emit = cnt_t[64]
                    for out_item in tla.range(lead, nband_emit, SIMT):
                        stage_i_t[nstrict_emit + out_item] = bandi_t[out_item]
                    if lead == 0:
                        bn_t[r] = 0
                        ub_state[1] = 0
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                band_len = cnt_t[64]
                if tla.const_expr(packed_output or packed20 or short_list):
                    if ub_state[0] == 0:
                        _li_ring_refine_row(
                            slab,
                            query,
                            weights,
                            key,
                            band_i,
                            band_n,
                            strict_n,
                            tko,
                            out_idx,
                            out_val,
                            flags,
                            r,
                            n_head,
                            head_dim,
                            tile_rows,
                            rows,
                            topk,
                            band_max,
                            False,
                            False,
                            stage_i_t,
                            bandi_t,
                            cnt_t,
                        )
                elif band_len <= 64:
                    tla.copy(
                        tla.tile_view(gm_bi, tla.make_shape(64), tla.make_coord(0)),
                        tla.tile_view(bandi_t, tla.make_shape(64), tla.make_coord(0)),
                    )
                else:
                    tla.copy(gm_bi, bandi_t)
    if tla.const_expr(packed20):
        _bank_store(slab, stage_i_t, out_idx, r, rows == 1024 and max_k_pad == 102400)
    elif tla.const_expr(packed_output):
        _store_packed_indices(slab, stage_i_t, scores, r, rows, max_k_pad > 16384)
    else:
        tla.copy(gm_oi, tla.tile_view(stage_i_t, tla.make_shape(topk), tla.make_coord(0)))
    if tla.const_expr(write_values):
        tla.copy(gm_ov, tla.tile_view(stage_v_t, tla.make_shape(topk), tla.make_coord(0)))
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def li_ring_packed(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    cuts: tla.Tensor,
    packed_values: tla.Tensor,
    packed_indices: tla.Tensor,
    overflow: tla.Tensor,
    rv: tla.Tensor,
    out: tla.Tensor,
    flags: tla.Tensor,
    bi: tla.Tensor,
    bn: tla.Tensor,
    sn: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    blen: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    schedule: tla.Tensor,
    last_key_block: tla.Tensor,
    partial_block: tla.Constexpr[int],
    CUT_SLOPE: tla.Constexpr[float] = 0.015625,
    compact_only: tla.Constexpr[bool] = False,
    replay: tla.Constexpr[bool] = False,
    slope_step: tla.Constexpr[float] = 0.0,
    packed_output: tla.Constexpr[bool] = False,
    packed20: tla.Constexpr[bool] = False,
    output_arena: tla.Constexpr[bool] = False,
) -> None:
    _li_ring_packed_body(
        q,
        k,
        w,
        tile_koff,
        tile_vis,
        scores,
        row_range,
        cuts,
        packed_values,
        packed_indices,
        overflow,
        rv,
        out,
        flags,
        bi,
        bn,
        sn,
        thr,
        dirty,
        blen,
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        ntiles,
        schedule,
        last_key_block,
        partial_block,
        CUT_SLOPE,
        compact_only,
        replay,
        slope_step,
        packed_output,
        packed20,
        output_arena,
    )


@tla.jit
def _li_ring_packed_body(
    q: tla.Tensor,  # [ntiles*tile_rows*n_head, 128] row-major
    k: tla.Tensor,  # [krows, 128] row-major, per-batch 128-aligned segments
    w: tla.Tensor,  # fp32 [ntiles*tile_rows, n_head] row-major
    tile_koff: tla.Tensor,  # i32 [ntiles]
    tile_vis: tla.Tensor,  # i32 [ntiles]
    scores: tla.Tensor,  # fp32 [ntiles*tile_rows, max_k_pad]
    row_range: tla.Tensor,  # fp32 [ntiles*tile_rows, 2] = (min, max) over [0, tile_vis)
    cuts: tla.Tensor,
    packed_values: tla.Tensor,
    packed_indices: tla.Tensor,
    overflow: tla.Tensor,
    rv: tla.Tensor,
    out: tla.Tensor,
    flags: tla.Tensor,
    bi: tla.Tensor,
    bn: tla.Tensor,
    sn: tla.Tensor,
    thr: tla.Tensor,
    dirty: tla.Tensor,
    blen: tla.Tensor,
    n_head: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    max_k_pad: tla.Constexpr[int],
    ntiles: tla.Constexpr[int],
    schedule: tla.Tensor,
    last_key_block: tla.Tensor,
    partial_block: tla.Constexpr[int],
    CUT_SLOPE: tla.Constexpr[float] = 0.015625,
    compact_only: tla.Constexpr[bool] = False,
    replay: tla.Constexpr[bool] = False,
    slope_step: tla.Constexpr[float] = 0.0,
    packed_output: tla.Constexpr[bool] = False,
    packed20: tla.Constexpr[bool] = False,
    output_arena: tla.Constexpr[bool] = False,
) -> None:
    # The first eight key blocks retain their 1024 uncompressed pilot scores.
    pack_width = 32 if max_k_pad <= 49152 or (compact_only and max_k_pad <= 262144) else 16
    pack_width = 16 if packed20 and max_k_pad == 262144 else pack_width
    short_list = compact_only and max_k_pad == 102400
    paired = compact_only and (
        output_arena and (max_k_pad == 114688 or max_k_pad == 262144) or short_list or max_k_pad >= 524288
    )
    pack_width = 32 if paired else pack_width
    wide = compact_only and max_k_pad == 32768 and ntiles * 8 == 12288
    pack_width = 64 if wide or short_list else pack_width
    block_keys = 1024 if short_list else ((512 if max_k_pad < 786432 else 1024) if paired else 128)
    if tla.const_expr(output_arena and compact_only and (max_k_pad == 114688 or max_k_pad == 262144)):
        block_keys = 256 if max_k_pad <= 114688 else (512 if max_k_pad <= 262144 else 1024)
        pack_width = 16 if max_k_pad >= 786432 else 32
    pack_prefix = 1024 - (1024 // block_keys) * pack_width
    pack_stride = (max_k_pad // block_keys) * pack_width + pack_prefix
    slab = tla.allocate(54400, tla.Float32, tla.AddressSpace.ub, 256)
    dtype = q.ptr.dtype
    tile_m = tile_rows * n_head
    half_m = tile_m // 2
    rows_per_aiv = tile_rows // 2
    kblock = 128

    l1_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l1, 512)
    l1_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype, tla.AddressSpace.l0a, 512)
    l0_k = (
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(head_dim * kblock, dtype, tla.AddressSpace.l0b, 512),
    )
    l0_c = (
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * kblock, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    raw_ub = (
        tla.recast_ptr(slab + 0, dtype=tla.Float32),
        tla.recast_ptr(slab + 16384, dtype=tla.Float32),
    )
    score_ub = (
        tla.recast_ptr(slab + 32768, dtype=tla.Float32),
        tla.recast_ptr(slab + 33280, dtype=tla.Float32),
    )
    w_ub = tla.recast_ptr(slab + 33792, dtype=tla.Float32)
    if tla.const_expr(w.ptr.dtype != tla.Float32):
        native_w = tla.allocate(256, w.ptr.dtype, tla.AddressSpace.ub, 256)
    else:
        native_w = w_ub
    mm_ub = tla.recast_ptr(slab + 34048, dtype=tla.Float32)
    mm_t = tla.make_tensor(mm_ub, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))

    pack_layout = tla.make_layout(tla.make_shape(rows_per_aiv, pack_width), tla.make_stride(pack_width, 1))
    pvp = (tla.recast_ptr(slab + 34560, dtype=tla.Float32), tla.recast_ptr(slab + 34816, dtype=tla.Float32))
    ov_t = tla.make_tensor(
        tla.recast_ptr(slab + 35584, dtype=tla.Int32),
        tla.make_layout(tla.make_shape(rows_per_aiv * 64), tla.make_stride(1)),
    )
    cut_t = tla.make_tensor(
        tla.recast_ptr(slab + 35840, dtype=tla.Float32),
        tla.make_layout(tla.make_shape(rows_per_aiv * 64), tla.make_stride(1)),
    )
    joined = tla.make_tensor(tla.recast_ptr(slab + 36096, dtype=tla.Float32), pack_layout)
    first_count = tla.make_tensor(
        tla.recast_ptr(slab + (36096 if short_list else 36352), dtype=tla.Int32),
        tla.make_layout(tla.make_shape(256), tla.make_stride(1)),
    )
    joined_large = tla.make_tensor(slab + 34560, tla.make_layout(tla.make_shape(4, 128), tla.make_stride(128, 1)))
    joined_head = tla.make_tensor(
        slab + 34560, tla.make_layout(tla.make_shape(4, 64), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
    )
    sp_v = tla.make_tensor(slab + 53632, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sp_i = tla.make_tensor(
        tla.recast_ptr(slab + 53888, dtype=tla.Int32), tla.make_layout(tla.make_shape(256), tla.make_stride(1))
    )
    sp_count = tla.make_tensor(
        tla.recast_ptr(slab + 54144, dtype=tla.Int32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_cut = tla.make_tensor(
        tla.recast_ptr(slab + 54208, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_ov = tla.make_tensor(
        tla.recast_ptr(slab + 54216, dtype=tla.Int32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_min = tla.make_tensor(
        tla.recast_ptr(slab + 54224, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_max = tla.make_tensor(
        tla.recast_ptr(slab + 54232, dtype=tla.Float32), tla.make_layout(tla.make_shape(4), tla.make_stride(1))
    )
    ub_state = tla.make_tensor(
        tla.recast_ptr(slab + 54336, dtype=tla.Int32), tla.make_layout(tla.make_shape(16), tla.make_stride(1))
    )
    m_l1q = tla.mutex(resource="li_l1q", id=0)
    m_l1k = (
        tla.mutex(resource="li_l1k0", id=1),
        tla.mutex(resource="li_l1k1", id=2),
    )
    m_l0q = tla.mutex(resource="li_l0q", id=3)
    m_l0k = (
        tla.mutex(resource="li_l0k0", id=4),
        tla.mutex(resource="li_l0k1", id=5),
    )
    m_l0c = (
        tla.mutex(resource="li_l0c0", id=6),
        tla.mutex(resource="li_l0c1", id=10),
    )
    m_w = tla.mutex(resource="li_w", id=7)
    m_score = (
        tla.mutex(resource="li_score0", id=8),
        tla.mutex(resource="li_score1", id=9),
    )

    ready = (
        tla.cross_flag("li_ready_0", mode=4),
        tla.cross_flag("li_ready_1", mode=4),
    )
    free = (
        tla.cross_flag("li_free_0", mode=4),
        tla.cross_flag("li_free_1", mode=4),
    )

    raw_layout = tla.make_layout(
        tla.make_shape(tile_m, kblock),
        tla.make_stride(kblock, 1),
        layoutTag=tla.arch.RowMajor,
    )
    c_ref = tla.make_tensor(raw_ub[0], raw_layout)
    c_t = (
        tla.make_tensor_like(l0_c[0], c_ref, tla.arch.L0Clayout),
        tla.make_tensor_like(l0_c[1], c_ref, tla.arch.L0Clayout),
    )

    with tla.cube():
        limit = schedule[ntiles * 8] if replay else ntiles
        for slot_index in tla.range(tla.arch.block_idx(), limit, tla.arch.block_num()):
            row_id = schedule[slot_index] if replay else slot_index * 8
            task = row_id // 8
            vis = tile_vis[task]
            koff = tile_koff[task]
            gm_q = tla.make_tensor(
                q.ptr + task * tile_m * head_dim,
                tla.make_layout(
                    tla.make_shape(tile_m, head_dim),
                    tla.make_stride(head_dim, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_q_t, gm_q)
            m_l1q.unlock(pipe=tla.pipes.MTE2)
            l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
            m_l1q.lock(pipe=tla.pipes.MTE1)
            m_l0q.lock(pipe=tla.pipes.MTE1)
            tla.copy(l0_q_t, l1_q_t)
            m_l0q.unlock(pipe=tla.pipes.MTE1)
            m_l1q.unlock(pipe=tla.pipes.MTE1)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    gm_k = tla.make_tensor(
                        k.ptr + (koff + kb * kblock) * head_dim,
                        tla.make_layout(
                            tla.make_shape(head_dim, kblock),
                            tla.make_stride(1, head_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k[slot], gm_k, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(partial_block >= 0):
                        if kb == partial_block:
                            tail = tla.make_tensor(
                                last_key_block.ptr,
                                tla.make_layout(
                                    tla.make_shape(head_dim, kblock),
                                    tla.make_stride(1, head_dim),
                                    layoutTag=tla.arch.ColumnMajor,
                                ),
                            )
                            tla.copy(l1_k_t, tail)
                        else:
                            tla.copy(l1_k_t, gm_k)
                    else:
                        tla.copy(l1_k_t, gm_k)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE2)

                    l0_k_t = tla.make_tensor_like(l0_k[slot], l1_k_t, tla.arch.nZ)
                    m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                    m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_k_t, l1_k_t)
                    m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                    m_l1k[slot].unlock(pipe=tla.pipes.MTE1)

                    m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                    m_l0q.lock(pipe=tla.pipes.CUBE)
                    m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                    tla.mmad(c_t[slot], l0_q_t, l0_k_t, init_c=True)
                    m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                    m_l0q.unlock(pipe=tla.pipes.CUBE)
                    m_l0c[slot].unlock(pipe=tla.pipes.CUBE)

                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(free[slot], tla.pipes.FIX, aiv_id=1)
                    raw_t = tla.make_tensor(raw_ub[slot], raw_layout)
                    m_l0c[slot].lock(pipe=tla.pipes.FIX)
                    tla.copy(
                        raw_t,
                        c_t[slot],
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                    )
                    m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub_id = tla.arch.sub_block_idx()
        for prime in (0, 1):
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime], tla.pipes.VECTOR, aiv_id=1)

        limit = schedule[ntiles * 8] if replay else ntiles
        for slot_index in tla.range(tla.arch.block_idx(), limit, tla.arch.block_num()):
            row_id = schedule[slot_index] if replay else slot_index * 8
            task = row_id // 8
            vis = tile_vis[task]
            gm_w = tla.make_tensor(
                w.ptr + task * tile_m,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            w_t = tla.make_tensor(
                native_w if w.ptr.dtype != tla.Float32 else w_ub,
                tla.make_layout(
                    tla.make_shape(tile_m),
                    tla.make_stride(1),
                ),
            )
            m_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_t, gm_w)
            m_w.unlock(pipe=tla.pipes.MTE2)
            w_2d = tla.make_tensor(
                w_ub,
                tla.make_layout(
                    tla.make_shape(tile_rows, n_head),
                    tla.make_stride(n_head, 1),
                ),
            )
            with tla.vec.func(mode="simd"):
                pinf = tla.full(float("inf"), tla.Float32)
                ninf = tla.full(float("-inf"), tla.Float32)
                for rm in tla.range_constexpr(0, rows_per_aiv, 1):
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2)).store(pinf)
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm * 2 + 1)).store(ninf)
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tx = tla.arch.thread_idx()[0]
                if tla.const_expr(short_list):
                    if tx < 4:
                        sp_count[tx] = 0
                for ro in tla.range_constexpr(0, rows_per_aiv, 1):
                    cut_t[ro * 64 + tx] = float("inf")
                    ov_t[ro * 64 + tx] = 0
            tla.pipe_barrier(tla.pipes.ALL)
            m_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(w.ptr.dtype != tla.Float32):
                cooked = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(tile_m), tla.make_stride(1)))
                with tla.vec.func(mode="simt", thread_block_dim=256):
                    lane_w = tla.arch.thread_idx()[0]
                    for weight_pos in tla.range(lane_w, tile_m, 256):
                        cooked[weight_pos] = w_t[weight_pos].to(tla.Float32)
                tla.pipe_barrier(tla.pipes.ALL)

            nkb = (vis + kblock - 1) // kblock
            n_pairs = (nkb + 1) // 2
            for pair in tla.range(0, n_pairs, 1):
                if pair == 4:
                    # Each running maximum covers sixteen sampled keys in its lane.
                    # Their mean is a cheap provisional cutoff; the selector certifies the rank.
                    tla.pipe_barrier(tla.pipes.ALL)
                    tile_slope = tla.Float32(CUT_SLOPE)
                    if tla.const_expr(slope_step != 0.0):
                        tile_slope = tile_slope + task.to(tla.Float32) * slope_step
                    if tla.const_expr(short_list):
                        pilot_layout = tla.make_layout(tla.make_shape(4096), tla.make_stride(1))
                        pilot_ub = tla.make_tensor(slab + 36416, pilot_layout)
                        pilot_gm = tla.make_tensor(
                            packed_values.ptr + (tla.arch.block_idx() * 8 + sub_id * 4) * 1024, pilot_layout
                        )
                        tla.copy(pilot_ub, pilot_gm)
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simd"):
                            lm, _ = tla.update_mask(64, tla.Float32)
                            for pp in tla.range_constexpr(0, 4, 1):
                                mean = tla.full(0.0, tla.Float32)
                                for g in tla.range(0, 16, 1):
                                    x = tla.tile_view(pilot_ub, tla.make_shape(64), tla.make_coord(pp * 16 + g)).load()
                                    mean = tla.add(mean, x)
                                mean = tla.mul(
                                    tla.full(mean.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 1024
                                )
                                square = tla.full(0.0, tla.Float32)
                                cube = tla.full(0.0, tla.Float32)
                                for center_group in tla.range(0, 16, 1):
                                    centered = tla.sub(
                                        tla.tile_view(
                                            pilot_ub, tla.make_shape(64), tla.make_coord(pp * 16 + center_group)
                                        ).load(),
                                        mean,
                                    )
                                    x2 = tla.mul(centered, centered)
                                    square = tla.add(square, x2)
                                    cube = tla.add(cube, tla.mul(x2, centered))
                                var = tla.mul(
                                    tla.full(square.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 1024
                                )
                                third = tla.mul(
                                    tla.full(cube.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 1024
                                )
                                adjust = tla.div(third, tla.max(var, tla.full(1e-15, tla.Float32)))
                                estimate = tla.add(
                                    mean, tla.add(tla.mul(tla.sqrt(var), 1.86), tla.mul(adjust, 0.3689400000000001))
                                )
                                tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(pp)).store(estimate)
                    else:
                        with tla.vec.func(mode="simd"):
                            lm, _ = tla.update_mask(64, tla.Float32)
                            for pp in tla.range_constexpr(0, rows_per_aiv, 1):
                                lane_max = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(pp * 2 + 1)).load()
                                upper_mean = tla.mul(
                                    tla.full(lane_max.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 64
                                )
                                lane_min = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(pp * 2)).load()
                                lower_mean = tla.mul(
                                    tla.full(lane_min.reduce(tla.ReductionOp.ADD, mask=lm), tla.Float32), 1.0 / 64
                                )
                                estimate = tla.add(upper_mean, tla.mul(tla.sub(upper_mean, lower_mean), tile_slope))
                                tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(pp)).store(estimate)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simt", thread_block_dim=64):
                        pr = tla.arch.thread_idx()[0]
                        if pr < rows_per_aiv:
                            if not replay:
                                cuts[task * tile_rows + sub_id * rows_per_aiv + pr] = cut_t[pr * 64]
                                ub_cut[pr] = cut_t[pr * 64]
                    tla.pipe_barrier(tla.pipes.ALL)
                for slot in (0, 1):
                    kb = pair * 2 + slot
                    if kb >= nkb:
                        kb = nkb - 1
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready[slot], tla.pipes.VECTOR, aiv_id=1)
                    if tla.const_expr(packed_output and max_k_pad > 16384 or ntiles == 128 and max_k_pad == 102400):
                        raw_view = tla.make_tensor(
                            raw_ub[slot],
                            tla.make_layout(
                                tla.make_shape(half_m * kblock),
                                tla.make_stride(1),
                            ),
                        )
                    else:
                        raw_view = tla.make_tensor(
                            raw_ub[slot],
                            tla.make_layout(
                                tla.make_shape(half_m, kblock),
                                tla.make_stride(kblock, 1),
                                origin_shape=tla.make_shape(half_m, kblock),
                            ),
                        )
                    score_view = tla.make_tensor(
                        score_ub[slot],
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(kblock, 1),
                        ),
                    )
                    packed_vt = tla.make_tensor(pvp[slot], pack_layout)
                    m_score[slot].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        mask64, _ = tla.update_mask(64, tla.Float32)
                        half_h = n_head // 2
                        for r in tla.range_constexpr(0, rows_per_aiv, 1):
                            acc0 = tla.full(0.0, tla.Float32)
                            acc1 = tla.full(0.0, tla.Float32)
                            accb0 = tla.full(0.0, tla.Float32)
                            accb1 = tla.full(0.0, tla.Float32)
                            if tla.const_expr(
                                packed_output and max_k_pad > 16384 or ntiles == 128 and max_k_pad == 102400
                            ):
                                # Interleave independent half-head accumulators.
                                for head in tla.range(0, half_h, 1):
                                    w_reg = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0 = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 0)
                                    )
                                    qk0 = tla.max(h0.load(), zero_f)
                                    if tla.const_expr(False):
                                        acc0 = li_fma(qk0, w_reg, acc0)
                                    else:
                                        acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                    h1 = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head) + 1)
                                    )
                                    qk1 = tla.max(h1.load(), zero_f)
                                    if tla.const_expr(False):
                                        acc1 = li_fma(qk1, w_reg, acc1)
                                    else:
                                        acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                                    head2 = head + half_h
                                    w_regb = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0b = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 0)
                                    )
                                    qk0b = tla.max(h0b.load(), zero_f)
                                    if tla.const_expr(False):
                                        accb0 = li_fma(qk0b, w_regb, accb0)
                                    else:
                                        accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                    h1b = tla.tile_view(
                                        raw_view, tla.make_shape(64), tla.make_coord(2 * (r * n_head + head2) + 1)
                                    )
                                    qk1b = tla.max(h1b.load(), zero_f)
                                    if tla.const_expr(False):
                                        accb1 = li_fma(qk1b, w_regb, accb1)
                                    else:
                                        accb1 = tla.add(accb1, tla.mul(qk1b, w_regb, mask=mask64), mask=mask64)
                            else:
                                # two runtime head loops keep the epilogue body small.
                                for head in tla.range(0, half_h, 1):
                                    w_reg = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0 = tla.tile_view(
                                        raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head, 0)
                                    )
                                    qk0 = tla.max(h0.load(), zero_f, mask=mask64)
                                    acc0 = tla.add(acc0, tla.mul(qk0, w_reg, mask=mask64), mask=mask64)
                                    h1 = tla.tile_view(
                                        raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head, 1)
                                    )
                                    qk1 = tla.max(h1.load(), zero_f, mask=mask64)
                                    acc1 = tla.add(acc1, tla.mul(qk1, w_reg, mask=mask64), mask=mask64)
                                for head2 in tla.range(half_h, n_head, 1):
                                    w_regb = tla.tile_view(
                                        w_2d,
                                        tla.make_shape(1, 1),
                                        tla.make_coord(sub_id * rows_per_aiv + r, head2),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    h0b = tla.tile_view(
                                        raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head2, 0)
                                    )
                                    qk0b = tla.max(h0b.load(), zero_f, mask=mask64)
                                    accb0 = tla.add(accb0, tla.mul(qk0b, w_regb, mask=mask64), mask=mask64)
                                    h1b = tla.tile_view(
                                        raw_view, tla.make_shape(1, 64), tla.make_coord(r * n_head + head2, 1)
                                    )
                                    qk1b = tla.max(h1b.load(), zero_f, mask=mask64)
                                    accb1 = tla.add(accb1, tla.mul(qk1b, w_regb, mask=mask64), mask=mask64)
                            acc0 = tla.add(acc0, accb0, mask=mask64)
                            acc1 = tla.add(acc1, accb1, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 0),
                            ).store(acc0, mask=mask64)
                            tla.tile_view(
                                score_view,
                                tla.make_shape(1, 64),
                                tla.make_coord(r, 1),
                            ).store(acc1, mask=mask64)
                            cutoff = tla.tile_view(cut_t, tla.make_shape(64), tla.make_coord(r)).load()
                            ovreg = tla.tile_view(ov_t, tla.make_shape(64), tla.make_coord(r)).load()
                            lanes = tla.arange(0, dtype=tla.Int32)
                            keep0 = tla.cmp(acc0, cutoff, "gt")
                            keep1 = tla.cmp(acc1, cutoff, "gt")
                            zero_i = tla.full(0, tla.Int32)
                            one_i = tla.full(1, tla.Int32)
                            n0 = tla.full(
                                tla.add(zero_i, one_i, mask=keep0).reduce(tla.ReductionOp.ADD, mask=mask64), tla.Int32
                            )
                            n1 = tla.full(
                                tla.add(zero_i, one_i, mask=keep1).reduce(tla.ReductionOp.ADD, mask=mask64), tla.Int32
                            )
                            if tla.const_expr(paired):
                                if tla.const_expr(short_list):
                                    row_dst = tla.tile_view(joined_large, tla.make_shape(1, 128), tla.make_coord(r, 0))
                                else:
                                    row_dst = tla.tile_view(joined, tla.make_shape(1, pack_width), tla.make_coord(r, 0))
                                cnt = tla.tile_view(first_count, tla.make_shape(64), tla.make_coord(r))
                                prev = zero_i
                                if (pair * 2 + slot) % (block_keys // 128) == 0:
                                    row_dst.store(
                                        tla.full(float("-inf"), tla.Float32),
                                        mask=tla.cmp(lanes, tla.full(pack_width, tla.Int32), "lt"),
                                    )
                                else:
                                    prev = cnt.load()
                                if pair * 2 + slot < nkb:
                                    cnt.store(tla.add(prev, tla.add(n0, n1)))
                                    ovreg = tla.max(ovreg, tla.add(prev, tla.add(n0, n1)))
                                    idx0 = tla.add(lanes, (kb % (block_keys // 128)) * 128)
                                    bits0 = tla.bitwise_or(
                                        tla.bitwise_and(acc0.bitcast(tla.Int32), tla.full(-block_keys, tla.Int32)), idx0
                                    )
                                    bits1 = tla.bitwise_or(
                                        tla.bitwise_and(acc1.bitcast(tla.Int32), tla.full(-block_keys, tla.Int32)),
                                        tla.add(idx0, 64),
                                    )
                                    pos = tla.add(lanes, prev)
                                    m0 = tla.bitwise_and(
                                        tla.cmp(lanes, n0, "lt"),
                                        tla.cmp(pos, tla.full(128 if short_list else pack_width, tla.Int32), "lt"),
                                    )
                                    tla.scatter(
                                        row_dst,
                                        tla.squeeze(bits0.bitcast(tla.Float32), keep0),
                                        pos.bitcast(tla.UInt32),
                                        mask=m0,
                                    )
                                    pos = tla.add(pos, n0)
                                    m1 = tla.bitwise_and(
                                        tla.cmp(lanes, n1, "lt"),
                                        tla.cmp(pos, tla.full(128 if short_list else pack_width, tla.Int32), "lt"),
                                    )
                                    tla.scatter(
                                        row_dst,
                                        tla.squeeze(bits1.bitcast(tla.Float32), keep1),
                                        pos.bitcast(tla.UInt32),
                                        mask=m1,
                                    )
                            else:
                                ovreg = tla.max(ovreg, tla.add(n0, n1))
                                bits0 = tla.bitwise_or(
                                    tla.bitwise_and(acc0.bitcast(tla.Int32), tla.full(-128, tla.Int32)), lanes
                                )
                                bits1 = tla.bitwise_or(
                                    tla.bitwise_and(acc1.bitcast(tla.Int32), tla.full(-128, tla.Int32)),
                                    tla.add(lanes, 64),
                                )
                                v0 = tla.where(
                                    tla.cmp(lanes, n0, "lt"),
                                    tla.squeeze(bits0.bitcast(tla.Float32), keep0),
                                    tla.full(float("-inf"), tla.Float32),
                                )
                                v1 = tla.squeeze(bits1.bitcast(tla.Float32), keep1)
                                lo = tla.sub(
                                    tla.full(pack_width, tla.Int32), tla.min(n1, tla.full(pack_width, tla.Int32))
                                )
                                row_dst = tla.tile_view(packed_vt, tla.make_shape(1, pack_width), tla.make_coord(r, 0))
                                row_dst.store(v0, mask=tla.cmp(lanes, lo, "lt"))
                                hi_mask = tla.bitwise_and(tla.cmp(lanes, n1, "lt"), tla.cmp(lanes, pack_width, "lt"))
                                dest = tla.sub(tla.full(pack_width - 1, tla.Int32), lanes)
                                tla.scatter(row_dst, v1, dest.bitcast(tla.UInt32), mask=hi_mask)
                            tla.tile_view(ov_t, tla.make_shape(64), tla.make_coord(r)).store(ovreg)
                            bmin = tla.min(acc0, acc1, mask=mask64)
                            bmax = tla.max(acc0, acc1, mask=mask64)
                            pmax = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).load()
                            pmin = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).load()
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2)).store(
                                tla.min(bmin, pmin, mask=mask64)
                            )
                            tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(r * 2 + 1)).store(
                                tla.max(bmax, pmax, mask=mask64)
                            )
                    m_score[slot].unlock(pipe=tla.pipes.VECTOR)
                    if pair + 1 < n_pairs:
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=0)
                        tla.cross_core_set_flag(free[slot], tla.pipes.VECTOR, aiv_id=1)
                    gm_score = tla.make_tensor(
                        scores.ptr
                        + _ring_score_offset(
                            tla.arch.block_idx() * tile_rows + sub_id * rows_per_aiv,
                            ntiles * 8,
                            max_k_pad,
                            packed_output,
                        )
                        + kb * kblock,
                        tla.make_layout(
                            tla.make_shape(rows_per_aiv, kblock),
                            tla.make_stride(max_k_pad, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    m_score[slot].lock(pipe=tla.pipes.MTE3)
                    if tla.const_expr(replay):
                        if row_id % 8 // 4 == sub_id:
                            base = tla.arch.block_idx().to(tla.Int64) * tla.Int64(max_k_pad) + (kb * kblock).to(
                                tla.Int64
                            )
                            dest = tla.make_tensor(
                                scores.ptr + base,
                                tla.make_layout(
                                    tla.make_shape(1, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(
                                dest, tla.tile_view(score_view, tla.make_shape(1, 128), tla.make_coord(row_id % 4, 0))
                            )
                    else:
                        if tla.const_expr(not compact_only):
                            tla.copy(gm_score, score_view)
                        row_start = (tla.arch.block_idx() * tile_rows + sub_id * rows_per_aiv).to(
                            tla.Int64
                        ) * tla.Int64(1024 if short_list else pack_stride)
                        if pair < 4:
                            if tla.const_expr(packed20 and not output_arena and not short_list):
                                pitch = 24576
                                src_off = (tla.arch.block_idx() * 8 + sub_id * 4) * pitch + kb * 128
                                sample = tla.make_layout(
                                    tla.make_shape(4, 128), tla.make_stride(pitch, 1), layoutTag=tla.arch.RowMajor
                                )
                                tla.copy(tla.make_tensor(scores.ptr + src_off, sample), score_view)
                            else:
                                sample_dst = tla.make_layout(
                                    tla.make_shape(rows_per_aiv, 128),
                                    tla.make_stride(1024 if short_list else pack_stride, 1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                tla.copy(
                                    tla.make_tensor(
                                        packed_values.ptr + row_start + kb.to(tla.Int64) * tla.Int64(128), sample_dst
                                    ),
                                    score_view,
                                )
                        elif tla.const_expr(paired):
                            if tla.const_expr(slot == 1):
                                pack_off = (
                                    row_start
                                    + tla.Int64(pack_prefix)
                                    + (pair // (block_keys // 256)).to(tla.Int64) * tla.Int64(pack_width)
                                )
                                pl = tla.make_layout(
                                    tla.make_shape(rows_per_aiv, pack_width),
                                    tla.make_stride(pack_stride, 1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                if tla.const_expr(short_list):
                                    if (pair + 1) % (block_keys // 256) == 0 or pair + 1 == n_pairs:
                                        group_idx = (pair // (block_keys // 256)) - (1024 // block_keys)
                                        with tla.vec.func(mode="simt", thread_block_dim=256):
                                            th = tla.arch.thread_idx()[0]
                                            spill_row = th // 64
                                            col = th % 64
                                            previous = sp_count[spill_row]
                                            n = first_count[spill_row * 64] - 64
                                            if n > 0 and col < n and previous + col < 64:
                                                sp_v[spill_row * 64 + previous + col] = joined_large[
                                                    spill_row, 64 + col
                                                ]
                                                sp_i[spill_row * 64 + previous + col] = 1024 + group_idx * 64
                                            tla.arch.sync_threads()
                                            if col == 0 and n > 0:
                                                sp_count[spill_row] = previous + n
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        if group_idx < 32:
                                            prefix = tla.make_tensor(
                                                tla.recast_ptr(
                                                    scores.ptr
                                                    + (tla.arch.block_idx() * 8 + sub_id * 4) * 2048
                                                    + group_idx * 64,
                                                    dtype=tla.Float32,
                                                ),
                                                tla.make_layout(
                                                    tla.make_shape(4, 64),
                                                    tla.make_stride(2048, 1),
                                                    layoutTag=tla.arch.RowMajor,
                                                ),
                                            )
                                            tla.copy(prefix, joined_head)
                                        else:
                                            local = tla.make_tensor(
                                                slab + 36416,
                                                tla.make_layout(
                                                    tla.make_shape(4 * (pack_stride - 3072)), tla.make_stride(1)
                                                ),
                                            )
                                            with tla.vec.func(mode="simt", thread_block_dim=256):
                                                lane = tla.arch.thread_idx()[0]
                                                local[
                                                    (lane // 64) * (pack_stride - 3072)
                                                    + (group_idx - 32) * 64
                                                    + lane % 64
                                                ] = joined_head[lane // 64, lane % 64]
                                            tla.pipe_barrier(tla.pipes.ALL)
                                elif tla.const_expr(packed20 and not output_arena):
                                    pos = pack_prefix + (pair // (block_keys // 256)) * pack_width
                                    slotrow = tla.arch.block_idx() * 8 + sub_id * 4
                                    if pos < 24576:
                                        pl1 = tla.make_layout(
                                            tla.make_shape(4, pack_width),
                                            tla.make_stride(24576, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        )
                                        tla.copy(tla.make_tensor(scores.ptr + slotrow * 24576 + pos, pl1), joined)
                                    else:
                                        pitch2 = pack_stride - 24576
                                        pl2 = tla.make_layout(
                                            tla.make_shape(4, pack_width),
                                            tla.make_stride(pitch2, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        )
                                        tla.copy(
                                            tla.make_tensor(packed_values.ptr + (slotrow * pitch2 + pos - 24576), pl2),
                                            joined,
                                        )
                                else:
                                    tla.copy(tla.make_tensor(packed_values.ptr + pack_off, pl), joined)
                            tla.pipe_barrier(tla.pipes.ALL)
                        else:
                            pack_off = row_start + tla.Int64(pack_prefix) + kb.to(tla.Int64) * tla.Int64(pack_width)
                            pl = tla.make_layout(
                                tla.make_shape(rows_per_aiv, pack_width),
                                tla.make_stride(pack_stride, 1),
                                layoutTag=tla.arch.RowMajor,
                            )
                            if tla.const_expr(packed20 and not output_arena):
                                pos128 = pack_prefix + kb * pack_width
                                slot128 = tla.arch.block_idx() * 8 + sub_id * 4
                                if pos128 < 24576:
                                    prefix_layout = tla.make_layout(
                                        tla.make_shape(4, pack_width),
                                        tla.make_stride(24576, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    )
                                    tla.copy(
                                        tla.make_tensor(scores.ptr + (slot128 * 24576 + pos128), prefix_layout),
                                        packed_vt,
                                    )
                                else:
                                    suffix_stride = pack_stride - 24576
                                    suffix_layout = tla.make_layout(
                                        tla.make_shape(4, pack_width),
                                        tla.make_stride(suffix_stride, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    )
                                    tla.copy(
                                        tla.make_tensor(
                                            packed_values.ptr + (slot128 * suffix_stride + pos128 - 24576),
                                            suffix_layout,
                                        ),
                                        packed_vt,
                                    )
                            else:
                                tla.copy(tla.make_tensor(packed_values.ptr + pack_off, pl), packed_vt)
                    m_score[slot].unlock(pipe=tla.pipes.MTE3)
            m_w.unlock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mred, _ = tla.update_mask(64, tla.Float32)
                for rm3 in tla.range_constexpr(0, rows_per_aiv, 1):
                    mnv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).load()
                    mxv = tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).load()
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2)).store(
                        tla.full(mnv.reduce(tla.ReductionOp.MIN, mask=mred), tla.Float32)
                    )
                    tla.tile_view(mm_t, tla.make_shape(64), tla.make_coord(rm3 * 2 + 1)).store(
                        tla.full(mxv.reduce(tla.ReductionOp.MAX, mask=mred), tla.Float32)
                    )
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                tm = tla.arch.thread_idx()[0]
                if tm == 0:
                    for rm2 in tla.range_constexpr(0, rows_per_aiv, 1):
                        rr2 = task * tile_rows + sub_id * rows_per_aiv + rm2
                        if not replay:
                            ov_val = sp_count[rm2] if short_list else ov_t[rm2 * 64]
                            overflow[rr2] = ov_val
                            ub_ov[rm2] = ov_val
                        if not replay:
                            row_range[rr2, 0] = mm_t[rm2 * 128]
                            ub_min[rm2] = mm_t[rm2 * 128]
                        if not replay:
                            row_range[rr2, 1] = mm_t[rm2 * 128 + 64]
                            ub_max[rm2] = mm_t[rm2 * 128 + 64]
            tla.pipe_barrier(tla.pipes.ALL)
            for lane_row in tla.range(0, rows_per_aiv, 1):
                rr = task * tile_rows + sub_id * rows_per_aiv + lane_row
                if tla.const_expr(replay):
                    if rr == row_id:
                        stream_li_topk(
                            slab,
                            scores,
                            rv,
                            row_range,
                            out,
                            thr,
                            dirty,
                            rr,
                            max_k_pad,
                            2048,
                            ntiles * 8,
                            0.0,
                            0,
                            True,
                            False,
                            packed20,
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        stream_li_exact(
                            slab,
                            q,
                            w,
                            k,
                            scores,
                            rv,
                            thr,
                            tile_koff,
                            blen,
                            dirty,
                            rr,
                            32,
                            128,
                            8,
                            max_k_pad,
                            ntiles * 8,
                            1024,
                            _BAND,
                            True,
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        stream_li_topk(
                            slab,
                            scores,
                            rv,
                            row_range,
                            out,
                            thr,
                            dirty,
                            rr,
                            max_k_pad,
                            2048,
                            ntiles * 8,
                            _BAND,
                            1,
                            True,
                            False,
                            packed20,
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                else:
                    trivial = tla.Int32(0)
                    if ub_min[lane_row] == ub_max[lane_row] and rv[rr] >= 2048:
                        # Reordered dot products cannot change a row whose weights are all zero.
                        wf_check = tla.make_tensor(
                            w.ptr + rr * 32, tla.make_layout(tla.make_shape(32), tla.make_stride(1))
                        )
                        trivial = tla.Int32(1)
                        for h_check in tla.range(0, 32, 1):
                            if wf_check[h_check].to(tla.Float32) != 0.0:
                                trivial = tla.Int32(0)
                    if trivial != 0:
                        local_ids = tla.make_tensor(
                            tla.recast_ptr(slab + 8192, dtype=tla.Int32),
                            tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
                        )
                        with tla.vec.func(mode="simd"):
                            for g_seq in tla.range(0, 32, 1):
                                tla.tile_view(local_ids, tla.make_shape(64), tla.make_coord(g_seq)).store(
                                    tla.arange(g_seq * 64, dtype=tla.Int32)
                                )
                        tla.pipe_barrier(tla.pipes.ALL)
                        if tla.const_expr(packed_output):
                            _store_packed_indices(slab, local_ids, scores, rr, ntiles * 8, max_k_pad > 16384)
                        elif tla.const_expr(packed20):
                            _bank_store(slab, local_ids, out, rr, short_list)
                        else:
                            seq_out = tla.make_tensor(
                                out.ptr + rr * 2048, tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
                            )
                            tla.copy(seq_out, local_ids)
                            tla.pipe_barrier(tla.pipes.ALL)
                        flags[rr] = 0
                    else:
                        if compact_only and ub_ov[lane_row] > pack_width:
                            with tla.vec.func(mode="simt", thread_block_dim=64):
                                if tla.arch.thread_idx()[0] == 0:
                                    flags[rr] = 1
                                    ub_state[0] = 1
                            tla.pipe_barrier(tla.pipes.ALL)
                        else:
                            li_ring_select_packed(
                                slab,
                                q,
                                w,
                                k,
                                tile_koff,
                                rr,
                                scores,
                                rv,
                                row_range,
                                out,
                                packed_indices,
                                bi,
                                bn,
                                sn,
                                thr,
                                flags,
                                cuts,
                                packed_values,
                                packed_indices,
                                overflow,
                                32,
                                128,
                                8,
                                max_k_pad,
                                ntiles * 8,
                                2048,
                                16384 if max_k_pad > 131072 else 8192,
                                1024,
                                _BAND,
                                4096,
                                3,
                                False,
                                compact_only,
                                packed_output,
                                packed20,
                                output_arena,
                            )
                        tla.pipe_barrier(tla.pipes.ALL)
                        if not compact_only and ub_state[0] != 0:
                            stream_li_topk(
                                slab,
                                scores,
                                rv,
                                row_range,
                                out,
                                thr,
                                dirty,
                                rr,
                                max_k_pad,
                                2048,
                                ntiles * 8,
                                0.0,
                                0,
                                False,
                                packed_output,
                            )
                            tla.pipe_barrier(tla.pipes.ALL)
                            stream_li_exact(
                                slab,
                                q,
                                w,
                                k,
                                scores,
                                rv,
                                thr,
                                tile_koff,
                                blen,
                                dirty,
                                rr,
                                32,
                                128,
                                8,
                                max_k_pad,
                                ntiles * 8,
                                1024,
                                _BAND,
                                False,
                                packed_output,
                            )
                            tla.pipe_barrier(tla.pipes.ALL)
                            stream_li_topk(
                                slab,
                                scores,
                                rv,
                                row_range,
                                out,
                                thr,
                                dirty,
                                rr,
                                max_k_pad,
                                2048,
                                ntiles * 8,
                                _BAND,
                                1,
                                False,
                                packed_output,
                            )
                        elif not (packed_output or packed20 or short_list) and ub_state[0] == 0 and ub_state[1] > 0:
                            _li_ring_refine_row(
                                slab,
                                q,
                                w,
                                k,
                                bi,
                                bn,
                                sn,
                                tile_koff,
                                out,
                                packed_indices,
                                flags,
                                rr,
                                32,
                                128,
                                8,
                                ntiles * 8,
                                2048,
                                1024,
                                False,
                                wide,
                            )
                        tla.pipe_barrier(tla.pipes.ALL)
            for last_slot in (0, 1):
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[last_slot], tla.pipes.VECTOR, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


_medium_plan = _thread_local()


def _run_packed_medium(query, key, weights, output, rows):
    tag = tla.arch.RowMajor
    identity = (torch.npu.current_device(), rows, query.dtype, weights.dtype)
    plan = getattr(_medium_plan, "direct", None)
    if plan is None or plan[0] != identity:
        flat = (output.reshape(-1), tag)
        inputs = [(query.reshape(-1, 128), tag), (key.reshape(-1, 128), tag), (weights.reshape(rows, 32), tag), flat]
        init = _artifact(("direct-init", rows), _init_direct16, [flat, rows])
        compute = _artifact(("direct-ring", rows, query.dtype, weights.dtype), _compute_direct16, inputs + [rows])
        expand = _artifact(("expand-packed", rows), li_expand_packed_indices, [flat, rows])
        plan = (identity, init, compute, expand)
        _medium_plan.direct = plan
    _, init, compute, expand = plan
    arg = (output, tag)
    init(arg, block_num=rows // 256)
    compute((query, tag), (key, tag), (weights, tag), arg, block_num=32)
    expand(arg, block_num=32)
    return output


@tla.kernel
def _ub_build_queue(flags: tla.Tensor, queue: tla.Tensor):
    ids = tla.allocate(1024, tla.Int32, tla.AddressSpace.ub, 256)
    vals = tla.allocate(1024, tla.Int32, tla.AddressSpace.ub, 256)
    count = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    layout = tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    a = tla.make_tensor(ids, layout)
    v = tla.make_tensor(vals, layout)
    c = tla.make_tensor(count, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    with tla.vector():
        tla.copy(v, tla.make_tensor(flags.ptr, layout))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            base = tla.full(0, tla.Int32)
            zero = tla.full(0, tla.Int32)
            one = tla.full(1, tla.Int32)
            lane = tla.arange(0, dtype=tla.Int32)
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            for g in tla.range(0, 16, 1):
                x = tla.tile_view(v, tla.make_shape(64), tla.make_coord(g)).load()
                keep = tla.cmp(x, 0, "ne")
                n = tla.full(tla.add(zero, one, mask=keep).reduce(tla.ReductionOp.ADD, mask=mask), tla.Int32)
                tla.scatter(
                    a,
                    tla.squeeze(tla.add(lane, g * 64), keep),
                    tla.add(lane, base).bitcast(tla.UInt32),
                    mask=tla.cmp(lane, n, "lt"),
                )
                base = tla.add(base, n)
            tla.tile_view(c, tla.make_shape(64), tla.make_coord(0)).store(base)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(tla.make_tensor(queue.ptr, layout), a)
        tla.copy(tla.make_tensor(queue.ptr + 1024, tla.make_layout(tla.make_shape(64), tla.make_stride(1))), c)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _expand_limits(out: tla.Tensor, start: tla.Constexpr[int], stop: tla.Constexpr[int]):
    shape = tla.make_layout(tla.make_shape(1280), tla.make_stride(1))
    final = tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
    a = tla.make_tensor(tla.allocate(1280, tla.Int32, tla.AddressSpace.ub, 256), shape)
    b = tla.make_tensor(tla.allocate(2048, tla.Int32, tla.AddressSpace.ub, 256), final)
    with tla.vector():
        for row in tla.range(start + tla.arch.block_idx(), stop, tla.arch.block_num()):
            tla.copy(a, tla.make_tensor(out.ptr + row * 1280, shape))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=256):
                lane = tla.arch.thread_idx()[0]
                high = a[lane * 5 + 4]
                for pair in tla.range_constexpr(0, 4, 1):
                    lo = a[lane * 5 + pair]
                    b[lane * 8 + pair * 2] = (lo & 65535) | (((high >> (pair * 8)) & 15) << 16)
                    b[lane * 8 + pair * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pair * 8 + 4)) & 15) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + row * 2048, final), b)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _strict_queue(flags: tla.Tensor, queue: tla.Tensor, rows: tla.Constexpr[int]):
    with tla.vector():
        count = tla.Int32(0)
        for row in tla.range(0, rows, 1):
            if flags[row] != 0:
                queue[count] = row
                count = count + 1
        queue[rows] = count


def _one_row(q, k, w, out, arena):
    keys = k.shape[0]
    pos = 0

    def take(n):
        nonlocal pos
        begin = pos
        pos += ((n + 63) // 64) * 64
        assert pos <= arena.numel()
        return arena[begin : begin + n]

    q32 = take(32 * 128).view(torch.float32).view(32, 128)
    w32 = take(32).view(torch.float32)
    k32 = take(keys * 128).view(torch.float32).view(keys, 128)
    dots = take(32 * keys).view(torch.float32).view(32, keys)
    scores = take(keys).view(torch.float32)
    values = take(keys).view(torch.float32)
    order = take(2 * keys).view(torch.int64)
    q32.copy_(q.reshape(32, 128))
    w32.copy_(w.reshape(32))
    k32.copy_(k.reshape(keys, 128))
    torch.mm(q32, k32.T, out=dots)
    dots.relu_().mul_(w32.unsqueeze(1))
    torch.sum(dots, dim=0, out=scores)
    torch.sort(scores, dim=0, descending=True, stable=True, out=(values, order))
    out.view(-1).copy_(order[:2048])


@tla.kernel
def _direct_setup(
    w: tla.Tensor,
    raw: tla.Tensor,
    start: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    keys: tla.Constexpr[int],
    blocks: tla.Constexpr[int],
):
    ntiles = rows // 8
    max_k_pad = (keys + 127) // 128 * 128
    stride = (max_k_pad // 128 - 8) * 32 + 1024
    score_pos = (start + rows) * 1024
    pack_pos = score_pos + blocks * 8 * max_k_pad
    vis_pos = pack_pos + ((blocks * 8 + 2) * stride + 63) // 64 * 64
    offset_pos = vis_pos + rows
    end_pos = offset_pos + (ntiles + 63) // 64 * 64
    weight_pos = end_pos + (ntiles + 63) // 64 * 64
    range_pos = weight_pos + rows * 32
    cut_pos = range_pos + rows * 2
    threshold_pos = cut_pos + rows
    state_pos = threshold_pos + rows

    weights = tla.make_tensor(
        tla.recast_ptr(raw.ptr + weight_pos, dtype=tla.Float32),
        tla.make_layout(tla.make_shape(rows * 32), tla.make_stride(1)),
    )
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=256):
            i = tla.arch.block_idx() * 256 + tla.arch.thread_idx()[0]
            for pos in tla.range(i, rows * 32, 16384):
                weights[pos] = w[start * 32 + pos].to(tla.Float32)
            for j in tla.range(i, rows * 6, 16384):
                raw[state_pos + j] = 0
            if i < rows:
                raw[vis_pos + i] = keys - rows + i + 1
            if i < ntiles:
                raw[offset_pos + i] = 0
                raw[end_pos + i] = keys - rows + i * 8 + 8


@tla.kernel
def _direct_dense(
    q_full: tla.Tensor,
    k: tla.Tensor,
    raw: tla.Tensor,
    start: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    keys: tla.Constexpr[int],
    blocks: tla.Constexpr[int],
    CUT_SLOPE: tla.Constexpr[float],
    slope_step: tla.Constexpr[float],
):
    n_head = 32
    head_dim = 128
    tile_rows = 8
    ntiles = rows // 8
    max_k_pad = (keys + 127) // 128 * 128
    stride = (max_k_pad // 128 - 8) * 32 + 1024
    score_pos = (start + rows) * 1024
    pack_pos = score_pos + blocks * 8 * max_k_pad
    vis_pos = pack_pos + ((blocks * 8 + 2) * stride + 63) // 64 * 64
    offset_pos = vis_pos + rows
    end_pos = offset_pos + (ntiles + 63) // 64 * 64
    weight_pos = end_pos + (ntiles + 63) // 64 * 64
    range_pos = weight_pos + rows * 32
    cut_pos = range_pos + rows * 2
    threshold_pos = cut_pos + rows
    state_pos = threshold_pos + rows
    row_layout = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
    tile_layout = tla.make_layout(tla.make_shape(ntiles), tla.make_stride(1))
    fp = tla.recast_ptr(raw.ptr, dtype=tla.Float32)
    q = tla.make_tensor(
        q_full.ptr + start * 4096, tla.make_layout(tla.make_shape(rows * 32, 128), tla.make_stride(128, 1))
    )
    w = tla.make_tensor(fp + weight_pos, tla.make_layout(tla.make_shape(rows, 32), tla.make_stride(32, 1)))
    tile_koff = tla.make_tensor(raw.ptr + offset_pos, tile_layout)
    tile_vis = tla.make_tensor(raw.ptr + end_pos, tile_layout)
    scores = tla.make_tensor(
        fp + score_pos, tla.make_layout(tla.make_shape(blocks * 8 * max_k_pad), tla.make_stride(1))
    )
    row_range = tla.make_tensor(fp + range_pos, tla.make_layout(tla.make_shape(rows, 2), tla.make_stride(2, 1)))
    cuts = tla.make_tensor(fp + cut_pos, row_layout)
    packed_values = tla.make_tensor(
        fp + pack_pos, tla.make_layout(tla.make_shape((blocks * 8 + 2) * stride), tla.make_stride(1))
    )
    thr = tla.make_tensor(fp + threshold_pos, row_layout)
    packed_indices = thr
    overflow = tla.make_tensor(raw.ptr + state_pos, row_layout)
    rv = tla.make_tensor(raw.ptr + vis_pos, row_layout)
    out = tla.make_tensor(raw.ptr + start * 1024, tla.make_layout(tla.make_shape(rows, 2048), tla.make_stride(2048, 1)))
    flags = tla.make_tensor(raw.ptr + state_pos + rows, row_layout)
    bi = flags
    bn = tla.make_tensor(raw.ptr + state_pos + rows * 2, row_layout)
    sn = tla.make_tensor(raw.ptr + state_pos + rows * 3, row_layout)
    dirty = tla.make_tensor(raw.ptr + state_pos + rows * 4, row_layout)
    blen = tla.make_tensor(raw.ptr + state_pos + rows * 5, row_layout)
    last_key_block = k
    schedule = tile_koff
    partial_block = -1
    packed_output = True
    compact_only = False
    replay = False
    packed20 = False
    output_arena = False
    _li_ring_packed_body(
        q,
        k,
        w,
        tile_koff,
        tile_vis,
        scores,
        row_range,
        cuts,
        packed_values,
        packed_indices,
        overflow,
        rv,
        out,
        flags,
        bi,
        bn,
        sn,
        thr,
        dirty,
        blen,
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        ntiles,
        schedule,
        last_key_block,
        partial_block,
        CUT_SLOPE,
        compact_only,
        replay,
        slope_step,
        packed_output,
        packed20,
        output_arena,
    )


def _run_flat_dense(q, k, w, indices):
    rows, keys = q.shape[1], k.shape[1]
    tag = tla.arch.RowMajor
    raw = indices.reshape(-1)
    identity = (q.device, q.dtype, w.dtype, rows, keys)
    plan = getattr(_medium_plan, "flat_waves", None)
    if plan is None or plan[0] != identity:
        waves = []
        qa = (q.reshape(-1, 128), tag)
        ka = (k.reshape(-1, 128), tag)
        wa = (w.reshape(-1), tag)
        oa = (raw, tag)
        edges = (0, 5888, 8192) if (rows, keys) == (8192, 32768) else (0, rows)
        for start, end in zip(edges, edges[1:]):
            count = end - start
            limit = keys - rows + end
            pad = (limit + 127) // 128 * 128
            stride = (pad // 128 - 8) * 32 + 1024
            available = rows * 2048 - end * 1024
            blocks = min(32, (available - count * 44 - 2 * stride - 4096) // (8 * (stride + pad)))
            target = 3400 if (limit - count) >= 20000 else 3000
            slope = (_inv_norm(1 - min(0.25, target / (limit - count + 8))) - 1.766) / 3.532
            step = ((_inv_norm(1 - min(0.25, target / limit)) - 1.766) / 3.532 - slope) / (count // 8 - 1)
            spec = [start, count, limit, blocks]
            setup = _artifact(("direct-wave-setup", *identity, *spec), _direct_setup, [wa, oa, *spec])
            compute = _artifact(
                ("direct-wave-score", *identity, *spec), _direct_dense, [qa, ka, oa, *spec, slope, step]
            )
            waves.append((setup, compute, blocks))
        plan = (identity, waves)
        _medium_plan.flat_waves = plan
    out_arg = (indices, tag)
    for setup, compute, blocks in plan[1]:
        setup((w, tag), out_arg, block_num=64)
        compute((q, tag), (k, tag), out_arg, block_num=blocks)
    packed, temp = raw.view(2, -1).unbind()
    temp.view(64, 2, -1).copy_(packed.view(2, 64, -1).transpose(0, 1))
    flat = (raw, tag)
    _artifact(("expand-dense-banks", rows), _expand_dense_banks, [flat, rows])(flat, block_num=64)
    return indices


def _dense_segment(q, k, w, dest, arena):
    rows, keys = q.shape[1], k.shape[1]
    nt = rows // 8
    pad = (keys + 16383) // 16384 * 16384
    blocks = min(32, nt)
    offset = 0

    def take(size):
        nonlocal offset
        start = offset
        offset += ((size + 63) // 64) * 64
        assert offset <= arena.numel()
        return arena[start : start + size]

    tag = tla.arch.RowMajor
    ranges = take(2 * rows).view(torch.float32).view(rows, 2)
    cuts, thr = take(2 * rows).view(torch.float32).view(2, rows).unbind()
    ov, flags, bn, sn, dirty, blen = take(6 * rows).zero_().view(6, rows).unbind()
    vis = take(rows)
    off = take(nt)
    ends = take(nt)
    torch.arange(keys - rows + 1, keys + 1, out=vis)
    off.zero_()
    torch.arange(keys - rows + 8, keys + 8, 8, out=ends)
    w2 = take(rows * 32).view(torch.float32).view(rows, 32)
    w2.copy_(w.reshape(rows, 32))
    width = 32 if pad <= 49152 else 16
    stride = (pad // 128 - 8) * width + 1024
    scratch = take(blocks * 8 * pad).view(torch.float32)
    pk = take((blocks * 8 + 2) * stride).view(torch.float32)
    bands = take(blocks * 8 * 1024)
    k2 = k.reshape(-1, 128)
    partial = -1
    tail = k2
    if keys % 128:
        partial = keys // 128
        tail = take(128 * 64).view(k.dtype).view(128, 128)
        tail.zero_()
        tail[: keys % 128].copy_(k2[partial * 128 :])
    args = [
        (x, tag)
        for x in (
            q.reshape(-1, 128),
            k2,
            w2,
            off,
            ends,
            scratch,
            ranges,
            cuts,
            pk,
            thr,
            ov,
            vis,
            dest.reshape(rows, 2048),
            flags,
            bands,
            bn,
            sn,
            thr,
            dirty,
            blen,
        )
    ]
    slope = (_inv_norm(1 - min(0.25, 1.45 * 2048 / (keys - rows + 8))) - 1.766) / 3.532
    seq = (off, tag)
    last = (tail, tag)
    par = [*args, 32, 128, 8, pad, nt, seq, last, partial, slope, False, False, 0.0, False, False]
    _artifact(("arena-segment", rows, keys, q.dtype), li_ring_packed, par)(*args, seq, last, block_num=blocks)


def _arena_wave(q, k, w, indices, external=None):
    rows, keys = q.shape[1], k.shape[1]
    nt = rows // 8
    tag = tla.arch.RowMajor
    raw = indices.reshape(-1)
    arena = raw[1280 * rows :] if external is None else external
    offset = 0

    def take(count):
        nonlocal offset
        begin = offset
        offset += ((count + 63) // 64) * 64
        if offset > arena.numel():
            raise ValueError("LI output arena overflow")
        return arena[begin : begin + count]

    rv = take(rows)
    tko = take(nt)
    tvi = take(nt)
    torch.arange(keys - rows + 1, keys + 1, out=rv)
    tko.zero_()
    torch.arange(keys - rows + 8, keys + 8, 8, out=tvi)
    w2 = take(rows * 32).view(torch.float32).view(rows, 32)
    w2.copy_(w.reshape(rows, 32))
    ranges = take(rows * 2).view(torch.float32).view(rows, 2)
    cuts, thr = take(2 * rows).view(torch.float32).view(2, rows).unbind()
    ov, flags, bn, sn, dirty, blen = take(6 * rows).zero_().view(6, rows).unbind()
    queue = take(rows + 64)
    pad = (keys + 16383) // 16384 * 16384
    last_key = k.reshape(-1, 128)
    partial = -1
    if keys % 128:
        partial = keys // 128
        last_key = take(128 * 128 // 2).view(k.dtype).view(128, 128)
        last_key.zero_()
        last_key[: keys % 128].copy_(k.reshape(-1, 128)[partial * 128 :])
    paired_small = rows == 8192 and pad in (114688, 262144)
    width = 16 if pad in (65536, 262144) and not paired_small else 32
    if rows == 12288 and keys == 24576:
        width = 64
    block_keys = (
        (256 if pad == 114688 else 512) if paired_small else ((512 if pad < 786432 else 1024) if pad >= 524288 else 128)
    )
    stride = (pad // block_keys - 1024 // block_keys) * width + 1024
    # Both the inline selection and replay keep refinement candidates in UB.
    bi = flags
    scratch = arena[offset:].view(torch.float32)
    blocks = min(nt, 32, (scratch.numel() - 2 * stride) // (8 * stride))
    assert blocks > 0
    pk = scratch
    repair_blocks = min(nt, 32, scratch.numel() // pad)
    q2 = q.reshape(-1, 128)
    k2 = k.reshape(-1, 128)
    args = [
        (v, tag)
        for v in (
            q2,
            k2,
            w2,
            tko,
            tvi,
            scratch,
            ranges,
            cuts,
            pk,
            thr,
            ov,
            rv,
            indices.view(rows, 2048),
            flags,
            bi,
            bn,
            sn,
            thr,
            dirty,
            blen,
        )
    ]
    slope = _cut_slope_for(keys, 4500.0 if paired_small else (6800.0 if keys > 262144 else 5000.0))
    step = 0.0
    if keys <= 98304:
        mv = keys - rows + 8
        slope = (_inv_norm(1 - min(0.25, 1.55 * 2048 / mv)) - 1.766) / 3.532
    if rows == 12288 and keys == 24576:
        slope = (_inv_norm(1 - 3000 / (keys - rows + 8)) - 1.766) / 3.532
        step = ((_inv_norm(1 - 3000 / keys) - 1.766) / 3.532 - slope) / (nt - 1)
    for replay in (False, True):
        if replay:
            cq = [(flags, tag), (queue, tag)]
            _artifact(("strict-queue", rows), _strict_queue, cq + [rows])(*cq, block_num=1)
        seq = (queue if replay else tko, tag)
        key = (last_key, tag)
        par = [*args, 32, 128, 8, pad, nt, seq, key, partial, slope, not replay, replay, step, False, True, True]
        launch = _artifact(("strict-general", keys, rows, q.dtype, partial, replay), li_ring_packed, par)
        launch(*args, seq, key, block_num=repair_blocks if replay else blocks)
    return indices


def _strict_long(q, k, w, indices, external=None):
    rows, keys = q.shape[1], k.shape[1]
    raw = indices.reshape(-1)
    if rows == 8192 and keys >= 786432 and external is None:
        edges = (0, 5632, 7168, 8192) if keys > 900000 else (0, 7168, 8192)
        for start, end in zip(edges, edges[1:]):
            count = end - start
            # The packed bank grows from the front. Unwritten output remains
            # available as the shortlist arena until each wave finishes.
            dst = raw[start * 1280 : start * 1280 + count * 2048].view(1, count, 1, 2048)
            _arena_wave(q[:, start:end], k[:, : keys - rows + end], w[:, start:end], dst, raw[end * 1280 :])
    else:
        _arena_wave(q, k, w, indices, external)
    tag = tla.arch.RowMajor
    stop = rows
    while stop:
        start = min(stop - 1, (stop * 5 + 7) // 8)
        flat = (raw, tag)
        _artifact(("strict-expand", start, stop), _expand_limits, [flat, start, stop])(flat, block_num=64)
        stop = start
    return indices


@tla.kernel
def _expand18(out: tla.Tensor, start: tla.Constexpr[int], stop: tla.Constexpr[int]):
    shape = tla.make_layout(tla.make_shape(1152), tla.make_stride(1))
    final = tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
    a = tla.make_tensor(tla.allocate(1152, tla.Int32, tla.AddressSpace.ub, 256), shape)
    b = tla.make_tensor(tla.allocate(2048, tla.Int32, tla.AddressSpace.ub, 256), final)
    with tla.vector():
        for row in tla.range(start + tla.arch.block_idx(), stop, tla.arch.block_num()):
            tla.copy(a, tla.make_tensor(out.ptr + row * 1152, shape))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=128):
                lane = tla.arch.thread_idx()[0]
                high = a[lane * 9 + 8]
                for pair in tla.range_constexpr(0, 8, 1):
                    lo = a[lane * 9 + pair]
                    b[lane * 16 + pair * 2] = (lo & 65535) | (((high >> (pair * 4)) & 3) << 16)
                    b[lane * 16 + pair * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pair * 4 + 2)) & 3) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + row * 2048, final), b)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _expand18_prefix(out: tla.Tensor, start: tla.Constexpr[int], stop: tla.Constexpr[int]):
    shape = tla.make_layout(tla.make_shape(1152), tla.make_stride(1))
    final = tla.make_layout(tla.make_shape(2048), tla.make_stride(1))
    a = tla.make_tensor(tla.allocate(1152, tla.Int32, tla.AddressSpace.ub, 256), shape)
    b = tla.make_tensor(tla.allocate(2048, tla.Int32, tla.AddressSpace.ub, 256), final)
    with tla.vector():
        for j in tla.range(0, stop, 1):
            row = stop - 1 - j
            tla.copy(a, tla.make_tensor(out.ptr + row * 1152, shape))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=128):
                lane = tla.arch.thread_idx()[0]
                high = a[lane * 9 + 8]
                for pair in tla.range_constexpr(0, 8, 1):
                    lo = a[lane * 9 + pair]
                    b[lane * 16 + pair * 2] = (lo & 65535) | (((high >> (pair * 4)) & 3) << 16)
                    b[lane * 16 + pair * 2 + 1] = ((lo >> 16) & 65535) | (((high >> (pair * 4 + 2)) & 3) << 16)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.make_tensor(out.ptr + row * 2048, final), b)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _short_init(
    w: tla.Tensor, weight: tla.Tensor, vis: tla.Tensor, off: tla.Tensor, ends: tla.Tensor, state: tla.Tensor
):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=256):
            lane = tla.arch.thread_idx()[0]
            i = tla.arch.block_idx() * 256 + lane
            for part in tla.range_constexpr(0, 4, 1):
                j = part * 8192 + i
                weight[j // 32, j % 32] = w[j // 32, j % 32].to(tla.Float32)
            if i < 1024:
                vis[i] = 102400 - 1024 + i + 1
            if i < 128:
                off[i] = 0
                ends[i] = 102400 - 1024 + i * 8 + 8
            if i < 6144:
                state[i] = 0


@tla.kernel
def _short_direct_compute(
    q: tla.Tensor, k: tla.Tensor, raw: tla.Tensor, slope: tla.Constexpr[float], replay: tla.Constexpr[bool]
):
    fp = tla.recast_ptr(raw.ptr, dtype=tla.Float32)
    row = tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    tile = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    rv = tla.make_tensor(raw.ptr + 1179648, row)
    off = tla.make_tensor(raw.ptr + 1180672, tile)
    ends = tla.make_tensor(raw.ptr + 1180800, tile)
    weight = tla.make_tensor(fp + 1180928, tla.make_layout(tla.make_shape(1024, 32), tla.make_stride(32, 1)))
    ranges = tla.make_tensor(fp + 1213696, tla.make_layout(tla.make_shape(1024, 2), tla.make_stride(2, 1)))
    cuts = tla.make_tensor(fp + 1215744, row)
    thr = tla.make_tensor(fp + 1216768, row)
    ov = tla.make_tensor(raw.ptr + 1217792, row)
    flags = tla.make_tensor(raw.ptr + 1218816, row)
    bn = tla.make_tensor(raw.ptr + 1219840, row)
    sn = tla.make_tensor(raw.ptr + 1220864, row)
    dirty = tla.make_tensor(raw.ptr + 1221888, row)
    blen = tla.make_tensor(raw.ptr + 1222912, row)
    queue = tla.make_tensor(raw.ptr + 1223936, tla.make_layout(tla.make_shape(1088), tla.make_stride(1)))
    pk = tla.make_tensor(fp + 1225024, tla.make_layout(tla.make_shape(262144), tla.make_stride(1)))
    scratch = tla.make_tensor(fp + 1487168, tla.make_layout(tla.make_shape(609984), tla.make_stride(1)))
    out = tla.make_tensor(raw.ptr, tla.make_layout(tla.make_shape(1024, 2048), tla.make_stride(2048, 1)))
    schedule = queue if replay else off
    _li_ring_packed_body(
        q,
        k,
        weight,
        off,
        ends,
        scratch,
        ranges,
        cuts,
        pk,
        thr,
        ov,
        rv,
        out,
        flags,
        flags,
        bn,
        sn,
        thr,
        dirty,
        blen,
        32,
        128,
        8,
        102400,
        128,
        schedule,
        k,
        -1,
        slope,
        not replay,
        replay,
        0.0,
        False,
        True,
        False,
    )


@tla.kernel
def _short_direct_init(w: tla.Tensor, raw: tla.Tensor):
    row = tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    tile = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    vis = tla.make_tensor(raw.ptr + 1179648, row)
    off = tla.make_tensor(raw.ptr + 1180672, tile)
    ends = tla.make_tensor(raw.ptr + 1180800, tile)
    state = tla.make_tensor(raw.ptr + 1217792, tla.make_layout(tla.make_shape(6144), tla.make_stride(1)))
    weight = tla.make_tensor(
        tla.recast_ptr(raw.ptr + 1180928, dtype=tla.Float32),
        tla.make_layout(tla.make_shape(1024, 32), tla.make_stride(32, 1)),
    )
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=256):
            lane = tla.arch.thread_idx()[0]
            i = tla.arch.block_idx() * 256 + lane
            for part in tla.range_constexpr(0, 4, 1):
                j = part * 8192 + i
                weight[j // 32, j % 32] = w[j // 32, j % 32].to(tla.Float32)
            if i < 1024:
                vis[i] = 102400 - 1024 + i + 1
            if i < 128:
                off[i] = 0
                ends[i] = 102400 - 1024 + i * 8 + 8
            if i < 6144:
                state[i] = 0


@tla.kernel
def _short_direct_queue(raw: tla.Tensor):
    flags = tla.make_tensor(raw.ptr + 1218816, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    queue = tla.make_tensor(raw.ptr + 1223936, tla.make_layout(tla.make_shape(1088), tla.make_stride(1)))
    ids = tla.allocate(1024, tla.Int32, tla.AddressSpace.ub, 256)
    vals = tla.allocate(1024, tla.Int32, tla.AddressSpace.ub, 256)
    count = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    layout = tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    a = tla.make_tensor(ids, layout)
    v = tla.make_tensor(vals, layout)
    c = tla.make_tensor(count, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    with tla.vector():
        tla.copy(v, tla.make_tensor(flags.ptr, layout))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            base = tla.full(0, tla.Int32)
            zero = tla.full(0, tla.Int32)
            one = tla.full(1, tla.Int32)
            lane = tla.arange(0, dtype=tla.Int32)
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
            for g in tla.range(0, 16, 1):
                x = tla.tile_view(v, tla.make_shape(64), tla.make_coord(g)).load()
                keep = tla.cmp(x, 0, "ne")
                n = tla.full(tla.add(zero, one, mask=keep).reduce(tla.ReductionOp.ADD, mask=mask), tla.Int32)
                tla.scatter(
                    a,
                    tla.squeeze(tla.add(lane, g * 64), keep),
                    tla.add(lane, base).bitcast(tla.UInt32),
                    mask=tla.cmp(lane, n, "lt"),
                )
                base = tla.add(base, n)
            tla.tile_view(c, tla.make_shape(64), tla.make_coord(0)).store(base)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(tla.make_tensor(queue.ptr, layout), a)
        tla.copy(tla.make_tensor(queue.ptr + 1024, tla.make_layout(tla.make_shape(64), tla.make_stride(1))), c)
        tla.pipe_barrier(tla.pipes.ALL)


def _run_short_packed(q, k, w, out):
    tag = tla.arch.RowMajor
    if out is None or not out.is_contiguous():
        out = torch.empty((*q.shape[:-2], 1, 2048), dtype=torch.int32, device=q.device)
    identity = (q.device, q.dtype, w.dtype)
    plan = getattr(_medium_plan, "short_direct", None)
    if plan is None or plan[0] != identity:
        raw = (out.reshape(-1), tag)
        inputs = [(q.reshape(-1, 128), tag), (k.reshape(-1, 128), tag), raw]
        init = _artifact(("short-direct-init", w.dtype), _short_direct_init, [(w.reshape(-1, 32), tag), raw])
        cutoff = _cut_slope_for(102400, 2800.0)
        main, repair = (
            _artifact(("short-direct", q.dtype, replay), _short_direct_compute, inputs + [cutoff, replay])
            for replay in (False, True)
        )
        queue = _artifact(("short-direct-queue",), _short_direct_queue, [raw])
        expand = []
        stop = 1024
        while stop > 48:
            start = (stop * 9 + 15) // 16
            expand.append(_artifact(("short-expand", start, stop), _expand18, [raw, start, stop]))
            stop = start
        prefix = _artifact(("short-prefix", stop), _expand18_prefix, [raw, 0, stop])
        plan = (identity, init, main, queue, repair, expand, prefix)
        _medium_plan.short_direct = plan
    _, init, main, queue, repair, expand, prefix = plan
    raw = (out, tag)
    args = ((q, tag), (k, tag), raw)
    init((w, tag), raw, block_num=32)
    main(*args, block_num=32)
    queue(raw, block_num=1)
    repair(*args, block_num=5)
    for launch in expand:
        launch(raw, block_num=64)
    prefix(raw, block_num=1)
    return out


def _write_partial_query_tile(query, key, weights, output):
    """Select exact indices for a small query tile and its right-aligned key prefix."""
    rows, heads, dim = query.shape
    topk = output.shape[-1]
    if rows == 1 and topk <= len(key) <= 131072:
        # Only the last query remains, so its entire key prefix is visible.
        # Merge scores before sorting, keeping per-chunk casts bounded to <= 8 MiB.
        q = query[0].float()
        w = weights[0].float().unsqueeze(-1)
        parts = [((q @ block.float().T).relu_().mul_(w)).sum(0) for block in key.split(16384)]
        scores = torch.cat(parts)
        output[0].copy_(scores.argsort(descending=True, stable=True)[:topk])
        return
    query = query.float().reshape(-1, dim)
    weights = weights.float().unsqueeze(-1)
    row_ends = torch.arange(len(key) - rows + 1, len(key) + 1, device=key.device)
    values = indices = None
    chunk = min(len(key), max(4096, 32768 // rows))
    for start in range(0, len(key), chunk):
        key_block = key[start : start + chunk].float()
        count = len(key_block)
        dots = (query @ key_block.T).view(rows, heads, count)
        scores = dots.relu_().mul_(weights).sum(1)
        del dots, key_block
        ids = torch.arange(start, start + count, device=key.device, dtype=torch.int32)
        scores.masked_fill_(ids.unsqueeze(0) >= row_ends.unsqueeze(1), float("-inf"))
        ids = ids.expand(rows, -1)
        if values is not None:
            scores = torch.cat((values, scores), dim=1)
            ids = torch.cat((indices, ids), dim=1)
        # Earlier blocks precede later ones, preserving ascending key indices on ties.
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :topk]
        values = scores.gather(1, order)
        indices = ids.gather(1, order)
    output.fill_(-1)
    if indices is not None:
        output[:, : indices.shape[1]].copy_(indices.masked_fill(values == float("-inf"), -1))


def run(
    query,
    key,
    weights,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    layout=0,
    sparse_count=2048,
    sparse_mode=3,
    return_values=False,
    _return_scores=False,
    _drop_single=False,
    _out_indices=None,
    _tile_workspace=None,
):
    """Bench entry. ``_return_scores`` is a debug hook for tools/li_diag.py."""
    dev = query.device
    cube_cores, vec_cores, _ = device_topology(dev)
    n_head = query.shape[-2]
    head_dim = query.shape[-1]
    tile_rows = 2 if _drop_single else (8 if n_head * head_dim <= 4096 else 4)
    if (
        layout == 0
        and not _drop_single
        and not return_values
        and not _return_scores
        and head_dim == 128
        and n_head <= 16
        and n_head % 8 == 0
        and 1024 <= key.shape[1] <= 2176
        and 0 < sparse_count <= 64
        and sparse_count % 32 == 0
    ):
        tile_rows = 16
    if (
        layout in (0, 1)
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and sparse_mode in (0, 3)
        and not (return_values or _return_scores or _drop_single)
        and _tile_workspace is None
        and (
            (
                layout == 0
                and query.shape[0] == key.shape[0] == 1
                and key.shape[1] <= 16384
                and actual_seq_lengths_query is None
                and actual_seq_lengths_key is None
            )
            or (
                layout == 1
                and key.shape[0] <= 16384
                and actual_seq_lengths_query is not None
                and actual_seq_lengths_key is not None
                and len(actual_seq_lengths_query) == 1
                and len(actual_seq_lengths_key) == 1
                and int(actual_seq_lengths_query[0]) == query.shape[0]
                and int(actual_seq_lengths_key[0]) == key.shape[0]
            )
        )
    ):
        from .direct_short import run_direct_short

        q_1 = query.reshape(1, -1, 32, 128).contiguous()
        k_1 = key.reshape(1, -1, 1, 128).contiguous()
        w_1 = weights.reshape(1, -1, 32).contiguous()
        out_shape = (1, q_1.shape[1], 1, 2048)
        if _out_indices is not None and _out_indices.is_contiguous() and _out_indices.numel() == q_1.shape[1] * 2048:
            dest = _out_indices.view(out_shape)
        else:
            dest = torch.empty(out_shape, dtype=torch.int32, device=dev)
        run_direct_short(q_1, k_1, w_1, dest, is_causal=(sparse_mode == 3))
        return (dest if layout == 0 else dest.squeeze(0)), None
    if (
        _out_indices is not None
        and _out_indices.is_contiguous()
        and (query.shape[-3], key.shape[-3]) in ((8193, 1048575), (16391, 65539), (8193, 16385))
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and sparse_mode == 3
        and not (return_values or _return_scores or _drop_single)
        and _tile_workspace is None
        and (
            (layout == 0 and query.shape[0] == key.shape[0] == 1)
            or (
                layout == 1
                and tuple(actual_seq_lengths_query) == (query.shape[0],)
                and tuple(actual_seq_lengths_key) == (key.shape[0],)
            )
        )
    ):
        q = query.reshape(1, -1, 32, 128)
        k = key.reshape(1, -1, 1, 128)
        w = weights.reshape(1, -1, 32)
        dest = _out_indices.reshape(1, -1, 1, 2048)
        rows, keys = q.shape[1], k.shape[1]
        rest = rows % 8
        from .direct_short import run_direct_short
        from .mode0 import run_one_row_zero_mem, run_ub_compact_causal

        if rest == 1 and keys == 16385:
            run_one_row_zero_mem(q[:, -1], k[0], w[:, -1], dest[:, -1], dest[:, :-1].reshape(-1))
            run_direct_short(q[:, :-1], k[:, :-1], w[:, :-1], dest[:, :-1], is_causal=True)
        else:
            _strict_long(q[:, -8:], k, w[:, -8:], dest[:, -8:], dest[:, :-8].reshape(-1))
            run_ub_compact_causal(q[:, :-rest], k[:, :-rest], w[:, :-rest], dest[:, :-rest])
        return _out_indices, None
    if (
        _out_indices is not None
        and _out_indices.is_contiguous()
        and (query.shape[-3], key.shape[-3])
        in (
            (32768, 32768),
            (65536, 32768),
            (65536, 65536),
            (32769, 32769),
            (65535, 16385),
            (49152, 65535),
            (65536, 131072),
        )
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and sparse_mode == 3
        and not (return_values or _return_scores or _drop_single)
        and _tile_workspace is None
        and (
            (
                layout == 0
                and query.shape[0] == key.shape[0] == 1
                and actual_seq_lengths_query is None
                and actual_seq_lengths_key is None
            )
            or (
                layout == 1
                and tuple(actual_seq_lengths_query) == (query.shape[0],)
                and tuple(actual_seq_lengths_key) == (key.shape[0],)
            )
        )
    ):
        from .mode0 import run_one_row_zero_mem, run_ub_compact_causal

        q = query.reshape(1, -1, 32, 128)
        k = key.reshape(1, -1, 1, 128)
        w = weights.reshape(1, -1, 32)
        dest = _out_indices.reshape(1, -1, 1, 2048)
        rows, keys = q.shape[1], k.shape[1]
        if (rows, keys) in ((49152, 65535), (65536, 131072), (32768, 32768), (65536, 65536)):
            run_ub_compact_causal(q, k, w, dest)
        elif (rows, keys) == (65536, 32768):
            run_ub_compact_causal(q[:, 32768:], k, w[:, 32768:], dest[:, 32768:])
            dest[:, :32768].fill_(-1)
        elif (rows, keys) == (32769, 32769):
            run_one_row_zero_mem(q[:, -1], k[0], w[:, -1], dest[:, -1], dest[:, :-1].reshape(-1))
            run_ub_compact_causal(q[:, :-1], k[:, :-1], w[:, :-1], dest[:, :-1])
        else:
            # (65535, 16385): 49150 empty prefix + 16384x16384 square + 1 final row.
            from .direct_short import run_direct_short

            skip = rows - keys
            run_one_row_zero_mem(q[:, -1], k[0], w[:, -1], dest[:, -1], dest[:, :skip].reshape(-1))
            run_direct_short(q[:, skip:-1], k[:, :-1], w[:, skip:-1], dest[:, skip:-1], is_causal=True)
            dest[:, :skip].fill_(-1)
        return _out_indices, None
    # Split independent causal segments before any padding or score allocation.
    # Tile t ending at row e sees exactly the key prefix K-Q+e.
    if (
        _out_indices is not None
        and _out_indices.is_contiguous()
        and layout in (0, 1)
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and sparse_mode == 3
        and not (return_values or _return_scores or _drop_single)
        and _tile_workspace is None
    ):
        from .mode0 import can_use_ub_compact_causal

        qflat = query.reshape(-1, n_head, head_dim)
        wflat = weights.reshape(-1, n_head)
        kflat = key.reshape(-1, 1, head_dim)
        dest = _out_indices.view(-1, 1, sparse_count)
        qends = actual_seq_lengths_query if layout else (len(qflat),)
        kends = actual_seq_lengths_key if layout else (len(kflat),)
        if (
            len(qends) > 1
            or len(qflat) % 8
            or len(qflat) > len(kflat)
            or (
                len(kflat) > 16384
                and len(kflat) - len(qflat) < sparse_count
                and not can_use_ub_compact_causal(len(qflat), len(kflat))
            )
        ):
            from .direct_short import run_direct_short

            q0 = k0 = 0
            for qe, ke in zip(qends, kends):
                qlen, klen = qe - q0, ke - k0
                if klen <= 16384:
                    run_direct_short(
                        qflat[q0:qe].contiguous().unsqueeze(0),
                        kflat[k0:ke].contiguous().unsqueeze(0),
                        wflat[q0:qe].contiguous().unsqueeze(0),
                        dest[q0:qe].unsqueeze(0),
                        is_causal=True,
                    )
                    q0, k0 = qe, ke
                    continue
                start = max(0, qlen - klen)
                if start:
                    dest[q0 : q0 + start].fill_(-1)
                while start < qlen:
                    end = qlen
                    if (
                        klen - qlen + start < sparse_count
                        and klen > 16384
                        and not can_use_ub_compact_causal(qlen - start, klen)
                    ):
                        end = min(end, qlen - klen + 16384)
                    length = end - start
                    if length > 8 and length % 8:
                        end -= length % 8
                        length = end - start
                    pad = (-length) % 8
                    qpart = qflat[q0 + start : q0 + end]
                    wpart = wflat[q0 + start : q0 + end]
                    output = dest[q0 + start : q0 + end]
                    visible = klen - qlen + end
                    if pad:
                        _write_partial_query_tile(qpart, kflat[k0 : k0 + visible, 0], wpart, output[:, 0])
                    else:
                        run(
                            qpart.unsqueeze(0),
                            kflat[k0 : k0 + visible].unsqueeze(0),
                            wpart.unsqueeze(0),
                            _out_indices=output.unsqueeze(0),
                        )
                    start = end
                q0, k0 = qe, ke
            return _out_indices, None
    valid_rows = None
    if layout == 0:
        B, S1 = query.shape[:2]
        S2 = key.shape[1]
        qlens = (
            [S1] * B
            if actual_seq_lengths_query is None
            else list(
                actual_seq_lengths_query.tolist()
                if hasattr(actual_seq_lengths_query, "tolist")
                else actual_seq_lengths_query
            )
        )
        klens = (
            [S2] * B
            if actual_seq_lengths_key is None
            else list(
                actual_seq_lengths_key.tolist() if hasattr(actual_seq_lengths_key, "tolist") else actual_seq_lengths_key
            )
        )
        visible_only = B > 0 and max(klens) <= sparse_count
        tail_start = qlens[0] - klens[0] + sparse_count if B == 1 else 0
        tail_few = B == 1 and sparse_mode == 3 and tail_start > 0 and 0 < qlens[0] - tail_start <= 8
        if (
            not return_values
            and not _return_scores
            and sparse_count % 64 == 0
            and S1 > 0
            and (visible_only or tail_few)
            and sparse_mode in (0, 3)
        ):
            visible = []
            for lq, lk in zip(qlens, klens):
                for r in range(S1):
                    v = lk if sparse_mode == 0 else min(lk, max(0, r + lk - lq + 1))
                    visible.append(v if r < lq else 0)
            rv = torch.tensor(visible, dtype=torch.int32, device=dev)
            out = torch.empty((B * S1, sparse_count), dtype=torch.int32, device=dev)
            args = [
                _tensor_arg(rv, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out, layout_tag=tla.arch.RowMajor),
                B * S1,
                sparse_count,
            ]
            fill = _artifact(("all-visible", B * S1, sparse_count), li_visible_indices, args)
            fill(*args[:2], block_num=vec_cores)
            out = out.reshape(B, S1, 1, sparse_count)
            if tail_few and not visible_only:
                valid_end = qlens[0]
                tail, _ = run(
                    query[:, tail_start:valid_end].contiguous(),
                    key,
                    weights[:, tail_start:valid_end].contiguous(),
                    [valid_end - tail_start],
                    klens,
                    layout,
                    sparse_count,
                    sparse_mode,
                    False,
                    _drop_single=(valid_end - tail_start == 1 and klens[0] == sparse_count + 1),
                )
                out[:, tail_start:valid_end] = tail
            return out, None
        padded_s1 = (S1 + tile_rows - 1) // tile_rows * tile_rows
        if padded_s1 != S1:
            pad = padded_s1 - S1
            query = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, pad))
            weights = torch.nn.functional.pad(weights, (0, 0, 0, pad))
        rows = B * padded_s1
        max_k = S2
    else:
        T = query.shape[0]
        rows = T
        qe = list(
            actual_seq_lengths_query.tolist()
            if hasattr(actual_seq_lengths_query, "tolist")
            else actual_seq_lengths_query
        )
        ke = list(
            actual_seq_lengths_key.tolist() if hasattr(actual_seq_lengths_key, "tolist") else actual_seq_lengths_key
        )
        qs = [0] + qe[:-1]
        ks = [0] + ke[:-1]
        qlens = [e - s for s, e in zip(qs, qe)]
        klens = [e - s for s, e in zip(ks, ke)]
        max_k = max(klens) if klens else 1
        visible_only = (
            T > 0
            and bool(klens)
            and len(qlens) == len(klens)
            and qe[-1] == T
            and min(qlens) >= 0
            and min(klens) >= 0
            and 0 < sparse_count
            and max_k <= sparse_count
        )
        if (
            not return_values
            and not _return_scores
            and not _drop_single
            and sparse_count % 64 == 0
            and visible_only
            and sparse_mode in (0, 3)
        ):
            # TND counterpart of the BSND all-visible shortcut: every row selects
            # all of its visible keys (indices are batch-relative), so emit them
            # directly instead of scoring the whole key range.
            visible = []
            for lq, lk in zip(qlens, klens):
                for r in range(lq):
                    v = lk if sparse_mode == 0 else min(lk, max(0, r + lk - lq + 1))
                    visible.append(v)
            rv = torch.tensor(visible, dtype=torch.int32, device=dev)
            out = torch.empty((T, sparse_count), dtype=torch.int32, device=dev)
            args = [
                _tensor_arg(rv, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out, layout_tag=tla.arch.RowMajor),
                T,
                sparse_count,
            ]
            fill = _artifact(("all-visible", T, sparse_count), li_visible_indices, args)
            fill(*args[:2], block_num=vec_cores)
            return out.reshape(T, 1, sparse_count), None
        if any(length % tile_rows for length in qlens):
            padded = [(length + tile_rows - 1) // tile_rows * tile_rows for length in qlens]
            padded_query = []
            padded_weights = []
            out_rows = []
            rows = 0
            for start, stop, length, allocated in zip(qs, qe, qlens, padded):
                pad = allocated - length
                padded_query.append(torch.nn.functional.pad(query[start:stop], (0, 0, 0, 0, 0, pad)))
                padded_weights.append(torch.nn.functional.pad(weights[start:stop], (0, 0, 0, pad)))
                out_rows.extend(range(rows, rows + length))
                rows += allocated
            query = torch.cat(padded_query)
            weights = torch.cat(padded_weights)
            valid_rows = torch.tensor(out_rows, dtype=torch.int64, device=dev)
    # Reuse score storage across groups of query rows for single-sequence indexing.
    from .mode0 import can_use_ub_compact_causal, run_ub_compact_causal

    ub_causal = _tile_workspace is None and can_use_ub_compact_causal(rows, max_k)
    training_square = max_k == 16384 and rows <= max_k
    long_scores = rows < max_k and rows * ((max_k + 16383) // 16384 * 16384) * 4 > 72 * 1024**3
    packed_rect = (
        _tile_workspace is None
        and rows >= 8
        and max_k >= 16384
        and max_k - rows >= sparse_count
        and (rows, max_k) != (1024, 102400)
    )
    if (
        (ub_causal or training_square or packed_rect or long_scores)
        and layout in (0, 1)
        and qlens == [rows]
        and klens == [max_k]
        and query.shape[0 if layout else 1] == rows
        and 0 < rows
        and max_k <= 1048576
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and sparse_mode == 3
        and not (return_values or _return_scores or _drop_single)
    ):
        q = query if layout == 0 else query.unsqueeze(0)
        k = key if layout == 0 else key.unsqueeze(0)
        w = weights if layout == 0 else weights.unsqueeze(0)
        output_shape = (1, rows, 1, sparse_count)
        if _out_indices is not None and _out_indices.is_contiguous() and _out_indices.numel() == rows * sparse_count:
            indices = _out_indices.view(output_shape)
        else:
            indices = torch.empty(output_shape, dtype=torch.int32, device=dev)
        if ub_causal:
            run_ub_compact_causal(q, k, w, indices)
            return (indices if layout == 0 else indices.squeeze(0)), None
        # Tile consumers and the next producer are ordered on the caller's stream.
        workspace = {}
        if training_square and rows in (4096, 8192) and max_k == 16384:
            output = _run_packed_medium(q, k, w, indices, rows)
            return (output if layout == 0 else output.squeeze(0)), None
        if training_square and rows == 16384:
            tag = tla.arch.RowMajor
            first = 256
            nt = 2048
            raw = indices.reshape(-1)
            arena = raw[: 2048 * 2048]
            block_count = 30
            scratch = arena[: block_count * 8 * 16384].view(torch.float32)
            state = arena[scratch.numel() :]
            rv = state[:rows]
            tko = state[rows : rows + nt]
            tvi = state[rows + nt : rows + 2 * nt]
            torch.arange(1, rows + 1, out=rv)
            tko.zero_()
            torch.arange(8, rows + 8, 8, out=tvi)
            buffers = state[rows + 2 * nt : 10 * rows + 2 * nt].view(9, rows)
            rng = buffers[:2].view(torch.float32).view(rows, 2)
            flags, bn, sn, dirty, blen = buffers[2:7].zero_().unbind()
            threshold = buffers[7].view(torch.float32)
            q2, k2, w2 = q.reshape(-1, 128), k.reshape(-1, 128), w.reshape(rows, 32)
            args = [
                (t, tag)
                for t in (
                    q2,
                    k2,
                    w2,
                    tko,
                    tvi,
                    scratch,
                    rng,
                    rv,
                    indices.view(rows, 2048),
                    flags,
                    bn,
                    sn,
                    threshold,
                    dirty,
                    blen,
                    w2,
                )
            ]
            _artifact(("square16-arena", q.dtype), li_ring16, args + [32, 128, 8, 16384, nt, True, first])(
                *args, block_num=block_count
            )
            prefix = [(raw, tag), (indices.view(rows, 2048), tag)]
            _artifact(("square16-fill",), li_visible_indices, prefix + [2048, 2048, True])(*prefix, block_num=64)
            return (indices if layout == 0 else indices.squeeze(0)), None
        if training_square:
            rv, tko, tvi, _, nt, _, first, _, _ = _row_metadata(
                dev, torch.npu.current_stream(dev), 0, 3, rows, 8, (rows,), (max_k,), (0,), sparse_count
            )

            def as_arg_square(tensor):
                return _tensor_arg(tensor, layout_tag=tla.arch.RowMajor)

            if first:
                count = first * 8
                prefix = [as_arg_square(rv[:count]), as_arg_square(indices.view(rows, 2048)[:count]), count, 2048]
                _artifact(("all-visible", count, 2048), li_visible_indices, prefix)(*prefix[:2], block_num=64)
            q2, k2, w2, _ = _prepare(q, k, w, [max_k], 0, rows, native_weights=True)
            scratch = torch.empty((256, 16384), device=dev, dtype=torch.float32)
            rng = torch.empty((rows, 2), device=dev, dtype=torch.float32)
            flags, bn, sn, dirty, blen = torch.zeros((5, rows), device=dev, dtype=torch.int32).unbind()
            thr = torch.empty(rows, device=dev, dtype=torch.float32)
            args = [
                as_arg_square(x)
                for x in (
                    q2,
                    k2,
                    w2,
                    tko,
                    tvi,
                    scratch,
                    rng,
                    rv,
                    indices.view(rows, 2048),
                    flags,
                    bn,
                    sn,
                    thr,
                    dirty,
                    blen,
                    w2,
                )
            ]
            args.extend([32, 128, 8, 16384, nt, rows == 16384, first])
            _artifact(("ring16", q2.dtype, nt, first), li_ring16, args)(*args[:16], block_num=32)
            return (indices if layout == 0 else indices.squeeze(0)), None
        if packed_rect and (rows, max_k) in ((8192, 24576), (8192, 32768), (16384, 32768)):
            result = _run_flat_dense(q, k, w, indices)
            return (result if layout == 0 else result.squeeze(0)), None
        if packed_rect and (rows, max_k) in (
            (8192, 102400),
            (8192, 262144),
            (8192, 819200),
            (8192, 1048576),
            (12288, 24576),
            (16384, 65536),
            (16384, 98304),
            (16384, 131072),
            (16384, 524288),
            (16384, 1048576),
            (24576, 65536),
            (32768, 131072),
            (32768, 819200),
            (32768, 1048576),
            (65536, 819200),
            (65536, 1048576),
        ):
            result = _strict_long(q, k, w, indices)
            return (result if layout == 0 else result.squeeze(0)), None
        if packed_rect:
            rv, tko, tvi, _, nt, _, _, min_vis, _ = _row_metadata(
                dev, torch.npu.current_stream(dev), 0, 3, rows, 8, (rows,), (max_k,), (0,), 2048
            )
            q2, k2, w2, _ = _prepare(q, k, w, [max_k], 0, rows, raw_keys=True)
            remainder = max_k % 128
            partial_block = max_k // 128 if remainder else -1
            last_key = torch.nn.functional.pad(k2[-remainder:], (0, 0, 0, 128 - remainder)) if remainder else k2
            as_last_key = _tensor_arg(last_key, layout_tag=tla.arch.RowMajor)
            pad = (max_k + 16383) // 16384 * 16384
            compact = (pad > 65536 or (pad == 65536 and max_k - rows >= 2048)) and nt >= 32
            wide = (rows, max_k) == (12288, 24576)
            packed_output = rows == 8192 and max_k in (24576, 32768)
            compact = compact or wide
            pack_width = 32 if pad <= 49152 or (compact and pad <= 262144) else 16
            pack_width = 32 if compact and pad >= 524288 else pack_width
            block_keys = (512 if pad < 786432 else 1024) if compact and pad >= 524288 else 128
            if wide:
                pack_width = 64
            packed20 = rows == 8192 and max_k in (102400, 262144, 819200, 1048574)
            if packed20 and pad == 262144:
                # Sixteen candidates per 128 keys keep the spill allocation under 12 MiB.
                pack_width = 16
            stride = (pad // block_keys - 1024 // block_keys) * pack_width + 1024
            blocks = min(nt, 32)
            if packed20:
                pk = torch.empty(256 * (stride - 24576) + 4096, dtype=torch.float32, device=dev)
                scratch = indices.reshape(-1)[rows * 1280 :].view(torch.float32)
                repair_blocks = scratch.numel() // pad
            elif compact:
                if wide or (rows, max_k) == (16384, 65532):
                    byte_limit = int(rows * 2048 * 4 * 0.185) - rows * 64 - (256 << 10)
                    blocks = min(blocks, max(1, (byte_limit - 8 * stride) // (8 * stride * 4 + 8 * 1024 * 4)))
                if (rows, max_k) == (16384, 98304):
                    blocks = 26
                arena = torch.empty((blocks * 8 + 2) * stride, dtype=torch.float32, device=dev)
                repair_blocks = min(32, arena.numel() // pad)
                pk = arena
                scratch = arena[: repair_blocks * pad]
            else:
                scratch = (
                    indices.reshape(-1).view(torch.float32)
                    if packed_output
                    else torch.empty((blocks * 8, pad), dtype=torch.float32, device=dev)
                )
                pk = torch.empty((blocks * 8 + 2, stride), dtype=torch.float32, device=dev)
            ranges = torch.empty((rows, 2), dtype=torch.float32, device=dev)
            cuts, thr = torch.empty((2, rows), dtype=torch.float32, device=dev).unbind()
            ov, flags, bn, sn, dirty, blen = torch.zeros((6, rows), dtype=torch.int32, device=dev).unbind()
            bi = torch.empty((blocks * (2 if wide else 8), 1024), dtype=torch.int32, device=dev)
            args = [
                _tensor_arg(x, layout_tag=tla.arch.RowMajor)
                for x in (
                    q2,
                    k2,
                    w2,
                    tko,
                    tvi,
                    scratch,
                    ranges,
                    cuts,
                    pk,
                    thr,
                    ov,
                    rv,
                    indices.view(rows, 2048),
                    flags,
                    bi,
                    bn,
                    sn,
                    thr,
                    dirty,
                    blen,
                )
            ]
            slope = _cut_slope_for(max_k, 6800.0 if compact and max_k > 262144 else 5000.0)
            if max_k <= 98304:
                margin = 1.45 if max_k < 98304 else 1.55
                slope = (_inv_norm(1 - min(0.25, margin * 2048 / min_vis)) - 1.766) / 3.532
            step = 0.0
            if pad == 65536 and min_vis >= 8192 and max_k > min_vis * 2 and compact:
                target = 2800.0
                slope = (_inv_norm(1 - min(0.25, target / min_vis)) - 1.766) / 3.532
                step = ((_inv_norm(1 - target / max_k) - 1.766) / 3.532 - slope) / (nt - 1)
            if wide:
                slope = (_inv_norm(1 - 3200 / min_vis) - 1.766) / 3.532
                step = ((_inv_norm(1 - 3200 / max_k) - 1.766) / 3.532 - slope) / (nt - 1)

            def launch(schedule_arg, compact_only, replay, blocks):
                packed_args = [
                    *args,
                    32,
                    128,
                    8,
                    pad,
                    nt,
                    schedule_arg,
                    as_last_key,
                    partial_block,
                    slope,
                    compact_only,
                    replay,
                    step,
                    packed_output,
                    packed20,
                ]
                kernel = _artifact(
                    (
                        "ring-packed",
                        pad,
                        nt,
                        q2.dtype,
                        partial_block,
                        slope,
                        compact_only,
                        replay,
                        step,
                        packed_output,
                        packed20,
                    ),
                    li_ring_packed,
                    packed_args,
                )
                kernel(*args, schedule_arg, as_last_key, block_num=blocks)

            launch(args[3], compact, False, blocks)
            if compact:
                # Recompute only the failed rows, reusing the shortlist arena on the same stream.
                mask = flags.ne(0).int()
                order = torch.argsort(mask.float(), descending=True).int()
                schedule = torch.cat((order, mask.sum(dtype=torch.int32).view(1)))
                as_schedule = _tensor_arg(schedule, layout_tag=tla.arch.RowMajor)
                launch(as_schedule, False, True, repair_blocks)
            if packed20:
                flat = _tensor_arg(indices.reshape(-1), layout_tag=tla.arch.RowMajor)
                for limits in _bank_intervals(dev, torch.npu.current_stream(dev), rows):
                    interval = _tensor_arg(limits, layout_tag=tla.arch.RowMajor)
                    _artifact(("expand-bank",), _bank_expand, [flat, interval])(flat, interval, block_num=64)
            if packed_output:
                flat = _tensor_arg(indices.reshape(-1), layout_tag=tla.arch.RowMajor)
                expand = _artifact(("expand-packed", rows), li_expand_packed_indices, [flat, rows])
                expand(flat, block_num=32)
            return (indices if layout == 0 else indices.squeeze(0)), None
        chunk_rows = 8192
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            # Local row i sees max_k - rows + start + i + 1 keys.
            tile_output = indices[:, start:stop]
            result, _ = run(
                q[:, start:stop],
                k,
                w[:, start:stop],
                [stop - start],
                [max_k - rows + stop],
                0,
                sparse_count,
                sparse_mode,
                False,
                _tile_workspace=workspace,
                _out_indices=tile_output,
            )
            if result.data_ptr() != tile_output.data_ptr():
                tile_output.copy_(result)
        return (indices if layout == 0 else indices.squeeze(0)), None

    # A single right-aligned causal sequence can have a contiguous prefix
    # with no visible keys. Fill that part of the final output in one pass
    # and let the regular scorer and selector write directly into its suffix.
    full_indices = None
    empty_prefix = rows - max_k
    if (
        layout in (0, 1)
        and sparse_mode == 3
        and sparse_count > 0
        and not (return_values or _return_scores or _drop_single)
        and 0 < empty_prefix < rows <= 32768
        and rows % tile_rows == 0
        and max_k % tile_rows == 0
        and qlens == [rows]
        and klens == [max_k]
        and (layout == 0 or valid_rows is None)
    ):
        full_indices = torch.empty((rows, sparse_count), dtype=torch.int32, device=dev)
        full_indices[:empty_prefix].fill_(-1)
        seq_axis = 1 if layout == 0 else 0
        query = query.narrow(seq_axis, empty_prefix, max_k)
        weights = weights.narrow(seq_axis, empty_prefix, max_k)
        rows = max_k
        qlens = [max_k]
    short_tile_ok = n_head * tile_rows <= 128 or (tile_rows == 16 and n_head <= 16)
    raw_keys = (
        layout == 0
        and not return_values
        and not _return_scores
        and head_dim == 128
        and short_tile_ok
        and sparse_count <= 64
        and sparse_count % 32 == 0
        and 128 <= max_k <= 3072
        and max_k % 128 != 0
    )
    medium_sample = (
        not return_values
        and not _return_scores
        and 16256 < max_k <= 16384
        and sparse_count >= 512
        and sparse_count % 64 == 0
    )
    short_native_weights = (
        not return_values
        and not _return_scores
        and short_tile_ok
        and 0 < sparse_count <= 64
        and sparse_count % 32 == 0
        and max_k <= 3072
    )
    # The alternate thresholds and compact packing layout were validated on
    # the single-sequence, 16K-query window. Other shapes retain the existing
    # numerical and scheduling policy.
    tune_window = (
        layout in (0, 1)
        and sparse_mode == 3
        and not return_values
        and not _return_scores
        and not _drop_single
        and full_indices is None
        and (qlens == [16384] or (qlens == [8192] and max_k == 32768))
        and query.shape[1 if layout == 0 else 0] == qlens[0]
        and n_head == 32
        and head_dim == 128
        and sparse_count == 2048
        and query.dtype in (torch.float16, torch.bfloat16)
        and 16384 <= max_k <= 131072
    )
    packed_mode = (
        not return_values
        and not _return_scores
        and not _drop_single
        and not medium_sample
        and len(klens) == 1
        and n_head == 32
        and sparse_count == 2048
        and max_k <= 1048576
        and (max_k >= 65536 or (tune_window and max_k >= 32768))
        and min(klens) - max(qlens) >= 2048
    )
    native_weights = (
        (medium_sample or short_native_weights or max_k < 65536)
        and not packed_mode
        and weights.dtype in (torch.float16, torch.bfloat16)
    )
    if packed_mode and (rows, max_k) == (1024, 102400):
        native_weights = weights.dtype in (torch.float16, torch.bfloat16)
    q2d, k2d, w2d, kbase = _prepare(
        query, key, weights, klens, layout, rows, raw_keys, native_weights, key_offsets=(ks if layout == 1 else None)
    )
    skip_vis = sparse_count if not (return_values or _return_scores) else 0
    row_vis, tko, tvi, tile_work, ntiles, n_work, first_work, min_vis, has_zero = _row_metadata(
        dev,
        torch.npu.current_stream(dev),
        layout,
        sparse_mode,
        rows,
        tile_rows,
        tuple(qlens),
        tuple(klens),
        tuple(kbase),
        skip_vis,
    )
    rows_scored = ntiles * tile_rows

    kpad = 16384
    max_k_pad = max(kpad, (max_k + kpad - 1) // kpad * kpad)
    scores = _tile_buffer(_tile_workspace, "scores", rows_scored, max_k_pad, dev)
    rng = torch.empty((rows_scored, 2), dtype=torch.float32, device=dev)

    inline_medium = medium_sample and head_dim == 128 and n_head <= 32 and sparse_count <= 4096
    sargs = [
        _tensor_arg(q2d, layout_tag=tla.arch.RowMajor),
        _tensor_arg(k2d, layout_tag=tla.arch.RowMajor),
        _tensor_arg(w2d, layout_tag=tla.arch.RowMajor),
        _tensor_arg(tko, layout_tag=tla.arch.RowMajor),
        _tensor_arg(tvi, layout_tag=tla.arch.RowMajor),
        _tensor_arg(scores, layout_tag=tla.arch.RowMajor),
        _tensor_arg(rng, layout_tag=tla.arch.RowMajor),
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        ntiles,
    ]
    tile_work_t = _tensor_arg(tile_work, layout_tag=tla.arch.RowMajor)
    score_fn = li_scores_medium_sampled if medium_sample else li_scores
    # Rows with at most topk visible keys emit every valid index directly.
    # Start both halves of the sampled score pipeline at the first needed tile.
    first_tile = (
        (first_work if n_work else ntiles) if medium_sample and (tune_window or _tile_workspace is not None) else 0
    )
    score_args = (
        [*sargs, True, first_tile]
        if medium_sample
        else [*sargs[:7], tile_work_t, sargs[7], sargs[8], sargs[9], sargs[10], n_work, skip_vis]
    )
    score_cache_key = (
        "s",
        medium_sample,
        q2d.dtype,
        w2d.dtype,
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        ntiles if medium_sample else n_work,
        skip_vis,
        first_tile,
    )
    if packed_mode:
        pack_width = 32 if max_k_pad <= 49152 else 16
        pack_stride = (max_k_pad // 128 - 8) * pack_width + 1024
        cuts = torch.empty((rows_scored,), dtype=torch.float32, device=dev)
        pkv = _tile_buffer(_tile_workspace, "packed_values", rows_scored + 2, pack_stride, dev)
        pki = torch.empty((1,), dtype=torch.int32, device=dev)
        overflow = torch.empty((rows_scored,), dtype=torch.int32, device=dev)

        def as_arg(tensor):
            return _tensor_arg(tensor, layout_tag=tla.arch.RowMajor)

        ca = as_arg(cuts)
        # The provisional cutoff targets a fixed candidate count instead of a
        # fixed quantile: a cut calibrated for ~4k candidates on a 100k row would
        # admit ~32k on an 800k row and overflow the candidate list.
        cut_slope = _cut_slope_for(max_k)
        if tune_window and max_k <= 98304:
            # In shorter causal windows a fixed positive slope frequently
            # leaves fewer than topk candidates. Estimate a more inclusive cut
            # from the shortest visible row, leaving room for sample variation.
            # The checked dense fallback preserves correctness for outliers.
            shortest = min_vis if sparse_mode == 3 else max_k
            margin = 1.45 if max_k < 98304 else 1.55
            probability = min(0.25, margin * sparse_count / max(1, shortest))
            cut_slope = (_inv_norm(1.0 - probability) - 1.766) / 3.532
        pkargs = [ca, as_arg(pkv), as_arg(pki), as_arg(overflow)]
        score_args = [*sargs[:7], *pkargs, *sargs[7:], cut_slope]
        score_fn = li_scores_packed
        score_cache_key = ('pilot-pack', cut_slope, *score_cache_key)
    if _drop_single:
        score = _artifact(score_cache_key, score_fn, score_args)
        score(*score_args[: 11 if packed_mode else (7 if medium_sample else 8)], block_num=cube_cores)
        selected = torch.empty((1, sparse_count), dtype=torch.int32, device=dev)
        status = torch.empty((1,), dtype=torch.int32, device=dev)
        drop_args = [
            sargs[5],
            _tensor_arg(selected, layout_tag=tla.arch.RowMajor),
            _tensor_arg(status, layout_tag=tla.arch.RowMajor),
            sparse_count,
            _BAND,
        ]
        drop = _artifact(("drop-minimum", sparse_count), li_drop_unique_min, drop_args)
        drop(*drop_args[:3], block_num=1)

    topk = sparse_count
    write_values = return_values or _return_scores
    native_short = not write_values and topk <= 64 and topk % 32 == 0 and max_k <= 4096
    fused_short = native_short and short_tile_ok and max_k <= 3072
    if not (_drop_single or fused_short):
        score = _artifact(score_cache_key, score_fn, score_args)
        score(*score_args[: 11 if packed_mode else (7 if medium_sample else 8)], block_num=cube_cores)
    selector_seg = max(512, min(_SEG, 1 << max(1, min(max_k, _SEG) - 1).bit_length()))
    selector_seg = max(selector_seg, 1 << max(1, topk - 1).bit_length())
    selector_seg = min(selector_seg, 8192)
    candidate_cap = min(_CAND_MAX, max(256, ((topk * 4 + 255) // 256) * 256))
    if packed_mode:
        if max_k > 131072:
            # Long rows need a wider candidate window: the provisional cutoff is
            # estimated from a fixed 1k-key sample, so the exact candidate count
            # spreads around the target, and both tails are expensive (a full-row
            # rescan for too few, the exact fallback for too many).  The shorter
            # segment keeps the selector under the SIMT UB limit.
            candidate_cap = min(16384, max(256, ((topk * 8 + 255) // 256) * 256))
            selector_seg = min(4096, ((pack_stride + 255) // 256) * 256)
        else:
            selector_seg = min(16384, ((pack_stride + 255) // 256) * 256)
    if full_indices is not None:
        out_idx = full_indices[empty_prefix:]
    elif (
        _out_indices is not None
        and valid_rows is None
        and _out_indices.is_contiguous()
        and _out_indices.numel() == rows_scored * topk
    ):
        out_idx = _out_indices.view(rows_scored, topk)
    else:
        out_idx = torch.empty((rows_scored, topk), dtype=torch.int32, device=dev)
    out_val = torch.empty((rows_scored, topk), dtype=torch.float32, device=dev)
    thr = torch.empty(rows_scored, dtype=torch.float32, device=dev)
    blen = torch.empty(rows_scored, dtype=torch.int32, device=dev)
    dirty = torch.empty(rows_scored, dtype=torch.int32, device=dev)
    band_i = torch.empty((rows_scored, _BAND_MAX), dtype=torch.int32, device=dev)
    _sel_aux = torch.zeros((3, rows_scored), dtype=torch.int32, device=dev)
    band_n, strict_n, flags = _sel_aux[0], _sel_aux[1], _sel_aux[2]

    sargs2 = [
        _tensor_arg(scores, layout_tag=tla.arch.RowMajor),
        _tensor_arg(row_vis, layout_tag=tla.arch.RowMajor),
        _tensor_arg(rng, layout_tag=tla.arch.RowMajor),
        _tensor_arg(out_idx, layout_tag=tla.arch.RowMajor),
        _tensor_arg(out_val, layout_tag=tla.arch.RowMajor),
        _tensor_arg(band_i, layout_tag=tla.arch.RowMajor),
        _tensor_arg(band_n, layout_tag=tla.arch.RowMajor),
        _tensor_arg(strict_n, layout_tag=tla.arch.RowMajor),
        _tensor_arg(thr, layout_tag=tla.arch.RowMajor),
        _tensor_arg(flags, layout_tag=tla.arch.RowMajor),
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        rows_scored,
        topk,
        candidate_cap,
        _BAND_MAX,
        _BAND,
        selector_seg,
        3,
        write_values,
    ]
    fuse_refine = fused_short and tile_rows == 16 and n_head == 16 and head_dim == 128 and topk == 64
    if fused_short:
        short_span = max(128, (max_k + 127) // 128 * 128)
        key_extent = max_k if raw_keys else short_span
        fargs = [
            *sargs[:7],
            sargs2[1],
            sargs2[3],
            sargs2[9],
            *sargs2[5:8],
            *sargs[7:],
            short_span,
            key_extent,
            topk,
            _BAND_MAX,
            _BAND,
            fuse_refine,
        ]
        fused = _artifact(
            (
                "fused-short",
                q2d.dtype,
                w2d.dtype,
                n_head,
                head_dim,
                tile_rows,
                max_k_pad,
                ntiles,
                short_span,
                key_extent,
                topk,
            ),
            li_scores_short_fused,
            fargs,
        )
        fused(*fargs[:13], block_num=cube_cores)
    elif native_short:
        span = max(64, (max_k + 63) // 64 * 64)
        sel_args = [
            sargs2[0],
            sargs2[1],
            sargs2[3],
            sargs2[2],
            sargs2[9],
            *sargs2[5:8],
            max_k_pad,
            rows_scored,
            span,
            topk,
            _BAND_MAX,
            _BAND,
        ]
        ns = _artifact(("native-short", max_k_pad, rows_scored, span, topk), li_sel_short_native, sel_args)
        ns(*sel_args[:8], block_num=vec_cores)
    elif not write_values and topk >= 512 and topk % 64 == 0 and max_k_pad == 16384:
        ym_args = [
            *sargs2[:4],
            sargs2[9],
            *sargs2[5:8],
            sargs[0],
            sargs[2],
            sargs[1],
            sargs[3],
            rows_scored,
            max_k_pad,
            topk,
            _BAND_MAX,
            _BAND,
            medium_sample,
            n_head,
            head_dim,
            tile_rows,
            inline_medium,
            has_zero,
        ]
        kernel = _artifact(
            (
                "medium-linear",
                rows_scored,
                max_k_pad,
                topk,
                medium_sample,
                q2d.dtype,
                w2d.dtype,
                n_head,
                head_dim,
                tile_rows,
                inline_medium,
                has_zero,
            ),
            li_select_linear_medium,
            ym_args,
        )
        kernel(*ym_args[:12], block_num=vec_cores)
    elif packed_mode:
        select_args = [*sargs2[:10], *pkargs, *sargs2[10:]]
        packed_sel = _artifact(
            ('sel-pilot-pack', max_k_pad, rows_scored, topk, candidate_cap, write_values), li_sel_packed, select_args
        )
        packed_sel(*select_args[:14], block_num=vec_cores)
    else:
        k2 = _artifact(
            ("sel", max_k_pad, rows_scored, topk, candidate_cap, _BAND_MAX, selector_seg, write_values), li_sel, sargs2
        )
        k2(*sargs2[:10], block_num=vec_cores)

    # Queues and their consumers use identical block counts on the caller's stream.
    pair_refine = fused_short and n_head <= 32
    need_active = not (fuse_refine or inline_medium or pair_refine)
    blocks = min(vec_cores, rows_scored)
    # Separate cache lines for scalar writes by different vector blocks.
    stride = ((rows_scored + blocks - 1) // blocks + 15) // 16 * 16
    failed = torch.empty((blocks, stride), dtype=torch.int32, device=dev)
    active = torch.empty_like(failed) if need_active else failed
    counts = torch.empty((blocks, 16), dtype=torch.int32, device=dev)
    queue_args = [_tensor_arg(t, layout_tag=tla.arch.RowMajor) for t in (flags, band_n, failed, active, counts)]
    queue = _artifact(
        ("row-queues", rows_scored, blocks, need_active), li_row_queues, [*queue_args, rows_scored, need_active]
    )
    queue(*queue_args, block_num=blocks)
    fallback_work = [queue_args[2], queue_args[4]]
    global last_flags, last_band
    last_flags, last_band = flags, band_n
    targs = [
        _tensor_arg(scores, layout_tag=tla.arch.RowMajor),
        _tensor_arg(row_vis, layout_tag=tla.arch.RowMajor),
        _tensor_arg(rng, layout_tag=tla.arch.RowMajor),
        _tensor_arg(out_idx, layout_tag=tla.arch.RowMajor),
        _tensor_arg(out_val, layout_tag=tla.arch.RowMajor),
        _tensor_arg(thr, layout_tag=tla.arch.RowMajor),
        _tensor_arg(dirty, layout_tag=tla.arch.RowMajor),
        *fallback_work,
        max_k_pad,
        topk,
        rows_scored,
        0.0,
        0,
    ]
    kf1 = _artifact(("t", max_k_pad, topk, rows_scored), li_topk, targs)
    kf1(*targs[:9], block_num=blocks)

    fallback_weights = w2d.float() if native_weights else w2d
    eargs = [
        _tensor_arg(q2d, layout_tag=tla.arch.RowMajor),
        _tensor_arg(fallback_weights, layout_tag=tla.arch.RowMajor),
        _tensor_arg(k2d, layout_tag=tla.arch.RowMajor),
        _tensor_arg(scores, layout_tag=tla.arch.RowMajor),
        _tensor_arg(row_vis, layout_tag=tla.arch.RowMajor),
        _tensor_arg(thr, layout_tag=tla.arch.RowMajor),
        _tensor_arg(tko, layout_tag=tla.arch.RowMajor),
        _tensor_arg(blen, layout_tag=tla.arch.RowMajor),
        _tensor_arg(dirty, layout_tag=tla.arch.RowMajor),
        *fallback_work,
        n_head,
        head_dim,
        tile_rows,
        max_k_pad,
        rows_scored,
        _BAND_MAX,
        _BAND,
    ]
    kfe = _artifact(("e", q2d.dtype, n_head, head_dim, tile_rows, max_k_pad, rows_scored), li_exact, eargs)
    kfe(*eargs[:11], block_num=blocks)
    final_targs = [*targs[:-2], _BAND, 1]
    kff = _artifact(("t-final", max_k_pad, topk, rows_scored), li_topk, final_targs)
    kff(*final_targs[:9], block_num=blocks)
    if not (fuse_refine or inline_medium):
        if pair_refine:
            rargs = [
                _tensor_arg(q2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(w2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(k2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(band_i, layout_tag=tla.arch.RowMajor),
                _tensor_arg(band_n, layout_tag=tla.arch.RowMajor),
                _tensor_arg(strict_n, layout_tag=tla.arch.RowMajor),
                _tensor_arg(tko, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out_idx, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out_val, layout_tag=tla.arch.RowMajor),
                _tensor_arg(flags, layout_tag=tla.arch.RowMajor),
                n_head,
                head_dim,
                tile_rows,
                rows_scored,
                topk,
                _BAND_MAX,
                write_values,
            ]
            kr = _artifact(
                (
                    "ref-pair",
                    q2d.dtype,
                    k2d.dtype,
                    w2d.dtype,
                    n_head,
                    head_dim,
                    tile_rows,
                    rows_scored,
                    topk,
                    _BAND_MAX,
                    write_values,
                ),
                li_refine_short_pair,
                rargs,
            )
            kr(*rargs[:10], block_num=vec_cores)
        else:
            rargs = [
                _tensor_arg(q2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(w2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(k2d, layout_tag=tla.arch.RowMajor),
                _tensor_arg(band_i, layout_tag=tla.arch.RowMajor),
                _tensor_arg(band_n, layout_tag=tla.arch.RowMajor),
                _tensor_arg(strict_n, layout_tag=tla.arch.RowMajor),
                _tensor_arg(tko, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out_idx, layout_tag=tla.arch.RowMajor),
                _tensor_arg(out_val, layout_tag=tla.arch.RowMajor),
                _tensor_arg(flags, layout_tag=tla.arch.RowMajor),
                queue_args[3],
                queue_args[4],
                n_head,
                head_dim,
                tile_rows,
                rows_scored,
                topk,
                _BAND_MAX,
                write_values,
            ]
            ref_impl = li_refine_compact_work if packed_mode else li_refine
            kr = _artifact(
                (
                    "ref-work",
                    packed_mode,
                    q2d.dtype,
                    k2d.dtype,
                    w2d.dtype,
                    n_head,
                    head_dim,
                    tile_rows,
                    rows_scored,
                    topk,
                    _BAND_MAX,
                    write_values,
                ),
                ref_impl,
                rargs,
            )
            kr(*rargs[:12], block_num=blocks)

    if _drop_single:
        out_idx[:1] = torch.where(status == 1, selected, out_idx[:1])
    if full_indices is not None:
        out_idx = full_indices
    if layout == 0:
        out = (
            out_idx.reshape(B, padded_s1, 1, topk)[:, :S1],
            out_val.reshape(B, padded_s1, 1, topk)[:, :S1] if write_values else None,
        )
    else:
        if valid_rows is not None:
            out_idx = out_idx.index_select(0, valid_rows)
            if write_values:
                out_val = out_val.index_select(0, valid_rows)
        out = (out_idx[:T].reshape(T, 1, topk), out_val[:T].reshape(T, 1, topk) if write_values else None)
    if _return_scores:
        return (*out, scores, row_vis, rng, (rows_scored, max_k_pad, ntiles, B if layout == 0 else T, layout))
    return out


def run_debug(*args, **kwargs):
    """Same as ``run`` but also returns the FP32 score workspace and row table."""
    return run(*args, **kwargs, _return_scores=True)
