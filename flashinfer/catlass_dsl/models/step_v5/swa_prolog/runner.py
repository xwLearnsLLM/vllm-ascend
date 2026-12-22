"""Select Step5 tiles and submit a static CATLASS specialization to the TorchNPU queue.

Adapted from stepfun-ai/step-kernel a0512b0 (Apache-2.0).
See THIRD_PARTY_NOTICES.md at the repository root.
"""

from collections import OrderedDict
from threading import Lock
from types import SimpleNamespace

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


def _rope_tables_adjacent(cos, sin):
    """Check that each cosine row is immediately followed by its sine row."""
    rows, pairs = cos.shape
    row_stride = cos.stride(0)
    if sin.stride() != cos.stride() or row_stride < 2 * pairs:
        return False
    cos_storage = cos.untyped_storage()
    storage_base = cos_storage.data_ptr()
    if storage_base != sin.untyped_storage().data_ptr():
        return False
    itemsize = cos.element_size()
    cos_base = cos.data_ptr()
    offset = cos_base - storage_base
    end = offset + ((rows - 1) * row_stride + 2 * pairs) * itemsize
    return sin.data_ptr() == cos_base + pairs * itemsize and 0 <= offset and end <= cos_storage.nbytes()


def _aligned_rows(tokens, tiles=1):
    return ((tokens + tiles * 16 - 1) // (tiles * 16)) * 16


def _dense_tiling(tokens, weight_nz, rope_dtype, rotary_pairs, wide_ub, burst_rope=False):
    import torch
    from .kernels import PrologueTiling

    if burst_rope:
        return PrologueTiling(bm=_aligned_rows(tokens, 3), bk=256, sk=32, query_heads_per_tile=2, burst_rope=True)

    if tokens <= 128:
        if tokens > 80 and weight_nz and rope_dtype == torch.bfloat16 and rotary_pairs == 96:
            return PrologueTiling(bm=_aligned_rows(tokens), bk=256, sk=64)
        return PrologueTiling()

    # Balance the 16 Q-head tasks per M tile at medium T and amortize weight
    # loads with larger M tiles at long T.
    if tokens <= 192:
        bm = _aligned_rows(tokens)
    elif tokens <= 480:
        bm = max(80, _aligned_rows(tokens, 3))
    elif tokens <= 768:
        bm = max(192, _aligned_rows(tokens, 3))
    elif tokens <= 1024:
        bm = _aligned_rows(tokens, 4)
    elif tokens <= 4096:
        bm = 160
    else:
        bm = 256
    if rotary_pairs == 96:
        # Full rotary tables add UB traffic and storage proportional to BM.
        if rope_dtype == torch.float32:
            bm = min(bm, 224 if wide_ub else 192)
        elif not wide_ub:
            bm = min(bm, 224)
    return PrologueTiling(bm=bm, bk=256, sk=64)


def _bind_matrix(tensor, dtype, shape, stride):
    from catlass import tla

    pointer = tla.make_ptr(dtype, tensor.data_ptr(), tla.AddressSpace.gm)
    layout = tla.make_layout(tla.make_shape(*shape), tla.make_stride(*stride), layoutTag=tla.arch.RowMajor)
    return tla.make_tensor(pointer, layout)


def _select_tiling(x, weight_nz, cos, sin):
    import torch

    tokens = x.size(0)
    device = torch.npu.get_device_name(x.device)
    burst = (
        tokens == 256
        and weight_nz
        and cos.dtype == torch.bfloat16
        and cos.size(1) == 96
        and device.startswith("Ascend950DT")
        and _rope_tables_adjacent(cos, sin)
    )
    return _dense_tiling(tokens, weight_nz, cos.dtype, cos.size(1), device.startswith("Ascend950PR"), burst)


def _views(tensors, weight_nz):
    import torch
    from catlass import tla
    from catlass.tla.runtime import from_dlpack

    views = []
    for index, tensor in enumerate(tensors):
        if index in (4, 5):
            dtype = tla.Float32 if tensor.dtype == torch.float32 else tla.BFloat16
            view = _bind_matrix(tensor, dtype, tensor.shape, tensor.stride())
        elif index == 1 and weight_nz:
            # Cube addresses the original FRACTAL_NZ allocation with its physical pitch.
            view = _bind_matrix(tensor, tla.BFloat16, (1, 16), (16, 1))
        else:
            tag = tla.arch.ColumnMajor if index == 1 else tla.arch.RowMajor
            view = from_dlpack(tensor, layout_tag=tag)
        views.append(view)
    return tuple(views)


def _cache_pages_overlap(left, right):
    """Compare page payloads described by start, end, byte pitch and byte width."""
    left_start, left_end, left_pitch, left_bytes = left
    right_start, right_end, right_pitch, right_bytes = right
    if max(left_start, right_start) >= min(left_end, right_end):
        return False

    if left_pitch == right_pitch:
        # A shared slab repeats the K/V payload offsets at the same page pitch.
        offset = (right_start - left_start) % left_pitch
        return offset < left_bytes or offset + right_bytes > left_pitch

    # Advance past disjoint pages when the two views use different pitches.
    while left_start < left_end and right_start < right_end:
        left_page_end = left_start + left_bytes
        right_page_end = right_start + right_bytes
        if left_page_end <= right_start:
            left_start += ((right_start - left_page_end) // left_pitch + 1) * left_pitch
        elif right_page_end <= left_start:
            right_start += ((left_start - right_page_end) // right_pitch + 1) * right_pitch
        else:
            return True
    return False


def _reject_cache_overlap(inputs, buffers):
    from flashinfer.jit.tensor_adapter import _storage_span

    input_role = SimpleNamespace(role="input")
    output_role = SimpleNamespace(role="output")
    input_spans = [_storage_span(input_role, tensor, None) for tensor in inputs]
    writable_pages = []
    for tensor in buffers:
        # Use the common span check to validate each view's strides and storage extent.
        start, end = _storage_span(output_role, tensor, None)
        itemsize = tensor.element_size()
        page_bytes = tensor.numel() // tensor.size(0) * itemsize
        page = (start, end, tensor.stride(0) * itemsize, page_bytes)
        if any(max(start, lo) < min(end, hi) for lo, hi in input_spans) or any(
            _cache_pages_overlap(page, previous) for previous in writable_pages
        ):
            raise ValueError("output tensors must not overlap other arguments")
        writable_pages.append(page)


class SwaPrologRunner:
    def __init__(self, _descriptor):
        self._compiled = OrderedDict()
        self._lock = Lock()

    def __call__(
        self,
        x,
        weight,
        q_norm,
        k_norm,
        cos,
        sin,
        positions,
        slot_mapping,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        *,
        eps,
        zero_centered,
    ):
        import torch
        import torch_npu

        if config.jit_disabled():
            raise RuntimeError("Step5 SWA prologue requires CATLASS DSL JIT")
        fmt = torch_npu.get_npu_format(weight)
        if fmt not in (2, "ND", 29, "FRACTAL_NZ"):
            raise ValueError("weight must use ND or FRACTAL_NZ")
        weight_nz = fmt in (29, "FRACTAL_NZ")
        if weight_nz and (weight.storage_offset() or weight._base is not None):
            raise ValueError("FRACTAL_NZ weight must be an allocation root")
        buffers = (k_cache, v_cache, k_scale, v_scale)
        inputs = (x, q_norm, k_norm, cos, sin, positions, slot_mapping)
        if any(t.data_ptr() % 32 for t in (weight, cos, sin, k_cache, v_cache)):
            raise ValueError("weight, rotary tables and FP8 page bases require 32-byte alignment")
        # TorchNPU may label the rank-four FP8 pages NCHW even for ordinary dense allocations.
        if any(torch_npu.get_npu_format(t) not in (0, 2, "NCHW", "ND") for t in (*inputs, *buffers)):
            raise ValueError("all tensors except the projection weight require plain storage")
        _reject_cache_overlap((weight, *inputs), buffers)
        t = x.size(0)
        q = x.new_empty((t, 3072))
        gate = x.new_empty((t, 16))
        if not t:
            return q, gate

        try:
            from catlass import tla
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the 'catlass-dsl' extra to use the Step5 prologue") from error
        from ._cache_kernel import bind_fp8_buffers
        from .kernels import swa_prolog

        tiling = _select_tiling(x, weight_nz, cos, sin)
        tensors = (
            x.contiguous(),
            weight,
            q_norm.contiguous().view(1, 192),
            k_norm.contiguous().view(1, 192),
            cos,
            sin,
            positions.contiguous(),
            slot_mapping,
            q,
            gate,
        )
        fp8_views, fp8_layout = bind_fp8_buffers(buffers)
        views = _views(tensors, weight_nz) + fp8_views
        tensors += buffers
        constants = (eps, float(zero_centered), tiling, weight_nz, fp8_layout)
        signature = (x.device, constants, tuple((v.shape, v.stride(), v.dtype) for v in tensors))
        with self._lock:
            launch = self._compiled.get(signature)
            if launch is None:
                compiled = tla.compile(swa_prolog, *views, *constants, options="--npu-arch 3510")
                launch = self._compiled[signature] = PreparedLaunch(compiled)
                if len(self._compiled) > 128:
                    self._compiled.popitem(last=False)
            else:
                self._compiled.move_to_end(signature)
        cores = torch.npu.get_device_properties(x.device).cube_core_num
        launch(views, tensors, block_num=cores)
        return q, gate
