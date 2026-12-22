"""Single-kernel fusion of QW, Compressor and Index-K/long-KV."""

from functools import lru_cache
import math
import struct

from flashinfer.operators import OperatorDefinition
from flashinfer.jit.torch_library import AscendCOp


OP = "deepseek_v4_1.mega_compressor"
OUTPUT_NAMES = ("q", "q_descale", "weights")
MUTATES_ARGS = (
    "state_cache",
    "index_kv_cache",
    "index_kv_descale_cache",
    "long_kv_cache",
)
TORCH_SCHEMA = (
    "(Tensor x, Tensor qr, Tensor wq_b_nz, Tensor wq_b_scale, Tensor w_w, "
    "Tensor rope_sin, Tensor rope_cos, Tensor wkv, Tensor wgate, "
    "Tensor(a!) state_cache, Tensor norm_weight, Tensor w_k, Tensor norm_weight_k, "
    "Tensor cache_index, Tensor(b!) index_kv_cache, "
    "Tensor(c!) index_kv_descale_cache, Tensor(d!) long_kv_cache, "
    "Tensor state_block_table, Tensor? cu_seqlens=None, Tensor? seqused=None, "
    "Tensor? start_pos=None, Tensor? ape=None, int cmp_ratio=2, int coff=1, "
    "int cache_mode=2, bool grad_enabled=False, float softmax_scale=0.08838834764831845, "
    "float norm_eps=1e-06, *, str? backend=None, str? kernel_id=None) -> (Tensor, Tensor, Tensor)"
)


def _output_shapes(x, wq_b_nz, w_w):
    import torch

    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("mega_compressor currently requires x=[T,H]")
    heads = int(w_w.shape[0])
    q_width = int(wq_b_nz.shape[1])
    if heads <= 0 or q_width <= 0 or q_width % heads:
        raise ValueError("wq_b_nz output width must divide evenly across w_w rows")
    return (
        (int(x.shape[0]), heads, q_width // heads),
        (int(x.shape[0]), heads),
        (int(x.shape[0]), heads),
    )


def _check_cache(name, tensor, dtype, width, blocks, slots):
    if tensor.dtype != dtype or tuple(tensor.shape) not in ((blocks, slots, width), (blocks, slots, 1, width)):
        raise ValueError(f"{name} must be {dtype} with shape [{blocks},{slots},(1,){width}]")
    block_stride, slot_stride = tensor.stride()[:2]
    if tensor.stride(-1) != 1 or block_stride <= 0 or slot_stride <= 0:
        raise ValueError(f"{name} requires positive strides and a contiguous last axis")
    block_major = (slots == 1 or slot_stride >= width) and (
        blocks == 1 or block_stride >= (slots - 1) * slot_stride + width
    )
    slot_major = (blocks == 1 or block_stride >= width) and (
        slots == 1 or slot_stride >= (blocks - 1) * block_stride + width
    )
    if not (block_major or slot_major):
        raise ValueError(f"{name} has overlapping cache slots")
    end = tensor.storage_offset() + (blocks - 1) * block_stride + (slots - 1) * slot_stride + width
    if end * tensor.element_size() > tensor.untyped_storage().nbytes():
        raise ValueError(f"{name} exceeds its storage span")


def _check_device_inputs(x, wq_b_nz, cache_index, blocks, slots):
    import torch

    if x.device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError("MegaCompressor requires NPU tensors")
    import torch_npu

    if torch_npu.get_npu_format(wq_b_nz) != 29:
        raise ValueError("wq_b_nz must carry physical FRACTAL_NZ")
    # Capture cannot read slot values on the host. The caller owns replay metadata.
    if not torch_npu.npu.is_current_stream_capturing():
        for row, (block, slot) in enumerate(cache_index.detach().cpu().tolist()):
            if (block, slot) != (-1, -1) and not (0 <= block < blocks and 0 <= slot < slots):
                raise ValueError(f"cache_index row {row} is outside the cache")


def _ensure_nd(tensor, name):
    """Relabel a cache only when both the storage and the view stay in place."""
    import torch_npu

    if torch_npu.get_npu_format(tensor) == 2:
        return tensor
    if not tensor.is_contiguous():
        raise ValueError(f"{name} requires physical ND for a strided view")
    converted = torch_npu.npu_format_cast(tensor, 2)
    if (
        torch_npu.get_npu_format(converted) != 2
        or converted.data_ptr() != tensor.data_ptr()
        or converted.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()
    ):
        raise ValueError(f"{name} format conversion would copy storage")
    return converted


def _check_scalar(name, value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        narrowed = struct.unpack("f", struct.pack("f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{name} must fit in float32") from error
    if not math.isfinite(narrowed) or (positive and narrowed <= 0):
        raise ValueError(f"invalid {name} after float32 conversion")


def _preflight(
    x,
    qr,
    wq_b_nz,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens,
    seqused,
    start_pos,
    ape,
    cmp_ratio,
    coff,
    cache_mode,
    grad_enabled,
    softmax_scale,
    norm_eps,
    *,
    check_device,
):
    import torch

    if x.ndim != 2:
        raise ValueError("mega_compressor currently requires x=[T,H]")
    tokens = int(x.shape[0])
    if (cmp_ratio, coff, cache_mode, grad_enabled) != (2, 1, 2, False):
        raise ValueError("MegaCompressor requires cmp_ratio=2, coff=1, cache_mode=2 and grad_enabled=False")

    if any(type(v) is not int for v in (cmp_ratio, coff, cache_mode)) or type(grad_enabled) is not bool:
        raise ValueError("MegaCompressor requires integer compression attributes and a boolean grad_enabled")
    _check_scalar("softmax_scale", softmax_scale)
    _check_scalar("norm_eps", norm_eps, positive=True)
    if cu_seqlens is None or cu_seqlens.ndim != 1:
        raise ValueError("cu_seqlens must have shape [B+1]")
    batch = cu_seqlens.shape[0] - 1
    if not 1 <= batch <= 4096 or not 1 <= tokens <= 1048576:
        raise ValueError("MegaCompressor requires 1 <= B <= 4096 and 1 <= T <= 1048576")
    if state_cache.ndim != 3 or state_cache.shape[0] < batch or not 2 <= state_cache.shape[1] <= 1024:
        raise ValueError("state_cache requires [N,BS,1024] with N >= B and 2 <= BS <= 1024")
    if state_cache.stride()[1:] != (1024, 1) or state_cache.stride(0) < state_cache.shape[1] * 1024:
        raise ValueError("state_cache must have disjoint blocks and contiguous rows")

    def check(name, tensor, shape, *dtypes, strided=False):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.dtype not in dtypes or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} requires shape {shape} and dtype in {dtypes}")
        if check_device and tensor.device != x.device:
            raise ValueError(f"{name} must be on the same device as x")
        if not strided and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    check("x", x, (tokens, 5120), torch.bfloat16)
    check("qr", qr, (tokens, 1280), torch.bfloat16)
    check("wq_b_nz", wq_b_nz, (1280, 4096), torch.int8)
    check("wq_b_scale", wq_b_scale, (4096,), torch.float32)
    check("w_w", w_w, (32, 5120), torch.bfloat16)
    check("rope_sin", rope_sin, (tokens, 64), torch.float32)
    check("rope_cos", rope_cos, (tokens, 64), torch.float32)
    check("wkv", wkv, (512, 5120), torch.bfloat16)
    check("wgate", wgate, (512, 5120), torch.bfloat16)
    check("norm_weight", norm_weight, (512,), torch.bfloat16)
    check("w_k", w_k, (128, 512), torch.bfloat16)
    check("norm_weight_k", norm_weight_k, (128,), torch.bfloat16, torch.float32)
    check("state_cache", state_cache, (*state_cache.shape[:2], 1024), torch.float32, strided=True)
    check("state_block_table", state_block_table, (batch,), torch.int32)
    check("cu_seqlens", cu_seqlens, (batch + 1,), torch.int32)
    check("cache_index", cache_index, (tokens, 2), torch.int32)
    if ape is not None:
        check("ape", ape, (2, 512), torch.float32)
    for name, tensor in (("seqused", seqused), ("start_pos", start_pos)):
        if tensor is not None:
            check(name, tensor, (batch,), torch.int32)
    if cu_seqlens.device.type == "cpu" and not hasattr(cu_seqlens, "fake_mode"):
        prefix = cu_seqlens.tolist()
        if prefix[0] != 0 or prefix[-1] != tokens or any(a > b for a, b in zip(prefix, prefix[1:])):
            raise ValueError("cu_seqlens must increase from zero to T")
        for name, tensor in (("seqused", seqused), ("start_pos", start_pos)):
            if tensor is not None and tensor.device.type == "cpu" and not hasattr(tensor, "fake_mode"):
                if (tensor < 0).any():
                    raise ValueError(f"{name} must be nonnegative")
    if index_kv_cache.ndim not in (3, 4) or min(index_kv_cache.shape[:2]) <= 0:
        raise ValueError("index_kv_cache requires positive block and slot counts")
    blocks, slots = index_kv_cache.shape[:2]
    for name, cache, dtype, width in (
        ("index_kv_cache", index_kv_cache, torch.int8, 128),
        ("index_kv_descale_cache", index_kv_descale_cache, torch.float16, 1),
        ("long_kv_cache", long_kv_cache, torch.bfloat16, 512),
    ):
        _check_cache(name, cache, dtype, width, blocks, slots)
        if check_device and cache.device != x.device:
            raise ValueError(f"{name} must be on the same device as x")
    if check_device:
        _check_device_inputs(x, wq_b_nz, cache_index, blocks, slots)


def _mega_compressor_impl(
    x,
    qr,
    wq_b_nz,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    ape=None,
    cmp_ratio=2,
    coff=1,
    cache_mode=2,
    grad_enabled=False,
    softmax_scale=128**-0.5,
    norm_eps=1.0e-6,
    *,
    backend=None,
    kernel_id=None,
):
    import torch

    output_shapes = _output_shapes(x, wq_b_nz, w_w)
    if int(x.shape[0]) == 0:
        return (
            torch.empty(output_shapes[0], dtype=torch.int8, device=x.device),
            torch.empty(output_shapes[1], dtype=torch.float16, device=x.device),
            torch.empty(output_shapes[2], dtype=torch.float32, device=x.device),
        )

    _preflight(
        x,
        qr,
        wq_b_nz,
        wq_b_scale,
        w_w,
        rope_sin,
        rope_cos,
        wkv,
        wgate,
        state_cache,
        norm_weight,
        w_k,
        norm_weight_k,
        cache_index,
        index_kv_cache,
        index_kv_descale_cache,
        long_kv_cache,
        state_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        ape,
        cmp_ratio,
        coff,
        cache_mode,
        grad_enabled,
        softmax_scale,
        norm_eps,
        check_device=True,
    )
    return _submit_fused(
        x,
        qr,
        wq_b_nz,
        wq_b_scale,
        w_w,
        rope_sin,
        rope_cos,
        wkv,
        wgate,
        state_cache,
        norm_weight,
        w_k,
        norm_weight_k,
        cache_index,
        index_kv_cache,
        index_kv_descale_cache,
        long_kv_cache,
        state_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        ape,
        cmp_ratio=cmp_ratio,
        coff=coff,
        cache_mode=cache_mode,
        grad_enabled=grad_enabled,
        softmax_scale=softmax_scale,
        norm_eps=norm_eps,
        backend=backend,
        kernel_id=kernel_id,
    )


def _submit_fused(*inputs, backend=None, kernel_id=None, **attributes):
    from dataclasses import replace
    import torch
    from flashinfer.runtime import InferenceSpec, build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    caches = tuple(_ensure_nd(tensor, name) for tensor, name in zip(inputs[14:17], MUTATES_ARGS[1:]))
    inputs = inputs[:14] + caches + inputs[17:]
    shapes = _output_shapes(inputs[0], inputs[2], inputs[4])
    outputs = tuple(
        inputs[0].new_empty(shape, dtype=dtype)
        for shape, dtype in zip(shapes, (torch.int8, torch.float16, torch.float32))
    )
    tensors = inputs + outputs + (inputs[9], inputs[14], inputs[15], inputs[16])
    request = build_signature(
        OP,
        tensors,
        inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
        specializations=attributes,
    )
    request = replace(
        request, dtypes=tuple("none" if t is None else dtype for t, dtype in zip(tensors, request.dtypes))
    )
    decision = dispatch(request, current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(decision.kernel_id, *tensors, **attributes)
    return outputs


def _meta(
    x,
    qr,
    wq_b_nz,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    ape=None,
    cmp_ratio=2,
    coff=1,
    cache_mode=2,
    grad_enabled=False,
    softmax_scale=128**-0.5,
    norm_eps=1.0e-6,
    *,
    backend=None,
    kernel_id=None,
):
    import torch

    shapes = _output_shapes(x, wq_b_nz, w_w)
    if int(x.shape[0]) > 0:
        _preflight(
            x,
            qr,
            wq_b_nz,
            wq_b_scale,
            w_w,
            rope_sin,
            rope_cos,
            wkv,
            wgate,
            state_cache,
            norm_weight,
            w_k,
            norm_weight_k,
            cache_index,
            index_kv_cache,
            index_kv_descale_cache,
            long_kv_cache,
            state_block_table,
            cu_seqlens,
            seqused,
            start_pos,
            ape,
            cmp_ratio,
            coff,
            cache_mode,
            grad_enabled,
            softmax_scale,
            norm_eps,
            check_device=False,
        )
    return (
        torch.empty(shapes[0], dtype=torch.int8, device=x.device),
        torch.empty(shapes[1], dtype=torch.float16, device=x.device),
        torch.empty(shapes[2], dtype=torch.float32, device=x.device),
    )


# Global registration and the local entry must use the same declaration object.
_DECLARATION = AscendCOp("flashinfer::mega_compressor", TORCH_SCHEMA, _mega_compressor_impl, _meta, MUTATES_ARGS)


def torch_declarations():
    return (_DECLARATION,)


@lru_cache(maxsize=1)
def _ensure_registered():
    from flashinfer._torch_library import _register_ascendc_ops, _validate_ascendc_ops
    from flashinfer.utils import _registration_lock

    with _registration_lock:
        declarations = torch_declarations()
        _validate_ascendc_ops(declarations)
        _register_ascendc_ops(declarations)


def mega_compressor(
    x,
    qr,
    wq_b_nz,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    ape=None,
    cmp_ratio=2,
    coff=1,
    cache_mode=2,
    grad_enabled=False,
    softmax_scale=128**-0.5,
    norm_eps=1.0e-6,
    *,
    backend=None,
    kernel_id=None,
):
    """Call the fused MegaCompressor kernel."""
    import torch

    _ensure_registered()
    return torch.ops.flashinfer.mega_compressor(
        x,
        qr,
        wq_b_nz,
        wq_b_scale,
        w_w,
        rope_sin,
        rope_cos,
        wkv,
        wgate,
        state_cache,
        norm_weight,
        w_k,
        norm_weight_k,
        cache_index,
        index_kv_cache,
        index_kv_descale_cache,
        long_kv_cache,
        state_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        ape,
        cmp_ratio,
        coff,
        cache_mode,
        grad_enabled,
        softmax_scale,
        norm_eps,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )


OPERATOR = OperatorDefinition(
    name="mega_compressor",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    public_entry="flashinfer.operators.models.deepseek_v4_1.mega_compressor.operator:mega_compressor",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    description=(
        "Single-kernel fusion of caller-prequantized IndexPrologueQW, "
        "Compressor and Index-K/long-KV. Returns q, q_descale and FP32 weights; "
        "mutates state_cache and the three caller-owned KV caches."
    ),
)
