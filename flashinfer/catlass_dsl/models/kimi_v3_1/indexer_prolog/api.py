"""Commercial ABI for the Kimi V3.1 indexer prologue.

This module keeps the CATLASS benchmark entry (``indexer_prolog.run`` with
four outputs) untouched while exposing the delivery-facing interface:

* three outputs: ``q_fp8``, ``q_scale`` and ``indexer_weights``;
* native FP8/E8M0 dtypes accepted and native FP8 output supported;
* ND or native NPU FRACTAL_NZ ``wqb_weights`` accepted without repacking NZ input;
* optional preallocated outputs for zero-copy callers;
* asynchronous execution by default (no implicit host synchronize).
"""

from __future__ import annotations

import torch
import torch_npu

from . import kernels as _impl

NZ_FORMAT = 29
Q_WEIGHT_LOGICAL_SHAPE = (_impl.NUM_HEADS * _impl.HEAD_DIM, _impl.Q_LORA)
Q_WEIGHT_TRANSPOSED_SHAPE = (_impl.Q_LORA, _impl.NUM_HEADS * _impl.HEAD_DIM)
Q_WEIGHT_NZ_SHAPES = (
    Q_WEIGHT_LOGICAL_SHAPE,
    (48, 256, 16, 32),
)
Q_WEIGHT_NZ_TRANSPOSED_SHAPES = (
    Q_WEIGHT_TRANSPOSED_SHAPE,
    (128, 96, 16, 32),
)


def _collect_dtype(module, name: str):
    value = getattr(module, name, None)
    return value if isinstance(value, torch.dtype) else None


def _e4m3_dtypes() -> tuple[torch.dtype, ...]:
    values = [torch.uint8]
    for module in (torch, torch_npu):
        dtype = _collect_dtype(module, "float8_e4m3fn")
        if dtype is not None and dtype not in values:
            values.append(dtype)
    return tuple(values)


def _e8m0_dtypes() -> tuple[torch.dtype, ...]:
    values = [torch.uint8]
    for module in (torch, torch_npu):
        dtype = _collect_dtype(module, "float8_e8m0fnu")
        if dtype is not None and dtype not in values:
            values.append(dtype)
    return tuple(values)


def _require_storage_dtype(tensor, *, name: str, allowed, label: str) -> None:
    if tensor.dtype not in allowed:
        accepted = ", ".join(str(dtype) for dtype in allowed)
        raise TypeError(f"{name} must be {label} ({accepted}), got {tensor.dtype}")


def _as_uint8_bits(
    tensor: torch.Tensor,
    name: str,
    *,
    allowed=None,
    label: str = "uint8 or a supported 8-bit dtype",
) -> torch.Tensor:
    """Return a zero-copy uint8 byte view after an exact dtype whitelist check."""
    if allowed is not None:
        _require_storage_dtype(tensor, name=name, allowed=allowed, label=label)
    elif tensor.dtype not in _e4m3_dtypes() + _e8m0_dtypes():
        raise TypeError(f"{name} must be {label}, got {tensor.dtype}")
    if tensor.dtype == torch.uint8:
        return tensor
    try:
        return tensor.view(torch.uint8)
    except RuntimeError as error:
        raise TypeError(f"{name} cannot be viewed as uint8: {error}") from error


def _native_fp8_dtype():
    return _collect_dtype(torch, "float8_e4m3fn") or _collect_dtype(torch_npu, "float8_e4m3fn")


def _get_npu_format(tensor: torch.Tensor) -> int | None:
    """Read the NPU storage-format tag without issuing a device operation."""
    npu_ops = getattr(torch.ops, "npu", None)
    raw_op = getattr(npu_ops, "get_npu_format", None) if npu_ops is not None else None
    if raw_op is not None:
        try:
            return int(raw_op(tensor))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    getter = getattr(torch_npu, "get_npu_format", None)
    if getter is not None:
        try:
            return int(getter(tensor))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
    return None


def detect_wqb_layout(weight: torch.Tensor, requested: str = "auto") -> str:
    """Return ``nd``, ``nz`` or ``nz_transposed`` for ``wqb_weights``.

    ``nz`` is the AR layout: the logical ``[4096, 1536]`` weight carrying the
    NPU FRACTAL_NZ tag (or its physical ``[48, 256, 16, 32]`` view).
    ``nz_transposed`` is the ACLNN convention produced by casting the
    transposed ``[1536, 4096]`` matrix to FRACTAL_NZ.
    """
    if requested not in ("auto", "nd", "nz", "nz_transposed"):
        raise ValueError(f"unsupported wqb_layout: {requested}")
    shape = tuple(weight.shape)
    fmt = _get_npu_format(weight)
    if requested == "auto":
        if fmt == NZ_FORMAT:
            if shape in Q_WEIGHT_NZ_SHAPES:
                return "nz"
            if shape in Q_WEIGHT_NZ_TRANSPOSED_SHAPES:
                return "nz_transposed"
            raise ValueError(f"wqb_weights FRACTAL_NZ shape {shape} is not a supported indexer weight view")
        if shape == Q_WEIGHT_LOGICAL_SHAPE:
            return "nd"
        raise ValueError(
            "wqb_weights must be ND [4096,1536] or FRACTAL_NZ [4096,1536]/[1536,4096] (or a supported 4-D physical view)"
        )
    if requested == "nd":
        if fmt == NZ_FORMAT or shape != Q_WEIGHT_LOGICAL_SHAPE:
            raise ValueError("wqb_layout='nd' requires an ND [4096,1536] tensor")
        return "nd"
    if requested == "nz":
        if shape not in Q_WEIGHT_NZ_SHAPES:
            raise ValueError("wqb_layout='nz' requires [4096,1536] FRACTAL_NZ")
        if fmt is not None and fmt != NZ_FORMAT:
            raise ValueError("wqb_layout='nz' tensor does not carry FRACTAL_NZ format")
        return "nz"
    if shape not in Q_WEIGHT_NZ_TRANSPOSED_SHAPES:
        raise ValueError("wqb_layout='nz_transposed' requires [1536,4096] FRACTAL_NZ")
    if fmt is not None and fmt != NZ_FORMAT:
        raise ValueError("wqb_layout='nz_transposed' tensor does not carry FRACTAL_NZ format")
    return "nz_transposed"


def cache_layout(k_cache: torch.Tensor, k_scale_cache: torch.Tensor) -> tuple[int, int]:
    """Validate the paged-cache ABI and return ``(data_stride, scale_stride)``."""
    if not isinstance(k_cache, torch.Tensor) or not isinstance(k_scale_cache, torch.Tensor):
        raise TypeError("k_cache and k_scale_cache must be tensors")
    return _impl._cache_layout(k_cache, k_scale_cache)


def validate_slots(slots: torch.Tensor, k_cache: torch.Tensor) -> None:
    """Reject non-int32, non-contiguous, duplicate, or out-of-range slots."""
    if not isinstance(slots, torch.Tensor) or not isinstance(k_cache, torch.Tensor):
        raise TypeError("slots and k_cache must be tensors")
    if slots.ndim != 1 or slots.dtype != torch.int32:
        raise TypeError("slots must be int32 [T]")
    if not slots.is_contiguous():
        raise ValueError("slots must be contiguous")
    if k_cache.ndim != 4:
        raise ValueError("k_cache must be rank-4")
    _impl._validate_slots(slots, int(k_cache.shape[0]) * _impl.CACHE_ROWS)


def _is_stream_capturing(device) -> bool:
    query = getattr(torch.npu, "is_current_stream_capturing", None)
    if query is None:
        return False
    try:
        with torch.npu.device(device):
            return bool(query())
    except (AttributeError, RuntimeError, TypeError):
        return False


def _require_contiguous(tensor: torch.Tensor, name: str) -> None:
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_tensor_device(tensor, device, name):
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")


def _prepare_weight(wqb_weights: torch.Tensor, device, requested_layout: str):
    _validate_tensor_device(wqb_weights, device, "wqb_weights")
    allowed = _e4m3_dtypes()
    _require_storage_dtype(
        wqb_weights,
        name="wqb_weights",
        allowed=allowed,
        label="E4M3FN",
    )
    layout = detect_wqb_layout(wqb_weights, requested_layout)
    if layout == "nd":
        _require_contiguous(wqb_weights, "wqb_weights")
        return _as_uint8_bits(
            wqb_weights,
            "wqb_weights",
            allowed=allowed,
            label="E4M3FN",
        ), None
    return wqb_weights, layout


def _resolve_weights_dtype(weights_out, weights_dtype):
    allowed = (torch.bfloat16, torch.float32)
    if weights_out is not None and weights_out.dtype not in allowed:
        raise TypeError(f"weights_out must be torch.bfloat16 or torch.float32, got {weights_out.dtype}")
    if weights_dtype is None:
        return weights_out.dtype if weights_out is not None else torch.bfloat16
    if weights_dtype not in allowed:
        raise TypeError("weights_dtype must be torch.bfloat16 or torch.float32")
    if weights_out is not None and weights_out.dtype != weights_dtype:
        raise TypeError(f"weights_out dtype {weights_out.dtype} does not match {weights_dtype}")
    return weights_dtype


def run(
    hidden_states,
    wk_weights,
    q_c,
    q_c_scale,
    wqb_weights,
    wqb_weights_scale,
    ln_w,
    ln_b,
    hadamard,
    k_cache,
    k_scale_cache,
    slots,
    *,
    q_fp8_out=None,
    q_scale_out=None,
    weights_out=None,
    k_bf16_out=None,
    output_dtype=None,
    weights_dtype=None,
    wqb_layout="auto",
    validate_slots=None,
    synchronize=False,
    return_k_bf16=False,
):
    """Run the commercial three-output indexer prologue.

    ``ln_w`` and ``ln_b`` are required affine LayerNorm inputs. Native FP8
    outputs are returned by default when ``torch.float8_e4m3fn`` is available;
    pass ``output_dtype=torch.uint8`` for the legacy byte view.
    """
    device = hidden_states.device
    t = int(hidden_states.shape[0])
    if t < 1 or t > 256:
        raise ValueError("T must be in 1..256")
    if getattr(device, "type", None) != "npu":
        raise ValueError("indexer_prolog only supports Ascend NPU tensors")

    for name, tensor in (
        ("hidden_states", hidden_states),
        ("wk_weights", wk_weights),
        ("q_c", q_c),
        ("q_c_scale", q_c_scale),
        ("wqb_weights_scale", wqb_weights_scale),
        ("ln_w", ln_w),
        ("ln_b", ln_b),
        ("hadamard", hadamard),
        ("k_cache", k_cache),
        ("k_scale_cache", k_scale_cache),
        ("slots", slots),
    ):
        _validate_tensor_device(tensor, device, name)

    if tuple(hidden_states.shape) != (t, _impl.HIDDEN) or hidden_states.dtype != torch.bfloat16:
        raise TypeError("hidden_states must be bfloat16 [T,7168]")
    if tuple(wk_weights.shape) != (_impl.KW_WIDTH, _impl.HIDDEN) or wk_weights.dtype != torch.bfloat16:
        raise TypeError("wk_weights must be bfloat16 [160,7168]")
    if tuple(q_c.shape) != (t, _impl.Q_LORA):
        raise ValueError("q_c shape mismatch")
    if tuple(q_c_scale.shape) != (t, 24, 2):
        raise ValueError("q_c_scale shape mismatch")
    if tuple(wqb_weights_scale.shape) != (24, _impl.NUM_HEADS * _impl.HEAD_DIM, 2):
        raise ValueError("wqb_weights_scale shape mismatch")
    if tuple(ln_w.shape) != (_impl.HEAD_DIM,) or ln_w.dtype != torch.float32:
        raise TypeError("ln_w must be float32 [128]")
    if tuple(ln_b.shape) != (_impl.HEAD_DIM,) or ln_b.dtype != torch.float32:
        raise TypeError("ln_b must be float32 [128]")
    if tuple(hadamard.shape) != (_impl.HEAD_DIM, _impl.HEAD_DIM) or hadamard.dtype != torch.bfloat16:
        raise TypeError("hadamard must be bfloat16 [128,128]")
    if tuple(slots.shape) != (t,) or slots.dtype != torch.int32:
        raise TypeError("slots must be int32 [T]")

    for name, tensor in (
        ("hidden_states", hidden_states),
        ("wk_weights", wk_weights),
        ("ln_w", ln_w),
        ("ln_b", ln_b),
        ("hadamard", hadamard),
        ("q_c", q_c),
        ("q_c_scale", q_c_scale),
        ("wqb_weights_scale", wqb_weights_scale),
        ("slots", slots),
    ):
        _require_contiguous(tensor, name)

    q_c_bits = _as_uint8_bits(
        q_c,
        "q_c",
        allowed=_e4m3_dtypes(),
        label="E4M3FN",
    )
    q_c_scale_bits = _as_uint8_bits(
        q_c_scale,
        "q_c_scale",
        allowed=_e8m0_dtypes(),
        label="E8M0",
    )
    wq_b_scale_bits = _as_uint8_bits(
        wqb_weights_scale,
        "wqb_weights_scale",
        allowed=_e8m0_dtypes(),
        label="E8M0",
    )
    wq_b_bits, wq_b_native_layout = _prepare_weight(wqb_weights, device, wqb_layout)
    k_cache_bits = _as_uint8_bits(
        k_cache,
        "k_cache",
        allowed=_e4m3_dtypes(),
        label="E4M3FN",
    )
    if k_scale_cache.dtype != torch.float32:
        raise TypeError("k_scale_cache must be float32")
    _impl._cache_layout(k_cache_bits, k_scale_cache)

    total_slots = int(k_cache.shape[0]) * _impl.CACHE_ROWS
    capturing = _is_stream_capturing(device)
    if validate_slots is None:
        validate_slots = not capturing
    elif validate_slots and capturing:
        raise ValueError(
            "validate_slots=True performs a host sync and cannot be used "
            "during ACL graph capture; prevalidate slots and pass False"
        )
    if validate_slots:
        _impl._validate_slots(slots, total_slots)

    rows = t * _impl.NUM_HEADS
    expected_q_shape = (rows, _impl.HEAD_DIM)
    if output_dtype is None:
        output_dtype = q_fp8_out.dtype if q_fp8_out is not None else (_native_fp8_dtype() or torch.uint8)
    if output_dtype not in _e4m3_dtypes():
        accepted = ", ".join(str(dtype) for dtype in _e4m3_dtypes())
        raise TypeError(f"output_dtype must be one of ({accepted})")

    if q_fp8_out is None:
        q_fp8_bits = torch.empty(expected_q_shape, dtype=torch.uint8, device=device)
        q_fp8_result = q_fp8_bits.view(output_dtype) if output_dtype != torch.uint8 else q_fp8_bits
    else:
        if tuple(q_fp8_out.shape) != expected_q_shape:
            raise ValueError("q_fp8_out shape mismatch")
        _validate_tensor_device(q_fp8_out, device, "q_fp8_out")
        _require_contiguous(q_fp8_out, "q_fp8_out")
        q_fp8_bits = _as_uint8_bits(
            q_fp8_out,
            "q_fp8_out",
            allowed=_e4m3_dtypes(),
            label="E4M3FN",
        )
        if output_dtype is not torch.uint8 and q_fp8_out.dtype != output_dtype:
            raise TypeError("q_fp8_out dtype does not match output_dtype")
        q_fp8_result = q_fp8_out

    if q_scale_out is None:
        q_scale_result = torch.empty((rows,), dtype=torch.float32, device=device)
    else:
        if tuple(q_scale_out.shape) != (rows,) or q_scale_out.dtype != torch.float32:
            raise TypeError("q_scale_out must be float32 [T*32]")
        _validate_tensor_device(q_scale_out, device, "q_scale_out")
        _require_contiguous(q_scale_out, "q_scale_out")
        q_scale_result = q_scale_out

    resolved_weights_dtype = _resolve_weights_dtype(weights_out, weights_dtype)
    if weights_out is None:
        weights_result = torch.empty((t, 32), dtype=resolved_weights_dtype, device=device)
    else:
        if tuple(weights_out.shape) != (t, 32):
            raise ValueError("weights_out shape mismatch")
        _validate_tensor_device(weights_out, device, "weights_out")
        _require_contiguous(weights_out, "weights_out")
        weights_result = weights_out

    if return_k_bf16 and k_bf16_out is None:
        k_bf16_out = torch.empty(
            (t, _impl.HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
    if k_bf16_out is not None:
        if tuple(k_bf16_out.shape) != (t, _impl.HEAD_DIM) or k_bf16_out.dtype != torch.bfloat16:
            raise TypeError("k_bf16_out must be bfloat16 [T,128]")
        _validate_tensor_device(k_bf16_out, device, "k_bf16_out")
        _require_contiguous(k_bf16_out, "k_bf16_out")

    _q_fp8, q_scale, k_bf16, _ = _impl._run_deterministic(
        t,
        hidden_states,
        wk_weights,
        q_c_bits,
        q_c_scale_bits,
        wq_b_bits,
        wq_b_scale_bits,
        ln_w,
        ln_b,
        hadamard,
        k_cache_bits,
        k_scale_cache,
        slots,
        device.index or 0,
        q_fp8_out=q_fp8_bits,
        q_scale_out=q_scale_result,
        weights_out=weights_result,
        k_bf16_out=k_bf16_out,
        sync=bool(synchronize),
        wq_b_native_layout=wq_b_native_layout,
    )
    if return_k_bf16:
        return q_fp8_result, q_scale, k_bf16, weights_result
    return q_fp8_result, q_scale, weights_result


def run_out(
    hidden_states,
    wk_weights,
    q_c,
    q_c_scale,
    wqb_weights,
    wqb_weights_scale,
    ln_w,
    ln_b,
    hadamard,
    k_cache,
    k_scale_cache,
    slots,
    *,
    q_fp8_out,
    q_scale_out,
    weights_out,
    k_bf16_out=None,
    weights_dtype=None,
    wqb_layout="auto",
    validate_slots=None,
    synchronize=False,
):
    """Write directly into caller-provided outputs; returns ``None``."""
    run(
        hidden_states,
        wk_weights,
        q_c,
        q_c_scale,
        wqb_weights,
        wqb_weights_scale,
        ln_w,
        ln_b,
        hadamard,
        k_cache,
        k_scale_cache,
        slots,
        q_fp8_out=q_fp8_out,
        q_scale_out=q_scale_out,
        weights_out=weights_out,
        k_bf16_out=k_bf16_out,
        output_dtype=q_fp8_out.dtype,
        weights_dtype=weights_dtype,
        wqb_layout=wqb_layout,
        validate_slots=validate_slots,
        synchronize=synchronize,
    )


def run_legacy4(
    hidden_states,
    wk_weights,
    q_c,
    q_c_scale,
    wqb_weights,
    wqb_weights_scale,
    ln_w,
    ln_b,
    hadamard,
    k_cache,
    k_scale_cache,
    slots,
    **kwargs,
):
    """Compatibility four-output interface including ``k_bf16``."""
    return run(
        hidden_states,
        wk_weights,
        q_c,
        q_c_scale,
        wqb_weights,
        wqb_weights_scale,
        ln_w,
        ln_b,
        hadamard,
        k_cache,
        k_scale_cache,
        slots,
        return_k_bf16=True,
        **kwargs,
    )
