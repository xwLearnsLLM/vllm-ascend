"""Logical contract for the fixed DeepSeek V4.1 MXFP8 MLA prolog 950."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "deepseek_v4_1.mla_prolog_950"
HIDDEN = 5120
Q_LORA = 1280
KV_LORA = 512
Q_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_B_OUT = Q_HEADS * HEAD_DIM
DEFAULT_NORM_EPS = 1e-6
KV_CACHE_ROW_BYTES = 528

INPUT_NAMES = (
    "x",
    "descale_x",
    "wqa",
    "wqb",
    "wkv",
    "descale_wqa",
    "descale_wqb",
    "descale_wkv",
    "norm_weight_qr",
    "norm_weight_kv",
    "rope_sin",
    "rope_cos",
    "cache_index",
    "kv_cache",
)
OUTPUT_NAMES = ("q_out", "qr_out", "descale_qr_out")
_FP8 = "float8_e4m3fn"
_E8M0 = "float8_e8m0fnu"
INPUT_DTYPES = (
    _FP8,
    _E8M0,
    _FP8,
    _FP8,
    _FP8,
    _E8M0,
    _E8M0,
    _E8M0,
    "bfloat16",
    "bfloat16",
    "float32",
    "float32",
    "int64",
    _FP8,
)
INPUT_DTYPES_I32 = (*INPUT_DTYPES[:-2], "int32", _FP8)


def valid_kv_cache_shape(shape):
    return len(shape) == 4 and shape[0] > 0 and shape[1] > 0 and shape[2:] == (1, KV_CACHE_ROW_BYTES)


def valid_kv_cache_layout(tensor):
    """Return whether a paged cache has dense rows and optional inter-page padding.

    Rows inside a page must be contiguous; the distance between pages may be
    larger than ``B * KV_CACHE_ROW_BYTES`` (vLLM's shared mixed KV pool pads the
    page stride). A non-zero storage offset is allowed for per-layer slices of a
    shared KV region.
    """
    if not valid_kv_cache_shape(tensor.shape):
        return False
    pages, blocks = int(tensor.shape[0]), int(tensor.shape[1])
    stride = tensor.stride()
    return (
        stride[3] == 1
        and (blocks == 1 or stride[1] == KV_CACHE_ROW_BYTES)
        and (pages == 1 or stride[0] >= blocks * KV_CACHE_ROW_BYTES)
    )


def _validate_norm_eps(norm_eps):
    if type(norm_eps) not in (int, float) or not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("norm_eps must be a finite positive number")


def _input_specs(tokens):
    return (
        ((tokens, HIDDEN), _FP8),
        ((tokens, HIDDEN // 64, 2), _E8M0),
        ((Q_LORA, HIDDEN), _FP8),
        ((Q_B_OUT, Q_LORA), _FP8),
        ((KV_LORA, HIDDEN), _FP8),
        ((Q_LORA, HIDDEN // 64, 2), _E8M0),
        ((Q_B_OUT, Q_LORA // 64, 2), _E8M0),
        ((KV_LORA, HIDDEN // 64, 2), _E8M0),
        ((Q_LORA,), "bfloat16"),
        ((KV_LORA,), "bfloat16"),
        ((tokens, 1, 1, ROPE_DIM), "float32"),
        ((tokens, 1, 1, ROPE_DIM), "float32"),
        ((tokens,), "int64"),
        (None, _FP8),
    )


def _validate_inputs(arguments, *, require_npu=False):
    import torch

    tensors = tuple(arguments.get(name) for name in INPUT_NAMES)
    x = tensors[0]
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] <= 0:
        raise ValueError("x must have shape [T,5120] with T > 0")
    tokens = int(x.shape[0])
    if require_npu and x.device.type not in ("npu", "privateuseone"):
        raise ValueError("mla_prolog_950 requires an Ascend NPU tensor")
    for name, tensor, (shape, dtype) in zip(INPUT_NAMES, tensors, _input_specs(tokens)):
        allowed = (torch.int32, torch.int64) if name == "cache_index" else (getattr(torch, dtype),)
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in allowed:
            expected = "int32 or int64" if name == "cache_index" else dtype
            raise TypeError(f"{name} must be a {expected} tensor")
        valid_shape = valid_kv_cache_shape(tensor.shape) if shape is None else tuple(tensor.shape) == shape
        if not valid_shape or tensor.device != x.device:
            expected = f"[P,B,1,{KV_CACHE_ROW_BYTES}] with P and B positive" if shape is None else shape
            raise ValueError(f"{name} must have shape {expected} on {x.device}")
        if shape is None:
            if not valid_kv_cache_layout(tensor):
                raise ValueError(
                    "kv_cache must use dense rows with a page stride of at least "
                    f"{KV_CACHE_ROW_BYTES * int(tensor.shape[1])} and row stride {KV_CACHE_ROW_BYTES}"
                )
        elif not tensor.is_contiguous() or tensor.storage_offset():
            raise ValueError(f"{name} must use contiguous ND storage at offset 0")
    if x.device.type in ("npu", "privateuseone"):
        backing = tensors[-1].untyped_storage().data_ptr()
        if any(tensor.untyped_storage().data_ptr() == backing for tensor in tensors[:-1]):
            raise ValueError("cache may not share storage with a read-only input")
    return tensors, tokens


def infer(arguments, layouts):
    """Validate logical metadata; the device values are checked by the runner."""
    norm_eps = arguments.get("norm_eps", DEFAULT_NORM_EPS)
    _validate_norm_eps(norm_eps)
    tensors, tokens = _validate_inputs(arguments)
    if layouts is not None:
        for name in INPUT_NAMES:
            layout = layouts.get(name)
            # TorchNPU labels contiguous 4-D tensors NCHW (format 0), which the
            # framework reports as "unknown"; both it and ND are accepted.
            if layout is not None and layout not in ("ND", "unknown"):
                raise ValueError(f"{name} requires ND physical layout")
    x = tensors[0]
    return Invocation(
        tensors,
        (
            OutputSpec((tokens, Q_HEADS, HEAD_DIM), "bfloat16", x.device),
            OutputSpec((tokens, Q_LORA), _FP8, x.device),
            OutputSpec((tokens, Q_LORA // 32), "float8_e8m0fnu", x.device),
        ),
        {"norm_eps": float(norm_eps)},
        InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    from .entry import _device, _meta

    inputs = ", ".join(("Tensor(a!) " if name == "kv_cache" else "Tensor ") + name for name in INPUT_NAMES)
    schema = f"({inputs}, *, float norm_eps=1e-6, str? backend=None, str? kernel_id=None) -> (Tensor q_out, Tensor qr_out, Tensor descale_qr_out)"
    return (
        AscendCOp(
            "flashinfer::mla_prolog_950",
            schema,
            _device,
            _meta,
            ("kv_cache",),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mla_prolog_950",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    output_names=OUTPUT_NAMES,
    infer=infer,
    public_entry="flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.entry:mla_prolog_950",
    torch_declarations=torch_declarations,
    description=(
        "DeepSeek V4.1 MLA prolog 950: computes MXFP8 QA, KV and QB projections from prequantized "
        "activations with RMSNorm, MXFP8 QR dynamic quantization, interleaved tail RoPE and paged "
        "KV cache updates. Returns BF16 q_out, E4M3FN qr_out and E8M0 descale_qr_out. Valid cache "
        "indices must be unique; negative and out-of-range indices skip the cache write. "
        "Model dimensions are H=5120, R=1280, N=64 and D=512."
    ),
)
