# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""DeepSeek Compressor logical operator semantics shared by every backend.

Compresses hidden states along the token dimension by projecting each token
through ``wkv`` and ``wgate``, taking a per-channel softmax over groups of
``cmp_ratio`` tokens, pooling the projected KV values, applying the fused
RMSNorm, and optionally overlapping/persisting per-slot state in
``state_cache``.

``softmax_score`` and ``kv`` carry the FP32 intermediates used when
``grad_enabled=True``. They are allocated with their declared shape in every
call but are only numerically meaningful when gradients are enabled.

The Ascend950 CATLASS DSL implementation binds this definition.
``state_cache`` is updated in place; the public entry is the handwritten facade
in the parent package (``public_entry`` and ``torch_declarations``), so there
is no generated ``schema=`` here.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "deepseek_v4_1.compressor"
INPUT_NAMES = (
    "x",
    "wkv",
    "wgate",
    "state_cache",
    "norm_weight",
    "ape",
    "state_block_table",
    "cu_seqlens",
    "seqused",
    "start_pos",
)
OUTPUT_NAMES = ("cmp_kv", "softmax_score", "kv")
ATTRIBUTE_NAMES = ("cmp_ratio", "coff", "cache_mode", "grad_enabled")

CMP_RATIOS = (2, 4, 8, 16, 32, 64, 128)
COFF_VALUES = (1, 2)
CACHE_MODES = (1, 2)
HEAD_DIM_VALUES = (128, 512)
MIN_HIDDEN_SIZE = 1024
MAX_HIDDEN_SIZE = 10240
HIDDEN_ALIGNMENT = 512
MIN_BLOCK_SIZE = 1
MAX_BLOCK_SIZE = 1024


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _require_int(name, value, allowed):
    if type(value) is not int or value not in allowed:
        allowed_text = ", ".join(str(item) for item in allowed)
        raise ValueError("%s must be one of {%s}" % (name, allowed_text))
    return value


def _require_optional_tensor(name, tensor, shape, dtype):
    if tensor is None:
        return
    if _shape(tensor) != shape:
        raise ValueError("%s must have shape %s" % (name, shape))
    if _dtype(tensor) != dtype:
        raise ValueError("%s requires %s" % (name, dtype))


def _require_contiguous(name, tensor):
    """Only ``state_cache`` may be non-contiguous (first axis); every other
    operand is bound as a flat buffer without a copy.
    """
    if not tensor.is_contiguous():
        raise ValueError(
            "%s must be contiguous; got shape %s with strides %s (only state_cache may be "
            "non-contiguous, on its first axis)" % (name, _shape(tensor), tuple(int(s) for s in tensor.stride()))
        )


def infer(arguments, layouts):
    x = arguments["x"]
    wkv = arguments["wkv"]
    wgate = arguments["wgate"]
    state_cache = arguments["state_cache"]
    norm_weight = arguments["norm_weight"]
    ape = arguments["ape"]
    state_block_table = arguments["state_block_table"]
    cu_seqlens = arguments["cu_seqlens"]
    seqused = arguments["seqused"]
    start_pos = arguments["start_pos"]

    cmp_ratio = _require_int("cmp_ratio", arguments["cmp_ratio"], CMP_RATIOS)
    coff = _require_int("coff", arguments.get("coff", 1), COFF_VALUES)
    cache_mode = _require_int("cache_mode", arguments.get("cache_mode", 1), CACHE_MODES)
    grad_enabled = arguments.get("grad_enabled", False)
    if type(grad_enabled) is not bool:
        raise ValueError("grad_enabled must be bool")
    if cache_mode == 2 and coff != 1:
        raise ValueError("cache_mode=2 (ring buffer) requires coff=1")

    if len(_shape(x)) not in (2, 3):
        raise ValueError("x must have shape [B,S,H] or [T,H]")
    hidden = _shape(x)[-1]
    if hidden < MIN_HIDDEN_SIZE or hidden > MAX_HIDDEN_SIZE or hidden % HIDDEN_ALIGNMENT:
        raise ValueError(
            "x hidden size must be in [%d,%d] and aligned to %d" % (MIN_HIDDEN_SIZE, MAX_HIDDEN_SIZE, HIDDEN_ALIGNMENT)
        )
    x_dtype = _dtype(x)
    if x_dtype not in ("bfloat16", "float16"):
        raise ValueError("x must be bfloat16 or float16")
    if len(_shape(wkv)) != 2 or len(_shape(wgate)) != 2:
        raise ValueError("wkv and wgate must be rank-2 [coff*D,H]")
    if _shape(wkv) != _shape(wgate):
        raise ValueError("wkv and wgate must share their shape")
    if _dtype(wkv) != x_dtype or _dtype(wgate) != x_dtype:
        raise ValueError("wkv and wgate must share the x dtype")
    if _shape(wkv)[1] != hidden:
        raise ValueError("wkv and wgate hidden dimension must equal x hidden size")
    if _shape(wkv)[0] % coff:
        raise ValueError("wkv dim 0 must be divisible by coff")
    head_dim = _shape(wkv)[0] // coff
    if head_dim not in HEAD_DIM_VALUES:
        raise ValueError("wkv dim 0 / coff must be 128 or 512")
    coff_dim = coff * head_dim
    if _shape(norm_weight) != (head_dim,):
        raise ValueError("norm_weight must have shape [D]")
    if _dtype(norm_weight) != x_dtype:
        raise ValueError("norm_weight must share the x dtype")

    if len(_shape(state_cache)) != 3:
        raise ValueError("state_cache must have shape [blocks, block_size, 2*coff*D]")
    blocks, block_size, cache_dim = _shape(state_cache)
    if blocks < 1:
        raise ValueError("state_cache dim 0 must be positive")
    if block_size < MIN_BLOCK_SIZE or block_size > MAX_BLOCK_SIZE:
        raise ValueError("state_cache dim 1 must be in [%d,%d]" % (MIN_BLOCK_SIZE, MAX_BLOCK_SIZE))
    if cache_dim != 2 * coff_dim:
        raise ValueError("state_cache dim 2 must equal 2*coff*D")
    if _dtype(state_cache) != "float32":
        raise ValueError("state_cache must be float32")
    strides = tuple(int(stride) for stride in state_cache.stride())
    contiguous_stride0 = block_size * cache_dim
    if strides[1:] != (cache_dim, 1):
        raise ValueError("state_cache may only be non-contiguous on axis 0")
    if strides[0] < contiguous_stride0:
        raise ValueError("state_cache stride 0 must be at least %d" % contiguous_stride0)

    _require_optional_tensor("ape", ape, (cmp_ratio, coff_dim), "float32")

    if len(_shape(x)) == 3:
        batch_size, seq_len, _ = _shape(x)
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens must be omitted for [B,S,H] input")
        compressed = (seq_len + cmp_ratio - 1) // cmp_ratio if seq_len else 0
        cmp_shape = (batch_size, compressed, head_dim)
        aux_shape = (batch_size, compressed, coff * cmp_ratio, head_dim)
    else:
        tokens, _ = _shape(x)
        if cu_seqlens is None:
            raise ValueError("cu_seqlens is required for [T,H] input")
        if len(_shape(cu_seqlens)) != 1 or _shape(cu_seqlens)[0] < 1:
            raise ValueError("cu_seqlens must have shape [B+1] with B >= 0")
        if _dtype(cu_seqlens) != "int32":
            raise ValueError("cu_seqlens must be int32")
        batch_size = _shape(cu_seqlens)[0] - 1
        compressed = min(tokens, tokens // cmp_ratio + batch_size)
        token_aligned = cmp_ratio == 2 and coff == 1 and cache_mode == 2 and not grad_enabled
        cmp_shape = (tokens if token_aligned else compressed, head_dim)
        aux_shape = (compressed, coff * cmp_ratio, head_dim)

    if state_block_table is None:
        raise ValueError("state_block_table is required")
    block_table_shape = _shape(state_block_table)
    if _dtype(state_block_table) != "int32":
        raise ValueError("state_block_table must be int32")
    if cache_mode == 2:
        if len(block_table_shape) != 1 or block_table_shape[0] != batch_size:
            raise ValueError("state_block_table must have shape [B] for cache_mode=2")
        if blocks < batch_size:
            raise ValueError("state_cache dim 0 must be at least the batch size for cache_mode=2")
    else:
        if len(block_table_shape) != 2 or block_table_shape[0] != batch_size or block_table_shape[1] < 1:
            raise ValueError("state_block_table must have shape [B,maxBlockNumPerBatch] for cache_mode=1")

    if seqused is not None:
        _require_optional_tensor("seqused", seqused, (batch_size,), "int32")
    if start_pos is not None:
        _require_optional_tensor("start_pos", start_pos, (batch_size,), "int32")

    # Every backend binds every operand as a flat view and never copies on the
    # host: only state_cache may be non-contiguous (first axis, checked above).
    for name in ("x", "wkv", "wgate", "norm_weight", "state_block_table"):
        _require_contiguous(name, arguments[name])
    for name in ("ape", "cu_seqlens", "seqused", "start_pos"):
        if arguments[name] is not None:
            _require_contiguous(name, arguments[name])

    if layouts is not None:
        for name, layout in layouts.items():
            if name == "state_cache":
                if layout not in ("ND", "strided"):
                    raise ValueError("state_cache requires ND physical layout")
            elif layout != "ND":
                raise ValueError(name + " requires ND physical layout")

    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(cmp_shape, x_dtype, x.device),
            OutputSpec(aux_shape, "float32", x.device),
            OutputSpec(aux_shape, "float32", x.device),
        ),
        {
            "cmp_ratio": cmp_ratio,
            "coff": coff,
            "cache_mode": cache_mode,
            "state_cache_stride_dim0": strides[0],
            "grad_enabled": grad_enabled,
        },
        InferenceSpec(compute_dtype=x_dtype, accumulator_dtype="float32"),
    )


def validate_values(arguments):
    """Validate optional control tensor values when they live on the host.

    The kernel rejects out-of-range control values before using them as
    addresses. Reading NPU control tensors here would force a device sync on
    every call, so the same lightweight value check as the migrated op is only
    applied to CPU tensors.
    """

    for name in ("cu_seqlens", "seqused", "start_pos"):
        value = arguments.get(name)
        if value is not None and getattr(value.device, "type", None) == "cpu":
            if value.numel() and bool((value < 0).any()):
                raise ValueError(name + " must be nonnegative")
    prefix = arguments.get("cu_seqlens")
    if prefix is not None and getattr(prefix.device, "type", None) == "cpu" and prefix.numel():
        values = prefix.tolist()
        if values[0] != 0 or any(a > b for a, b in zip(values, values[1:])):
            raise ValueError("cu_seqlens must be a nondecreasing prefix starting at 0")
    state_cache = arguments["state_cache"]
    # Only the trailing axes have to be contiguous: a view that is strided on
    # axis 0 alone (stride(1) == dim 2, stride(2) == 1) is legal.
    strides = tuple(int(stride) for stride in state_cache.stride())
    if strides[1:] != (state_cache.shape[2], 1):
        raise ValueError("state_cache may only be non-contiguous on axis 0")


def torch_declarations():
    from flashinfer.operators.models.deepseek_v4_1 import compressor as facade

    return facade.torch_declarations()


OPERATOR = OperatorDefinition(
    name="compressor",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    public_entry="flashinfer.operators.models.deepseek_v4_1.compressor:compressor",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    description=(
        "DeepSeek Compressor: projects hidden states through wkv and wgate, takes a "
        "per-channel softmax over cmp_ratio tokens, pools the KV projection, applies "
        "fused FP32 RMSNorm (eps=1e-6) across the complete compressed head dimension "
        "and updates state_cache in place. Returns cmp_kv plus FP32 softmax_score and "
        "kv intermediates that are meaningful when grad_enabled=True. Supports "
        "[B,S,H] and [T,H] layouts, BF16/FP16 hidden states, D=128 or 512, coff=1 or 2, "
        "linear (cache_mode=1) and ring (cache_mode=2, coff=1 only) state caches, "
        "optional ape, and token-aligned [T,D] cmp_kv output for TH ring inference "
        "with cmp_ratio=2, coff=1 and grad_enabled=False (invalid rows zeroed). "
        "Implemented for Ascend950 (CATLASS DSL); the implementation is NPUGraph "
        "capture safe."
    ),
)
