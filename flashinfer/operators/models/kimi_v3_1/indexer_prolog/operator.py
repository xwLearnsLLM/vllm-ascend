"""Logical contract for the Kimi V3.1 indexer prologue.

The operator owns the Kimi-specific MXFP8 projection, LayerNorm/Hadamard,
dynamic quantization, and paged FP8 cache layout. It is therefore exposed only
through ``flashinfer.kimi_v3_1.indexer_prolog``.
"""

from __future__ import annotations

from flashinfer.operators import OperatorDefinition
from flashinfer.operators.definition import Invocation, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "kimi_v3_1.indexer_prolog"
HIDDEN = 7168
KW_WIDTH = 160
Q_LORA = 1536
HEAD_DIM = 128
NUM_HEADS = 32
CACHE_ROWS = 128
MIN_T = 1
MAX_T = 256

INPUT_NAMES = (
    "hidden_states",
    "wk_weights",
    "q_c",
    "q_c_scale",
    "wqb_weights",
    "wqb_weights_scale",
    "ln_w",
    "ln_b",
    "hadamard",
    "k_cache",
    "k_scale_cache",
    "slots",
)
OUTPUT_NAMES = ("q_fp8", "q_scale", "weights")

# Logical and native physical weight views accepted by the CATLASS kernel.
WQB_SHAPES = (
    (NUM_HEADS * HEAD_DIM, Q_LORA),  # logical ND [4096, 1536]
    (Q_LORA, NUM_HEADS * HEAD_DIM),  # transposed NZ view
    (48, 256, 16, 32),  # FRACTAL_NZ forward view
    (128, 96, 16, 32),  # FRACTAL_NZ transposed view
)

TENSOR_SHAPES = (
    ("T", HIDDEN),
    (KW_WIDTH, HIDDEN),
    ("T", Q_LORA),
    ("T", 24, 2),
    ("WQB_ROWS", "WQB_COLS"),
    (24, NUM_HEADS * HEAD_DIM, 2),
    (HEAD_DIM,),
    (HEAD_DIM,),
    (HEAD_DIM, HEAD_DIM),
    ("CACHE_PAGES", CACHE_ROWS, 1, HEAD_DIM),
    ("CACHE_PAGES", CACHE_ROWS, 1, 1),
    ("T",),
    ("Q_ROWS", HEAD_DIM),
    ("Q_ROWS",),
    ("T", NUM_HEADS),
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _weights_dtype(value):
    text = str(value).removeprefix("torch.").lower()
    if text in ("bf16", "bfloat16"):
        return "bfloat16"
    if text in ("fp32", "float32"):
        return "float32"
    raise ValueError("weights_dtype must be 'bfloat16' or 'float32'")


def _output_dtype(value):
    text = str(value).removeprefix("torch.").lower()
    if text in ("fp8", "float8_e4m3fn", "e4m3fn"):
        return "float8_e4m3fn"
    if text == "uint8":
        return "uint8"
    raise ValueError("output_dtype must be 'float8_e4m3fn' or 'uint8'")


def infer(arguments, layouts):
    """Validate metadata and return the logical invocation contract."""
    del layouts
    tensors = tuple(arguments[name] for name in INPUT_NAMES)
    (
        hidden_states,
        _wk_weights,
        _q_c,
        _q_c_scale,
        wqb_weights,
        _wqb_weights_scale,
        _ln_w,
        _ln_b,
        _hadamard,
        k_cache,
        k_scale_cache,
        _slots,
    ) = tensors
    t = int(_shape(hidden_states)[0]) if len(hidden_states.shape) == 2 else -1
    if t < MIN_T or t > MAX_T:
        raise ValueError("hidden_states must have shape [T, 7168] with T in [1, 256]")
    expected = {
        "hidden_states": (t, HIDDEN),
        "wk_weights": (KW_WIDTH, HIDDEN),
        "q_c": (t, Q_LORA),
        "q_c_scale": (t, 24, 2),
        "wqb_weights_scale": (24, NUM_HEADS * HEAD_DIM, 2),
        "ln_w": (HEAD_DIM,),
        "ln_b": (HEAD_DIM,),
        "hadamard": (HEAD_DIM, HEAD_DIM),
        "k_cache": None,
        "k_scale_cache": None,
        "slots": (t,),
    }
    for name, shape in expected.items():
        tensor = arguments[name]
        if shape is not None and _shape(tensor) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {_shape(tensor)}")
    if _shape(wqb_weights) not in WQB_SHAPES:
        raise ValueError(f"wqb_weights must be one of {WQB_SHAPES}, got {_shape(wqb_weights)}")
    if len(k_cache.shape) != 4 or tuple(k_cache.shape[1:]) != (CACHE_ROWS, 1, HEAD_DIM):
        raise ValueError("k_cache must have shape [pages, 128, 1, 128]")
    if len(k_scale_cache.shape) != 4 or tuple(k_scale_cache.shape) != (
        int(k_cache.shape[0]),
        CACHE_ROWS,
        1,
        1,
    ):
        raise ValueError("k_scale_cache must have shape [pages, 128, 1, 1] matching k_cache")
    if int(k_cache.shape[0]) * CACHE_ROWS < t:
        raise ValueError("k_cache has too few slots for T tokens")

    dtypes = {
        "hidden_states": ("bfloat16",),
        "wk_weights": ("bfloat16",),
        "q_c": ("float8_e4m3fn", "uint8"),
        "q_c_scale": ("float8_e8m0fnu", "uint8"),
        "wqb_weights": ("float8_e4m3fn", "uint8"),
        "wqb_weights_scale": ("float8_e8m0fnu", "uint8"),
        "ln_w": ("float32",),
        "ln_b": ("float32",),
        "hadamard": ("bfloat16",),
        "k_cache": ("float8_e4m3fn", "uint8"),
        "k_scale_cache": ("float32",),
        "slots": ("int32",),
    }
    for name, accepted in dtypes.items():
        actual = _dtype(arguments[name])
        if actual not in accepted:
            raise TypeError(f"{name} must have dtype one of {accepted}, got {actual}")

    device = hidden_states.device
    if getattr(device, "type", None) is not None and any(tensor.device != device for tensor in tensors):
        raise ValueError("all indexer_prolog tensors must share one device")

    weights_dtype = _weights_dtype(arguments.get("weights_dtype", "bfloat16"))
    output_dtype = _output_dtype(arguments.get("output_dtype", "float8_e4m3fn"))
    return Invocation(
        inputs=tensors,
        outputs=(
            OutputSpec((t * NUM_HEADS, HEAD_DIM), output_dtype, device),
            OutputSpec((t * NUM_HEADS,), "float32", device),
            OutputSpec((t, 32), weights_dtype, device),
        ),
        attributes={
            "weights_dtype": weights_dtype,
            "output_dtype": output_dtype,
            "wqb_layout": str(arguments.get("wqb_layout", "auto")),
            "validate_slots": bool(arguments.get("validate_slots", False)),
            "synchronize": bool(arguments.get("synchronize", False)),
        },
        inference=InferenceSpec(
            compute_dtype="float32",
            accumulator_dtype="float32",
            fusion_ops=(
                "matmul",
                "layernorm",
                "hadamard",
                "dynamic_quantize",
                "cache_scatter",
            ),
            deterministic=True,
        ),
    )


OPERATOR = OperatorDefinition(
    name="indexer_prolog",
    domain="kimi_v3_1",
    model="kimi_v3_1",
    op=OP,
    schema=(
        "(Tensor hidden_states, Tensor wk_weights, Tensor q_c, Tensor q_c_scale, "
        "Tensor wqb_weights, Tensor wqb_weights_scale, Tensor ln_w, Tensor ln_b, "
        "Tensor hadamard, Tensor k_cache, Tensor k_scale_cache, Tensor slots, "
        "*, str weights_dtype='bfloat16', str output_dtype='float8_e4m3fn', "
        "str wqb_layout='auto', bool validate_slots=False, bool synchronize=False) "
        "-> (Tensor, Tensor, Tensor)"
    ),
    output_names=OUTPUT_NAMES,
    infer=infer,
    tensor_shapes=TENSOR_SHAPES,
    description=(
        "Kimi V3.1 indexer_prolog fused prologue for T in [1,256] on Ascend950: "
        "BF16 hidden projection plus MXFP8 Q projection, Hadamard, Q/K FP8 dynamic "
        "quantization, LayerNorm, weights output and paged FP8 K-cache scatter. "
        "wqb_weights accepts ND or native FRACTAL_NZ layouts; k_cache and "
        "k_scale_cache are updated in place. Outputs are q_fp8, q_scale, and "
        "weights. The entry point is flashinfer.kimi_v3_1.indexer_prolog."
    ),
)
