"""Single-device AddRmsNormMoe with prepacked expert weights."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec, SchemaError

INPUTS = (
    "attention_out",
    "residual_in",
    "norm_gamma",
    "router_weight",
    "expert_gate_up_weight",
    "expert_gate_up_scale",
    "expert_gate_up_assist",
    "expert_down_weight",
    "expert_down_scale",
    "expert_down_assist",
    "shared_gate_up_weight",
    "shared_down_weight",
    "shared_gate_weight",
)
OUTPUTS = ("y", "residual_out")
MIN_EPSILON = 1.401298464324817e-45
MAX_EPSILON = 3.4028234663852886e38
DTYPES = (
    "bfloat16",
    "bfloat16",
    "bfloat16",
    "bfloat16",
    "int32",
    "int64",
    "float32",
    "int32",
    "int64",
    "float32",
    "bfloat16",
    "bfloat16",
    "bfloat16",
    "bfloat16",
    "bfloat16",
)
SHAPES = (
    ("T", "H"),
    ("T", "H"),
    ("H",),
    ("E", "H"),
    ("E", "GU64", "H16", 16, 8),
    ("E", "GU"),
    ("E", "GU"),
    ("E", "H64", "I16", 16, 8),
    ("E", "H"),
    ("E", "H"),
    ("GU", "H"),
    ("H", "I"),
    (1, "H"),
    ("T", "H"),
    ("T", "H"),
)


def infer(arguments, layouts):
    tensors = tuple(arguments[name] for name in INPUTS)
    if any(str(tensor.dtype).removeprefix("torch.") != dtype for tensor, dtype in zip(tensors, DTYPES)):
        raise ValueError("invalid AddRmsNormMoe input dtype")
    if tensors[0].ndim != 2 or tensors[3].ndim != 2 or tensors[11].ndim != 2:
        raise ValueError("attention, router and shared down weights must be matrices")
    t, h = tensors[0].shape
    e, i = tensors[3].shape[0], tensors[11].shape[1]
    top_k, epsilon = arguments["top_k"], arguments["epsilon"]
    if h not in (2048, 4096) or i not in (512, 1024) or e not in (256, 512) or top_k not in (8, 10):
        raise ValueError("unsupported AddRmsNormMoe H, I, E, or top_k")
    if not 1 <= t <= 32768:
        raise ValueError("Torch AddRmsNormMoe requires 1 <= T <= 32768")
    if not math.isfinite(epsilon) or not MIN_EPSILON <= epsilon <= MAX_EPSILON:
        raise ValueError("epsilon must be finite, positive and representable as float32")
    sizes = dict(T=t, H=h, I=i, E=e, GU=2 * i, GU64=2 * i // 64, H16=h // 16, H64=h // 64, I16=i // 16)
    for name, tensor, axes in zip(INPUTS, tensors, SHAPES):
        expected = tuple(sizes[axis] if isinstance(axis, str) else axis for axis in axes)
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} requires shape {expected}")
        if layouts is not None and layouts[name] != "ND":
            raise ValueError(f"{name} requires a contiguous ND carrier")
    return Invocation(
        tensors,
        tuple(OutputSpec((t, h), "bfloat16", tensors[0].device) for _ in OUTPUTS),
        dict(top_k=top_k, epsilon=epsilon),
        InferenceSpec(compute_dtype="bfloat16"),
    )


def validate_values(arguments):
    if arguments.get("out") is not None or arguments["attention_out"].device.type != "npu":
        return

    import torch_npu

    if torch_npu.npu.is_current_stream_capturing():
        raise SchemaError("add_rms_norm_moe: graph replay requires argument out")


OPERATOR = OperatorDefinition(
    name="add_rms_norm_moe",
    domain="fused_moe",
    op="fused_moe.add_rms_norm_moe",
    schema="("
    + ", ".join(f"Tensor {name}" for name in INPUTS)
    + ", int top_k, float epsilon=1e-06) -> (Tensor, Tensor)",
    output_names=OUTPUTS,
    infer=infer,
    validate_values=validate_values,
    tensor_shapes=SHAPES,
    description="Fuse AddRmsNorm, routing, and A8W4 MoE. Expert weights are physical NZ words in ND carriers.",
)
