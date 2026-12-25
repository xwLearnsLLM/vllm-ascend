"""Chunk-32 fused Kimi Delta Attention (KDA) forward semantics for GLM."""

import math
import struct

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "glm.flash_kda"
DEFAULT_SCALE = 0.08838834764831845
DEFAULT_LOWER_BOUND = -5.0
DEFAULT_EPSILON = 1e-6
MAX_TOKENS = 131072
HEAD_DIM = 128
INPUT_NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "a_log",
    "dt_bias",
    "initial_state",
    "cu_seqlens",
    "checkpoint_offsets",
    "checkpoint_output",
)
ATTRIBUTE_NAMES = (
    "scale",
    "lower_bound",
    "epsilon",
    "state_v_first",
    "output_final_state",
    "use_gate_in_kernel",
    "use_beta_sigmoid_in_kernel",
    "use_qk_l2norm_in_kernel",
    "safe_gate",
    "allow_neg_eigval",
)
FIXED_BOOL_ATTRS = (
    ("use_gate_in_kernel", True),
    ("use_beta_sigmoid_in_kernel", True),
    ("use_qk_l2norm_in_kernel", True),
    ("safe_gate", True),
    ("allow_neg_eigval", False),
)


def _as_f32_bits(value):
    return struct.pack("<f", float(value))


def infer(arguments, layouts):
    (
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        cu_seqlens,
        checkpoint_offsets,
        checkpoint_output,
    ) = (arguments[name] for name in INPUT_NAMES)
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}

    if len(q.shape) != 4:
        raise ValueError("q must have rank 4 with BSND shape [1, T, H, 128]")
    batch, tokens, heads, dim = (int(d) for d in q.shape)
    if batch != 1 or not (1 <= tokens <= MAX_TOKENS) or heads not in (4, 8) or dim != HEAD_DIM:
        raise ValueError("q requires shape [1, T, H, 128] with 1 <= T <= 131072 and H in {4, 8}")

    def _dtype(tensor):
        return str(tensor.dtype).removeprefix("torch.")

    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if _dtype(tensor) != "bfloat16":
            raise ValueError(f"{name} must use bfloat16")
        if tuple(tensor.shape) != (1, tokens, heads, HEAD_DIM):
            raise ValueError(f"{name} must match q shape [1, T, H, 128]")

    if _dtype(g) != "float32" or tuple(g.shape) != (1, tokens, heads, HEAD_DIM):
        raise ValueError("g must be float32 with shape [1, T, H, 128]")
    if _dtype(beta) != "float32" or tuple(beta.shape) != (1, tokens, heads):
        raise ValueError("beta must be float32 with shape [1, T, H]")
    if _dtype(a_log) != "float32" or tuple(a_log.shape) != (heads,):
        raise ValueError("a_log must be float32 with shape [H]")
    if _dtype(dt_bias) != "float32" or tuple(dt_bias.shape) != (heads * HEAD_DIM,):
        raise ValueError("dt_bias must be float32 with shape [H * 128]")

    sequences = 1
    if cu_seqlens is not None:
        if _dtype(cu_seqlens) != "int64" or len(cu_seqlens.shape) != 1:
            raise ValueError("cu_seqlens must be a rank-1 int64 tensor")
        cu_len = int(cu_seqlens.shape[0])
        if cu_len < 2 or cu_len > tokens + 1:
            raise ValueError("cu_seqlens length must be in [2, T + 1]")
        sequences = cu_len - 1

    if initial_state is not None:
        if _dtype(initial_state) != "float32" or tuple(initial_state.shape) != (sequences, heads, HEAD_DIM, HEAD_DIM):
            raise ValueError("initial_state must be float32 with shape [Nseq, H, 128, 128]")

    if (checkpoint_offsets is None) != (checkpoint_output is None):
        raise ValueError("checkpoint_offsets and checkpoint_output must be provided together")
    if checkpoint_offsets is not None:
        if _dtype(checkpoint_offsets) != "int64" or tuple(checkpoint_offsets.shape) != (sequences,):
            raise ValueError("checkpoint_offsets must be int64 with shape [Nseq]")
        if _dtype(checkpoint_output) != "float32" or tuple(checkpoint_output.shape) != (
            sequences,
            heads,
            HEAD_DIM,
            HEAD_DIM,
        ):
            raise ValueError("checkpoint_output must be float32 with shape [Nseq, H, 128, 128]")

    scale = attrs["scale"]
    if (
        type(scale) not in (float, int)
        or not math.isfinite(scale)
        or _as_f32_bits(scale) != _as_f32_bits(DEFAULT_SCALE)
    ):
        raise ValueError("scale currently requires 1 / sqrt(128) (0.08838834764831845)")
    lower_bound = attrs["lower_bound"]
    if (
        type(lower_bound) not in (float, int)
        or not math.isfinite(lower_bound)
        or float(lower_bound) < DEFAULT_LOWER_BOUND
        or float(lower_bound) >= 0.0
    ):
        raise ValueError("lower_bound must be finite in [-5.0, 0.0)")
    epsilon = attrs["epsilon"]
    if (
        type(epsilon) not in (float, int)
        or not math.isfinite(epsilon)
        or _as_f32_bits(epsilon) != _as_f32_bits(DEFAULT_EPSILON)
    ):
        raise ValueError("epsilon currently requires 1e-6")
    for name in ("state_v_first", "output_final_state"):
        if type(attrs[name]) is not bool:
            raise ValueError(f"{name} must be bool")
    for name, expected in FIXED_BOOL_ATTRS:
        if type(attrs[name]) is not bool or attrs[name] is not expected:
            raise ValueError(f"{name} currently requires {expected}")

    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("flash_kda requires contiguous ND tensors")

    final_shape = (sequences, heads, HEAD_DIM, HEAD_DIM) if attrs["output_final_state"] else (0,)
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec((1, tokens, heads, HEAD_DIM), "bfloat16", q.device),
            OutputSpec(final_shape, "float32", q.device),
        ),
        attrs,
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            causal=True,
            auxiliary_outputs=("final_state",) if attrs["output_final_state"] else (),
        ),
    )


def validate_values(arguments):
    """Reject invalid cu_seqlens boundaries and checkpoint_offsets before launching the native kernel."""
    tokens = int(arguments["q"].shape[1])
    cu_seqlens = arguments["cu_seqlens"]
    if cu_seqlens is not None:
        values = cu_seqlens.cpu().tolist()
        if values[0] != 0 or values[-1] != tokens or any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("cu_seqlens must be strictly increasing from 0 to T with positive spans")
        spans = [b - a for a, b in zip(values, values[1:])]
    else:
        spans = [tokens]

    checkpoint_offsets = arguments["checkpoint_offsets"]
    if checkpoint_offsets is not None:
        offsets = checkpoint_offsets.cpu().tolist()
        if len(offsets) != len(spans):
            raise ValueError("checkpoint_offsets length must match sequence count")
        for offset, span in zip(offsets, spans):
            if offset < 0 or offset > span or (offset % 32) != 0:
                raise ValueError("checkpoint_offsets entries must be 0 or a 32-token aligned offset in (0, seq_len]")


OPERATOR = OperatorDefinition(
    name="flash_kda",
    domain="glm",
    model="glm",
    op=OP,
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor a_log, Tensor dt_bias, *, "
        "Tensor? initial_state=None, Tensor? cu_seqlens=None, "
        "Tensor? checkpoint_offsets=None, Tensor? checkpoint_output=None, "
        "float scale=0.08838834764831845, float lower_bound=-5.0, float epsilon=1e-6, "
        "bool state_v_first=False, bool output_final_state=False, "
        "bool use_gate_in_kernel=True, bool use_beta_sigmoid_in_kernel=True, "
        "bool use_qk_l2norm_in_kernel=True, bool safe_gate=True, "
        "bool allow_neg_eigval=False) -> (Tensor, Tensor)"
    ),
    output_names=("attn_out", "final_state"),
    infer=infer,
    validate_values=validate_values,
    description=(
        "Fused chunk-32 Kimi Delta Attention (KDA) forward pass for GLM (B=1, H in {4, 8}, K=V=128) "
        "with in-kernel Q/K L2 normalization, sigmoid beta, safe-gate decay, optional varlen cu_seqlens, "
        "and optional KV/VK recurrent state I/O. Returns (attn_out, final_state); final_state has shape (0,) "
        "unless output_final_state=True. Not graph capturable."
    ),
)
