"""Engram gate forward semantics shared by backend implementations.

Per token and head the kernel RMS-normalises the hidden state and its key,
takes their weighted dot product, turns it into a gate through a clamped
signed square root and a sigmoid, and adds the gated value to the hidden
state. Normalisation feeds the gate only: the residual carries the raw
hidden state, not a normalised one.

``weight_xk_fused`` is already the product of the hidden and embedding
RMSNorm weights, as its name says; this operator does not fuse it.
``weight_value`` is optional and, when present, both normalises and scales
the value branch.

Upstream reference: deepseek-ai/TileKernels, ``tile_kernels.engram``.
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "deepseek_v4_1.engram_gate_fwd"
INPUT_NAMES = ("hidden_states", "kv", "weight_xk_fused", "weight_value", "image_token_mask")
ATTRIBUTE_NAMES = ("eps", "clamp_value", "save_for_backward")

# The vector core loads 64 contiguous elements per instruction and the kernel
# keeps two accumulators, so a head's hidden size must cover whole pairs.
HIDDEN_MULTIPLE = 128
# TileKernels asserts hc_mult == 4; the kv tensor carries hc_mult keys plus one
# shared value, which is what makes the trailing axis hc_mult + 1.
HEAD_CHUNKS = 4


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    hidden, kv, weight_xk, weight_v, mask = (arguments[name] for name in INPUT_NAMES)
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}
    if len(hidden.shape) != 3:
        raise ValueError("hidden_states must be (num_tokens, hc_mult, hidden_size)")
    tokens, chunks, hidden_size = (int(d) for d in hidden.shape)
    if chunks != HEAD_CHUNKS:
        raise ValueError("engram gate requires hc_mult == %d" % HEAD_CHUNKS)
    if tokens < 0 or hidden_size <= 0 or hidden_size % HIDDEN_MULTIPLE:
        raise ValueError("hidden_size must be a positive multiple of %d" % HIDDEN_MULTIPLE)
    dtype = _dtype(hidden)
    if dtype not in ("bfloat16", "float32"):
        raise ValueError("hidden_states must be bfloat16 or float32")
    if tuple(int(d) for d in kv.shape) != (tokens, chunks + 1, hidden_size):
        raise ValueError("kv must be (num_tokens, hc_mult + 1, hidden_size)")
    if _dtype(kv) != "bfloat16":
        raise ValueError("kv must be bfloat16")
    if tuple(int(d) for d in weight_xk.shape) != (chunks, hidden_size):
        raise ValueError("weight_xk_fused must be (hc_mult, hidden_size)")
    if _dtype(weight_xk) != "float32":
        raise ValueError("weight_xk_fused must be float32; it is the fused hidden x embedding RMSNorm weight")
    if weight_v is not None:
        if tuple(int(d) for d in weight_v.shape) != (hidden_size,):
            raise ValueError("weight_value must be (hidden_size,)")
        if _dtype(weight_v) not in ("bfloat16", "float32"):
            raise ValueError("weight_value must be bfloat16 or float32")
    if mask is not None and (tuple(int(d) for d in mask.shape) != (tokens,) or _dtype(mask) != "bool"):
        raise ValueError("image_token_mask must be a bool tensor of shape (num_tokens,)")
    for name in ("eps", "clamp_value"):
        value = attrs[name]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(name + " must be a finite float")
    if attrs["clamp_value"] < 0:
        raise ValueError("clamp_value is a floor on |normalized_dot| and cannot be negative")
    if type(attrs["save_for_backward"]) is not bool:
        raise ValueError("save_for_backward must be bool")
    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("engram gate requires contiguous ND tensors")

    # Disabled auxiliaries keep their output slot and collapse to a rank-1
    # empty tensor, matching how this repository reports optional outputs.
    # Upstream returns None instead; a typed schema cannot.
    saved = attrs["save_for_backward"]
    per_head = (tokens, chunks) if saved else (0,)
    kv_stats = (tokens, chunks + (weight_v is not None)) if saved else (0,)
    auxiliary = ("dot", "gate_score", "rstd_x", "rstd_kv") if saved else ()
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(tuple(int(d) for d in hidden.shape), dtype, hidden.device),
            OutputSpec(per_head, "float32", hidden.device),
            OutputSpec(per_head, "float32", hidden.device),
            OutputSpec(per_head, "float32", hidden.device),
            OutputSpec(kv_stats, "float32", hidden.device),
        ),
        attrs,
        InferenceSpec(
            compute_dtype=dtype,
            accumulator_dtype="float32",
            auxiliary_outputs=auxiliary,
            features=(
                ("normalization.kind", "rms"),
                ("normalization.affine", True),
                ("activation.kind", "sigmoid"),
                ("activation.clamp", True),
            ),
        ),
    )


OPERATOR = OperatorDefinition(
    name="engram_gate_fwd",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    schema=(
        "(Tensor hidden_states, Tensor kv, Tensor weight_xk_fused, float eps, float clamp_value, *, "
        "Tensor? weight_value=None, Tensor? image_token_mask=None, bool save_for_backward=True) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=("output", "dot", "gate_score", "rstd_x", "rstd_kv"),
    # Only the three mandatory inputs are named here: ``Support.admission``
    # walks this tuple against the call signature, and an absent optional
    # tensor would otherwise read as an incomplete signature.
    tensor_shapes=(("T", "C", "H"), ("T", "C1", "H"), ("C", "H")),
    infer=infer,
    description=(
        "Engram gate forward: RMSNorm-scaled dot product between hidden_states and its key, "
        "turned into a sigmoid gate through a clamped signed square root, applied to the shared "
        "value and added to hidden_states. hc_mult is fixed at 4 and hidden_size must be a "
        "multiple of 128. Image tokens selected by image_token_mask pass through ungated. "
        "dot, gate_score, rstd_x and rstd_kv are empty unless save_for_backward=True; "
        "gate_score excludes the value-norm scale. Not graph capturable."
    ),
)
