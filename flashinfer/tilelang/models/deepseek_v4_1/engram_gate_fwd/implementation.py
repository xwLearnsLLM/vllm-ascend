"""Ascend950 engram gate forward, compiled from TileLang at call time."""

from flashinfer.operators.author_api import DimRange, PythonKernel, Support, TileLangImplementation
from flashinfer.operators.models.deepseek_v4_1.engram_gate_fwd.operator import HEAD_CHUNKS, HIDDEN_MULTIPLE, OPERATOR
from flashinfer.runtime import CapabilityCase, FeatureConstraint

from .runner import TileLangEngramGateRunner

# The semantics the operator reports for every call. They are constant here:
# the kernel has one normalisation and one activation, and no variant selects
# anything else.
SEMANTICS = dict(
    compute_dtypes=("bfloat16", "float32"),
    accumulator_dtypes=("float32",),
    features=(
        FeatureConstraint("normalization.kind", ("rms",)),
        FeatureConstraint("normalization.affine", (True,)),
        FeatureConstraint("activation.kind", ("sigmoid",)),
        FeatureConstraint("activation.clamp", (True,)),
    ),
)

IMPLEMENTATION = TileLangImplementation(
    operator=OPERATOR,
    kernel_id="tilelang/deepseek/engram_gate_fwd/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={
            # hc_mult is fixed by the kernel, not merely preferred: it asserts
            # hc_mult == 4 and derives its head grouping from that.
            "C": DimRange(HEAD_CHUNKS, HEAD_CHUNKS),
            # 64 elements per vector instruction, two accumulators per head.
            "H": DimRange(HIDDEN_MULTIPLE, 8192, HIDDEN_MULTIPLE),
        },
        # Inputs, outputs and the mask, plus "none": that is how the framework
        # spells the dtype of an optional tensor the caller left out.
        dtypes=("bfloat16", "float32", "bool", "none"),
        soc_models=("Ascend950",),
        contiguous=True,
        # auxiliary_outputs is matched exactly, not as a set to choose from, so
        # the two values save_for_backward produces need a case each.
        cases=(
            CapabilityCase(
                name="gate_with_backward_statistics",
                auxiliary_outputs=("dot", "gate_score", "rstd_x", "rstd_kv"),
                **SEMANTICS,
            ),
            CapabilityCase(name="gate_forward_only", **SEMANTICS),
        ),
    ),
    source=PythonKernel(language="tilelang"),
    runner_factory=TileLangEngramGateRunner,
)
