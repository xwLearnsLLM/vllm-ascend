"""Ascend950 grouped attention epilogue using the CATLASS DSL JIT compiler."""

from flashinfer.operators.models.deepseek_v4_1.mla_epilogue_950.operator import (
    HEAD_DIM,
    HEADS_PER_GROUP,
    N2,
    OPERATOR,
    ROPE_DIM,
)
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    DimRange,
    PythonKernel,
    Support,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassDslMlaEpilogueRunner


_KERNEL_ID = "catlass_dsl/deepseek_v4_1/mla_epilogue_950/Ascend950"
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/operators/models/deepseek_v4_1/test_mla_epilogue_950.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment=("Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post7; CANN 9.3.0; CATLASS Python 2.3.0"),
    strategy="none",
    tensor_metadata=(
        ("x", (96, 64, 512), ("bfloat16",)),
        ("woa", (8192, 4096), ("float8_e4m3fn",)),
        ("wob", (5120, 8192), ("float8_e4m3fn",)),
        ("descale_woa", (8192, 128), ("float8_e8m0fnu",)),
        ("descale_wob", (5120, 256), ("float8_e8m0fnu",)),
        ("rope_sin", (96, 64), ("float32",)),
        ("rope_cos", (96, 64), ("float32",)),
    ),
)


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "T": DimRange(1, 65536),
            "H": DimRange(HEADS_PER_GROUP, 8 * HEADS_PER_GROUP, HEADS_PER_GROUP),
            "D": DimRange(HEAD_DIM, HEAD_DIM),
            "ROPE": DimRange(ROPE_DIM, ROPE_DIM),
            "N2": DimRange(N2, N2),
        },
        dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "float32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="inverse_rope_mxfp8_projections",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
            ),
        ),
        contiguous=True,
    ),
    constraints=KernelConstraints(
        dtype_signatures=(
            (
                "bfloat16",
                "float8_e4m3fn",
                "float8_e4m3fn",
                "float8_e8m0fnu",
                "float8_e8m0fnu",
                "float32",
                "float32",
                "bfloat16",
            ),
        )
    ),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
    source=PythonKernel(file="mla_epilogue_950.py", language="catlass_dsl"),
    runner_factory=CatlassDslMlaEpilogueRunner,
)
