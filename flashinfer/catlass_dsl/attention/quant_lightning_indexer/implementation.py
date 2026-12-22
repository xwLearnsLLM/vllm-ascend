"""Ascend950 unified MXFP8 quantized lightning indexer via CATLASS DSL."""

from flashinfer.operators.attention.quant_lightning_indexer.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.schema import GraphCapability

from .runner import CatlassDslQuantLightningIndexerRunner

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/quant_lightning_indexer/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dtypes=(
            "float8_e4m3fn",
            "float8_e8m0fnu",
            "bfloat16",
            "float32",
            "int32",
            "none",
        ),
        soc_models=("Ascend950",),
        contiguous=False,
        cases=(
            CapabilityCase(
                name="mxfp8",
                compute_dtypes=("float8_e4m3fn",),
                accumulator_dtypes=("float32",),
            ),
        ),
    ),
    source=PythonKernel(file="kernels/fused_score_topk.py", language="catlass_dsl"),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    runner_factory=CatlassDslQuantLightningIndexerRunner,
)
