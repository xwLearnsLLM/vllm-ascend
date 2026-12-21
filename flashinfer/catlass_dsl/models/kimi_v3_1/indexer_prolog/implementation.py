"""CATLASS Python DSL implementation for kimi_v3_1.indexer_prolog."""

from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    DimRange,
    PythonKernel,
    Support,
)
from flashinfer.operators.models.kimi_v3_1.indexer_prolog.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import CatlassDslIndexerPrologRunner

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/kimi_v3_1/indexer_prolog/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={"T": DimRange(1, 256)},
        dtypes=(
            "bfloat16",
            "float32",
            "float8_e4m3fn",
            "float8_e8m0fnu",
            "int32",
            "uint8",
        ),
        soc_models=("Ascend950",),
        physical_layouts=("ND", "NZ"),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=False,
        cases=(
            CapabilityCase(
                name="a5_bf16_fp8_chain",
                compute_dtypes=("float32",),
                accumulator_dtypes=("float32",),
                fusion_ops=(
                    "matmul",
                    "layernorm",
                    "hadamard",
                    "dynamic_quantize",
                    "cache_scatter",
                ),
                supports_deterministic=True,
            ),
        ),
    ),
    constraints=KernelConstraints(
        supported_socs=("Ascend950",),
        deterministic=True,
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslIndexerPrologRunner,
)
