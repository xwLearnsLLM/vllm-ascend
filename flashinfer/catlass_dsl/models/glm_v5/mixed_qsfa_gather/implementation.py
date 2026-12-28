"""Register the Ascend950 CATLASS DSL fused gather + QSFA implementation."""

from itertools import product

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5.mixed_qsfa_gather.operator import (
    KV_QUANTIZATION,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints

from .runner import Runner

KERNEL_ID = "catlass_dsl/glm_v5/mixed_qsfa_gather/Ascend950"
DTYPE_SIGNATURES = tuple(
    ("bfloat16", "uint8", "int32", "int32", host_dtype, counts_dtype, "bfloat16")
    for host_dtype, counts_dtype in product(("none", "uint8"), ("none", "int32"))
)

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    graph_capability=GraphCapability.CAPTURE_SAFE,
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=Runner,
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("bfloat16", "uint8", "int32", "none"),
        contiguous=True,
        cases=(
            CapabilityCase(
                name="gather_attention",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                kv_cache_types=("paged",),
                sparse_formats=("token_sparse",),
                causal_values=(False, True),
                quantization=((1, KV_QUANTIZATION),),
            ),
        ),
    ),
)
