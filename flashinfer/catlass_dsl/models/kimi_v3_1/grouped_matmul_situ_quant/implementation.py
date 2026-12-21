"""Ascend950 CATLASS DSL implementation of W13 grouped GEMM with SiTU."""

from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.operators.models.kimi_v3_1.grouped_matmul_situ_quant.operator import FUSION, OPERATOR
from flashinfer.runtime import CapabilityCase

from .runner import run

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/kimi_v3_1/grouped_matmul_situ_quant/Ascend950",
    target_soc="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        # Supported dtype set. The operator validates each A8W4 argument separately.
        dtypes=("float8_e4m3fn", "float4_e2m1fn_x2", "float8_e8m0fnu", "uint8", "int8", "int64"),
        dimensions={"M": DimRange(1, 4096), "K": DimRange(3584, 3584)},
        cases=(CapabilityCase(name="w13_situ_mxfp8", fusion_ops=FUSION, auxiliary_outputs=("output_scale",)),),
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
)
