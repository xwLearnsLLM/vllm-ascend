"""Explicit Ascend950 admission for the imported Kimi implementation."""

from flashinfer.operators.models.kimi_v3_1.kv_quant_sparse_flash_attention.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.runtime import KernelConstraints
from .api import run


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/kimi_v3_1/kv_quant_sparse_flash_attention/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "H": DimRange(6, 96),
            "Q": DimRange(576, 576),
            "S": DimRange(128, 128),
            "N": DimRange(1, 1),
            "D": DimRange(656, 656),
            "K": DimRange(2048, 2048),
            "B": DimRange(1, 64),
            "W": DimRange(8, 8192),
            "P": DimRange(1, 524288),
        },
        dtypes=("bfloat16", "float16", "float8_e4m3fn", "int32"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    constraints=KernelConstraints(
        dtype_signatures=tuple((q, "float8_e4m3fn") + ("int32",) * 4 for q in ("bfloat16", "float16"))
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
)
