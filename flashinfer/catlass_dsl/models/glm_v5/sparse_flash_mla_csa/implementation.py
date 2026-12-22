"""Ascend950 CSA using the CATLASS DSL compiler."""

from flashinfer.operators.models.glm_v5.sparse_flash_mla_csa.operator import (
    DTYPE_SIGNATURES,
    OPERATOR,
    VARLEN_DTYPE_SIGNATURES,
)
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import run


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/glm_v5/sparse_flash_mla_csa/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dtypes=("bfloat16", "int32", "float32", "none"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=tuple(
            CapabilityCase(
                name="bf16_causal_lse" if lse else "bf16_causal",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                causal_values=(True,),
                auxiliary_outputs=("softmax_lse",) if lse else (),
            )
            for lse in (False, True)
        ),
        contiguous=True,
    ),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES + VARLEN_DTYPE_SIGNATURES),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
)
