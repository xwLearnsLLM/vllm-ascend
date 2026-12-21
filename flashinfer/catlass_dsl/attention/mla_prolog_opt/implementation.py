"""Ascend950 MXFP8 MLA Prolog using the CATLASS DSL JIT compiler."""

from flashinfer.operators.attention.mla_prolog_opt.operator import DTYPE_SIGNATURES, OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import KernelConstraints

from .runner import MlaPrologRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/mla_prolog_opt/Ascend950",
    target_soc="Ascend950",
    support=Support(soc_models=("Ascend950",), dtype_signatures=DTYPE_SIGNATURES),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=MlaPrologRunner,
)
