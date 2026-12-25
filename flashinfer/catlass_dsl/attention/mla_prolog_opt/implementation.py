"""Ascend950 MXFP8 MLA Prolog using the CATLASS DSL JIT compiler."""

from flashinfer.operators.attention.mla_prolog_opt.operator import DTYPE_SIGNATURES, OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import MlaPrologRunner


_KERNEL_ID = "catlass_dsl/attention/mla_prolog_opt/Ascend950"

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=_KERNEL_ID,
        validation_tests=("tests/operators/test_mla_prolog_opt_graph.py::test_capture_replays_new_values",),
        validated_environment="Ascend950, TorchNPU NPUGraph, TASK_QUEUE_ENABLE=1",
        strategy="none",
    ),
    target_soc="Ascend950",
    support=Support(soc_models=("Ascend950",), dtype_signatures=DTYPE_SIGNATURES),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=MlaPrologRunner,
)
