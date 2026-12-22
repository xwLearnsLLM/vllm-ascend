"""Ascend950 (PR & DT) CATLASS DSL implementation of dense LightningIndexer."""

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5.lightning_indexer.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import run


def _admission(signature):
    for index, layout in enumerate(signature.physical_layouts):
        if layout and layout != "ND":
            return (f"input tensor {index} physical layout {layout} is not supported; requires ND",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/glm_v5/lightning_indexer/Ascend950",
    target_soc="Ascend950",
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
    admission=_admission,
    support=Support(
        dtypes=("float16", "bfloat16", "int32"),
        soc_models=("Ascend950",),
        contiguous=False,
        cases=(
            CapabilityCase(
                name="dense_topk",
                compute_dtypes=("float16", "bfloat16"),
                accumulator_dtypes=("float32",),
                causal_values=(True, False),
            ),
            CapabilityCase(
                name="dense_topk_with_values",
                compute_dtypes=("float16", "bfloat16"),
                accumulator_dtypes=("float32",),
                causal_values=(True, False),
                auxiliary_outputs=("sparse_values",),
            ),
        ),
        specializations=(("tensor_contract", ("supported",)),),
    ),
    constraints=KernelConstraints(
        dtype_signatures=tuple((dtype, dtype, dtype, "int32", dtype) for dtype in ("float16", "bfloat16"))
    ),
)
