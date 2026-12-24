"""Register the Ascend950 CATLASS DSL QSMLA implementation with FlashInfer."""

from itertools import product

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5._kv_layout import paged_kv_admission
from flashinfer.operators.models.glm_v5.mixed_quant_sparse_flash_mla.operator import (
    KV_DTYPES,
    KV_QUANTIZATION,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import Runner

KERNEL_ID = "catlass_dsl/glm_v5/mixed_quant_sparse_flash_mla/Ascend950"

DTYPE_SIGNATURES = tuple(
    ("bfloat16", ori, cmp) + ("int32",) * 5 + (offsets, "bfloat16", "float32")
    for ori, cmp, offsets in product(KV_DTYPES, KV_DTYPES, ("none", "int32"))
)

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=(
            "tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py::test_capture_replays_new_values",
            "tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py::test_npugraph_ex_reuses_capture",
        ),
        validated_environment="Ascend950DT_9582, CANN 9.3.0.P257, torch_npu 2.14.0, ascend-catlass 2.3.0",
        strategy="none",
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=Runner,
    admission=paged_kv_admission,
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("bfloat16", "uint8", "float8_e4m3fn", "int32", "float32", "none"),
        cases=tuple(
            CapabilityCase(
                name=name,
                dtype_signatures=DTYPE_SIGNATURES,
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                kv_cache_types=("paged",),
                sparse_formats=("token_sparse",),
                causal_values=(True,),
                sliding_window_values=(True,),
                quantization=((1, KV_QUANTIZATION), (2, KV_QUANTIZATION)),
                auxiliary_outputs=aux,
            )
            for name, aux in (("attention", ()), ("attention_lse", ("softmax_lse",)))
        ),
    ),
)
