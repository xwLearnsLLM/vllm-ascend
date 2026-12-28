"""Arch22 (Ascend910B / Ascend910C) Ascend C declaration for GLM V5 INT8 QSMLA."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm_v5.mixed_quant_sparse_flash_mla.operator import (
    DEFAULT_SOFTMAX_SCALE,
    INT8_KV_QUANTIZATION,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import admission, make_runner

_MAX_I32 = 2**31 - 1
_MAX_PAGES = (1 << 25) - 1

LOGICAL_DTYPE_SIGNATURES = tuple(
    ("bfloat16", "int8", "int8") + ("int32",) * 5 + (offsets, "bfloat16", "float32") for offsets in ("none", "int32")
)

NATIVE_TENSORS = (
    TensorParameter("query", "input", "bfloat16", ("Tokens", "Heads", 576)),
    TensorParameter("ori_kv", "input", "int8", ("OriPages", 128, 1, 656)),
    TensorParameter("cmp_kv", "input", "int8", ("CmpPages", 128, 1, 656)),
    TensorParameter("ori_block_table", "input", "int32", ("Batch", "OriWidth")),
    TensorParameter("cmp_block_table", "input", "int32", ("Batch", "CmpWidth")),
    TensorParameter(
        "cmp_sparse_indices",
        "input",
        "int32",
        ("Tokens", 2048),
        shape_alternatives=(("Tokens", 1, 2048),),
    ),
    TensorParameter("ori_lengths", "input", "int32", ("Batch",)),
    TensorParameter("cmp_lengths", "input", "int32", ("Batch",)),
    TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",)),
    TensorParameter("attention_out", "output", "bfloat16", ("Tokens", "Heads", 512)),
    TensorParameter(
        "softmax_lse",
        "output",
        "float32",
        (1,),
        shape_alternatives=((1, "Tokens", "Heads"),),
    ),
)

NATIVE_DTYPE_SIGNATURES = (
    ("bfloat16", "int8", "int8", "int32", "int32", "int32", "int32", "int32", "int32", "bfloat16", "float32"),
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "int8", "int32", "float32", "none"),
        cases=tuple(
            CapabilityCase(
                name=name,
                dtype_signatures=LOGICAL_DTYPE_SIGNATURES,
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                kv_cache_types=("paged",),
                sparse_formats=("token_sparse",),
                causal_values=(True,),
                sliding_window_values=(True,),
                quantization=((1, INT8_KV_QUANTIZATION), (2, INT8_KV_QUANTIZATION)),
                auxiliary_outputs=aux,
            )
            for name, aux in (("attention_int8", ()), ("attention_int8_lse", ("softmax_lse",)))
        ),
    ),
    build=BuildConfig(
        device="op_kernel/mixed_quant_sparse_flash_mla.cpp",
        host=("op_host/mixed_quant_sparse_flash_mla_def.cpp",),
        op_type="FiMixedQuantSparseFlashMla",
        tiling="TilingFiMixedQuantSparseFlashMla",
        device_entry="fi_mixed_quant_sparse_flash_mla",
        task_type="aic_aiv",
        sync_policy="cross_core_flags",
        compile_options=(
            "--cce-auto-sync=off",
            "-Wno-deprecated-declarations",
            "-mllvm",
            "-cce-vf-remove-membar=false",
            "-mllvm",
            "-cce-aicore-hoist-movemask=false",
        ),
        launch_abi="aclnn.glm_v5.mixed_quant_sparse_flash_mla.v1",
        package_vendor="flashinfer_glm_v5_qsmla",
        recipe_id="glm_v5_mixed_quant_sparse_flash_mla",
    ),
    binding=NativeBinding(
        tensors=NATIVE_TENSORS,
        dimensions=(
            ShapeConstraint("Tokens", 1, _MAX_I32),
            ShapeConstraint("Heads", 4, 64),
            ShapeConstraint("OriPages", 1, _MAX_PAGES),
            ShapeConstraint("CmpPages", 1, _MAX_PAGES),
            ShapeConstraint("Batch", 1, _MAX_I32),
            ShapeConstraint("BatchPlusOne", 2, _MAX_I32),
            ShapeConstraint("OriWidth", 1, 8192),
            ShapeConstraint("CmpWidth", 1, 8192),
        ),
        dtype_signatures=NATIVE_DTYPE_SIGNATURES,
        attributes=(
            AttributeParameter("return_softmax_lse", "bool", False),
            AttributeParameter(
                "softmax_scale",
                "float64",
                DEFAULT_SOFTMAX_SCALE,
                -3.4028234663852886e38,
                3.4028234663852886e38,
            ),
        ),
    ),
    runner_factory=make_runner,
    admission=admission,
    workspace_bound=3 * 1024**3,
    allow_jit_fallback=False,
)


def _declare_graph_replay(implementation):
    native = implementation.native
    environment = "Ascend910B3, CANN 9.2.0, torch_npu 2.12.0"
    if native.target_soc == "Ascend910C":
        environment += " (shared arch22 implementation, Ascend910C replay not run)"
    metadata = dict(native.descriptor_metadata or {})
    metadata.update(
        graph_capability=GraphCapability.CAPTURE_SAFE,
        graph_replay=GraphReplaySpec(
            validated_kernel_id=implementation.kernel_id,
            validation_tests=(
                "tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py"
                "::test_arch22_capture_replays_new_values",
            ),
            validated_environment=environment,
            strategy="none",
        ),
    )
    object.__setattr__(implementation, "native", replace(native, descriptor_metadata=metadata))


for _implementation in IMPLEMENTATIONS:
    _declare_graph_replay(_implementation)

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind
