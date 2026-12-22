"""A2/A3 AICPU build and native ABI for V6 paged INT8 metadata."""

from dataclasses import replace

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.quant_flash_attn_metadata.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

MAIN = "csrc/kernels/attention/quant_flash_attn"

_IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    support=Support(soc_models=ARCH22_SOCS, dtypes=("int32", "none")),
    binding=NativeBinding(
        tensors=(
            TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",), optional=True),
            TensorParameter("cu_seqlens_kv", "input", "int32", ("BatchPlusOne",), optional=True),
            TensorParameter("seqused_q", "input", "int32", ("Batch",), optional=True),
            TensorParameter("seqused_kv", "input", "int32", ("Batch",), optional=True),
            TensorParameter("metadata", "output", "int32", (2, 4096)),
        ),
        dimensions=(ShapeConstraint("BatchPlusOne", 2, 257), ShapeConstraint("Batch", 1, 256)),
        attributes=(
            AttributeParameter("batch_size", "int64", 1, 1, 256),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, 2**31 - 1),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1, 2**31 - 1),
            AttributeParameter("num_heads_q", "int64", 1, 1, 2**31 - 1),
            AttributeParameter("num_heads_kv", "int64", 1, 1, 2**31 - 1),
            AttributeParameter("head_dim", "int64", 128, 1, 256),
            AttributeParameter("head_dim_v", "int64", 128, 1, 256),
            AttributeParameter("quant_mode", "int64", 12, 12, 12),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("win_left", "int64", -1, -1, -1),
            AttributeParameter("win_right", "int64", -1, -1, -1),
            AttributeParameter("layout_q", "string", "TND"),
            AttributeParameter("layout_q_descale", "string", "NT"),
            AttributeParameter("layout_kv", "string", "PA_BBND"),
            AttributeParameter("layout_out", "string", "TND"),
            AttributeParameter("is_grad_enabled", "bool", False),
        ),
    ),
    build=BuildConfig(
        device="op_kernel_aicpu/arch22/quant_flash_attn_metadata_aicpu.cpp",
        host=("op_host/arch22/aclnn_quant_flash_attn_metadata.cpp",),
        op_type="FiQuantFlashAttnMetadata",
        tiling=None,
        tiling_mode="none",
        device_entry="RunCpuKernel",
        task_type="aicpu",
        sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host"),
        cmake="CMakeLists.txt",
        shared_headers=(
            "csrc/kernels/attention/common/op_kernel/aicpu_common.h",
            f"{MAIN}/op_host/arch22/quant_flash_attn_tiling_a8c8.h",
            f"{MAIN}/op_kernel/arch22/quant_flash_attn_metadata_paged.h",
            f"{MAIN}/op_kernel/arch22/quant_flash_attn_tiling_data_int8.h",
        ),
    ),
)


def _with_arch22_graph_replay(implementations):
    """Declare the A2/A3 AICPU metadata kernels graph-safe with bound evidence."""
    result = []
    for implementation in implementations:
        if implementation.native.target_soc in {"Ascend910B", "Ascend910C"}:
            validated_environment = {
                "Ascend910B": "Ascend910B, CANN 9.2.0, torch_npu 2.7.1.post4",
                "Ascend910C": ("Ascend910C, CANN 9.2.0-beta.1, torch_npu 2.10.0.post7"),
            }[implementation.native.target_soc]
            metadata = dict(implementation.native.descriptor_metadata or {})
            metadata.update(
                graph_capability=GraphCapability.CAPTURE_SAFE,
                graph_replay=GraphReplaySpec(
                    validated_kernel_id=implementation.kernel_id,
                    validation_tests=("tests/operators/test_quant_flash_attn_metadata.py",),
                    validated_environment=validated_environment,
                    strategy="none",
                ),
            )
            object.__setattr__(
                implementation,
                "native",
                replace(implementation.native, descriptor_metadata=metadata),
            )
        result.append(implementation)
    return tuple(result)


IMPLEMENTATIONS = _with_arch22_graph_replay(_IMPLEMENTATIONS)
