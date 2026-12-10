"""Native Ascend950 mixed quantized flash attention metadata binding."""

from flashinfer.ascendc.attention.mixed_quant_flash_attn.implementation import TILING_DATA_HEADER
from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.mixed_quant_flash_attn.operator import INT_MAX
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

KERNEL_ID = "ascendc/attention/mixed_quant_flash_attn_metadata/native/Ascend950"

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(soc_models=("Ascend950",), dtypes=("int32", "none")),
    binding=NativeBinding(
        tensors=(
            TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",)),
            TensorParameter("seqused_kv", "input", "int32", ("Batch",)),
            TensorParameter("seqused_q", "input", "int32", ("Batch",), optional=True),
            TensorParameter("metadata", "output", "int32", (1, "Schedule")),
        ),
        attributes=(
            AttributeParameter("num_heads_q", "int64", 1, 1, 256),
            AttributeParameter("num_heads_kv", "int64", 1, 1, 256),
            AttributeParameter("head_dim", "int64", 128, 128, 256),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, INT_MAX),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1, INT_MAX),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("layout_kv", "string", "PA_BNBD"),
            AttributeParameter("bn_split_mode", "int64", 0, 0, 1),
            AttributeParameter("batch_size", "int64", 1, 1, 65535),
        ),
        dimensions=tuple(ShapeConstraint(dim, 1, INT_MAX) for dim in ("Batch", "BatchPlusOne", "Schedule")),
    ),
    build=BuildConfig(
        device="op_kernel_aicpu/mixed_quant_flash_attn_metadata.cpp",
        host=("op_host/op_api/aclnn_mixed_quant_flash_attn_metadata.cpp",),
        op_type="FiMixedQuantFlashAttnMetadata",
        tiling=None,
        tiling_mode="none",
        device_entry="RunCpuKernel",
        task_type="aicpu",
        sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host/op_api"),
        cmake="CMakeLists.txt",
        shared_headers=(TILING_DATA_HEADER,),
        shared_header_dirs=("csrc/kernels/attention/common/op_kernel/load_balance",),
    ),
    workspace_bound=256 * 1024 * 1024,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=(
            "tests/operators/test_mixed_quant_flash_attn_metadata_graph.py::test_mixed_quant_flash_attn_metadata_fixed_output_replay",
        ),
        validated_environment="Ascend950DT_9572, CANN 9.2.1, torch_npu 2.10.0.post7",
        strategy="none",
        required_arguments=("out",),
    ),
)
