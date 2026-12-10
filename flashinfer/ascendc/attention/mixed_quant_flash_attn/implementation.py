"""Native Ascend950 mixed quantized flash attention binding."""

from flashinfer.ascendc.attention.quant_flash_attn.runner import admission, make_runner
from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorDtypeConversion, TensorParameter
from flashinfer.operators.attention.mixed_quant_flash_attn.operator import E8M0, FP4, INT_MAX, OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

KERNEL_ID = "ascendc/attention/mixed_quant_flash_attn/native/Ascend950"
SHARED_HEADER_DIR = "csrc/kernels/attention/common/op_kernel"
TILING_DATA_HEADER = (
    "csrc/kernels/attention/mixed_quant_flash_attn/op_kernel/arch35/mixed_quant_flash_attn_tiling_data.h"
)
STORAGE_TYPES = (FP4, E8M0, "bfloat16", "int32", "int8", "float32", "none")
FP4_CONVERSION = TensorDtypeConversion(FP4, "float4_e2m1", 2)
E8M0_CONVERSION = TensorDtypeConversion(E8M0, "float8_e8m0")
KV_SHAPE = ("Pages", "KvAxis1", "KvAxis2", "PackedHeadDim")
KV_NZ_SHAPE = ("Pages", "KvHeads", "KvFractals", "Page", 8)
SCALE_SHAPE = ("Pages", "ScaleAxis1", "ScaleAxis2", "ScaleAxis3")

TENSORS = (
    TensorParameter("q", "input", "bfloat16", ("Tokens", "Heads", "HeadDim")),
    TensorParameter(
        "k",
        "input",
        FP4,
        KV_SHAPE,
        allow_strided=True,
        shape_alternatives=(KV_NZ_SHAPE,),
        native_conversions=(FP4_CONVERSION,),
    ),
    TensorParameter(
        "v",
        "input",
        FP4,
        KV_SHAPE,
        allow_strided=True,
        shape_alternatives=(KV_NZ_SHAPE,),
        native_conversions=(FP4_CONVERSION,),
    ),
    TensorParameter(
        "k_descale", "input", "bfloat16", SCALE_SHAPE, allow_strided=True, native_conversions=(E8M0_CONVERSION,)
    ),
    TensorParameter(
        "v_descale", "input", "bfloat16", SCALE_SHAPE, allow_strided=True, native_conversions=(E8M0_CONVERSION,)
    ),
    TensorParameter("block_table", "input", "int32", ("Batch", "PageSlots")),
    TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",)),
    TensorParameter("seqused_kv", "input", "int32", ("Batch",)),
    TensorParameter("seqused_q", "input", "int32", ("Batch",), optional=True),
    TensorParameter("attn_mask", "input", "int8", (2048, 2048), optional=True),
    TensorParameter("metadata", "input", "int32", (1, "Schedule")),
    TensorParameter("attn_out", "output", "bfloat16", ("Tokens", "Heads", "HeadDim")),
    TensorParameter("softmax_lse", "output", "float32", (1,), shape_alternatives=(("Heads", "Tokens"),)),
)

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(soc_models=("Ascend950",), dtypes=STORAGE_TYPES),
    binding=NativeBinding(
        tensors=TENSORS,
        dtype_signatures=tuple(
            tuple(scale_dtype if t.name in ("k_descale", "v_descale") else t.dtype for t in TENSORS)
            for scale_dtype in ("bfloat16", E8M0)
        ),
        attributes=(
            AttributeParameter("softmax_scale", "float64", 1.0, 0.0, 3.4028234663852886e38),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, INT_MAX),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1, INT_MAX),
            AttributeParameter("layout_kv", "string", "PA_BNBD"),
            AttributeParameter("return_softmax_lse", "bool", False),
        ),
        dimensions=tuple(
            ShapeConstraint(dim, 1, INT_MAX)
            for dim in (
                "Pages",
                "KvHeads",
                "Page",
                "Tokens",
                "Heads",
                "Batch",
                "PageSlots",
                "BatchPlusOne",
                "Schedule",
                "KvAxis1",
                "KvAxis2",
                "ScaleAxis1",
                "ScaleAxis2",
                "ScaleAxis3",
            )
        )
        + (
            ShapeConstraint("HeadDim", 128, 256, 128),
            ShapeConstraint("PackedHeadDim", 64, 128, 64),
            ShapeConstraint("KvFractals", 8, 16, 8),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/mixed_quant_flash_attn.cpp",
        host=("op_host/mixed_quant_flash_attn_def.cpp",),
        op_type="FiMixedQuantFlashAttn",
        tiling="FiMixedQuantFlashAttnTiling",
        device_entry="fi_mixed_quant_flash_attn",
        cmake="CMakeLists.txt",
        shared_header_dirs=(f"{SHARED_HEADER_DIR}/arch35",),
        shared_headers=(
            f"{SHARED_HEADER_DIR}/arch_info.h",
            f"{SHARED_HEADER_DIR}/attn_buffer.h",
            f"{SHARED_HEADER_DIR}/attn_buffer_manager.h",
            f"{SHARED_HEADER_DIR}/buffers_policy.h",
            f"{SHARED_HEADER_DIR}/const_def.h",
            f"{SHARED_HEADER_DIR}/matmul.h",
            f"{SHARED_HEADER_DIR}/util.h",
        ),
    ),
    workspace_bound=32 * 1024 * 1024,
    runner_factory=make_runner,
    admission=admission,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=(
            "tests/operators/test_mixed_quant_flash_attn_graph.py::test_mixed_quant_flash_attn_fixed_output_replay",
        ),
        validated_environment="Ascend950DT_9572, CANN 9.2.1, torch_npu 2.10.0.post7",
        strategy="none",
        required_arguments=("out", "metadata"),
    ),
)
