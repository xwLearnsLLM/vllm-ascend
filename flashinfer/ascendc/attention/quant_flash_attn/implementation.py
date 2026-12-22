"""Ascend950 native C4A4 declaration and ordered ACLNN signature."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter, TensorDtypeConversion
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.quant_flash_attn.operator import (
    E8M0,
    FP4,
    MXFP4_PAGED_QUANT_MODE,
    MXFP4_STATIC_QUANT_MODE,
    OPERATOR,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

from ._int8 import IMPLEMENTATIONS as INT8_IMPLEMENTATIONS
from .runner import admission, make_runner

KERNEL_ID = "ascendc/attention/quant_flash_attn/native/Ascend950"
SHARED_HEADER_DIR = "csrc/kernels/attention/common/op_kernel"
FP4_CONVERSION = TensorDtypeConversion(FP4, "float4_e2m1", 2)
E8M0_CONVERSION = TensorDtypeConversion(E8M0, "float8_e8m0")
STORAGE_TYPES = (FP4, E8M0, "int32", "int8", "bfloat16", "float32", "none")


def _input(name, dtype, shape, *, optional=False, alternatives=(), conversion=None, allow_strided=False):
    return TensorParameter(
        name,
        "input",
        dtype,
        shape,
        optional=optional,
        shape_alternatives=alternatives,
        native_conversions=(conversion,) if conversion else (),
        allow_strided=allow_strided,
    )


def _scale(name, shape, alternatives, *, allow_strided=False):
    return _input(name, E8M0, shape, alternatives=alternatives, conversion=E8M0_CONVERSION, allow_strided=allow_strided)


payload = ("KvOuter", "KvAxis1", "KvAxis2", "PackedD")
nz_payload = ("KvOuter", "KvHeads", "FractalD", "Page", 32)
tnd_payload = ("KvTokens", "KvHeads", "PackedD")
TENSORS = (
    _input(
        "q",
        FP4,
        ("Tokens", "Heads", "PackedD"),
        alternatives=(("Batch", "QAxis1", "QAxis2", "PackedD"),),
        conversion=FP4_CONVERSION,
    ),
    _input("k", FP4, payload, alternatives=(nz_payload, tnd_payload), conversion=FP4_CONVERSION, allow_strided=True),
    _input("v", FP4, payload, alternatives=(nz_payload, tnd_payload), conversion=FP4_CONVERSION, allow_strided=True),
    _scale(
        "q_descale",
        ("Tokens", "Heads", "ScaleD", 2),
        (
            ("QScaleAxis0", "QScaleAxis1", "QScaleAxis2", "ScaleD", 2),
            ("Batch", "KvHeads", "SeqQ", "Group", "ScaleD", 2),
        ),
    ),
    _scale(
        "k_descale",
        ("KvOuter", "KvAxis1", "KvAxis2", "ScaleD", 2),
        (
            ("KvOuter", "KvHeads", "PageTiles", "ScaleD", 16, 2),
            ("KvTokens", "KvHeads", "ScaleD", 2),
        ),
        allow_strided=True,
    ),
    TensorParameter(
        "v_descale",
        "input",
        E8M0,
        ("KvOuter", "VScaleAxis1", "VScaleAxis2", "D", 2),
        shape_alternatives=(
            ("KvOuter", "KvHeads", "ChannelTiles", "PageScale", 16, 2),
            ("KvHeads", "D", 2),
            ("VScaleTokens", "KvHeads", "D", 2),
        ),
        native_conversions=(E8M0_CONVERSION,),
        allow_strided=True,
    ),
    _input("block_table", "int32", ("Batch", "PageSlots"), optional=True),
    _input("p_scale", "float32", (1,), optional=True),
    _input("cu_seqlens_q", "int32", ("BatchPlusOne",), optional=True),
    _input("cu_seqlens_kv", "int32", ("BatchPlusOne",), optional=True),
    _input("seqused_q", "int32", ("Batch",), optional=True),
    _input("seqused_kv", "int32", ("Batch",), optional=True),
    _input("sinks", "float32", ("Heads",), optional=True),
    _input("attn_mask", "int8", (2048, 2048), optional=True),
    _input("metadata", "int32", (1, "Schedule")),
    TensorParameter(
        "attn_out",
        "output",
        "bfloat16",
        ("Tokens", "Heads", "D"),
        shape_alternatives=(("Batch", "QAxis1", "QAxis2", "D"),),
    ),
    TensorParameter(
        "softmax_lse",
        "output",
        "float32",
        (1,),
        shape_alternatives=(("Heads", "Tokens"), ("Batch", "LseHeads", "LseSeq")),
    ),
)

ATTRIBUTES = (
    AttributeParameter(
        "quant_compute_mode", "int64", MXFP4_PAGED_QUANT_MODE, MXFP4_PAGED_QUANT_MODE, MXFP4_STATIC_QUANT_MODE
    ),
    AttributeParameter("softmax_scale", "float64", 1.0, 0.0, 3.4028234663852886e38),
    AttributeParameter("mask_mode", "int64", 0, 0, 3),
    AttributeParameter("win_left", "int64", -1, -1, -1),
    AttributeParameter("win_right", "int64", -1, -1, -1),
    AttributeParameter("max_seqlen_q", "int64", -1, -1, 2**31 - 1),
    AttributeParameter("max_seqlen_kv", "int64", -1, -1, 2**31 - 1),
    AttributeParameter("layout_q", "string", "TND"),
    AttributeParameter("layout_q_descale", "string", "TND"),
    AttributeParameter("layout_kv", "string", "PA_BBND"),
    AttributeParameter("layout_out", "string", "TND"),
    AttributeParameter("return_softmax_lse", "bool", False),
    AttributeParameter("quant_schema", "int64", 2, 0, 2),
)
dimensions = sorted(
    {
        axis
        for tensor in TENSORS
        for shape in (tensor.shape,) + tensor.shape_alternatives
        for axis in shape
        if isinstance(axis, str)
    }
)

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(soc_models=("Ascend950",), dtypes=STORAGE_TYPES),
    binding=NativeBinding(
        tensors=TENSORS,
        attributes=ATTRIBUTES,
        dimensions=tuple(ShapeConstraint(name, 1, 2**31 - 1) for name in dimensions),
    ),
    build=BuildConfig(
        device="op_kernel/quant_flash_attn.cpp",
        host=("op_host/quant_flash_attn_def.cpp",),
        op_type="FiQuantFlashAttn",
        tiling="FiQuantFlashAttnTiling",
        device_entry="fi_quant_flash_attn",
        cmake="CMakeLists.txt",
        shared_header_dirs=(f"{SHARED_HEADER_DIR}/arch35", f"{SHARED_HEADER_DIR}/memcopy"),
        shared_headers=tuple(
            f"{SHARED_HEADER_DIR}/{name}"
            for name in (
                "arch_info.h",
                "attn_buffer.h",
                "attn_buffer_manager.h",
                "buffers_policy.h",
                "const_def.h",
                "util.h",
                "vector_common.h",
            )
        ),
    ),
    workspace_bound=256 * 1024 * 1024,
    runner_factory=make_runner,
    admission=admission,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=("tests/operators/test_quant_flash_attn_graph.py::test_c4a4_public_fixed_output_replay",),
        validated_environment="Ascend950DT_9572, CANN 9.2.1, torch_npu 2.10.0.post7",
        strategy="none",
        required_arguments=("out", "metadata"),
        fixed_arguments=(("quant_schema", 2),),
    ),
)

IMPLEMENTATIONS = (IMPLEMENTATION, *INT8_IMPLEMENTATIONS)
