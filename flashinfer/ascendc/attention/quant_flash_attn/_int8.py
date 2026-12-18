"""Native ACLNN ABI and build for A2/A3 INT8 paged QFA."""

from dataclasses import replace

from flashinfer.ascendc.attention.quant_flash_attn.runner import admission, make_runner
from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.quant_flash_attn.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS


def tensor(name, dtype, shape, *, optional=False, alternatives=(), allow_strided=False):
    return TensorParameter(
        name,
        "input",
        dtype,
        shape,
        optional=optional,
        shape_alternatives=alternatives,
        allow_strided=allow_strided,
    )


PAGED = ("Pages", "PageAxis1", "PageAxis2", "D")
NZ = ("Pages", "KvHeads", "D32", "PageSize", 32)
TENSORS = (
    tensor("q", "int8", ("Tokens", "Heads", "D")),
    tensor("k", "int8", PAGED, alternatives=(NZ,), allow_strided=True),
    tensor("v", "int8", PAGED, alternatives=(NZ,), allow_strided=True),
    tensor("q_descale", "float32", ("Heads", "Tokens")),
    tensor("k_descale", "float32", ("Pages", "KvHeads", "PageSize"), allow_strided=True),
    tensor("v_descale", "float32", ("KvHeads",), allow_strided=True),
    tensor("block_table", "int32", ("Batch", "PageSlots")),
    tensor("p_scale", "float32", (1,), optional=True),
    tensor("cu_seqlens_q", "int32", ("BatchPlusOne",)),
    tensor("cu_seqlens_kv", "int32", ("BatchPlusOne",), optional=True),
    tensor("seqused_q", "int32", ("Batch",), optional=True),
    tensor("seqused_kv", "int32", ("Batch",)),
    tensor("sinks", "float32", ("Heads",), optional=True),
    tensor("attn_mask", "int8", (2048, 2048), optional=True),
    tensor("metadata", "int32", (2, 4096)),
    TensorParameter("attn_out", "output", "bfloat16", ("Tokens", "Heads", "D")),
    TensorParameter("softmax_lse", "output", "float32", (1,), shape_alternatives=(("Heads", "Tokens"),)),
)
ATTRIBUTES = (
    AttributeParameter("quant_compute_mode", "int64", 12, 12, 12),
    AttributeParameter("softmax_scale", "float64", 1.0, 0.0, 3.4028234663852886e38),
    AttributeParameter("mask_mode", "int64", 0, 0, 3),
    AttributeParameter("win_left", "int64", -1, -1, -1),
    AttributeParameter("win_right", "int64", -1, -1, -1),
    AttributeParameter("max_seqlen_q", "int64", -1, -1, 2**31 - 1),
    AttributeParameter("max_seqlen_kv", "int64", -1, -1, 2**31 - 1),
    AttributeParameter("layout_q", "string", "TND"),
    AttributeParameter("layout_q_descale", "string", "NT"),
    AttributeParameter("layout_kv", "string", "PA_BBND"),
    AttributeParameter("layout_out", "string", "TND"),
    AttributeParameter("return_softmax_lse", "bool", False),
    AttributeParameter("quant_schema", "int64", 2, 2, 2),
)
DIMENSIONS = sorted(
    {
        axis
        for tensor_param in TENSORS
        for shape in (tensor_param.shape,) + tensor_param.shape_alternatives
        for axis in shape
        if isinstance(axis, str)
    }
)
UPSTREAM = "op_kernel/upstream"

_IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    support=Support(soc_models=ARCH22_SOCS, dtypes=("int8", "float32", "int32", "bfloat16", "none")),
    binding=NativeBinding(
        tensors=TENSORS,
        attributes=ATTRIBUTES,
        dimensions=tuple(ShapeConstraint(name, 1, 2**31 - 1) for name in DIMENSIONS),
    ),
    build=BuildConfig(
        device="op_kernel/quant_flash_attn.cpp",
        host=("op_host/quant_flash_attn_def.cpp",),
        definitions=("FLASHINFER_QFA_ARCH22",),
        op_type="FiQuantFlashAttn",
        tiling="FiQuantFlashAttnInt8Tiling",
        device_entry="fi_quant_flash_attn",
        cmake="CMakeLists.txt",
        includes=(
            "op_kernel",
            "op_host",
            UPSTREAM,
            f"{UPSTREAM}/attention/fused_infer_attention_score/op_kernel/arch22",
        ),
        shared_headers=(
            "csrc/kernels/attention/common/op_kernel/const_def.h",
            "csrc/kernels/attention/common/op_kernel/memcopy/fa_gm_tensor.h",
            "csrc/kernels/attention/common/op_kernel/memcopy/gm_layout.h",
            "csrc/kernels/attention/common/op_kernel/memcopy/offset_calculator_v2.h",
            "csrc/kernels/attention/common/op_kernel/memcopy/parser.h",
            "csrc/kernels/attention/common/op_kernel/vector_common.h",
        ),
    ),
    workspace_bound=512 * 1024 * 1024,
    admission=admission,
    runner_factory=make_runner,
)


def _with_arch22_graph_replay(implementations):
    """Declare the A2/A3 paged INT8 QFA kernels graph-safe with bound evidence."""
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
                    validation_tests=("tests/operators/test_quant_flash_attn_graph.py",),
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
