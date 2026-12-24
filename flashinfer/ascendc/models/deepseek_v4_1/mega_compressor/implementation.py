"""Arch22 single-launch MegaCompressor."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.models.deepseek_v4_1.mega_compressor.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

TENSORS = (
    TensorParameter("x", "input", "bfloat16", ('T', 5120)),
    TensorParameter("qr", "input", "bfloat16", ('T', 1280)),
    TensorParameter("wq_b_nz", "input", "int8", (1280, 4096), physical_layouts=("NZ",)),
    TensorParameter("wq_b_scale", "input", "float32", (4096,)),
    TensorParameter("w_w", "input", "bfloat16", (32, 5120)),
    TensorParameter("rope_sin", "input", "float32", ('T', 64)),
    TensorParameter("rope_cos", "input", "float32", ('T', 64)),
    TensorParameter("wkv", "input", "bfloat16", (512, 5120)),
    TensorParameter("wgate", "input", "bfloat16", (512, 5120)),
    TensorParameter("state_cache", "input", "float32", ('N', 'R', 1024), allow_strided=True),
    TensorParameter("norm_weight", "input", "bfloat16", (512,)),
    TensorParameter("w_k", "input", "bfloat16", (128, 512)),
    TensorParameter("norm_weight_k", "input", "bfloat16", (128,)),
    TensorParameter("cache_index", "input", "int32", ('T', 2)),
    TensorParameter(
        "index_kv_cache",
        "input",
        "int8",
        ('P', 'S', 128),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 128),),
    ),
    TensorParameter(
        "index_kv_descale_cache",
        "input",
        "float16",
        ('P', 'S', 1),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 1),),
    ),
    TensorParameter(
        "long_kv_cache",
        "input",
        "bfloat16",
        ('P', 'S', 512),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 512),),
    ),
    TensorParameter("state_block_table", "input", "int32", ('B',)),
    TensorParameter("cu_seqlens", "input", "int32", ('BP1',)),
    TensorParameter("seqused", "input", "int32", ('B',), optional=True),
    TensorParameter("start_pos", "input", "int32", ('B',), optional=True),
    TensorParameter("ape", "input", "float32", (2, 512), optional=True),
    TensorParameter("q", "output", "int8", ('T', 32, 128)),
    TensorParameter("q_descale", "output", "float16", ('T', 32)),
    TensorParameter("weights", "output", "float32", ('T', 32)),
    TensorParameter(
        "state_cache_out", "output", "float32", ('N', 'R', 1024), allow_strided=True, alias_of="state_cache"
    ),
    TensorParameter(
        "index_kv_cache_out",
        "output",
        "int8",
        ('P', 'S', 128),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 128),),
        alias_of="index_kv_cache",
    ),
    TensorParameter(
        "index_kv_descale_cache_out",
        "output",
        "float16",
        ('P', 'S', 1),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 1),),
        alias_of="index_kv_descale_cache",
    ),
    TensorParameter(
        "long_kv_cache_out",
        "output",
        "bfloat16",
        ('P', 'S', 512),
        allow_strided=True,
        shape_alternatives=(('P', 'S', 1, 512),),
        alias_of="long_kv_cache",
    ),
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float16", "float32", "int32", "int8", "none"),
        cases=(CapabilityCase(name="ring_bf16", compute_dtypes=("bfloat16",), accumulator_dtypes=("float32",)),),
    ),
    build=BuildConfig(
        device="op_kernel/mega_compressor.cpp",
        host=("op_host/mega_compressor.cpp", "op_host/op_api/aclnn_mega_compressor.cpp"),
        cmake="CMakeLists.txt",
        op_type="FiMegaCompressor",
        tiling="TilingMegaCompressor",
        compile_options=(
            "--cce-auto-sync=off",
            "-Wno-deprecated-declarations",
            "-mllvm",
            "-cce-aicore-hoist-movemask=false",
        ),
        definitions=("NOT_DYNAMIC_COMPILE",),
        device_entry="fi_mega_compressor",
        launch_abi="aclnn.mega_compressor.v1",
    ),
    binding=NativeBinding(
        tensors=TENSORS,
        dimensions=tuple(
            ShapeConstraint(name, 1, limit)
            for name, limit in (
                ("T", 1048576),
                ("N", 1048576),
                ("R", 1024),
                ("B", 4096),
                ("BP1", 4097),
                ("P", 1048576),
                ("S", 1048576),
            )
        ),
        dtype_signatures=tuple(
            tuple(norm_dtype if tensor.name == "norm_weight_k" else tensor.dtype for tensor in TENSORS)
            for norm_dtype in ("bfloat16", "float32")
        ),
        attributes=(
            AttributeParameter("cmp_ratio", "int64", 2, 2, 128),
            AttributeParameter("coff", "int64", 1, 1, 2),
            AttributeParameter("cache_mode", "int64", 2, 1, 2),
            AttributeParameter("grad_enabled", "bool", False),
            AttributeParameter("softmax_scale", "float64", 128**-0.5, -3.4028234663852886e38, 3.4028234663852886e38),
            AttributeParameter("norm_eps", "float64", 1e-6, 1.401298464324817e-45, 3.4028234663852886e38),
        ),
    ),
    workspace_bound=12 * 1024**3,
)


def _declare_graph_replay(implementation):
    native = implementation.native
    environment = "Ascend910B, CANN 9.3.0, torch_npu 2.12.0.rc1"
    if native.target_soc == "Ascend910C":
        environment += " (shared arch22 implementation, Ascend910C replay not run)"
    metadata = dict(native.descriptor_metadata or {})
    metadata.update(
        graph_capability=GraphCapability.CAPTURE_SAFE,
        graph_replay=GraphReplaySpec(
            validated_kernel_id=implementation.kernel_id,
            validation_tests=(
                "tests/operators/models/deepseek_v4_1/test_mega_compressor.py"
                "::test_fused_matches_torch_reference[graph]",
            ),
            validated_environment=environment,
            strategy="none",
        ),
    )
    object.__setattr__(implementation, "native", replace(native, descriptor_metadata=metadata))


for _implementation in IMPLEMENTATIONS:
    _declare_graph_replay(_implementation)
