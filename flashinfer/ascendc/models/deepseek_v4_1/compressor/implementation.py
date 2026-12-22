"""Arch22 Compressor AOT declaration for FlashInfer."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.models.deepseek_v4_1.compressor.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import admission


def _tensor(name, role, dtype, shape, *, optional=False, strided=False, alias=None):
    return TensorParameter(
        name=name,
        role=role,
        dtype=dtype,
        shape=shape,
        optional=optional,
        physical_layouts=("ND",),
        allow_strided=strided,
        alias_of=alias,
    )


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float16", "float32", "int32", "none"),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="arch22_kv_compression",
                compute_dtypes=("bfloat16", "float16"),
                accumulator_dtypes=("float32",),
            ),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/compressor.cpp",
        host=("op_host/compressor.cpp",),
        op_type="Compressor",
        tiling="TilingCompressor",
        compile_options=(
            "--cce-auto-sync=off",
            "-Wno-deprecated-declarations",
            "-mllvm",
            "-cce-aicore-hoist-movemask=false",
        ),
        definitions=("NOT_DYNAMIC_COMPILE",),
        device_entry="compressor",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(
                name="x",
                role="input",
                dtype="bfloat16",
                shape=("T", "H"),
                physical_layouts=("ND",),
                shape_alternatives=(("B", "S", "H"),),
            ),
            _tensor("wkv", "input", "bfloat16", ("CoffD", "H")),
            _tensor("wgate", "input", "bfloat16", ("CoffD", "H")),
            _tensor("state_cache", "input", "float32", ("Blocks", "BlockSize", "CacheD"), strided=True),
            _tensor("norm_weight", "input", "bfloat16", ("D",)),
            _tensor("ape", "input", "float32", ("CmpRatio", "CoffD"), optional=True),
            TensorParameter(
                name="state_block_table",
                role="input",
                dtype="int32",
                shape=("B", "TableCols"),
                optional=True,
                physical_layouts=("ND",),
                shape_alternatives=(("B",),),
            ),
            _tensor("cu_seqlens", "input", "int32", ("BP1",), optional=True),
            _tensor("seqused", "input", "int32", ("B",), optional=True),
            _tensor("start_pos", "input", "int32", ("B",), optional=True),
            TensorParameter(
                name="cmp_kv",
                role="output",
                dtype="bfloat16",
                shape=("CmpRows", "D"),
                physical_layouts=("ND",),
                shape_alternatives=(("B", "CmpRows", "D"),),
            ),
            _tensor(
                "state_cache_out",
                "output",
                "float32",
                ("Blocks", "BlockSize", "CacheD"),
                strided=True,
                alias="state_cache",
            ),
            TensorParameter(
                name="softmax_score",
                role="output",
                dtype="float32",
                shape=("AuxRows", "CoffCmp", "D"),
                physical_layouts=("ND",),
                shape_alternatives=(("B", "CmpRows", "CoffCmp", "D"),),
            ),
            TensorParameter(
                name="kv",
                role="output",
                dtype="float32",
                shape=("AuxRows", "CoffCmp", "D"),
                physical_layouts=("ND",),
                shape_alternatives=(("B", "CmpRows", "CoffCmp", "D"),),
            ),
        ),
        dimensions=(
            ShapeConstraint("T", 1, 1048576),
            ShapeConstraint("S", 1, 1048576),
            ShapeConstraint("H", 1024, 10240),
            ShapeConstraint("CoffD", 128, 10240),
            ShapeConstraint("Blocks", 1, 1048576),
            ShapeConstraint("BlockSize", 1, 1024),
            ShapeConstraint("CacheD", 256, 20480),
            ShapeConstraint("CmpRatio", 2, 128),
            ShapeConstraint("B", 1, 4096),
            ShapeConstraint("TableCols", 1, 1048576),
            ShapeConstraint("BP1", 2, 4097),
            ShapeConstraint("CmpRows", 1, 1048576),
            ShapeConstraint("D", 64, 10240),
            ShapeConstraint("AuxRows", 1, 1048576),
            ShapeConstraint("CoffCmp", 2, 256),
        ),
        dtype_signatures=tuple(
            (
                dtype,
                dtype,
                dtype,
                "float32",
                dtype,
                "float32",
                "int32",
                "int32",
                "int32",
                "int32",
                dtype,
                "float32",
                "float32",
                "float32",
            )
            for dtype in ("bfloat16", "float16")
        ),
        attributes=(
            AttributeParameter("cmp_ratio", "int64", 4, 2, 128),
            AttributeParameter("coff", "int64", 1, 1, 2),
            AttributeParameter("cache_mode", "int64", 1, 1, 2),
            AttributeParameter("state_cache_stride_dim0", "int64", 0, 0, 2**63 - 1),
            AttributeParameter("grad_enabled", "bool", False),
        ),
    ),
    admission=admission,
    workspace_bound=512 * 1024 * 1024,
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
                "tests/operators/models/deepseek_v4_1/test_compressor.py::test_graph_capture_replay_ascendc",
            ),
            validated_environment=environment,
            strategy="none",
        ),
    )
    object.__setattr__(implementation, "native", replace(native, descriptor_metadata=metadata))


for _implementation in IMPLEMENTATIONS:
    _declare_graph_replay(_implementation)
