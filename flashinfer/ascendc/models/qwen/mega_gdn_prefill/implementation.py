"""A2/A3 mixed Cube/Vector kernel and ordered ACLNN parameters."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.qwen.mega_gdn_prefill.operator import OPERATOR, TENSORS
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import admission, make_runner

BF = "bfloat16"
DTYPES = (BF, BF, BF, BF, BF, BF, "float32", "float32", BF, BF, BF, BF, "float32", "int32", "bool", "int32", BF)
SHAPES = (
    ("T", "H"),
    ("Q0", "Q1"),
    ("Q",),
    ("B0", "B1"),
    ("B",),
    (4, "C"),
    ("V",),
    ("V",),
    (128,),
    ("O0", "O1"),
    ("H",),
    ("M", "L", "C"),
    ("M", "V", 128, 128),
    ("N",),
    ("N",),
    ("P",),
    ("T", "H"),
)
SCALE_WEIGHT = {2: 1, 4: 3, 10: 9}
NAMES = TENSORS + ("attention_out",)


def signature(mask):
    types = list(DTYPES)
    for bit, index in enumerate(SCALE_WEIGHT.values()):
        if mask & (1 << bit):
            types[index] = "int8"
    return tuple(types)


_IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="catlass",
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=(BF, "int8", "float32", "int32", "bool", "none"),
        cases=(CapabilityCase(name="packed_prefill", compute_dtypes=("bfloat16",)),),
    ),
    build=BuildConfig(
        device="op_kernel/mega_gdn_prefill.cpp",
        host=tuple("op_host/mega_gdn_prefill_" + part + ".cpp" for part in ("def", "tiling", "infershape")),
        op_type="MegaGdnPrefill",
        device_entry="mega_gdn_prefill",
        implementation="catlass",
        tiling="Tile",
        definitions=("CATLASS_ARCH=2201",),
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
    ),
    binding=NativeBinding(
        tensors=tuple(
            TensorParameter(
                name,
                "output" if i == 16 else "input",
                DTYPES[i],
                shape,
                optional=i in SCALE_WEIGHT,
                optional_for_dtypes=((SCALE_WEIGHT[i], BF),) if i in SCALE_WEIGHT else (),
                allow_strided=i in (11, 12),
            )
            for i, (name, shape) in enumerate(zip(NAMES, SHAPES))
        ),
        dimensions=tuple(
            ShapeConstraint(d, 1, 2**31 - 1)
            for d in sorted({d for shape in SHAPES for d in shape if isinstance(d, str)})
        ),
        dtype_signatures=tuple(signature(mask) for mask in range(8)),
        attributes=(
            AttributeParameter("num_k_heads", "int64", 2, 2, 16),
            AttributeParameter("num_v_heads", "int64", 8, 8, 32),
            AttributeParameter("qkvz_layout", "string", "flat"),
            AttributeParameter("eps", "float64", 1e-6),
            AttributeParameter("conv_slot_stride", "int64", 0, 0, 2**62),
            AttributeParameter("ssm_slot_stride", "int64", 0, 0, 2**62),
        ),
    ),
    runner_factory=make_runner,
    admission=admission,
    workspace_bound=2**31,
)


def _with_arch22_graph_replay(implementations):
    """Declare A2/A3 MegaGdnPrefill kernels capture-safe for ACLGraph/NPUGraph."""
    result = []
    for implementation in implementations:
        if implementation.native.target_soc in {"Ascend910B", "Ascend910C"}:
            validated_environment = {
                "Ascend910B": "Ascend910B, CANN 9.2.0, torch_npu 2.10.0.post7",
                "Ascend910C": "Ascend910C, CANN 9.2.0, torch_npu 2.10.0.post7",
            }[implementation.native.target_soc]
            metadata = dict(implementation.native.descriptor_metadata or {})
            metadata.update(
                graph_capability=GraphCapability.CAPTURE_SAFE,
                graph_replay=GraphReplaySpec(
                    validated_kernel_id=implementation.kernel_id,
                    validation_tests=("tests/operators/models/qwen/test_mega_gdn_prefill_graph.py",),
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
IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
