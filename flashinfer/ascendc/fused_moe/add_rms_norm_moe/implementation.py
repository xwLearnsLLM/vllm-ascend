"""Native AddRmsNormMoe ACLNN packages for arch22."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter, TensorDtypeConversion
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, TensorParameter
from flashinfer.operators.author_api import DimRange, Support
from flashinfer.operators.fused_moe.add_rms_norm_moe.operator import (
    DTYPES,
    INPUTS,
    MAX_EPSILON,
    MIN_EPSILON,
    OPERATOR,
    OUTPUTS,
    SHAPES,
)
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

BOUNDS = {
    "T": (1, 32768),
    "H": (2048, 4096),
    "I": (512, 1024),
    "E": (256, 512),
    "GU": (1024, 2048),
    "GU64": (16, 32),
    "H16": (128, 256),
    "H64": (32, 64),
    "I16": (32, 64),
}
SIGNATURES = (DTYPES,)
SCALE_INPUTS = ("expert_gate_up_scale", "expert_down_scale")

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    source_dir="csrc/kernels/moe/add_rms_norm_moe",
    default_target="Ascend910B",
    name="catlass/op_package",
    support=Support(
        soc=ARCH22_SOCS,
        layout="ND",
        contiguous=True,
        dimensions={name: DimRange(*bounds) for name, bounds in BOUNDS.items()},
        cases=(CapabilityCase(name="a8w4", dtype_signatures=SIGNATURES, compute_dtypes=("bfloat16",)),),
    ),
    build=BuildConfig(
        device="op_kernel/fi_add_rms_norm_moe.cpp",
        host=(
            "op_host/add_rms_norm_moe_def.cpp",
            "op_host/add_rms_norm_moe_infershape.cpp",
            "op_host/add_rms_norm_moe_tiling.cpp",
        ),
        op_type="AddRmsNormMoe",
        tiling="AddRmsNormMoeTilingData",
        cmake="CMakeLists.txt",
        implementation="catlass",
        dependencies=(BuildDependency(name="catlass", revision=CATLASS_REVISION),),
        compile_options=("--cce-auto-sync=off",),
        host_entry="aclnnAddRmsNormMoe",
        launch_abi="aclnn.add_rms_norm_moe.v2",
        package_vendor="flashinfer_add_rms_norm_moe",
    ),
    binding=NativeBinding(
        tensors=tuple(
            TensorParameter(
                name,
                "output" if name in OUTPUTS else "input",
                dtype,
                shape,
                physical_layouts=("ND", "NZ") if name in ("expert_gate_up_weight", "expert_down_weight") else ("ND",),
                native_conversions=(TensorDtypeConversion("int64", "uint64"),) if name in SCALE_INPUTS else (),
            )
            for name, dtype, shape in zip((*INPUTS, *OUTPUTS), DTYPES, SHAPES)
        ),
        dtype_signatures=SIGNATURES,
        attributes=(
            AttributeParameter(name="top_k", dtype="int64", default=8, minimum=8, maximum=10),
            AttributeParameter(name="epsilon", dtype="float64", default=1e-6, minimum=MIN_EPSILON, maximum=MAX_EPSILON),
        ),
    ),
    workspace_bound=8 * 1024**3,
    allow_jit_fallback=True,
)

_GRAPH_ENVIRONMENTS = {
    "Ascend910B": "Ascend910B3, CANN 9.3.0, torch_npu 2.9.1",
    "Ascend910C": "Ascend910C (not validated on device)",
}

for implementation in IMPLEMENTATIONS:
    native = implementation.native
    metadata = dict(native.descriptor_metadata or {})
    metadata.update(
        graph_capability=GraphCapability.CAPTURE_SAFE,
        graph_replay=GraphReplaySpec(
            validated_kernel_id=implementation.kernel_id,
            validated_environment=_GRAPH_ENVIRONMENTS[native.target_soc],
            validation_tests=("tests/operators/test_add_rms_norm_moe_graph.py::test_fixed_output_replay",),
            strategy="none",
            required_arguments=("out",),
        ),
    )
    object.__setattr__(implementation, "native", replace(native, descriptor_metadata=metadata))
