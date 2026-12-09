"""Ascend 950 mixed W2/W4 fused expert projection."""

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter, TensorDtypeConversion
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import DimRange, Support
from flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down.operator import (
    AXES,
    DTYPES,
    INPUTS,
    NAME,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase

OP_TYPE = "MixedQuantGroupMatmulActivationQuantDown"
dimensions = {axis: DimRange(1, 2**63 - 1) for shape in AXES for axis in shape}
dimensions["PAIR"] = DimRange(2, 2)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        contiguous=True,
        dimensions={key: value for key, value in dimensions.items() if key not in ("GA", "DA")},
        cases=(
            CapabilityCase(
                name="mixed_w2_w4",
                dtype_signatures=tuple(
                    tuple(("none" if i in absent else dtype) for i, dtype in enumerate(DTYPES))
                    for absent in ((), (5,), (2, 5))
                ),
                compute_dtypes=("float8_e4m3fn",),
                accumulator_dtypes=("float32",),
            ),
        ),
    ),
    build=BuildConfig(
        device=f"op_kernel/{NAME}.cpp",
        host=(
            f"op_host/{NAME}_def.cpp",
            f"op_host/{NAME}_infershape.cpp",
            f"op_host/op_tiling/arch35/{NAME}_tiling.cpp",
        ),
        includes=(
            "op_kernel",
            "op_host",
            "op_kernel/arch35",
            "op_host/op_tiling/arch35",
        ),
        shared_headers=("csrc/kernels/gemm/grouped_matmul_k_dim/op_host/fi_host_checks.h",),
        cmake="CMakeLists.txt",
        op_type=OP_TYPE,
        tiling="Tiling" + OP_TYPE,
        device_entry=NAME,
        host_entry="aclnn" + OP_TYPE,
    ),
    binding=NativeBinding(
        tensors=tuple(
            TensorParameter(
                key,
                "output" if key == "y" else "input",
                dtype,
                axes,
                optional=key in ("gate_up_weight_table", "down_weight_table"),
                native_conversions=(TensorDtypeConversion(dtype, "float8_e8m0"),) if key == "x_scale" else (),
            )
            for key, dtype, axes in zip(INPUTS + ("y",), DTYPES, AXES)
        ),
        dimensions=tuple(ShapeConstraint(key, v.minimum, v.maximum, v.multiple_of) for key, v in dimensions.items()),
        dtype_signatures=(DTYPES,),
        attributes=(
            AttributeParameter("activation_type", "string", default="swiglu"),
            AttributeParameter("group_list_type", "int64", default=1, minimum=1, maximum=1),
        ),
    ),
)
