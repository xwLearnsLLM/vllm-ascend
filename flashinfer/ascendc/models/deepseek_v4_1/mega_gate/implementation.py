"""Arch22 and Arch35 MIX Mega Gate."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import TensorParameter, ShapeConstraint
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS
from flashinfer.operators.models.deepseek_v4_1.mega_gate.operator import (
    DTYPES,
    INPUTS,
    OUTPUTS,
    SHAPES,
    OPERATOR,
    LIMIT,
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(soc_models=GENERAL_ASCEND_SOCS, dtypes=tuple(sorted(set(DTYPES) | {"none"}))),
    build=BuildConfig(
        device="op_kernel/fi_bf16_mega_gate.cpp",
        host=("op_host/gate.cpp",),
        device_entry="fi_bf16_mega_gate",
        op_type="FiBf16MegaGate",
        tiling="MegaGatePlan",
        includes=("include", "op_host", "op_kernel", "op_kernel/arch35"),
        compile_options=("-O2", "-fno-fast-math"),
    ),
    binding=NativeBinding(
        tensors=tuple(
            TensorParameter(name, "input" if name in INPUTS else "output", dtype, shape, optional=name in INPUTS[2:])
            for name, dtype, shape in zip((*INPUTS, *OUTPUTS), DTYPES, SHAPES)
        ),
        dimensions=tuple(
            ShapeConstraint(key, 1, limit)
            for key, limit in dict(M=1048576, K=2147483647, N=512, E=514, D=2147483647, T=32, P=32).items()
        ),
        attributes=(
            AttributeParameter("num_topk", "int64", 6, 1, 32),
            AttributeParameter("shared", "int64", 0, 0, 2),
            AttributeParameter("scale", "float64", 1.0, -LIMIT, LIMIT),
            AttributeParameter("ep_rank", "int64", 0, 0, 2**63 - 1),
            AttributeParameter("deterministic", "bool", False),
        ),
    ),
    workspace_bound=(64 * 1024 + 128) * 1024**2,
)
