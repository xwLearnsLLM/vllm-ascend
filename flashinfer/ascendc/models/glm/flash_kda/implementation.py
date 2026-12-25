"""Shared A2/A3 arch22 source and runner for glm.flash_kda; per-SoC manifests are generated."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm.flash_kda.operator import (
    DEFAULT_EPSILON,
    DEFAULT_LOWER_BOUND,
    DEFAULT_SCALE,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import admission, make_runner


def _tensor(name, role, dtype, shape, alternate=(), optional=False):
    return TensorParameter(
        name=name, role=role, dtype=dtype, shape=shape, shape_alternatives=alternate, optional=optional
    )


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtype=("bfloat16", "float32", "int64", "none"),
        cases=tuple(
            CapabilityCase(
                name="arch22_kda_final_state" if export_state else "arch22_kda_no_final_state",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                causal_values=(True,),
                auxiliary_outputs=("final_state",) if export_state else (),
            )
            for export_state in (False, True)
        ),
    ),
    build=BuildConfig(
        device="op_kernel/flash_kda.cpp",
        host=("op_host/flash_kda_def.cpp",),
        op_type="FiGlmFlashKda",
        device_entry="fi_glm_flash_kda",
        tiling="TilingFiGlmFlashKda",
        cmake="CMakeLists.txt",
    ),
    binding=NativeBinding(
        tensors=(
            _tensor("q", "input", "bfloat16", (1, "T", "H", 128)),
            _tensor("k", "input", "bfloat16", (1, "T", "H", 128)),
            _tensor("v", "input", "bfloat16", (1, "T", "H", 128)),
            _tensor("g", "input", "float32", (1, "T", "H", 128)),
            _tensor("beta", "input", "float32", (1, "T", "H")),
            _tensor("a_log", "input", "float32", ("H",)),
            _tensor("dt_bias", "input", "float32", ("HD",)),
            _tensor("initial_state", "input", "float32", ("S", "H", 128, 128), optional=True),
            _tensor("cu_seqlens", "input", "int64", ("C",), optional=True),
            _tensor("checkpoint_offsets", "input", "int64", ("S",), optional=True),
            _tensor("attn_out", "output", "bfloat16", (1, "T", "H", 128)),
            # Disabled final_state and checkpoint_output use internal one-element
            # buffers so the native positive-dimension contract stays unchanged.
            _tensor("final_state", "output", "float32", (1,), (("S", "H", 128, 128),)),
            _tensor("checkpoint_output", "output", "float32", (1,), (("S", "H", 128, 128),)),
        ),
        dimensions=(
            ShapeConstraint("T", 1, 131072),
            ShapeConstraint("H", 4, 8, 4),
            ShapeConstraint("HD", 512, 1024, 512),
            ShapeConstraint("S", 1, 131072),
            ShapeConstraint("C", 2, 131073),
        ),
        dtype_signatures=(
            (
                "bfloat16",
                "bfloat16",
                "bfloat16",
                "float32",
                "float32",
                "float32",
                "float32",
                "float32",
                "int64",
                "int64",
                "bfloat16",
                "float32",
                "float32",
            ),
        ),
        attributes=(
            AttributeParameter("scale", "float64", DEFAULT_SCALE, 0.0883882, 0.0883885),
            AttributeParameter("lower_bound", "float64", DEFAULT_LOWER_BOUND, -5.0, 0.0),
            AttributeParameter("epsilon", "float64", DEFAULT_EPSILON, 9.99e-7, 1.001e-6),
            AttributeParameter("state_v_first", "bool", False),
            AttributeParameter("output_final_state", "bool", False),
            AttributeParameter("cu_seqlens_host", "int_array", (0,)),
            AttributeParameter("output_checkpoint_state", "bool", False),
        ),
    ),
    runner_factory=make_runner,
    admission=admission,
    workspace_bound=256 * 1024 * 1024,
)

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
