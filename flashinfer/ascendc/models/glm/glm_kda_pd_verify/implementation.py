"""A2/A3 CATLASS C++ implementation of the FLA #1513 ordinary PD segment."""

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import (
    CATLASS_REVISION,
    BuildDependency,
    ShapeConstraint,
    TensorParameter,
)
from flashinfer.operators.models.glm.glm_kda_pd_verify.operator import OPERATOR
from flashinfer.operators.author_api import DimRange, Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import make_runner

_MAX = 2**31 - 1
_BF = "bfloat16"
_FP = "float32"
_I32 = "int32"
_NATIVE_DTYPES = (_BF,) * 6 + (_FP,) * 3 + (_BF,) + (_I32,) * 3 + (_FP,) + (_BF,) * 4
_PUBLIC_DTYPES = tuple(_NATIVE_DTYPES[:8] + (gamma,) + _NATIVE_DTYPES[9:] for gamma in (_BF, _FP))


def _admission(recipe, signature):
    # Public logical shapes differ from the squeezed/flattened native ABI.
    # The runner validates the adapted metadata again before the ACLNN launch.
    if len(signature.shapes) != 18:
        return ("glm_kda_pd_verify requires its complete public tensor signature",)
    shapes = signature.shapes
    try:
        c, p, b, r = shapes[0][0], shapes[9][0], shapes[11][0], shapes[13][0]
        expected = (
            (c, 24576),
            (1, c, 64, 128),
            (1, c, 64),
            (c, 64, 128),
            (4, 24576),
            (p, 8, 24576),
            (64,),
            (8192,),
            (128,),
            (p, 64, 128, 128),
            (b + 1,),
            (b,),
            (b,),
            (r, 64, 6, 128),
            (r, 64, 6, 256),
            (r, 64, 6, 128),
            (r, 64, 6, 128),
            (c, 64, 128),
        )
        if (
            shapes != expected
            or not (1 <= c <= _MAX // 128)
            or not (1 <= b <= _MAX // 64)
            or not (1 <= p <= _MAX)
            or not (b <= r <= _MAX)
        ):
            return ("glm_kda_pd_verify requires the H64/D128/S6 public contract within device bounds",)
    except (IndexError, TypeError):
        return ("invalid glm_kda_pd_verify public tensor shapes",)
    if tuple(signature.dtypes) not in _PUBLIC_DTYPES:
        return ("unsupported glm_kda_pd_verify tensor dtypes",)
    return ()


_BINDING = NativeBinding(
    tensors=tuple(
        TensorParameter(name, role, dtype, shape, allow_strided=allow_strided)
        for name, role, dtype, shape, allow_strided in (
            ("qkv", "input", _BF, ("C", 24576), False),
            ("raw_g", "input", _BF, ("C", 64, 128), False),
            ("raw_beta", "input", _BF, ("C", 64), False),
            ("output_gate", "input", _BF, ("C", 64, 128), False),
            ("conv_weights", "input", _BF, (4, 24576), False),
            ("history", "input", _BF, ("P", 8, 24576), True),
            ("a_log", "input", _FP, (64,), False),
            ("dt_bias", "input", _FP, (8192,), False),
            ("gamma", "input", _FP, (128,), False),
            ("checkpoint", "input", _BF, ("P", 64, 128, 128), True),
            ("starts", "input", _I32, ("Bplus1",), False),
            ("pages", "input", _I32, ("B",), False),
            ("accepted", "input", _I32, ("B",), False),
            ("correction", "input", _FP, ("R", 64, 6, 128), True),
            ("key_gate", "input", _BF, ("R", 64, 6, 256), True),
            ("decay_cache", "input", _BF, ("R", 64, 6, 128), True),
            ("normalized_key", "input", _BF, ("R", 64, 6, 128), True),
            ("gated", "output", _BF, ("C", 64, 128), False),
        )
    ),
    dimensions=tuple(
        ShapeConstraint(name, 1, maximum)
        for name, maximum in (
            ("C", _MAX // 128),
            ("B", _MAX // 64),
            ("Bplus1", _MAX // 64 + 1),
            ("P", _MAX),
            ("R", _MAX),
        )
    ),
    dtype_signatures=(_NATIVE_DTYPES,),
    attributes=(
        AttributeParameter("lower_bound", "float64", -5.0, -5.0, 0.0),
        AttributeParameter("norm_eps", "float64", 1e-6, 0.0),
    ),
)


def _implementations(target):
    graph = {}
    if target == "Ascend910B":
        # This evidence is intentionally A2-specific; A3 remains blocked until
        # its own replay acceptance has been recorded on Ascend910C hardware.
        graph = {
            "graph_capability": GraphCapability.CAPTURE_SAFE,
            "graph_replay": GraphReplaySpec(
                validated_kernel_id=f"ascendc/glm/glm_kda_pd_verify/catlass/{target}",
                validation_tests=(
                    "tests/operators/models/glm/test_glm_kda_pd_verify.py::test_graph_device_metadata[1]",
                    "tests/operators/models/glm/test_glm_kda_pd_verify.py::test_graph_device_metadata[10]",
                ),
                validated_environment="Ascend910B3; CANN 9.2.0; torch 2.12.0+cpu; torch_npu 2.12.0; 2026-12-12",
                strategy="none",
            ),
        }
    return AscendCImplementation.for_targets(
        operator=OPERATOR,
        name="catlass",
        default_target="Ascend910B" if target == "Ascend910B" else None,
        support=Support(
            soc_models=(target,),
            dtypes=(_BF, _FP, _I32),
            physical_layouts=("ND",),
            dtype_signatures=_PUBLIC_DTYPES,
            dimensions={
                "C": DimRange(1, _MAX // 128),
                "H": DimRange(64, 64),
                "B": DimRange(1, _MAX // 64),
                "Bplus1": DimRange(2, _MAX // 64 + 1),
                "P": DimRange(1, _MAX),
                "R": DimRange(1, _MAX),
            },
        ),
        build=BuildConfig(
            device="op_kernel/glm_kda_pd_verify.cpp",
            host=("op_host/glm_kda_pd_verify_def.cpp",),
            op_type="FiGlmKdaPdVerify",
            tiling="TilingFiGlmKdaPdVerify",
            implementation="catlass",
            task_type="aic_aiv",
            sync_policy="cross_core_flags",
            dependencies=(BuildDependency(name="catlass", revision=CATLASS_REVISION),),
            definitions=("CATLASS_ARCH=2201",),
            compile_options=("-O2", "--cce-auto-sync=off"),
            link_options=("-lascendcl",),
            device_entry="fi_glm_kda_pd_verify",
            host_entry="aclnnFiGlmKdaPdVerify",
            launch_abi="aclnn.glm_kda_pd_verify.v3",
            package_vendor="flashinfer_glm_kda_pd_verify",
            recipe_id="glm_kda_pd_verify",
        ),
        binding=_BINDING,
        runner_factory=make_runner,
        admission=_admission,
        workspace_bound=256 * 1024 * 1024,
        allow_jit_fallback=False,
        **graph,
    )


IMPLEMENTATIONS = tuple(impl for target in ARCH22_SOCS for impl in _implementations(target))

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind
