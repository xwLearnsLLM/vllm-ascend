"""Ascend C implementation of deepseek_v4_1.mega_mhc (Ascend950 with 28, 32 or 36 Cube cores).

The kernel is the mega_mhc kernel of DeepGEMM-Ascend under
``csrc/kernels/models/deepseek_v4_1/mega_mhc/op_kernel/deep_gemm/``. It is compiled in
one variant per block configuration that its host plan can choose for a Cube
core count, a token count and a hidden size; the tiling selects the variant.
The hidden sizes are the multiples of 512 from 2048 to 7168.
"""

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.operators.author_api import DimRange, Support
from flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator import (
    ATTRIBUTE_DEFAULTS,
    HIDDEN_MAX,
    HIDDEN_MIN,
    HIDDEN_STEP,
    MAX_TOKENS,
    MF,
    OPERATOR,
    STREAMS,
)
from flashinfer.runtime import CapabilityCase
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from .runner import make_runner

FLOAT_MAX = 3.4028234663852886e38
# The constants of the layer, in the order of the attributes of the operator definition
ATTRIBUTES = (
    AttributeParameter(
        name="sinkhornIters",
        dtype="int64",
        default=ATTRIBUTE_DEFAULTS["sinkhorn_iters"],
        minimum=1,
        maximum=2**63 - 1,
    ),
    AttributeParameter(
        name="rmsnormEps",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["rmsnorm_eps"],
        minimum=0.0,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(
        name="hcNormEps",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["hc_norm_eps"],
        minimum=0.0,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(
        name="hcPreEps",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["hc_pre_eps"],
        minimum=0.0,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(
        name="hcPostScale",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["hc_post_scale"],
        minimum=-FLOAT_MAX,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(
        name="sinkhornEps",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["sinkhorn_eps"],
        minimum=0.0,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(
        name="rmsnormScale",
        dtype="float64",
        default=ATTRIBUTE_DEFAULTS["rmsnorm_scale"],
        minimum=-FLOAT_MAX,
        maximum=FLOAT_MAX,
    ),
    AttributeParameter(name="ySfLayout", dtype="string", default=ATTRIBUTE_DEFAULTS["y_sf_layout"]),
    AttributeParameter(name="yBf16", dtype="bool", default=ATTRIBUTE_DEFAULTS["y_bf16"]),
    AttributeParameter(name="yFp8", dtype="bool", default=ATTRIBUTE_DEFAULTS["y_fp8"]),
)

# Inputs followed by the seven outputs, in NativeBinding order.
DTYPE_SIGNATURE = (
    "bfloat16",
    "bfloat16",
    "float32",
    "float32",
    "float32",
    "float32",
    "float32",
    "float32",
    "bfloat16",
    "bfloat16",
    "float32",
    "float32",
    "bfloat16",
    "float32",
    "float8_e4m3fn",
    "int16",
)

# The workspace holds the FP32 partial sums of the Cube cores: 26 values per
# row of 64 tokens per K split, 5,963,776 bytes at the largest token count with
# seven splits. The system workspace (about 16 MiB) precedes it.
MAX_WORKSPACE_BYTES = 24 * 1024 * 1024


IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    support=Support(
        dimensions={
            "T": DimRange(1, MAX_TOKENS),
            "H": DimRange(HIDDEN_MIN, HIDDEN_MAX, HIDDEN_STEP),
            "R": DimRange(STREAMS, STREAMS),
            "ONE": DimRange(1, 1),
            "MF": DimRange(MF, MF),
            "THREE": DimRange(3, 3),
            "C": DimRange(STREAMS * HIDDEN_MIN, STREAMS * HIDDEN_MAX, STREAMS * HIDDEN_STEP),
            # The scale factors of the FP8 output: one row of H / 64 words per token
            "H64": DimRange(HIDDEN_MIN // 64, HIDDEN_MAX // 64, HIDDEN_STEP // 64),
        },
        dtypes=("bfloat16", "float32", "float8_e4m3fn", "int16"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="mhc_mega_mhc_deep_gemm",
                dtype_signatures=(DTYPE_SIGNATURE,),
                compute_dtypes=("float32", "float8_e4m3fn"),
                accumulator_dtypes=("float32",),
            ),
        ),
        contiguous=True,
    ),
    build=BuildConfig(
        device="op_kernel/mega_mhc_deep_gemm.cpp",
        host=("op_host/fi_mega_mhc_deep_gemm.cpp",),
        op_type="FiMegaMhcDeepGemm",
        tiling="TilingMegaMhcDeepGemm",
        cmake="CMakeLists.txt",
        # The kernel is a mixed Cube/Vector kernel that synchronizes itself.
        task_type="aic_aiv",
        sync_policy="cross_core_flags",
        compile_options=("--cce-auto-sync=off",),
        device_entry="fi_mega_mhc_deep_gemm",
        host_entry="aclnnFiMegaMhcDeepGemm",
        package_vendor="flashinfer_mega_mhc_deep_gemm",
        recipe_id="mega_mhc_deep_gemm",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(name="x", role="input", dtype="bfloat16", shape=("T", "H")),
            TensorParameter(name="residual", role="input", dtype="bfloat16", shape=("T", "R", "H")),
            TensorParameter(name="previous_mix", role="input", dtype="float32", shape=("T", "R")),
            TensorParameter(name="post_mix", role="input", dtype="float32", shape=("T", "R", "ONE")),
            TensorParameter(
                name="comb_res_mix",
                role="input",
                dtype="float32",
                shape=("T", "R", "R"),
            ),
            TensorParameter(name="fn", role="input", dtype="float32", shape=("MF", "C")),
            TensorParameter(name="mix_scales", role="input", dtype="float32", shape=("THREE",)),
            TensorParameter(name="mix_bases", role="input", dtype="float32", shape=("MF",)),
            TensorParameter(name="rmsnorm_weight", role="input", dtype="bfloat16", shape=("H",)),
            TensorParameter(
                name="new_residual",
                role="output",
                dtype="bfloat16",
                shape=("T", "R", "H"),
            ),
            TensorParameter(
                name="new_post_mix",
                role="output",
                dtype="float32",
                shape=("T", "R", "ONE"),
            ),
            TensorParameter(
                name="new_comb_res_mix",
                role="output",
                dtype="float32",
                shape=("T", "R", "R"),
            ),
            TensorParameter(name="y", role="output", dtype="bfloat16", shape=("T", "H")),
            TensorParameter(
                name="new_previous_mix",
                role="output",
                dtype="float32",
                shape=("T", "R"),
            ),
            TensorParameter(name="y_fp8", role="output", dtype="float8_e4m3fn", shape=("T", "H")),
            TensorParameter(name="y_sf", role="output", dtype="int16", shape=("T", "H64")),
        ),
        dimensions=(
            ShapeConstraint(name="T", minimum=1, maximum=MAX_TOKENS),
            ShapeConstraint(
                name="H",
                minimum=HIDDEN_MIN,
                maximum=HIDDEN_MAX,
                multiple_of=HIDDEN_STEP,
            ),
            ShapeConstraint(name="R", minimum=STREAMS, maximum=STREAMS),
            ShapeConstraint(name="ONE", minimum=1, maximum=1),
            ShapeConstraint(name="MF", minimum=MF, maximum=MF),
            ShapeConstraint(name="THREE", minimum=3, maximum=3),
            ShapeConstraint(
                name="C",
                minimum=STREAMS * HIDDEN_MIN,
                maximum=STREAMS * HIDDEN_MAX,
                multiple_of=STREAMS * HIDDEN_STEP,
            ),
            ShapeConstraint(
                name="H64",
                minimum=HIDDEN_MIN // 64,
                maximum=HIDDEN_MAX // 64,
                multiple_of=HIDDEN_STEP // 64,
            ),
        ),
        dtype_signatures=(DTYPE_SIGNATURE,),
        attributes=ATTRIBUTES,
    ),
    runner_factory=make_runner,
    workspace_bound=MAX_WORKSPACE_BYTES,
    allow_jit_fallback=False,
)

IMPLEMENTATIONS = (IMPLEMENTATION,)
NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind


def capability():
    return NATIVE.capability
