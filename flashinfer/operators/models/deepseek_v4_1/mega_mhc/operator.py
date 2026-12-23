"""Fused four-way residual mix, mix-coefficient update and RMSNorm projection.

The computation is the mHC layer of DeepSeek-V4, with nine inputs and seven outputs:

  new_residual[t,i,d] = BF16(post_mix[t,i] * x[t,d] + sum_j comb_res_mix[t,j,i] * residual[t,j,d])
  logits = RMSNorm(new_residual[t,:].flatten()) @ fn.T * mix_scales + mix_bases
  new_previous_mix[t,:4] = sigmoid(logits[:4]) + hc_pre_eps
  new_post_mix[t,i]     = hc_post_scale * sigmoid(logits[4 + i])
  new_comb_res_mix      = Sinkhorn(softmax(logits[8:].reshape(4, 4)) + sinkhorn_eps),
                            sinkhorn_iters iterations
  y[t,d]                = BF16(RMSNorm(sum_i previous_mix[t,i] * new_residual[t,i,d]) * rmsnorm_weight
                              * rmsnorm_scale)
  y_fp8[t,d], y_sf      = y[t,d] quantized to FP8 E4M3 per 32 elements of d; the scale of a block is a
                          power of two (2^ceil(log2(amax / 448))), kept as its exponent

Every 32 elements of a row share one scale. Two adjacent scale bytes form one int16 of y_sf, in the order
of the row. y_sf has ``[T, H / 64]`` elements when ``y_sf_layout`` is ``"row"``: element ``[t, c]`` holds
the scales of elements ``32c`` to ``32c + 63`` of token ``t``. For ``"col"`` the tensor has ``4 * ceil(T / 4)``
rows in storage; the entry returns it as a view of shape ``[T, H / 64]`` with strides ``(1, 4 * ceil(T / 4))``,
in which element ``[t, c]`` lies at offset ``t + c * 4 * ceil(T / 4)``. This is the layout of ``y_gemm_sf`` in
DeepGEMM-Ascend; the rows of the storage from ``T`` on are padding and are not written. ``"row"`` is the
layout of ``y_routed_sf`` there.

The constants of the layer are attributes. ``rmsnorm_scale`` defaults to 1, the value the kernel was
called with before the attribute existed; the other defaults are the values of the test of DeepGEMM-Ascend
for this kernel. The callers pass the values of the model.

The operator package stores the scale factors row-major only, because a second layout would double the
kernels it has to compile within the time limit of its build. It also always stores ``y`` as BF16 and as
FP8. The column-major layout, skipping the final store of ``y`` (``y_bf16=False``, for the callers that use
the FP8 output only) and skipping the FP8 output with its scale factors (``y_fp8=False``, for the callers
that use ``y`` only) are compiled for the shape at run time; asking for any of them together with the
package raises a ``ValueError``. With ``y_fp8=False`` the returned ``y_fp8`` and ``y_sf`` are not written.

The kernel is compiled at run time for the shape of a call by default. The operator package,
compiled ahead of time for a fixed set of hidden sizes, is used when FLASHINFER_NPU_JIT_DISABLE=1
is set or when the machine has no tool chain for the run-time compiler.
"""

import math
import warnings

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

MF = 24  # projected coefficient rows: 4(pre) + 4(post) + 16(comb)
STREAMS = 4
# The kernel variants are compiled for the hidden sizes that are multiples of HIDDEN_STEP from
# HIDDEN_MIN to HIDDEN_MAX, and cover a limited token count
HIDDEN_MIN = 2048
HIDDEN_MAX = 7168
HIDDEN_STEP = 512
HIDDEN_SIZES = tuple(range(HIDDEN_MIN, HIDDEN_MAX + 1, HIDDEN_STEP))
MAX_TOKENS = 8192

OP = "deepseek_v4_1.mega_mhc"
PUBLIC_INPUT_NAMES = (
    "x",
    "residual",
    "previous_mix",
    "post_mix",
    "comb_res_mix",
    "fn",
    "mix_scales",
    "mix_bases",
    "rmsnorm_weight",
)
PUBLIC_ATTRIBUTE_NAMES = (
    "sinkhorn_iters",
    "rmsnorm_eps",
    "hc_norm_eps",
    "hc_pre_eps",
    "hc_post_scale",
    "sinkhorn_eps",
    "rmsnorm_scale",
    "y_sf_layout",
    "y_bf16",
    "y_fp8",
)
# The layouts of the scale factors of the FP8 output, named as in the test of DeepGEMM-Ascend
SF_LAYOUTS = ("row", "col")
__all__ = ["mega_mhc"]
NATIVE_ATTRIBUTE_NAMES = (
    "sinkhornIters",
    "rmsnormEps",
    "hcNormEps",
    "hcPreEps",
    "hcPostScale",
    "sinkhornEps",
    "rmsnormScale",
    "ySfLayout",
    "yBf16",
    "yFp8",
)
ATTRIBUTE_DEFAULTS = {
    "sinkhorn_iters": 20,
    "rmsnorm_eps": 7e-6,
    "hc_norm_eps": 2e-5,
    "hc_pre_eps": 3e-4,
    "hc_post_scale": 1.25,
    "sinkhorn_eps": 2e-6,
    "rmsnorm_scale": 1.0,
    "y_sf_layout": "row",
    "y_bf16": True,
    "y_fp8": True,
}


def sf_storage_shape(tokens, hidden, layout):
    """The stored shape of y_sf: the logical one for the row-major layout, or the padded rows of the
    column-major storage, which the entry returns as a strided view (see ``sf_view``).
    """
    return (tokens, hidden // 64) if layout == "row" else ((tokens + 3) // 4 * 4, hidden // 64)


def sf_view(tokens, hidden, stored):
    """The logical y_sf of the column-major storage: ``[T, H / 64]`` with the strides ``(1, 4 * ceil(T / 4))``
    of ``y_gemm_sf`` in DeepGEMM-Ascend.
    """
    return stored.as_strided((tokens, hidden // 64), (1, (tokens + 3) // 4 * 4))


def infer(arguments, layouts):
    x = arguments["x"]
    residual = arguments["residual"]
    previous_mix = arguments["previous_mix"]
    post_mix = arguments["post_mix"]
    comb_res_mix = arguments["comb_res_mix"]
    fn = arguments["fn"]
    mix_scales = arguments["mix_scales"]
    mix_bases = arguments["mix_bases"]
    rmsnorm_weight = arguments["rmsnorm_weight"]
    if x.ndim != 2 or min(x.shape) <= 0:
        raise ValueError("x requires positive [T, H] dimensions")
    t, h = x.shape
    if h not in HIDDEN_SIZES:
        raise ValueError("H must be a multiple of %d from %d to %d, got %d" % (HIDDEN_STEP, HIDDEN_MIN, HIDDEN_MAX, h))
    if t > MAX_TOKENS:
        raise ValueError("T must be at most %d in this version, got %d" % (MAX_TOKENS, t))
    for tensor, name, shape in (
        (residual, "residual", (t, STREAMS, h)),
        (previous_mix, "previous_mix", (t, STREAMS)),
        (post_mix, "post_mix", (t, STREAMS, 1)),
        (comb_res_mix, "comb_res_mix", (t, STREAMS, STREAMS)),
        (fn, "fn", (MF, STREAMS * h)),
        (mix_scales, "mix_scales", (3,)),
        (mix_bases, "mix_bases", (MF,)),
        (rmsnorm_weight, "rmsnorm_weight", (h,)),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError("%s requires shape %s" % (name, shape))
    for tensor, name, dtype in (
        (x, "x", "bfloat16"),
        (residual, "residual", "bfloat16"),
        (previous_mix, "previous_mix", "float32"),
        (post_mix, "post_mix", "float32"),
        (comb_res_mix, "comb_res_mix", "float32"),
        (fn, "fn", "float32"),
        (mix_scales, "mix_scales", "float32"),
        (mix_bases, "mix_bases", "float32"),
        (rmsnorm_weight, "rmsnorm_weight", "bfloat16"),
    ):
        if str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError("%s requires %s dtype" % (name, dtype))
    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("mega_mhc requires contiguous ND tensors")
    if arguments["y_sf_layout"] not in SF_LAYOUTS:
        raise ValueError(
            "y_sf_layout must be one of %s, got %r" % (", ".join(map(repr, SF_LAYOUTS)), arguments["y_sf_layout"])
        )
    if arguments["y_bf16"] is not True and arguments["y_bf16"] is not False:
        raise ValueError("y_bf16 must be True or False")
    if arguments["y_fp8"] is not True and arguments["y_fp8"] is not False:
        raise ValueError("y_fp8 must be True or False")
    if arguments["y_bf16"] is False and arguments["y_fp8"] is False:
        raise ValueError("y_bf16 and y_fp8 cannot both be False: the kernel has to store y in one of the two")
    outputs = (
        OutputSpec((t, STREAMS, h), "bfloat16", x.device),
        OutputSpec((t, STREAMS, 1), "float32", x.device),
        OutputSpec((t, STREAMS, STREAMS), "float32", x.device),
        OutputSpec((t, h), "bfloat16", x.device),
        OutputSpec((t, STREAMS), "float32", x.device),
        OutputSpec((t, h), "float8_e4m3fn", x.device),
        # The column stride of the column-major layout is a multiple of four, as DeepGEMM requires
        OutputSpec(sf_storage_shape(t, h, arguments["y_sf_layout"]), "int16", x.device),
    )
    attributes = {native: arguments[name] for name, native in zip(PUBLIC_ATTRIBUTE_NAMES, NATIVE_ATTRIBUTE_NAMES)}
    return Invocation(
        tuple(arguments[name] for name in PUBLIC_INPUT_NAMES),
        outputs,
        attributes,
        InferenceSpec(compute_dtype="float32", accumulator_dtype="float32"),
    )


def validate_values(arguments):
    iters = arguments["sinkhorn_iters"]
    if type(iters) is not int or iters < 1:
        raise ValueError("sinkhorn_iters must be an integer >= 1")
    for name in ("rmsnorm_eps", "hc_norm_eps", "hc_pre_eps", "sinkhorn_eps"):
        value = arguments[name]
        if type(value) not in (int, float) or not value > 0:
            raise ValueError(name + " must be > 0")
    scale = arguments["hc_post_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("hc_post_scale must be a finite number")
    scale = arguments["rmsnorm_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("rmsnorm_scale must be a finite number")


OUTPUT_NAMES = (
    "new_residual",
    "new_post_mix",
    "new_comb_res_mix",
    "y",
    "new_previous_mix",
    "y_fp8",
    "y_sf",
)
# The out schema has a bool named y_fp8. Give the tensor a distinct keyword so both
# survive the conversion of positional arguments into the execution dictionary.
_TORCH_OUT_NAMES = tuple("y_fp8_out" if name == "y_fp8" else name for name in OUTPUT_NAMES)
# The schemas of the two Torch entries. They are the ones the framework derives from a logical schema:
# the attributes as positional parameters with their defaults, the framework's two selection
# parameters as keywords, and for the out variant the outputs after the inputs
_TORCH_INPUTS = (
    "Tensor x",
    "Tensor residual",
    "Tensor previous_mix",
    "Tensor post_mix",
    "Tensor comb_res_mix",
    "Tensor fn",
    "Tensor mix_scales",
    "Tensor mix_bases",
    "Tensor rmsnorm_weight",
)
_TORCH_ATTRIBUTES = (
    "int sinkhorn_iters=20",
    "float rmsnorm_eps=7e-06",
    "float hc_norm_eps=2e-05",
    "float hc_pre_eps=0.0003",
    "float hc_post_scale=1.25",
    "float sinkhorn_eps=2e-06",
    "float rmsnorm_scale=1.0",
    'str y_sf_layout="row"',
    "bool y_bf16=True",
    "bool y_fp8=True",
)
_TORCH_OUTPUTS = (
    "Tensor(a!) new_residual",
    "Tensor(b!) new_post_mix",
    "Tensor(c!) new_comb_res_mix",
    "Tensor(d!) y",
    "Tensor(e!) new_previous_mix",
    "Tensor(f!) y_fp8_out",
    "Tensor(g!) y_sf",
)
# One fresh Tensor per output in the declaration of the operator
TORCH_SCHEMA = "(%s, %s, *, str? backend=None, str? kernel_id=None) -> (%s)" % (
    ", ".join(_TORCH_INPUTS),
    ", ".join(_TORCH_ATTRIBUTES),
    ", ".join(["Tensor"] * len(_TORCH_OUTPUTS)),
)
TORCH_SCHEMA_OUT = "(%s, %s, %s, *, str? backend=None, str? kernel_id=None) -> ()" % (
    ", ".join(_TORCH_INPUTS),
    ", ".join(_TORCH_OUTPUTS),
    ", ".join(_TORCH_ATTRIBUTES),
)
_warned_package = False


def _shape_jit(inputs, attributes, outputs):
    """The outputs of the run-time compiled kernel, or None when this machine has no tool chain for it.

    ``outputs`` is None for allocated outputs, or the tensors given to the out variant. The package is
    used without an error when the tool chain is missing; this is reported once.
    """
    global _warned_package
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc.shape_jit import (
        ShapeJitUnavailable,
        launch,
    )

    try:
        return launch(inputs, attributes, outputs)
    except ShapeJitUnavailable as error:
        if not _warned_package:
            _warned_package = True
            warnings.warn(
                "mega_mhc uses the operator package: " + str(error),
                RuntimeWarning,
                stacklevel=4,
            )
        return None


def _execute(arguments):
    """Run the kernel compiled at run time; use the operator package through the framework otherwise.

    The package is used when FLASHINFER_NPU_JIT_DISABLE=1 is set, when a backend or a kernel is asked
    for, or when the tool chain of the run-time compiler is missing. The package has the row-major
    scale factors only and always stores ``y`` as BF16 and as FP8; the column-major layout, ``y_bf16=False``
    and ``y_fp8=False`` are refused when the package is asked for explicitly.
    """
    from flashinfer import config
    from flashinfer.operators import runtime

    package_forced = arguments["backend"] is not None or arguments["kernel_id"] is not None or config.jit_disabled()
    if package_forced and (
        arguments["y_sf_layout"] == "col" or arguments["y_bf16"] is False or arguments["y_fp8"] is False
    ):
        raise ValueError(
            "the operator package stores the scale factors row-major only and always stores y as BF16 "
            "and as FP8: y_sf_layout='col', y_bf16=False and y_fp8=False need the kernel compiled at "
            "run time, which is off "
            "(FLASHINFER_NPU_JIT_DISABLE, backend or kernel_id)"
        )
    if not package_forced:
        OPERATOR.validate_values(arguments)
        tensors, invocation = runtime.metadata(OP, arguments, check_layouts=True)
        outputs = tuple(tensors[len(invocation.inputs) :]) if arguments["out"] is not None else None
        result = _shape_jit(
            invocation.inputs,
            {name: arguments[name] for name in PUBLIC_ATTRIBUTE_NAMES},
            outputs,
        )
        if result is not None:
            return _sf_view_of(tuple(result), arguments)
    return runtime.execute(OP, arguments)


def _sf_view_of(outputs, arguments):
    """The column-major scale factors are returned as the strided view of their storage."""
    if arguments["y_sf_layout"] != "col":
        return outputs
    tokens, hidden = arguments["x"].shape
    return tuple(outputs[:-1]) + (sf_view(tokens, hidden, outputs[-1]),)


def _register_torch_entries():
    """Register the Torch entries of the operators of the repository, once."""
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()


# A Torch compiler runs this function while it traces a call of the public entry, so that the Torch entry of
# the operator exists when the compiler meets it, and does not trace into it: the registration takes a lock,
# which a compiler cannot trace.
_register_torch_entries._dynamo_marked_constant = True


def mega_mhc(
    x,
    residual,
    previous_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
    *,
    sinkhorn_iters=20,
    rmsnorm_eps=7e-6,
    hc_norm_eps=2e-5,
    hc_pre_eps=3e-4,
    hc_post_scale=1.25,
    sinkhorn_eps=2e-6,
    rmsnorm_scale=1.0,
    y_sf_layout="row",
    y_bf16=True,
    y_fp8=True,
    out=None,
    backend=None,
    kernel_id=None,
):
    """The mHC layer of DeepSeek-V4 for ``x`` and the four residual streams ``residual``.

    Returns ``new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf``. ``y_fp8`` is
    ``y`` quantized to FP8 and ``y_sf`` holds its scale factors, in the layout ``y_sf_layout`` selects.
    With ``y_bf16=False`` the kernel skips its final store of ``y``; the other six outputs are the same.
    ``y`` is still the buffer in which the main loop passes the mixed new residual to the final
    normalization, so it does not hold the output afterwards. With ``y_fp8=False`` the kernel skips the
    quantization: the first five outputs are the same, and the returned ``y_fp8`` and ``y_sf`` are not
    written. The two cannot both be ``False``. ``out`` may give the seven output tensors to
    write instead; ``backend`` and ``kernel_id`` select an implementation of the operator package and
    bypass the kernel compiled at run time.
    """
    arguments = dict(
        zip(
            PUBLIC_INPUT_NAMES + PUBLIC_ATTRIBUTE_NAMES,
            (
                x,
                residual,
                previous_mix,
                post_mix,
                comb_res_mix,
                fn,
                mix_scales,
                mix_bases,
                rmsnorm_weight,
                sinkhorn_iters,
                rmsnorm_eps,
                hc_norm_eps,
                hc_pre_eps,
                hc_post_scale,
                sinkhorn_eps,
                rmsnorm_scale,
                y_sf_layout,
                y_bf16,
                y_fp8,
            ),
        )
    )
    arguments.update(out=out, backend=backend, kernel_id=kernel_id)
    import torch

    if torch.compiler.is_compiling():
        # A Torch compiler cannot trace the kernel compiled at run time, which looks for files and asks the
        # device for its properties. The Torch registration of the operator has an implementation for the
        # fake tensors of a compiled graph; when the graph runs, it takes the same path as this function.
        _register_torch_entries()
        values = [arguments[name] for name in PUBLIC_INPUT_NAMES + PUBLIC_ATTRIBUTE_NAMES]
        if out is None:
            return torch.ops.flashinfer.mega_mhc(*values, backend=backend, kernel_id=kernel_id)
        torch.ops.flashinfer.mega_mhc_out(
            *values[: len(PUBLIC_INPUT_NAMES)],
            *out,
            *values[len(PUBLIC_INPUT_NAMES) :],
            backend=backend,
            kernel_id=kernel_id,
        )
        return tuple(out)
    return _execute(arguments)


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    def arguments_of(out_variant, *args, **kwargs):
        names = PUBLIC_INPUT_NAMES + (_TORCH_OUT_NAMES if out_variant else ()) + PUBLIC_ATTRIBUTE_NAMES
        # Torch passes the attributes that are left at their default values to no Python function
        values = list(args) + [kwargs.pop(name, ATTRIBUTE_DEFAULTS[name]) for name in names[len(args) :]]
        if kwargs.keys() - {"backend", "kernel_id"} or len(values) != len(names):
            raise TypeError("unexpected arguments for mega_mhc")
        result = dict(zip(names, values))
        result.update(
            out=None,
            backend=kwargs.pop("backend", None),
            kernel_id=kwargs.pop("kernel_id", None),
        )
        return result

    def device(*args, **kwargs):
        return _execute(arguments_of(False, *args, **kwargs))

    def device_out(*args, **kwargs):
        arguments = arguments_of(True, *args, **kwargs)
        arguments["out"] = tuple(arguments.pop(name) for name in _TORCH_OUT_NAMES)
        _execute(arguments)

    def meta(*args, **kwargs):
        from flashinfer.operators import runtime

        return runtime.fake(OP, arguments_of(False, *args, **kwargs))

    return (
        AscendCOp("flashinfer::mega_mhc", TORCH_SCHEMA, device, meta),
        AscendCOp(
            "flashinfer::mega_mhc_out",
            TORCH_SCHEMA_OUT,
            device_out,
            lambda *a, **k: None,
            _TORCH_OUT_NAMES,
        ),
    )


OPERATOR = OperatorDefinition(
    name="mega_mhc",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    public_entry="flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator:mega_mhc",
    torch_declarations=torch_declarations,
    tensor_shapes=(
        ("T", "H"),
        ("T", "R", "H"),
        ("T", "R"),
        ("T", "R", "ONE"),
        ("T", "R", "R"),
        ("MF", "C"),
        ("THREE",),
        ("MF",),
        ("H",),
        ("T", "R", "H"),
        ("T", "R", "ONE"),
        ("T", "R", "R"),
        ("T", "H"),
        ("T", "R"),
        ("T", "H"),
        ("T", "H64"),
    ),
    description=(
        "Mix four residual streams, update the pre/post/combination mix "
        "coefficients (sigmoid + 4x4 Sinkhorn) and normalize the result with a "
        "24x4H FP32 projection; y is also quantized to FP8 with UE8M0 scale factors. "
        "The hidden size is a multiple of 512 from 2048 to 7168."
    ),
)
