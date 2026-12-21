"""DS4.1 MLA prolog: fused projection, norm, quantization and RoPE.

The public contract is one BF16 token block ``x`` of shape ``[T, 5120]`` with
``T`` in ``[1, 65536]`` and a local Q head count ``q_head_num`` in ``[1, 64]``.
The KV row is always scattered into ``kv_cache`` in place: the kernel writes the
512 values of each token to the cache row addressed by ``cache_index[T, 2]``.
There is no fresh KV output and no diagnostic mode. Rows not addressed by
``cache_index`` are untouched sentinels.

The fused chain is:

1. ``x @ w_qa.T`` then RMSNorm with ``norm_weight_qa``; the same BF16
   normalized row is the required output ``qr_out[T, 1280] = q_norm(wq_a(x))``;
2. dynamic per-token INT8 quantization of the normalized Q-LoRA activation;
3. INT8 ``@ w_qb`` with per-token and per-output-channel dequantization;
4. partial RoPE on the last 64 of 512 head channels, producing
   ``q_out[T, q_head_num, 512]``;
5. ``x @ w_kv.T`` then RMSNorm with ``norm_weight_kv``, partial RoPE, and an
   in-place scatter of the 512 values into the ``kv_cache`` rows addressed by
   ``cache_index[T, 2]`` (``page`` then ``row``). ``kv_cache`` is
   ``[P, B, 1, 512]``: the caller chooses the page count P and the slots per
   page B, only the 512-value row width is fixed.

``rms_norm_eps`` is the FP32 epsilon added to both RMSNorm branches; the
default ``1e-6`` preserves the frozen contract and DS4.1 callers may pass
``1e-20``. It must be finite and strictly positive.

``q_head_num`` is the local Q head count in ``[1, 64]`` (default ``64``). TP
sharding is the caller's responsibility: one device processes only its local
heads and never communicates across cards. ``w_qa`` is BF16 ``[1280, 5120]``
and ``w_kv`` is BF16 ``[512, 5120]``; each is plain ND by default and may be
independently passed with FRACTAL_NZ storage (same logical shape) to use the
pre-packed fractal L1 copy. ``w_qb`` is
``[q_head_num*16, 80, 16, 32]`` INT8 FRACTAL_NZ, ``w_qb_dscale`` is
``[q_head_num*512]``, ``q_out`` is ``[T, q_head_num, 512]`` and ``qr_out``
stays ``[T, 1280]`` because Q-LoRA is not sharded. The default ``64`` keeps the
previous byte-exact device behavior.

``w_qb_dscale`` is required for the INT8 ``w_qb``: it is the per-output-channel
dequantization scale. The Python entry keeps an optional ``None`` default, but
``None`` is rejected at the Torch implementation boundary; there is no
identity-scale fallback.

The public Torch schemas declare the in-place update of the ``kv_cache`` input.
The direct operator capability binding includes these schemas and their write
aliases.
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec, QuantSpec

OP = "deepseek_v41.mla_prolog_a3"
HIDDEN = 5120
Q_LORA = 1280
KV_LORA = 512
HEAD_DIM = 512
DEFAULT_HEAD_NUM = 64
MAX_HEAD_NUM = 64
MIN_HEAD_NUM = 1
NOPE_DIM = 448
ROPE_DIM = 64
# Default cache geometry used by the numeric cases. kv_cache itself accepts any
# [P, B, 1, 512] with positive extents; the row width is fixed.
CACHE_PAGES = 22594
CACHE_ROWS = 128
MIN_T = 1
MAX_T = 65536
# cache_index (page, row) is int32 on the device side.
MAX_CACHE_EXTENT = 2**31 - 1


def q_out_dim(q_head_num=DEFAULT_HEAD_NUM):
    """Q-B output channels (GEMM N) for one token and ``q_head_num`` heads."""
    return int(q_head_num) * HEAD_DIM


def w_qb_nz_shape(q_head_num=DEFAULT_HEAD_NUM):
    """FRACTAL_NZ shape of the INT8 Q-B weight for ``q_head_num`` heads."""
    return (q_out_dim(q_head_num) // 32, Q_LORA // 16, 16, 32)


def _head_num(value):
    """Reject head counts the kernel cannot represent (also rejects bool)."""
    if type(value) is not int or not MIN_HEAD_NUM <= value <= MAX_HEAD_NUM:
        raise ValueError(_HEAD_NUM_ERROR)
    return value


INPUT_NAMES = (
    "x",
    "w_qa",
    "w_qb",
    "w_kv",
    "norm_weight_qa",
    "norm_weight_kv",
    "rope_sin",
    "rope_cos",
    "cache_index",
    "kv_cache",
    "w_qb_dscale",
)
OUTPUT_NAMES = ("q_out", "qr_out")
# rms_norm_eps is a host-side FP32 scalar. The ACLNN attribute carries float64;
# the minimum is the smallest positive float32 normal so zero and negative
# values are rejected at the public boundary.
RMS_NORM_EPS_DEFAULT = 1.0e-6
RMS_NORM_EPS_MINIMUM = 1.1754943508222875e-38
RMS_NORM_EPS_MAXIMUM = 3.4028234663852886e38
_HEAD_NUM_ERROR = "q_head_num must be an integer in [1, 64]"
_W_QB_DSCALE_ERROR = "w_qb_dscale is required: w_qb is INT8 and needs per-channel dequantization scales"
FUSION_OPS = (
    "dual_projection",
    "rms_norm",
    "dynamic_quantize",
    "quant_matmul",
    "partial_rope",
    "kv_cache_scatter",
)
# w_qb is an INT8 weight with one static BF16 scale per logical output channel.
# The other quantized operand is produced inside the fused chain, so it has no
# separate public Tensor binding.
QUANTIZATION = (
    (
        2,
        QuantSpec(
            scheme="symmetric",
            storage_dtype="int8",
            compute_dtype="int8",
            accumulator_dtype="int32",
            scale_dtype="bfloat16",
            granularity="channel",
            axis=(1,),
            physical_layout="NZ",
        ),
    ),
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _tensor_layouts(arguments):
    """Physical layouts of NPU inputs; other devices have no NPU format."""
    import torch

    private = torch._C._get_privateuse1_backend_name()
    tensors = {name: arguments[name] for name in INPUT_NAMES if arguments.get(name) is not None}
    if not any(tensor.device.type == private for tensor in tensors.values()):
        return None
    import torch_npu

    return {
        name: {2: "ND", 29: "NZ"}.get(torch_npu.get_npu_format(tensor), "unknown")
        for name, tensor in tensors.items()
        if tensor.device.type == private
    }


def infer(arguments, layouts):
    """Validate metadata only; never read Tensor values or allocate outputs."""
    (x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache, w_qb_dscale) = (
        arguments[name] for name in INPUT_NAMES
    )
    rms_norm_eps = arguments.get("rms_norm_eps", RMS_NORM_EPS_DEFAULT)
    if type(rms_norm_eps) not in (int, float) or not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
        raise ValueError("rms_norm_eps must be finite and > 0")
    rms_norm_eps = float(rms_norm_eps)
    q_head_num = _head_num(arguments.get("q_head_num", DEFAULT_HEAD_NUM))
    if w_qb_dscale is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    t = int(x.shape[0]) if len(x.shape) == 2 else -1
    if t < MIN_T or t > MAX_T:
        raise ValueError(f"x must have shape [T, 5120] with T in [1, {MAX_T}]")
    expected = {
        "x": (t, HIDDEN),
        "w_qa": (Q_LORA, HIDDEN),
        "w_qb": w_qb_nz_shape(q_head_num),
        "w_kv": (KV_LORA, HIDDEN),
        "norm_weight_qa": (Q_LORA,),
        "norm_weight_kv": (KV_LORA,),
        "rope_sin": (t, 1, 1, ROPE_DIM),
        "rope_cos": (t, 1, 1, ROPE_DIM),
        "cache_index": (t, 2),
        "w_qb_dscale": (q_out_dim(q_head_num),),
    }
    tensors = {
        "x": x,
        "w_qa": w_qa,
        "w_qb": w_qb,
        "w_kv": w_kv,
        "norm_weight_qa": norm_weight_qa,
        "norm_weight_kv": norm_weight_kv,
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
        "cache_index": cache_index,
        "kv_cache": kv_cache,
        "w_qb_dscale": w_qb_dscale,
    }
    devices = {tensor.device for tensor in tensors.values()}
    if len(devices) != 1:
        raise ValueError("all input tensors must be on the same device")
    for name, tensor in tensors.items():
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name, shape in expected.items():
        if _shape(tensors[name]) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {_shape(tensors[name])}")
    # kv_cache is [P, B, 1, 512]: the caller picks the page count P and the
    # token slots per page B, the trailing 1 is the slot dim and the row width
    # stays the KV latent size. cache_index carries (page, row) as int32 in the
    # kernel, so both extents must fit an int32.
    cache_shape = _shape(tensors["kv_cache"])
    if (
        len(cache_shape) != 4
        or cache_shape[2] != 1
        or cache_shape[3] != KV_LORA
        or cache_shape[0] < 1
        or cache_shape[1] < 1
        or cache_shape[0] > MAX_CACHE_EXTENT
        or cache_shape[1] > MAX_CACHE_EXTENT
    ):
        raise ValueError(
            f"kv_cache must have shape [P, B, 1, 512] with positive extents <= {MAX_CACHE_EXTENT}, got {cache_shape}"
        )
    dtypes = {
        "x": "bfloat16",
        "w_qa": "bfloat16",
        "w_qb": "int8",
        "w_kv": "bfloat16",
        "norm_weight_qa": "bfloat16",
        "norm_weight_kv": "bfloat16",
        "rope_sin": "float32",
        "rope_cos": "float32",
        "cache_index": "int32",
        "kv_cache": "bfloat16",
        "w_qb_dscale": "bfloat16",
    }
    for name, dtype in dtypes.items():
        if _dtype(tensors[name]) != dtype:
            raise ValueError(f"{name} requires {dtype}, got {_dtype(tensors[name])}")
    if layouts is not None:
        # w_qa/w_kv each accept ND (default) or pre-packed NZ independently.
        # w_qb is always INT8 FRACTAL_NZ; kv_cache is logically NCL but
        # physically ND.
        expected_layouts = {name: "ND" for name in INPUT_NAMES if name not in ("w_qa", "w_kv", "w_qb")}
        expected_layouts["w_qb"] = "NZ"
        for name, layout in expected_layouts.items():
            if name in layouts and layouts[name] != layout:
                raise ValueError(f"{name} requires {layout} physical layout")
        for name in ("w_qa", "w_kv"):
            if name in layouts and layouts[name] not in ("ND", "NZ"):
                raise ValueError(f"{name} must be ND or NZ with a valid FRACTAL_NZ physical layout")
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec((t, q_head_num, HEAD_DIM), "bfloat16", x.device),
            OutputSpec((t, Q_LORA), "bfloat16", x.device),
        ),
        {
            "rms_norm_eps": rms_norm_eps,
            "q_head_num": q_head_num,
        },
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            quantization=QUANTIZATION,
            fusion_ops=FUSION_OPS,
            features=(
                ("normalization.kind", "rms"),
                ("normalization.affine", True),
            ),
        ),
    )


_NUMPY = None
_NUMPY_CHECKED = False


def _numpy():
    """Optional NumPy for host validation; Torch remains the exact fallback."""
    global _NUMPY, _NUMPY_CHECKED
    if not _NUMPY_CHECKED:
        try:
            import numpy
        except (ImportError, OSError):
            numpy = None
        _NUMPY, _NUMPY_CHECKED = numpy, True
    return _NUMPY


def _host_float(tensor):
    """Download each checked tensor once and resolve negative views."""
    return tensor.detach().cpu().float().resolve_neg()


def _validate_cache_index(cache_index, t, pages, rows, numpy):
    import torch

    cache_index = cache_index.resolve_neg()
    page, row = cache_index[:, 0], cache_index[:, 1]
    contract_fast = cache_index.dtype == torch.int32 and tuple(cache_index.shape) == (t, 2)
    if not contract_fast:
        if bool((page < 0).any()) or bool((page >= pages).any()):
            raise ValueError("cache page index is out of range")
        if bool((row < 0).any()) or bool((row >= rows).any()):
            raise ValueError("cache row index is out of range")
        if torch.unique(cache_index, dim=0).shape[0] != t:
            raise ValueError("cache_index must be unique within one call")
        return
    if numpy is not None:
        try:
            page_array, row_array = page.numpy(), row.numpy()
        except TypeError:
            pass
        else:
            if bool((page_array < 0).any()) or bool((page_array >= pages).any()):
                raise ValueError("cache page index is out of range")
            if bool((row_array < 0).any()) or bool((row_array >= rows).any()):
                raise ValueError("cache row index is out of range")
            linear = page_array.astype(numpy.int64) * rows + row_array
            if numpy.unique(linear).size != t:
                raise ValueError("cache_index must be unique within one call")
            return
    if bool((page < 0).any()) or bool((page >= pages).any()):
        raise ValueError("cache page index is out of range")
    if bool((row < 0).any()) or bool((row >= rows).any()):
        raise ValueError("cache row index is out of range")
    linear = page.long() * rows + row.long()
    ordered = torch.sort(linear).values
    if ordered.numel() > 1 and bool((ordered[1:] == ordered[:-1]).any()):
        raise ValueError("cache_index must be unique within one call")


def validate_values(arguments):
    """Reject cache addresses and encoder values the native kernel cannot use."""
    import torch

    numpy = _numpy()
    for name in INPUT_NAMES:
        tensor = arguments.get(name)
        if tensor is not None and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    x = arguments["x"]
    t = int(x.shape[0])
    if t < MIN_T or t > MAX_T:
        raise ValueError(f"T must be in [1, {MAX_T}]")
    cache_shape = arguments["kv_cache"].shape
    pages, rows = int(cache_shape[0]), int(cache_shape[1])
    _validate_cache_index(arguments["cache_index"].detach().cpu(), t, pages, rows, numpy)
    cos = _host_float(arguments["rope_cos"]).reshape(t, ROPE_DIM)
    sin = _host_float(arguments["rope_sin"]).reshape(t, ROPE_DIM)
    if numpy is not None:
        cos_array, sin_array = cos.numpy(), sin.numpy()
        if not bool((cos_array[:, 0::2] == cos_array[:, 1::2]).all()):
            raise ValueError("rope_cos adjacent even/odd values must be equal")
        if not bool((sin_array[:, 0::2] == sin_array[:, 1::2]).all()):
            raise ValueError("rope_sin adjacent even/odd values must be equal")
    else:
        if not torch.equal(cos[:, 0::2], cos[:, 1::2]):
            raise ValueError("rope_cos adjacent even/odd values must be equal")
        if not torch.equal(sin[:, 0::2], sin[:, 1::2]):
            raise ValueError("rope_sin adjacent even/odd values must be equal")
    if arguments["w_qb_dscale"] is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    scale = _host_float(arguments["w_qb_dscale"])
    if numpy is not None:
        if bool((scale.numpy() < 0).any()):
            raise ValueError("w_qb_dscale must be non-negative")
    elif bool((scale < 0).any()):
        raise ValueError("w_qb_dscale must be non-negative")

    def check_finite(name, value):
        finite = numpy.isfinite(value.numpy()).all() if numpy is not None else torch.isfinite(value).all()
        if not bool(finite):
            raise ValueError(f"{name} must contain only finite values")

    check_finite("norm_weight_qa", _host_float(arguments["norm_weight_qa"]))
    check_finite("norm_weight_kv", _host_float(arguments["norm_weight_kv"]))
    check_finite("rope_cos", cos)
    check_finite("rope_sin", sin)
    check_finite("w_qb_dscale", scale)


def _arguments(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    rms_norm_eps,
    q_head_num=DEFAULT_HEAD_NUM,
):
    return {
        "x": x,
        "w_qa": w_qa,
        "w_qb": w_qb,
        "w_kv": w_kv,
        "norm_weight_qa": norm_weight_qa,
        "norm_weight_kv": norm_weight_kv,
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
        "cache_index": cache_index,
        "kv_cache": kv_cache,
        "w_qb_dscale": w_qb_dscale,
        "rms_norm_eps": rms_norm_eps,
        "q_head_num": q_head_num,
    }


def _check_out(q_out, qr_out, x, q_head_num=DEFAULT_HEAD_NUM):
    import torch

    q_head_num = _head_num(q_head_num)
    t = int(x.shape[0])
    if (
        tuple(q_out.shape) != (t, q_head_num, HEAD_DIM)
        or q_out.dtype != torch.bfloat16
        or q_out.device != x.device
        or not q_out.is_contiguous()
    ):
        raise ValueError("q_out must be contiguous bfloat16 [T,%d,512] on the input device" % q_head_num)
    if (
        tuple(qr_out.shape) != (t, Q_LORA)
        or qr_out.dtype != torch.bfloat16
        or qr_out.device != x.device
        or not qr_out.is_contiguous()
    ):
        raise ValueError("qr_out must be contiguous bfloat16 [T,1280] on the input device")


def _impl(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    q_out=None,
    qr_out=None,
    *,
    rms_norm_eps=RMS_NORM_EPS_DEFAULT,
    q_head_num=DEFAULT_HEAD_NUM,
    backend=None,
    kernel_id=None,
):
    """Eager dispatch shared by the functional and out torch declarations."""
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature, current_hardware
    from flashinfer.runtime.runner import resolve_operator_runner

    if w_qb_dscale is None:
        raise ValueError(_W_QB_DSCALE_ERROR)
    arguments = _arguments(
        x,
        w_qa,
        w_qb,
        w_kv,
        norm_weight_qa,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        w_qb_dscale,
        rms_norm_eps,
        q_head_num,
    )
    validate_values(arguments)
    invocation = infer(arguments, _tensor_layouts(arguments))
    if q_out is None:
        q_out = allocate_output(invocation.outputs[0])
    if qr_out is None:
        qr_out = allocate_output(invocation.outputs[1])
    _check_out(q_out, qr_out, x, q_head_num)
    tensors = invocation.inputs + (q_out, qr_out)

    def request():
        return build_signature(
            OP, tensors, inference=invocation.inference, specializations={"tensor_contract": "supported"}
        )

    # Deferred signature creation lets repeated launches reuse the runtime
    # dispatch cache without rebuilding host-only metadata each time.
    _, runner = resolve_operator_runner(
        OP, tensors, invocation.attributes, request, backend=backend, kernel_id=kernel_id, hardware=current_hardware()
    )
    runner(*tensors, **invocation.attributes)
    return q_out, qr_out


def _mla_prolog(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    *,
    rms_norm_eps=RMS_NORM_EPS_DEFAULT,
    q_head_num=DEFAULT_HEAD_NUM,
    backend=None,
    kernel_id=None,
):
    return _impl(
        x,
        w_qa,
        w_qb,
        w_kv,
        norm_weight_qa,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        w_qb_dscale,
        rms_norm_eps=rms_norm_eps,
        q_head_num=q_head_num,
        backend=backend,
        kernel_id=kernel_id,
    )


def _mla_prolog_out(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    q_out,
    qr_out,
    *,
    rms_norm_eps=RMS_NORM_EPS_DEFAULT,
    q_head_num=DEFAULT_HEAD_NUM,
    backend=None,
    kernel_id=None,
):
    _impl(
        x,
        w_qa,
        w_qb,
        w_kv,
        norm_weight_qa,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        w_qb_dscale,
        q_out=q_out,
        qr_out=qr_out,
        rms_norm_eps=rms_norm_eps,
        q_head_num=q_head_num,
        backend=backend,
        kernel_id=kernel_id,
    )


def _mla_prolog_meta(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    *,
    rms_norm_eps=RMS_NORM_EPS_DEFAULT,
    q_head_num=DEFAULT_HEAD_NUM,
    backend=None,
    kernel_id=None,
):
    import torch

    arguments = _arguments(
        x,
        w_qa,
        w_qb,
        w_kv,
        norm_weight_qa,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        w_qb_dscale,
        rms_norm_eps,
        q_head_num,
    )
    invocation = infer(arguments, None)
    return tuple(
        torch.empty(specification.shape, dtype=getattr(torch, specification.dtype), device=x.device)
        for specification in invocation.outputs
    )


def _mla_prolog_out_meta(
    x,
    w_qa,
    w_qb,
    w_kv,
    norm_weight_qa,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    w_qb_dscale,
    q_out,
    qr_out,
    *,
    rms_norm_eps=RMS_NORM_EPS_DEFAULT,
    q_head_num=DEFAULT_HEAD_NUM,
    backend=None,
    kernel_id=None,
):
    _check_out(q_out, qr_out, x, q_head_num)


def torch_declarations():
    """Rich Torch declarations; kv_cache is an in-place public side effect.

    The kernel always updates the addressed cache rows and returns the pair
    ``(q_out, qr_out)``. ``w_qb_dscale`` is a positional Torch input
    because ``torch.library.custom_op`` cannot represent keyword-only Tensors,
    even though the public Python facade exposes it as keyword-only.
    """
    from flashinfer.jit.torch_library import AscendCOp

    inputs = (
        "Tensor x, Tensor w_qa, Tensor w_qb, Tensor w_kv, "
        "Tensor norm_weight_qa, Tensor norm_weight_kv, "
        "Tensor rope_sin, Tensor rope_cos, Tensor cache_index, "
        "Tensor(a!) kv_cache, Tensor w_qb_dscale"
    )
    options = "*, float rms_norm_eps=1e-6, int q_head_num=64, str? backend=None, str? kernel_id=None"
    return (
        AscendCOp(
            "flashinfer::mla_prolog_a3",
            "(%s, %s) -> (Tensor, Tensor)" % (inputs, options),
            _mla_prolog,
            _mla_prolog_meta,
            ("kv_cache",),
        ),
        AscendCOp(
            "flashinfer::mla_prolog_a3_out",
            "(%s, Tensor(b!) q_out, Tensor(c!) qr_out, %s) -> ()" % (inputs, options),
            _mla_prolog_out,
            _mla_prolog_out_meta,
            ("kv_cache", "q_out", "qr_out"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mla_prolog_a3",
    domain="deepseek_v41",
    model="deepseek_v41",
    op=OP,
    public_entry="flashinfer.operators.models.deepseek_v41.mla_prolog_a3.interface:mla_prolog_a3",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    description=(
        "DS4.1 MLA prolog fusion with fixed HIDDEN=5120, Q_LORA=1280, "
        "KV_LORA=512, HEAD_DIM=512, D_NOPE=448 and D_ROPE=64, and a local "
        "Q head count q_head_num in [1,64] (default 64) for TP sharding. "
        "Returns q_out[T,q_head_num,512] and the unsharded "
        "qr_out[T,1280] = q_norm(wq_a(x)). The fused kernel always scatters the "
        "computed BF16 RMSNorm+partial-RoPE row into the kv_cache rows "
        "addressed by cache_index[T,2]; unaddressed rows are sentinels and "
        "there is no fresh kv output. w_qa is [1280,5120] BF16 and w_kv is "
        "[512,5120] BF16, each ND or pre-packed NZ; w_qb is "
        "[q_head_num*16,80,16,32] INT8 NZ and w_qb_dscale is [q_head_num*512]; "
        "w_qb_dscale is required even "
        "though the Python entry keeps an optional None default. "
        "rms_norm_eps (default 1e-6) parameterizes both RMSNorm branches and "
        "must be finite and > 0. BF16 materialization points and INT8 dynamic "
        "quantization are frozen. T is in [1,65536] and each call is one "
        "launch. The public torch declaration lists kv_cache as a mutated "
        "argument."
    ),
)
