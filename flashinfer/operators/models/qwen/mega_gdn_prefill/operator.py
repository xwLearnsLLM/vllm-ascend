"""Metadata and Torch mutation contract for Qwen GDN prefill."""

import inspect
import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "qwen.mega_gdn_prefill"
TENSORS = (
    "x",
    "qkvz_weight",
    "qkvz_scale",
    "ba_weight",
    "ba_scale",
    "conv_weight",
    "a_log",
    "dt_bias",
    "gated_norm_weight",
    "out_proj_weight",
    "out_proj_scale",
    "conv_cache",
    "ssm_cache",
    "state_indices",
    "has_initial_state",
    "query_start_loc",
)
ATTRIBUTES = ("num_k_heads", "num_v_heads", "qkvz_layout", "eps")


def infer(arguments, layouts):
    import torch

    x = arguments["x"]
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not 1 <= x.shape[0] < 2**31:
        raise ValueError("x must have shape [T,H] with positive INT32-addressable T")
    tokens, hidden = x.shape
    k, v, layout, eps = (arguments[key] for key in ATTRIBUTES)
    dk = dv = 128
    if (hidden, k, v) not in ((2048, 16, 32), (4096, 2, 8), (5120, 8, 24)):
        raise ValueError("unsupported hidden size or head count")
    if layout not in ("flat", "interleaved") or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected flat or interleaved qkvz_layout and finite positive eps")
    conv = arguments["conv_cache"]
    if not isinstance(conv, torch.Tensor) or conv.ndim != 3 or conv.shape[1] < 3:
        raise ValueError("conv_cache must have shape [M,L,C] with L >= 3")
    m, length, _ = conv.shape
    indices = arguments["state_indices"]
    if not isinstance(indices, torch.Tensor) or indices.ndim != 1 or not 1 <= indices.numel() <= min(tokens, m):
        raise ValueError("state_indices must contain N slots with 1 <= N <= min(T,M)")
    n = indices.numel()
    z, c = v * dv, (2 * k + v) * dk
    bf = torch.bfloat16

    def check(name, shape, dtype, *, host_metadata=False, allow_slot_stride=False):
        t = arguments[name]
        host = host_metadata and isinstance(t, torch.Tensor) and t.device.type == "cpu"
        expected_dtype = dtype
        stride_ok = False
        if isinstance(t, torch.Tensor) and tuple(t.shape) == shape:
            if t.is_contiguous():
                stride_ok = True
            elif allow_slot_stride:
                inner_strides = []
                acc = 1
                for dim in reversed(shape[1:]):
                    inner_strides.append(acc)
                    acc *= dim
                inner_strides.reverse()
                align = 32 // t.element_size()
                stride_ok = tuple(t.stride()[1:]) == tuple(inner_strides) and (
                    shape[0] <= 1 or (t.stride(0) >= acc and t.stride(0) % align == 0)
                )
        if (
            not isinstance(t, torch.Tensor)
            or tuple(t.shape) != shape
            or t.dtype != expected_dtype
            or (not host and t.device != x.device)
            or not stride_ok
            or layouts is not None
            and layouts.get(name) != "ND"
        ):
            location = "cpu" if host else x.device
            raise ValueError(f"{name} must be contiguous ND {expected_dtype} with shape {shape} on {location}")

    validate_meta = bool(arguments.get("validate_request_metadata", True))
    for name, shape, dtype in (
        ("x", (tokens, hidden), bf),
        ("conv_weight", (4, c), bf),
        ("a_log", (v,), torch.float32),
        ("dt_bias", (v,), torch.float32),
        ("gated_norm_weight", (dv,), bf),
        ("conv_cache", (m, length, c), bf),
        ("ssm_cache", (m, v, dv, dk), torch.float32),
        ("state_indices", (n,), torch.int32),
        ("has_initial_state", (n,), torch.bool),
        ("query_start_loc", (n + 1,), torch.int32),
    ):
        check(
            name,
            shape,
            dtype,
            host_metadata=validate_meta and name in ("state_indices", "query_start_loc"),
            allow_slot_stride=name in ("conv_cache", "ssm_cache"),
        )
    inputs = dict(arguments)
    for prefix, i, j in (("qkvz", hidden, c + z), ("ba", hidden, 2 * v), ("out_proj", z, hidden)):
        weight, scale = prefix + "_weight", prefix + "_scale"
        if not isinstance(arguments[weight], torch.Tensor):
            raise ValueError(f"{weight} must be a contiguous ND Tensor")
        if arguments[weight].dtype == torch.int8:
            check(weight, (i, j), torch.int8)
            check(scale, (j,), bf)
        else:
            check(weight, (j, i), bf)
            inputs[scale] = None
    if arguments.get("out") is not None:
        check("out", (tokens, hidden), bf)
    attrs = {key: arguments[key] for key in ATTRIBUTES}
    attrs["validate_request_metadata"] = validate_meta
    return Invocation(
        tuple(inputs[name] for name in TENSORS),
        (OutputSpec((tokens, hidden), "bfloat16", x.device),),
        attrs,
        InferenceSpec(compute_dtype="bfloat16"),
        host_input_indices=(TENSORS.index("state_indices"), TENSORS.index("query_start_loc")) if validate_meta else (),
    )


def _arguments(args, kwargs):
    from .entry import mega_gdn_prefill

    if len(args) == len(TENSORS) + 1:
        args, kwargs = args[:-1], dict(kwargs, out=args[-1])
    bound = inspect.signature(mega_gdn_prefill).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp
    from flashinfer.operators.runtime import execute, fake

    inputs = ", ".join(
        (
            "Tensor(a!)"
            if name == "conv_cache"
            else "Tensor(b!)"
            if name == "ssm_cache"
            else "Tensor?"
            if name.endswith("_scale")
            else "Tensor"
        )
        + " "
        + name
        for name in TENSORS
    )
    options = (
        '*, int num_k_heads, int num_v_heads, '
        'str qkvz_layout="flat", float eps=1e-6, bool validate_request_metadata=True, '
        'str? backend=None, str? kernel_id=None'
    )

    def forward(*args, **kwargs):
        return execute(OP, _arguments(args, kwargs))

    def meta(*args, **kwargs):
        return fake(OP, _arguments(args, kwargs))

    def forward_out(*args, **kwargs):
        execute(OP, _arguments(args, kwargs))

    return (
        AscendCOp(
            "flashinfer::mega_gdn_prefill",
            f"({inputs}, {options}) -> Tensor",
            forward,
            meta,
            ("conv_cache", "ssm_cache"),
        ),
        AscendCOp(
            "flashinfer::mega_gdn_prefill_out",
            f"({inputs}, Tensor(c!) out, {options}) -> ()",
            forward_out,
            meta,
            ("conv_cache", "ssm_cache", "out"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mega_gdn_prefill",
    domain="qwen",
    model="qwen",
    op=OP,
    infer=infer,
    public_entry="flashinfer.operators.models.qwen.mega_gdn_prefill.entry:mega_gdn_prefill",
    torch_declarations=torch_declarations,
    output_names=("attention_out",),
    description="Packed GDN prefill with two mutable caches and independent QKVZ, BA and O quantization.",
)
