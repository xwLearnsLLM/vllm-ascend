"""Public tensor contract and write aliases for qwen.mega_gdn_decode."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

OP = "qwen.mega_gdn_decode"
GEOMETRIES = frozenset(
    (
        (5120, 8, 24),
        (2048, 16, 32),
        (4096, 4, 16),
        (2560, 8, 24),
        (2560, 16, 48),
        (2048, 8, 16),
    )
)
INPUTS = (
    "x",
    "qkvz_weight",
    "ba_weight",
    "o_weight",
    "conv_weight",
    "a_log",
    "dt_bias",
    "gated_norm_weight",
    "conv_cache",
    "checkpoint_state",
    "replay_cache",
    "query_start_loc",
    "state_indices",
    "qkvz_scale",
    "ba_scale",
    "o_scale",
)
_MUTABLE = ("conv_cache", "replay_cache")
_INT_MAX = (1 << 31) - 1
_CACHE_NAMES = ("conv_cache", "checkpoint_state", "replay_cache")


def _cache_page_stride(tensor, *, check_pointer):
    """Return the element pitch of a valid strided view, or zero for dense ND."""
    if tensor.is_contiguous():
        if check_pointer and tensor.data_ptr() % 32:
            raise ValueError("mega_gdn_decode cache requires 32-byte alignment")
        return 0
    page = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != page:
            raise ValueError("mega_gdn_decode cache slots must be internally contiguous")
        page *= size
    pitch = tensor.stride(0)
    item = tensor.element_size()
    offset = tensor.storage_offset()
    if pitch < page or (pitch * item) % 32 or offset < 0 or (offset * item) % 32:
        raise ValueError("mega_gdn_decode cache requires disjoint slots and 32-byte slot alignment")
    size = ((tensor.shape[0] - 1) * pitch + page) * item
    if check_pointer and tensor.data_ptr() % 32 or offset * item + size > tensor.untyped_storage().nbytes():
        raise ValueError("mega_gdn_decode cache exceeds its backing storage or is not aligned")
    return pitch


def infer(arguments, layouts):
    """Validate storage metadata without reading offsets, pages or weights."""
    import torch

    x = arguments["x"]
    checkpoint = arguments["checkpoint_state"]
    conv = arguments["conv_weight"]
    replay = arguments["replay_cache"]
    ids = arguments["state_indices"]
    if (x.ndim, checkpoint.ndim, conv.ndim, replay.ndim, ids.ndim) != (2, 4, 2, 4, 1):
        raise ValueError("expected packed input, checkpoint [M,V,128,128], convolution [4,C] and replay [M,V,S,257]")
    t, h = x.shape
    m, v, dv, dk = checkpoint.shape
    w, c = conv.shape
    s, n = replay.shape[2], ids.shape[0]
    z = v * 128
    k, remainder = divmod(c - z, 256)
    if (dk, dv, w) != (128, 128, 4) or remainder or (h, k, v) not in GEOMETRIES:
        raise ValueError(f"unsupported mega_gdn_decode model geometry: H={h}, K={k}, V={v}, Dk={dk}, Dv={dv}, W={w}")
    if not (1 <= n <= m <= _INT_MAX and n < _INT_MAX and 1 <= s <= _INT_MAX - 2 and t <= n * s and t <= _INT_MAX):
        raise ValueError(f"invalid mega_gdn_decode packed geometry: T={t}, N={n}, M={m}, S={s}")

    def check(name, shape, *dtypes, page_strided=False):
        tensor = arguments[name]
        if tensor is None or tuple(tensor.shape) != shape or tensor.dtype not in dtypes:
            raise ValueError(f"invalid mega_gdn_decode {name}: expected {shape} and {dtypes}")
        if tensor.device != x.device:
            raise ValueError("mega_gdn_decode inputs must share one device")
        if layouts is not None and layouts.get(name, "ND") != "ND":
            raise ValueError(f"mega_gdn_decode {name} requires ND format")
        if not page_strided and not tensor.is_contiguous():
            raise ValueError(f"mega_gdn_decode {name} must be contiguous")

    bf, fp, i32, i64 = torch.bfloat16, torch.float32, torch.int32, torch.int64
    check("x", (t, h), bf)
    for branch, rows, inner in (("qkvz", c + z, h), ("ba", 2 * v, h), ("o", h, z)):
        scale = branch + "_scale"
        if arguments[scale] is None:
            check(branch + "_weight", (rows, inner), bf)
        else:
            check(branch + "_weight", ((rows + 31) // 32, (inner + 15) // 16, 16, 32), torch.int8)
            check(scale, (rows,), bf)
    check("conv_weight", (4, c), bf)
    check("a_log", (v,), fp)
    check("dt_bias", (v,), fp)
    check("gated_norm_weight", (128,), bf)
    check("conv_cache", (m, s + 2, c), bf, page_strided=True)
    check("checkpoint_state", (m, v, 128, 128), bf, fp, page_strided=True)
    check("replay_cache", (m, v, s, 257), fp, page_strided=True)
    check("query_start_loc", (n + 1,), i32, i64)
    check("state_indices", (n,), i32, i64)
    eps = arguments["gated_eps"]
    if isinstance(eps, bool) or not math.isfinite(eps) or not 1.401298464324817e-45 <= eps <= torch.finfo(fp).max:
        raise ValueError("gated_eps must be finite and positive in float32")
    pitches = tuple(_cache_page_stride(arguments[name], check_pointer=layouts is not None) for name in _CACHE_NAMES)
    attributes = {"gated_eps": eps}
    if any(pitches):
        attributes.update(
            cache_slots=m,
            cache_window=s,
            conv_page_stride=pitches[0],
            checkpoint_page_stride=pitches[1],
            replay_page_stride=pitches[2],
        )
    return Invocation(
        tuple(arguments[name] for name in INPUTS),
        (OutputSpec((t, h), "bfloat16", x.device),),
        attributes,
        None,
    )


def _arguments(args, options):
    names = INPUTS + ("gated_eps",)
    result = dict.fromkeys(INPUTS[-3:])
    result.update(gated_eps=1.0e-6, backend=None, kernel_id=None)
    result.update(zip(names, args))
    result.update(options)
    return result


def _run(*args, **options):
    from flashinfer.operators.runtime import allocate_output, execute, metadata

    arguments = _arguments(args, options)
    x = arguments["x"]
    if x.device.type != "npu":
        raise ValueError("mega_gdn_decode requires NPU tensors")
    if x.ndim == 2 and x.shape[0] == 0:
        _, call = metadata(OP, arguments, check_layouts=True)
        return allocate_output(call.outputs[0])
    return execute(OP, arguments)


def _fake(*args, **options):
    from flashinfer.operators.runtime import fake

    return fake(OP, _arguments(args, options))


def mega_gdn_decode(
    x,
    qkvz_weight,
    ba_weight,
    o_weight,
    conv_weight,
    a_log,
    dt_bias,
    gated_norm_weight,
    conv_cache,
    checkpoint_state,
    replay_cache,
    query_start_loc,
    state_indices,
    *,
    qkvz_scale=None,
    ba_scale=None,
    o_scale=None,
    gated_eps=1.0e-6,
    backend=None,
    kernel_id=None,
):
    """Allocate and return local BF16 O projection while updating conv_cache and replay_cache in place."""
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    if isinstance(gated_eps, bool):
        raise ValueError("gated_eps must be finite and positive in float32")
    ensure_registered()
    args = (
        x,
        qkvz_weight,
        ba_weight,
        o_weight,
        conv_weight,
        a_log,
        dt_bias,
        gated_norm_weight,
        conv_cache,
        checkpoint_state,
        replay_cache,
        query_start_loc,
        state_indices,
    )
    options = (qkvz_scale, ba_scale, o_scale, gated_eps)
    routing = {"backend": getattr(backend, "value", backend), "kernel_id": kernel_id}
    return torch.ops.flashinfer.mega_gdn_decode(*args, *options, **routing)


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    required = ", ".join(
        ("Tensor(a!) " if name == "conv_cache" else "Tensor(b!) " if name == "replay_cache" else "Tensor ") + name
        for name in INPUTS[:13]
    )
    optional = ", ".join(f"Tensor? {name}=None" for name in INPUTS[13:])
    options = optional + ", float gated_eps=1e-6, *, str? backend=None, str? kernel_id=None"
    return (AscendCOp("flashinfer::mega_gdn_decode", f"({required}, {options}) -> Tensor", _run, _fake, _MUTABLE),)


OPERATOR = OperatorDefinition(
    name="mega_gdn_decode",
    domain="qwen",
    model="qwen",
    op=OP,
    public_entry="flashinfer.operators.models.qwen.mega_gdn_decode.operator:mega_gdn_decode",
    torch_declarations=torch_declarations,
    output_names=("o_local",),
    infer=infer,
    description="Fused packed RecoverSSM verify with QKVZ/BA/O projection, causal convolution and replay writes.",
)
