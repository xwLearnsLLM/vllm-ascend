"""Step5 rank-local BF16 projection, Q/K RMSNorm, RoPE and paged KV writes."""

from math import isfinite

from flashinfer.operators import OperatorDefinition

__all__ = ("swa_prolog",)
OP = "step_v5.swa_prolog"


def _check(tensor, device, shape, dtypes, name):
    if tensor is None or tensor.device != device or tuple(tensor.shape) != shape or tensor.dtype not in dtypes:
        raise ValueError(f"{name} requires {shape} with dtype in {dtypes} on {device}")


def _validate(x, weight, q_norm, k_norm, cos, sin, positions, eps, cache_mode, buffers):
    import torch

    if x.ndim != 2 or x.size(1) != 4096 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 x[T,4096]")
    t = x.size(0)
    _check(weight, x.device, (3472, 4096), (torch.bfloat16,), "weight")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    for name, norm in (("q_norm", q_norm), ("k_norm", k_norm)):
        _check(norm, x.device, (192,), (torch.float32, torch.bfloat16), name)
    _check(positions, x.device, (t,), (torch.int32, torch.int64), "positions")
    if cos.ndim != 2 or cos.size(0) == 0 or cos.size(1) not in (32, 96):
        raise ValueError("cos must have shape [P,32] or [P,96] with P > 0")
    for name, table in (("cos", cos), ("sin", sin)):
        _check(table, x.device, tuple(cos.shape), (torch.bfloat16, torch.float32), name)
        if (
            table.dtype != cos.dtype
            or table.stride(1) != 1
            or table.stride(0) < cos.size(1)
            or table.stride(0) * table.element_size() % 32
        ):
            raise ValueError("cos and sin require matching dtypes and 32-byte aligned, disjoint rows")
    if not isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    if cache_mode != 1:
        raise ValueError("cacheMode must be 1 for paged KV writes")

    slots, k_cache, v_cache, k_scale, v_scale = buffers
    _check(slots, x.device, (t,), (torch.int32, torch.int64), "slot_mapping")
    if not slots.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    if k_cache is None or k_cache.ndim != 4 or min(k_cache.shape[:2]) <= 0:
        raise ValueError("cacheMode=1 requires nonempty [pages,page_size,1,192] caches")
    pages, page_size = k_cache.shape[:2]
    for name, cache, scale in (("k", k_cache, k_scale), ("v", v_cache, v_scale)):
        _check(cache, x.device, (pages, page_size, 1, 192), (torch.float8_e4m3fn,), name + "_cache")
        _check(scale, x.device, (pages, page_size, 1), (torch.float32,), name + "_scale")
        if (
            cache.stride(1) != 192
            or cache.stride(3) != 1
            or cache.stride(0) < page_size * 192
            or cache.stride(0) % 32
            or scale.stride(1) != 1
            or scale.stride(0) < page_size
        ):
            raise ValueError("FP8 caches and scales require disjoint pages and packed rows")


def _fake(
    x,
    weight,
    q_norm,
    k_norm,
    cos,
    sin,
    positions,
    eps,
    zero_centered,
    cacheMode,
    slot_mapping,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    *,
    backend=None,
    kernel_id=None,
):
    buffers = (slot_mapping, k_cache, v_cache, k_scale, v_scale)
    _validate(x, weight, q_norm, k_norm, cos, sin, positions, eps, cacheMode, buffers)
    t = x.size(0)
    return x.new_empty((t, 3072)), x.new_empty((t, 16))


def _device(
    x,
    weight,
    q_norm,
    k_norm,
    cos,
    sin,
    positions,
    eps,
    zero_centered,
    cacheMode,
    slot_mapping,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    *,
    backend=None,
    kernel_id=None,
):
    import torch
    from flashinfer.runtime.runner import run_operator

    buffers = (slot_mapping, k_cache, v_cache, k_scale, v_scale)
    _validate(x, weight, q_norm, k_norm, cos, sin, positions, eps, cacheMode, buffers)
    tensors = (x, weight, q_norm, k_norm, cos, sin, positions, *buffers)
    with torch.npu.device(x.device):
        return run_operator(
            OP,
            tensors,
            backend=backend,
            kernel_id=kernel_id,
            attributes=dict(eps=eps, zero_centered=zero_centered),
            specializations={"cache_mode": cacheMode},
        )


def swa_prolog(
    x,
    weight,
    q_norm,
    k_norm,
    cos,
    sin,
    positions,
    eps,
    *,
    zero_centered,
    slot_mapping,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    cacheMode=1,
    backend=None,
    kernel_id=None,
):
    """Return Step5 Q and raw gate, and write per-token E4M3FN K/V pages."""
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    return torch.ops.flashinfer.swa_prolog(
        x,
        weight,
        q_norm,
        k_norm,
        cos,
        sin,
        positions,
        eps,
        zero_centered,
        cacheMode,
        slot_mapping,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::swa_prolog",
            "(Tensor x, Tensor weight, Tensor q_norm, Tensor k_norm, Tensor cos, Tensor sin, Tensor positions, "
            "float eps, bool zero_centered, int cacheMode, Tensor slot_mapping, "
            "Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor(c!) k_scale, Tensor(d!) v_scale, "
            "*, str? backend=None, str? kernel_id=None) -> (Tensor, Tensor)",
            _device,
            _fake,
            ("k_cache", "v_cache", "k_scale", "v_scale"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="swa_prolog",
    domain="step_v5",
    model="step_v5",
    op=OP,
    output_names=("q", "gate"),
    public_entry="flashinfer.operators.models.step_v5.swa_prolog.operator:swa_prolog",
    torch_declarations=torch_declarations,
    tensor_shapes=(("T", "K"), ("N", "K"), ("D",), ("D",), ("P", "R"), ("P", "R"), ("T",)),
    description=swa_prolog.__doc__,
)
