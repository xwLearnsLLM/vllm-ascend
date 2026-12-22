"""Step5 sparse-layer prologue: projection, norms, RoPE, FP8 KV pages and verify summary."""

from math import isfinite

from flashinfer.operators import OperatorDefinition

__all__ = ("gbsa_prolog",)
OP = "step_v5.gbsa_prolog"


def _check(tensor, device, shape, dtypes, name):
    if tensor is None or tensor.device != device or tuple(tensor.shape) != shape or tensor.dtype not in dtypes:
        raise ValueError(f"{name} requires {shape} with dtype in {dtypes} on {device}")


def _validate(
    x,
    weight,
    score_weight,
    q_norm,
    k_norm,
    iq_norm,
    ik_norm,
    ik_bias,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    capacity,
    cache_mode,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps,
    index_eps,
):
    import torch

    if x.device.type != "npu" or x.ndim != 2 or x.size(1) != 4096 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 NPU x[T,4096]")
    t = x.size(0)
    _check(weight, x.device, (5008, 4096), (torch.bfloat16,), "weight")
    _check(score_weight, x.device, (4, 4096), (torch.bfloat16,), "score_weight")
    if not weight.is_contiguous() or not score_weight.is_contiguous():
        raise ValueError("weight and score_weight must be contiguous")
    for name, norm, width in (
        ("q_norm", q_norm, 192),
        ("k_norm", k_norm, 192),
        ("iq_norm", iq_norm, 256),
        ("ik_norm", ik_norm, 256),
        ("ik_bias", ik_bias, 256),
    ):
        _check(norm, x.device, (width,), (torch.float32, torch.bfloat16), name)
    _check(positions, x.device, (t,), (torch.int32, torch.int64), "positions")
    _check(slots, x.device, (t,), (torch.int32, torch.int64), "slots")
    if not slots.is_contiguous():
        raise ValueError("slots must be contiguous")
    if cos.ndim != 2 or cos.size(0) == 0 or cos.size(1) != 32:
        raise ValueError("cos must have shape [P,32] with P > 0")
    if index_cos.ndim != 2 or index_cos.size(0) == 0 or index_cos.size(1) != 16:
        raise ValueError("index_cos must have shape [P_idx,16] with P_idx > 0")
    for name, table, like in (
        ("cos", cos, cos),
        ("sin", sin, cos),
        ("index_cos", index_cos, index_cos),
        ("index_sin", index_sin, index_cos),
    ):
        _check(table, x.device, tuple(like.shape), (torch.bfloat16, torch.float32), name)
        if (
            table.dtype != like.dtype
            or table.stride(1) != 1
            or table.stride(0) < like.size(1)
            or table.stride(0) * table.element_size() % 32
        ):
            raise ValueError(name + " requires matching dtype and 32-byte aligned, disjoint rows")
    if seq_lens.ndim != 1 or seq_lens.device != x.device or seq_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("seq_lens must be INT32/INT64 [B] on x.device")
    requests = seq_lens.numel()
    if t and not requests:
        raise ValueError("nonempty inputs need at least one request")
    _check(query_start_loc, x.device, (requests + 1,), (torch.int32, torch.int64), "query_start_loc")
    _check(ring_base, x.device, (t,), (torch.int32, torch.int64), "ring_base")
    if not query_start_loc.is_contiguous() or not seq_lens.is_contiguous() or not ring_base.is_contiguous():
        raise ValueError("query_start_loc, seq_lens and ring_base must be contiguous")
    if mean.device != x.device or mean.dtype not in (torch.float8_e4m3fn, torch.uint8) or mean.ndim != 3:
        raise ValueError("mean requires E4M3FN or UINT8 [pages,regions,256] on x.device")
    if mean.size(0) <= 0 or mean.size(1) <= 0 or mean.size(2) != 256:
        raise ValueError("mean requires nonempty [pages,regions,256]")
    if mean.stride()[1:] != (256, 1) or mean.stride(0) < mean.size(1) * 256 or mean.stride(0) % 32:
        raise ValueError("mean requires aligned dense region rows within each page")
    if ring.device != x.device or ring.dtype != torch.bfloat16 or ring.ndim != 2 or ring.size(1) != 512:
        raise ValueError("ring requires BF16 [rows,512] on x.device")
    if not ring.is_contiguous() or type(capacity) is not int or not 0 < capacity <= ring.size(0):
        raise ValueError("capacity must be an integer in 1..ring rows")
    if not isfinite(eps) or eps < 0 or not isfinite(index_eps) or index_eps < 0:
        raise ValueError("eps and index_eps must be finite and nonnegative")
    if cache_mode != 1:
        raise ValueError("cache_mode must be 1 for paged FP8 KV writes")
    if k_cache is None or k_cache.ndim != 4 or min(k_cache.shape[:2]) <= 0 or tuple(k_cache.shape[2:]) != (1, 192):
        raise ValueError("k_cache requires nonempty [pages,page_size,1,192]")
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
    score_weight,
    q_norm,
    k_norm,
    iq_norm,
    ik_norm,
    ik_bias,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    capacity,
    cache_mode,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps,
    index_eps,
    zero_centered,
    index_zero_centered,
    *,
    backend=None,
    kernel_id=None,
):
    import torch

    _validate(
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        capacity,
        cache_mode,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        eps,
        index_eps,
    )
    t = x.size(0)
    return (
        x.new_empty((t, 16, 192)),
        torch.empty((t, 1, 4, 256), dtype=torch.float8_e4m3fn, device=x.device),
        x.new_empty((t, 1, 256)),
        x.new_empty((t, 1, 256)),
        torch.empty((t, 1, 4), dtype=torch.float32, device=x.device),
        x.new_empty((t, 16)),
    )


def _device(
    x,
    weight,
    score_weight,
    q_norm,
    k_norm,
    iq_norm,
    ik_norm,
    ik_bias,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    capacity,
    cache_mode,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps,
    index_eps,
    zero_centered,
    index_zero_centered,
    *,
    backend=None,
    kernel_id=None,
):
    import torch
    from flashinfer.runtime.runner import run_operator

    _validate(
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        capacity,
        cache_mode,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        eps,
        index_eps,
    )
    tensors = (
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
    )
    with torch.npu.device(x.device):
        return run_operator(
            OP,
            tensors,
            backend=backend,
            kernel_id=kernel_id,
            attributes=dict(
                capacity=capacity,
                eps=eps,
                index_eps=index_eps,
                zero_centered=zero_centered,
                index_zero_centered=index_zero_centered,
            ),
            specializations={"cache_mode": cache_mode},
        )


def gbsa_prolog(
    x,
    weight,
    score_weight,
    q_norm,
    k_norm,
    iq_norm,
    ik_norm,
    ik_bias,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    capacity,
    *,
    cache_mode=1,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps=1e-5,
    index_eps=1e-6,
    zero_centered=True,
    index_zero_centered=True,
    backend=None,
    kernel_id=None,
):
    """Return Step5 sparse Q, indexer tensors and gate, and write FP8 KV pages plus verify summary."""
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    return torch.ops.flashinfer.step_v5_gbsa_prolog(
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        capacity,
        cache_mode,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        eps,
        index_eps,
        zero_centered,
        index_zero_centered,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::step_v5_gbsa_prolog",
            "(Tensor x, Tensor weight, Tensor score_weight, Tensor q_norm, Tensor k_norm, "
            "Tensor iq_norm, Tensor ik_norm, Tensor ik_bias, Tensor cos, Tensor sin, "
            "Tensor index_cos, Tensor index_sin, Tensor positions, Tensor slots, "
            "Tensor query_start_loc, Tensor seq_lens, Tensor ring_base, Tensor(a!) mean, "
            "Tensor(b!) ring, int capacity, int cache_mode, Tensor(c!) k_cache, Tensor(d!) v_cache, "
            "Tensor(e!) k_scale, Tensor(f!) v_scale, float eps, float index_eps, bool zero_centered, "
            "bool index_zero_centered, *, str? backend=None, str? kernel_id=None) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
            _device,
            _fake,
            ("mean", "ring", "k_cache", "v_cache", "k_scale", "v_scale"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="gbsa_prolog",
    domain="step_v5",
    model="step_v5",
    op=OP,
    output_names=("q", "index_q", "index_k", "z", "scores", "gate"),
    public_entry="flashinfer.operators.models.step_v5.gbsa_prolog.operator:gbsa_prolog",
    torch_declarations=torch_declarations,
    tensor_shapes=(
        ("T", "K"),
        ("N", "K"),
        ("S", "K"),
        ("D",),
        ("D",),
        ("I",),
        ("I",),
        ("I",),
        ("P", "R"),
        ("P", "R"),
        ("Pi", "Ri"),
        ("Pi", "Ri"),
        ("T",),
    ),
    description=gbsa_prolog.__doc__,
)
