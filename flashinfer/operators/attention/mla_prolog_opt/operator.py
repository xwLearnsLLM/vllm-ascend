"""MXFP8 MLA Prolog with dynamic token count and a mutable packed KV cache."""

import math
import weakref

from flashinfer.operators.definition import OperatorDefinition

OP = "attention.mla_prolog_opt"
_FP8 = "float8_e4m3fn"
_BF16 = "bfloat16"
DTYPE_SIGNATURES = tuple(
    (_FP8, _FP8, _FP8, _BF16, _FP8, _BF16, _BF16, _BF16, _BF16, _FP8, _BF16, index) + ("float8_e8m0fnu",) * 4
    for index in ("int32", "int64")
)


def _validate(
    tensors,
    eps_cq=1e-5,
    eps_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    query_layout=0,
    weight_layout=0,
    query_head_major=0,
):
    """Validate shared metadata only. Never read device values during dispatch."""
    x, dq, uq, uk, dkv, cq, ckv, sin, cos, kv, kr, index, sx, sdq, suq, sdkv = tensors
    if any(t.device != x.device for t in tensors):
        raise ValueError("mla_prolog_opt expects all tensors on one device")
    if tuple(str(t.dtype).removeprefix("torch.") for t in tensors) not in DTYPE_SIGNATURES:
        raise ValueError("mla_prolog_opt requires MXFP8 inputs, BF16 side inputs and INT32 or INT64 indices")
    if query_layout not in (0, 1) or weight_layout not in (0, 1) or query_head_major not in (0, 1):
        raise ValueError("query_layout, weight_layout and query_head_major must be 0 or 1")
    if not all(map(math.isfinite, (eps_cq, eps_ckv, qc_qr_scale, kc_scale))) or min(eps_cq, eps_ckv) <= 0:
        raise ValueError("MLA scales must be finite and RMSNorm epsilons must be finite and positive")
    if x.ndim != 2 or uk.ndim != 3 or cq.ndim != 1:
        raise ValueError("expected token_x[T,H], weight_uk[N,D,512] and gamma_cq[R]")
    t, h = x.shape
    n, d, k = uk.shape
    r = cq.shape[0]
    u = n * (d + 64)
    if min(h, r, n, d) <= 0 or h % 32 or r % 64 or r > 2048 or k != 512 or ckv.shape != (512,):
        raise ValueError("invalid MLA model dimensions or RMSNorm weights")
    if sin.shape != (t, 64) or cos.shape != sin.shape or index.shape != (t,) or sx.shape != (t, h // 32):
        raise ValueError("RoPE, cache_index and scale_x must match the token rows")
    if kv.ndim != 4 or kv.shape[-2:] != (1, 656) or (t and not kv.numel()) or kr.numel():
        raise ValueError("expected kv_cache[P,S,1,656] and an empty kr_cache")
    for w, scale, rows, cols in ((dq, sdq, h, r), (uq, suq, r, u), (dkv, sdkv, h, 576)):
        if weight_layout and cols % 32:
            raise ValueError("FRACTAL_NZ output widths must be multiples of 32")
        packed = weight_layout and w.ndim == 4
        expected = (cols // 32, rows // 16, 16, 32) if packed else (rows, cols)
        scale_shapes = ((cols, rows // 32), ((rows + 63) // 64, cols, 2))
        if w.shape != expected or scale.shape not in scale_shapes:
            raise ValueError("projection weight or MX scale shape does not match the model")
    return t, n, r


def launch(*tensors, backend="auto", kernel_id=None, compile_only=False, **attrs):
    from flashinfer.runtime import build_signature, current_hardware, get_global_registry
    from flashinfer.runtime.dispatch import operator_runner_profiles, remember_operator_runner
    from flashinfer.runtime.runner import resolve_operator_runner

    # Reuse a previously admitted launch only under the same registry, policy
    # and hardware. The backend verifies identity, version, address, shapes
    # and dtypes under its workspace lock. No input or output is kept alive.
    hardware = current_hardware()
    selector = (OP, backend, kernel_id)
    registry = get_global_registry()
    profiles = operator_runner_profiles(registry, selector, hardware)
    if profiles and not compile_only and OP in profiles:
        options, replay, query_ref = profiles[OP]
        if options == attrs:
            result = replay(tensors, query_ref())
            if result is not None:
                return result

    def request():
        _validate(tensors, **attrs)
        if tensors[0].device.type not in ("npu", "privateuseone"):
            raise ValueError("mla_prolog_opt requires NPU inputs")
        signature = build_signature(OP, tensors)
        for i in (1, 2, 4):
            if tensors[i].ndim == 2 and (
                not signature.physical_layouts
                or signature.physical_layouts[i] != ("NZ" if attrs.get("weight_layout") else "ND")
            ):
                raise ValueError("MXFP8 projection weights must match weight_layout")
        for i in (13, 14, 15):
            if tensors[i].ndim == 3 and signature.physical_layouts and signature.physical_layouts[i] == "NZ":
                raise ValueError("prepacked MX scales require ND storage")
        return signature

    _, runner = resolve_operator_runner(
        OP, tensors, attrs, request, hardware=hardware, backend=backend, kernel_id=kernel_id
    )
    result = runner(*tensors, compile_only=compile_only, **attrs)
    if profiles is not None and result is not None and hasattr(runner, "replay"):
        remember_operator_runner(profiles, OP, (attrs, runner.replay, weakref.ref(result[0])))
    return result


def _device(*tensors, **options):
    result = launch(*tensors, **options)
    return result[:2] + result[4:]


def _meta(*tensors, backend=None, kernel_id=None, **attrs):
    import torch

    t, n, r = _validate(tensors, **attrs)
    merged = attrs.get("query_layout", 0) == 1 or attrs.get("query_head_major", 0) == 1
    head_major = attrs.get("query_head_major", 0) == 1
    device = tensors[0].device
    query_shape = (n, t, 576) if head_major else (t, n, 576 if merged else 512)
    return (
        torch.empty(query_shape, dtype=torch.bfloat16, device=device),
        torch.empty((0,) if merged else (t, n, 64), dtype=torch.bfloat16, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        torch.empty((t, r), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((t, r // 32), dtype=torch.float8_e8m0fnu, device=device),
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::mla_prolog_opt",
            "(Tensor token_x, Tensor weight_dq, Tensor weight_uq_qr, Tensor weight_uk, Tensor weight_dkv_kr, "
            "Tensor gamma_cq, Tensor gamma_ckv, Tensor rope_sin, Tensor rope_cos, Tensor(a!) kv_cache, "
            "Tensor kr_cache, Tensor cache_index, Tensor scale_x, Tensor scale_w_dq, Tensor scale_w_uq_qr, "
            "Tensor scale_w_dkv_kr, *, float eps_cq=1e-5, float eps_ckv=1e-5, float qc_qr_scale=1., "
            "float kc_scale=1., int query_layout=0, int weight_layout=0, int query_head_major=0, "
            "str? backend=None, str? kernel_id=None) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
            _device,
            _meta,
            ("kv_cache",),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mla_prolog_opt",
    domain="attention",
    op=OP,
    public_entry="flashinfer.attention.mla_prolog_opt:mla_prolog_opt",
    torch_declarations=torch_declarations,
    output_names=("query", "query_rope", "dequant_scale_q_nope", "query_norm", "dequant_scale_q_norm"),
    description="MXFP8 MLA projections, RMSNorm, RoPE and indexed updates of 656-byte packed KV slots.",
)
