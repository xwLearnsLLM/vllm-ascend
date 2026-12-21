"""Public entry for the fixed DeepSeek V4.1 MXFP8 MLA prolog 950."""

from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import (
    DEFAULT_NORM_EPS,
    INPUT_NAMES,
    OP,
    _validate_norm_eps,
)
from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import (
    infer as _infer,
)

__all__ = ["mla_prolog_950"]


def _arguments(
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    norm_eps=DEFAULT_NORM_EPS,
):
    return {
        "x": x,
        "descale_x": descale_x,
        "wqa": wqa,
        "wqb": wqb,
        "wkv": wkv,
        "descale_wqa": descale_wqa,
        "descale_wqb": descale_wqb,
        "descale_wkv": descale_wkv,
        "norm_weight_qr": norm_weight_qr,
        "norm_weight_kv": norm_weight_kv,
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
        "cache_index": cache_index,
        "kv_cache": kv_cache,
        "norm_eps": norm_eps,
    }


def launch(*tensors, norm_eps=DEFAULT_NORM_EPS, backend=None, kernel_id=None):
    """Admit the fixed input signature and call the selected kernel runner."""
    import torch

    from flashinfer.runtime import build_signature, current_hardware
    from flashinfer.runtime.runner import resolve_operator_runner

    if len(tensors) != len(INPUT_NAMES):
        raise TypeError(f"mla_prolog_950 expects {len(INPUT_NAMES)} input tensors")
    if not isinstance(tensors[0], torch.Tensor) or tensors[0].device.type not in ("npu", "privateuseone"):
        raise ValueError("mla_prolog_950 requires an Ascend NPU tensor")
    arguments = dict(zip(INPUT_NAMES, tensors))
    arguments["norm_eps"] = norm_eps
    hardware = current_hardware()

    def request():
        invocation = _infer(arguments, None)
        return build_signature(OP, tensors, inference=invocation.inference)

    _, runner = resolve_operator_runner(
        OP,
        tensors,
        {"norm_eps": norm_eps},
        request,
        hardware=hardware,
        backend=backend,
        kernel_id=kernel_id,
    )
    return runner(*tensors, norm_eps=norm_eps)


def _device(
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=DEFAULT_NORM_EPS,
    backend=None,
    kernel_id=None,
):
    return launch(
        x,
        descale_x,
        wqa,
        wqb,
        wkv,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        norm_eps=norm_eps,
        backend=backend,
        kernel_id=kernel_id,
    )


def _meta(
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=DEFAULT_NORM_EPS,
    backend=None,
    kernel_id=None,
):
    import torch

    arguments = _arguments(
        x,
        descale_x,
        wqa,
        wqb,
        wkv,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        norm_eps,
    )
    invocation = _infer(arguments, None)
    return tuple(
        torch.empty(tuple(spec.shape), dtype=getattr(torch, spec.dtype), device=x.device) for spec in invocation.outputs
    )


def mla_prolog_950(
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=DEFAULT_NORM_EPS,
    backend=None,
    kernel_id=None,
):
    """Return (q_out, qr_out, descale_qr_out) and update the addressed paged KV cache rows in place.

    ``q_out`` is BF16 ``[T, 64, 512]``, ``qr_out`` is BF16 ``[T, 1280]`` and
    ``descale_qr_out`` is float8_e8m0fnu ``[T, 40]`` carrying the E8M0 QR scales.
    ``cache_index[T]`` holds flattened cache slot numbers; negative and
    out-of-range values skip that token's cache write. ``norm_eps`` defaults to ``1e-6`` and must be finite and positive.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    _validate_norm_eps(norm_eps)
    if not isinstance(x, torch.Tensor) or x.device.type not in ("npu", "privateuseone", "meta"):
        raise ValueError("mla_prolog_950 requires an Ascend NPU tensor")
    tensors = (
        x,
        descale_x,
        wqa,
        wqb,
        wkv,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
    )
    backend_name = getattr(backend, "value", backend)
    ensure_registered()
    if (
        x.device.type in ("npu", "privateuseone")
        and not torch.compiler.is_compiling()
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        and not torch.overrides.has_torch_function(tensors)
    ):
        return launch(
            *tensors,
            norm_eps=norm_eps,
            backend=backend_name,
            kernel_id=kernel_id,
        )
    return torch.ops.flashinfer.mla_prolog_950(
        *tensors,
        norm_eps=norm_eps,
        backend=backend_name,
        kernel_id=kernel_id,
    )
