"""Public entry for the fixed DeepSeek V4.1 MXFP8 MLA prolog 950."""

from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import (
    DEFAULT_NORM_EPS,
    INPUT_NAMES,
    OP,
    _input_specs,
    _validate_norm_eps,
)
from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import (
    infer as _infer,
)

__all__ = ["mla_prolog_950", "prepare_mla_prolog_950_weights"]


def prepare_mla_prolog_950_weights(wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv):
    """Prepare the six ND tensors once at model load, in mla_prolog_950 argument order.

    Accept logical FP8 tensors or their uint8 byte representations on one CPU or NPU.
    Scales may also be flattened to [out, in // 32]. Reuse canonical storage and
    materialize only strided or offset views. No quantization or weight cache.
    """
    import torch

    sources = (wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv)
    prepared = []
    for name, value, (shape, dtype_name) in zip(INPUT_NAMES[2:8], sources, _input_specs(1)[2:8], strict=True):
        dtype = getattr(torch, dtype_name)
        if not isinstance(value, torch.Tensor) or value.dtype not in (dtype, torch.uint8):
            raise TypeError(f"{name} must be {dtype} or its uint8 byte representation")
        if value.device != wqa.device or value.device.type not in ("cpu", "npu", "privateuseone"):
            raise ValueError("all six tensors must be on the same CPU or NPU")
        if tuple(value.shape) != shape and not (len(shape) == 3 and tuple(value.shape) == (shape[0], shape[1] * 2)):
            raise ValueError(f"{name} must have shape {shape} or equivalent flattened scale pairs")
        if value.device.type != "cpu":
            import torch_npu

            if torch_npu.get_npu_format(value) not in (0, 2):
                value = torch_npu.npu_format_cast(value, 2)
        if not value.is_contiguous() or value.storage_offset():
            # Preserve every E4M3/E8M0 bit, including non-finite encodings.
            value = value.view(torch.uint8).clone(memory_format=torch.contiguous_format)
        if value.dtype != dtype:
            value = value.view(dtype)
        prepared.append(value if tuple(value.shape) == shape else value.view(shape))
    return tuple(prepared)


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

    ``q_out`` is BF16 ``[T, 64, 512]``, ``qr_out`` is float8_e4m3fn ``[T, 1280]`` and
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
