"""Ordinary post-projection GLM RecoverSSM Verify, with in-place candidate caches."""

from dataclasses import replace


def glm_kda_pd_verify(
    qkv,
    g1,
    beta,
    g2,
    conv_weights,
    conv_history,
    a_log,
    dt_bias,
    norm_weight,
    checkpoint,
    query_start_loc,
    state_indices,
    conv_num_accepted,
    correction,
    key_gate,
    decay_cache,
    normalized_key_cache,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
    backend="auto",
    kernel_id=None,
):
    """Return BF16 [C,64,128]; mutate history and four records, not checkpoint.

    Ascend910B/Ascend910C, H=64, D=128, convolution width four, lengths 0..6.
    All six cache tensors (conv_history, checkpoint, correction, key_gate,
    decay_cache, normalized_key_cache) permit independent outer-non-contiguous
    views (unit last stride, non-overlapping, nonnegative storage offsets);
    checkpoint requires V-dimension stride in [128, 65535]. State metadata
    must contain valid distinct nonzero page IDs, monotonic prefix sums, and
    request lengths 0..6; page zero is padding and is not written.
    Prefix sums, page IDs and accepted counts remain device-side metadata.
    Compile and warm up the selected kernel before graph capture. Output
    projection and accepted-state commit remain model operations.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    return torch.ops.flashinfer.glm_kda_pd_verify(
        qkv,
        g1,
        beta,
        g2,
        conv_weights,
        conv_history,
        a_log,
        dt_bias,
        norm_weight,
        checkpoint,
        query_start_loc,
        state_indices,
        conv_num_accepted,
        correction,
        key_gate,
        decay_cache,
        normalized_key_cache,
        lower_bound=lower_bound,
        norm_eps=norm_eps,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )


def _execute(*tensors, lower_bound=-5.0, norm_eps=1e-6, backend="auto", kernel_id=None):
    import torch

    from flashinfer.operators.models.glm.glm_kda_pd_verify.validation import validate
    from flashinfer.runtime import build_signature, current_hardware
    from flashinfer.runtime.runner import resolve_operator_runner
    from flashinfer.runtime.signature import with_nd_output

    capacity, _ = validate(*tensors, lower_bound=lower_bound, norm_eps=norm_eps, storage=True)
    qkv = tensors[0]
    if not capacity or not tensors[11].numel():
        return torch.zeros_like(tensors[3])
    attributes = {"lower_bound": lower_bound, "norm_eps": norm_eps}

    def signature():
        value = build_signature(
            "glm.glm_kda_pd_verify",
            tensors,
            specializations={"tensor_contract": "supported"},
        )
        # Base NCHW/NHWC tags on TorchNPU do not imply a fractal allocation.
        # validate() has checked every format before normalizing dispatch facts.
        value = replace(value, physical_layouts=("ND",) * len(tensors))
        return with_nd_output(value, "bfloat16", (capacity, 64, 128))

    with torch.npu.device(qkv.device):
        kid, runner = resolve_operator_runner(
            "glm.glm_kda_pd_verify",
            tensors,
            attributes,
            signature,
            hardware=current_hardware(),
            backend=backend,
            kernel_id=kernel_id,
        )
        import torch_npu

        from flashinfer.runtime import GraphCapability, SchemaError, get_global_registry

        if (
            torch_npu.npu.is_current_stream_capturing()
            and get_global_registry().get(kid).graph_capability == GraphCapability.NOT_CAPTURABLE
        ):
            raise SchemaError("glm_kda_pd_verify graph_capability=NOT_CAPTURABLE")
        output = torch_npu.empty_with_format(tensors[3].shape, dtype=qkv.dtype, device=qkv.device, acl_format=2)
        runner(*tensors, output, **attributes)
    return output


def _meta(*tensors, lower_bound=-5.0, norm_eps=1e-6, backend="auto", kernel_id=None):
    import torch

    from flashinfer.operators.models.glm.glm_kda_pd_verify.validation import validate

    validate(*tensors, lower_bound=lower_bound, norm_eps=norm_eps)
    return torch.empty_like(tensors[3])
