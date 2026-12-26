"""Public MXFP8 MLA Prolog interface for Ascend950."""

# Model adapters can keep native 2-D scales when loading an older runtime.
SUPPORTS_PREPACKED_MX_SCALES = True


def mla_prolog_opt(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    gamma_cq,
    gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    cache_index,
    scale_x,
    scale_w_dq,
    scale_w_uq_qr,
    scale_w_dkv_kr,
    eps_cq=1e-5,
    eps_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    query_layout=0,
    weight_layout=0,
    query_head_major=0,
    *,
    compile_only=False,
    backend="auto",
    kernel_id=None,
):
    """Project MXFP8 tokens, normalize and rotate Q/K, and update packed KV slots.

    Returns (query, query_rope, kv_cache, kr_cache, dequant_scale_q_nope,
    query_norm, dequant_scale_q_norm). The two caches are the original objects.
    Each weight scale accepts [N, K/32] or prepacked [ceil(K/64), N, 2]
    MX pairs. Pass contiguous prepacked scales to skip layout conversion.
    Set query_layout=1 to concatenate the 512 NoPE and 64 RoPE channels.
    Set query_head_major=1 to concatenate those channels and transpose to
    [N,T,576], leaving query_rope empty. Set weight_layout=1 for FRACTAL_NZ
    weights. A nonempty compile_only call prepares the dynamic kernel without
    updating the cache and returns None. Repeated calls with the same tensors
    may reuse output storage.
    """
    import torch

    from ..aclnn._ops import ensure_registered
    from ..operators.attention.mla_prolog_opt.operator import launch

    ensure_registered()
    tensors = (
        token_x,
        weight_dq,
        weight_uq_qr,
        weight_uk,
        weight_dkv_kr,
        gamma_cq,
        gamma_ckv,
        rope_sin,
        rope_cos,
        kv_cache,
        kr_cache,
        cache_index,
        scale_x,
        scale_w_dq,
        scale_w_uq_qr,
        scale_w_dkv_kr,
    )
    options = dict(
        eps_cq=eps_cq,
        eps_ckv=eps_ckv,
        qc_qr_scale=qc_qr_scale,
        kc_scale=kc_scale,
        query_layout=query_layout,
        weight_layout=weight_layout,
        query_head_major=query_head_major,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )
    # torch.library increments the mutation version of kv_cache on every
    # call. The original eager launcher keys its bound argument plan on that
    # version. Preserve reuse for ordinary NPU calls, including warmup.
    if compile_only or (
        token_x.device.type in ("npu", "privateuseone")
        and not torch.compiler.is_compiling()
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        and not torch.overrides.has_torch_function(tensors)
    ):
        return launch(*tensors, compile_only=compile_only, **options)
    # Torch custom ops cannot return aliases of arguments.
    q, rope, q_scale, norm, norm_scale = torch.ops.flashinfer.mla_prolog_opt(*tensors, **options)
    return q, rope, kv_cache, kr_cache, q_scale, norm, norm_scale
