"""Packed GDN prefill with in-place convolution and recurrent state caches."""

__all__ = ["mega_gdn_prefill", "validate_mega_gdn_prefill_metadata"]


def validate_mega_gdn_prefill_metadata(
    state_indices,
    query_start_loc,
    *,
    num_tokens,
    num_cache_slots,
    device=None,
):
    """Validate GDN prefill request metadata once per batch and optionally upload to NPU.

    Callers (such as vLLM-Ascend) that share one batch metadata across multiple GDN
    layers should call this once per attention group, then pass the returned NPU
    tensors with ``validate_request_metadata=False`` to ``mega_gdn_prefill`` to avoid
    per-layer D2H/H2D copies.
    """
    import torch

    if not isinstance(state_indices, torch.Tensor) or state_indices.ndim != 1 or state_indices.dtype != torch.int32:
        raise ValueError("state_indices must be a 1D torch.int32 Tensor")
    if (
        not isinstance(query_start_loc, torch.Tensor)
        or query_start_loc.ndim != 1
        or query_start_loc.dtype != torch.int32
    ):
        raise ValueError("query_start_loc must be a 1D torch.int32 Tensor")
    num_requests = state_indices.numel()
    if num_requests < 1 or query_start_loc.numel() != num_requests + 1:
        raise ValueError("query_start_loc must have length len(state_indices) + 1 with N >= 1")
    slots = state_indices.detach().cpu().tolist()
    offsets = query_start_loc.detach().cpu().tolist()
    if offsets[0] != 0 or offsets[-1] > int(num_tokens) or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("query_start_loc must be non-decreasing from 0 to <= T")
    active_slots = [s for s, a, b in zip(slots, offsets, offsets[1:]) if b > a]
    if len(set(active_slots)) != len(active_slots) or any(s < 0 or s >= int(num_cache_slots) for s in active_slots):
        raise ValueError("state_indices must select distinct valid cache slots for active requests")
    if device is None:
        return state_indices, query_start_loc
    target = torch.device(device)
    dev_slots = (
        state_indices
        if state_indices.device == target and state_indices.is_contiguous()
        else state_indices.contiguous().to(target)
    )
    dev_offsets = (
        query_start_loc
        if query_start_loc.device == target and query_start_loc.is_contiguous()
        else query_start_loc.contiguous().to(target)
    )
    return dev_slots, dev_offsets


def mega_gdn_prefill(
    x,
    qkvz_weight,
    qkvz_scale,
    ba_weight,
    ba_scale,
    conv_weight,
    a_log,
    dt_bias,
    gated_norm_weight,
    out_proj_weight,
    out_proj_scale,
    conv_cache,
    ssm_cache,
    state_indices,
    has_initial_state,
    query_start_loc,
    *,
    num_k_heads,
    num_v_heads,
    qkvz_layout="flat",
    eps=1e-6,
    out=None,
    validate_request_metadata=True,
    backend=None,
    kernel_id=None,
):
    """Return BF16 attention after updating the selected cache slots on the current stream.

    When ``validate_request_metadata=False``, ``state_indices`` and ``query_start_loc``
    must already reside on the same device as ``x`` and have been validated once per
    batch (e.g. via ``validate_mega_gdn_prefill_metadata``), avoiding per-layer D2H/H2D
    copies in eager mode while keeping all structural checks intact.
    """
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    backend_name = backend.value if hasattr(backend, "value") else backend
    if out is None:
        return torch.ops.flashinfer.mega_gdn_prefill(
            x,
            qkvz_weight,
            qkvz_scale,
            ba_weight,
            ba_scale,
            conv_weight,
            a_log,
            dt_bias,
            gated_norm_weight,
            out_proj_weight,
            out_proj_scale,
            conv_cache,
            ssm_cache,
            state_indices,
            has_initial_state,
            query_start_loc,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            qkvz_layout=qkvz_layout,
            eps=eps,
            validate_request_metadata=validate_request_metadata,
            backend=backend_name,
            kernel_id=kernel_id,
        )
    torch.ops.flashinfer.mega_gdn_prefill_out(
        x,
        qkvz_weight,
        qkvz_scale,
        ba_weight,
        ba_scale,
        conv_weight,
        a_log,
        dt_bias,
        gated_norm_weight,
        out_proj_weight,
        out_proj_scale,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial_state,
        query_start_loc,
        out=out,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        qkvz_layout=qkvz_layout,
        eps=eps,
        validate_request_metadata=validate_request_metadata,
        backend=backend_name,
        kernel_id=kernel_id,
    )
    return out
