# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Effective lengths, causal prefixes and partial-tile gradient program for BSND."""

import torch

from ._attention_grad_pipeline import _gemm


def _sequence_value(tensor, capacity, default, device, name):
    if tensor is None:
        return default
    if tensor.shape != (1,) or tensor.dtype != torch.int32 or tensor.device != device:
        raise ValueError(f"{name} must be an int32 [B] tensor on the query device")
    value = tensor.item()
    if not 0 <= value <= capacity:
        raise ValueError(f"{name} exceeds its supported range [0, {capacity}]")
    return value


def _full_sparse_rows(indices, first_visible, ratio):
    """Check both ends of each row without assuming sorted or unique indices."""
    rows, count = indices.shape
    if not rows or first_visible // ratio < count:
        return False
    visible = (torch.arange(rows, dtype=torch.int32, device=indices.device) + first_visible) // ratio
    low, high = torch.aminmax(indices, dim=1)
    return not ((low < 0) | (high >= visible)).any().item()


def _boundary_product(left, right, *, transpose_left=False, transpose_right=False):
    """Batched Cube product on padded 64-aligned tiles."""
    batches = left.shape[0]
    m, k = left.shape[1:] if not transpose_left else left.shape[1:][::-1]
    n = right.shape[1] if transpose_right else right.shape[2]
    output = torch.empty((batches, m, n), device=left.device, dtype=torch.float32)
    with torch.npu.device(left.device):
        _gemm(
            left.flatten(0, 1),
            right.flatten(0, 1),
            output.flatten(0, 1),
            (batches, m, n, k),
            transpose_left,
            transpose_right,
        )
    return output


def _gather_rows(tensor, positions):
    selected = tensor[0, :, 0].index_select(0, positions.flatten())
    return selected.view(*positions.shape, tensor.shape[-1])


def _boundary_grad(
    query,
    dy,
    out,
    stats,
    denom,
    key,
    value,
    indices,
    scale,
    *,
    qr=None,
    kr=None,
    original=None,
    original_rope=None,
    used_q,
    used_kv,
    used_original=0,
    residual=0,
    ori_counts=None,
    cmp_counts=None,
    cmp_ratio=4,
    out_buffers=None,
):
    """Shared partial-tile path. Ignore unused slots before dereferencing any GM index."""
    mla = original is not None
    uncompressed_rope = mla and cmp_ratio == 1 and qr is not None
    compensate_prob = uncompressed_rope or (mla and query.dtype == torch.bfloat16)
    device = query.device
    topk = indices.shape[-1]
    if out_buffers is not None:
        dq = out_buffers[0]
        dq.zero_()
    else:
        dq = torch.zeros_like(query)
    dk = torch.zeros_like(key, dtype=torch.float32)
    if mla:
        dori = torch.zeros_like(original, dtype=torch.float32)
        if out_buffers is not None:
            norms = out_buffers[5]
            norms.zero_()
        else:
            norms = torch.zeros_like(indices, dtype=torch.float32)
        if original_rope is not None:
            dori_rope = torch.zeros_like(original_rope, dtype=torch.float32)
    else:
        dv = torch.zeros_like(value, dtype=torch.float32)
    if qr is not None:
        if out_buffers is not None:
            dqr = out_buffers[6] if mla else out_buffers[3]
            dqr.zero_()
        else:
            dqr = torch.zeros_like(qr)
        dkr = torch.zeros_like(kr, dtype=torch.float32)
    if not mla and used_kv == 0:
        used_q = 0
    slots = torch.arange(topk, device=device, dtype=torch.int32)
    if used_q > 0:
        invalid = torch.zeros((), dtype=torch.bool, device=device)
        for v_start in range(0, used_q, 4096):
            v_end = min(used_q, v_start + 4096)
            v_span = slice(v_start, v_end)
            v_delta = torch.arange(v_start, v_end, dtype=torch.int32, device=device) - used_q
            v_visible = (
                (used_kv * cmp_ratio + residual + v_delta + 1) // cmp_ratio if mla else used_kv + v_delta + 1
            ).clamp(0, used_kv)
            v_pos = indices[0, v_span, 0]
            v_count = v_visible if cmp_counts is None else torch.minimum(v_visible, cmp_counts[v_span])
            v_active = slots < v_count[:, None]
            if mla:
                v_active = v_active & ((v_pos < 0).int().cumsum(1) == 0)
            invalid |= (v_active & ((v_pos < 0) | (v_pos >= v_visible[:, None]))).any()
        if invalid.item():
            raise ValueError("active sparse index is outside its query's visible KV range")
    for start in range(0, used_q, 8):
        end = min(used_q, start + 8)
        span = slice(start, end)
        delta = torch.arange(start, end, dtype=torch.int32, device=device) - used_q
        visible = ((used_kv * cmp_ratio + residual + delta + 1) // cmp_ratio if mla else used_kv + delta + 1).clamp(
            0, used_kv
        )
        positions = indices[0, span, 0]
        count = visible if cmp_counts is None else torch.minimum(visible, cmp_counts[span])
        active = slots < count[:, None]
        if mla:
            # The original and compressed streams have independent valid prefixes.
            active = active & ((positions < 0).int().cumsum(1) == 0)
        safe = torch.where(active, positions, 0).long()
        keys = _gather_rows(key, safe)
        if mla:
            window_slots = torch.arange(128, device=device)
            window_start = (used_original + delta - 127).clamp_min(0)
            window = window_start[:, None] + window_slots
            window_len = (used_original + delta + 1 - window_start).clamp(0, 128)
            if ori_counts is not None:
                window_len = torch.minimum(window_len, ori_counts[span])
            window_active = window_slots < window_len[:, None]
            window = torch.where(window_active, window, 0)
            keys = torch.cat((_gather_rows(original, window), keys), dim=1)
            valid = torch.cat((window_active, active), dim=1)
            values = keys
        else:
            valid = active
            values = _gather_rows(value, safe)
        if qr is not None:
            ropes = _gather_rows(kr, safe)
            if mla:
                ropes = torch.cat((_gather_rows(original_rope, window), ropes), dim=1)
        q, grad = query[0, span], dy[0, span]
        score = _boundary_product(q, keys, transpose_right=True)
        if qr is not None:
            score += _boundary_product(qr[0, span], ropes, transpose_right=True)
        logits = score * scale - stats[0, 0, span, :, None]
        prob = logits.exp()
        if not mla:
            prob = prob / denom[0, 0, span, :, None]
        prob = torch.where(valid[:, None, :], prob, 0)
        dp = _boundary_product(grad, values, transpose_right=True)
        if uncompressed_rope:
            # Short causal prefixes give large probabilities. Use FP32 for the
            # softmax row correction instead of reading the rounded BF16 output.
            dot = (prob * dp).sum(-1, keepdim=True)
        else:
            dot = (grad.float() * out[0, span].float()).sum(-1, keepdim=True)
        ds = (prob * (dp - dot)).to(q.dtype)
        dq[0, span] = _boundary_product(ds, keys) * scale
        key_grad = _boundary_product(ds, q, transpose_left=True) * scale
        prob_high = prob.to(q.dtype)
        value_grad = _boundary_product(prob_high, grad, transpose_left=True)
        if compensate_prob and (uncompressed_rope or start < 128):
            # Recover low probability bits lost to rounding when head gradients cancel.
            prob_low = (prob - prob_high.float()).to(q.dtype)
            value_grad += _boundary_product(prob_low, grad, transpose_left=True)
        if mla:
            combined = key_grad + value_grad
            dori[0, :, 0].index_add_(0, window.flatten(), combined[:, :128].flatten(0, 1))
            dk[0, :, 0].index_add_(0, safe.flatten(), combined[:, 128:].flatten(0, 1))
            norms[0, span, 0] = prob[:, :, 128:].mean(1)
        else:
            dk[0, :, 0].index_add_(0, safe.flatten(), key_grad.flatten(0, 1))
            dv[0, :, 0].index_add_(0, safe.flatten(), value_grad.flatten(0, 1))
        if qr is not None:
            dqr[0, span] = _boundary_product(ds, ropes) * scale
            rope_grad = _boundary_product(ds, qr[0, span], transpose_left=True) * scale
            if mla:
                dori_rope[0, :, 0].index_add_(0, window.flatten(), rope_grad[:, :128].flatten(0, 1))
                rope_grad = rope_grad[:, 128:]
            dkr[0, :, 0].index_add_(0, safe.flatten(), rope_grad.flatten(0, 1))
    if out_buffers is not None:
        if mla:
            out_buffers[1].copy_(dori)
            out_buffers[2].copy_(dk)
            if qr is not None:
                out_buffers[7].copy_(dori_rope)
                out_buffers[8].copy_(dkr)
            return out_buffers
        out_buffers[1].copy_(dk)
        out_buffers[2].copy_(dv)
        if qr is not None:
            out_buffers[4].copy_(dkr)
        return out_buffers
    empty = torch.empty(0, device=device, dtype=torch.float32)
    empty_q = torch.empty(0, device=device, dtype=query.dtype)
    if mla:
        outputs = dq, dori.to(query.dtype), dk.to(query.dtype), empty, empty, norms
        if qr is not None:
            return (*outputs, dqr, dori_rope.to(query.dtype), dkr.to(query.dtype))
        return (*outputs, empty_q, empty_q, empty_q)
    dqr_out = dqr if qr is not None else empty_q
    dkr_out = dkr.to(query.dtype) if qr is not None else empty_q
    return dq, dk.to(query.dtype), dv.to(query.dtype), dqr_out, dkr_out, empty


def _prepare_causal_prefix_grad(
    q,
    dy,
    stats,
    denom,
    key,
    indices,
    scale,
    qr,
    kr,
    dq,
    dqr,
    dkv,
    dkr,
    prefix_rows,
    *,
    saved_out=None,
    window=None,
    window_rope=None,
    window_pad=0,
    norms=None,
    cmp_ratio=1,
    residual=0,
):
    """Accumulate the short, high-probability prefix before the fused traversal.

    A single batch of compact gathers, products and reductions handles the early rows.
    The fused kernel consumes these FP32 accumulators before its writeback.
    """
    rows, heads, dim = q.shape
    topk = indices.shape[-1]
    query_rows = torch.arange(prefix_rows, dtype=torch.int32, device=q.device)
    visible = ((key.shape[0] * cmp_ratio + residual - rows + query_rows + 1) // cmp_ratio).clamp(0, key.shape[0])
    sparse_width = min(topk, max(1, (key.shape[0] * cmp_ratio + residual - rows + prefix_rows) // cmp_ratio))
    slots = torch.arange(sparse_width, dtype=torch.int32, device=q.device)
    positions = indices[:prefix_rows, :sparse_width]
    active = slots < visible[:, None]
    if window is not None:
        active &= (positions < 0).int().cumsum(1) == 0
    if (active & ((positions < 0) | (positions >= visible[:, None]))).any().item():
        raise ValueError("active sparse index is outside its query's visible KV range")
    selected = positions.masked_fill(~active, 0).long()
    keys = key[selected].float()
    ropes = kr[selected].float() if kr is not None else None
    valid = active
    if window is not None:
        swa = query_rows[:, None] + torch.arange(128, device=q.device)
        keys = torch.cat((window[swa].float(), keys), dim=1)
        if ropes is not None:
            ropes = torch.cat((window_rope[swa].float(), ropes), dim=1)
        valid = torch.cat((swa >= window_pad, active), dim=1)

    query = q[:prefix_rows].float()
    rotary = qr[:prefix_rows].float() if qr is not None else None
    grad = dy[:prefix_rows].float()
    score = torch.bmm(query, keys.mT)
    if rotary is not None:
        score = score + torch.bmm(rotary, ropes.mT)
    score = score * scale
    logits = (score - stats[:prefix_rows, :, None]).masked_fill(~valid[:, None], -torch.inf)
    p = logits.exp()
    if denom is not None:
        p = p / denom[:prefix_rows, :, None]
    dp = torch.bmm(grad, keys.mT)
    if window is None:
        dot = (grad * saved_out[:prefix_rows].float()).sum(-1, keepdim=True)
        ds = (p * (dp - dot)).to(q.dtype).float()
        value_weights = p.to(q.dtype).float()
    else:
        ds = p * (dp - (p * dp).sum(-1, keepdim=True))
        value_weights = p
    dq[:prefix_rows] = torch.bmm(ds, keys) * scale
    if rotary is not None:
        dqr[:prefix_rows] = torch.bmm(ds, ropes) * scale

    key_update = torch.bmm(ds.mT, query)
    value_update = torch.bmm(value_weights.mT, grad)
    rope_update = torch.bmm(ds.mT, rotary) if rotary is not None else None
    if window is None:
        dkv[:, :dim].index_add_(0, selected.flatten(), key_update.flatten(0, 1))
        dkv[:, dim:].index_add_(0, selected.flatten(), value_update.flatten(0, 1))
        if rope_update is not None:
            dkr.index_add_(0, selected.flatten(), rope_update.flatten(0, 1))
    else:
        combined = key_update * scale + value_update
        dkv.index_add_(0, swa.flatten(), combined[:, :128].flatten(0, 1))
        dkv.index_add_(0, (selected + window.shape[0]).flatten(), combined[:, 128:].flatten(0, 1))
        if rope_update is not None:
            dkr.index_add_(0, swa.flatten(), rope_update[:, :128].flatten(0, 1) * scale)
            dkr.index_add_(0, (selected + window.shape[0]).flatten(), rope_update[:, 128:].flatten(0, 1) * scale)
        norms[:prefix_rows, :sparse_width] = p[:, :, 128:].mean(1)
