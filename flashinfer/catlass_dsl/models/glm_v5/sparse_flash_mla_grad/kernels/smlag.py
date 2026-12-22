# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Public CATLASS DSL implementation of sparse flash MLA backward."""

import catlass.tla as tla
import torch

from flashinfer.operators.models.glm_v5._sparse_grad_validation import validate_scale, validate_sequence_lengths

from ._attention_device import attention_device
from ._attention_grad_boundary import (
    _boundary_grad,
    _prepare_causal_prefix_grad,
    _sequence_value,
)
from ._attention_grad_pipeline import _prepare_causal_indices, _stage
from ._attention_grad_rope import _smlag_rope_cvc
from .smlag_kernels import _smlag_cvc


_PRECISE_PREFIX_ROWS = 128
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_MIN_TOPK = 128
_MAX_TOPK = 8192
_MAX_BATCH = 4096
_UB_INDEX_LIMIT_NO_ROPE = 1024
_UB_INDEX_LIMIT_ROPE = 2176


def _smlag_single_sequence(
    query,
    d_out,
    out,
    lse,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    seqused_q,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    ori_topk_length,
    cmp_topk_length,
    softmax_scale,
    cmp_ratio,
    query_rope,
    ori_key_rope,
    cmp_key_rope,
    *,
    out_buffers=None,
):
    """Run one BSND sequence with B=1 and N1=64."""
    _, rows, heads, dim = query.shape
    original_rows, compressed_rows = ori_kv.shape[1], cmp_kv.shape[1]
    topk = cmp_sparse_indices.shape[-1]
    use_rope = query_rope is not None
    device = query.device

    capabilities = attention_device(device)
    resident_blocks = min(32, capabilities.mixed_blocks)
    used_q = _sequence_value(seqused_q, rows, rows, device, "seqused_q")
    used_ori = _sequence_value(seqused_ori_kv, original_rows, original_rows, device, "seqused_ori_kv")
    used_cmp = _sequence_value(seqused_cmp_kv, compressed_rows, compressed_rows, device, "seqused_cmp_kv")
    if cmp_ratio == 4 and cmp_residual_kv is None:
        raise ValueError("cmp_residual_kv is required for compressed causal attention with ratio 4")
    residual = _sequence_value(cmp_residual_kv, cmp_ratio - 1, 0, device, "cmp_residual_kv")
    counts = []
    for lengths, maximum in ((ori_topk_length, 128), (cmp_topk_length, topk)):
        if lengths is not None:
            if (
                lengths.shape != (1, rows, 1)
                or lengths.device != device
                or lengths.dtype != torch.int32
                or (lengths < 0).any().item()
            ):
                raise ValueError("topk lengths must be nonnegative int32 [B,S1,N2] on the query device")
            lengths = lengths.view(rows).clamp(max=maximum)
        counts.append(lengths)

    first_visible = used_cmp * cmp_ratio + residual - rows + 1
    fused_uncompressed = (
        cmp_ratio == 1
        and used_q == rows
        and rows > _PRECISE_PREFIX_ROWS
        and used_ori == original_rows
        and used_ori >= rows
        and used_cmp == compressed_rows
        and used_cmp >= max(rows, topk)
        and all(length is None for length in counts)
    )
    fused_compressed_prefix = (
        cmp_ratio == 4
        and use_rope
        and used_q == rows
        and rows > _PRECISE_PREFIX_ROWS
        and used_ori == original_rows
        and used_ori >= rows
        and used_cmp == compressed_rows
        and used_cmp >= topk
        and first_visible >= 1
        and all(length is None for length in counts)
        and (first_visible // cmp_ratio < topk or used_ori - rows < 127)
    )
    if (fused_uncompressed or fused_compressed_prefix) and use_rope:
        return _smlag_rope_full(
            query,
            d_out,
            out,
            lse,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            softmax_scale,
            query_rope,
            ori_key_rope,
            cmp_key_rope,
            first_visible,
            used_cmp,
            residual,
            fused_prefix=True,
            cmp_ratio=cmp_ratio,
            out_buffers=out_buffers,
        )
    if not fused_uncompressed and (
        cmp_ratio == 1
        or used_q != rows
        or rows == 0
        or first_visible // cmp_ratio < topk
        or used_ori != original_rows
        or used_cmp != compressed_rows
        or used_ori - rows < 127
        or any(length is not None for length in counts)
    ):
        return _boundary_grad(
            query,
            d_out,
            out,
            lse,
            None,
            cmp_kv,
            cmp_kv,
            cmp_sparse_indices,
            softmax_scale,
            original=ori_kv,
            qr=query_rope,
            kr=cmp_key_rope,
            original_rope=ori_key_rope,
            used_q=used_q,
            used_kv=used_cmp,
            used_original=used_ori,
            residual=residual,
            ori_counts=counts[0],
            cmp_counts=counts[1],
            cmp_ratio=cmp_ratio,
            out_buffers=out_buffers,
        )

    if use_rope:
        return _smlag_rope_full(
            query,
            d_out,
            out,
            lse,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            softmax_scale,
            query_rope,
            ori_key_rope,
            cmp_key_rope,
            first_visible,
            used_cmp,
            residual,
            out_buffers=out_buffers,
        )

    q, dy, saved_out = (t.view(-1, dim) for t in (query, d_out, out))
    window_pad = max(0, rows + 127 - original_rows)
    padded_ori = torch.nn.functional.pad(ori_kv, (0, 0, 0, 0, window_pad, 0)) if window_pad else ori_kv
    ori, cmp = padded_ori.view(-1, dim), cmp_kv.view(-1, dim)
    indices = cmp_sparse_indices.view(rows, topk)
    if out_buffers is not None:
        dq = out_buffers[0]
        dori = out_buffers[1] if window_pad == 0 else torch.empty_like(padded_ori)
        dcmp = out_buffers[2]
        norms = out_buffers[5]
    else:
        dq = torch.empty_like(query)
        dori, dcmp = torch.empty_like(padded_ori), torch.empty_like(cmp_kv)
        norms = torch.empty_like(cmp_sparse_indices, dtype=torch.float32)

    def scratch(shape, tensor_dtype=torch.float32):
        return torch.empty(shape, dtype=tensor_dtype, device=device)

    swa_rows = rows + 127
    accum = scratch((swa_rows + compressed_rows, dim))
    status = torch.empty((rows, 2), dtype=torch.int32, device=device)
    partial = scratch((2, rows, topk))
    half_index_count = topk // 2
    work_indices = (
        scratch((2 * resident_blocks, half_index_count), torch.int32)
        if half_index_count > _UB_INDEX_LIMIT_NO_ROPE
        else scratch((1,), torch.int32)
    )
    with torch.npu.device(device):
        prefix_counts = status
        if fused_uncompressed:
            prefix_counts = indices.new_empty(rows)
            status = indices.new_empty(rows)
            safe = torch.empty_like(indices)
            _stage(_prepare_causal_indices, (indices, safe, prefix_counts, status), (tla.Int32(first_visible),))
            indices = safe
        _stage(
            _smlag_cvc,
            (
                q,
                dy,
                ori,
                cmp,
                indices,
                dq.view(-1, dim),
                accum,
                lse.flatten(),
                saved_out,
                partial.flatten(),
                dori.view(-1, dim),
                dcmp.view(-1, dim),
                norms.view(rows, topk),
                status,
                prefix_counts,
                work_indices,
            ),
            (tla.Int32(first_visible), tla.Float32(softmax_scale), tla.Int32(0), tla.Int32(rows)),
            constants=(capabilities.l2_bytes, fused_uncompressed, window_pad),
            blocks=min(rows, resident_blocks),
        )
    if status.amin().item() < 0:
        if fused_uncompressed:
            raise ValueError("active sparse index is outside its query's visible KV range")
        del accum, partial
        return _boundary_grad(
            query,
            d_out,
            out,
            lse,
            None,
            cmp_kv,
            cmp_kv,
            cmp_sparse_indices,
            softmax_scale,
            original=ori_kv,
            used_q=used_q,
            used_kv=used_cmp,
            used_original=used_ori,
            residual=residual,
            out_buffers=out_buffers,
        )
    if out_buffers is not None:
        if window_pad:
            out_buffers[1].copy_(dori[:, window_pad:])
        return out_buffers
    empty_q = torch.empty((0,), dtype=query.dtype, device=device)
    return dq, dori[:, window_pad:], dcmp, scratch((0,)), scratch((0,)), norms, empty_q, empty_q, empty_q


def _sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    softmax_scale,
    cmp_ratio,
    *,
    ori_sparse_indices=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="BSND",
    layout_kv="BSND",
    query_rope=None,
    ori_key_rope=None,
    cmp_key_rope=None,
    out_buffers=None,
):
    """Run BSND sparse MLA backward supporting FP16/BF16, B in [1, 4096], N1=64, K2 in [128, 8192].

    Always returns a 9-tuple (dq, dori_kv, dcmp_kv, dsinks, ori_softmax_l1_norm,
    cmp_softmax_l1_norm, dq_rope, dori_key_rope, dcmp_key_rope); the last three
    outputs are empty (0,) tensors when RoPE is omitted.
    """
    _ = metadata  # Reserved parameter ignored by CATLASS DSL backend.
    if layout_q != "BSND" or layout_kv != "BSND":
        raise ValueError("CATLASS SMLAG supports layout_q == layout_kv == 'BSND'")
    validate_scale("softmax_scale", softmax_scale)
    if (
        torch.are_deterministic_algorithms_enabled()
        or cmp_ratio not in (1, 4)
        or (ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right) != (4, 3, 127, 0)
        or any(
            t is not None
            for t in (ori_sparse_indices, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, ori_topk_length, sinks)
        )
    ):
        raise ValueError(
            "CATLASS SMLAG supports BSND FP16/BF16 with B in [1, 4096], N1=64, D=512, "
            "K2 in [128, 8192] (multiple of 128), cmp_ratio in {1, 4}, SWA=128 and two KV banks"
        )

    dtype = q.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError("CATLASS SMLAG supports float16 and bfloat16")
    cmp_ratio = int(cmp_ratio)

    if q.ndim != 4:
        raise ValueError("CATLASS SMLAG requires 4D BSND query [B,S1,N1,512]")
    batch, rows, heads, dim = q.shape
    topk = cmp_sparse_indices.shape[-1] if (cmp_sparse_indices is not None and cmp_sparse_indices.ndim == 4) else -1
    valid_model_shape = (
        1 <= batch <= _MAX_BATCH
        and heads == 64
        and dim == 512
        and ori_kv is not None
        and cmp_kv is not None
        and ori_kv.ndim == cmp_kv.ndim == 4
        and cmp_sparse_indices is not None
        and _MIN_TOPK <= topk <= _MAX_TOPK
        and topk % 128 == 0
        and cmp_sparse_indices.shape == (batch, rows, 1, topk)
    )
    if not valid_model_shape:
        raise ValueError(
            "CATLASS SMLAG supports BSND FP16/BF16 with B in [1, 4096], N1=64, D=512, "
            "K2 in [128, 8192] (multiple of 128), cmp_ratio in {1, 4}, SWA=128 and two KV banks"
        )
    original_rows, compressed_rows = ori_kv.shape[1], cmp_kv.shape[1]
    validate_sequence_lengths(rows, original_rows, compressed_rows)
    if (
        ori_kv.shape != (batch, original_rows, 1, dim)
        or cmp_kv.shape != (batch, compressed_rows, 1, dim)
        or dout.shape != q.shape
        or attn_out.shape != q.shape
        or softmax_lse.shape != (batch, 1, rows, heads)
    ):
        raise ValueError("inconsistent SMLAG tensor shapes")
    expected_topk_len_shape = (batch, rows, 1)

    types = (
        (dtype, (q, dout, attn_out, ori_kv, cmp_kv)),
        (torch.float32, (softmax_lse,)),
        (torch.int32, (cmp_sparse_indices,)),
    )
    rope_inputs = (query_rope, ori_key_rope, cmp_key_rope)
    use_rope = any(t is not None for t in rope_inputs)
    if use_rope:
        for name, rope, base in zip(("query_rope", "ori_key_rope", "cmp_key_rope"), rope_inputs, (q, ori_kv, cmp_kv)):
            if rope is None or rope.shape != (*base.shape[:-1], 64):
                raise ValueError(f"{name} must have shape {(*base.shape[:-1], 64)} in RoPE mode")
        types += ((dtype, rope_inputs),)
    if q.device.type != "npu" or any(
        t.dtype != expected_dtype or t.device != q.device or not t.is_contiguous()
        for expected_dtype, tensors in types
        for t in tensors
    ):
        raise ValueError("CATLASS SMLAG requires contiguous tensors of the expected dtype on one NPU")

    for name, seq_t in (
        ("seqused_q", seqused_q),
        ("seqused_ori_kv", seqused_ori_kv),
        ("seqused_cmp_kv", seqused_cmp_kv),
        ("cmp_residual_kv", cmp_residual_kv),
    ):
        if seq_t is not None and (seq_t.shape != (batch,) or seq_t.dtype != torch.int32 or seq_t.device != q.device):
            raise ValueError(f"{name} must be an int32 [B] tensor on the query device")
    for name, len_t in (("ori_topk_length", ori_topk_length), ("cmp_topk_length", cmp_topk_length)):
        if len_t is not None and (
            len_t.shape != expected_topk_len_shape or len_t.dtype != torch.int32 or len_t.device != q.device
        ):
            raise ValueError(f"{name} must be an int32 {list(expected_topk_len_shape)} tensor on the query device")

    if batch == 1:
        return _smlag_single_sequence(
            q,
            dout,
            attn_out,
            softmax_lse,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            seqused_q,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_residual_kv,
            ori_topk_length,
            cmp_topk_length,
            softmax_scale,
            cmp_ratio,
            query_rope,
            ori_key_rope,
            cmp_key_rope,
            out_buffers=out_buffers,
        )

    if out_buffers is not None:
        dq, dori, dcmp, dsinks, ori_norm, norms, dqr, dori_rope, dcmp_rope = out_buffers
    else:
        dq = torch.empty_like(q)
        dori = torch.empty_like(ori_kv)
        dcmp = torch.empty_like(cmp_kv)
        norms = torch.empty_like(cmp_sparse_indices, dtype=torch.float32)
        dsinks = ori_norm = torch.empty((0,), dtype=torch.float32, device=q.device)
        if use_rope:
            dqr = torch.empty_like(query_rope)
            dori_rope = torch.empty_like(ori_key_rope)
            dcmp_rope = torch.empty_like(cmp_key_rope)
        else:
            dqr = dori_rope = dcmp_rope = torch.empty((0,), dtype=dtype, device=q.device)

    for b in range(batch):
        bsl = slice(b, b + 1)
        batch_out = (
            dq[bsl],
            dori[bsl],
            dcmp[bsl],
            dsinks,
            ori_norm,
            norms[bsl],
            dqr[bsl] if use_rope else dqr,
            dori_rope[bsl] if use_rope else dori_rope,
            dcmp_rope[bsl] if use_rope else dcmp_rope,
        )
        _smlag_single_sequence(
            q[bsl],
            dout[bsl],
            attn_out[bsl],
            softmax_lse[bsl],
            ori_kv[bsl],
            cmp_kv[bsl],
            cmp_sparse_indices[bsl],
            seqused_q[bsl] if seqused_q is not None else None,
            seqused_ori_kv[bsl] if seqused_ori_kv is not None else None,
            seqused_cmp_kv[bsl] if seqused_cmp_kv is not None else None,
            cmp_residual_kv[bsl] if cmp_residual_kv is not None else None,
            ori_topk_length[bsl] if ori_topk_length is not None else None,
            cmp_topk_length[bsl] if cmp_topk_length is not None else None,
            softmax_scale,
            cmp_ratio,
            query_rope[bsl] if use_rope else None,
            ori_key_rope[bsl] if use_rope else None,
            cmp_key_rope[bsl] if use_rope else None,
            out_buffers=batch_out,
        )

    return (dq, dori, dcmp, dsinks, ori_norm, norms, dqr, dori_rope, dcmp_rope)


def sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    softmax_scale,
    cmp_ratio,
    *,
    ori_sparse_indices=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="BSND",
    layout_kv="BSND",
    query_rope=None,
    ori_key_rope=None,
    cmp_key_rope=None,
):
    """Run BSND sparse MLA backward supporting FP16/BF16, B in [1, 4096], N1=64, K2 in [128, 8192].

    Always returns a 9-tuple (dq, dori_kv, dcmp_kv, dsinks, ori_softmax_l1_norm,
    cmp_softmax_l1_norm, dq_rope, dori_key_rope, dcmp_key_rope); the last three
    outputs are empty (0,) tensors when RoPE is omitted.
    """
    return _sparse_flash_mla_grad(
        q,
        dout,
        attn_out,
        softmax_lse,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        softmax_scale,
        cmp_ratio,
        ori_sparse_indices=ori_sparse_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        query_rope=query_rope,
        ori_key_rope=ori_key_rope,
        cmp_key_rope=cmp_key_rope,
    )


def _smlag_rope_full(
    query,
    dy,
    out,
    lse,
    original,
    compressed,
    indices,
    scale,
    qr,
    original_rope,
    compressed_rope,
    first_visible,
    used_cmp,
    residual,
    *,
    fused_prefix=False,
    cmp_ratio=1,
    out_buffers=None,
):
    """Accumulate SWA and compressed gradients in FP32 and write all nine public outputs."""
    _, rows, heads, dim = query.shape
    capabilities = attention_device(query.device)
    resident_blocks = min(32, capabilities.mixed_blocks)
    rope_dim = qr.shape[-1]
    swa_rows = rows + 127
    window_pad = max(0, swa_rows - original.shape[1])
    if window_pad:
        padding = (0, 0, 0, 0, window_pad, 0)
        original = torch.nn.functional.pad(original, padding)
        original_rope = torch.nn.functional.pad(original_rope, padding)
    token_rows = swa_rows + compressed.shape[1]
    topk = indices.shape[-1]
    if out_buffers is not None:
        dq = out_buffers[0]
        dori = out_buffers[1] if window_pad == 0 else torch.empty_like(original)
        dcmp = out_buffers[2]
        norms = out_buffers[5]
        dqr = out_buffers[6]
        dori_rope = out_buffers[7] if window_pad == 0 else torch.empty_like(original_rope)
        dcmp_rope = out_buffers[8]
    else:
        dq, dqr, dori, dcmp, dori_rope, dcmp_rope = (
            torch.empty_like(tensor) for tensor in (query, qr, original, compressed, original_rope, compressed_rope)
        )
        norms = lse.new_empty(indices.shape)
    kv_grad = query.new_empty((token_rows, dim), dtype=torch.float32)
    rope_grad = query.new_empty((token_rows, rope_dim), dtype=torch.float32)
    prefix_rows = _PRECISE_PREFIX_ROWS if fused_prefix else 0
    if fused_prefix:
        kv_grad.zero_()
        rope_grad.zero_()
        norms.zero_()
        _prepare_causal_prefix_grad(
            query[0],
            dy[0],
            lse.view(rows, heads),
            None,
            compressed[0, :, 0],
            indices.view(rows, topk),
            scale,
            qr[0],
            compressed_rope[0, :, 0],
            dq[0],
            dqr[0],
            kv_grad,
            rope_grad,
            prefix_rows,
            window=original[0, -swa_rows:, 0],
            window_rope=original_rope[0, -swa_rows:, 0],
            window_pad=window_pad,
            norms=norms.view(rows, topk),
            cmp_ratio=cmp_ratio,
            residual=residual,
        )
    status = indices.new_empty((rows, 2))
    index_count = topk + 128
    work_indices = (
        indices.new_empty((2 * resident_blocks, index_count))
        if index_count > _UB_INDEX_LIMIT_ROPE
        else indices.new_empty((1,))
    )
    with torch.npu.device(query.device):
        _stage(
            _smlag_rope_cvc,
            (
                query.view(-1, dim),
                qr.view(-1, rope_dim),
                dy.view(-1, dim),
                original[0, -swa_rows:, 0],
                compressed.view(-1, dim),
                original_rope[0, -swa_rows:, 0],
                compressed_rope.view(-1, rope_dim),
                indices.view(rows, topk),
                dq.view(-1, dim),
                dqr.view(-1, rope_dim),
                kv_grad,
                rope_grad,
                lse.flatten(),
                out.view(-1, dim),
                dori.view(-1, dim),
                dcmp.view(-1, dim),
                dori_rope.view(-1, rope_dim),
                dcmp_rope.view(-1, rope_dim),
                norms.view(rows, topk),
                status,
                work_indices,
            ),
            (tla.Int32(first_visible), tla.Float32(scale)),
            constants=(capabilities.l2_bytes, resident_blocks, prefix_rows, window_pad, cmp_ratio),
            blocks=min(rows - prefix_rows, resident_blocks),
        )
    if status[prefix_rows:].amin().item() < 0:
        if fused_prefix:
            raise ValueError("active sparse index is outside its query's visible KV range")
        del kv_grad, rope_grad
        return _boundary_grad(
            query,
            dy,
            out,
            lse,
            None,
            compressed,
            compressed,
            indices,
            scale,
            original=original[:, window_pad:] if window_pad else original,
            qr=qr,
            kr=compressed_rope,
            original_rope=original_rope[:, window_pad:] if window_pad else original_rope,
            used_q=rows,
            used_kv=used_cmp,
            used_original=original.shape[1] - window_pad,
            residual=residual,
            out_buffers=out_buffers,
        )
    if out_buffers is not None:
        if window_pad:
            out_buffers[1].copy_(dori[:, window_pad:])
            out_buffers[7].copy_(dori_rope[:, window_pad:])
        return out_buffers
    empty = lse.new_empty(0)
    return (dq, dori[:, window_pad:], dcmp, empty, empty, norms, dqr, dori_rope[:, window_pad:], dcmp_rope)


def run_smlag(
    query,
    d_out,
    out,
    lse,
    ori_kv,
    cmp_kv,
    cmp_indices,
    scale,
    query_rope=None,
    ori_key_rope=None,
    cmp_key_rope=None,
    *,
    cmp_ratio=4,
    cmp_residual_kv=None,
):
    """Run the model-specialized SMLAG path with compression ratio 1 or 4."""
    batch = query.shape[0]
    if cmp_ratio != 1 and cmp_residual_kv is None:
        cmp_residual_kv = query.new_zeros(batch, dtype=torch.int32)
    cmp_mask = 0 if cmp_kv is None else 3
    return sparse_flash_mla_grad(
        query,
        d_out,
        out,
        lse,
        ori_kv,
        cmp_kv,
        cmp_indices,
        scale,
        cmp_ratio,
        ori_sparse_indices=None,
        cu_seqlens_q=None,
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=None,
        seqused_ori_kv=None,
        seqused_cmp_kv=None,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=None,
        cmp_topk_length=None,
        sinks=None,
        metadata=None,
        ori_mask_mode=4,
        cmp_mask_mode=cmp_mask,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="BSND",
        layout_kv="BSND",
        query_rope=query_rope,
        ori_key_rope=ori_key_rope,
        cmp_key_rope=cmp_key_rope,
    )
