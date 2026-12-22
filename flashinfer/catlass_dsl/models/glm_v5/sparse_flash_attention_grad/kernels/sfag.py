# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Public CATLASS DSL implementation of sparse flash attention backward."""

import catlass.tla as tla
import torch

from flashinfer.operators.models.glm_v5._sparse_grad_validation import validate_scale, validate_sequence_lengths

from ._attention_device import attention_device
from ._attention_grad_boundary import (
    _boundary_grad,
    _full_sparse_rows,
    _prepare_causal_prefix_grad,
)
from ._attention_grad_pipeline import _convert, _gemm, _stage
from ._attention_grad_rope import _sfag_cvc
from .sfag_kernels import (
    _KV_WRITEBACK_ROWS,
    _convert_kv_pair,
    _gather_sfag,
    _row_dot,
    _score_gradient_tiles,
    _sfag_grad_scatter_tiles,
)


_PRECISE_PREFIX_ROWS = 128
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_TOPK = tuple(range(1024, 8193, 1024))
_MAX_BATCH = 4096
_UB_INDEX_LIMIT = 2176


def _sfag_single_sequence(
    query,
    key,
    value,
    sparse_indices,
    d_out,
    out,
    softmax_max,
    softmax_sum,
    scale_value,
    query_rope,
    key_rope,
    *,
    out_buffers=None,
):
    """Execute one BSND sequence with B=1 and N1=64."""
    _, rows, heads, dim = query.shape
    kv_rows, topk = key.shape[1], sparse_indices.shape[-1]
    has_rope = query_rope is not None
    rope_dim = query_rope.shape[-1] if has_rope else 64
    dtype = query.dtype
    device = query.device

    shared_kv = value.data_ptr() == key.data_ptr()
    complete = shared_kv and kv_rows % 16 == 0 and rows > 0 and kv_rows - rows + 1 >= topk
    fused_prefix = (
        not complete and shared_kv and rows > _PRECISE_PREFIX_ROWS and kv_rows % 16 == 0 and kv_rows >= max(rows, topk)
    )
    if not (complete or fused_prefix) and not _full_sparse_rows(sparse_indices.view(rows, topk), kv_rows - rows + 1, 1):
        return _boundary_grad(
            query,
            d_out,
            out,
            softmax_max,
            softmax_sum,
            key,
            value,
            sparse_indices,
            scale_value,
            qr=query_rope,
            kr=key_rope,
            used_q=rows,
            used_kv=kv_rows,
            out_buffers=out_buffers,
        )

    q, dy, saved_out = (t.view(-1, dim) for t in (query, d_out, out))
    k, v = (t.view(-1, dim) for t in (key, value))
    indices = sparse_indices.view(rows, topk)
    if out_buffers is not None:
        dq, dk, dv = out_buffers[0], out_buffers[1], out_buffers[2]
    else:
        dq, dk, dv = (torch.empty_like(tensor) for tensor in (query, key, value))
    if has_rope:
        qr, kr = query_rope.view(-1, rope_dim), key_rope.view(-1, rope_dim)
        if out_buffers is not None:
            dqr, dkr = out_buffers[3], out_buffers[4]
        else:
            dqr, dkr = torch.empty_like(query_rope), torch.empty_like(key_rope)
    else:
        dummy_in = torch.empty((1, rope_dim), dtype=dtype, device=device)
        qr = kr = dummy_in
        if out_buffers is not None:
            dqr, dkr = out_buffers[3], out_buffers[4]
        else:
            dqr = dkr = torch.empty((0,), dtype=dtype, device=device)

    capabilities = attention_device(device)
    resident_blocks = min(32, capabilities.mixed_blocks)

    def scratch(shape, tensor_dtype=torch.float32):
        return torch.empty(shape, dtype=tensor_dtype, device=device)

    work_indices = (
        scratch((2 * resident_blocks, topk), torch.int32) if topk > _UB_INDEX_LIMIT else scratch((1,), torch.int32)
    )

    if complete or fused_prefix:
        dkv_acc = scratch((kv_rows, 2 * dim))
        dkr_acc = scratch((kv_rows, rope_dim)) if has_rope else scratch((1, rope_dim))
        prefix_rows = _PRECISE_PREFIX_ROWS if fused_prefix else 0
        if fused_prefix:
            dkv_acc.zero_()
            if has_rope:
                dkr_acc.zero_()
            _prepare_causal_prefix_grad(
                query[0],
                d_out[0],
                softmax_max.view(rows, heads),
                softmax_sum.view(rows, heads),
                k,
                indices,
                scale_value,
                query_rope[0] if has_rope else None,
                kr if has_rope else None,
                dq[0],
                dqr[0] if has_rope else None,
                dkv_acc,
                dkr_acc if has_rope else None,
                prefix_rows,
                saved_out=out[0],
            )
        status = scratch((rows, 2), torch.int32)
        dqr_buf = dqr.view(-1, rope_dim) if has_rope else qr
        dkr_buf = dkr.view(-1, rope_dim) if has_rope else kr
        with torch.npu.device(device):
            _stage(
                _sfag_cvc,
                (
                    q,
                    qr,
                    dy,
                    k,
                    kr,
                    indices,
                    dq.view(-1, dim),
                    dqr_buf,
                    dkv_acc,
                    dkr_acc,
                    softmax_max.flatten(),
                    softmax_sum.flatten(),
                    saved_out,
                    dk.view(-1, dim),
                    dv.view(-1, dim),
                    dkr_buf,
                    status,
                    work_indices,
                ),
                (tla.Float32(scale_value),),
                constants=(False, True, capabilities.l2_bytes, resident_blocks, prefix_rows, has_rope),
                blocks=min(rows, resident_blocks),
            )
        checked = status[prefix_rows:]
        if checked.amin().item() < 0:
            if fused_prefix:
                raise ValueError("active sparse index is outside its query's visible KV range")
            del dkv_acc, dkr_acc
            return _boundary_grad(
                query,
                d_out,
                out,
                softmax_max,
                softmax_sum,
                key,
                value,
                sparse_indices,
                scale_value,
                qr=query_rope,
                kr=key_rope,
                used_q=rows,
                used_kv=kv_rows,
                out_buffers=out_buffers,
            )
        return out_buffers if out_buffers is not None else (dq, dk, dv, dqr, dkr, scratch((0,)))

    if has_rope:
        dkr_acc = torch.zeros_like(kr, dtype=torch.float32)
    else:
        dkr_acc = scratch((1, rope_dim))
    dk_acc = dv_acc = None
    if shared_kv:
        dkv_acc = torch.zeros((kv_rows, 2 * dim), dtype=torch.float32, device=device)
    else:
        dk_acc = torch.zeros_like(k, dtype=torch.float32)
        dv_acc = torch.zeros_like(v, dtype=torch.float32)
    query_chunk = 4096 if shared_kv else 128
    dqr_buf = dqr.view(-1, rope_dim) if has_rope else qr
    with torch.npu.device(device):
        for start in range(0, rows, query_chunk):
            count = min(query_chunk, rows - start)
            qslice = slice(start * heads, (start + count) * heads)
            if shared_kv:
                _stage(
                    _sfag_cvc,
                    (
                        q[qslice],
                        qr[qslice] if has_rope else qr,
                        dy[qslice],
                        k,
                        kr,
                        indices[start : start + count],
                        dq.view(-1, dim)[qslice],
                        dqr_buf[qslice] if has_rope else dqr_buf,
                        dkv_acc,
                        dkr_acc,
                        softmax_max.flatten()[qslice],
                        softmax_sum.flatten()[qslice],
                        saved_out[qslice],
                        k,
                        v,
                        kr,
                        indices,
                        work_indices,
                    ),
                    (tla.Float32(scale_value),),
                    constants=(False, False, capabilities.l2_bytes, resident_blocks, 0, has_rope),
                    blocks=min(count, resident_blocks),
                )
                continue
            idx = indices[start : start + count].flatten()
            selected_k = scratch((count * topk, dim), dtype)
            _stage(_gather_sfag, (k, idx, selected_k))
            if has_rope:
                selected_kr = scratch((count * topk, rope_dim), dtype)
                _stage(_gather_sfag, (kr, idx, selected_kr))
            else:
                selected_kr = kr
            selected_v = scratch((count * topk, dim), dtype)
            _stage(_gather_sfag, (v, idx, selected_v))

            score_shape = (count * heads, topk)
            p, ds = (scratch(score_shape, dtype) for _ in range(2))
            dot = scratch((count * heads,))
            _stage(_row_dot, (dy[qslice], saved_out[qslice], dot))
            _stage(
                _score_gradient_tiles,
                (
                    q[qslice],
                    selected_k,
                    qr[qslice] if has_rope else qr,
                    selected_kr,
                    dy[qslice],
                    selected_v,
                    softmax_max.flatten()[qslice],
                    softmax_sum.flatten()[qslice],
                    dot,
                    p,
                    ds,
                    dot,
                ),
                (tla.Float32(scale_value),),
                (False, has_rope),
                blocks=min(count, capabilities.mixed_blocks),
            )

            dq_tmp = scratch((count * heads, dim))
            _gemm(ds, selected_k, dq_tmp, (count, heads, dim, topk))
            _convert(dq_tmp, dq.view(-1, dim)[qslice], scale_value)
            if has_rope:
                dqr_tmp = scratch((count * heads, rope_dim))
                _gemm(ds, selected_kr, dqr_tmp, (count, heads, rope_dim, topk))
                _convert(dqr_tmp, dqr_buf[qslice], scale_value)

            idx_rows = indices[start : start + count]
            _stage(
                _sfag_grad_scatter_tiles,
                (ds, p, q[qslice], dy[qslice], idx_rows, dk_acc, dv_acc),
                constants=(True,),
                blocks=min(count, capabilities.mixed_blocks),
            )
            if has_rope:
                _stage(
                    _sfag_grad_scatter_tiles,
                    (ds, p, qr[qslice], qr[qslice], idx_rows, dkr_acc, dkr_acc),
                    constants=(False,),
                    blocks=min(count, capabilities.mixed_blocks),
                )

        if shared_kv:
            keys, values = dk.view(-1, dim), dv.view(-1, dim)
            tail = kv_rows % _KV_WRITEBACK_ROWS
            if tail:
                start = kv_rows - tail
                torch.mul(dkv_acc[start:, :dim], scale_value, out=keys[start:])
                values[start:].copy_(dkv_acc[start:, dim:])
                dkv_acc, keys, values = dkv_acc[:start], keys[:start], values[:start]
            if dkv_acc.numel():
                _stage(_convert_kv_pair, (dkv_acc, keys, values), (tla.Float32(scale_value),))
        else:
            _convert(dk_acc, dk, scale_value)
            _convert(dv_acc, dv, 1.0)
        if has_rope:
            _convert(dkr_acc, dkr, scale_value)
    return out_buffers if out_buffers is not None else (dq, dk, dv, dqr, dkr, scratch((0,)))


def _sparse_flash_attention_grad(
    query,
    key,
    value,
    sparse_indices,
    d_out,
    attn_out,
    softmax_max,
    softmax_sum,
    scale_value,
    sparse_block_size,
    *,
    query_rope=None,
    key_rope=None,
    sinks=None,
    actual_seq_qlen=None,
    actual_seq_kvlen=None,
    layout="BSND",
    sparse_mode=3,
    win_left=(1 << 63) - 1,
    win_right=(1 << 63) - 1,
    attention_mode=0,
    out_buffers=None,
):
    """Sparse flash attention backward supporting BSND, FP16/BF16, B in [1, 4096], N1=64, optional RoPE."""
    if (
        layout != "BSND"
        or sparse_mode != 3
        or sparse_block_size != 1
        or sinks is not None
        or actual_seq_qlen is not None
        or actual_seq_kvlen is not None
        or value is None
        or win_left != (1 << 63) - 1
        or win_right != (1 << 63) - 1
        or attention_mode != 0
    ):
        raise ValueError("CATLASS SFAG expects BSND rightDownCausal token selection (block_size=1) without sinks")
    validate_scale("scale_value", scale_value)
    if (query_rope is None) != (key_rope is None):
        raise ValueError("query_rope and key_rope must be supplied together or both omitted")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("CATLASS SFAG uses nondeterministic indexed gradient accumulation")

    dtype = query.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError("CATLASS SFAG supports float16 and bfloat16")
    has_rope = query_rope is not None

    if query.ndim != 4:
        raise ValueError("BSND layout requires 4D query [B,S1,N1,512]")
    batch, rows, heads, dim = query.shape
    if not 1 <= batch <= _MAX_BATCH:
        raise ValueError(f"CATLASS SFAG supports B in [1, {_MAX_BATCH}]")
    if heads != 64 or dim != 512:
        raise ValueError("CATLASS SFAG supports N1=64 and D=512")
    kv_rows = key.shape[1] if key.ndim == 4 else -1
    topk = sparse_indices.shape[-1] if sparse_indices.ndim == 4 else -1
    if topk not in _SUPPORTED_TOPK:
        raise ValueError("CATLASS SFAG supports TopK in {1024, 2048, ..., 8192}")
    validate_sequence_lengths(rows, kv_rows)
    if key.shape != (batch, kv_rows, 1, 512) or value.shape != key.shape:
        raise ValueError("CATLASS SFAG expects one KV head and matching positive K/V shapes")
    if attn_out.shape == (batch * rows, heads, dim):
        attn_out = attn_out.view_as(query)
    expected_stats = (batch, 1, rows, heads)
    if (
        d_out.shape != query.shape
        or attn_out.shape != query.shape
        or sparse_indices.shape != (batch, rows, 1, topk)
        or softmax_max.shape != expected_stats
        or softmax_sum.shape != expected_stats
    ):
        raise ValueError("inconsistent SFAG tensor shapes")
    if has_rope and (query_rope.shape != (batch, rows, heads, 64) or key_rope.shape != (batch, kv_rows, 1, 64)):
        raise ValueError("inconsistent SFAG RoPE shapes (expected Dr=64)")

    main_tensors = [query, key, value, d_out, attn_out]
    if has_rope:
        main_tensors.extend((query_rope, key_rope))
    types = (
        (dtype, tuple(main_tensors)),
        (torch.float32, (softmax_max, softmax_sum)),
        (torch.int32, (sparse_indices,)),
    )
    if query.device.type != "npu" or any(
        t.dtype != expected_dtype or t.device != query.device or not t.is_contiguous()
        for expected_dtype, tensors in types
        for t in tensors
    ):
        raise ValueError("CATLASS SFAG requires contiguous tensors of the expected dtype on one NPU")

    if batch == 1:
        return _sfag_single_sequence(
            query,
            key,
            value,
            sparse_indices,
            d_out,
            attn_out,
            softmax_max,
            softmax_sum,
            scale_value,
            query_rope,
            key_rope,
            out_buffers=out_buffers,
        )

    if out_buffers is not None:
        dq, dk, dv, dqr, dkr, empty_sinks = out_buffers
    else:
        dq = torch.empty_like(query)
        dk = torch.empty_like(key)
        dv = torch.empty_like(value)
        dqr = torch.empty_like(query_rope) if has_rope else torch.empty((0,), dtype=dtype, device=query.device)
        dkr = torch.empty_like(key_rope) if has_rope else torch.empty((0,), dtype=dtype, device=query.device)
        empty_sinks = torch.empty((0,), dtype=torch.float32, device=query.device)
    for b in range(batch):
        bsl = slice(b, b + 1)
        batch_out = (
            dq[bsl],
            dk[bsl],
            dv[bsl],
            dqr[bsl] if has_rope else dqr,
            dkr[bsl] if has_rope else dkr,
            empty_sinks,
        )
        _sfag_single_sequence(
            query[bsl],
            key[bsl],
            value[bsl],
            sparse_indices[bsl],
            d_out[bsl],
            attn_out[bsl],
            softmax_max[bsl],
            softmax_sum[bsl],
            scale_value,
            query_rope[bsl] if has_rope else None,
            key_rope[bsl] if has_rope else None,
            out_buffers=batch_out,
        )
    return dq, dk, dv, dqr, dkr, empty_sinks


def sparse_flash_attention_grad(
    query,
    key,
    value,
    sparse_indices,
    d_out,
    attn_out,
    softmax_max,
    softmax_sum,
    scale_value,
    sparse_block_size,
    *,
    query_rope=None,
    key_rope=None,
    sinks=None,
    actual_seq_qlen=None,
    actual_seq_kvlen=None,
    layout="BSND",
    sparse_mode=3,
    win_left=(1 << 63) - 1,
    win_right=(1 << 63) - 1,
    attention_mode=0,
):
    """Sparse flash attention backward supporting BSND, FP16/BF16, B in [1, 4096], N1=64, optional RoPE."""
    return _sparse_flash_attention_grad(
        query,
        key,
        value,
        sparse_indices,
        d_out,
        attn_out,
        softmax_max,
        softmax_sum,
        scale_value,
        sparse_block_size,
        query_rope=query_rope,
        key_rope=key_rope,
        sinks=sinks,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen,
        layout=layout,
        sparse_mode=sparse_mode,
        win_left=win_left,
        win_right=win_right,
        attention_mode=attention_mode,
    )


def run_sfag(query, key, indices, d_out, attn_out, softmax_max, softmax_sum, query_rope, key_rope, scale):
    """Run the SFAG path with its five gradient outputs."""
    return sparse_flash_attention_grad(
        query,
        key,
        key,
        indices,
        d_out,
        attn_out,
        softmax_max,
        softmax_sum,
        scale,
        1,
        query_rope=query_rope,
        key_rope=key_rope,
        sinks=None,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
        layout="BSND",
        sparse_mode=3,
        win_left=(1 << 63) - 1,
        win_right=(1 << 63) - 1,
        attention_mode=0,
    )[:5]
