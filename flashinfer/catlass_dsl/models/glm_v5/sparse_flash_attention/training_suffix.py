# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Dispatch the full-tile portion of a single-batch BSND training call."""

import torch


def launch_full_suffix(query, key, indices, query_rope, key_rope, output, maxima, sums, scale, cores):
    """Write eligible trailing queries and return the row where that suffix starts."""
    seq = query.shape[1]
    width = indices.shape[-1]
    suffix = ((seq - (width - 1)) // cores) * cores
    start = seq - suffix
    if scale <= 0 or start <= 0 or suffix < width:
        return seq

    # The unchecked full-tile kernel needs a data-dependent admission check.
    # Its device-to-host read cannot run during capture: use the native kernel.
    if torch.npu.is_current_stream_capturing():
        return seq

    try:
        from flash_lab_dsl.operators._sparse_forward._full_kv_launch import launch_full, whole_sparse_rows
        from flash_lab_dsl.operators._sparse_forward._smla_launch import _i32_cached
    except ModuleNotFoundError as error:
        if error.name != "flash_lab_dsl":
            raise
        return seq

    rows = indices.view(seq, width)[start:]
    if not whole_sparse_rows(rows, start + 1, 1, seq):
        return seq

    # Flash Lab selects its separate-plane variant from the KV width. Both KV
    # arguments alias the model's latent and RoPE is supplied independently.
    content_dim = key.shape[-1]
    rope_dim = key_rope.shape[-1]
    content = key.view(seq, content_dim)
    rotary = key_rope.view(seq, rope_dim)
    launch_full(
        query[:, start:].view(-1, content_dim),
        content,
        content,
        rows,
        _i32_cached([0, suffix], query.device),
        _i32_cached([0, seq], query.device),
        maxima.flatten(),
        output[:, start:].view(-1, content_dim),
        maxima.view(seq, -1)[start:].flatten(),
        scale,
        0,
        True,
        False,
        rotary=(query_rope[:, start:].view(-1, rope_dim), rotary, rotary),
        sums=sums.view(seq, -1)[start:].flatten(),
    )
    return start
