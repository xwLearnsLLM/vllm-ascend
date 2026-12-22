# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Ascend950 model SFA and the Flash Lab 0.2.8 compatibility entry."""

_INT64_MAX = (1 << 63) - 1


def _is_a5_device(name):
    return name.replace(" ", "").startswith(("Ascend950DT", "Ascend950PR"))


def _row_mode(pages, pool_pages):
    # Avoid a prepass for short KV. A 16-bin partition covers at most 16M rows.
    if pages * 128 <= 1024:
        return "input"
    if pages * 128 < 1048576 or pool_pages * 128 <= 1048576:
        return "mapped"
    return "physical" if pool_pages * 128 > (1 << 24) else "bucketed"


def _shares_kv_storage(key, value):
    import torch

    return (
        isinstance(value, torch.Tensor)
        and value.device == key.device
        and value.dtype == key.dtype
        and value.shape == key.shape
        and value.stride() == key.stride()
        and value.data_ptr() == key.data_ptr()
    )


def model_sfa(
    query,
    key,
    value,
    sparse_indices,
    block_table=None,
    *,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    scale_value=1.0,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    attention_mode=2,
    return_softmax_lse=False,
):
    """Apply the fixed model defaults before dispatching through the shared Flash Lab ABI."""
    return sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        block_table,
        None,  # actual_seq_lengths_query
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
        None,  # sinks
        scale_value,
        sparse_block_size,
        layout_query,
        layout_kv,
        sparse_mode,
        _INT64_MAX,
        _INT64_MAX,
        attention_mode,
        return_softmax_lse,
    )


def _run_flash_lab(*args):
    from flash_lab_dsl.operators import attention_forward_dsl as flash_lab

    original = getattr(flash_lab, "_sparse_flash_attention_028", flash_lab.sparse_flash_attention)
    return original(*args)


def sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sinks=None,
    scale_value=1.0,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    pre_tokens=_INT64_MAX,
    next_tokens=_INT64_MAX,
    attention_mode=0,
    return_softmax_lse=False,
):
    """Keep the original argument order for existing Flash Lab callers."""
    import torch

    model_options = (
        actual_seq_lengths_query is None
        and sinks is None
        and pre_tokens == next_tokens == _INT64_MAX
        and attention_mode == 2
        and sparse_mode == 3
        and sparse_block_size == 1
        and layout_query == "BSND"
    )
    if (
        model_options
        and layout_kv == "BSND"
        and return_softmax_lse
        and block_table is None
        and actual_seq_lengths_kv is None
        and query.device.type == "npu"
        and query.shape == (1, 16384, 64, 512)
        and key.shape == (1, 16384, 1, 512)
        and _shares_kv_storage(key, value)
        and query_rope is not None
        and query_rope.shape == (1, 16384, 64, 64)
        and key_rope is not None
        and key_rope.shape == (1, 16384, 1, 64)
        and sparse_indices.shape == (1, 16384, 1, 2048)
        and sparse_indices.dtype == torch.int32
        and all(t.dtype == torch.bfloat16 for t in (query, key, query_rope, key_rope))
        and all(
            t.device == query.device and t.is_contiguous() for t in (query, key, sparse_indices, query_rope, key_rope)
        )
        and _is_a5_device(torch.npu.get_device_name(query.device))
    ):
        from .kernels import run_bsnd_training

        return run_bsnd_training(query, key, sparse_indices, query_rope, key_rope, scale_value)

    if (
        model_options
        and layout_kv == "PA_BSND"
        and not return_softmax_lse
        and actual_seq_lengths_kv is not None
        and query_rope is not None
        and key_rope is not None
        and block_table is not None
        and query.device.type == "npu"
        and query.ndim == 4
        and query.dtype == torch.bfloat16
        and query.shape[2:] == (64, 512)
        and key.ndim == 4
        and key.shape[1:] == (128, 1, 512)
        and key.shape[0] > 0
        and _shares_kv_storage(key, value)
        and sparse_indices.shape == (query.shape[0], query.shape[1], 1, 2048)
        and block_table.ndim == 2
        and block_table.shape[0] == query.shape[0]
        and block_table.shape[1] > 0
        and actual_seq_lengths_kv.shape == (query.shape[0],)
        and max(
            key.shape[0] * 128,
            block_table.shape[1] * 128,
            block_table.numel(),
            sparse_indices.numel(),
        )
        <= 2**31 - 1
        and _is_a5_device(torch.npu.get_device_name(query.device))
    ):
        if min(query.shape[:2]) <= 0:
            raise ValueError("query requires positive batch and sequence lengths")
        if query_rope.shape != (*query.shape[:-1], 64) or key_rope.shape != (*key.shape[:-1], 64):
            raise ValueError("expected separate 64-dimensional Q/K RoPE")
        if any(t.dtype != query.dtype for t in (key, query_rope, key_rope)):
            raise ValueError("expected BF16 KV and RoPE")
        if any(t.dtype != torch.int32 for t in (sparse_indices, block_table, actual_seq_lengths_kv)):
            raise ValueError("indices, page table and used KV lengths must be int32")
        operands = (query, key, query_rope, key_rope, sparse_indices, block_table, actual_seq_lengths_kv)
        if any(t.device != query.device or not t.is_contiguous() for t in operands):
            raise ValueError("inputs must be contiguous and on one device")
        from .kernels import run_paged

        return run_paged(
            query, key, sparse_indices, block_table, actual_seq_lengths_kv, query_rope, key_rope, scale_value
        )

    return _run_flash_lab(
        query,
        key,
        value,
        sparse_indices,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
        sinks,
        scale_value,
        sparse_block_size,
        layout_query,
        layout_kv,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        return_softmax_lse,
    )
