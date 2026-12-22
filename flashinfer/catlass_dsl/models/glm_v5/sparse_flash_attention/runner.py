# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Launch into the framework's functional or caller-supplied output buffers."""

from flashinfer import config


def validate_on_device(arguments):
    if config.jit_disabled():
        raise RuntimeError("Ascend950 sparse_flash_attention requires CATLASS DSL JIT")
    try:
        from .validation import validate_indices
    except ModuleNotFoundError as exc:
        if exc.name != "catlass":
            raise
        raise RuntimeError("Install the catlass-dsl extra to run Ascend950 sparse_flash_attention") from exc
    validate_indices(arguments)


def run(
    query,
    key,
    value,
    sparse_indices,
    block_table,
    actual_seq_lengths_kv,
    query_rope,
    key_rope,
    attention_out,
    softmax_max,
    softmax_sum,
    *,
    scale_value,
    layout_kv,
    **attributes,
):
    if config.jit_disabled():
        raise RuntimeError("Ascend950 sparse_flash_attention requires CATLASS DSL JIT")
    from torch_npu import get_npu_format

    if any(t.numel() and get_npu_format(t) != 2 for t in (attention_out, softmax_max, softmax_sum)):
        raise ValueError("Ascend950 SFA requires ND output storage")
    try:
        from . import kernels
    except ModuleNotFoundError as exc:
        if exc.name != "catlass":
            raise
        raise RuntimeError("Install the catlass-dsl extra to run Ascend950 sparse_flash_attention") from exc
    if layout_kv == "PA_BSND":
        kernels.run_paged_into(
            query,
            key,
            sparse_indices,
            block_table,
            actual_seq_lengths_kv,
            query_rope,
            key_rope,
            scale_value,
            attention_out,
        )
    else:
        kernels.run_bsnd_into(
            query,
            key,
            sparse_indices,
            query_rope,
            key_rope,
            scale_value,
            attention_out,
            softmax_max,
            softmax_sum,
        )
