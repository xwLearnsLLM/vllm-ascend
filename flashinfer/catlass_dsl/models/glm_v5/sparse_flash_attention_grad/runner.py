# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""CATLASS DSL runner for attention.sparse_flash_attention_grad on Ascend950."""

from flashinfer import config


class SparseFlashAttentionGradRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(
        self,
        query,
        key,
        value,
        sparse_indices,
        d_out,
        attn_out,
        softmax_max,
        softmax_sum,
        query_rope,
        key_rope,
        sinks,
        actual_seq_qlen,
        actual_seq_kvlen,
        dq,
        dk,
        dv,
        dq_rope,
        dk_rope,
        d_sinks,
        *,
        scale_value,
        sparse_block_size,
        layout,
        sparse_mode,
        win_left,
        win_right,
        attention_mode,
    ):
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            import catlass  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra.") from error

        from .kernels.sfag import _sparse_flash_attention_grad

        _sparse_flash_attention_grad(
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
            out_buffers=(dq, dk, dv, dq_rope, dk_rope, d_sinks),
        )
