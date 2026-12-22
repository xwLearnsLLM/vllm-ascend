# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""CATLASS DSL runner for attention.sparse_flash_mla_grad on Ascend950."""

from flashinfer import config


class SparseFlashMlaGradRunner:
    def __init__(self, _descriptor):
        pass

    def __call__(
        self,
        q,
        dout,
        attn_out,
        softmax_lse,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        ori_sparse_indices,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
        sinks,
        metadata,
        query_rope,
        ori_key_rope,
        cmp_key_rope,
        dq,
        dori_kv,
        dcmp_kv,
        dsinks,
        ori_softmax_l1_norm,
        cmp_softmax_l1_norm,
        dq_rope,
        dori_key_rope,
        dcmp_key_rope,
        *,
        softmax_scale,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
    ):
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            import catlass  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("CATLASS DSL requires ascend-catlass-dsl. Install the 'catlass-dsl' extra.") from error

        from .kernels.smlag import _sparse_flash_mla_grad

        _sparse_flash_mla_grad(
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
            out_buffers=(
                dq,
                dori_kv,
                dcmp_kv,
                dsinks,
                ori_softmax_l1_norm,
                cmp_softmax_l1_norm,
                dq_rope,
                dori_key_rope,
                dcmp_key_rope,
            ),
        )
