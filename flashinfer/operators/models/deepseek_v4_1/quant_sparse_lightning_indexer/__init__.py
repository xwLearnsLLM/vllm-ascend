# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Paged QSLI Decode and snapshot planning for DeepSeek V4.1."""

from functools import lru_cache

from flashinfer.runtime import build_signature, current_hardware
from flashinfer.runtime.runner import resolve_operator_runner
from ._warm import cached_tensor_runner

__all__ = ["quant_sparse_lightning_indexer", "quant_sparse_lightning_indexer_metadata"]


@lru_cache(maxsize=1)
def _backend_module():
    # Keep torch and the optional backend out of namespace discovery.
    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import runner

    return runner


def quant_sparse_lightning_indexer_metadata(
    context_lens,
    block_table,
    indices,
    page_kv,
    sparse_kv_block_indices,
    qk_dtype,
    sparse_block_kv,
    *,
    compact_lens=None,
):
    """Plan paged Decode and reserve a snapshot for the current KV and candidate set.

    Create new metadata whenever the KV contents, page mapping, candidates or visible lengths change.
    """
    return _backend_module().quant_sparse_lightning_indexer_metadata(
        context_lens,
        block_table,
        indices,
        page_kv,
        sparse_kv_block_indices,
        qk_dtype,
        sparse_block_kv,
        compact_lens=compact_lens,
    )


def quant_sparse_lightning_indexer(
    q,
    kv_cache,
    weights,
    metadata,
    *,
    topk=512,
    return_value=False,
    return_logits=False,
    backend=None,
    kernel_id=None,
):
    """Select the registered Decode implementation and consume its metadata."""
    import torch

    state = getattr(metadata, "_paged_sparse_mqa_state", None)
    if state is None:
        raise TypeError("metadata must come from quant_sparse_lightning_indexer_metadata")
    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("q must be a tuple (q_data, q_sf)")
    op = "deepseek_v4_1.quant_sparse_lightning_indexer"
    tensors = (*q, kv_cache, weights, metadata)
    module = _backend_module()
    # A cached runner is valid only for the same typed inputs, active
    # registry and dispatch policy. Explicit selectors use normal resolution.
    if (
        backend is None
        and kernel_id is None
        and type(topk) is int
        and topk == 512
        and return_value is False
        and return_logits is False
        and module.model_profile is not None
        and type(q) is tuple
        and type(q[0]) is torch.Tensor
        and type(q[1]) is torch.Tensor
        and type(kv_cache) is torch.Tensor
        and type(weights) is torch.Tensor
        and type(metadata) is torch.Tensor
    ):
        hit = cached_tensor_runner(op, tensors, module.model_profile, torch)
        if hit is module.quant_sparse_lightning_indexer:
            result = module.run_model(state, q, kv_cache, weights, metadata)
            if result is not None:
                return result

    # Reject invalid packed inputs before dtype-based dispatch masks the Decode error.
    if getattr(q[1], "dtype", None) != torch.int16:
        raise ValueError("q_sf must be int16 with last dimension 2")
    if getattr(kv_cache, "dtype", None) != torch.uint8:
        raise ValueError("kv_cache must be uint8 [P, page_kv, 1, token_bytes]")
    # Selection depends only on the five tensors and the backend selectors.
    # Pass output flags and K to the selected runner on every call, including cache hits.
    _, runner = resolve_operator_runner(
        op,
        tensors,
        None,
        lambda: build_signature(op, tensors),
        hardware=current_hardware(),
        backend=backend,
        kernel_id=kernel_id,
    )
    return runner(q, kv_cache, weights, metadata, topk=topk, return_value=return_value, return_logits=return_logits)
