# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""MXFP4 paged Decode, snapshot management and TopK selection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from flashinfer import config

__all__ = [
    "quant_sparse_lightning_indexer",
    "quant_sparse_lightning_indexer_metadata",
]

_HEADS_TIERS = (4, 8, 12, 16, 20, 24, 28, 32)
# UB budget caps (planner 256 KiB arena / ring 256 KiB arena) for the two block tiers.
_MAX_CAPACITY_BY_BLOCK = {8: 2176, 16: 1632}


@dataclass(frozen=True)
class _QsliConfig:
    """Bind a Decode plan to its input geometry and device grid.

    Each of the rows has capacity candidate blocks, with block tokens per
    candidate and page_kv tokens per physical page. Width counts score slots
    before TopK. The same plan can serve different K values and query weights.
    """

    rows: int
    capacity: int
    block: int
    page_kv: int
    cores: int  # Cube workgroups, each paired with two Vector segments.
    qk_dtype: torch.dtype  # Storage dtype for pairs of packed FP4 elements.
    width: int


def _require_jit():
    """Reject a disabled JIT before compiling or submitting any work."""
    if config.jit_disabled():
        raise RuntimeError("QSLI requires CATLASS DSL JIT (FLASHINFER_NPU_JIT_DISABLE=1)")


@lru_cache(maxsize=1)
def _backend():
    """Load the optional DSL once. The cache holds modules only, never tensors."""
    from . import (
        _deepselect_reference_tla,
        _reference_sparse_metadata_tla,
        kernels,
    )

    return _reference_sparse_metadata_tla, kernels, _deepselect_reference_tla


@lru_cache(maxsize=32)
def _num_ai_cores(device):
    """Cache the Cube count reported by each input device for paged Decode."""
    return int(torch.npu.get_device_properties(device).cube_core_num)


model_profile = None


@lru_cache(maxsize=1)
def _native():
    """The optional native host binding uses the same CATLASS kernel handles."""
    from ._metadata_launch import _binding_lock, load_qsli_launcher

    global model_profile
    try:
        with _binding_lock:
            module = load_qsli_launcher()
            model_profile = module.profile
            return module
    except (ImportError, OSError, RuntimeError) as exc:
        # A machine with only the DSL toolchain can still run the Python launcher.
        import logging

        logging.getLogger(__name__).debug("QSLI native launcher unavailable: %s", exc)
        return None


@lru_cache(maxsize=128)
def _model_geometry(rows, cores):
    return _QsliConfig(rows, 2048, 8, 128, cores, torch.int8, 16384)


def _model_config(cfg):
    return (
        cfg.rows <= 384 and cfg.capacity == 2048 and cfg.block == 8 and cfg.page_kv == 128 and cfg.cores in (28, 32, 36)
    )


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
    """Plan paged Decode and allocate its compact KV snapshot on the current stream.

    Each query row supplies a visible context length, request ID and page table.
    Rows of one request must be consecutive and agree on the referenced pages.
    The valid prefix of each candidate row contains strictly increasing logical
    block IDs. Its length is min(C, ceil(context_length / sparse_block_kv)).

    compact_lens supplies the valid token count per row, or the planner derives
    it from the final selected block. Keep the returned tensor and its Python
    attributes together. Create new metadata after changing KV, candidate IDs,
    page mappings or visible lengths.
    """
    if qk_dtype != torch.int8:
        raise NotImplementedError("flashinfer QSLI backend supports packed FP4 (qk_dtype=torch.int8) only")
    if type(page_kv) is not int or page_kv not in (64, 128):
        raise ValueError("page_kv must be 64 or 128")
    if type(sparse_block_kv) is not int or sparse_block_kv not in (8, 16):
        raise ValueError("sparse_block_kv must be 8 or 16")
    if getattr(sparse_kv_block_indices, "ndim", 0) != 2:
        raise ValueError("sparse_kv_block_indices must be [num_q_tokens, num_max_sparse_blocks]")
    rows, capacity = sparse_kv_block_indices.shape
    width = capacity * sparse_block_kv
    if not 0 < rows < 2**31:
        raise ValueError("num_q_tokens must be a positive int32 count")
    # Both block-specific limits also fit the planner's 4096 blocks and uint16 mapping.
    if not 0 < capacity <= _MAX_CAPACITY_BY_BLOCK[sparse_block_kv] or capacity % (page_kv // sparse_block_kv):
        raise ValueError(
            f"num_max_sparse_blocks must be in [1, {_MAX_CAPACITY_BY_BLOCK[sparse_block_kv]}] "
            "and align to page_kv/sparse_block_kv"
        )
    device = sparse_kv_block_indices.device
    # Warm fused plan. The native binding rechecks all input shapes,
    # dtypes and devices before it allocates or enqueues anything.
    if (
        capacity == 2048
        and sparse_block_kv == 8
        and page_kv == 128
        and rows <= 384
        and device.type == "npu"
        and compact_lens is not None
        and type(sparse_kv_block_indices) is torch.Tensor
        and type(context_lens) is torch.Tensor
        and type(indices) is torch.Tensor
        and type(block_table) is torch.Tensor
        and type(compact_lens) is torch.Tensor
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
    ):
        _require_jit()
        cores = _num_ai_cores(device)
        if cores in (28, 32, 36) and _native() is not None:
            planner, ring, _ = _backend()
            prepared = planner.prepare_model(
                _native(), context_lens, block_table, indices, sparse_kv_block_indices, compact_lens, rows, cores
            )
            if prepared is not None:
                plan, words = prepared
                snapshot = ring.ReferenceSparseKV(plan.physical_starts, plan.aiv_ranges, plan.split_kv, words, 8)
                return _metadata(_model_geometry(rows, cores), sparse_kv_block_indices, compact_lens, plan, snapshot)
    if not isinstance(block_table, torch.Tensor) or block_table.ndim != 2 or block_table.stride(1) != 1:
        raise ValueError("block_table must be a row-major matrix with unit inner stride")
    if block_table.shape[0] != rows or block_table.stride(0) >= 2**32:
        raise ValueError("block_table must have T rows and a uint32 row stride")
    if compact_lens is None:
        if not isinstance(context_lens, torch.Tensor) or context_lens.shape != (rows,):
            raise ValueError("context_lens must have shape [T]")
        # Sorted valid blocks can have at most one partial block, at the end.
        last_start = sparse_kv_block_indices[:, -1] * sparse_block_kv
        tail = (context_lens - last_start).clamp(0, sparse_block_kv)
        compact_lens = torch.where(context_lens <= width, context_lens, width - sparse_block_kv + tail)
    if (
        not isinstance(compact_lens, torch.Tensor)
        or compact_lens.dtype != torch.int32
        or compact_lens.shape != (rows,)
        or not compact_lens.is_contiguous()
        or compact_lens.device != device
    ):
        raise ValueError("compact_lens must be a contiguous int32 [rows] tensor on the same NPU device")

    if device.type != "npu":
        raise ValueError("QSLI requires NPU tensors")
    _require_jit()
    planner, ring, _ = _backend()
    cores = _num_ai_cores(device)
    cfg = _QsliConfig(rows, capacity, sparse_block_kv, page_kv, cores, qk_dtype, width)
    # Keep each ring snapshot within signed 32-bit word addressing and each
    # planner's table within signed 32-bit element addressing.
    chunk_rows = min(4096, (2**31 - 1) // max(1, block_table.shape[1]))
    if rows > chunk_rows:
        if not chunk_rows or context_lens.shape != (rows,) or indices.shape != (rows,):
            raise ValueError("expected an addressable table and context_lens and indices of shape [T]")
        chunks = []
        for start in range(0, rows, chunk_rows):
            part = slice(start, start + chunk_rows)
            chunk = quant_sparse_lightning_indexer_metadata(
                context_lens[part],
                block_table[part],
                indices[part],
                page_kv,
                sparse_kv_block_indices[part],
                qk_dtype,
                sparse_block_kv,
                compact_lens=compact_lens[part],
            )
            chunks.append((part, chunk))
        # A distinct view holds the aggregate state. Retaining all child
        # metadata keeps their plans and independently allocated snapshots alive.
        metadata = chunks[0][1].view(-1)
        metadata._qsli_chunks = chunks
        metadata._qsli_config = cfg
        metadata._qsli_compact_lens = compact_lens
        metadata._paged_sparse_mqa_state = (cfg, True)
        return metadata

    block_table = block_table.contiguous()
    plan = planner.build_reference_sparse_metadata(
        context_lens,
        block_table,
        indices,
        sparse_kv_block_indices,
        page_kv=page_kv,
        sparse_block_kv=sparse_block_kv,
        is_fp4=True,
        num_ai_cores=cores,
    )
    snapshot = ring.allocate_reference_sparse_kv(
        plan.physical_starts, plan.aiv_ranges, plan.split_kv, block=sparse_block_kv
    )
    return _metadata(cfg, sparse_kv_block_indices, compact_lens, plan, snapshot)


def _metadata(cfg, sparse_kv_block_indices, compact_lens, plan, snapshot):
    # Expose snapshot storage as opaque bytes without copying the packed KV.
    metadata = snapshot.words.view(torch.uint8)
    metadata._qsli_config = cfg
    metadata._qsli_candidates = sparse_kv_block_indices
    metadata._qsli_compact_lens = compact_lens
    metadata._qsli_plan = plan
    metadata._qsli_snapshot = snapshot
    metadata._paged_sparse_mqa_state = (cfg, True)
    return metadata


def quant_sparse_lightning_indexer(
    q,
    kv_cache,
    weights,
    metadata,
    *,
    topk=512,
    return_value=False,
    return_logits=False,
):
    """Fused QSLI main operator: sparse MXFP4 logits + TopK + candidate restore.

    ``q`` is the pair ``(q_data int8 [rows,1,H,64], q_sf int16 [rows,1,H,2])``
    with ``H in {4,8,...,32}`` (packed FP4, head_dim 128).  ``kv_cache`` is uint8
    ``[P, page_kv, 1, 68]`` in page-major layout ``[DATA 64B*page_kv | SF 4B*page_kv]``
    per page; the **0-th dimension may be non-contiguous** (padded, 4-byte aligned
    page stride), addressed in place.

    ``metadata`` must come from :func:`quant_sparse_lightning_indexer_metadata`;
    the first call per metadata is FIRST (gathers the candidate KV into the
    snapshot), later calls are REUSE.

    Returns ``indices int32 [rows, topk]`` (logical token indices, ``-1`` for
    invalid positions, valid entries ascending) by default; ``return_value=True``
    returns ``(indices, values bf16 [rows, topk])``; ``return_logits=True`` appends
    the candidate-order logits ``bf16 [rows, C*block]`` as the last element.
    """

    _require_jit()
    state = getattr(metadata, "_paged_sparse_mqa_state", None)
    if state is None:
        raise TypeError("metadata must come from quant_sparse_lightning_indexer_metadata")
    cfg, is_first = state

    if type(topk) is not int or not 1 <= topk <= 4096:
        raise ValueError("topk must be an integer in [1, 4096]")
    if type(return_value) is not bool or type(return_logits) is not bool:
        raise ValueError("return_value and return_logits must be bool")

    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("q must be a tuple (q_data, q_sf)")
    q_data, q_sf = q
    if (
        topk == 512
        and not return_value
        and not return_logits
        and model_profile is not None
        and type(q_data) is torch.Tensor
        and type(q_sf) is torch.Tensor
        and type(kv_cache) is torch.Tensor
        and type(weights) is torch.Tensor
        and torch.npu.current_device() == metadata.device.index
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
    ):
        result = run_model(state, q, kv_cache, weights, metadata)
        if result is not None:
            return result
    if q_data.ndim != 4 or q_data.shape[1] != 1:
        raise ValueError("q_data must be [num_q_tokens, 1, num_heads, qk_data_bytes]")
    rows, _, heads, qk_bytes = q_data.shape

    kv_shape = kv_cache.shape
    if len(kv_shape) != 4 or kv_cache.dtype != torch.uint8:
        raise ValueError("kv_cache must be uint8 [P, page_kv, 1, token_bytes]")
    if rows != cfg.rows or q_data.dtype != cfg.qk_dtype or kv_shape[1] != cfg.page_kv:
        raise RuntimeError("metadata does not match the current paged sparse MQA configuration")
    if heads not in _HEADS_TIERS:
        raise NotImplementedError("flashinfer QSLI backend supports num_heads in {4,8,...,32}")
    if qk_bytes != 64:
        raise ValueError("q_data must be [num_q_tokens, 1, num_heads, 64] for packed FP4")
    if q_sf is None or q_sf.dtype != torch.int16 or q_sf.ndim == 0 or q_sf.size(-1) != 2:
        raise ValueError("q_sf must be int16 with last dimension 2")
    if q_sf.numel() != rows * heads * 2:
        raise ValueError("q_sf must contain 2 int16 values per (token, head)")

    page_kv = cfg.page_kv
    token_bytes = kv_shape[3]
    if kv_shape[2] != 1 or token_bytes != 68:
        raise ValueError("kv_cache must be [P, page_kv, 1, 68] for MXFP4 head_dim 128")
    if not 0 < kv_shape[0] <= (2**32 - 1) // page_kv:
        raise ValueError("physical page pool must fit uint32 token offsets")
    # Check the shared cache layout once, including on REUSE and chunked calls.
    if kv_cache.device != metadata.device or q_data.device != metadata.device:
        raise ValueError("q, kv_cache and metadata must reside on the same NPU")
    page_bytes = page_kv * token_bytes
    strides = kv_cache.stride()
    if (
        strides[3] != 1
        or strides[1] != token_bytes
        or strides[0] < page_bytes
        or strides[0] % 4 != 0
        or kv_cache.data_ptr() % 4 != 0
    ):
        raise ValueError(
            "kv_cache must satisfy stride(3)==1, stride(1)==68, stride(0)>=page_kv*68, "
            "stride(0)%4==0 and a 4-byte aligned data_ptr (dim-0 may be non-contiguous)"
        )

    # All row slices share the same raw KV. REUSE reads only the compact snapshot.
    raw_k = torch.as_strided(kv_cache, (kv_shape[0], page_bytes), (strides[0], 1)) if is_first else None
    chunks = getattr(metadata, "_qsli_chunks", None)
    if chunks is None:
        result = _decode_chunk(q_data, q_sf, raw_k, weights, metadata, topk, return_value, return_logits)
    else:
        if weights.shape != (rows, heads):
            raise ValueError("weights must have shape [T, H]")
        # Reshape once, including for a non-contiguous scale tensor. All slices
        # share the same validated page layout, output flags and TopK.
        scales = q_sf.reshape(rows, 1, heads, 2)
        parts = []
        for part, chunk in chunks:
            outputs = _decode_chunk(
                q_data[part],
                scales[part],
                raw_k,
                weights[part],
                chunk,
                topk,
                return_value,
                return_logits,
            )
            parts.append(outputs if isinstance(outputs, tuple) else (outputs,))
        joined = tuple(torch.cat(tensors, dim=0) for tensors in zip(*parts))
        result = joined[0] if len(joined) == 1 else joined

    # Commit only after every slice and output operation has been submitted.
    # A retry after a partial FIRST must repopulate every snapshot.
    if is_first:
        if chunks is not None:
            for _, chunk in chunks:
                chunk._paged_sparse_mqa_state = (chunk._qsli_config, False)
        metadata._paged_sparse_mqa_state = (cfg, False)
    return result


def run_model(state, query, kv, weights, meta):
    """Submit a checked model layout. A miss returns before either kernel runs."""
    cfg, first = state
    # Chunked metadata has its own plan per slice. Only a single-slice
    # snapshot can be submitted with one pair of compiled launchers.
    attrs = vars(meta)
    if not _model_config(cfg) or cfg is not attrs["_qsli_config"] or "_qsli_chunks" in attrs:
        return None
    snap = attrs["_qsli_snapshot"]
    if snap.block != cfg.block:
        return None
    desc = None if first else attrs.get("_qsli_reuse")
    if desc is not None and desc[0] is cfg and desc[1] == meta.device:
        _, _, score, top, records, physical = desc
    else:
        planner, ring, select = _backend()
        device = meta.device
        score = ring.model_launcher(device, cfg.rows, first)
        if not hasattr(score, "qsli_handle"):
            return None
        top = select._artifact(device, select._rows_extent(cfg.rows), 16384, 512, False, True, True)
        if not hasattr(top, "qsli_handle"):
            return None
        _, _, records, physical = planner._plan_sizes(cfg.rows, cfg.capacity, cfg.block, cfg.cores, True)
        # Bind the REUSE specialization when available, without triggering a
        # compile on FIRST. The descriptor owns no tensors or stream addresses.
        reuse = ring.model_launcher(device, cfg.rows, False) if first else score
        if hasattr(reuse, "qsli_handle"):
            meta._qsli_reuse = (cfg, device, reuse, top, records, physical)
    result = _native().decode(
        score.qsli_handle,
        top.qsli_handle,
        cfg.rows,
        cfg.cores,
        first,
        records,
        physical,
        query[0],
        query[1],
        kv,
        weights,
        attrs["_qsli_candidates"],
        attrs["_qsli_compact_lens"],
        attrs["_qsli_plan"].mapping,
        snap.physical_starts,
        snap.aiv_ranges,
        snap.split_kv,
        snap.words,
    )
    if result is not None and first:
        meta._paged_sparse_mqa_state = (cfg, False)
    return result


def _decode_chunk(q_data, q_sf, raw_k, weights, metadata, topk, return_value, return_logits):
    """Score one validated row slice and check its live snapshot before use."""
    cfg = metadata._qsli_config
    rows, _, heads, qk_bytes = q_data.shape
    block, capacity = cfg.block, cfg.capacity
    q_u8 = q_data.contiguous().view(torch.uint8).view(rows, heads, qk_bytes)
    qs_u8 = q_sf.contiguous().view(torch.uint8).view(rows, heads, 2, 2)
    weights = weights.contiguous()

    mapping = metadata._qsli_plan.mapping
    snapshot = metadata._qsli_snapshot
    cands = metadata._qsli_candidates
    lens = metadata._qsli_compact_lens
    device = q_data.device
    if (
        not isinstance(cands, torch.Tensor)
        or cands.shape != (rows, capacity)
        or cands.dtype != torch.int32
        or not cands.is_contiguous()
        or cands.device != device
        or not isinstance(lens, torch.Tensor)
        or lens.shape != (rows,)
        or lens.dtype != torch.int32
        or not lens.is_contiguous()
        or lens.device != device
        or mapping.shape != (rows, capacity)
        or getattr(snapshot, "block", None) != block
    ):
        raise RuntimeError("invalid QSLI metadata (candidates / compact_lens / plan)")

    # The planner covers the whole visible prefix consumed by TopK.
    # Only callers requesting the dense logits can observe unwritten tail slots.
    logits = _backend()[1].reference_sparse_logits(
        q_u8,
        qs_u8,
        weights,
        mapping,
        snapshot,
        raw_k=raw_k,
        raw_scale=None,
        full_coverage=not return_logits,
    )
    idx, val = _select_and_restore(logits, lens, cands, block, topk, return_value)
    if return_value:
        return (idx, val, logits) if return_logits else (idx, val)
    return (idx, logits) if return_logits else idx


def _select_and_restore(logits, compact_lens, candidates, block, topk, return_value):
    """Select valid scores and map compact positions back to logical token indices."""
    # The runner checked the inputs, and the ring produces contiguous BF16 logits.
    fused = topk == 512 and block == 8 and candidates.shape[1] == 2048
    idx, val = _backend()[2]._launch_select(
        logits,
        compact_lens,
        topk=topk,
        return_value=return_value,
        sorted_index=True,
        candidate_blocks=candidates if fused else None,
    )
    if not fused:
        from ._restore_tla import restore_inplace

        restore_inplace(idx, candidates, block)
    return idx, val
