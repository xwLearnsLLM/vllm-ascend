"""QLI (Quant Lightning Indexer) new-contract DSL API.

    quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen) -> metadata
    quant_lightning_indexer(q, kv_cache, weights, metadata, *, topk=512, return_value=False) -> (indices, values, candidates, compact_lens)

This module is the implementation-side entry used by the runner; the public
facade is ``flashinfer.deepseek_v4_1`` (``quant_lightning_indexer`` and
``quant_lightning_indexer_metadata``).  Host code validates shapes, dtypes,
device, contiguity and strides only; it never reads ``context_lens``,
``indices`` or ``block_table`` contents.  Device-side grouping packs every
request run into twelve-row blocks in chunks of at most 4096 rows.

The normative contract lives in
``docs/operators/models/deepseek_v4_1/quant_lightning_indexer.md`` and the
package README; the docstrings below are summaries.
"""

from __future__ import annotations

from . import layout
from .validation import validate_operator_args


__all__ = ["quant_lightning_indexer_metadata", "quant_lightning_indexer"]


def quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen):
    """Build QLI metadata (device schedule + cached input references).

    Repeated calls with the same tensor objects, parameters, current NPU
    device and current stream take a warm prebaked-launch path after
    rechecking each tensor's ``data_ptr``, shape, stride, dtype, device and
    contiguity; the pack/schedule kernel is always re-issued so in-place
    ``context_lens`` updates are observed.  Data-pointer, shape, dtype, device,
    stride, current-device or stream changes discard the entry and rebuild.
    The returned metadata reuses internal buffers: do not retain it while
    rebuilding metadata for the same input objects, and do not share one
    metadata object across concurrent streams.  This builder serializes its own
    cache accesses; that does not make concurrent reuse of one metadata object
    safe.
    """
    from .metadata import build_metadata

    return build_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)


def quant_lightning_indexer(q, kv_cache, weights, metadata, *, topk=512, return_value=False):
    """Run QLI and return ``(indices, values, candidates, compact_lens)``.

    ``values`` is ``None`` when ``return_value=False``.  The contract requires
    ``metadata`` to be produced by ``quant_lightning_indexer_metadata`` for the
    same device and configuration; ``q`` is ``(q_data, q_sf)``.  All host
    checks live in :mod:`.validation` (``TypeError`` for wrong Python types,
    ``ValueError`` for invalid values/shapes/strides, ``NotImplementedError``
    for recognized but unsupported configurations).
    """
    return run_operator(q, kv_cache, weights, metadata, topk=topk, return_value=return_value)


_SINGLE_CHUNK = "single"


def run_operator(q, kv_cache, weights, metadata, *, topk=512, return_value=False):
    """Validate inputs and launch scoring/selection; returns the 4-tuple output."""
    import torch

    q_data, q_sf, view = validate_operator_args(q, kv_cache, weights, metadata, topk=topk, return_value=return_value)
    from .kernels import load_stages

    select_logits, launch_fused_internal = load_stages()
    page_kv = view.page_kv
    block_table = view.block_table
    visible = view.visible
    block_counts = view.block_counts
    chunks = view.chunks
    if len(chunks) != 1:
        # Process every score chunk into one contiguous output, then run each
        # selection stage once for all rows instead of once per chunk.
        rows = view.rows
        logits = weights.new_empty((rows, view.kvlen))
        block_scores = weights.new_empty((rows, view.kvlen // layout.CANDIDATE_BLOCK_SIZE))
        indices_out = torch.empty((rows, topk), device=q_data.device, dtype=torch.int32)
        candidates_out = torch.empty((rows, layout.CANDIDATE_CAPACITY), device=q_data.device, dtype=torch.int32)
        values_out = torch.empty((rows, topk), device=q_data.device, dtype=torch.bfloat16) if return_value else None
        for start, end, packed_vis, row_map, bounds in chunks:
            launch_fused_internal(
                q_data[start:end],
                kv_cache,
                weights[start:end],
                q_sf[start:end],
                block_table[start:end],
                packed_vis,
                bounds,
                logits[start:end],
                row_map,
                block_scores[start:end],
                bounds.shape[0] - 1,
                page_kv,
            )
        select_logits(
            block_scores,
            block_counts,
            topk=layout.CANDIDATE_CAPACITY,
            return_value=False,
            out_indices=candidates_out,
        )
        select_logits(
            logits,
            visible,
            topk=topk,
            return_value=return_value,
            out_indices=indices_out,
            out_values=values_out,
        )
        return indices_out, values_out, candidates_out, view.compact_lens

    start, end, packed_vis, row_map, bounds = chunks[0]
    logits = weights.new_empty((end - start, view.kvlen))
    block_scores = weights.new_empty((end - start, view.kvlen // layout.CANDIDATE_BLOCK_SIZE))
    launch_fused_internal(
        q_data,
        kv_cache,
        weights,
        q_sf,
        block_table,
        packed_vis,
        bounds,
        logits,
        row_map,
        block_scores,
        bounds.shape[0] - 1,
        page_kv,
    )
    candidates, _ = select_logits(
        block_scores,
        block_counts,
        topk=layout.CANDIDATE_CAPACITY,
        return_value=False,
    )
    indices_out, values_out = select_logits(logits, visible, topk=topk, return_value=return_value)
    return indices_out, values_out, candidates, view.compact_lens
