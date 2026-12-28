"""Public glm_v5 entry for hisparse_fused_quant_lightning_indexer_hit."""

__all__ = ["hisparse_fused_quant_lightning_indexer_hit"]


def hisparse_fused_quant_lightning_indexer_hit(
    index_weights,
    query_dequant_scale,
    query,
    index_key_dequant_scale,
    index_key_cache,
    index_block_table,
    query_ends,
    seq_lens,
    num_valid_rows,
    cache_slot,
    empty_slots,
    slot_meta,
    score_keys,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    miss_src_ids,
    miss_dst_slots,
    miss_counts,
    max_query_rows=14,
):
    """Score quantized index keys, classify causal TopK and build one shared copy plan per request.

    Caller-owned buffers score_keys, topk_src_ids, topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts are mutated.
    See docs/operators/models/glm_v5/hisparse_fused_quant_lightning_indexer_hit.md for shapes and lifetimes.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.hisparse_fused_quant_lightning_indexer_hit(
        index_weights,
        query_dequant_scale,
        query,
        index_key_dequant_scale,
        index_key_cache,
        index_block_table,
        query_ends,
        seq_lens,
        num_valid_rows,
        cache_slot,
        empty_slots,
        slot_meta,
        score_keys,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        miss_src_ids,
        miss_dst_slots,
        miss_counts,
        max_query_rows,
    )
