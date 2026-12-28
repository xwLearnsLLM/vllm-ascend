"""Public entry of the HiSparse fused scatter-copy-quant sparse flash attention operator."""

__all__ = ["hisparse_fused_scatter_copy_quant_sparse_flash_attention"]


def hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    query,
    hbm_kv_bytes,
    dram_kv_bytes,
    source_block_table,
    resident_block_table,
    hot_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    is_first_fill,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    copy_src_ids,
    copy_dst_slots,
    copy_counts,
    *,
    scale_value,
    resident_block_null_value,
    query_rope=None,
):
    """Copy the planned quantized KV rows into the HBM cache and run sparse MLA attention.

    Args:
        query: ``[T, H, 576]`` bfloat16 or float16, or ``[T, H, 512]`` with query_rope. ``H`` is a power of two in 1..128 and
            ``0 < T <= 16 * B``; the packed format ends in 64 RoPE lanes.
        hbm_kv_bytes: ``[HBM blocks, P, 1, 656]`` int8, rewritten in place. Packed HBM KV cache:
            512 FP8 (A5) or int8 (A3) latent bytes, 64 bf16 RoPE values (128 bytes) and 4 float32
            scales per row;
            ``P`` is a power of two in 1..4096 and the page pitch (``stride(0)``) is at least ``P * 656``.
        dram_kv_bytes: ``[DRAM blocks, P, 1, 656]`` int8. The offloaded KV pages, same block size.
        source_block_table: ``[B, W]`` int32 with dense columns. Logical DRAM page to physical block.
        resident_block_table: ``[B, W]`` int32 with dense columns. Resident HBM page to physical
            block; ``resident_block_null_value`` marks a page that is not resident.
        hot_block_table: ``[B, W]`` int32 with dense columns. HBM cache slot page to physical block.
        actual_seq_lengths_query: ``[B]`` int32. Prefix sums of the query counts of the requests.
        actual_seq_lengths_key: ``[B]`` int32. KV length of every request.
        is_first_fill: ``[B]`` int32. ``1`` runs the request's whole copy plan before attention.
            Demand Fill passes zeros; none of its three operators outputs this flag.
        topk_src_ids: ``[T, 1, 2048]`` int32. Logical source token ids selected by every query.
        topk_dst_slots: ``[T, 1, 2048]`` int32. HBM cache slot of every selected token (``-1``: none).
        topk_miss_counts: ``[T]`` int32. Number of leading TopK entries that miss the cache.
        copy_src_ids: ``[B, 1, 32768]`` int32. Source token ids of the copy plan.
        copy_dst_slots: ``[B, 1, 32768]`` int32. Destination cache slots of the copy plan.
        copy_counts: ``[B]`` int32. Length of the copy plan of every request.
        scale_value: finite float32 attention scale.
        resident_block_null_value: int32 marker of a non-resident page.
        query_rope: Optional [T, H, 64] with query dtype and device. Compatible Ascend950
            BF16 views are read directly. Other layouts and Ascend910C pack once.

    Returns:
        ``[T, H, 512]`` tensor of the query dtype: the sparse MLA attention output.

    Raises:
        ValueError: A tensor has an unsupported device, dtype, shape or layout.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    return torch.ops.flashinfer.hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        query,
        hbm_kv_bytes,
        dram_kv_bytes,
        source_block_table,
        resident_block_table,
        hot_block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        is_first_fill,
        topk_src_ids,
        topk_dst_slots,
        topk_miss_counts,
        copy_src_ids,
        copy_dst_slots,
        copy_counts,
        scale_value=scale_value,
        resident_block_null_value=resident_block_null_value,
        query_rope=query_rope,
    )
