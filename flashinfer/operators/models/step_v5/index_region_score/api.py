# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Public IRS interfaces returning Score, region indices and live counts."""


def index_region_score(
    query,
    weights,
    key_summary,
    *,
    actual_kv_lengths,
    block_table,
    cu_seq_lens,
    max_num_regions,
    head_scale=1.0,
    region_size=8,
    top_k=512,
    return_score=False,
):
    """Select causal history from paged Key summaries and append the current region.

    key_summary has shape [num_blocks, block_size, 1, head_dim], with
    block_size measured in regions. max_num_regions is the logical region
    capacity per request, independent of each request's visible history.
    Return (idx, counts), or (score, idx, counts) with return_score=True.
    """
    import torch

    if query.dtype not in (torch.float8_e4m3fn, torch.float16, torch.bfloat16):
        raise ValueError("query requires float8_e4m3fn, float16 or bfloat16")
    if type(max_num_regions) is not int:
        raise ValueError("max_num_regions must be an integer")
    if type(return_score) is not bool:
        raise ValueError("return_score must be bool")
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    result = torch.ops.flashinfer.step_v5_index_region_score(
        query,
        weights,
        key_summary,
        actual_kv_lengths=actual_kv_lengths,
        block_table=block_table,
        cu_seq_lens=cu_seq_lens,
        head_scale=head_scale,
        max_num_regions=max_num_regions,
        region_size=region_size,
        top_k=top_k,
        return_score=return_score,
    )
    return result if return_score else result[1:]
