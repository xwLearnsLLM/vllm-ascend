"""Right-aligned GLM CSA oracle: one ORI tile, then CMP in original index order."""

from bisect import bisect_right
from itertools import accumulate

import torch

from .._online_reference import attention_row, decode_records, gather, pack_pages

__all__ = ["decode_records", "pack_pages", "run"]


@torch.no_grad()
def run(
    q,
    quant_mode=2,
    *,
    ori_kv,
    ori_block_table,
    seqused_ori_kv,
    cmp_kv,
    cmp_block_table,
    seqused_cmp_kv,
    cmp_sparse_indices,
    cu_seqlens_q=None,
    seqused_q=None,
    cmp_topk_length=None,
    cmp_ratio=1,
    cmp_mask_mode=3,
    softmax_scale=None,
    return_softmax_lse=False,
    rows=None,
    fp64=False,
    dense_fp32=False,
):
    if quant_mode != 2 or cmp_ratio != 1 or cmp_mask_mode not in (0, 3):
        raise ValueError('Expected CSA (quant_mode=2, cmp_ratio=1)')
    if (cu_seqlens_q is None) == (seqused_q is None):
        raise ValueError('Specify one query length representation')
    offsets = cu_seqlens_q.tolist() if cu_seqlens_q is not None else list(accumulate(seqused_q.tolist(), initial=0))
    picks = list(range(len(q))) if rows is None else list(rows)
    dtype = torch.float64 if fp64 else torch.float32
    y = torch.zeros((len(picks), 64, 512), dtype=dtype if fp64 or dense_fp32 else q.dtype)
    lse = torch.zeros((1, len(picks), 64) if return_softmax_lse else (0,), dtype=dtype)
    ids = cmp_sparse_indices.reshape(len(q), 2048)
    scale = 576**-0.5 if softmax_scale is None else float(softmax_scale)
    for dst, t in enumerate(picks):
        b = bisect_right(offsets, t) - 1
        ori_len, cmp_len = int(seqused_ori_kv[b]), int(seqused_cmp_kv[b])
        end = ori_len - (offsets[b + 1] - t) + 1
        ori = gather(ori_kv, ori_block_table[b], torch.arange(end - 128, end), end, fp64)
        limit = cmp_len if cmp_mask_mode == 0 else cmp_len - (offsets[b + 1] - t) + 1
        count = min(2048, limit, int(cmp_topk_length.reshape(-1)[t]) if cmp_topk_length is not None else 2048)
        tokens = ids[t, : max(0, count)]
        stop = (tokens == -1).nonzero()
        if len(stop):
            tokens = tokens[: int(stop[0, 0])]
        history = gather(cmp_kv, cmp_block_table[b], tokens, limit, fp64)
        y[dst], stats = attention_row(q[t], (ori, history), scale, fp64=fp64, dense_fp32=dense_fp32)
        if return_softmax_lse:
            lse[0, dst] = stats
    return y, lse
