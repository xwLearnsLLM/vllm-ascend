"""Right-aligned GLM CSA oracle: one ORI tile, then CMP in original index order."""

from bisect import bisect_right
from itertools import accumulate

import torch

from .._online_reference import TILE, attention_row, decode_records, gather, pack_pages

__all__ = ["decode_int8_records", "decode_records", "pack_int8_pages", "pack_pages", "run"]


def pack_int8_pages(nope, rope, scales):
    """Pack per-token signed INT8 NoPE, BF16 RoPE and four native FP32 scales."""
    pages = nope.shape[0]
    fields = ((nope, 512, torch.int8), (rope, 64, torch.bfloat16), (scales, 4, torch.float32))
    if any(t.shape != (pages, TILE, width) or t.dtype != dtype for t, width, dtype in fields):
        raise ValueError("Expected INT8 [P,128,512], BF16 [P,128,64] and FP32 [P,128,4]")
    raw = torch.cat([t.contiguous().view(torch.uint8) for t, _, _ in fields], dim=-1).unsqueeze(2)
    return raw.view(torch.int8)


def _decode_int8(records, fp64):
    dtype = torch.float64 if fp64 else torch.float32
    raw = records.contiguous().view(torch.uint8)
    data = raw[..., :512].contiguous().view(torch.int8).float().reshape(-1, 4, 128)
    scale = raw[..., 640:].contiguous().view(torch.float32).reshape(-1, 4, 1)
    rope = raw[..., 512:640].contiguous().view(torch.bfloat16).to(dtype).reshape(-1, 64)
    nope = (data * scale).flatten(1).bfloat16().to(dtype)
    return torch.cat((nope, rope), dim=1)


def decode_int8_records(pool, fp64=False):
    if pool.ndim != 4 or pool.shape[1:] != (128, 1, 656) or pool.dtype != torch.int8 or not pool.is_contiguous():
        raise ValueError("Expected contiguous INT8 KV pages [P,128,1,656]")
    return _decode_int8(pool[:, :, 0], fp64)


def _gather_int8(pool, table, ids, visible, fp64):
    """Compact valid entries matching arch22 BuildPlan (skip negative / OOB / bad page)."""
    ids = ids.reshape(-1).long()
    valid = (ids >= 0) & (ids < min(visible, len(table) * TILE))
    pages = table[ids.masked_fill(~valid, 0) // TILE].long()
    valid &= (pages >= 0) & (pages < len(pool))
    kept_pages = pages[valid]
    kept_offs = ids[valid] % TILE
    dtype = torch.float64 if fp64 else torch.float32
    if len(kept_pages) == 0:
        return torch.zeros((0, 576), dtype=dtype), torch.zeros((0,), dtype=torch.bool)
    keys = _decode_int8(pool[:, :, 0][kept_pages, kept_offs], fp64)
    return keys, torch.ones((len(kept_pages),), dtype=torch.bool)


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
        raise ValueError("Expected CSA (quant_mode=2, cmp_ratio=1)")
    if (cu_seqlens_q is None) == (seqused_q is None):
        raise ValueError("Specify one query length representation")
    is_int8 = ori_kv.dtype == torch.int8
    offsets = cu_seqlens_q.tolist() if cu_seqlens_q is not None else list(accumulate(seqused_q.tolist(), initial=0))
    picks = list(range(len(q))) if rows is None else list(rows)
    heads = q.shape[1]
    dtype = torch.float64 if fp64 else torch.float32
    y = torch.zeros((len(picks), heads, 512), dtype=dtype if fp64 or dense_fp32 else q.dtype)
    lse = torch.zeros((1, len(picks), heads) if return_softmax_lse else (0,), dtype=dtype)
    ids = cmp_sparse_indices.reshape(len(q), 2048)
    scale = 576**-0.5 if softmax_scale is None else float(softmax_scale)
    empty_lse = -float("inf") if is_int8 else 0.0
    total_active = offsets[-1] if offsets else 0
    for dst, t in enumerate(picks):
        if is_int8 and t >= total_active:
            if return_softmax_lse:
                lse[0, dst].fill_(empty_lse)
            continue
        b = bisect_right(offsets, t) - 1
        ori_len, cmp_len = int(seqused_ori_kv[b]), int(seqused_cmp_kv[b])
        end = ori_len - (offsets[b + 1] - t) + 1
        limit = cmp_len if cmp_mask_mode == 0 else cmp_len - (offsets[b + 1] - t) + 1
        if is_int8:
            ori = _gather_int8(ori_kv, ori_block_table[b], torch.arange(end - 128, end), end, fp64)
            count = min(2048, int(cmp_topk_length.reshape(-1)[t]) if cmp_topk_length is not None else 2048)
            tokens = ids[t, : max(0, count)]
            history = _gather_int8(cmp_kv, cmp_block_table[b], tokens, limit, fp64)
            use_dense = fp64 or dense_fp32
            y[dst], stats = attention_row(
                q[t],
                (ori, history),
                scale,
                fp64=fp64,
                dense_fp32=(not fp64) if not use_dense else dense_fp32,
                empty_lse=empty_lse,
            )
            if not (fp64 or dense_fp32):
                y[dst] = y[dst].bfloat16()
        else:
            ori = gather(ori_kv, ori_block_table[b], torch.arange(end - 128, end), end, fp64)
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
