"""Independent CPU reference for compact-plan refill followed by quant_mode=2 QSFA."""

import torch

from .config import LATENT, RECORD_BYTES
from .records import decode, fp8_table, live_mask

REFILL_CHUNK = 32768


def refill(hot_records, host_records, miss_src, miss_dst, miss_counts, *, owned=False):
    """Apply the live part of one compact plan to the Hot pool."""
    hot = hot_records if owned else hot_records.clone()
    topk = int(miss_dst.shape[1])
    flat = hot.reshape(-1, RECORD_BYTES)
    host_flat = host_records.reshape(-1, RECORD_BYTES)
    hot_rows = int(flat.shape[0])
    host_rows = int(host_flat.shape[0])

    src_all = miss_src.long()
    dst_all = miss_dst.long()
    write = live_mask(miss_counts, topk) & (src_all >= 0) & (dst_all >= 0) & (dst_all < hot_rows)
    if bool(write.any()):
        src_flat = src_all.reshape(-1)
        dst_flat = dst_all.reshape(-1)
        index = torch.arange(src_flat.numel(), device=flat.device)[write.reshape(-1)]
        for start in range(0, int(index.numel()), REFILL_CHUNK):
            picked = index[start : start + REFILL_CHUNK]
            src_idx = src_flat[picked]
            dst_idx = dst_flat[picked]
            in_range = src_idx < host_rows
            payload = torch.zeros((int(picked.numel()), RECORD_BYTES), dtype=flat.dtype, device=flat.device)
            if bool(in_range.any()):
                payload[in_range] = host_flat[src_idx[in_range]]
            flat[dst_idx] = payload
            del src_idx, dst_idx, payload
        del index, src_flat, dst_flat
    return hot


def run(
    q,
    host_records,
    hot_records,
    miss_src,
    miss_dst,
    miss_counts,
    softmax_scale,
    *,
    owned=False,
):
    """Return ``(attention_output, refilled_hot)`` for one compact plan."""
    hot = refill(hot_records, host_records, miss_src, miss_dst, miss_counts, owned=owned)
    rows = int(q.shape[0])
    table = fp8_table(hot.device)
    flat = hot.reshape(-1, RECORD_BYTES)
    scale = float(softmax_scale)
    src_all = miss_src.long()
    dst_all = miss_dst.long()
    hot_rows = int(flat.shape[0])

    out = torch.empty((rows, int(q.shape[1]), LATENT), dtype=torch.bfloat16, device=q.device)
    for row in range(rows):
        src_row = src_all[row]
        dst_row = dst_all[row]
        valid = (src_row >= 0) & (dst_row >= 0) & (dst_row < hot_rows)
        query = q[row].float()
        if not bool(valid.any()):
            out[row].zero_()
            continue
        safe_dst = dst_row.clamp(0, hot_rows - 1)
        latent, rope = decode(flat[safe_dst], table)
        scores = (query[:, :LATENT] @ latent.T + query[:, LATENT:] @ rope.T) * scale
        scores = scores.masked_fill(~valid[None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs16 = probs.to(torch.bfloat16).float()
        out[row] = (probs16 @ latent).to(torch.bfloat16)
    return out, hot
