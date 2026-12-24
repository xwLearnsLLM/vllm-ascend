"""CPU-only GLM attention oracles. The device kernels are not imported here."""

import torch

from ._kv_layout import has_contiguous_pages

TILE = 128


def pack_pages(nope, rope, scales):
    """Pack per-token E4M3 NoPE, BF16 RoPE and four native FP32 factors."""
    pages = nope.shape[0]
    fields = ((nope, 512, torch.float8_e4m3fn), (rope, 64, torch.bfloat16), (scales, 4, torch.float32))
    if any(t.shape != (pages, TILE, width) or t.dtype != dtype for t, width, dtype in fields):
        raise ValueError("Expected E4M3 [P,128,512], BF16 [P,128,64] and FP32 [P,128,4]")
    return torch.cat([t.contiguous().view(torch.uint8) for t, _, _ in fields], dim=-1).unsqueeze(2)


def _decode(records, fp64):
    dtype = torch.float64 if fp64 else torch.float32
    # GLM defines K and V by the FP32 multiply followed by BF16 conversion.
    # The high reference promotes these same inputs BEFORE the attention, not the raw cache.
    data = records[..., :512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
    scale = records[..., 640:].contiguous().view(torch.float32).reshape(-1, 4, 1)
    rope = records[..., 512:640].contiguous().view(torch.bfloat16).to(dtype).reshape(-1, 64)
    nope = (data * scale).flatten(1).bfloat16().to(dtype)
    return torch.cat((nope, rope), dim=1)


def _bytes(pool):
    if (
        pool.ndim != 4
        or pool.shape[1:] != (128, 1, 656)
        or not has_contiguous_pages(pool)
        or pool.dtype not in (torch.uint8, torch.float8_e4m3fn)
    ):
        raise ValueError("Expected non-overlapping KV pages [P,128,1,656]")
    return pool.view(torch.uint8)[:, :, 0]


def decode_records(pool, fp64=False):
    return _decode(_bytes(pool), fp64)


def gather(pool, table, ids, visible, fp64):
    """Keep holes and duplicates in place: shifting a token across tiles can change BF16 rounding."""
    ids = ids.reshape(-1).long()
    valid = (ids >= 0) & (ids < min(visible, len(table) * TILE))
    pages = table[ids.masked_fill(~valid, 0) // TILE].long()
    valid &= (pages >= 0) & (pages < len(pool))
    width = ((len(ids) + TILE - 1) // TILE) * TILE
    keys = torch.zeros((width, 576), dtype=torch.float64 if fp64 else torch.float32)
    lanes = valid.nonzero().flatten()
    keys[lanes] = _decode(_bytes(pool)[pages[lanes], ids[lanes] % TILE], fp64)
    mask = torch.zeros(width, dtype=torch.bool)
    mask[lanes] = True
    return keys, mask


def attention_row(q, banks, scale, *, fp64, dense_fp32=False, sinks=None, empty_lse=0.0):
    """Online device model, dense FP32 model check or dense FP64 mathematical reference."""
    if fp64 and dense_fp32:
        raise ValueError("Select only one dense reference precision")
    dtype = torch.float64 if fp64 else torch.float32
    q = q.to(dtype)
    keys = torch.cat([bank[0] for bank in banks])
    valid = torch.cat([bank[1] for bank in banks])
    if not valid.any():
        stats = torch.full((len(q),), empty_lse, dtype=dtype) if sinks is None else sinks.to(dtype)
        return q.new_zeros((len(q), 512)), stats
    if fp64 or dense_fp32:
        # vLLM's GLM model checks use dense FP32 softmax on the decoded BF16 keys,
        # not the device's per-tile BF16 probability rounding.
        keys = keys[valid]
        scores = (q @ keys.T) * scale
        if sinks is not None:
            scores = torch.cat((scores, sinks.to(dtype)[:, None]), dim=1)
        return scores.softmax(1)[:, : len(keys)] @ keys[:, :512], scores.logsumexp(1)

    # The sink has a logit but no V. None contributes neither a max nor a unit of mass.
    peak = q.new_full((len(q), 1), torch.finfo(dtype).min) if sinks is None else sinks.float()[:, None]
    total = torch.zeros_like(peak) if sinks is None else torch.ones_like(peak)
    numer = q.new_zeros((len(q), 512))
    for tile, live in zip(keys.split(TILE), valid.split(TILE)):
        if not live.any():
            continue
        scores = ((q @ tile.T) * scale).masked_fill(~live, -torch.inf)
        new_peak = torch.maximum(peak, scores.amax(1, keepdim=True))
        decay = (peak - new_peak).exp()
        p = (scores - new_peak).exp()
        # The Vector unit sums unrounded weights; only the Cube PV operand narrows.
        total = total * decay + (p[:, :64] + p[:, 64:]).sum(1, keepdim=True)
        numer = numer * decay + p.bfloat16().float() @ tile[:, :512]
        peak = new_peak
    return (numer * total.reciprocal()).bfloat16(), (peak + total.log()).flatten()
