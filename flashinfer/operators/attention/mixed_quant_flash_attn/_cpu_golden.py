# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

"""Packed FP4 KV inputs and a tiled CPU reference for BF16 P and split-KV reduction."""

import math
from collections import defaultdict
from itertools import accumulate

import torch

from flashinfer.operators.attention.mixed_quant_flash_attn_metadata._cpu_golden import (
    RECORD_WORDS,
    section_offsets,
)
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import KernelSplitMode
from flashinfer.operators.attention.quant_flash_attn._cpu_golden import unpack_fp4


def generate_data(p):
    rng = torch.Generator(device="cpu").manual_seed(p["seed"])
    kv_heads, dim, page = p["kv_heads"], p["dim"], p["page"]
    counts = [(length + page - 1) // page for length in p["kv_lengths"]]
    needed = sum(counts)
    pages = needed + 3
    table = torch.full((len(counts), max(1, max(counts))), -1, dtype=torch.int32)
    page_order = torch.randperm(pages, generator=rng, dtype=torch.int32)
    for batch, (offset, count) in enumerate(zip(accumulate(counts, initial=0), counts)):
        table[batch, :count] = page_order[offset : offset + count]

    prefix = (pages, kv_heads, page)
    q = (torch.randn((sum(p["q_lengths"]), p["heads"], dim), generator=rng) * 0.4).to(torch.bfloat16)
    k = torch.randint(0, 256, (*prefix, dim // 2), dtype=torch.uint8, generator=rng)
    v = torch.randint(0, 256, k.shape, dtype=torch.uint8, generator=rng)
    shape = (*prefix, dim // 32)
    ks = (torch.rand(shape, generator=rng) * 0.15 + 0.015).to(torch.bfloat16)
    vs = (torch.rand(shape, generator=rng) * 0.25 + 0.02).to(torch.bfloat16)
    if p["scale_dtype"] == "e8m0":
        ks, vs = (scale.float().log2().round().add(127).to(torch.uint8) for scale in (ks, vs))
    return dict(q=q, k=k, v=v, k_scale=ks, v_scale=vs, block_table=table)


def convert_cache(tensor, layout, *, scale):
    """Convert canonical [P,H,S,width] CPU storage to the device layout."""
    if layout == "PA_BBND":
        return tensor.transpose(1, 2).contiguous()
    if layout == "PA_NZ":
        if scale:
            return tensor.transpose(2, 3).contiguous()
        return tensor.unflatten(-1, (tensor.shape[-1] // 8, 8)).transpose(2, 3).contiguous()
    return tensor


def _decode_cache(payload, scale, pages, length):
    scale = scale[pages]
    if scale.dtype == torch.uint8:
        exponent = scale.to(torch.int32)
        scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent - 127)
        scale.masked_fill_(exponent == 255, math.nan)
    else:
        scale = scale.float()
    values = unpack_fp4(payload[pages]) * scale.repeat_interleave(32, dim=-1)
    return values.to(torch.bfloat16).transpose(0, 1).flatten(1, 2)[:, :length]


def _tile_tasks(metadata, p):
    words = metadata[0].tolist()
    offsets = tuple(section_offsets(words))
    q_lengths = p["q_lengths"] if p["used_q"] is None else p["used_q"]
    heads, kv_heads = p["heads"], p["kv_heads"]
    batch_count = len(q_lengths)
    m_tile, n_tile, aic, aiv, grouped = words[2:7]
    if grouped != int(p["bn_split_mode"] == KernelSplitMode.BN2_S1G_S2):
        raise ValueError("metadata head grouping does not match the inputs")
    if (m_tile, n_tile) != (16 if p["max_q"] == 1 else 32, 512 if p["dim"] == 128 else 256):
        raise ValueError("metadata tile sizes do not match the inputs")
    group = heads // kv_heads if grouped else 1
    task_heads = heads // group
    batch_heads = batch_count * task_heads
    limits = {}
    for batch, (q_len, kv_len) in enumerate(zip(q_lengths, p["kv_lengths"])):
        for m, row in enumerate(range(0, q_len * group, m_tile)):
            last_q = (min(row + m_tile, q_len * group) - 1) // group + 1
            end = max(0, last_q + kv_len - q_len) if p["mask_mode"] == 3 else kv_len
            limits[batch, m] = end

    segments, fd_splits = defaultdict(list), defaultdict(set)
    for fa_base, fd_base in offsets:
        for record in range(fa_base, fa_base + aic * RECORD_WORDS, RECORD_WORDS):
            bn0, m0, s0, bn1, m1, s1, _ = words[record : record + 7]
            for bn in range(bn0, min(bn1 + 1, batch_heads)):
                batch = bn // task_heads
                tiles = (q_lengths[batch] * group + m_tile - 1) // m_tile
                first = m0 if bn == bn0 else 0
                last = min(tiles, m1 + bool(s1)) if bn == bn1 else tiles
                for m in range(first, last):
                    begin = s0 * n_tile if (bn, m) == (bn0, m0) else 0
                    end = limits[batch, m]
                    if (bn, m) == (bn1, m1) and s1:
                        end = min(end, s1 * n_tile)
                    if begin < end:
                        segments[bn, m].append((begin, end))
        for record in range(fd_base, fd_base + aiv * RECORD_WORDS, RECORD_WORDS):
            bn, m, _, splits, _, rows = words[record : record + 6]
            if rows:
                fd_splits[bn, m].add(splits)

    if bool(fd_splits) != bool(words[1]):
        raise ValueError("FD flag disagrees with the section table")
    for (batch, m), end in limits.items():
        if not end:
            continue
        row_start = m * m_tile
        row_stop = min(row_start + m_tile, q_lengths[batch] * group)
        for head in range(task_heads):
            key = (batch * task_heads + head, m)
            parts = segments[key]
            cursor = 0
            for begin, stop in parts:
                if begin != cursor:
                    raise ValueError(f"discontinuous KV ranges for {key}")
                cursor = stop
            expected_splits = {len(parts)} if len(parts) > 1 else set()
            if cursor != end or fd_splits.get(key, set()) != expected_splits:
                raise ValueError(f"incomplete FA/FD coverage for {key}")
            for local_head in range(group):
                start = (row_start + group - 1 - local_head) // group
                stop = (row_stop + group - 1 - local_head) // group
                if start < stop:
                    yield batch, head * group + local_head, start, stop, parts


def _rescale(old_max, new_max):
    return (old_max - torch.where(torch.isfinite(new_max), new_max, 0.0)).exp()


def _attention_tile(query, key, value, parts, limit, n_tile, scale):
    denominator = torch.zeros(query.shape[0], dtype=torch.float32)
    numerator = torch.zeros_like(query, dtype=torch.float32)
    maximum = torch.full_like(denominator, -math.inf)
    for begin, end in parts:
        part_num, part_sum = torch.zeros_like(numerator), torch.zeros_like(denominator)
        part_max = torch.full_like(maximum, -math.inf)
        for lo in range(begin, end, n_tile):
            hi = min(lo + n_tile, end)
            score = (query @ key[lo:hi].float().T) * scale
            score.masked_fill_(torch.arange(lo, hi)[None, :] >= limit[:, None], -math.inf)
            updated = torch.maximum(part_max, score.amax(dim=1))
            safe_max = torch.where(torch.isfinite(updated), updated, 0.0)
            p = (score - safe_max[:, None]).exp()
            update = _rescale(part_max, updated)
            part_sum = part_sum * update + p.sum(dim=1)
            part_num = part_num * update[:, None] + p.to(torch.bfloat16).float() @ value[lo:hi].float()
            part_max = updated
        merged = torch.maximum(maximum, part_max)
        old_scale, part_scale = _rescale(maximum, merged), _rescale(part_max, merged)
        denominator = denominator * old_scale + part_sum * part_scale
        numerator = numerator * old_scale[:, None] + part_num * part_scale[:, None]
        maximum = merged
    valid = denominator > 0
    divisor = torch.where(valid, denominator, 1.0)
    return numerator / divisor[:, None], torch.where(valid, maximum + divisor.log(), math.inf)


def golden(data, p, metadata):
    """Evaluate attention for the actual FA tiles and FD splits in the supplied schedule."""
    q = data["q"]
    out = torch.zeros_like(q)
    lse = torch.full((p["heads"], q.shape[0]), math.inf, dtype=torch.float32)
    q_lengths = p["q_lengths"] if p["used_q"] is None else p["used_q"]
    q_starts = tuple(accumulate(p["q_lengths"], initial=0))
    heads_per_kv = p["heads"] // p["kv_heads"]
    n_tile = int(metadata[0, 3])
    cached_batch = None
    for batch, head, start, stop, parts in _tile_tasks(metadata, p):
        length = p["kv_lengths"][batch]
        if cached_batch is None or cached_batch[0] != batch:
            pages = data["block_table"][batch, : (length + p["page"] - 1) // p["page"]].long()
            cached_batch = (
                batch,
                _decode_cache(data["k"], data["k_scale"], pages, length),
                _decode_cache(data["v"], data["v_scale"], pages, length),
            )
        _, keys, values = cached_batch
        kv_head = head // heads_per_kv
        q_range = slice(q_starts[batch] + start, q_starts[batch] + stop)
        limit = (
            torch.arange(start, stop) + length - q_lengths[batch] + 1
            if p["mask_mode"] == 3
            else torch.full((stop - start,), length)
        )
        out[q_range, head], lse[head, q_range] = _attention_tile(
            q[q_range, head].float(),
            keys[kv_head],
            values[kv_head],
            parts,
            limit,
            n_tile,
            p["softmax_scale"],
        )
    return out, lse if p["lse"] else torch.empty(0, dtype=torch.float32)
