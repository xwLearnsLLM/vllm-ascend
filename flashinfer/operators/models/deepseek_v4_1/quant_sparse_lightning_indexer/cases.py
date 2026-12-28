# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Deterministic MXFP4 samples and independent CPU scores for paged QSLI."""

import torch


# Start with the fused Decode geometry, then cover the minimum candidate
# bank, an unaligned K, the selection tiers and K larger than the score width.
CASE_PARAMETERS = (
    dict(heads=32, page=128, block=8, capacity=2048, topk=512),
    dict(heads=12, page=64, block=16, capacity=4, topk=1),
    dict(heads=4, page=64, block=8, capacity=128, topk=513),
    dict(heads=20, page=128, block=16, capacity=128, topk=1024),
    dict(heads=8, page=64, block=16, capacity=128, topk=2048),
    dict(heads=32, page=128, block=8, capacity=256, topk=4096),
)
# Compare indices, BF16 values and candidate-order logits exactly.
TOLERANCES = ((0, 0), (0, 0), (0, 0))


def _decode(bits, scales):
    """Unpack low/high E2M1 nibbles and apply one biased E8M0 scale per 32 channels."""
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    packed = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    return levels[packed.long()] * (2.0 ** (scales.int() - 127)).repeat_interleave(32, -1)


def golden(q, sq, k, sk, weights, table, candidates, block, topk):
    """Gather logical candidates via the page table and round each head addition to BF16."""
    query = _decode(q, sq)
    keys = _decode(k, sk)
    tokens = (candidates[:, :, None] * block + torch.arange(block)).flatten(1)
    page = k.shape[1]
    keys = keys[table.gather(1, tokens // page).long(), tokens % page]
    # Match the Cube-to-Vector BF16 handoff before the per-head reduction.
    dots = (query @ keys.transpose(1, 2)).relu().bfloat16().float()
    scores = torch.zeros_like(dots[:, 0], dtype=torch.bfloat16)
    for head in range(weights.shape[1]):
        scores = (scores.float() + dots[:, head] * weights[:, head, None].float()).bfloat16()
    # The long sample has no cutoff ties. The short samples are scanned in token order.
    chosen = scores.argsort(dim=1, descending=True, stable=True)[:, :topk].sort(dim=1).values
    pad = (0, topk - chosen.size(1))
    indices = torch.nn.functional.pad(tokens.gather(1, chosen).int(), pad, value=-1)
    values = torch.nn.functional.pad(scores.gather(1, chosen), pad, value=float("-inf"))
    return indices, values, scores


def decode_inputs(torch_module, *, heads, page, block, capacity, topk, spacing=2):
    """Return packed inputs, planner arguments and a CPU reference before planning."""
    generator = torch_module.Generator().manual_seed(811)
    rows = 6
    width = capacity * block
    pages = spacing * width // page
    table = torch.randperm(pages, generator=generator, dtype=torch.int32).repeat(rows, 1)
    # Spread candidates over the full page table, including the last logical block.
    candidates = torch.arange(spacing - 1, spacing * capacity, spacing, dtype=torch.int32).repeat(rows, 1)
    q = torch.randint(256, (rows, heads, 64), dtype=torch.uint8, generator=generator)
    sq = torch.randint(125, 129, (rows, heads, 4), dtype=torch.uint8, generator=generator)
    k = torch.randint(256, (pages, page, 64), dtype=torch.uint8, generator=generator)
    sk = torch.randint(125, 129, (pages, page, 4), dtype=torch.uint8, generator=generator)
    weights = (torch.randint(-3, 4, (rows, heads), generator=generator).float() / 4).bfloat16()
    if width == 16384:
        # Make exactly K tokens strictly positive, across the shuffled scan pages.
        q.zero_()
        q[:, 0, 0] = 2
        weights.fill_(1)
        k.zero_()
        winners = candidates[0, :: capacity // topk].long() * block
        k[table[0, winners // page].long(), winners % page, 0] = 2
    expected = golden(q, sq, k, sk, weights, table, candidates, block, topk)
    query = (q.view(torch.int8).unsqueeze(1).npu(), sq.view(torch.int16).unsqueeze(1).npu())
    # Each page holds all packed keys followed by the scale bytes for that page.
    cache = torch.cat([k.flatten(1), sk.flatten(1)], dim=1).view(pages, page, 1, 68).npu()
    lengths = torch.full((rows,), spacing * width, dtype=torch.int32, device=cache.device)
    planner_args = (lengths, table.npu(), torch.zeros_like(lengths), page, candidates.npu(), torch.int8, block)
    return (query, cache, weights.npu()), planner_args, expected


def sample(torch_module, torch_npu, *, heads, page, block, capacity, topk):
    """Build NPU operands, output flags and an independent CPU reference for one case."""
    from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer_metadata

    inputs, planner_args, expected = decode_inputs(
        torch_module, heads=heads, page=page, block=block, capacity=capacity, topk=topk
    )
    metadata = quant_sparse_lightning_indexer_metadata(*planner_args)
    args = (*inputs, metadata)
    options = dict(topk=topk, return_value=True, return_logits=True)
    return args, options, expected
