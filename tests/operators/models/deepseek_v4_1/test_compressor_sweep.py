# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Randomized accuracy sweep of deepseek_v4_1.compressor (catlass_dsl) on the NPU.

Random configurations over layout, dtype, H, D, cmp_ratio, coff, cache_mode, ape,
grad_enabled, batch count, segment lengths, seqused/start_pos presence, block
size, zero block-table entries, a strided state cache and a pre-filled cache are
checked against an independent model of the contract through the public entry.
The default runs a short sweep; set ``FLASHINFER_COMPRESSOR_SWEEP_CASES=300``
for the full matrix.
"""

import os
import random

import pytest
import torch

from flashinfer.operators.models.deepseek_v4_1.compressor.operator import (
    CMP_RATIOS,
    HIDDEN_ALIGNMENT,
    MAX_HIDDEN_SIZE,
    MIN_HIDDEN_SIZE,
)

OP = "deepseek_v4_1.compressor"
BACKEND = "catlass_dsl"
NEG_SCORE = -2.0e38
CASES = int(os.environ.get("FLASHINFER_COMPRESSOR_SWEEP_CASES", "24"))


def _reference(
    x, wkv, wgate, gamma, state0, table, cu, seqused, start_pos, *, cmp_ratio, coff, cache_mode, ape, grad, block_size
):
    """NaN marks output rows the contract leaves undefined."""
    dtype = x.dtype
    d = gamma.shape[0]
    width = coff * d
    rows = coff * cmp_ratio
    is_th = x.dim() == 2
    xf = x.float().reshape(-1, x.shape[-1])
    proj_kv, proj_gate = xf @ wkv.float().T, xf @ wgate.float().T
    tokens = xf.shape[0]
    batch = cu.shape[0] - 1 if is_th else x.shape[0]
    seq = None if is_th else x.shape[1]
    state = state0.clone()
    table_cols = table.shape[1] if table.dim() == 2 else 0

    def block_of(b, pos):
        if cache_mode == 2:
            return int(table[b])
        index = pos // block_size
        return int(table[b, index]) if index < table_cols else 0

    token_aligned = is_th and cmp_ratio == 2 and coff == 1 and cache_mode == 2 and not grad
    if is_th:
        compressed = min(tokens, tokens // cmp_ratio + batch)
        cmp_shape, aux_shape = (tokens if token_aligned else compressed, d), (compressed, rows, d)
    else:
        compressed = (seq + cmp_ratio - 1) // cmp_ratio
        cmp_shape, aux_shape = (batch, compressed, d), (batch, compressed, rows, d)
    fill = 0.0 if token_aligned else float("nan")
    cmp_kv = torch.full(cmp_shape, fill).to(dtype)
    softmax_score = torch.full(aux_shape, float("nan"))
    kv_out = torch.full(aux_shape, float("nan"))

    def gather(b, base, start, g, r):
        if coff == 1:
            pos, chunk, absent = g * cmp_ratio + r, 0, False
        else:
            j, chunk = r // 2, r % 2
            absent = chunk == 0 and g == 0
            pos = (g - 1 + chunk) * cmp_ratio + j
        if absent:
            return torch.full((d,), NEG_SCORE), torch.zeros(d)
        if pos < start:
            row = state[block_of(b, pos), pos % block_size]
            lo, hi = chunk * d, (chunk + 1) * d
            return row[width + lo : width + hi], row[lo:hi]
        token = base + (pos - start)
        lo, hi = chunk * d, (chunk + 1) * d
        score = proj_gate[token, lo:hi].clone()
        if ape is not None:
            score = score + ape[pos % cmp_ratio, lo:hi]
        return score, proj_kv[token, lo:hi]

    row_offset = 0
    for b in range(batch):
        if is_th:
            base, seq_len = int(cu[b]), int(cu[b + 1]) - int(cu[b])
        else:
            base, seq_len = b * seq, seq
        used = seq_len if seqused is None else int(seqused[b])
        start = 0 if start_pos is None else int(start_pos[b])
        groups = range(start // cmp_ratio, (start + used) // cmp_ratio)
        for g in groups:
            scores = torch.stack([gather(b, base, start, g, r)[0] for r in range(rows)])
            values = torch.stack([gather(b, base, start, g, r)[1] for r in range(rows)])
            exps = torch.exp(scores - scores.max(0).values)
            total = exps.sum(0)
            pooled = (values * exps).sum(0) / total
            if dtype == torch.bfloat16:
                pooled = pooled.bfloat16().float()
            normed = pooled * torch.rsqrt(pooled.square().mean() + 1.0e-6) * gamma.float()
            if is_th:
                row = base + (g + 1) * cmp_ratio - 1 - start if token_aligned else row_offset + (g - start // cmp_ratio)
            else:
                row = (b, g - start // cmp_ratio)
            cmp_kv[row] = normed.to(dtype)
            if grad:
                softmax_score[row] = exps / total
                kv_out[row] = values
        if is_th and not token_aligned:
            row_offset += len(groups)
        write_start = max(start, start + used - block_size) if cache_mode == 2 else start
        for pos in range(write_start, start + used):
            blk = block_of(b, pos)
            if cache_mode != 2 and blk == 0:
                continue
            token = base + (pos - start)
            gate = proj_gate[token].clone()
            if ape is not None:
                gate = gate + ape[pos % cmp_ratio]
            state[blk, pos % block_size, :width] = proj_kv[token]
            state[blk, pos % block_size, width:] = gate
    return cmp_kv, softmax_score, kv_out, state


def _random_case(rng, index):
    layout = rng.choice(["th", "bsh"])
    dtype = rng.choice(["bfloat16", "float16"])
    h = rng.randrange(MIN_HIDDEN_SIZE, MAX_HIDDEN_SIZE + 1, HIDDEN_ALIGNMENT)
    d = rng.choice([128, 512])
    cache_mode = rng.choice([1, 2])
    coff = 1 if cache_mode == 2 else rng.choice([1, 2])
    batch = rng.randint(1, 6)
    max_len = rng.choice([1, 3, 8, 17, 64, 200])
    lengths = [rng.randint(1, max_len) for _ in range(batch)]
    ratio = rng.choice([r for r in CMP_RATIOS if r <= 4 * max(max(lengths), 1)] or [2])
    return dict(
        layout=layout,
        dtype=dtype,
        h=h,
        d=d,
        coff=coff,
        cache_mode=cache_mode,
        batch=batch,
        lengths=lengths,
        cmp_ratio=ratio,
        seqused=None if rng.random() < 0.25 else [rng.randint(0, length) for length in lengths],
        start_pos=None if rng.random() < 0.25 else [rng.choice([0, rng.randint(0, 600)]) for _ in lengths],
        block_size=rng.choice([16, 32, 64, 128]),
        ape=rng.random() < 0.7,
        grad=rng.random() < 0.35,
        prefill=rng.random() < 0.7,
        zero_table=rng.random() < 0.3,
        strided=rng.random() < 0.2,
        seed=index,
    )


def _build(cfg):
    g = torch.Generator().manual_seed(1000 + cfg["seed"])
    dtype = getattr(torch, cfg["dtype"])
    h, d, ratio, coff = cfg["h"], cfg["d"], cfg["cmp_ratio"], cfg["coff"]
    width, bs = coff * d, cfg["block_size"]
    lengths = list(cfg["lengths"])
    batch = len(lengths)
    if cfg["layout"] == "th":
        x = (torch.randn((sum(lengths), h), generator=g) * 0.8).to(dtype)
        cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    else:
        s = max(lengths)
        x = (torch.randn((batch, s, h), generator=g) * 0.8).to(dtype)
        lengths = [s] * batch
        cu = None
        if cfg["seqused"] is not None:
            cfg["seqused"] = [min(u, s) for u in cfg["seqused"]]
    starts = cfg["start_pos"] or [0] * batch
    cols = 1 if cfg["cache_mode"] == 2 else (max(starts[i] + lengths[i] for i in range(batch)) + bs - 1) // bs + 1
    blocks = max(batch * cols + 2, batch + 2, 3)
    full = torch.zeros((blocks, bs + (32 if cfg["strided"] else 0), 2 * width))
    state = full[:, :bs, :]
    if cfg["prefill"]:
        state.normal_(generator=g)
    if cfg["cache_mode"] == 2:
        table = torch.randperm(blocks, generator=g)[:batch].to(torch.int32)
    else:
        table = torch.randperm(blocks - 1, generator=g)[: batch * cols].reshape(batch, cols).to(torch.int32) + 1
        if cfg["zero_table"]:
            table[:, -1] = 0
    ape = torch.rand((ratio, width), generator=g) - 0.5 if cfg["ape"] else None
    return dict(
        x=x,
        wkv=(torch.randn((width, h), generator=g) * 0.02).to(dtype),
        wgate=(torch.randn((width, h), generator=g) * 0.02).to(dtype),
        gamma=(torch.rand(d, generator=g) * 0.5 + 0.75).to(dtype),
        state=state,
        full=full,
        table=table,
        cu=cu,
        used=None if cfg["seqused"] is None else torch.tensor(cfg["seqused"], dtype=torch.int32),
        start=None if cfg["start_pos"] is None else torch.tensor(cfg["start_pos"], dtype=torch.int32),
        ape=ape,
        lengths=lengths,
    )


def _cases():
    rng = random.Random(20261219)
    return [_random_case(rng, index) for index in range(CASES)]


def _directed(index, **cfg):
    base = dict(
        seed=9000 + index,
        dtype="bfloat16",
        h=5120,
        d=512,
        coff=1,
        cache_mode=2,
        cmp_ratio=2,
        seqused=None,
        start_pos=None,
        block_size=128,
        ape=True,
        grad=False,
        prefill=True,
        zero_table=False,
        strided=False,
    )
    return dict(base, **cfg)


# Edges the random generator does not reach: block sizes that are not powers of
# two (including 1 and the 1024 maximum), rings that wrap with an odd prefix at
# cmp_ratio 4 and 128, a request without tokens, token-aligned output with a
# partial request and with a prefix, the largest hidden size in fp16 with grad,
# and coff 2 with a strided cache.
DIRECTED_CONFIGURATIONS = (
    _directed(0, layout="th", lengths=[70], start_pos=[50], block_size=3),
    _directed(1, layout="th", lengths=[40], start_pos=[13], block_size=7, cmp_ratio=4),
    _directed(2, layout="th", lengths=[9], start_pos=[1], block_size=1),
    _directed(3, layout="th", lengths=[100], start_pos=[29], block_size=31, cmp_ratio=8, grad=True, dtype="float16"),
    _directed(4, layout="th", lengths=[33, 17], start_pos=[5, 0], h=10240, dtype="float16", grad=True),
    _directed(5, layout="th", lengths=[9, 8, 7], seqused=[0, 8, 3], start_pos=[1, 0, 5]),
    _directed(6, layout="th", lengths=[8, 0, 8], seqused=[8, 0, 8], start_pos=[1, 0, 3]),
    _directed(
        7,
        layout="bsh",
        lengths=[65, 7, 65],
        block_size=48,
        cache_mode=1,
        start_pos=[100, 0, 50],
        seqused=[65, 7, 20],
        zero_table=True,
        cmp_ratio=4,
        coff=2,
    ),
    _directed(8, layout="th", lengths=[10, 9, 7], seqused=[10, 5, 7], start_pos=[0, 1, 3]),
    _directed(9, layout="th", lengths=[600], start_pos=[300], block_size=256, cmp_ratio=128),
    _directed(
        10,
        layout="bsh",
        lengths=[33, 33],
        block_size=5,
        cache_mode=1,
        start_pos=[7, 0],
        seqused=[33, 20],
        cmp_ratio=4,
        coff=2,
    ),
    _directed(11, layout="th", lengths=[100], start_pos=[900], block_size=1024),
    _directed(12, layout="th", lengths=[100], start_pos=[1000], block_size=1024),
    _directed(13, layout="th", lengths=[100], start_pos=[1001], block_size=1023, cmp_ratio=4),
    _directed(
        14,
        layout="th",
        lengths=[1, 2, 3, 5, 8, 13, 21, 34],
        start_pos=[i % 7 for i in range(8)],
        seqused=[1, 0, 3, 4, 8, 13, 20, 34],
        cache_mode=1,
        zero_table=True,
        d=128,
    ),
    _directed(15, layout="th", lengths=[40], start_pos=[29], block_size=16, strided=True),
    _directed(16, layout="th", lengths=[130, 130], start_pos=[127, 1], block_size=128, cmp_ratio=4, grad=True),
)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "configuration", DIRECTED_CONFIGURATIONS, ids=[f"directed{c['seed']}" for c in DIRECTED_CONFIGURATIONS]
)
def test_directed_edges(npu_runtime, configuration):
    _check_against_reference(npu_runtime, configuration)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", _cases(), ids=[f"case{c['seed']}" for c in _cases()])
def test_randomized_sweep(npu_runtime, configuration):
    _check_against_reference(npu_runtime, configuration)


# Regression: the batched SIMD path used to lose the tokens of a request's
# last, incomplete group in state_cache (only the SIMT path persisted them).
# The batched path needs few vector cores per request to switch on: this shape
# projects on 18 blocks (36 vector cores), so every request without a prefix
# group takes it; rings that wrap inside the call with odd prefixes are covered.
@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("cache_mode", (1, 2))
def test_batched_path_persists_tail_group_tokens(npu_runtime, cache_mode):
    configuration = _directed(
        20,
        layout="th",
        h=1024,
        d=128,
        cmp_ratio=4,
        cache_mode=cache_mode,
        block_size=7,
        lengths=[206, 185, 75, 89, 30, 80, 263, 189],
        seqused=[116, 58, 36, 89, 5, 80, 131, 189],
        start_pos=[1, 866, 17, 2, 18, 0, 4, 24],
    )
    _check_against_reference(npu_runtime, configuration)


def _check_against_reference(npu_runtime, configuration):
    torch, torch_npu = npu_runtime
    import flashinfer

    t = _build(configuration)
    expected = _reference(
        t["x"],
        t["wkv"],
        t["wgate"],
        t["gamma"],
        t["state"],
        t["table"],
        t["cu"],
        t["used"],
        t["start"],
        cmp_ratio=configuration["cmp_ratio"],
        coff=configuration["coff"],
        cache_mode=configuration["cache_mode"],
        ape=t["ape"],
        grad=configuration["grad"],
        block_size=configuration["block_size"],
    )
    device = torch.device("npu:0")

    def to_device(tensor):
        return None if tensor is None else tensor.to(device)

    if configuration["strided"]:
        padded = torch.zeros((t["state"].shape[0], t["state"].shape[1] + 32, t["state"].shape[2]), device=device)
        state = padded[:, : t["state"].shape[1], :]
    else:
        state = torch.empty(t["state"].shape, device=device)
    state.copy_(t["state"])
    outputs = flashinfer.deepseek_v4_1.compressor(
        t["x"].to(device),
        t["wkv"].to(device),
        t["wgate"].to(device),
        state,
        t["gamma"].to(device),
        ape=to_device(t["ape"]),
        state_block_table=t["table"].to(device),
        cu_seqlens=to_device(t["cu"]),
        seqused=to_device(t["used"]),
        start_pos=to_device(t["start"]),
        cmp_ratio=configuration["cmp_ratio"],
        coff=configuration["coff"],
        cache_mode=configuration["cache_mode"],
        grad_enabled=configuration["grad"],
        backend=BACKEND,
    )
    torch.npu.synchronize()
    atol, rtol = (0.015625, 0.008) if t["x"].dtype == torch.bfloat16 else (0.01, 0.005)
    actual = tuple(outputs) + (state,)
    tolerances = ((atol, rtol), (1e-5, 1e-5), (1e-4, 1e-4), (2e-5, 2e-4))
    for index, (got, exp, (a, r)) in enumerate(zip(actual, expected, tolerances)):
        if index in (1, 2) and not configuration["grad"]:
            continue
        got, exp = got.cpu().float(), exp.float()
        defined = ~torch.isnan(exp)
        assert torch.isnan(got[defined]).sum() == 0, f"output {index} has NaN on defined rows"
        diff = (got[defined] - exp[defined]).abs()
        bad = diff > a + r * exp[defined].abs()
        assert not bad.any(), f"output {index}: {int(bad.sum())}/{int(defined.sum())} elements exceed tolerance"
