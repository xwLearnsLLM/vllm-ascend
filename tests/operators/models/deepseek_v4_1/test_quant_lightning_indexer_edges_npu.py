"""Manual NPU checks for QLI: page64 parity, generalized shapes, rows, and no-sync metadata.

Consolidates the former page64 / general / rows / no_sync scripts.  All checks
run by default; select subsets with ``--checks``.

    PYTHONPATH=. python tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_edges_npu.py \
        [--batch 4] [--kvlen 65536] [--padded] [--no-timing] [--checks page64 rows]
"""

from __future__ import annotations

import argparse

import torch
import torch_npu  # noqa: F401

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer import (
    quant_lightning_indexer,
    quant_lightning_indexer_metadata,
)
from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.kernels import (
    CHUNK_ROWS,
    launch_dense_fused,
)

_SCALE_LO, _SCALE_HI = 118, 131
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BF16_MAX = 3.3895313892515355e38
SENTINEL = 1061109567


# --------------------------------------------------------------------------- helpers


def _e8m0(*shape, device=None):
    if device is None:
        shape, device = shape[:-1], shape[-1]
    return torch.randint(_SCALE_LO, _SCALE_HI, shape, dtype=torch.uint8, device=device)


def build_case(batch: int, kvlen: int, device, seed: int = 0, slack: int = 7):
    """Return (q_data, q_sf, weights, indices, {page_kv: (kv_cache, block_table)}).

    The same logical KV (per request: ``kvlen`` tokens of ``[64B data | 4B E8M0]``)
    is stored twice, as 128-token pages and as 64-token pages.  Each page uses the
    page-major fused layout ``[DATA 64B x page_kv | SF 4B x page_kv]`` and every
    request owns a disjoint, randomly permuted slice of physical pages.
    """
    torch.manual_seed(seed)
    rows = 6 * batch
    lpages = kvlen // 128
    data = torch.randint(0, 256, (batch, lpages, 128, 64), dtype=torch.uint8, device=device)
    scale = _e8m0(batch, lpages, 128, 4, device=device)

    caches = {}
    for page_kv in (128, 64):
        chunks = 128 // page_kv
        pages_per_req = lpages * chunks
        total = batch * pages_per_req + slack
        d = data.reshape(batch, lpages, chunks, page_kv, 64)
        s_ = scale.reshape(batch, lpages, chunks, page_kv, 4)
        flat = torch.cat([d.reshape(batch * pages_per_req, -1), s_.reshape(batch * pages_per_req, -1)], dim=1)
        kv_cache = torch.zeros((total * page_kv * 68,), dtype=torch.uint8, device=device)
        perm = torch.stack([torch.randperm(pages_per_req, device=device) for _ in range(batch)])
        phys = (perm + torch.arange(batch, device=device).unsqueeze(1) * pages_per_req).reshape(-1)
        kv_cache.view(total, page_kv * 68)[phys] = flat
        table = (perm + torch.arange(batch, device=device).unsqueeze(1) * pages_per_req).to(torch.int32)
        caches[page_kv] = (kv_cache.view(total, page_kv, 1, 68), table)

    q_data = torch.randint(-128, 128, (rows, 1, 32, 64), dtype=torch.int8, device=device)
    q_sf = _e8m0(rows, 1, 32, 4, device).view(torch.int16)
    weights = torch.randn((rows, 32), dtype=torch.bfloat16, device=device)
    indices = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(6)
    return q_data, q_sf, weights, indices, caches


def pad_caches(caches, pad: int = 64):
    """Return copies of every cache whose page stride carries ``pad`` bytes of padding (0-axis non-contiguous)."""
    torch.npu.synchronize()
    padded = {}
    for page_kv, (kv_cache, table) in caches.items():
        pages = kv_cache.shape[0]
        page_bytes = page_kv * 68
        storage = torch.zeros((pages * (page_bytes + pad),), dtype=torch.uint8, device=kv_cache.device)
        view = torch.as_strided(storage, (pages, page_kv, 1, 68), (page_bytes + pad, 68, 68, 1))
        view.copy_(kv_cache)
        padded[page_kv] = (view, table)
    return padded


def effective_context(context_lens, indices, kvlen):
    """Validate and return per-row visible lengths under the contract.

    Every row lies in ``[0, kvlen]`` and in each request run no row exceeds the
    last row, which is the request's KV upper bound (earlier rows may be
    non-monotone).
    """
    ctx = context_lens.detach().cpu().reshape(-1).to(torch.int64)
    ids = indices.detach().cpu().reshape(-1).tolist()
    assert bool(((ctx >= 0) & (ctx <= int(kvlen))).all()), "context_lens outside [0, kvlen]"
    rows = ctx.numel()
    start = 0
    while start < rows:
        end = start + 1
        while end < rows and ids[end] == ids[start]:
            end += 1
        if end - start > 1:
            assert bool((ctx[start : end - 1] <= ctx[end - 1]).all()), (
                "context_lens row exceeds the last row of its request run"
            )
        start = end
    return ctx.to(context_lens.dtype).to(context_lens.device)


def expected_compact_lens(context_lens, indices, kvlen):
    ctx = effective_context(context_lens, indices, kvlen).long().cpu()
    tail = (ctx - 1) % 8 + 1
    return torch.where(ctx <= 16384, ctx, 16384 - 8 + tail).to(torch.int32)


def context_patterns(batch: int, kvlen: int, device):
    """Full visibility, per-row causal (6 rows per request) and short/empty rows.

    Every request run's context_lens is in [0, kvlen] and nondecreasing (a valid
    subset of the contract), so its last row is the request-run KV upper bound.
    """
    rows = 6 * batch
    full = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
    used = torch.randint(kvlen // 2, kvlen + 1, (batch,), dtype=torch.int32, device=device)
    offsets = torch.arange(5, -1, -1, dtype=torch.int32, device=device)
    causal = (used.unsqueeze(1) - offsets.unsqueeze(0)).clamp(min=0).reshape(rows).contiguous()
    base = torch.randint(0, 3 * kvlen // 4 + 1, (batch,), dtype=torch.int32, device=device)
    high = min(kvlen, 7 * kvlen // 8 + 5)
    base[0] = high
    short = (base.unsqueeze(1) - offsets.unsqueeze(0)).clamp(min=0).reshape(rows).contiguous()
    short[0] = 0
    short[1] = 1
    short[2:6] = high
    return {"full": full, "causal": causal, "short": short}


def has_sentinel(indices):
    return bool((indices == SENTINEL).any())


def compare(name, a, b):
    ia, va, ca, la = a
    ib, vb, cb, lb = b
    ok = not has_sentinel(ia) and not has_sentinel(ib)
    if not ok:
        print(
            f"[FAIL] {name}: NaN sentinel rows page128={int((ia == SENTINEL).any(dim=1).sum())} "
            f"page64={int((ib == SENTINEL).any(dim=1).sum())}"
        )
        return False
    ok = (
        torch.equal(ia, ib)
        and torch.equal(va.view(torch.int16), vb.view(torch.int16))
        and torch.equal(ca, cb)
        and torch.equal(la, lb)
    )
    detail = (
        ""
        if ok
        else (
            f" indices={torch.equal(ia, ib)} values={torch.equal(va.view(torch.int16), vb.view(torch.int16))}"
            f" candidates={torch.equal(ca, cb)} compact_lens={torch.equal(la, lb)}"
        )
    )
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{detail}")
    if not ok:
        bad = ((ia != ib) | (va.view(torch.int16) != vb.view(torch.int16))).any(dim=1).nonzero().flatten()
        r = int(bad[0]) if bad.numel() else 0
        print(
            "   first mismatching row",
            r,
            "indices a",
            ia[r, :6].tolist(),
            "b",
            ib[r, :6].tolist(),
            "values a",
            va[r, :3].float().tolist(),
            "b",
            vb[r, :3].float().tolist(),
        )
    return ok


def run_with_table(
    q, weights, indices, context_lens, kv_cache, block_table, kvlen, page_kv, topk=512, return_value=True
):
    meta = quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, torch.int8, kvlen)
    return quant_lightning_indexer(q, kv_cache, weights, meta, topk=topk, return_value=return_value)


def run_operator(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv, topk=512):
    block_table = table.repeat_interleave(6, 0).contiguous()
    return run_with_table(
        (q_data, q_sf), weights, indices, context_lens, kv_cache, block_table, kvlen, page_kv, topk=topk
    )


def logits(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv):
    """Raw scorer output [T, kvlen] (bf16); unwritten positions keep the NaN sentinel."""
    rows = context_lens.shape[0]
    device = context_lens.device
    lengths = effective_context(context_lens, indices, kvlen).contiguous()
    block_table = table.repeat_interleave(6, 0).contiguous()
    meta = quant_lightning_indexer_metadata(lengths, block_table, indices, page_kv, torch.int8, kvlen)
    out = torch.full((rows, kvlen), float("nan"), dtype=torch.bfloat16, device=device)
    q_u8 = q_data.view(torch.uint8).reshape(rows, 32, 64)
    q_sf_u8 = q_sf.view(torch.uint8).reshape(rows, 32, 2, 2)
    for start, end, packed_vis, row_map, bounds in meta._qli_chunks:
        launch_dense_fused(
            q_u8[start:end],
            kv_cache,
            weights[start:end],
            q_sf_u8[start:end],
            block_table[start:end],
            packed_vis,
            bounds,
            out[start:end],
            row_map,
        )
    return out


# --------------------------------------------------------------------------- reference


def unpack_fp4(data_u8):
    """packed bytes [..., 64] -> values [..., 128]; low nibble is the even element."""
    u = data_u8.to(torch.int64)
    lo, hi = u & 0xF, u >> 4
    values = [_E2M1[n & 7] * (1.0 - 2.0 * ((n >> 3) & 1).float()) for n in (lo, hi)]
    return torch.stack(values, dim=-1).reshape(*data_u8.shape[:-1], data_u8.shape[-1] * 2)


def dequant(data_u8, scale_u8):
    """data [..., 64B] + E8M0 scale [..., 4B] (one per 32 logical elements) -> fp32 [..., 128]."""
    values = unpack_fp4(data_u8).reshape(*data_u8.shape[:-1], 4, 32)
    factors = torch.pow(torch.tensor(2.0), scale_u8.float() - 127.0).unsqueeze(-1)
    return (values * factors).reshape(*data_u8.shape[:-1], 128)


def request_pages(kv_cache, table, request):
    """Dequantized logical K of one request: fp32 [kvlen, 128]."""
    pages = kv_cache[table[request].long()].reshape(-1, kv_cache.shape[1] * 68)
    data = pages[:, : kv_cache.shape[1] * 64]
    scale = pages[:, kv_cache.shape[1] * 64 :]
    return dequant(data.reshape(-1, 64), scale.reshape(-1, 4)).reshape(-1, 128)


def reference_logits(q_data, q_sf, weights, kv_cache, table, indices=None, rows_per_request=6):
    """Return logits bf16 [T, kvlen]."""
    q_data, q_sf, weights, kv_cache, table = (t.cpu() for t in (q_data, q_sf, weights, kv_cache, table))
    q = dequant(q_data.view(torch.uint8).reshape(-1, 32, 64), q_sf.view(torch.uint8).reshape(-1, 32, 4))
    w = weights.to(torch.bfloat16)
    rows, kvlen = q.shape[0], table.shape[1] * kv_cache.shape[1]
    if indices is None:
        request = torch.arange(rows) // rows_per_request
    else:
        request = indices.reshape(-1).long().cpu()
    out = torch.empty((rows, kvlen), dtype=torch.bfloat16)
    for b in torch.unique(request).tolist():
        k = request_pages(kv_cache, table, b)
        for t in (request == b).nonzero().flatten().tolist():
            dots = torch.relu(torch.einsum("hd,jd->hj", q[t], k)).to(torch.bfloat16)
            acc = torch.zeros(kvlen, dtype=torch.bfloat16)
            for h in range(32):
                acc = (acc.float() + dots[h].float() * w[t, h].float()).to(torch.bfloat16)
            out[t] = acc
    return out


def reference_block_scores(logits, context_lens):
    """Return (block priorities bf16 [T, kvlen // 8], valid block counts [T])."""
    scores = logits.float().reshape(logits.shape[0], -1, 8).max(dim=-1).values.clamp(max=BF16_MAX)
    valid_blocks = (context_lens.reshape(-1).cpu() + 7) // 8
    block = torch.arange(scores.shape[1]).unsqueeze(0)
    scores = torch.where(block < valid_blocks.unsqueeze(1), scores, torch.full_like(scores, float("-inf")))
    rows = torch.arange(scores.shape[0])
    has_last = valid_blocks > 0
    scores[rows[has_last], valid_blocks[has_last] - 1] = float("inf")
    return scores.to(torch.bfloat16), valid_blocks


def check_reference(
    tag, result, context_lens, kv_cache, table, q_data, q_sf, weights, topk=512, tol=0.05, indices=None
):
    """Compare the operator with the PyTorch reference (CPU) within ``tol`` relative error."""
    ref = reference_logits(q_data, q_sf, weights, kv_cache, table, indices).float()
    kvlen_ref = ref.shape[1]
    if indices is None:
        ctx = context_lens.reshape(-1).cpu().clamp(0, kvlen_ref)
    else:
        ctx = effective_context(context_lens, indices, kvlen_ref).cpu()
    visible = torch.arange(ref.shape[1]).unsqueeze(0) < ctx.unsqueeze(1)
    ref = torch.where(visible, ref, torch.full_like(ref, float("-inf")))
    indices, values = result[0].cpu(), result[1].float().cpu()
    live = indices >= 0
    picked = torch.gather(ref, 1, indices.long().clamp(min=0))
    err = (values - picked).abs() / (picked.abs() + 1.0)
    values_ok = bool(((values[live] == picked[live]) | (err[live] <= tol)).all())
    cutoff = torch.topk(ref, topk, dim=1).values[:, -1:]
    slack = tol * (cutoff.abs() + 1.0)
    values_ok &= bool((values[live] >= (cutoff - slack).expand(-1, topk)[live]).all())
    expected_live = torch.arange(topk).unsqueeze(0) < ctx.unsqueeze(1)
    indices_ok = bool(((indices >= 0) == expected_live).all()) and bool(
        (torch.gather(ref, 1, indices.long().clamp(min=0))[live] >= (cutoff - slack).expand(-1, topk)[live]).all()
    )
    scores, valid_blocks = reference_block_scores(ref.to(torch.bfloat16), ctx)
    candidates_ok = True
    cand = result[2].cpu()
    for t in range(cand.shape[0]):
        n = min(int(valid_blocks[t]), cand.shape[1])
        live_c = cand[t, :n]
        candidates_ok &= bool(
            (live_c >= 0).all() and (live_c < int(valid_blocks[t])).all() and (live_c[1:] > live_c[:-1]).all()
        )
        candidates_ok &= bool((cand[t, n:] == -1).all())
        got = scores[t, live_c.long()].float().sort(descending=True).values
        expected = scores[t, : int(valid_blocks[t])].float().topk(n).values
        close = (got == expected) | ((got - expected).abs() <= tol * (expected.abs() + 1.0))
        candidates_ok &= bool(close.all())
        if not bool(close.all()) and t == 0:
            where = (~close).nonzero().flatten()
            print(
                f"   candidates row 0: n={n} valid_blocks={int(valid_blocks[t])} mismatches={int((~close).sum())}"
                f" first@{int(where[0])}: got={float(got[int(where[0])]):.6g}"
                f" expected={float(expected[int(where[0])]):.6g}"
                f" cand[:6]={cand[t, :6].tolist()}"
                f" expected blocks={scores[t, : int(valid_blocks[t])].float().topk(n).indices[:6].tolist()}"
            )
    ok = values_ok and indices_ok and candidates_ok
    print(
        f"[{'PASS' if ok else 'FAIL'}] reference {tag}: values={values_ok} indices={indices_ok} "
        f"candidates={candidates_ok} max rel err={float(err[live].max()) if live.any() else 0.0:.3g} "
        f"max|logit|={float(ref[visible].abs().max()) if visible.any() else 0.0:.4g}"
    )
    return ok


def time_us(fn, repeats: int, warmup: int = 5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


# --------------------------------------------------------------------------- page64 check


def check_logits(q_data, q_sf, weights, indices, caches, kvlen, context_lens, device, batch, name):
    out = {}
    for page_kv, (kv_cache, table) in caches.items():
        out[page_kv] = logits(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv)
    a, b = out[128], out[64]
    visible = torch.arange(kvlen, device=device).unsqueeze(0) < effective_context(
        context_lens, indices, kvlen
    ).unsqueeze(1)
    ok = torch.equal(a[visible].view(torch.int16), b[visible].view(torch.int16))
    untouched = bool(torch.isnan(a[~visible]).all() and torch.isnan(b[~visible]).all()) if (~visible).any() else True
    print(
        f"[{'PASS' if ok else 'FAIL'}] {name}: logits visible bit-equal; "
        f"unwritten kept sentinel={untouched}; finite={int(torch.isfinite(a[visible]).sum())}/{int(visible.sum())}"
    )
    if not ok:
        diff = (a.view(torch.int16) != b.view(torch.int16)) & visible
        pos = diff.nonzero()
        r, c = (int(pos[0][0]), int(pos[0][1])) if pos.numel() else (0, 0)
        print(
            "   first mismatch at row",
            r,
            "token",
            c,
            "page64",
            float(b[r, c]),
            "page128",
            float(a[r, c]),
            "ctx",
            int(context_lens[r]),
        )
    return ok and untouched


def check_page64(args, device):
    batch, kvlen = args.batch, args.kvlen
    q_data, q_sf, weights, indices, caches = build_case(batch, kvlen, device)
    print(f"B={batch} T={6 * batch} kvlen={kvlen}")

    all_ok = True
    patterns = context_patterns(batch, kvlen, device)
    full_lens = patterns["full"]
    short_lens = patterns["short"]
    for name, context_lens in patterns.items():
        results = {}
        for page_kv, (kv_cache, table) in caches.items():
            results[page_kv] = run_operator(
                q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv
            )
        all_ok &= compare(f"page64 vs page128, context={name}", results[128], results[64])
        if name == "full" and int(results[64][3].max()) != 16384:
            all_ok = False
            print("[FAIL] compact_lens for full visibility must be 16384, got", results[64][3].tolist())
    for topk in (512, 2048):
        r128 = run_operator(q_data, q_sf, weights, indices, full_lens, *caches[128], kvlen, 128, topk=topk)
        r64 = run_operator(q_data, q_sf, weights, indices, full_lens, *caches[64], kvlen, 64, topk=topk)
        all_ok &= compare(f"page64 vs page128, topk={topk}", r128, r64)
    for page_kv, (kv_cache, table) in caches.items():
        all_ok &= check_reference(
            f"page_kv={page_kv}, context=full",
            run_operator(q_data, q_sf, weights, indices, full_lens, kv_cache, table, kvlen, page_kv),
            full_lens,
            kv_cache,
            table,
            q_data,
            q_sf,
            weights,
            indices=indices,
        )
        all_ok &= check_reference(
            f"page_kv={page_kv}, context=short",
            run_operator(q_data, q_sf, weights, indices, short_lens, kv_cache, table, kvlen, page_kv),
            short_lens,
            kv_cache,
            table,
            q_data,
            q_sf,
            weights,
            indices=indices,
        )

    if not args.no_logits:
        all_ok &= check_logits(
            q_data, q_sf, weights, indices, caches, kvlen, full_lens, device, batch, "logits full visibility"
        )

    if args.padded:
        padded = pad_caches(caches)
        for name, context_lens in patterns.items():
            results = {
                page_kv: run_operator(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv)
                for page_kv, (kv_cache, table) in padded.items()
            }
            all_ok &= compare(f"padded kv_cache, page64 vs page128, context={name}", results[128], results[64])
        all_ok &= check_reference(
            "padded kv_cache, page_kv=64, context=full",
            run_operator(q_data, q_sf, weights, indices, full_lens, *padded[64], kvlen, 64),
            full_lens,
            padded[64][0].cpu(),
            padded[64][1],
            q_data,
            q_sf,
            weights,
            indices=indices,
        )
        for page_kv, (kv_cache, table) in padded.items():
            assert kv_cache.stride(0) == page_kv * 68 + 64 and not kv_cache.is_contiguous()

    if not args.no_timing:
        timings = {}
        for page_kv, (kv_cache, table) in caches.items():

            def fn(kv_cache=kv_cache, table=table, page_kv=page_kv):
                return run_operator(q_data, q_sf, weights, indices, full_lens, kv_cache, table, kvlen, page_kv)

            timings[page_kv] = time_us(fn, args.repeats)
        print(
            f"timing (us, median of {args.repeats}): page128={timings[128]:.1f} page64={timings[64]:.1f} "
            f"ratio64/128={timings[64] / timings[128]:.3f}"
        )
    return all_ok


# --------------------------------------------------------------------------- generalized shapes


def make_rows_inputs(rows, kvlen, device, seed=1):
    q_data, q_sf, weights, _, caches = build_case(1, kvlen, device, seed=seed)
    q = (q_data[:1].repeat(rows, 1, 1, 1).contiguous(), q_sf[:1].repeat(rows, 1, 1, 1).contiguous())
    weights = weights[:1].repeat(rows, 1).contiguous()
    indices = torch.zeros((rows,), dtype=torch.int32, device=device)
    return q, weights, indices, caches


def run_general_case(q, weights, indices, context_lens, kv_cache, table, kvlen, page_kv):
    block_table = table[0:1].repeat(context_lens.shape[0], 1).contiguous()
    meta = quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, torch.int8, kvlen)
    result = quant_lightning_indexer(q, kv_cache, weights, meta, topk=512, return_value=True)
    torch.npu.synchronize()
    return meta, result


def check_t_chunks(device):
    ok = True
    kvlen = 16384
    for rows, chunks in ((CHUNK_ROWS, 1), (CHUNK_ROWS + 1, 2)):
        q, weights, indices, caches = make_rows_inputs(rows, kvlen, device, seed=1)
        context_lens = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
        results = {}
        metas = {}
        for page_kv, (kv_cache, table) in caches.items():
            metas[page_kv], results[page_kv] = run_general_case(
                q, weights, indices, context_lens, kv_cache, table, kvlen, page_kv
            )
        ok &= len(metas[128]._qli_chunks) == chunks and len(metas[64]._qli_chunks) == chunks
        print(
            f"[{'PASS' if len(metas[128]._qli_chunks) == chunks else 'FAIL'}] "
            f"T={rows}: chunks={len(metas[128]._qli_chunks)} expected={chunks}"
        )
        ok &= compare(f"T={rows}: page64 vs page128", results[128], results[64])
        for page_kv, (kv_cache, table) in caches.items():
            lens_ok = torch.equal(results[page_kv][3].cpu(), expected_compact_lens(context_lens, indices, kvlen))
            ok &= lens_ok
            print(f"[{'PASS' if lens_ok else 'FAIL'}] T={rows}, page_kv={page_kv}: compact_lens formula")
    return ok


def check_kvlen(device, kvlen):
    ok = True
    rows = 6
    q, weights, indices, caches = make_rows_inputs(rows, kvlen, device, seed=2)
    context_lens = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
    results = {}
    for page_kv, (kv_cache, table) in caches.items():
        _, results[page_kv] = run_general_case(q, weights, indices, context_lens, kv_cache, table, kvlen, page_kv)
    ok &= compare(f"kvlen={kvlen}: page64 vs page128", results[128], results[64])
    for page_kv in (128, 64):
        lens_ok = torch.equal(results[page_kv][3].cpu(), expected_compact_lens(context_lens, indices, kvlen))
        ok &= lens_ok
        print(f"[{'PASS' if lens_ok else 'FAIL'}] kvlen={kvlen}, page_kv={page_kv}: compact_lens formula")
    # 0-axis non-contiguous kv_cache (page padding)
    padded = pad_caches(caches)
    padded_results = {}
    for page_kv, (kv_cache, table) in padded.items():
        _, padded_results[page_kv] = run_general_case(
            q, weights, indices, context_lens, kv_cache, table, kvlen, page_kv
        )
    ok &= compare(f"kvlen={kvlen}: padded page64 vs page128", padded_results[128], padded_results[64])
    return ok


def check_general(device):
    ok = check_t_chunks(device)
    for kvlen in (65536, 262144):
        ok &= check_kvlen(device, kvlen)
    return ok


# --------------------------------------------------------------------------- arbitrary T


REQUEST_POOL = 65


def make_context(rows, kvlen, device, seed, request_ids=None):
    boundary = [0, 1, 7, 8, 9, 16383, 16384, 16385, kvlen // 2 + 3, kvlen]
    if request_ids is None:
        request_ids = list(range(rows))
    generator = torch.Generator().manual_seed(seed)
    ctx = torch.empty((rows,), dtype=torch.int32)
    start = 0
    run_i = 0
    while start < rows:
        end = start + 1
        while end < rows and request_ids[end] == request_ids[start]:
            end += 1
        length = end - start
        base = min(int(boundary[(run_i * 3 + seed) % len(boundary)]), kvlen)
        pool = sorted({v for v in boundary if v <= base})
        if length > 1:
            if len(pool) >= length - 1:
                pick = sorted(torch.randperm(len(pool), generator=generator)[: length - 1].tolist())
                vals = [pool[i] for i in pick]
            else:
                vals = list(pool)
                while len(vals) < length - 1:
                    vals.append(int(torch.randint(0, base + 1, (1,), generator=generator).item()))
                vals.sort()
        else:
            vals = []
        vals.append(base)
        ctx[start:end] = torch.tensor(vals, dtype=torch.int32)
        start = end
        run_i += 1
    return ctx.to(device)


def run_rows_case(name, request_ids, kvlen, inputs, device):
    q_data, q_sf, weights, _, caches = inputs
    rows = len(request_ids)
    q = (q_data[:rows], q_sf[:rows])
    indices = torch.tensor(request_ids, dtype=torch.int32, device=device)
    context_lens = make_context(rows, kvlen, device, seed=sum(request_ids) + rows, request_ids=request_ids)
    results = {}
    for page_kv, (kv_cache, table) in caches.items():
        block_table = table[indices.long()].contiguous()
        results[page_kv] = run_with_table(
            q, weights[:rows], indices, context_lens, kv_cache, block_table, kvlen, page_kv
        )
        torch.npu.synchronize()
    ok = compare(f"{name}: page64 vs page128", results[128], results[64])
    for page_kv, (kv_cache, table) in caches.items():
        ok &= check_reference(
            f"{name}, page_kv={page_kv}",
            results[page_kv],
            context_lens,
            kv_cache,
            table,
            q_data[:rows],
            q_sf[:rows],
            weights[:rows],
            indices=indices,
        )
        lens_ok = torch.equal(results[page_kv][3].cpu(), expected_compact_lens(context_lens, indices, kvlen))
        ok &= lens_ok
        print(f"[{'PASS' if lens_ok else 'FAIL'}] {name}, page_kv={page_kv}: compact_lens formula")
    return ok


def check_rows(device):
    small = build_case(REQUEST_POOL, 65536, device)
    large = build_case(REQUEST_POOL, 16384, device)
    cases = [
        ("T=1", [0], small),
        ("T=7, one request", [0] * 7, small),
        ("T=10, mixed groups", [0] * 7 + [1] * 2 + [2], small),
        ("T=13, ragged groups", [0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 4, 5, 5], small),
        ("T=385, single chunk", [0] * 384 + [1], large),
        ("T=390, 65 requests, single chunk", [i // 6 for i in range(390)], large),
    ]
    ok = True
    for name, request_ids, inputs in cases:
        kvlen = 65536 if inputs is small else 16384
        ok &= run_rows_case(name, request_ids, kvlen, inputs, device)
    return ok


# --------------------------------------------------------------------------- no-sync metadata


def check_no_sync(device):
    import time

    batch, kvlen, page_kv = 16, 65536, 64
    rows = 6 * batch
    x = torch.randn((6144, 6144), dtype=torch.bfloat16, device=device)
    for _ in range(3):
        x = x @ x * 1e-3
    torch.npu.synchronize()

    def busy():
        y = x
        for _ in range(60):
            y = y @ x * 1e-3
        return y

    start = time.perf_counter()
    busy()
    torch.npu.synchronize()
    busy_seconds = time.perf_counter() - start

    request_base = torch.randint(1, kvlen + 1, (batch,), dtype=torch.int32, device=device)
    request_offsets = torch.arange(5, -1, -1, dtype=torch.int32, device=device)
    context_lens = (request_base.unsqueeze(1) - request_offsets.unsqueeze(0)).clamp(min=1).reshape(rows).contiguous()
    table = torch.randint(0, 1024, (rows, kvlen // page_kv), dtype=torch.int32, device=device)

    def new_indices():
        # A fresh tensor every time: nothing about the request grouping can be cached on the host.
        return torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(6).contiguous()

    # The first build loads/compiles the kernels once; it is not what this test measures.
    start = time.perf_counter()
    quant_lightning_indexer_metadata(context_lens, table, new_indices(), page_kv, torch.int8, kvlen)
    torch.npu.synchronize()
    print(f"first build (kernel load included): {(time.perf_counter() - start) * 1e3:.1f} ms")

    samples = []
    for _ in range(5):
        meta = quant_lightning_indexer_metadata(context_lens, table, new_indices(), page_kv, torch.int8, kvlen)
        busy()
        start = time.perf_counter()
        meta = quant_lightning_indexer_metadata(context_lens, table, new_indices(), page_kv, torch.int8, kvlen)
        samples.append(time.perf_counter() - start)
    torch.npu.synchronize()
    worst = max(samples) * 1e3
    ok = worst < 0.2 * busy_seconds * 1e3
    print(
        f"queued work: {busy_seconds * 1e3:.1f} ms; metadata host time (5 builds): "
        f"{[round(s * 1e3, 2) for s in samples]} ms"
    )
    print(f"[{'PASS' if ok else 'FAIL'}] metadata returned without draining the queue (worst {worst:.2f} ms)")

    q = (
        torch.randint(-128, 128, (rows, 1, 32, 64), dtype=torch.int8, device=device),
        torch.randint(110, 130, (rows, 1, 32, 4), dtype=torch.uint8, device=device).view(torch.int16),
    )
    weights = torch.randn((rows, 32), dtype=torch.bfloat16, device=device)
    kv_cache = torch.randint(0, 256, (1024, page_kv, 1, 68), dtype=torch.uint8, device=device)
    out = quant_lightning_indexer(q, kv_cache, weights, meta, return_value=False)
    torch.npu.synchronize()
    shapes_ok = out[0].shape == (rows, 512) and out[2].shape == (rows, 2048) and out[3].shape == (rows,)
    print(f"[{'PASS' if shapes_ok else 'FAIL'}] the metadata built ahead of the queue is usable")
    return ok and shapes_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--kvlen", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--no-logits", action="store_true")
    parser.add_argument("--padded", action="store_true", help="also run with page-stride padding")
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=("page64", "general", "rows", "no_sync"),
        default=["page64", "general", "rows", "no_sync"],
    )
    args = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(0)

    all_ok = True
    if "page64" in args.checks:
        all_ok &= check_page64(args, device)
    if "general" in args.checks:
        all_ok &= check_general(device)
    if "rows" in args.checks:
        all_ok &= check_rows(device)
    if "no_sync" in args.checks:
        all_ok &= check_no_sync(device)
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
