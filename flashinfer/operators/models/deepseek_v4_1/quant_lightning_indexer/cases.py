"""Independent CPU oracle and deterministic acceptance fixtures for QLI.

The fixtures are deterministic and fully within the request-run contract:
every row's ``context_lens`` lies in ``[0, kvlen]``, and for every contiguous
equal-id request run no row exceeds the last row (which is the request's KV
upper bound and maximum).  Every accessed ``block_table`` entry is a valid
physical page in ``[0, P)``.

Suites:
- ``PRODUCTION_CASE_PARAMETERS``: 64 production/network shapes (B=1..64,
  T=6B, kvlen=131072, page_kv=128, topk=512, full visibility, aligned).
- ``NEW_CASE_PARAMETERS``: 36 revised-coverage cases (full MXFP4 arithmetic,
  ``return_value=False``, visibility boundaries/patterns, arbitrary T and
  multi-chunk, padding/page layouts/metadata reuse, mixed network shapes).
- ``DEFAULT_CASE_PARAMETERS``: 100 cases = 64 production + 36 new.
- ``CASE_PARAMETERS``: the preserved 300 generalized-shape cases, run when
  ``FLASHINFER_QLI_FULL_CASES=1``.
"""

from __future__ import annotations

import torch as _torch
from threading import Lock

_E2M1 = _torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_BF16_MAX = 3.3895313892515355e38
_CANDIDATE_BLOCK = 8
_CANDIDATE_CAPACITY = 2048
_COMPACT_COVER = _CANDIDATE_BLOCK * _CANDIDATE_CAPACITY
_MAX_REQ = 66
_UNIQUE_TOKENS = 20480
_UNIQUE_BLOCKS = _UNIQUE_TOKENS // _CANDIDATE_BLOCK
_UNIQUE_EXP_HI = 240
_KVLENS = (16384, 32768, 65536, 131072, 262144)


# ---------------------------------------------------------------- case tables


def _build_generalized_cases():
    """Build the 300 preserved generalized-shape cases."""
    cases = []

    def add(T, kvlen, topk, pattern, group="aligned", category="", pad=None, repeat_meta=False, note=""):
        idx = len(cases)
        seed = (20261223 + idx * 104729) % 2_000_000_000
        cases.append(
            dict(
                suite="generalized",
                case_id=idx,
                category=category,
                rows=T,
                kvlen=kvlen,
                topk=topk,
                return_value=True,
                page_kv=128 if idx % 2 == 0 else 64,
                group=group,
                pattern=pattern,
                pad=pad,
                repeat_meta=repeat_meta,
                seed=seed,
                note=note,
            )
        )

    # 1) Base grid: 9 batches x 5 kvlen x 2 topk = 90
    for B in (1, 2, 4, 8, 16, 24, 32, 48, 64):
        for kv in _KVLENS:
            for tk in (512, 2048):
                add(6 * B, kv, tk, "full", group="aligned", category="base_grid", note=f"B={B}")

    # 2) Edge micro T: 12 T values x 3 = 36
    edge_ts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13]
    for T in edge_ts:
        add(T, 16384, 512, "full", group="aligned", category="edge_micro")
        add(T, 65536, 2048, "ragged", group="ragged", category="edge_micro")
        add(T, 16384, 512, "zeromix", group="single", category="edge_micro")

    # 3) Arbitrary T above micro range: 27 x 2 + 6 specials = 60
    arbitrary_ts = [
        13,
        17,
        23,
        29,
        41,
        53,
        61,
        97,
        101,
        127,
        199,
        205,
        255,
        301,
        385,
        390,
        399,
        505,
        601,
        727,
        999,
        1025,
        1277,
        1501,
        1777,
        1999,
        2001,
    ]
    patterns = ["full", "causal", "ragged", "short", "zeromix"]
    groups = ["aligned", "single", "ragged", "longrun"]
    for i, T in enumerate(arbitrary_ts):
        pad1 = 64 if i % 7 == 0 else None
        add(T, _KVLENS[i % 5], 512, patterns[i % 5], groups[i % 4], category="arbitrary_T", pad=pad1)
        pad2 = 4 if i % 11 == 0 else (128 if i % 13 == 0 else None)
        add(T, _KVLENS[(i + 2) % 5], 2048, patterns[(i + 3) % 5], groups[(i + 1) % 4], category="arbitrary_T", pad=pad2)
    add(385, 16384, 512, "zeromix", "aligned", category="arbitrary_T", note="single chunk with partial final group")
    add(390, 16384, 2048, "causal", "aligned", category="arbitrary_T", note="65 aligned requests")
    add(2001, 131072, 512, "full", "single", category="arbitrary_T", note="large arbitrary T single request")
    add(1999, 262144, 2048, "short", "ragged", category="arbitrary_T")
    add(127, 16384, 2048, "zeromix", "ragged", category="arbitrary_T")
    add(53, 32768, 2048, "causal", "longrun", category="arbitrary_T")

    # 4) Multi-chunk boundaries: 14 x 4 + 4 specials = 60
    multi_ts = [2046, 2047, 2048, 2049, 2050, 2052, 2100, 2560, 3000, 3072, 4092, 4093, 4096, 4200]
    for i, T in enumerate(multi_ts):
        add(T, 16384, 512, "full", "aligned", category="multi_chunk")
        add(T, 16384, 2048, "short", "single", category="multi_chunk")
        add(T, 65536, 512, "causal", "ragged", category="multi_chunk")
        kv = 262144 if i % 4 == 3 else 131072
        tk = 2048 if i % 3 == 0 else 512
        pat = "zeromix" if i % 5 == 0 else "short"
        grp = "longrun" if i % 2 else "aligned"
        add(T, kv, tk, pat, grp, category="multi_chunk", pad=64 if i % 6 == 0 else None)
    add(2049, 16384, 2048, "full", "single", category="multi_chunk")
    add(4093, 16384, 512, "full", "aligned", category="multi_chunk")
    add(2048, 262144, 512, "short", "aligned", category="multi_chunk", pad=64)
    add(4200, 65536, 2048, "causal", "longrun", category="multi_chunk", pad=128)

    # 5) Padded / non-contiguous kv_cache: 3 pads x 4 kvlen x 2 = 24
    for pad in (4, 64, 128):
        for kv in (16384, 32768, 65536, 131072):
            add(48, kv, 512, "full", "aligned", category="padded", pad=pad)
            add(53, kv, 2048, "zeromix", "ragged", category="padded", pad=pad)

    # 6) Valid page-table coverage: 5 x 2 + 2 specials = 12
    for i, kv in enumerate(_KVLENS):
        add(12, kv, 512, "full", "aligned", category="page_layout")
        add(13, kv, 2048, "causal", "single", category="page_layout")
    add(12, 16384, 512, "tiny", "aligned", category="page_layout", note="single visible page layout")
    add(6, 32768, 2048, "full", "aligned", category="page_layout", note="short multi-page request")

    # 7) Remaining special coverage: 18 cases -> total exactly 300
    add(12, 16384, 512, "boundary", "aligned", category="special")
    add(13, 65536, 2048, "boundary", "single", category="special")
    add(48, 32768, 512, "boundary", "ragged", category="special")
    add(53, 131072, 2048, "boundary", "longrun", category="special")
    add(12, 32768, 512, "zeromix", "aligned", category="special")
    add(13, 65536, 2048, "zeromix", "single", category="special")
    add(15, 32768, 512, "compact_edge", "aligned", category="special")
    add(16, 131072, 2048, "compact_edge", "aligned", category="special")
    add(12, 16384, 512, "zeromix", "aligned", category="special", repeat_meta=True, note="fast path context update")
    add(13, 65536, 2048, "short", "single", category="special", repeat_meta=True, note="fast path context update")
    add(48, 262144, 512, "full", "aligned", category="special", pad=64)
    add(53, 262144, 2048, "short", "ragged", category="special", pad=64)
    add(12, 65536, 512, "full", "aligned", category="special", note="valid page-table layout")
    add(18, 131072, 2048, "causal", "single", category="special", note="valid page-table layout")
    add(300, 131072, 512, "causal", "longrun", category="special", pad=64)
    add(385, 262144, 2048, "zeromix", "ragged", category="special")
    add(2049, 16384, 2048, "short", "single", category="special")
    add(18, 262144, 512, "full", "aligned", category="special", pad=4)

    assert len(cases) == 300, len(cases)
    return tuple(cases)


def _build_production_cases():
    """The 64 production/network shapes (B=1..64, T=6B, kvlen=131072)."""
    cases = []
    for B in range(1, 65):
        idx = 1000 + B
        seed = (20261223 + idx * 104729) % 2_000_000_000
        cases.append(
            dict(
                suite="production",
                case_id=idx,
                category="production",
                rows=6 * B,
                kvlen=131072,
                topk=512,
                return_value=True,
                page_kv=128,
                group="aligned",
                pattern="full",
                pad=None,
                repeat_meta=False,
                seed=seed,
                note=f"production network shape B={B}",
            )
        )
    assert len(cases) == 64
    return tuple(cases)


def _build_new_cases():
    """Build the 36 revised-coverage cases added to the 64 production cases."""
    cases = []

    def add(
        category,
        idx,
        *,
        rows,
        kvlen,
        topk,
        page_kv=128,
        group="aligned",
        pattern="full",
        pad=None,
        return_value=True,
        repeat_meta=False,
        fixture=None,
        request_runs=None,
        context_lens=None,
        note="",
    ):
        case = dict(
            suite="revised",
            case_id=3000 + idx,
            category=category,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            return_value=return_value,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
            pad=pad,
            repeat_meta=repeat_meta,
            seed=(20261224 + idx * 104729) % 2_000_000_000,
            note=note,
        )
        if fixture is not None:
            case["fixture"] = fixture
        if request_runs is not None:
            case["request_runs"] = request_runs
            case["group"] = None
        if context_lens is not None:
            case["context_lens"] = context_lens
        cases.append(case)

    # A. Full MXFP4 arithmetic random fixture: 10 cases.
    a_specs = [
        (6, 16384, 512, 64, "single", "full"),
        (12, 16384, 2048, 128, "aligned", "full"),
        (12, 16384, 2048, 64, "ragged", "short"),
        (8, 32768, 512, 128, "single", "zeromix"),
        (18, 16384, 512, 128, "aligned", "causal"),
        (7, 16384, 2048, 64, "ragged", "short"),
        (6, 16384, 512, 128, "single", "tiny"),
        (13, 32768, 512, 64, "aligned", "short"),
        (12, 16384, 2048, 128, "single", "causal"),
        (6, 16384, 512, 64, "aligned", "tiny"),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern) in enumerate(a_specs):
        add(
            "arithmetic_mxfp4",
            idx,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
            fixture="mxfp4",
        )

    # B. return_value=False: 5 cases.
    b_specs = [
        (12, 16384, 512, 64, "aligned", "full"),
        (12, 16384, 2048, 128, "aligned", "full"),
        (13, 32768, 2048, 64, "ragged", "short"),
        (48, 65536, 512, 128, "single", "zeromix"),
        (4097, 16384, 512, 128, "aligned", "tiny"),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern) in enumerate(b_specs):
        add(
            "return_value_false",
            10 + idx,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
            return_value=False,
            note="values is None; other outputs match golden",
        )

    # C. Visibility/pattern/boundary cases: 8 cases.
    c_specs = [
        (48, 32768, 512, 64, "aligned", "causal"),
        (48, 131072, 2048, 128, "aligned", "short"),
        (48, 131072, 2048, 64, "ragged", "zeromix"),
        (48, 131072, 512, 128, "aligned", "boundary"),
        (48, 131072, 512, 64, "aligned", "compact_edge"),
        (36, 16384, 512, 128, "aligned", "tiny"),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern) in enumerate(c_specs):
        add(
            "visibility_boundary",
            20 + idx,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
        )
    # Explicit compact/visibility boundary values (two 6-row request runs).
    add(
        "visibility_boundary",
        26,
        rows=12,
        kvlen=131072,
        topk=512,
        page_kv=128,
        request_runs=(6, 6),
        context_lens=(0, 1, 7, 8, 9, 16384, 16383, 16384, 16385, 16391, 16392, 16400),
    )
    # Non-monotone earlier rows up to the last row within one request run.
    add(
        "visibility_boundary",
        27,
        rows=6,
        kvlen=32768,
        topk=2048,
        page_kv=64,
        request_runs=(6,),
        context_lens=(100, 3, 90, 1, 500, 20000),
        note="non-monotone run up to last row",
    )

    # D. Arbitrary T / non-6-aligned / multi-chunk: 6 cases.
    d_specs = [
        (1, 16384, 512, 128, "aligned", "full", None),
        (7, 32768, 512, 64, "ragged", "causal", None),
        (4095, 16384, 512, 128, "aligned", "tiny", None),
        (4096, 16384, 512, 64, "aligned", "tiny", None),
        (4097, 16384, 512, 128, "aligned", "tiny", None),
        (8193, 16384, 512, 64, None, "tiny", (4093, 4093, 7)),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern, runs) in enumerate(d_specs):
        add(
            "arbitrary_T_chunks",
            30 + idx,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
            request_runs=runs,
            note="run crosses the 4092-row chunk boundary" if runs else "",
        )

    # E. Padding / page layout / metadata reuse: 4 cases.
    e_specs = [
        (48, 32768, 512, 64, "ragged", "causal", 4, False),
        (53, 65536, 2048, 128, "single", "zeromix", 64, False),
        (36, 131072, 2048, 64, "aligned", "short", 128, False),
        (13, 32768, 512, 64, "aligned", "full", None, True),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern, pad, repeat) in enumerate(e_specs):
        add(
            "padding_metadata",
            36 + idx,
            rows=rows,
            kvlen=kvlen,
            topk=topk,
            page_kv=page_kv,
            group=group,
            pattern=pattern,
            pad=pad,
            repeat_meta=repeat,
            note="metadata fast-path reuse" if repeat else "",
        )

    # F. Mixed network shapes: 3 cases.
    f_specs = [
        (40, 16384, 2048, 128, "aligned", "short"),
        (100, 32768, 512, 128, "aligned", "full"),
        (96, 262144, 2048, 64, "aligned", "zeromix"),
    ]
    for idx, (rows, kvlen, topk, page_kv, group, pattern) in enumerate(f_specs):
        add("network_mixed", 40 + idx, rows=rows, kvlen=kvlen, topk=topk, page_kv=page_kv, group=group, pattern=pattern)

    assert len(cases) == 36, len(cases)
    return tuple(cases)


CASE_PARAMETERS = _build_generalized_cases()
PRODUCTION_CASE_PARAMETERS = _build_production_cases()
NEW_CASE_PARAMETERS = _build_new_cases()
DEFAULT_CASE_PARAMETERS = PRODUCTION_CASE_PARAMETERS + NEW_CASE_PARAMETERS
assert len(CASE_PARAMETERS) == 300
assert len(PRODUCTION_CASE_PARAMETERS) == 64
assert len(DEFAULT_CASE_PARAMETERS) == 100


def parameters_for(kernel_id):
    """Default acceptance is the 100-case suite; env opt-in restores the 300-case suite."""
    import os

    if os.environ.get("FLASHINFER_QLI_FULL_CASES") == "1":
        return CASE_PARAMETERS
    return DEFAULT_CASE_PARAMETERS


# indices and candidates are exact; values follow the 5% relative tolerance.
TOLERANCES = ((0, 0), (0.05, 0.05), (0, 0), (0, 0))


# ---------------------------------------------------------------- references


def _unpack_fp4(torch, data_u8):
    """packed bytes [..., 64] -> fp32 values [..., 128]; low nibble is even."""
    u = data_u8.to(torch.int64)
    lo, hi = u & 0xF, u >> 4
    table = _E2M1.to(device=data_u8.device, dtype=torch.float32)
    values = [table[n & 7] * (1.0 - 2.0 * ((n >> 3) & 1).float()) for n in (lo, hi)]
    return torch.stack(values, dim=-1).reshape(*data_u8.shape[:-1], data_u8.shape[-1] * 2)


def _dequant(torch, data_u8, scale_u8):
    values = _unpack_fp4(torch, data_u8).reshape(*data_u8.shape[:-1], 4, 32)
    factors = torch.pow(torch.tensor(2.0), scale_u8.float() - 127.0).unsqueeze(-1)
    return (values * factors).reshape(*data_u8.shape[:-1], 128)


def _effective_context_np(np, raw_ctx, ids, kvlen):
    """Validate and return per-row visible lengths under the contract.

    Every value must lie in ``[0, kvlen]`` and in each contiguous equal-id
    request run no row may exceed the last row, which is the request's KV upper
    bound (earlier rows may be non-monotone).
    """
    ctx = np.asarray(raw_ctx, dtype=np.int64).reshape(-1)
    ids_np = np.asarray(ids).reshape(-1)
    if ctx.shape != ids_np.shape:
        raise ValueError("context_lens and indices must have the same length")
    if np.any(ctx < 0) or np.any(ctx > int(kvlen)):
        raise ValueError("context_lens entries must lie in [0, kvlen]")
    for begin, end in _run_spans(ids_np):
        if end - begin > 1 and np.any(ctx[begin : end - 1] > ctx[end - 1]):
            raise ValueError("context_lens within each request run must not exceed the last row")
    return ctx.copy()


def _effective_context_torch(torch, context_lens, indices, kvlen):
    ctx = context_lens.detach().cpu().reshape(-1).to(torch.int64)
    ids = indices.detach().cpu().reshape(-1).tolist()
    if bool((ctx < 0).any()) or bool((ctx > int(kvlen)).any()):
        raise ValueError("context_lens entries must lie in [0, kvlen]")
    rows = ctx.numel()
    start = 0
    while start < rows:
        end = start + 1
        while end < rows and ids[end] == ids[start]:
            end += 1
        if end - start > 1 and bool((ctx[start : end - 1] > ctx[end - 1]).any()):
            raise ValueError("context_lens within each request run must not exceed the last row")
        start = end
    return ctx.clone()


def _compact_len(torch, clamped):
    tail = (clamped - 1) % _CANDIDATE_BLOCK + 1
    return torch.where(
        clamped <= _COMPACT_COVER,
        clamped,
        torch.full_like(clamped, _COMPACT_COVER - _CANDIDATE_BLOCK) + tail,
    )


def golden(
    torch,
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    indices,
    *,
    topk=512,
    return_value=True,
    kvlen,
):
    """Independent CPU reference for QLI token/block selection and compact lengths.

    Per-head MXFP4 dot products are accumulated in fp32, ReLU'd and rounded to
    bfloat16; the 32-head weighted reduction in the reference is a sequential
    BF16 FMA chain (the hardware reports BF16 accumulation-order differences
    within the ``values`` tolerance).  Each row's visible length is its
    ``context_lens`` entry; the contract requires entries in ``[0, kvlen]``, no
    row within a request run exceeding its last row (earlier rows may be
    non-monotone), and valid physical page ids in ``[0, P)`` for every accessed
    page-table entry.
    """
    q_data, q_sf = q
    q_data = q_data.detach().cpu()
    q_sf = q_sf.detach().cpu()
    weights = weights.detach().cpu()
    context_lens = context_lens.detach().cpu().reshape(-1)
    block_table = block_table.detach().cpu()
    indices = indices.detach().cpu().reshape(-1)
    kv_cache = kv_cache.detach().cpu()

    rows = context_lens.shape[0]
    page_kv = kv_cache.shape[1]
    pages = kv_cache.shape[0]
    page_bytes = page_kv * 68
    flat = torch.as_strided(kv_cache, (pages, page_bytes), (kv_cache.stride(0), 1))
    visible_lens = _effective_context_torch(torch, context_lens, indices, kvlen)

    ids = indices.tolist()
    run_starts = [0]
    for row in range(1, rows):
        if ids[row] != ids[row - 1]:
            run_starts.append(row)
    run_starts.append(rows)

    out_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    out_values = torch.full((rows, topk), float("-inf"), dtype=torch.bfloat16) if return_value else None
    out_candidates = torch.full((rows, _CANDIDATE_CAPACITY), -1, dtype=torch.int32)
    out_compact = _compact_len(torch, visible_lens).to(torch.int32)

    for begin, end in zip(run_starts[:-1], run_starts[1:]):
        max_visible = int(visible_lens[end - 1])
        if max_visible <= 0:
            continue
        table_row = begin
        needed_pages = (max_visible + page_kv - 1) // page_kv
        table = block_table[table_row, :needed_pages].to(torch.int64)
        if bool((table < 0).any()) or bool((table >= pages).any()):
            raise ValueError("block_table entries accessed by visibility must lie in [0, P)")
        page_rows = flat[table]
        data = page_rows[:, : page_kv * 64].reshape(-1, 64)
        scale = page_rows[:, page_kv * 64 :].reshape(-1, 4)
        keys = _dequant(torch, data, scale)[:max_visible]

        for row in range(begin, end):
            visible = int(visible_lens[row])
            if visible <= 0:
                continue
            q_row = _dequant(
                torch,
                q_data[row].view(torch.uint8).reshape(32, 64),
                q_sf[row].view(torch.uint8).reshape(32, 4),
            )
            dots = torch.relu(q_row @ keys[:visible].T).to(torch.bfloat16)
            w_row = weights[row].to(torch.bfloat16)
            acc = torch.zeros((visible,), dtype=torch.bfloat16)
            for head in range(32):
                acc = (acc.float() + dots[head].float() * w_row[head].float()).to(torch.bfloat16)

            take = min(visible, topk)
            chosen = torch.argsort(acc.float(), descending=True, stable=True)[:take]
            chosen = chosen.sort().values
            out_indices[row, :take] = chosen.to(torch.int32)
            if out_values is not None:
                out_values[row, :take] = acc[chosen]

            valid_blocks = (visible + _CANDIDATE_BLOCK - 1) // _CANDIDATE_BLOCK
            padded = torch.full((valid_blocks * _CANDIDATE_BLOCK,), float("-inf"), dtype=torch.float32)
            padded[:visible] = acc.float()
            blocks = padded.reshape(valid_blocks, _CANDIDATE_BLOCK)
            priorities = blocks.max(dim=1).values.clamp(max=_BF16_MAX).to(torch.bfloat16).float()
            priorities[valid_blocks - 1] = float("inf")
            count = min(valid_blocks, _CANDIDATE_CAPACITY)
            selected = torch.argsort(priorities, descending=True, stable=True)[:count]
            selected = selected.sort().values
            out_candidates[row, :count] = selected.to(torch.int32)

    return out_indices, out_values, out_candidates, out_compact


def _unique_scores_np(np):
    """Descending exact BF16 token scores for logical positions 0..20479.

    Position ``t`` has exponent field ``240 - t // 128`` and mantissa
    ``127 - t % 128``.  Every value is a distinct normalized BF16 value and the
    sequence is strictly decreasing, so any token or block cutoff within this
    prefix is tie-free.
    """
    cached = getattr(_unique_scores_np, "_cache", None)
    if cached is None:
        t = np.arange(_UNIQUE_TOKENS, dtype=np.int64)
        exp = (_UNIQUE_EXP_HI - t // 128).astype(np.uint32)
        mant = (127 - (t % 128)).astype(np.uint32)
        bits = ((exp << 7) | mant).astype(np.uint32)
        cached = (bits << 16).view(np.float32).copy()
        _unique_scores_np._cache = cached
    return cached


def _golden_candidates_np(np, ctx):
    """Exact candidate block IDs for the strictly descending structured scores."""
    out = np.full(_CANDIDATE_CAPACITY, -1, dtype=np.int32)
    if ctx <= 0:
        return out
    valid_blocks = (ctx + _CANDIDATE_BLOCK - 1) // _CANDIDATE_BLOCK
    if valid_blocks <= _CANDIDATE_CAPACITY:
        out[:valid_blocks] = np.arange(valid_blocks, dtype=np.int32)
        return out

    last = valid_blocks - 1
    prefix = min(valid_blocks, _UNIQUE_BLOCKS)
    chosen_parts = [np.array([last], dtype=np.int64)]
    need = _CANDIDATE_CAPACITY - 1

    def collect(start, stop):
        nonlocal need
        if need <= 0 or start >= stop:
            return
        if start <= last < stop:
            spans = ((start, last), (last + 1, stop))
        else:
            spans = ((start, stop),)
        for a, b in spans:
            if need <= 0:
                break
            take = min(need, b - a)
            if take > 0:
                chosen_parts.append(np.arange(a, a + take, dtype=np.int64))
                need -= take

    collect(0, prefix)
    if need > 0:
        raise RuntimeError("structured fixture ran out of distinct block priorities")

    selected = np.concatenate(chosen_parts)
    selected.sort()
    out[:] = selected.astype(np.int32)
    return out


def _golden_row_np(np, ctx, topk, return_value):
    """Exact token/block outputs for one row of the structured fixture.

    Logical positions ``0..min(ctx, 20480)-1`` have strictly descending distinct
    positive BF16 logits (see ``_unique_scores_np``); later positions score 0.
    The top-``topk`` token cutoff therefore falls inside the distinct prefix
    whenever more than ``topk`` tokens are visible, and ties never determine a
    cutoff.
    """
    scores = _unique_scores_np(np)
    out_idx = np.full(topk, -1, dtype=np.int32)
    out_val = np.full(topk, -np.inf, dtype=np.float32) if return_value else None
    if ctx <= 0:
        return out_idx, out_val, _golden_candidates_np(np, ctx)

    limit = min(int(ctx), _UNIQUE_TOKENS)
    take = min(topk, limit)
    if take > 0:
        selected = np.arange(take, dtype=np.int64)
        out_idx[:take] = selected.astype(np.int32)
        if return_value:
            out_val[:take] = scores[selected]
    return out_idx, out_val, _golden_candidates_np(np, ctx)


def _structured_golden(torch, *, raw_ctx, ids, kvlen, topk, return_value):
    """CPU oracle for the strictly descending exact-score fixture."""
    import numpy as np

    ctx = _effective_context_np(np, raw_ctx, ids, kvlen)
    rows = ctx.shape[0]
    tail = (ctx - 1) % _CANDIDATE_BLOCK + 1
    compact = np.where(ctx <= _COMPACT_COVER, ctx, _COMPACT_COVER - _CANDIDATE_BLOCK + tail).astype(np.int32)

    out_idx = np.full((rows, topk), -1, dtype=np.int32)
    out_val = np.full((rows, topk), -np.inf, dtype=np.float32) if return_value else None
    out_cand = np.full((rows, _CANDIDATE_CAPACITY), -1, dtype=np.int32)

    groups = {}
    for row in range(rows):
        groups.setdefault(int(ctx[row]), []).append(row)
    for c, row_list in groups.items():
        t_idx, t_val, t_cand = _golden_row_np(np, c, topk, return_value)
        rows_np = np.asarray(row_list, dtype=np.int64)
        out_idx[rows_np] = t_idx[None, :]
        out_cand[rows_np] = t_cand[None, :]
        if return_value:
            out_val[rows_np] = t_val[None, :]

    idx_t = torch.from_numpy(out_idx)
    val_t = torch.from_numpy(out_val).to(torch.bfloat16) if return_value else None
    cand_t = torch.from_numpy(out_cand)
    compact_t = torch.from_numpy(compact)
    return idx_t, val_t, cand_t, compact_t


# ---------------------------------------------------------------- case helpers


def _build_ids(rows, group, rng):
    import numpy as np

    if group == "single":
        return np.zeros(rows, dtype=np.int32)
    if group == "aligned":
        return (np.arange(rows, dtype=np.int64) // 6 % _MAX_REQ).astype(np.int32)
    lengths = []
    total = 0
    while total < rows:
        if group == "ragged":
            ln = int(rng.randint(1, 13))
        elif group == "longrun":
            ln = int(rng.choice([12, 18, 24]))
        else:
            raise ValueError(group)
        lengths.append(ln)
        total += ln
    ids = []
    for rid, ln in enumerate(lengths):
        take = min(ln, rows - len(ids))
        ids.extend([rid % _MAX_REQ] * take)
        if len(ids) == rows:
            break
    return np.asarray(ids, dtype=np.int32)


def _run_spans(ids):
    spans = []
    start = 0
    while start < len(ids):
        end = start + 1
        while end < len(ids) and ids[end] == ids[start]:
            end += 1
        spans.append((start, end))
        start = end
    return spans


def _nondecreasing_run_values(rng, length, base, preferred=(), low=0):
    """Non-decreasing per-row values ending at ``base`` (the request KV bound)."""
    import numpy as np

    if length <= 0:
        return np.empty((0,), dtype=np.int64)
    if length == 1:
        return np.asarray([base], dtype=np.int64)
    pool = sorted(set(int(v) for v in preferred if low <= int(v) <= base))
    if len(pool) > length - 1:
        pick = sorted(rng.choice(len(pool), size=length - 1, replace=False).tolist())
        vals = [pool[i] for i in pick]
    else:
        vals = list(pool)
        lo_r = int(min(low, base))
        hi_r = int(base)
        while len(vals) < length - 1:
            vals.append(int(rng.randint(lo_r, hi_r + 1)))
        vals.sort()
    vals.append(int(base))
    return np.asarray(vals, dtype=np.int64)


def _make_raw_context(rows, kvlen, pattern, ids, rng):
    import numpy as np

    if pattern == "full":
        return np.full((rows,), kvlen, dtype=np.int32)
    runs = _run_spans(ids)
    raw = np.empty((rows,), dtype=np.int64)
    if pattern == "causal":
        for begin, end in runs:
            length = end - begin
            base = int(rng.randint(kvlen // 2, kvlen + 1))
            for j in range(length):
                raw[begin + j] = max(0, base - (length - 1 - j))
        return raw.astype(np.int32)
    if pattern in ("ragged", "short", "tiny"):
        if pattern == "ragged":
            cap = kvlen
        elif pattern == "short":
            cap = min(kvlen, 20480)
        else:
            cap = min(kvlen, 512)
        for begin, end in runs:
            base = int(rng.randint(0, cap + 1))
            raw[begin:end] = _nondecreasing_run_values(rng, end - begin, base, low=0)
        return raw.astype(np.int32)
    if pattern == "zeromix":
        boundary = sorted(set(min(v, kvlen) for v in (0, 1, 7, 8, 9, 16383, 16384, 16385, kvlen // 2 + 3, kvlen)))
        for run_i, (begin, end) in enumerate(runs):
            base = boundary[-1] if run_i == 0 else boundary[int(rng.randint(0, len(boundary)))]
            raw[begin:end] = _nondecreasing_run_values(rng, end - begin, base, preferred=boundary, low=0)
        return raw.astype(np.int32)
    if pattern == "boundary":
        boundary = sorted(
            set(
                min(v, kvlen)
                for v in (
                    0,
                    1,
                    7,
                    8,
                    9,
                    8191,
                    8192,
                    16383,
                    16384,
                    16385,
                    kvlen // 2 + 3,
                    kvlen - 1,
                    kvlen,
                )
            )
        )
        boundary = [v for v in boundary if v >= 0]
        for run_i, (begin, end) in enumerate(runs):
            base = boundary[-1] if run_i == 0 else boundary[int(rng.randint(0, len(boundary)))]
            raw[begin:end] = _nondecreasing_run_values(rng, end - begin, base, preferred=boundary, low=0)
        return raw.astype(np.int32)
    if pattern == "compact_edge":
        edge = sorted(
            set(
                min(v, kvlen)
                for v in (
                    0,
                    1,
                    7,
                    8,
                    9,
                    8191,
                    8192,
                    16383,
                    16384,
                    16385,
                    16391,
                    16392,
                    16399,
                    16400,
                    kvlen,
                    kvlen - 1,
                )
            )
        )
        for i in range(rows):
            raw[i] = edge[min(i, len(edge) - 1)]
        return raw.astype(np.int32)
    raise ValueError(pattern)


def _ids_and_context(torch, *, rows, kvlen, group, pattern, seed, request_runs, context_lens):
    import numpy as np

    if group is not None:
        ids = _build_ids(rows, group, np.random.RandomState(seed + 101))
    else:
        if request_runs is None:
            if context_lens is not None:
                request_runs = (rows,)
            else:
                request_runs = (rows,)
        ids_list = []
        for request, count in enumerate(request_runs):
            ids_list.extend([request] * count)
        ids = np.asarray(ids_list, dtype=np.int32)
        if len(ids) != rows:
            raise ValueError("request_runs must sum to the number of rows")
    if context_lens is not None:
        if len(context_lens) != rows:
            raise ValueError("context_lens must have one entry per query row")
        raw_ctx = np.asarray(context_lens, dtype=np.int32)
    elif pattern is not None:
        raw_ctx = _make_raw_context(rows, kvlen, pattern, ids, np.random.RandomState(seed + 202))
    else:
        raw_ctx = np.full((rows,), kvlen, dtype=np.int32)
    return ids, raw_ctx


_POOL_CACHE = {}
_POOL_CACHE_LOCK = Lock()


def _get_pool(torch, device, page_kv, kvlen):
    """Shared structured physical KV pool (two page layouts) on the NPU.

    Logical token ``t < 20480`` has exact BF16 logit equal to
    ``(128 + 127 - t % 128) * 2^(240 - t // 128 - 134)``; the score is computed
    by making query head 0 read 128 KV nibbles whose integer sum is the target
    significand and whose four E8M0 scale bytes encode the target exponent.
    Tokens at ``t >= 20480`` are zero.
    """
    key = (str(device), page_kv, kvlen)
    entry = _POOL_CACHE.get(key)
    if entry is not None:
        return entry
    with _POOL_CACHE_LOCK:
        entry = _POOL_CACHE.get(key)
        if entry is not None:
            return entry
        entry = _build_pool(torch, device, page_kv, kvlen)
        _POOL_CACHE[key] = entry
        return entry


def _build_pool(torch, device, page_kv, kvlen):
    import numpy as np

    # One 128-token exponent band: V = 255 - r for r = 0..127.
    r = np.arange(128, dtype=np.int64)
    v = 255 - r
    n6, rem = v // 6, v % 6
    nib = np.zeros((128, 128), dtype=np.uint8)
    nib[:, :42] = np.where(np.arange(42)[None, :] < n6[:, None], 7, 0).astype(np.uint8)
    nib[:, 42] = np.where((rem & 4) != 0, 6, 0).astype(np.uint8)
    nib[:, 43] = np.where((rem & 2) != 0, 4, 0).astype(np.uint8)
    nib[:, 44] = np.where((rem & 1) != 0, 2, 0).astype(np.uint8)
    patterns128 = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)

    n_unique = min(kvlen, _UNIQUE_TOKENS)
    patterns = np.zeros((kvlen, 64), dtype=np.uint8)
    patterns[:n_unique] = np.tile(patterns128, (_UNIQUE_TOKENS // 128, 1))[:n_unique]
    scale = np.full((kvlen, 4), 127, dtype=np.uint8)
    band = np.arange(n_unique, dtype=np.int64) // 128
    scale[:n_unique] = (233 - band).astype(np.uint8)[:, None]

    pages_per_request = kvlen // page_kv
    logical_np = np.concatenate(
        (
            patterns.reshape(pages_per_request, page_kv * 64),
            scale.reshape(pages_per_request, page_kv * 4),
        ),
        axis=1,
    )
    logical = torch.from_numpy(logical_np)
    generator = torch.Generator().manual_seed(900000 + kvlen + page_kv)
    table1 = torch.randperm(pages_per_request, generator=generator, dtype=torch.int32)
    order = torch.empty(pages_per_request, dtype=torch.long)
    order[table1.long()] = torch.arange(pages_per_request, dtype=torch.long)
    physical1 = logical[order]
    table0 = torch.arange(pages_per_request, dtype=torch.int32)
    storage = torch.cat((logical, physical1), dim=0).to(device).contiguous()
    base = storage.view(2 * pages_per_request, page_kv, 1, 68)
    tables = (
        torch.stack(
            (
                table0,
                table1 + pages_per_request,
            )
        )
        .to(torch.int32)
        .to(device)
    )
    return {"kv": base, "tables": tables}


def sample(
    torch,
    torch_npu,
    *,
    page_kv,
    kvlen,
    topk=512,
    return_value=True,
    request_runs=None,
    context_lens=None,
    seed=0,
    padded=False,
    rows=None,
    group=None,
    pattern=None,
    pad=None,
    repeat_meta=False,
    fixture=None,
    case_id=None,
    category=None,
    note=None,
    suite=None,
):
    """Build deterministic NPU inputs, options and exact CPU expected outputs.

    Structured MXFP4 inputs give exact distinct descending BF16 token scores for
    logical positions 0..20479 (realized by one query head reading integer
    nibble sums with E8M0 scale bytes); later positions score 0.  Every BF16
    reduction is exact, token and block cutoffs are tie-free, all
    ``context_lens`` entries lie in ``[0, kvlen]`` and in each request run no
    row exceeds the last row (earlier rows may be non-monotone), and all
    page-table entries are valid physical pages.  ``fixture="mxfp4"`` replaces
    the structured scores with a seeded full MXFP4 random fixture compared
    against :func:`golden`.
    """
    import numpy as np

    if rows is None:
        if request_runs is not None:
            rows = sum(request_runs)
        elif context_lens is not None:
            rows = len(context_lens)
        else:
            rows = sum(request_runs or (6,))
    rows = int(rows)
    ids, raw_ctx = _ids_and_context(
        torch,
        rows=rows,
        kvlen=kvlen,
        group=group,
        pattern=pattern,
        seed=seed,
        request_runs=request_runs,
        context_lens=context_lens,
    )

    device = torch.device("npu", torch.npu.current_device())
    pages_per_request = kvlen // page_kv
    if fixture == "mxfp4":
        # Self-contained random MXFP4 fixture: all 32 heads carry data, q_sf
        # and KV scales vary, weights vary, and signed/negative nibbles occur.
        # Cap visibility at topk so every visible token is selected: BF16
        # accumulation-order differences stay within the ``values`` tolerance
        # without changing exact indices/candidates (full-set selection).
        raw_ctx = np.minimum(raw_ctx, topk).astype(np.int32)
        gen = torch.Generator().manual_seed(int(seed) + 7919)
        q_data_cpu = torch.randint(0, 256, (rows, 1, 32, 64), generator=gen, dtype=torch.uint8).view(torch.int8)
        q_sf_cpu = torch.randint(124, 131, (rows, 1, 32, 4), generator=gen, dtype=torch.uint8).view(torch.int16)
        # Positive varying weights keep the 32-head BF16 reduction away from
        # catastrophic cancellation while still exercising every head weight.
        weights_cpu = (torch.rand((rows, 32), generator=gen, dtype=torch.float32) * 1.5 + 0.25).to(torch.bfloat16)
        data = torch.randint(0, 256, (pages_per_request, page_kv * 64), generator=gen, dtype=torch.uint8)
        scale = torch.randint(124, 131, (pages_per_request, page_kv * 4), generator=gen, dtype=torch.uint8)
        kv_flat = torch.cat((data, scale), dim=1).contiguous()
        kv_cpu = kv_flat.reshape(pages_per_request, page_kv, 1, 68)
        table_rows = []
        cursor = 0
        while cursor < rows:
            end = cursor + 1
            while end < rows and ids[end] == ids[cursor]:
                end += 1
            perm = torch.randperm(pages_per_request, generator=gen, dtype=torch.int32).numpy()
            table_rows.append(np.tile(perm, (end - cursor, 1)))
            cursor = end
        block_table_cpu = torch.from_numpy(np.concatenate(table_rows, axis=0).astype(np.int32)).contiguous()
        q_data_npu = q_data_cpu.to(device)
        q_sf_npu = q_sf_cpu.to(device)
        weights_npu = weights_cpu.to(device)
        kv_npu = kv_cpu.to(device)
        block_table_npu = block_table_cpu.to(device)
        indices_npu = torch.from_numpy(ids.astype(np.int32)).to(device)
        context_npu = torch.from_numpy(raw_ctx.astype(np.int32)).to(device)
        expected = golden(
            torch,
            (q_data_cpu, q_sf_cpu),
            kv_cpu,
            weights_cpu,
            torch.from_numpy(raw_ctx.astype(np.int32)),
            block_table_cpu,
            torch.from_numpy(ids.astype(np.int32)),
            topk=topk,
            return_value=return_value,
            kvlen=kvlen,
        )
    else:
        pool = _get_pool(torch, device, page_kv, kvlen)
        tables = pool["tables"]

        # Each contiguous request run gets one page layout; all rows in a run
        # share the same block_table row.  Two independent layouts are exercised.
        run_of_row = np.empty(rows, dtype=np.int64)
        run_start = 0
        run_index = 0
        while run_start < rows:
            run_end = run_start + 1
            while run_end < rows and ids[run_end] == ids[run_start]:
                run_end += 1
            run_of_row[run_start:run_end] = run_index
            run_index += 1
            run_start = run_end
        copy_of_row = ((run_of_row + int(seed)) & 1).astype(np.int64)
        copy_t = torch.from_numpy(copy_of_row).to(device)
        block_table_npu = tables[copy_t].contiguous()

        page_bytes = page_kv * 68
        base_kv = pool["kv"]
        effective_pad = pad if pad is not None else (64 if padded else None)
        if effective_pad:
            total_pages = 2 * pages_per_request
            storage = torch.zeros(
                (total_pages * (page_bytes + effective_pad),),
                dtype=torch.uint8,
                device=device,
            )
            kv_npu = torch.as_strided(
                storage,
                (total_pages, page_kv, 1, 68),
                (page_bytes + effective_pad, 68, 68, 1),
            )
            kv_npu.copy_(base_kv)
        else:
            kv_npu = base_kv

        q_bytes = torch.zeros((1, 1, 32, 64), dtype=torch.uint8)
        q_bytes[0, 0, 0, :] = 0x22  # head 0 reads all 128 KV elements with weight 1.0
        q_data_cpu = q_bytes.expand(rows, 1, 32, 64).contiguous().view(torch.int8)
        q_sf_cpu = torch.full((rows, 1, 32, 4), 127, dtype=torch.uint8).view(torch.int16)
        weights_cpu = torch.ones((rows, 32), dtype=torch.bfloat16)
        q_data_npu = q_data_cpu.to(device)
        q_sf_npu = q_sf_cpu.to(device)
        weights_npu = weights_cpu.to(device)
        indices_npu = torch.from_numpy(ids.astype(np.int32)).to(device)
        context_npu = torch.from_numpy(raw_ctx.astype(np.int32)).to(device)

        expected = _structured_golden(
            torch,
            raw_ctx=raw_ctx,
            ids=ids,
            kvlen=kvlen,
            topk=topk,
            return_value=return_value,
        )

    from flashinfer.operators.models.deepseek_v4_1.quant_lightning_indexer.entry import (
        quant_lightning_indexer as _op,
        quant_lightning_indexer_metadata,
    )

    if repeat_meta:
        ctx_holder = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
        meta_a = quant_lightning_indexer_metadata(ctx_holder, block_table_npu, indices_npu, page_kv, torch.int8, kvlen)
        _op(
            (q_data_npu, q_sf_npu),
            kv_npu,
            weights_npu,
            meta_a,
            topk=topk,
            return_value=True,
        )
        ctx_holder.copy_(context_npu)
        metadata = quant_lightning_indexer_metadata(
            ctx_holder, block_table_npu, indices_npu, page_kv, torch.int8, kvlen
        )
        if metadata is not meta_a:
            raise AssertionError("metadata fast path did not reuse the metadata object")
    else:
        metadata = quant_lightning_indexer_metadata(
            context_npu, block_table_npu, indices_npu, page_kv, torch.int8, kvlen
        )

    args = ((q_data_npu, q_sf_npu), kv_npu, weights_npu, metadata)
    options = dict(topk=topk, return_value=return_value)
    return args, options, expected
