import pytest
from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import PLAN_WORDS, STATUS_SHAPE
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import (
    FAST_VERSION,
    LEGACY_CORE_SLOTS,
    TILED_VERSION,
)
from tests.operators.conftest import check_public_case, public_cases
from tests.operators.models.hy_v4.pool_key_indexer._support import assert_q6_header, general_version, prefill_version

OP = 'hy_v4.pool_key_indexer'
pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc('Ascend950')]


@pytest.mark.parametrize('bad', [[1, 0, 2, 3, 4, -1], [0, 1, 2, 4, 3, -1], [0, 1, 2, 3, -1, 4]])
def test_invalid_pool_structure(bad):
    import torch
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output

    with pytest.raises(AssertionError):
        canonicalize_output(0, torch.tensor([bad]), torch.tensor([[0, 1, 2, 3, 4, -1]]))


@pytest.mark.parametrize('pattern', ['equal', 'increasing', 'decreasing', 'negative', 'boundary'])
def test_cross_window_cutoff(npu_runtime, aot_runtime, pattern):
    import flashinfer
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import round_key

    torch, _ = npu_runtime
    pools, rows = 3 * 9216 + 4097, 256
    ids = torch.arange(pools, dtype=torch.float32)
    scale = {
        'equal': torch.ones_like(ids),
        'increasing': ids,
        'decreasing': -ids,
        'negative': ids - pools,
        'boundary': ((ids % 9216) < 512).float(),
    }[pattern]
    q = torch.ones(1, rows, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, pools, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16, 2048, 4, torch.tensor([3]).npu(), max_seqlen_q=rows, max_seqlen_k=pools
    )
    result = flashinfer.hy_v4.pool_key_indexer(q, k, w, w, scale.view(1, pools, 1).npu(), 2048, 4, plan)[0].cpu()[0]
    scores = round_key(torch, scale * 2048)
    for row in range(rows):
        pos = pools * 4 + 3 - rows + row
        best = scores[: pos // 4].argsort(descending=True, stable=True)[:511]
        expected = (best[:, None] * 4 + torch.arange(4)).flatten()
        assert torch.equal(result[row, :2044].sort().values, expected.sort().values)
        last = pos // 4 * 4 + torch.arange(4)
        assert torch.equal(result[row, 2044:], torch.where(last <= pos, last, -1))


@pytest.mark.parametrize('batch', [8, 16])
@pytest.mark.parametrize('page', range(16, 1025, 16))
def test_decode_page_sweep(npu_runtime, aot_runtime, pki_core_groups, batch, page):
    import flashinfer
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import golden
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status

    torch, _ = npu_runtime
    rng = torch.Generator().manual_seed(950 + page)
    lengths = torch.tensor([511, 513, 2048, 4097, 8192, 32768, 33231, 33282] * (batch // 8))
    width = (33282 + page - 1) // page
    table = torch.stack([torch.randperm(width, generator=rng, dtype=torch.int32) for _ in range(batch)])
    q = torch.randint(-4, 5, (batch, 6, 16, 128), generator=rng).to(torch.float8_e4m3fn)
    k = torch.randint(-4, 5, (width, page, 1, 128), generator=rng).to(q.dtype)
    w = torch.randint(1, 9, q.shape[:-1], generator=rng).float()
    ks = torch.randint(1, 5, k.shape[:-1], generator=rng).float() / 4
    tail = torch.arange(batch) % 4
    expected, _ = golden(torch, q, k, w, tail, w, ks, lengths, table)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16, 2048, 4, tail.npu(), seqused_k=lengths.npu(), max_seqlen_q=6, layout_k='PA_BBND'
    )
    assert_q6_header(plan.cpu(), batch, int(lengths.max()), pki_core_groups)
    with validation_status(plan.new_empty(STATUS_SHAPE)) as status:
        out, _ = flashinfer.hy_v4.pool_key_indexer(
            q.npu(), k.npu(), w.npu(), w.npu(), ks.npu(), 2048, 4, plan, block_table=table.npu()
        )
    check_status(status)
    actual = out.cpu()
    assert torch.equal(actual[..., -4:], expected[..., -4:])
    assert torch.equal(actual.eq(-1), expected.eq(-1))
    assert torch.equal(actual.sort().values, expected.sort().values)


@pytest.mark.parametrize('rows', [3488, 2256, 1008, 1824])
@pytest.mark.parametrize('pools', [2048, 3072, 4096, 5120, 6144, 6657, 8705, 32768, 33231, 33282])
def test_dynamic_prefill_model(npu_runtime, aot_runtime, pki_core_groups, rows, pools):
    import flashinfer

    torch, _ = npu_runtime
    q = torch.ones(1, rows, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, pools, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    ks = torch.ones(k.shape[:-1], device='npu')
    tail = torch.tensor([3], device='npu')
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail, max_seqlen_q=rows, max_seqlen_k=pools)
    assert plan[:4].tolist() == [prefill_version(pki_core_groups), 0, pki_core_groups, 1] and plan[10].item() == rows
    actual = flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan)[0].cpu()[0]
    assert (actual[:, :2044].sort().values == torch.arange(2044)).all()
    pos = 4 * pools + 3 - rows + torch.arange(rows)[:, None]
    last = pos // 4 * 4 + torch.arange(4)
    assert torch.equal(actual[:, 2044:], torch.where(last <= pos, last, -1))


@pytest.mark.parametrize('pools', [8192, 32768])
def test_fast_prefill_bsnd_q32768(npu_runtime, aot_runtime, pki_core_groups, pools):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, golden
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden as plan_golden

    torch, _ = npu_runtime
    rows = 32768
    tail = torch.zeros(1, dtype=torch.int32)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail.npu(), max_seqlen_q=rows, max_seqlen_k=pools)
    words = plan.cpu()
    expected_plan = plan_golden(torch, torch.tensor([[rows, pools, 0]]), pools, core_groups=pki_core_groups)
    torch.testing.assert_close(words, expected_plan, rtol=0, atol=0)
    if pki_core_groups == 28:
        assert words[:5].tolist() == [TILED_VERSION, 0, 28, 1, 4096] and words[12].item() == 8
        assert not words[24:2064].any()  # No v6 prefixes/tasks on the fallback.
    elif pki_core_groups == LEGACY_CORE_SLOTS:
        assert words[:5].tolist() == [FAST_VERSION, 0, LEGACY_CORE_SLOTS, 1, 256] and words[12].item() == 128

    # Small integers keep FP8 dots and weighted sums exact while varying winners by row.
    rng = torch.Generator().manual_seed(950)
    q = torch.randint(-3, 4, (1, rows, 16, 128), generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)
    k = torch.randint(-3, 4, (1, pools, 1, 128), generator=rng, dtype=torch.int8).to(q.dtype)
    w = torch.randint(1, 5, q.shape[:-1], generator=rng).float()
    ks = torch.ones(k.shape[:-1])
    with validation_status(plan.new_full(STATUS_SHAPE, -1)) as status:
        out, values = flashinfer.hy_v4.pool_key_indexer(q.npu(), k.npu(), w.npu(), w.npu(), ks.npu(), 2048, 4, plan)
    check_status(status)
    assert not status.cpu().any()
    assert out.shape == (1, rows, 2048) and out.dtype == torch.int32 and values.numel() == 0

    # Check the final slot on every row, including padding before the history fills up.
    pos = 4 * pools - rows + torch.arange(rows)[:, None]
    last = pos // 4 * 4 + torch.arange(4)
    assert torch.equal(out[0, :, -4:].cpu(), torch.where((pos >= 2044) & (last <= pos), last, -1))
    seam = 8 * pki_core_groups
    ids = {0, 3, 4, 7, 8, seam - 1, seam, 2043, 2044, 2047, 2048, 8191, 8192, 16383, 16384, 24575, 24576, 32760, 32767}
    ids = torch.tensor(sorted(ids))
    expected, _ = golden(torch, q, k, w, tail, w, ks, row_ids=ids)
    canonicalize_output(0, out.index_select(1, ids.npu()).cpu(), expected)


@pytest.mark.parametrize('batch', [8, 16])
@pytest.mark.parametrize('page', [16, 128])
@pytest.mark.parametrize('pools', [32768, 33231, 33282])
def test_decode_longkv(npu_runtime, aot_runtime, pki_core_groups, batch, page, pools):
    import flashinfer
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import golden

    torch, _ = npu_runtime
    rng = torch.Generator().manual_seed(33231)
    width = (pools + page - 1) // page
    # Share physical pages but permute their logical order independently per request.
    table = torch.stack([torch.randperm(width, generator=rng, dtype=torch.int32) for _ in range(batch)])
    q = torch.randint(-4, 5, (batch, 6, 16, 128), generator=rng).to(torch.float8_e4m3fn)
    k = torch.randint(-4, 5, (width, page, 1, 128), generator=rng).to(q.dtype)
    w = torch.randint(1, 9, q.shape[:-1], generator=rng).float()
    qs = torch.randint(1, 5, w.shape, generator=rng).float() / 4
    ks = torch.randint(1, 5, k.shape[:-1], generator=rng).float() / 4
    tail = torch.arange(batch, dtype=torch.int32) % 4
    lengths = torch.full((batch,), pools, dtype=torch.int32)
    expected, _ = golden(torch, q, k, w, tail, qs, ks, lengths, table)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16, 2048, 4, tail.npu(), seqused_k=lengths.npu(), max_seqlen_q=6, max_seqlen_k=pools, layout_k='PA_BBND'
    )
    assert_q6_header(plan.cpu(), batch, pools, pki_core_groups)
    result, _ = flashinfer.hy_v4.pool_key_indexer(
        q.npu(), k.npu(), w.npu(), qs.npu(), ks.npu(), 2048, 4, plan, block_table=table.npu()
    )
    actual = result.cpu()
    assert actual.dtype == torch.int32 and actual.shape == (batch, 6, 2048)
    assert torch.equal(actual[..., -4:], expected[..., -4:])
    assert torch.equal(actual.sort().values, expected.sort().values)
    for b, residual in enumerate(tail.tolist()):
        end = 4 * pools + residual
        assert actual[b, -1, 2044 : 2044 + (residual or 4)].tolist() == list(range(end - (residual or 4), end))


def _check_fast_pa_plan(words, sizes, tails, cores):
    batch = len(sizes)
    assert_q6_header(words, batch, max(sizes), cores)
    # This matrix exercises B8 and B16 only above the legacy limit.
    direct = words[14].item() != 0
    assert words[2064 if direct else 113] == max(sizes) + 1
    if direct:
        # The core walks requests in steps of C without a task table, even for PA B1.
        assert not words[16 + 8 * batch : 2064].any() and not words[2065:].any()
        return

    tasks = words[128:384].view(LEGACY_CORE_SLOTS, 8)
    for b, (pools, tail) in enumerate(zip(sizes, tails, strict=True)):
        stride = max(128, (pools + 511) // 512 * 128)
        first_history = (4 * pools + tail - 6) // 4
        parts = 4 if first_history - 3 * stride >= 511 else 1
        slots = tasks[4 * b : 4 * b + 4]
        assert slots[:parts, :3].tolist() == [[b, 0, stride]] * parts  # request, raw, stride
        assert slots[:parts, 5].tolist() == [parts] * parts
        assert not slots[parts:].any()
    assert not tasks[4 * batch :].any()


def _bank_reference(torch, scores, logical, length, tail, row_ids):
    # Expand bank scores in logical order one row at a time, never [B, Q, H, G] dots.
    expected = torch.full((len(row_ids), 2048), -1, dtype=torch.int32)
    offsets = torch.arange(4)
    for j, (row, score) in enumerate(zip(row_ids, scores, strict=True)):
        history, r = divmod(4 * len(logical) + tail - length + int(row), 4)
        best = (
            torch.arange(history)
            if history <= 511
            else score.index_select(0, logical[:history]).argsort(descending=True, stable=True)[:511]
        )
        n = 4 * len(best)
        expected[j, :n] = (4 * best[:, None] + offsets).flatten()
        expected[j, n : n + r + 1] = 4 * history + offsets[: r + 1]
    return expected


@pytest.mark.parametrize(
    'page,block_num,sizes',
    [
        pytest.param(16, 1, [16], id='b1-pa-width1'),
        pytest.param(16, 4097, [65552], id='b1-pa-long-width4097'),
        pytest.param(1024, 1, [2, 511, 512, 513, 1022, 1023, 1024], id='b7-width1-ranked'),
        # At G=2048, tails 1 and 2 leave 510 and 511 candidates on shard three of row zero.
        *(pytest.param(80, 77, [2, 2048, 2048, 511, 513, 4097, 6143][:b], id=f'b{b}-short-four-slots') for b in (6, 7)),
        *(
            pytest.param(16, 16384, [262144, 65537, 131073, 262143, 131072, 65538, 262142][:b], id=f'b{b}-long')
            for b in (6, 7)
        ),
        *(
            pytest.param(16, 16384, [2, 2048, 2048, 262144, 65537, 262143, 513, 65536][:b], id=f'b{b}-mixed-high-ids')
            for b in (6, 7, 8)
        ),
        pytest.param(16, 4097, [2, 513, 2048] * 5 + [65552], id='b16-one-long-width4097'),
        pytest.param(16, 16384, [262144] * 32, id='b32-1m-tokens-width16384'),
        pytest.param(16, 4097, None, id='q6-beyond-active-core-count'),
        pytest.param(16, 16384, list(range(769, 1025)), id='b256-eight-waves-wide-table'),
    ],
)
def test_decode_fast_pa_longkv(npu_runtime, aot_runtime, pki_core_groups, page, block_num, sizes):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, fast_scores

    torch, _ = npu_runtime
    if sizes is None:
        sizes = list(range(513, 513 + pki_core_groups)) + [65552]
    batch = len(sizes)
    rng = torch.Generator().manual_seed(950 + batch)
    tail = torch.arange(batch, dtype=torch.int32) % 4
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        tail.npu(),
        seqused_k=torch.tensor(sizes, dtype=torch.int32).npu(),
        max_seqlen_q=6,
        max_seqlen_k=max(sizes),
        layout_k='PA_BBND',
    )
    _check_fast_pa_plan(plan.cpu(), sizes, tail.tolist(), pki_core_groups)

    q = torch.randint(1, 5, (batch, 6, 16, 128), generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)
    w = torch.randint(1, 9, q.shape[:-1], generator=rng).float()
    qs = torch.randint(1, 5, w.shape, generator=rng).float() / 4
    # Share physical pages. A small bank of exactly representable FP8 keys and scales
    # lets the CPU score each distinct pair once per request, including cutoff ties.
    pages = max(batch, (max(sizes) + page - 1) // page)
    keys = torch.randint(-4, 5, (min(4096, max(sizes)), 128), generator=rng, dtype=torch.int8)
    scales = torch.randint(1, 5, (len(keys),), generator=rng).float() / 4
    codes = torch.randint(1, len(keys), (pages, page), generator=rng)
    keys[0], scales[0] = 4, 8
    table = torch.full((batch, block_num), -1, dtype=torch.int32)
    for b, pools in enumerate(sizes):
        used = (pools + page - 1) // page
        table[b, :used] = torch.randperm(pages, generator=rng, dtype=torch.int32)[:used]
        if pools == block_num * page:
            # Force historical winners from the final column and all four 64K quarters.
            columns = [4095, 8191, 12287, 16383] if pools == 262144 else [-1]
            codes[table[b, columns].long(), -2:] = 0

    k = keys[codes].unsqueeze(2).to(q.dtype)
    ks = scales[codes].unsqueeze(-1)
    with validation_status(plan.new_full(STATUS_SHAPE, -1)) as status:
        out, values = flashinfer.hy_v4.pool_key_indexer(
            q.npu(), k.npu(), w.npu(), qs.npu(), ks.npu(), 2048, 4, plan, block_table=table.npu()
        )
    check_status(status)
    # Direct B>C has no rendezvous or runtime atomic clear: include the unused physical status rows.
    assert not status.cpu().any()
    actual = out.cpu()
    assert actual.dtype == torch.int32 and actual.shape == (batch, 6, 2048) and values.numel() == 0

    bank = keys.float().T
    for b, (pools, residual) in enumerate(zip(sizes, tail.tolist(), strict=True)):
        pages_used = table[b, : (pools + page - 1) // page].long()
        logical = codes[pages_used].flatten()[:pools]
        scores = fast_scores(torch, q[b].float() @ bank, w[b], qs[b], scales)
        expected = _bank_reference(torch, scores, logical, 6, residual, range(6))
        canonicalize_output(0, actual[b], expected)
        if pools == block_num * page:
            last_history = pools - (1 if residual else 2)
            assert 4 * last_history in actual[b, -1, :2044:4]


def _check_v7_plan(torch, words, rows, sizes, tails, paged, cores):
    ends = ((rows + 7) // 8).cumsum(0)
    assert words[:5].tolist() == [TILED_VERSION, 0, cores, len(rows), int(ends[-1])]
    assert words[10].item() == int(rows.sum()) and words[12].item() == 8
    assert words[14].item() == (3 if paged else 2)
    records = words[16 : 16 + 8 * len(rows)].view(-1, 8)
    assert torch.equal(records[:, 0], ends)
    expected = torch.stack((rows, sizes, 4 * sizes + tails - rows, torch.ones_like(rows)), dim=1)
    assert torch.equal(records[:, 4:], expected)


def _check_model_bsnd(torch, lengths, sizes, tails, *, cores, stride, page=0, version=TILED_VERSION, force_last=False):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, fast_scores

    batch, capacity = len(lengths), max(sizes)
    rng = torch.Generator().manual_seed(957 + batch)
    q = torch.randint(1, 5, (batch, stride, 16, 128), generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)
    w = torch.randint(1, 9, q.shape[:-1], generator=rng).float()
    qs = torch.randint(1, 5, w.shape, generator=rng).float() / 4
    # Exact FP8 dots and dyadic scales, with different rankings by row and request.
    # Reuse a small key/scale bank so the CPU cost does not scale as Q * H * G * D.
    keys = torch.randint(-4, 5, (256, 128), generator=rng, dtype=torch.int8)
    scales = torch.randint(1, 5, (len(keys),), generator=rng).float() / 4
    keys[0], scales[0] = 8, 8  # Reserved for a guaranteed winner at the last logical pool.

    width = max(1, (capacity + page - 1) // page) if page else 0
    codes = torch.randint(1, len(keys), (width, page) if page else (batch, capacity), generator=rng)
    table = torch.full((batch, width), -1, dtype=torch.int32) if page else None
    for b, pools in enumerate(sizes):
        if table is not None:
            used = (pools + page - 1) // page
            if (b + b // cores) % 2 or batch == 1:
                table[b, :used] = torch.randperm(width, generator=rng, dtype=torch.int32)[:used]
            else:
                first = (3 * b) % (width - used + 1)
                table[b, :used] = torch.arange(first, first + used, dtype=torch.int32)
            if force_last:
                codes[table[b, used - 1], (pools - 1) % page] = 0
        elif force_last:
            codes[b, pools - 1] = 0

    k = keys[codes].unsqueeze(2).to(q.dtype)
    ks = scales[codes].unsqueeze(-1)
    used_q, used_k, residual = (torch.tensor(x, dtype=torch.int32) for x in (lengths, sizes, tails))
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        residual.npu(),
        max_seqlen_q=stride,
        max_seqlen_k=capacity,
        seqused_q=used_q.npu() if any(length != stride for length in lengths) else None,
        seqused_k=used_k.npu() if page or any(size != capacity for size in sizes) else None,
        layout_k='PA_BBND' if page else 'BSND',
    )
    if version == TILED_VERSION:
        _check_v7_plan(torch, plan.cpu(), used_q, used_k, residual, bool(page), cores)
    else:
        assert plan[:2].tolist() == [version, 0]

    out = plan.new_full((batch, stride, 2048), -99), w.new_empty(0).npu()
    with validation_status(plan.new_full(STATUS_SHAPE, -1)) as status:
        actual, values = flashinfer.hy_v4.pool_key_indexer(
            q.npu(),
            k.npu(),
            w.npu(),
            qs.npu(),
            ks.npu(),
            2048,
            4,
            plan,
            block_table=table.npu() if page else None,
            out=out,
        )
    check_status(status)
    assert actual.shape == (batch, stride, 2048) and actual.dtype == torch.int32 and values.numel() == 0
    actual = actual.cpu()

    bank = keys.float().T
    for b, (length, pools, tail) in enumerate(zip(lengths, sizes, tails, strict=True)):
        assert (actual[b, length:] == -1).all(), f'unwritten physical padding for request {b}'
        if page:
            used = (pools + page - 1) // page
            logical = codes[table[b, :used].long()].flatten()[:pools]
        else:
            logical = codes[b, :pools]
        ids = torch.arange(length)
        if batch > 1 and pools >= 32768:
            # Sample both AIV halves and the final row for long histories. Check the
            # current prefix and every padding slot even on the unsampled rows.
            ids = torch.tensor(sorted({0, length // 2, length - 1}))
            pos = 4 * pools + tail - length + torch.arange(length)[:, None]
            current = (pos // 4) * 4
            slots = torch.arange(2048) - current.clamp(max=2044)
            suffix = torch.where(current + slots <= pos, current + slots, -1)
            assert (actual[b, :length][slots < 0] >= 0).all()
            assert torch.equal(actual[b, :length][slots >= 0], suffix[slots >= 0])
        scores = fast_scores(torch, q[b, :length].float()[ids] @ bank, w[b, ids], qs[b, ids], scales)
        expected = _bank_reference(torch, scores, logical, length, tail, ids)
        canonicalize_output(0, actual[b, ids], expected)
        if force_last:
            # The highest complete pool must win a *historical* slot, not just
            # appear as the mandatory current prefix.
            assert 4 * (pools - 1) in actual[b, length - 1, :2044:4]


@pytest.mark.parametrize('batch,pools', [(6, 8192), (7, 32768), (8, 65536), (32, 262144)])
def test_fast_v7_decode_pa_q8_model(npu_runtime, aot_runtime, pki_core_groups, batch, pools):
    torch, _ = npu_runtime
    _check_model_bsnd(
        torch, [8] * batch, [pools] * batch, [b % 4 for b in range(batch)], cores=pki_core_groups, stride=8, page=128
    )


def test_fast_v7_decode_pa_q8_shards_wide_ids_and_bad_page(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output

    torch, _ = npu_runtime
    batch, page, stride = 7, 304, 11
    # Adjacent long rows finish in different carry windows; the short
    # requests have just enough history to split.
    long_pools, short_pools = 65922, 2433
    winner = long_pools - 1
    sizes = torch.tensor([long_pools] + [short_pools] * (batch - 1), dtype=torch.int32)
    rows = torch.full_like(sizes, 8)
    tails = torch.arange(batch, dtype=torch.int32) % 4
    tails[0], tails[-1] = 3, 0
    width = (long_pools + page - 1) // page
    table = torch.full((batch, width), -1, dtype=torch.int32)
    table[0] = 0
    table[1:, : short_pools // page + 1] = 0
    table[0, winner // page] = 1
    q = torch.ones(batch, stride, 16, 128, dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    k = torch.ones(2, page, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], dtype=torch.float32, device=q.device)
    scales = torch.ones(k.shape[:-1], dtype=torch.float32)
    scales[1, winner % page, 0] = 2
    scales = scales.npu()
    status = w.new_empty(STATUS_SHAPE, dtype=torch.int32)
    dst = w.new_empty((batch, stride, 2048), dtype=torch.int32), w.new_empty(0)

    def make_plan(pools):
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            tails.npu(),
            seqused_q=rows.npu(),
            seqused_k=pools.npu(),
            max_seqlen_q=stride,
            layout_k='PA_BBND',
        )
        _check_v7_plan(torch, plan.cpu(), rows, pools, tails, True, pki_core_groups)
        return plan

    def run(plan, pages):
        dst[0].fill_(-99)
        with validation_status(status):
            return flashinfer.hy_v4.pool_key_indexer(
                q, k, w, w, scales, 2048, 4, plan, block_table=pages.npu(), out=dst
            )[0].cpu()

    def expected(pools):
        # All scores tie except the one boosted pool, which must still be causal.
        out = torch.full((batch, stride, 2048), -1, dtype=torch.int32)
        pos = 4 * pools[:, None] + tails[:, None] - 8 + torch.arange(8, dtype=torch.int32)
        history = pos // 4
        lanes = torch.arange(4, dtype=torch.int32)
        out[:, :8, :2044] = torch.arange(2044, dtype=torch.int32)
        out[0, :8, 2040:2044] = torch.where((history[0] > winner)[:, None], 4 * winner + lanes, 2040 + lanes)
        current = 4 * history[:, :, None] + lanes
        out[:, :8, 2044:] = torch.where(current <= pos[:, :, None], current, -1)
        return out

    plan = make_plan(sizes)
    actual = run(plan, table)
    check_status(status)
    canonicalize_output(0, actual, expected(sizes))

    # The last page is within G, but its only pool never enters history.
    table[-1, short_pools // page] = 2  # Only physical pages 0 and 1 exist.
    actual = run(plan, table)
    with pytest.raises(ValueError, match='page or capacity'):
        check_status(status)
    bad_expected = expected(sizes)
    bad_expected[-1].fill_(-1)
    canonicalize_output(0, actual, bad_expected)

    # At G=2433 the last shard of row zero has 511 pools. At G=2432 it
    # has 510, so this same BSND shape uses direct writes and ignores that page.
    sizes[-1] -= 1
    actual = run(make_plan(sizes), table)
    check_status(status)
    canonicalize_output(0, actual, expected(sizes))


@pytest.mark.parametrize('page', [128, 32], ids=['page128-mixed-and-fallback', 'page32-fallback'])
def test_fast_v7_b8_q8_mixed_merge_and_long_fallback(npu_runtime, aot_runtime, pki_core_groups, page):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output

    torch, _ = npu_runtime
    cores = pki_core_groups
    batch, stride = 8, 11
    threshold, long = 32768, 262144
    mixed = [threshold] * batch
    cases = [mixed]
    if page == 128:
        cases += [[threshold - 1] + mixed[1:], [3072] + mixed[1:], [8192] * batch, [long] * batch, mixed]
    width = max(map(max, cases)) // page
    rows = torch.full((batch,), 8, dtype=torch.int32)
    tails = torch.full_like(rows, 3)
    q = torch.ones(batch, stride, 16, 128, dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    k = torch.ones(3, page, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device=q.device)
    scale = torch.ones(k.shape[:-1], device=q.device)
    scale[1, -1, 0] = scale[2, -2, 0] = 2
    active_q, active_k, residual = rows.npu(), rows.new_full((batch,), threshold).npu(), tails.npu()
    status = active_q.new_empty(STATUS_SHAPE)
    dst = status.new_empty((batch, stride, 2048)), w.new_empty(0)
    plan = active_q.new_empty(PLAN_WORDS)
    pages = active_q.new_zeros((batch, width))

    def run():
        flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            residual,
            seqused_q=active_q,
            seqused_k=active_k,
            max_seqlen_q=stride,
            layout_k='PA_BBND',
            out=plan,
        )
        flashinfer.hy_v4.pool_key_indexer(q, k, w, w, scale, 2048, 4, plan, block_table=pages, out=dst)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            run()
        req = torch.arange(batch)
        offsets = torch.arange(4)
        for step, sizes in enumerate(cases):
            pools = torch.tensor(sizes, dtype=torch.int32)
            active_k.copy_(pools.npu())
            last_cols = (pools - 1) // page
            good_table = torch.zeros((batch, width), dtype=torch.int32)
            good_table[req, last_cols] = torch.where(pools % page == 0, 1, 2).to(good_table.dtype)

            reference = torch.full((batch, stride, 2048), -1, dtype=torch.int32)
            reference[:, :8, :2044] = torch.arange(2044)
            # The boosted pool becomes history in rows 5..7. This includes
            # rows owned by the same group in its second three-way merge pass.
            reference[:, 5:8, 2040:2044] = (4 * (pools - 1)[:, None] + offsets)[:, None, :]
            pos = 4 * pools[:, None] + tails[:, None] - 8 + torch.arange(8)
            current = 4 * (pos // 4)[..., None] + offsets
            reference[:, :8, 2044:] = torch.where(current <= pos[..., None], current, -1)

            # A bad last page is reported by its owning group. These two slots
            # distinguish mixed/four-way from direct, even though all emit v7.
            # Four-way has priority on both page sizes when 4 * B groups fit.
            if cores >= LEGACY_CORE_SLOTS:
                bad_slots = (3, 31)
            elif cores == 28 and page == 128 and min(sizes) >= 4096:
                # At these lengths the first request gets four aligned
                # shards and the last request gets three, including for long K.
                bad_slots = (3, 27)
            elif page == 128 and cores >= 24 and sizes is mixed:
                bad_slots = (3 if cores > 24 else 2, cores - 1)
            else:
                bad_slots = (0, (batch - 1) % cores)
            # The final replay returns to the initial good input after all fallbacks.
            error_cases = (False,) if step and sizes is mixed else (False, True)
            for broken in error_cases:
                table = good_table.clone()
                if broken:
                    table[0, last_cols[0]] = table[-1, last_cols[-1]] = k.shape[0]
                pages.copy_(table.npu())
                plan.fill_(-99)
                dst[0].fill_(-99)
                status.fill_(-99)
                status[0, 15] = 2 * cores
                graph.replay()
                _check_v7_plan(torch, plan.cpu(), rows, pools, tails, True, cores)
                want_status = torch.zeros(STATUS_SHAPE, dtype=torch.int32)
                if broken:
                    with pytest.raises(ValueError, match='page or capacity'):
                        check_status(status)
                    want_status[list(bad_slots), 0] = -3
                    want = reference.clone()
                    want[[0, batch - 1]] = -1
                else:
                    check_status(status)
                    want = reference
                assert torch.equal(status.cpu(), want_status), (page, sizes, broken)
                canonicalize_output(0, dst[0].cpu(), want)


@pytest.mark.parametrize('live', [6, 8], ids=['q6', 'q8'])
def test_pa_b32_cyclic_graph_replay(npu_runtime, aot_runtime, pki_core_groups, live):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output

    torch, _ = npu_runtime
    batch, page, stride, capacity = 32, 128, live + 3, 262144
    q = torch.ones((batch, stride, 16, 128), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    k = torch.ones((2, page, 1, 128), dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], dtype=torch.float32, device=q.device)
    ks = torch.ones(k.shape[:-1], dtype=torch.float32, device=q.device)
    ks[1, 0, 0] = 2
    rows = torch.full((batch,), live, dtype=torch.int32, device=q.device)
    used = rows.new_full((batch,), 8192)
    tails = torch.arange(batch, dtype=torch.int32) % 4
    residual = tails.npu()
    table = rows.new_zeros((batch, capacity // page))
    status = rows.new_empty(STATUS_SHAPE)
    plan = rows.new_empty(PLAN_WORDS)
    out = rows.new_empty((batch, stride, 2048)), w.new_empty(0)

    def run():
        flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            residual,
            seqused_q=rows,
            seqused_k=used,
            max_seqlen_q=stride,
            max_seqlen_k=capacity,
            layout_k='PA_BBND',
            out=plan,
        )
        flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan, block_table=table, out=out)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            run()
        # Change the last request's history across replays, including wide
        # logical IDs, a bad final page and recovery with the same buffers.
        for length, bad in [(8192, False), (capacity, False), (capacity, True), (4096, True), (8192, False)]:
            pools = torch.full((batch,), 8192, dtype=torch.int32)
            pools[-1] = length
            used.copy_(pools.npu())
            pages = torch.zeros(table.shape, dtype=torch.int32)
            last_page = (length - 1) // page
            pages[-1, last_page] = 2 if bad else 1
            table.copy_(pages.npu())
            status.fill_(-99)
            out[0].fill_(-99)
            graph.replay()

            position = 4 * pools[:, None] + tails[:, None] - live + torch.arange(live)
            lanes = torch.arange(4, dtype=torch.int32)
            current = 4 * (position // 4)[..., None] + lanes
            ref = torch.full((batch, stride, 2048), -1, dtype=torch.int32)
            ref[:, :live, :2044] = torch.arange(2044, dtype=torch.int32)
            ref[-1, :live, 2040:2044] = 4 * last_page * page + lanes
            ref[:, :live, 2044:] = torch.where(current <= position[..., None], current, -1)

            want_status = torch.zeros(STATUS_SHAPE, dtype=torch.int32)
            if bad:
                with pytest.raises(ValueError, match='page or capacity'):
                    check_status(status)
                want_status[(batch - 1) % pki_core_groups, 0] = -3
                ref[-1].fill_(-1)
            else:
                check_status(status)
            assert torch.equal(status.cpu(), want_status), (live, length, bad)
            canonicalize_output(0, out[0].cpu(), ref)


def test_fast_v7_decode_pa_q7_at_exact_stride(npu_runtime, aot_runtime, pki_core_groups):
    torch, _ = npu_runtime
    # The last request's seven live rows end at the end of the Q tensor.
    _check_model_bsnd(torch, [5, 6, 7], [513, 769, 515], [0, 2, 3], cores=pki_core_groups, stride=7, page=16)


def test_fast_v7_decode_pa_q1_inside_residual_tail(npu_runtime, aot_runtime, pki_core_groups):
    torch, _ = npu_runtime
    _check_model_bsnd(torch, [1, 1, 1], [0, 1, 529], [2, 3, 3], cores=pki_core_groups, stride=1, page=16)


@pytest.mark.parametrize('batch,stride', [(None, 8), (256, 11)], ids=['beyond-active-cores', 'max-batch'])
def test_fast_v7_decode_pa_mixed_lengths_across_core_rounds(npu_runtime, aot_runtime, pki_core_groups, batch, stride):
    torch, _ = npu_runtime
    cores = pki_core_groups
    if batch is None:
        batch = cores + 1
    lengths = [1 + (5 * b + b // cores) % 8 for b in range(batch)]
    sizes = [[2, 97, 511, 512, 513, 529, 1025, 2049][(3 * b + b // cores) % 8] for b in range(batch)]
    sizes[-1] = 8193
    _check_model_bsnd(
        torch, lengths, sizes, [(b + b // cores) % 4 for b in range(batch)], cores=cores, stride=stride, page=16
    )


@pytest.mark.parametrize('page', [pytest.param(0, id='dense'), pytest.param(48, id='pa-page48')])
def test_fast_v7_multibatch_prefill_bsnd_with_partial_blocks(npu_runtime, aot_runtime, pki_core_groups, page):
    torch, _ = npu_runtime
    # The first request wraps to another core round within the same request,
    # and crosses from all visible pools fitting to having to rank them.
    _check_model_bsnd(
        torch, [265, 17, 1, 16], [577, 8193, 0, 513], [1, 0, 3, 2], cores=pki_core_groups, stride=265, page=page
    )


def test_fast_v7_dense_prefill_b256_with_only_one_full_block_request(npu_runtime, aot_runtime, pki_core_groups):
    torch, _ = npu_runtime
    lengths = [1 + b % 7 for b in range(255)] + [9]
    sizes = [2 + b % 5 for b in range(255)] + [521]
    _check_model_bsnd(torch, lengths, sizes, [b % 4 for b in range(256)], cores=pki_core_groups, stride=9)


def test_dense_model_with_all_live_lengths_below_eight_stays_general(npu_runtime, aot_runtime, pki_core_groups):
    torch, _ = npu_runtime
    # A physical stride >= 8 does not make a full live block.
    _check_model_bsnd(
        torch,
        [7, 6, 1],
        [545, 513, 0],
        [2, 0, 3],
        cores=pki_core_groups,
        stride=9,
        version=general_version(pki_core_groups),
    )


@pytest.mark.parametrize(
    'page,pools,version',
    [
        pytest.param(0, 65536, None, id='dense-packed-prefill-g65536'),
        pytest.param(0, 65537, 7, id='dense-v7-g65537'),
        pytest.param(0, 262144, 7, id='dense-v7-g262144'),
        pytest.param(16, 262144, 7, id='pa-v7-g262144-all-16384-columns'),
    ],
)
def test_fast_b1_last_complete_pool_wins_history(npu_runtime, aot_runtime, pki_core_groups, page, pools, version):
    torch, _ = npu_runtime
    _check_model_bsnd(
        torch,
        [8],
        [pools],
        [3],
        cores=pki_core_groups,
        stride=8,
        page=page,
        version=version if version is not None else prefill_version(pki_core_groups),
        force_last=True,
    )


@pytest.mark.parametrize(
    'batch,page,pools',
    [(1, 0, g) for g in (31248, 32768, 33231, 33282)] + [(8, 128, None), (16, 16, None), (16, 128, None)],
)
def test_extended_hy_v4_model(npu_runtime, aot_runtime, pki_core_groups, batch, page, pools):
    import flashinfer
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import golden

    torch, _ = npu_runtime
    rows = 6 if page else 4096
    lengths = torch.tensor([511, 513, 2048, 4096, 4097, 6144, 8192, 16385] * (batch // 8)) if page else None
    tail = torch.arange(batch) % 4
    table = torch.arange(16385 // page, -1, -1, dtype=torch.int32).repeat(batch, 1) if page else None
    shape = (table.shape[1], page, 1) if page else (1, pools, 1)
    q = torch.ones(batch, rows, 16, 128).to(torch.float8_e4m3fn)
    k = torch.ones(*shape, 128).to(q.dtype)
    w = torch.ones(q.shape[:-1])
    ks = torch.arange(1, k.numel() // 128 + 1, dtype=torch.float32).view(shape)
    expected, _ = golden(torch, q, k, w, tail, w, ks, lengths, table)
    kw = dict(layout_k='PA_BBND', seqused_k=lengths.npu()) if page else dict(max_seqlen_k=pools)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail.npu(), max_seqlen_q=rows, **kw)
    assert plan[1].item() == 0
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        q.npu(), k.npu(), w.npu(), w.npu(), ks.npu(), 2048, 4, plan, block_table=table.npu() if page else None
    )
    actual = out.cpu()
    assert torch.equal(actual.eq(-1), expected.eq(-1))
    assert torch.equal(actual.sort().values, expected.sort().values)
    if not page:
        words = plan.cpu()
        assert (
            words[:4].tolist() == [prefill_version(pki_core_groups), 0, pki_core_groups, 1]
            and words[21].item() == pools
        )
        tasks = words[128:].view(-1, 8)
        for task in tasks[: words[4].item()]:
            launches = task[2].item() // 8
            assert task[7].item() & 0xFFFFFFFF == sum(2 << (2 * i) for i in range(launches))
        assert not tasks[words[4].item() :].any()
        assert actual.dtype == torch.int32 and actual[0, -1, -4:].tolist() == list(range(4 * pools - 4, 4 * pools))


def _index_cases():
    for param in public_cases(OP):
        (config,) = param.values
        if config.get('pa', True):
            ranking = {1: 'positive-weights', -1: 'negative-weights', 0: 'zero-weight-ties'}[config.get('sign', 1)]
            scenario = f'decode-pa-b8-q6-reversed-pages-{ranking}'
        else:
            scenario = 'prefill-bsnd-b1-q4096-min-g2048'
        kernel = param.id.rsplit('-case', 1)[0]
        yield pytest.param(config, marks=param.marks, id=f'{kernel}-{scenario}')


@pytest.mark.parametrize('configuration', list(_index_cases()))
def test_fast_path_token_indices_match_cpu_reference(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


@pytest.mark.parametrize('fake', [False, True], ids=['npu-tensors', 'fake-tensors'])
def test_public_and_torch_ops_require_non_null_metadata_with_and_without_out(npu_runtime, aot_runtime, fake):
    import inspect
    from contextlib import nullcontext
    import flashinfer
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch, _ = npu_runtime
    public = flashinfer.hy_v4.pool_key_indexer
    parameter = inspect.signature(public).parameters['metadata']
    assert parameter.kind == parameter.POSITIONAL_OR_KEYWORD and parameter.default is parameter.empty
    with FakeTensorMode() if fake else nullcontext():
        w = torch.ones(1, 1, 4, device='npu')
        q = w.new_zeros((1, 1, 4, 128)).to(torch.float8_e4m3fn)
        k = q[:, :, :1].clone()
        tail = w.new_zeros((1,), dtype=torch.int32)
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(4, 512, 4, pool_tail_k=tail, max_seqlen_q=1, max_seqlen_k=1)
        kw = dict(pool_size=4, topk=512)
        args = q, k, w, w, w[:, :, :1]
        out = tail.new_empty((1, 1, 512)), w.new_empty((0,))
        for call, extra in [
            (public, {}),
            (public, dict(out=out)),
            (torch.ops.flashinfer.hy_v4_pool_key_indexer, {}),
            (torch.ops.flashinfer.hy_v4_pool_key_indexer_out, dict(sparse_indices=out[0], sparse_values=out[1])),
        ]:
            for invalid in ({}, dict(metadata=None)):
                with pytest.raises((TypeError, ValueError, RuntimeError), match='metadata'):
                    call(*args, **kw, **extra, **invalid)
            result = call(*args, metadata=plan, **kw, **extra)
            idx, values = out if result is None else result
            assert idx.shape == (1, 1, 512) and values.shape == (0,)
            if not fake:
                assert idx[0, 0, :5].tolist() == [0, 1, 2, 3, -1]


def test_documented_signatures_and_examples(npu_runtime, aot_runtime):
    import inspect
    import re
    from pathlib import Path

    import flashinfer

    page = Path(__file__).parents[5] / 'docs/operators/models/hy_v4/pool_key_indexer.md'
    text = page.read_text(encoding='utf-8')
    prototypes = re.findall(r'```text\nflashinfer\.hy_v4\.(\w+)(\(.*?\))\n```', text, re.S)
    assert len(prototypes) == 2
    for name, params in prototypes:
        namespace = {}
        exec(f'def documented{params}: pass', namespace)
        expected = inspect.signature(namespace['documented']).parameters
        fn = getattr(flashinfer.hy_v4, name)
        actual = inspect.signature(fn).parameters
        table = text.split(params, 1)[1].split('| ---', 1)[1].split('\n\n', 1)[0]
        assert list(expected) == list(actual) == re.findall(r'^\| `(\w+)`', table, re.M)
        for key, arg in expected.items():
            assert (arg.kind, arg.default) == (actual[key].kind, actual[key].default)
        for line, arg in zip(table.splitlines()[1:], actual.values(), strict=True):
            default = line.split('|')[-3].strip()
            if arg.default is inspect.Parameter.empty:
                assert default == '必传', arg.name
            else:
                assert default.endswith(f'`{arg.default!r}`'), arg.name
    examples = re.findall(r'```python\n(.*?)```', text, re.S)
    assert len(examples) == 2
    for code in examples:
        exec(compile(code, str(page), 'exec'), {})


@pytest.mark.parametrize('is_plan', [True, False], ids=['pool_tail_k', 'metadata'])
def test_required_positional_or_keyword_tensor_contract(npu_runtime, aot_runtime, is_plan):
    import inspect
    import flashinfer
    from flashinfer.aclnn._ops import ensure_registered

    torch, _ = npu_runtime
    ensure_registered()
    name = 'pool_key_indexer_metadata' if is_plan else 'pool_key_indexer'
    required = 'pool_tail_k' if is_plan else 'metadata'
    tail = torch.zeros(1, dtype=torch.int32, device='npu')
    q = torch.ones(1, 1, 4, 128).to(torch.float8_e4m3fn).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    args = (4, 512, 4) if is_plan else (q, q[:, :, :1], w, w, w[:, :, :1], 512, 4)
    kw = dict(max_seqlen_q=1, max_seqlen_k=1) if is_plan else {}
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(4, 512, 4, tail, max_seqlen_q=1, max_seqlen_k=1)
    value = tail if is_plan else plan
    outputs = (
        dict(plan=plan) if is_plan else dict(sparse_indices=tail.new_empty(1, 1, 512), sparse_values=w.new_empty(0))
    )
    fn = getattr(flashinfer.hy_v4, name)
    params = list(inspect.signature(fn).parameters.values())
    arg = params[len(args)]
    assert arg.name == required and arg.annotation == 'Tensor'
    assert arg.kind == arg.POSITIONAL_OR_KEYWORD and arg.default is arg.empty
    assert params[len(args) + 1].name == ('cu_seqlens_q' if is_plan else 'block_table')
    assert all(p.kind == p.KEYWORD_ONLY for p in params[len(args) + 1 :])
    assert required in fn.__doc__ and 'non-None Tensor' in fn.__doc__
    with pytest.raises(TypeError):
        fn(*args, value, None, **kw)
    for extra in ({}, {'out': plan if is_plan else tuple(outputs.values())}):
        positional = fn(*args, value, **kw, **extra)
        actual = positional if is_plan else positional[0]
        snapshot = actual.cpu().clone()
        if extra:
            assert actual is next(iter(outputs.values()))
            actual.fill_(-99)
        named = fn(*args, **kw, **extra, **{required: value})
        assert torch.equal(snapshot, (named if is_plan else named[0]).cpu())
        with pytest.raises(ValueError, match=required):
            fn(*args, None, **kw, **extra)
        with pytest.raises(TypeError, match=required):
            fn(*args, **kw, **extra)
        with pytest.raises(ValueError, match=required):
            fn(*args, **kw, **extra, **{required: None})
    for suffix, extra in [('', {}), ('_out', outputs)]:
        op = getattr(torch.ops.flashinfer, 'hy_v4_' + name + suffix).default
        (schema_arg,) = (a for a in op._schema.arguments if a.name == required)
        # The shared Torch ABI places tensor inputs before scalar keyword options.
        # The public '*' boundary follows this required input.
        assert op._schema.arguments[len(args)].name == required
        assert not schema_arg.has_default_value() and str(schema_arg.type) == 'Tensor'
        # Supply a second tensor so even invalid metadata calls reach dispatch.
        dispatch_kw = dict(kw, seqused_q=tail) if is_plan else kw
        for invalid in ({}, {required: None}):
            with pytest.raises((TypeError, ValueError, RuntimeError), match=required):
                op(*args, **dispatch_kw, **extra, **invalid)
