import pytest
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import FAST_VERSION
from tests.operators.conftest import check_public_case, public_cases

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
def test_decode_page_sweep(npu_runtime, aot_runtime, batch, page):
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
    assert plan[:5].tolist() == [FAST_VERSION, 0, 32, batch, 32]
    with validation_status(plan.new_empty(32, 16)) as status:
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
def test_dynamic_prefill_model(npu_runtime, aot_runtime, rows, pools):
    import flashinfer

    torch, _ = npu_runtime
    q = torch.ones(1, rows, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, pools, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    ks = torch.ones(k.shape[:-1], device='npu')
    tail = torch.tensor([3], device='npu')
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail, max_seqlen_q=rows, max_seqlen_k=pools)
    assert plan[:4].tolist() == [FAST_VERSION, 0, 32, 1] and plan[10].item() == rows
    actual = flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan)[0].cpu()[0]
    assert (actual[:, :2044].sort().values == torch.arange(2044)).all()
    pos = 4 * pools + 3 - rows + torch.arange(rows)[:, None]
    last = pos // 4 * 4 + torch.arange(4)
    assert torch.equal(actual[:, 2044:], torch.where(last <= pos, last, -1))


@pytest.mark.parametrize('pools', [8192, 32768])
def test_fast_prefill_bsnd_q32768(npu_runtime, aot_runtime, pools):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, golden
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden as plan_golden

    torch, _ = npu_runtime
    rows = 32768
    tail = torch.zeros(1, dtype=torch.int32)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail.npu(), max_seqlen_q=rows, max_seqlen_k=pools)
    words = plan.cpu()
    assert words[:5].tolist() == [FAST_VERSION, 0, 32, 1, 256] and words[12] == 128
    torch.testing.assert_close(words, plan_golden(torch, torch.tensor([[rows, pools, 0]]), pools), rtol=0, atol=0)

    # Small integers keep FP8 dots and weighted sums exact while varying winners by row.
    rng = torch.Generator().manual_seed(950)
    q = torch.randint(-3, 4, (1, rows, 16, 128), generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)
    k = torch.randint(-3, 4, (1, pools, 1, 128), generator=rng, dtype=torch.int8).to(q.dtype)
    w = torch.randint(1, 5, q.shape[:-1], generator=rng).float()
    ks = torch.ones(k.shape[:-1])
    with validation_status(plan.new_full((32, 16), -1)) as status:
        out, values = flashinfer.hy_v4.pool_key_indexer(q.npu(), k.npu(), w.npu(), w.npu(), ks.npu(), 2048, 4, plan)
    check_status(status)
    assert out.shape == (1, rows, 2048) and out.dtype == torch.int32 and values.numel() == 0

    # Check the final slot on every row, including padding before the history fills up.
    pos = 4 * pools - rows + torch.arange(rows)[:, None]
    last = pos // 4 * 4 + torch.arange(4)
    assert torch.equal(out[0, :, -4:].cpu(), torch.where((pos >= 2044) & (last <= pos), last, -1))
    ids = torch.tensor([0, 3, 4, 7, 8, 2043, 2044, 2047, 2048, 8191, 8192, 16383, 16384, 24575, 24576, 32760, 32767])
    expected, _ = golden(torch, q, k, w, tail, w, ks, row_ids=ids)
    canonicalize_output(0, out.index_select(1, ids.npu()).cpu(), expected)


@pytest.mark.parametrize('batch', [8, 16])
@pytest.mark.parametrize('page', [16, 128])
@pytest.mark.parametrize('pools', [32768, 33231, 33282])
def test_decode_longkv(npu_runtime, aot_runtime, batch, page, pools):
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
    assert plan[:4].tolist() == [FAST_VERSION, 0, 32, batch]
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


def _check_fast_pa_plan(words, sizes, tails):
    batch = len(sizes)
    # This matrix exercises B8 and B16 only above the legacy limit.
    direct = batch not in (6, 7, 8)
    assert words[:5].tolist() == [FAST_VERSION, 0, 32, batch, batch if direct else 32]
    assert words[12] == 6 and words[14] == int(direct)
    assert words[2064 if direct else 113] == max(sizes) + 1
    if direct:
        # The core walks requests in steps of 32 without a task table, even for PA B1.
        assert not words[16 + 8 * batch : 2064].any() and not words[2065:].any()
        return

    tasks = words[128:384].view(32, 8)
    for b, (pools, tail) in enumerate(zip(sizes, tails, strict=True)):
        stride = max(128, (pools + 511) // 512 * 128)
        first_history = (4 * pools + tail - 6) // 4
        parts = 4 if first_history - 3 * stride >= 511 else 1
        slots = tasks[4 * b : 4 * b + 4]
        assert slots[:parts, :3].tolist() == [[b, 0, stride]] * parts  # request, raw, stride
        assert slots[:parts, 5].tolist() == [parts] * parts
        assert not slots[parts:].any()
    assert not tasks[4 * batch :].any()


def _pa_reference(torch, scores, logical, tail):
    # Expand scores in logical order one row at a time, never [B, Q, H, G] dots.
    expected = torch.full((6, 2048), -1, dtype=torch.int32)
    offsets = torch.arange(4)
    for row, score in enumerate(scores):
        history, r = divmod(4 * len(logical) + tail - 6 + row, 4)
        best = score.index_select(0, logical[:history]).argsort(descending=True, stable=True)[:511]
        n = 4 * len(best)
        expected[row, :n] = (4 * best[:, None] + offsets).flatten()
        expected[row, n : n + r + 1] = 4 * history + offsets[: r + 1]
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
        pytest.param(16, 4097, list(range(513, 545)) + [65552], id='b33-core0-wrap'),
        pytest.param(16, 16384, list(range(769, 1025)), id='b256-eight-waves-wide-table'),
    ],
)
def test_decode_fast_pa_longkv(npu_runtime, aot_runtime, page, block_num, sizes):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, fast_scores

    torch, _ = npu_runtime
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
    _check_fast_pa_plan(plan.cpu(), sizes, tail.tolist())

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
    with validation_status(plan.new_full((32, 16), -1)) as status:
        out, values = flashinfer.hy_v4.pool_key_indexer(
            q.npu(), k.npu(), w.npu(), qs.npu(), ks.npu(), 2048, 4, plan, block_table=table.npu()
        )
    check_status(status)
    actual = out.cpu()
    assert actual.dtype == torch.int32 and actual.shape == (batch, 6, 2048) and values.numel() == 0

    bank = keys.float().T
    for b, (pools, residual) in enumerate(zip(sizes, tail.tolist(), strict=True)):
        pages_used = table[b, : (pools + page - 1) // page].long()
        logical = codes[pages_used].flatten()[:pools]
        scores = fast_scores(torch, q[b].float() @ bank, w[b], qs[b], scales)
        expected = _pa_reference(torch, scores, logical, residual)
        canonicalize_output(0, actual[b], expected)
        if pools == block_num * page:
            last_history = pools - (1 if residual else 2)
            assert 4 * last_history in actual[b, -1, :2044:4]


@pytest.mark.parametrize(
    'batch,page,pools',
    [(1, 0, g) for g in (31248, 32768, 33231, 33282)] + [(8, 128, None), (16, 16, None), (16, 128, None)],
)
def test_extended_hy_v4_model(npu_runtime, aot_runtime, batch, page, pools):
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
        assert plan[:5].tolist() == [FAST_VERSION, 0, 32, 1, 256] and plan[21].item() == pools
        assert (plan[135::8].cpu() == 0b1010).all()  # both launches use streaming selection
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
