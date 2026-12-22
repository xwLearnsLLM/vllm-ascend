import pytest
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import (
    FAST_VERSION,
    GENERAL_VERSION,
    MAX_POOLS,
    golden,
    sample,
)
from tests.operators.conftest import check_public_case, public_cases

OP = 'hy_v4.pool_key_indexer_metadata'
pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc('Ascend950')]


@pytest.mark.parametrize('use_out', [False, True])
def test_conditional_lengths(npu_runtime, aot_runtime, use_out):
    import flashinfer

    torch, _ = npu_runtime
    tail = torch.zeros(1, dtype=torch.int32, device='npu')
    used = tail.new_ones(1)
    cu = tail.new_tensor([0, 1])
    out = tail.new_empty(2176) if use_out else None

    def make(**kwargs):
        return flashinfer.hy_v4.pool_key_indexer_metadata(4, 512, 4, tail, out=out, **kwargs)

    for axis in ('q', 'k'):
        other = 'k' if axis == 'q' else 'q'
        fixed = {'max_seqlen_' + other: 1}
        packed = {'layout_q': 'TND', 'cu_seqlens_' + other: cu}
        for args, key in [(fixed, 'seqused_' + axis), (packed, 'cu_seqlens_' + axis)]:
            for missing in ({}, {key: None}):
                with pytest.raises(ValueError, match=key):
                    make(**args, **missing)
        both = {'cu_seqlens_' + axis: cu, 'seqused_' + axis: used}
        for args in (fixed, packed):
            with pytest.raises(ValueError, match='cu_seqlens_' + axis):
                make(**args, **both)
    for missing in ({}, dict(seqused_k=None)):
        with pytest.raises(ValueError, match='seqused_k'):
            make(layout_k='PA_BBND', max_seqlen_q=1, max_seqlen_k=1, **missing)
    for args in (
        dict(seqused_q=used, max_seqlen_k=1),
        dict(max_seqlen_q=1, seqused_k=used),
        dict(layout_q='TND', cu_seqlens_q=cu, cu_seqlens_k=cu),
        dict(layout_q='TND', layout_k='PA_BBND', cu_seqlens_q=cu, seqused_k=used),
    ):
        assert make(**args)[1].item() == 0


def _plan_cases():
    for param in public_cases(OP):
        (config,) = param.values
        batch = config.get('batch', 1)
        if config.get('extended'):
            scenario = f'b{batch}-g262144-' + {1: 'general', 8: 'four-slots'}.get(batch, 'direct')
        elif batch == 1:
            scenario = 'prefill-bsnd-b1-q4096-row-tiles'
        elif config.get('split', False):
            scenario = 'decode-pa-b8-q6-mixed-lengths-split-k'
        else:
            scenario = 'decode-pa-b8-q6-two-row-tasks'
        kernel = param.id.rsplit('-case', 1)[0]
        yield pytest.param(config, marks=param.marks, id=f'{kernel}-{scenario}')


@pytest.mark.parametrize('configuration', list(_plan_cases()))
def test_metadata_schedule_matches_cpu_reference(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


def _model_plan(**options):
    import flashinfer

    model = dict(num_heads_q=16, topk=2048, pool_size=4)
    return flashinfer.hy_v4.pool_key_indexer_metadata(**(model | options))


def _check_plan(torch, lengths, options, *, parts=1):
    expected = golden(torch, lengths, options=options, parts=parts)
    torch.testing.assert_close(_model_plan(**options).cpu(), expected, rtol=0, atol=0)


def test_metadata_prefill_query_limit(npu_runtime, aot_runtime):
    torch, _ = npu_runtime
    tail = torch.zeros(1, dtype=torch.int32, device='npu')
    # Enough KV even for 32769 tokens: only the query limit can reject it.
    kw = dict(pool_tail_k=tail, max_seqlen_k=10000)
    # Q8200 splits the spare launch before packing; Q32767 skews the last wave.
    for rows in (8192, 8193, 8200, 8448, 16384, 16640, 32767, 32768):
        _check_plan(torch, torch.tensor([[rows, 10000, 0]]), dict(kw, seqused_q=tail.new_tensor([rows])))
    # Only launch 16 of the last task exceeds 9216 pools (policy 0x95555555).
    _check_plan(torch, torch.tensor([[32768, 9218, 0]]), dict(kw, max_seqlen_q=32768, max_seqlen_k=9218))
    for residual in (0, 1):
        opts = dict(pool_tail_k=tail.new_tensor([residual]), max_seqlen_q=8193, max_seqlen_k=2048)
        _check_plan(torch, torch.tensor([[8193, 2048, residual]]), opts)
    assert _model_plan(**kw, seqused_q=tail.new_tensor([32769]))[1].item() == 2
    with pytest.raises(ValueError, match='max_seqlen_q'):
        _model_plan(**kw, max_seqlen_q=32769)
    short = _model_plan(pool_tail_k=tail.new_tensor([3]), max_seqlen_q=32768, max_seqlen_k=8191)
    assert short[1].item() == 2  # 8191 * 4 + 3 is one token short.


def test_metadata_fast_paged_decode_all_batches(npu_runtime, aot_runtime):
    torch, _ = npu_runtime
    # G=2048, tails 1 and 2 leave 510 and 511 candidates in the last shard on row zero.
    pools = torch.tensor([MAX_POOLS, 2048, 2048, 1, 65535, 65536, 65537, 262143], dtype=torch.int32).repeat(32)
    tails = torch.arange(256, dtype=torch.int32) % 4
    lengths = torch.stack((torch.full_like(pools, 6), pools, tails), dim=1)
    pools, tails = pools.npu(), tails.npu()
    kw = dict(layout_k='PA_BBND', max_seqlen_q=6, max_seqlen_k=MAX_POOLS)
    actual, expected = [], []
    for batch in range(1, 257):
        kw.update(pool_tail_k=tails[:batch], seqused_k=pools[:batch])
        actual.append(_model_plan(**kw))
        expected.append(golden(torch, lengths[:batch], options=kw))
    # One device-to-host transfer for all 256 complete plans.
    plans = torch.stack(actual).cpu()
    assert (plans[:, 0] == FAST_VERSION).all()
    torch.testing.assert_close(plans, torch.stack(expected), rtol=0, atol=0)


@pytest.mark.parametrize('batch', [6, 7])
def test_metadata_four_slots_with_short_histories(npu_runtime, aot_runtime, batch):
    torch, _ = npu_runtime
    sizes = [2, 2048, 2048, 2049, 4097, 5119, 65536]
    x = torch.tensor([[6, pools, i % 4] for i, pools in enumerate(sizes[:batch])])
    kw = dict(
        layout_k='PA_BBND',
        max_seqlen_q=6,
        seqused_k=x[:, 1].contiguous().npu(),
        pool_tail_k=x[:, 2].contiguous().npu(),
    )
    _check_plan(torch, x, kw)


@pytest.mark.parametrize('batch', [1, 8, 16])
def test_metadata_switches_on_active_pools_not_capacity(npu_runtime, aot_runtime, batch):
    torch, _ = npu_runtime
    rows = 4096 if batch == 1 else 6
    # In decode the last request has no tail: G=65537 still exposes only 65536 historical pools.
    x = torch.tensor([[rows, 4097 + i, (i + 1) % 4] for i in range(batch)], dtype=torch.int32)
    kw = dict(max_seqlen_q=rows, max_seqlen_k=MAX_POOLS, pool_tail_k=x[:, 2].contiguous().npu())
    if batch != 1:
        kw['layout_k'] = 'PA_BBND'
        x[:2, 1] = 127  # A legacy B16 pair, or two independent single-slot jobs in long B8.
    for pools in (65536, 65537):
        x[-1, 1] = pools
        kw['seqused_k'] = x[:, 1].contiguous().npu()
        _check_plan(torch, x, kw)


@pytest.mark.parametrize('batch', [1, 7, 32, 256])
def test_metadata_paged_decode_requires_six_active_rows_per_request(npu_runtime, aot_runtime, batch):
    torch, _ = npu_runtime
    x = torch.tensor([[6, 127 + i, i % 4] for i in range(batch)])
    kw = dict(layout_k='PA_BBND', seqused_k=x[:, 1].contiguous().npu(), pool_tail_k=x[:, 2].contiguous().npu())
    for rows in (6, 5):
        x[-1, 0] = rows
        kw['seqused_q'] = x[:, 0].contiguous().npu()
        _check_plan(torch, x, kw)


def test_metadata_non_model_q6_stays_general(npu_runtime, aot_runtime):
    torch, _ = npu_runtime
    x = torch.tensor([[6, 16, 3]] * 6)
    kw = dict(max_seqlen_q=6, max_seqlen_k=16, pool_tail_k=x[:, 2].contiguous().npu())
    _check_plan(torch, x, kw)  # Dense K, no page table.
    kw.update(layout_k='PA_BBND', seqused_k=x[:, 1].contiguous().npu())
    for override in (dict(num_heads_q=8), dict(topk=512), dict(pool_size=8)):
        _check_plan(torch, x, kw | override)


def test_metadata_tnd_limits_segments_and_disables_splits_for_the_whole_plan(npu_runtime, aot_runtime):
    torch, _ = npu_runtime
    kw = dict(
        layout_q='TND',
        max_seqlen_q=2,
        cu_seqlens_q=torch.tensor([0, 1, 3, 4]).npu(),
        pool_tail_k=torch.tensor([0, 3, 1]).npu(),
    )
    # A long middle segment must cancel splits both before and after it.
    for pools, parts in ((65536, 4), (65537, 1), (MAX_POOLS, 1)):
        x = torch.tensor([[1, 65535, 0], [2, pools, 3], [1, 32768, 1]])
        kw['cu_seqlens_k'] = torch.tensor([0, 65535, pools, 32768]).cumsum(0).npu()
        _check_plan(torch, x, kw, parts=parts)
    kw['cu_seqlens_k'] = torch.tensor([0, 65535, MAX_POOLS + 1, 32768]).cumsum(0).npu()
    assert _model_plan(**kw)[1].item() == 2


@pytest.mark.parametrize('batch,capacity', [(1, None), (8, MAX_POOLS), (16, MAX_POOLS), (32, None)])
def test_metadata_rejects_dynamic_pool_overflow(npu_runtime, aot_runtime, batch, capacity):
    torch, _ = npu_runtime
    pools = torch.full((batch,), MAX_POOLS, dtype=torch.int32)
    pools[-1] += 1
    kw = dict(max_seqlen_q=4096 if batch == 1 else 6, max_seqlen_k=capacity, seqused_k=pools.npu())
    if batch != 1:
        kw['layout_k'] = 'PA_BBND'
    assert _model_plan(pool_tail_k=torch.zeros_like(pools).npu(), **kw)[1].item() == 2


@pytest.mark.parametrize('batch', [1, 8], ids=['prefill-bsnd-b1-q4096', 'decode-pa-b8-q6'])
def test_metadata_out_with_mixed_length_dtypes_and_invalid_ranges(npu_runtime, aot_runtime, batch):
    import flashinfer
    from itertools import product

    torch, torch_npu = npu_runtime
    args, kw, expected = sample(torch, torch_npu, batch=batch)
    kw.pop('pool_tail_k')
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for tq, tk, tr in product((torch.int32, torch.int64), repeat=3):
            kw.update(
                seqused_q=torch.tensor([kw['max_seqlen_q']] * batch, dtype=tq, device='npu'),
                seqused_k=torch.tensor([2048] if batch == 1 else list(range(513, 521)), dtype=tk, device='npu'),
                pool_tail_k=torch.tensor([i % 4 for i in range(batch)], dtype=tr, device='npu'),
            )
            out = torch.empty(2176, device='npu', dtype=torch.int32)
            assert flashinfer.hy_v4.pool_key_indexer_metadata(*args, **kw, out=out, backend='ascendc') is out
            assert torch.equal(out.cpu(), expected)
        short = dict(kw, seqused_q=torch.full((batch,), 5, device='npu'))
        assert flashinfer.hy_v4.pool_key_indexer_metadata(*args, **short)[:2].tolist() == [GENERAL_VERSION, 0]
        for key, value in [
            ('seqused_q', kw['max_seqlen_q'] + 1),
            ('seqused_k', 2049),
            ('pool_tail_k', 4),
            ('seqused_k', -1),
            ('pool_tail_k', 2**32),
        ]:
            bad = dict(kw, **{key: torch.tensor([value] * batch, device='npu')})
            assert flashinfer.hy_v4.pool_key_indexer_metadata(*args, **bad)[1].item() == 2


def test_metadata_rejects_invalid_attributes_layouts_and_length_vectors(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime
    tail = torch.zeros(1, dtype=torch.int32, device='npu')
    valid = dict(num_heads_q=16, topk=2048, pool_size=4, max_seqlen_q=4096, max_seqlen_k=2048, pool_tail_k=tail)
    for override in (
        dict(topk=128),
        dict(max_seqlen_q=None),
        dict(max_seqlen_k=None),
        dict(max_seqlen_k=MAX_POOLS + 1),
        dict(pool_size=0),
        dict(pool_size=129),
        dict(layout_q='TND'),
        dict(layout_k='PA_BBND'),
        dict(cu_seqlens_q=tail),
        dict(cu_seqlens_k=tail),
        dict(pool_tail_k=None, seqused_q=tail),
        dict(seqused_q=tail.view(1, 1)),
        dict(seqused_k=torch.zeros(1, device='npu')),
        dict(pool_tail_k=tail.repeat(8), seqused_k=tail),
    ):
        with pytest.raises(ValueError):
            flashinfer.hy_v4.pool_key_indexer_metadata(**(valid | override))
