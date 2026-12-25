import pytest

from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import STATUS_SHAPE
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import LEGACY_CORE_SLOTS
from tests.operators.models.hy_v4.pool_key_indexer._support import general_version

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc('Ascend950')]


def _check_row(row, p, winners, current, count):
    # Only the order between historical pools is unspecified.
    end = len(winners) * p
    expected = [list(range(i * p, (i + 1) * p)) for i in sorted(winners)]
    assert sorted(row[:end].reshape(-1, p).tolist()) == expected
    assert row[end : end + count].tolist() == list(range(current * p, current * p + count))
    assert (row[end + count :] == -1).all()


@pytest.mark.parametrize(
    'p,h,top,n,page,rows',
    [
        pytest.param(1, 4, 2048, 65536, 0, 2, id='bsnd-pool1-max-g65536-topk2048'),
        # H16/P4/topk2048 now uses v7 at Q8/G65537. Keep the same lengths and
        # token budget with non-model H8 to retain the General wide-ID regression.
        pytest.param(4, 8, 2048, 65537, 0, 8, id='bsnd-non-model-h8-q8-g65537'),
        pytest.param(4, 16, 2048, 65537, 0, 7, id='bsnd-model-q7-g65537-stays-general'),
        pytest.param(1, 4, 2048, 262144, 0, 1, id='bsnd-pool1-max-g262144-topk2048'),
        pytest.param(3, 8, 1024, 8193, 48, 3, id='pa-block48-pool3-past-8k-g8193'),
        pytest.param(7, 32, 512, 32769, 80, 1, id='pa-block80-pool7-past-32k-g32769'),
        pytest.param(128, 64, 512, 65536, 1024, 1, id='pa-max-block1024-pool128-g65536'),
        pytest.param(17, 16, 2048, 16385, 16, 33, id='pa-block16-pool17-past-16k-g16385-q33'),
        pytest.param(127, 4, 512, 66, 0, 8192, id='bsnd-pool127-legacy-max-query-q8192'),
        pytest.param(127, 4, 512, 259, 0, 32768, id='bsnd-pool127-max-query-q32768'),
    ],
)
def test_general_window_logical_ids_for_random_scores_and_ties(
    npu_runtime, aot_runtime, pki_core_groups, p, h, top, n, page, rows
):
    """Exact logical-ID oracle, independent of the device's selection order."""
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status

    torch, _ = npu_runtime
    q = torch.ones(1, rows, h, 128).to(torch.float8_e4m3fn).npu()
    w = torch.ones(q.shape[:-1]).npu()
    tail = torch.tensor([p - 1]).npu()
    block = page or n
    width = (n + block - 1) // block
    k = torch.ones(width, block, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    rng = torch.Generator().manual_seed(950)
    table = torch.randperm(width, generator=rng, dtype=torch.int32)
    scale = torch.randint(-512, 512, (width, block, 1), generator=rng).float()
    if not page and n > 65536:
        # Force high IDs above all random scores, but never score the current pool.
        scale[0, 65536] = scale[0, -1] = 1024
    kw, mk = {}, {}
    if page:
        lengths = torch.tensor([n]).npu()
        kw.update(block_table=table[None].npu())
        mk.update(layout_k='PA_BBND', seqused_k=lengths)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        h, top, p, max_seqlen_q=rows, max_seqlen_k=n, pool_tail_k=tail, **mk
    )
    assert plan[:2].tolist() == [general_version(pki_core_groups), 0]
    paired = not page and h <= 32 and n <= 65536 and rows % 2 == 0 and rows >= 2 * pki_core_groups
    assert plan[14].item() == pki_core_groups * (2 if paired else 1)
    wide = pki_core_groups > LEGACY_CORE_SLOTS
    assert plan[9].item() == (pki_core_groups if wide else 0)
    assert not plan[(2064 if wide else 2080) + 3 * pki_core_groups :].cpu().any()
    status = plan.new_empty(STATUS_SHAPE)
    if (p, h, n, page, rows) == (7, 32, 32769, 80, 1) and pki_core_groups >= 4:
        # This General case really merges, including idle AIVs at a narrow launch.
        assert plan[15].item() == 1
    for tied in (False, True):
        if tied:
            scale.fill_(-1)
        scores = scale[table.long()].flatten() * 128 * h
        scores = ((scores.view(torch.int32) + 32768) & -65536).view(torch.float32)
        status.fill_(-99)
        status[0, 15] = 2 * pki_core_groups
        with validation_status(status):
            out, _ = flashinfer.hy_v4.pool_key_indexer(
                q,
                k,
                w,
                w,
                scale.npu(),
                pool_size=p,
                topk=top,
                metadata=plan,
                **kw,
            )
        check_status(status)
        assert not status.cpu().any()
        got = out.cpu()[0]
        for r in sorted({0, rows // 2, rows - 1}):
            pos = n * p + p - 1 - rows + r
            hist = pos // p
            ids = scores[:hist].argsort(descending=True, stable=True)[: top // p - 1]
            _check_row(got[r], p, ids.tolist(), hist, pos % p + 1)
        if not tied and not page and n > 65536:
            assert p * 65536 in got[-1, : top - p : p]


def test_general_tnd_long_history_uses_request_local_ids(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime
    base, total = 65537, 65537 + 262143
    q = torch.ones(3, 4, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(total, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    ks = torch.ones(total, 1)
    ks[65536] = ks[-1] = 4
    ks[base + 131072] = 2
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        4,
        512,
        128,
        torch.tensor([1, 1]).npu(),
        layout_q='TND',
        cu_seqlens_q=torch.tensor([0, 1, 3]).npu(),
        cu_seqlens_k=torch.tensor([0, base, total]).npu(),
    )
    out, _ = flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks.npu(), 512, 128, plan)
    first, before, after = out.cpu()
    _check_row(first, 128, [0, 1, 65536], 65537, 1)
    # The last complete pool moves from the mandatory prefix into the scored history.
    _check_row(before, 128, [0, 1, 131072], 262142, 128)
    _check_row(after, 128, [0, 131072, 262142], 262143, 1)


def test_general_pa16_max_width_cross_window_cutoff(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime
    q = torch.ones(3, 1, 4, 128).to(torch.float8_e4m3fn).npu()
    w = torch.ones(q.shape[:-1]).npu()
    pages = torch.randperm(16384, generator=torch.Generator().manual_seed(950), dtype=torch.int32)
    pages[[8191, 12288]] = pages[[8191, 12288]].sort(descending=True).values
    table = torch.stack((pages.roll(1), pages, pages))
    k = torch.ones(16384, 16, 1, 128, dtype=torch.int8)
    ks = torch.ones(16384, 16, 1)
    k[pages[-1], 15] = 8  # Logical pool 262143, or 15 in the short request.
    ks[pages[4096], 0] = 4  # 65536
    # 131071 beats 196608 after BF16 rounding despite a lower raw score and higher physical page.
    ks[pages[8191], 15] = 2
    ks[pages[12288], 0] = 2 + 1 / 512
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        4,
        512,
        128,
        torch.tensor([1, 0, 127]).npu(),
        max_seqlen_q=1,
        layout_k='PA_BBND',
        seqused_k=torch.tensor([17, 262143, 262144]).npu(),
    )
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        q, k.to(q.dtype).npu(), w, w, ks.npu(), 512, 128, plan, block_table=table.npu()
    )
    short, aligned, full = out.cpu()[:, 0]
    _check_row(short, 128, [0, 1, 15], 17, 1)
    _check_row(aligned, 128, [65536, 131071, 196608], 262142, 128)
    _check_row(full, 128, [65536, 131071, 262143], 262144, 127)


def test_rejects_oversized_bsnd_query(npu_runtime, aot_runtime):
    import flashinfer
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch, _ = npu_runtime
    with FakeTensorMode():
        q = torch.empty(1, 32769, 16, 128, device='npu', dtype=torch.float8_e4m3fn)
        k = q.new_empty((1, 10000, 1, 128))
        w = q.new_empty(q.shape[:-1], dtype=torch.float32)
        plan = w.new_empty(2176, dtype=torch.int32)
        with pytest.raises(ValueError, match='Q'):
            flashinfer.hy_v4.pool_key_indexer(q, k, w, w, w.new_empty(k.shape[:-1]), 2048, 4, plan)


@pytest.mark.parametrize(
    'shape,width',
    [
        pytest.param((1, 262145, 1, 128), 0, id='bsnd-too-many-pools'),
        pytest.param((256 * 262144 + 1, 1, 128), 0, id='tnd-too-many-total-pools'),
        pytest.param((1, 16, 1, 128), 16385, id='pa-table-too-wide'),
    ],
)
def test_general_rejects_oversized_key_storage(npu_runtime, aot_runtime, shape, width):
    import flashinfer
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch, _ = npu_runtime
    with FakeTensorMode():
        k = torch.empty(shape, device='npu', dtype=torch.float8_e4m3fn)
        q = k.new_empty((1, 4, 128) if k.ndim == 3 else (1, 1, 4, 128))
        w = q.new_empty(q.shape[:-1], dtype=torch.float32)
        ks = w.new_empty(k.shape[:-1])
        plan = w.new_empty(2176, dtype=torch.int32)
        table = plan.new_empty(1, width) if width else None
        with pytest.raises(ValueError, match='block_table' if width else 'pools'):
            flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 512, 128, plan, block_table=table)


@pytest.mark.parametrize(
    'layout,p,h,k,g',
    [
        pytest.param('BSND', 3, 4, 512, 180, id='bsnd-pool3-topk512-partial-budget'),
        pytest.param('TND', 127, 8, 1024, 11, id='tnd-pool127-empty-middle-request'),
        pytest.param('PA_BBND', 5, 32, 512, 120, id='pa-block48-pool5-partial-last-page'),
        pytest.param('BSND', 128, 64, 2048, 0, id='bsnd-max-pool128-tail-only'),
        pytest.param('BSND', 1, 16, 512, 525, id='bsnd-single-token-pools-over-budget'),
    ],
)
def test_general_path_causal_token_membership_and_padding(npu_runtime, aot_runtime, layout, p, h, k, g):
    import flashinfer

    torch, _ = npu_runtime
    packed, pa = layout == 'TND', layout == 'PA_BBND'
    rows = 3
    tail = min(p - 1, 3)
    q = torch.ones((2, rows, h, 128)).to(torch.float8_e4m3fn)
    keys = torch.ones((2, g, 1, 128)).to(q.dtype)
    scales = torch.arange(g, dtype=torch.float32).repeat(2, 1).unsqueeze(-1)
    args = {}
    if packed:
        q, keys, scales = [x.flatten(0, 1) for x in (q, keys, scales)]
    if pa:
        keys = torch.ones(6, 48, 1, 128).to(q.dtype)
        scales = torch.arange(144, dtype=torch.float32).repeat(2, 1).reshape(6, 48, 1)
        args.update(block_table=torch.arange(6, dtype=torch.int32).reshape(2, 3).npu())
    w = torch.ones(q.shape[:-1]).npu()
    tails = torch.tensor([tail, 0, tail] if packed else [tail, tail]).npu()
    lengths = dict(max_seqlen_q=rows, max_seqlen_k=g)
    if pa:
        lengths = dict(seqused_q=torch.tensor([rows, rows]).npu(), seqused_k=torch.tensor([g, g]).npu())
    if packed:
        lengths = dict(cu_seqlens_q=torch.tensor([0, 3, 3, 6]).npu(), cu_seqlens_k=torch.tensor([0, g, g, 2 * g]).npu())
    args['metadata'] = flashinfer.hy_v4.pool_key_indexer_metadata(
        h,
        k,
        p,
        layout_q='TND' if packed else 'BSND',
        layout_k=layout if pa else None,
        pool_tail_k=tails,
        **lengths,
    )
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        q.npu(),
        keys.npu(),
        w,
        w,
        scales.npu(),
        topk=k,
        pool_size=p,
        **args,
    )
    for i, row in enumerate(out.cpu().reshape(-1, k)):
        end = g * p + tail - rows + i % rows + 1
        history = (end - 1) // p
        scores = torch.arange(history, dtype=torch.float32) * h * 128
        scores = ((scores.view(torch.int32) + 32768) & -65536).view(torch.float32)
        ids = scores.argsort(descending=True, stable=True)[: k // p - 1]
        want = [int(j) * p + d for j in ids for d in range(p)] + list(range(history * p, end))
        assert sorted(row[: len(want)].tolist()) == sorted(want)
        assert (row[len(want) :] == -1).all()


def test_bsnd_max_batch256_all_pool128_tail_lengths(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden

    torch, _ = npu_runtime
    q = torch.ones(256, 1, 4, 128).to(torch.float8_e4m3fn).npu()
    k = q[:, :, :1].contiguous()
    w = torch.ones(q.shape[:-1]).npu()
    tails = torch.arange(256).remainder(128)
    opts = dict(num_heads_q=4, topk=512, pool_size=128, max_seqlen_q=1, max_seqlen_k=1)
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(**opts, pool_tail_k=tails.npu())
    lengths = torch.stack((torch.ones_like(tails), torch.ones_like(tails), tails), dim=1)
    snapshot = plan.cpu()
    assert torch.equal(snapshot, golden(torch, lengths, core_groups=pki_core_groups, options=opts))
    args = q, k, w, w, w[:, :, :1].contiguous(), 512, 128
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        *args,
        metadata=plan,
    )
    ids = torch.arange(512)[None, :].expand(256, -1)
    assert torch.equal(out.cpu()[:, 0], torch.where(ids < 128 + tails[:, None], ids, -1))

    # A mismatched version would read a differently aligned row-job array.
    # Flip only the wire tag, then verify rejection without interpreting jobs.
    plan[0] = 5 if snapshot[0].item() == 8 else 8
    with validation_status(plan.new_full(STATUS_SHAPE, -99)) as status:
        bad, _ = flashinfer.hy_v4.pool_key_indexer(*args, metadata=plan)
    with pytest.raises(ValueError, match='length or plan'):
        check_status(status)
    assert (bad.cpu() == -1).all()


def test_fast_v7_decode_pa_pads_unused_query_rows_when_only_one_is_valid(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime
    q = torch.ones(8, 6, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, 16, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    lengths = torch.ones(8, dtype=torch.int32).npu()
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        max_seqlen_q=6,
        max_seqlen_k=16,
        layout_k='PA_BBND',
        seqused_q=lengths,
        seqused_k=lengths,
        pool_tail_k=lengths,
    )
    assert plan[:2].tolist() == [7, 0] and plan[14].item() == 3
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        q,
        k,
        w,
        w,
        torch.ones(1, 16, 1).npu(),
        2048,
        4,
        metadata=plan,
        block_table=torch.zeros(8, 1, dtype=torch.int32).npu(),
    )
    expected = torch.full((8, 6, 2048), -1, dtype=torch.int32)
    expected[:, 0, :5] = torch.arange(5)
    assert torch.equal(out.cpu(), expected)


def test_fast_v7_pa_rejects_bad_used_pages_and_insufficient_table_capacity(npu_runtime, aot_runtime):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

    torch, _ = npu_runtime
    q = torch.ones(2, 19, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(34, 16, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    ks = torch.arange(544, dtype=torch.float32).view(34, 16, 1).npu()
    table = torch.stack((torch.arange(34, dtype=torch.int32), torch.arange(33, -1, -1, dtype=torch.int32)))
    table[1, -1] = -1  # Not used by G=513, and must not invalidate the request.
    table = table.npu()
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        table.new_tensor([3, 0]),
        max_seqlen_q=19,
        seqused_q=table.new_tensor([17, 5]),
        seqused_k=table.new_tensor([529, 513]),
        layout_k='PA_BBND',
    )
    assert plan[:2].tolist() == [7, 0] and plan[14].item() == 3
    status = plan.new_empty(STATUS_SHAPE)
    dst = plan.new_empty((2, 19, 2048)), w.new_empty(0)

    def run(pages):
        dst[0].fill_(-99)
        with validation_status(status):
            return flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan, block_table=pages, out=dst)[0].cpu()

    good = run(table)
    check_status(status)
    # Row zero of request 0 has 525 historical pools, with increasing scores at the cutoff.
    _check_row(good[0, 0], 4, range(14, 525), 525, 3)
    # Row zero of request 1 can fit the entire visible prefix.
    _check_row(good[1, 0], 4, range(511), 511, 4)
    assert (good[0, 17:] == -1).all() and (good[1, 5:] == -1).all()

    for col, bad_page in ((0, -1), (33, 34)):
        broken = table.clone()
        broken[0, col] = bad_page
        actual = run(broken)
        with pytest.raises(ValueError, match='page or capacity'):
            check_status(status)
        assert (actual[0] == -1).all()
        assert torch.equal(actual[1], good[1])

    # The same plan now needs 529 pools from a table that can only hold 528.
    actual = run(table[:, :-1].contiguous())
    with pytest.raises(ValueError, match='stale PKI metadata'):
        check_status(status)
    assert (actual == -1).all()


def test_bsnd_pool32_random_fp8_scores_select_bf16_top_history(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime
    gen = torch.Generator().manual_seed(895)
    q = torch.randn(1, 2, 8, 128, generator=gen).to(torch.float8_e4m3fn)
    k = torch.randn(1, 64, 1, 128, generator=gen).to(q.dtype)
    w = torch.randn(1, 2, 8, generator=gen)
    qs = torch.rand(w.shape, generator=gen)
    ks = torch.rand(1, 64, 1, generator=gen)
    tail = torch.tensor([2]).npu()
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(8, 512, 32, max_seqlen_q=2, max_seqlen_k=64, pool_tail_k=tail)
    out, _ = flashinfer.hy_v4.pool_key_indexer(
        q.npu(),
        k.npu(),
        w.npu(),
        qs.npu(),
        ks.npu(),
        512,
        32,
        metadata=plan,
    )
    scores = ((q.float() @ k[0, :, 0].float().T).relu() * (w * qs)[..., None]).sum(2) * ks.flatten()
    scores = ((scores.view(torch.int32) + 32768) & -65536).view(torch.float32)
    ids = scores.argsort(descending=True, stable=True)[..., :15]
    assert torch.equal(out.cpu()[..., 0:480:32].sort().values, 32 * ids.sort().values)


def test_tnd_pa_graph_replays_length_changes_and_reports_bad_pages_and_offsets(npu_runtime, aot_runtime):
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status
    import flashinfer

    torch, _ = npu_runtime
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q = torch.ones(2, 64, 128).to(torch.float8_e4m3fn).npu()
        k = torch.ones(2, 1024, 1, 128).to(q.dtype).npu()
        w = torch.ones(2, 64).npu()
        scales = torch.ones(2, 1024, 1).npu()
        table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32).npu()
        lengths = torch.tensor([1025, 0]).npu()
        cu = torch.tensor([0, 1, 2]).npu()
        tail = torch.tensor([1, 1]).npu()

        def run():
            plan = flashinfer.hy_v4.pool_key_indexer_metadata(
                64,
                512,
                128,
                layout_q='TND',
                layout_k='PA_BBND',
                cu_seqlens_q=cu,
                seqused_k=lengths,
                pool_tail_k=tail,
            )
            return flashinfer.hy_v4.pool_key_indexer(
                q,
                k,
                w,
                w,
                scales,
                metadata=plan,
                topk=512,
                pool_size=128,
                block_table=table,
            )[0]

        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with validation_status(table.new_empty(STATUS_SHAPE)) as status, torch.npu.graph(graph, stream=stream):
            result = run()
        graph.replay()
        assert result[0, :384].cpu().sort().values.tolist() == list(range(384))
        assert result[:, 384].tolist() == [1025 * 128, -1]
        lengths.copy_(torch.tensor([0, 1024]).npu())
        graph.replay()
        assert result[:, 384].tolist() == [-1, 1024 * 128]
        table.fill_(-1)
        graph.replay()
        with pytest.raises(ValueError, match='page'):
            check_status(status)
        assert (result[1].cpu() == -1).all()
        cu[1:].fill_(3)
        graph.replay()
        with pytest.raises(ValueError, match='length'):
            check_status(status)
        assert (result.cpu() == -1).all()


def test_tnd_query_prefix_rejects_invalid_offsets_but_accepts_empty_request(npu_runtime, aot_runtime):
    import flashinfer

    torch, _ = npu_runtime

    def plan(q):
        return flashinfer.hy_v4.pool_key_indexer_metadata(
            4,
            512,
            3,
            layout_q='TND',
            layout_k='TND',
            max_seqlen_q=3,
            max_seqlen_k=2,
            cu_seqlens_q=torch.tensor(q).npu(),
            cu_seqlens_k=torch.tensor([0, 1, 2]).npu(),
            pool_tail_k=torch.tensor([0, 0]).npu(),
        )

    with pytest.raises(ValueError):
        plan([1, 2])
    for q in ([1, 2, 3], [0, 2, 1], [0, 4, 5]):
        assert plan(q)[1].item() == 2
    assert plan([0, 0, 2])[1].item() == 0


@pytest.mark.parametrize('batch', [7, 8])
def test_fast_decode_pa_isolates_bad_pages_and_snapshots_tail(npu_runtime, aot_runtime, pki_core_groups, batch):
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status
    from tests.operators.models.hy_v4.pool_key_indexer._support import assert_q6_header
    import flashinfer

    torch, _ = npu_runtime
    q = torch.ones(batch, 6, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, 16, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    scales = torch.ones(k.shape[:-1]).npu()
    lengths = torch.full((batch,), 6144, dtype=torch.int32).npu()
    tail = torch.zeros(batch, dtype=torch.int64).npu()
    table = torch.zeros(batch, 384, dtype=torch.int32).npu()
    plan = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        seqused_k=lengths,
        pool_tail_k=tail,
        max_seqlen_q=6,
        max_seqlen_k=6144,
        layout_k='PA_BBND',
    )
    assert_q6_header(plan.cpu(), batch, 6144, pki_core_groups)

    def run():
        return flashinfer.hy_v4.pool_key_indexer(
            q,
            k,
            w,
            w,
            scales,
            2048,
            4,
            block_table=table,
            metadata=plan,
        )[0].cpu()

    status = table.new_empty(STATUS_SHAPE)
    status.fill_(-99)
    status[0, 15] = 2 * pki_core_groups
    with validation_status(status):
        ref = run()
    check_status(status)
    assert not status.cpu().any()
    assert (ref[:, :, 0] >= 0).all()
    for page in (0, 192, 383):
        table[0, page] = -1
        with validation_status(status):
            out = run()
        with pytest.raises(ValueError, match='page'):
            check_status(status)
        assert (out[0] == -1).all()
        assert torch.equal(out[1:], ref[1:])
        table[0, page] = 0
    tail[0] = 1
    with validation_status(status):
        out = run()
    check_status(status)
    assert not status.cpu().any()
    assert torch.equal(out, ref)
    for old_version in (2, 4):
        plan[0] = old_version
        with validation_status(status):
            assert (run() == -1).all()
        with pytest.raises(ValueError):
            check_status(status)


def test_bsnd_dynamic_stride_and_plan_contract(npu_runtime, aot_runtime):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status

    torch, _ = npu_runtime
    q = torch.ones(2, 5, 4, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(2, 3, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    ks = torch.ones(k.shape[:-1]).npu()
    lengths = dict(
        pool_tail_k=torch.tensor([0, 1]).npu(),
        seqused_q=torch.tensor([2, 3]).npu(),
        seqused_k=torch.tensor([1, 2]).npu(),
    )
    status = torch.empty(STATUS_SHAPE, dtype=torch.int32, device='npu')

    def run(h=4, budget=512, p=4, version=None, **kw):
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(h, budget, p, **(lengths | kw))
        if version is not None:
            plan[0] = version
        with validation_status(status):
            return flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 512, 4, metadata=plan)[0].cpu()

    out = run()
    check_status(status)
    for b, counts in enumerate([[3, 4, 0, 0, 0], [7, 8, 9, 0, 0]]):
        for j, count in enumerate(counts):
            assert out[b, j, :count].tolist() == list(range(count))
            assert (out[b, j, count:] == -1).all()
    for bad in (
        dict(h=8),
        dict(budget=1024),
        dict(p=5),
        dict(version=3),
        dict(max_seqlen_q=4),
        dict(max_seqlen_k=4),
        dict(seqused_k=torch.tensor([4, 2]).npu()),
        dict(seqused_q=torch.tensor([2, 6]).npu()),
    ):
        assert (run(**bad) == -1).all()
        with pytest.raises(ValueError):
            check_status(status)
