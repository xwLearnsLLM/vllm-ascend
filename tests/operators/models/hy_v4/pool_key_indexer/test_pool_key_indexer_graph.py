"""A5 public ACL Graph regression, independent of the QLI benchmark."""

import pytest
import torch

from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import PLAN_WORDS, STATUS_SHAPE
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import (
    BALANCED_CORE_GROUPS,
    BALANCED_DECODE,
    FAST_VERSION,
    PREFILL_WIDE_VERSION,
    TILED_VERSION,
)
from tests.operators.models.hy_v4.pool_key_indexer._support import assert_q6_header, general_version, prefill_version

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc('Ascend950')]


@pytest.mark.parametrize('batch,stride', [(8, 6), (8, 9), (16, 6), (16, 9)])
def test_decode_empty_history_replay(npu_runtime, aot_runtime, pki_core_groups, batch, stride):
    import flashinfer
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import golden, canonicalize_output
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status

    q = torch.ones(batch, stride, 16, 128).to(torch.float8_e4m3fn)
    k = torch.ones(1, 128, 1, 128).to(q.dtype)
    w = torch.ones(q.shape[:-1])
    ks = torch.ones(k.shape[:-1])
    table = torch.zeros(batch, 235, dtype=torch.int32)
    qd, kd, wd, sd, pages = (x.npu() for x in (q, k, w, ks, table))
    rows = torch.full((batch,), 6, dtype=torch.int32).npu()
    lengths = rows.new_ones(batch)
    tail = rows.new_full((batch,), 2)
    status = rows.new_empty(STATUS_SHAPE)

    def run():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16, 2048, 4, tail, seqused_q=rows, seqused_k=lengths, layout_k='PA_BBND'
        )
        return plan, flashinfer.hy_v4.pool_key_indexer(qd, kd, wd, wd, sd, 2048, 4, plan, block_table=pages)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            plan, out = run()
        for active, counts in [
            (6, [1] * 8),
            (6, [1, 2, 3, 4, 4096, 8192, 16385, 30000]),
            (6, [1, 1, 1, 1, 1, 1, 1, 30000]),
            (5, [1, 2, 3, 4, 127, 128, 129, 513]),
            (6, [1, 2, 3, 4, 127, 128, 129, 513]),
        ]:
            pools = torch.tensor(counts * (batch // 8))
            residual = (pools == 1).long() * 2
            rows.fill_(active)
            lengths.copy_(pools.npu())
            tail.copy_(residual.npu())
            graph.replay()
            check_status(status)
            words = plan.cpu()
            header = words[:16]
            if active == 6:
                assert_q6_header(words, batch, max(counts), pki_core_groups)
            else:
                assert header[:3].tolist() == [TILED_VERSION, 0, pki_core_groups] and header[14].item() == 3
            ref, _ = golden(torch, q[:, :active], k, w[:, :active], residual, w[:, :active], ks, pools, table)
            got = out.cpu()
            canonicalize_output(0, got[:, :active], ref)
            assert (got[:, active:] == -1).all()


@pytest.mark.parametrize('case', ['pa-decode-to-prefill', 'dense-multi-batch-prefill', 'pa-beyond-active-cores'])
def test_joint_replay_switches_query_blocks(npu_runtime, aot_runtime, pki_core_groups, case):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, golden

    paged = case != 'dense-multi-batch-prefill'
    if case == 'pa-beyond-active-cores':
        stride, page, width = 9, 32, 5
        batch = pki_core_groups + 1
        pools = [8 + (11 * b) % 128 for b in range(batch)]
        cases = [
            ([6] * batch, FAST_VERSION),
            ([1 + b % 8 for b in range(batch - 1)] + [9], TILED_VERSION),
            ([6] * batch, FAST_VERSION),
        ]
    elif paged:
        stride, page, width = 12, 32, 33
        # Cover empty history, the 511-history-pool cutoff and a partial last page.
        pools = [2, 511, 512, 513, 529, 577, 768, 1025]
        cases = [
            ([6] * 8, FAST_VERSION),
            ([1, 8, 2, 7, 3, 6, 4, 5], TILED_VERSION),
            ([8] * 8, TILED_VERSION),
            ([9, 10, 11, 12, 9, 10, 11, 12], TILED_VERSION),
            ([6] * 8, FAST_VERSION),
        ]
    else:
        stride, page, width = 2 * pki_core_groups + 9, 0, 0
        pools = [5, 513, 1025]
        # First replay: 57, 56, 55 padding rows at C=28. The second request
        # starts at a misaligned lane after one full 56-lane turn plus one row.
        cases = [
            ([8, 9, 10], TILED_VERSION),
            ([7, 5, 6], general_version(pki_core_groups)),
            ([17, 8, 11], TILED_VERSION),
        ]

    batch = len(pools)
    capacity = page * width if paged else max(pools)
    rng = torch.Generator().manual_seed(759)
    q = torch.randint(-3, 4, (batch, stride, 16, 128), generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)
    kshape = (width, page, 1, 128) if paged else (batch, capacity, 1, 128)
    k = torch.randint(-3, 4, kshape, generator=rng, dtype=torch.int8).to(q.dtype)
    w = torch.randint(-4, 5, q.shape[:-1], generator=rng).float()
    qs = torch.randint(1, 5, w.shape, generator=rng).float() / 4
    ks = torch.randint(1, 5, k.shape[:-1], generator=rng).float() / 4
    inputs = tuple(x.npu() for x in (q, k, w, qs, ks))
    table = torch.stack([torch.randperm(width, generator=rng, dtype=torch.int32) for _ in pools]) if paged else None
    pages = table.npu() if paged else None
    counts = torch.tensor(pools, dtype=torch.int32)
    rows = torch.tensor(cases[0][0], dtype=torch.int32).npu()
    used = counts.npu()
    tail = rows.new_zeros(batch)
    status = rows.new_empty(STATUS_SHAPE)

    def run():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            tail,
            seqused_q=rows,
            seqused_k=used,
            max_seqlen_q=stride,
            max_seqlen_k=capacity,
            layout_k='PA_BBND' if paged else 'BSND',
        )
        return plan, flashinfer.hy_v4.pool_key_indexer(*inputs, 2048, 4, plan, block_table=pages)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            plan, out = run()

        # Preserve device addresses and keep updates and readbacks outside capture.
        for step, (lengths, version) in enumerate(cases):
            residual = (torch.arange(batch, dtype=torch.int32) + step) % 4
            rows.copy_(torch.tensor(lengths, dtype=torch.int32).npu())
            tail.copy_(residual.npu())
            plan.fill_(-99)
            out.fill_(-99)
            status.fill_(-99)
            status[0, 15] = 2 * pki_core_groups
            graph.replay()
            check_status(status)
            assert not status.cpu().any()
            words = plan.cpu()
            header = words[:16]
            assert header[:2].tolist() == [version, 0], lengths
            if version == TILED_VERSION:
                assert header[2].item() == pki_core_groups and header[14].item() == (3 if paged else 2)
                assert header[4].item() == sum((n + 7) // 8 for n in lengths)
            elif version == FAST_VERSION:
                assert_q6_header(words, batch, max(pools), pki_core_groups)
            else:
                assert header[14].item() == pki_core_groups

            got = out.cpu()
            for b, (n, g) in enumerate(zip(lengths, pools, strict=True)):
                req = slice(b, b + 1)
                key, scale = (k, ks) if paged else (k[req, :g], ks[req, :g])
                expected, _ = golden(
                    torch,
                    q[req, :n],
                    key,
                    w[req, :n],
                    residual[req],
                    qs[req, :n],
                    scale,
                    counts[req] if paged else None,
                    table[req] if paged else None,
                )
                canonicalize_output(0, got[req, :n], expected)
                assert (got[b, n:] == -1).all(), (lengths, b)


def test_dense_graph_replays_general_packed_prefill_and_v7_with_dirty_status(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden as plan_golden

    cores = pki_core_groups
    # Exactly one spare launch with enough history to merge it, plus an odd Q tail.
    stride, capacity = 8 * (cores + 1) + 1, 65537
    q = torch.ones(1, stride, 16, 128, dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, capacity, 1, 128, dtype=torch.int8).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device=q.device)
    scale = torch.ones(k.shape[:-1], device=q.device)
    lengths = torch.tensor([stride], dtype=torch.int32, device=q.device)
    used = lengths.new_full((1,), 4096)
    tail = lengths.new_ones(1)
    status = lengths.new_empty(STATUS_SHAPE)
    plan = lengths.new_empty(PLAN_WORDS)
    dst = lengths.new_empty((1, stride, 2048)), w.new_empty(0)
    options = dict(seqused_q=lengths, seqused_k=used, max_seqlen_q=stride, max_seqlen_k=capacity)

    def run():
        flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail, out=plan, **options)
        flashinfer.hy_v4.pool_key_indexer(q, k, w, w, scale, 2048, 4, plan, out=dst)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            run()
        packed_version = prefill_version(cores)
        for active, pools, version in (
            (stride, 4096, packed_version),
            (7, 4096, general_version(cores)),
            (9, capacity, TILED_VERSION),
            (stride, 4096, packed_version),
        ):
            lengths.fill_(active)
            used.fill_(pools)
            plan.fill_(-99)
            dst[0].fill_(-99)
            status.fill_(-99)
            status[0, 15] = 2 * cores
            graph.replay()
            words = plan.cpu()
            assert words[:2].tolist() == [version, 0]
            torch.testing.assert_close(
                words,
                plan_golden(torch, torch.tensor([[active, pools, 1]]), core_groups=cores, options=options),
                atol=0,
                rtol=0,
            )
            if version == packed_version and cores >= 4:
                wave = 120 if version == PREFILL_WIDE_VERSION else 116
                assert words[wave].item() >= 4 and words[wave + 1].item() == 8
            assert not status.cpu().any()  # Includes the software counter and inactive status rows.

            # All historical scores tie; select the earliest 511 complete pools.
            expected = torch.full((1, stride, 2048), -1, dtype=torch.int32)
            expected[:, :active, :2044] = torch.arange(2044)
            pos = 4 * pools + 1 - active + torch.arange(active)[:, None]
            current = 4 * (pos // 4) + torch.arange(4)
            expected[:, :active, 2044:] = torch.where(current <= pos, current, -1)
            canonicalize_output(0, dst[0].cpu(), expected)


@pytest.mark.parametrize('batch', [8, 16])
def test_padded_decode_matches_packed_rows(npu_runtime, aot_runtime, pki_core_groups, batch):
    """Padding must not change which Q, scales or split-K lists a request reads."""
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import validation_status, check_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import canonicalize_output, golden

    torch, _ = npu_runtime
    rng = torch.Generator().manual_seed(382)
    stride, active, page = 9, 6, 32
    last = 65536 if batch == 8 else 30000  # Inclusive upper bound of narrow Q6 compact.
    lengths = torch.tensor([1, 513, 1, 2, 4097, 8192, 16385, last] * (batch // 8), dtype=torch.int32)
    tails = torch.where(lengths == 1, 2, 0)
    width = (int(lengths.max()) + page - 1) // page
    table = torch.stack([torch.randperm(width, generator=rng, dtype=torch.int32) for _ in range(batch)])
    q = torch.randint(-3, 4, (batch, stride, 16, 128), generator=rng).to(torch.float8_e4m3fn)
    k = torch.randint(-3, 4, (width, page, 1, 128), generator=rng).to(q.dtype)
    w = torch.randint(-4, 5, q.shape[:-1], generator=rng).float()
    qs = torch.randint(1, 5, w.shape, generator=rng).float() / 4
    ks = torch.randint(1, 5, k.shape[:-1], generator=rng).float() / 4
    expected, _ = golden(torch, q[:, :active], k, w[:, :active], tails, qs[:, :active], ks, lengths, table)
    inputs = tuple(x.npu() for x in (q, k, w, qs, ks))
    rows = lengths.new_full((batch,), active).npu()
    for capacity in (None, stride):
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16, 2048, 4, tails.npu(), seqused_q=rows, seqused_k=lengths.npu(), max_seqlen_q=capacity, layout_k='PA_BBND'
        )
        assert_q6_header(plan.cpu(), batch, int(lengths.max()), pki_core_groups)
        with validation_status(plan.new_empty(STATUS_SHAPE)) as status:
            result, _ = flashinfer.hy_v4.pool_key_indexer(*inputs, 2048, 4, plan, block_table=table.npu())
        check_status(status)
        result = result.cpu()
        canonicalize_output(0, result[:, :active], expected)
        assert (result[:, active:] == -1).all()


def test_joint_dynamic_query_tail(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer

    q = torch.ones(1, 8192, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, 10000, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    ks = torch.ones(k.shape[:-1], device='npu')
    rows = torch.tensor([1008], device='npu')
    pools = rows.new_full((1,), 2048)
    tail = rows.new_zeros(1)

    def run():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail, seqused_q=rows, seqused_k=pools)
        return plan, flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            plan, out = run()
        for length, count in [(8, 2048), (1009, 6657), (2255, 9800), (4097, 6145), (8192, 10000), (1824, 2048)]:
            rows.fill_(length)
            pools.fill_(count)
            tail.fill_(length % 4)
            graph.replay()
            assert plan[:2].tolist() == [prefill_version(pki_core_groups), 0] and 0 < plan[4].item() <= 256
            result = out.cpu()[0]
            assert (result[length:] == -1).all()
            assert (result[:length, :2044].sort().values == torch.arange(2044)).all()
            pos = count * 4 + length % 4 - length + torch.arange(length)[:, None]
            last = pos // 4 * 4 + torch.arange(4)
            assert torch.equal(result[:length, 2044:], torch.where(last <= pos, last, -1))


def test_ambiguous_block_table_contract(npu_runtime, aot_runtime):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

    q = torch.ones(1, 1, 4, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, 16, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    ks = torch.ones(k.shape[:-1], device='npu')
    tail = torch.zeros(1, dtype=torch.int32, device='npu')
    table = tail.view(1, 1)
    status = tail.new_empty(STATUS_SHAPE)
    out = tail.new_empty(1, 1, 512), w.new_empty(0)
    meta = flashinfer.hy_v4.pool_key_indexer_metadata
    dense = meta(4, 512, 4, tail, max_seqlen_q=1, max_seqlen_k=16)
    paged = meta(4, 512, 4, tail, max_seqlen_q=1, layout_k='PA_BBND', seqused_k=tail.new_full((1,), 16))
    plan = dense.clone()

    def run(**kwargs):
        return flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 512, 4, plan, **kwargs)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), validation_status(status):
        for snapshot, args in [(paged, {}), (paged, dict(block_table=None)), (dense, dict(block_table=table))]:
            plan.copy_(snapshot)
            for dst in (None, out):
                assert (run(out=dst, **args).cpu() == -1).all()
                with pytest.raises(ValueError, match='block_table'):
                    check_status(status)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = run(out=out)
        for snapshot in (dense, paged, dense):
            plan.copy_(snapshot)
            graph.replay()
            if snapshot is paged:
                with pytest.raises(ValueError, match='block_table'):
                    check_status(status)
                assert (result.cpu() == -1).all()
            else:
                check_status(status)
                assert result[0, 0, 63].item() == 63


def test_dynamic_prefill_windows(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer

    q = torch.ones(1, 4096, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(1, 10000, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    ks = torch.ones(k.shape[:-1], device='npu')
    used = torch.tensor([6144], dtype=torch.int32, device='npu')
    rows = used.new_full((1,), 4096)
    tail = used.new_zeros(1)

    def run():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(16, 2048, 4, tail, seqused_q=rows, seqused_k=used)
        return plan, flashinfer.hy_v4.pool_key_indexer(q, k, w, w, ks, 2048, 4, plan)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            plan, result = run()
        for pools, residual in [
            (6144, 0),
            (6145, 3),
            (6657, 1),
            (8192, 0),
            (8193, 3),
            (8705, 2),
            (9216, 1),
            (9217, 3),
            (9999, 3),
            (6144, 1),
        ]:
            used.fill_(pools)
            tail.fill_(residual)
            graph.replay()
            snapshot = plan.cpu()
            assert snapshot[:4].tolist() == [prefill_version(pki_core_groups), 0, pki_core_groups, 1]
            assert snapshot[21].item() == pools
            count = snapshot[4].item()
            assert snapshot[80 + pki_core_groups].item() == count
            if pki_core_groups == BALANCED_CORE_GROUPS:
                # Split the earliest eight blocks when their shortest history
                # can support the wave. The other 504 blocks then pack by two.
                assert snapshot[116:118].tolist() == [3, 64]
                assert (count, snapshot[12].item()) == (252, 16)
            for task in snapshot[128 : 128 + count * 8].view(-1, 8).tolist():
                begin, rows, stride = task[1:4]
                step = stride or 8 * pki_core_groups
                first = 4 * pools + residual - 4096 + begin + 7
                ends = [(first + i * step) // 4 for i in range(rows // 8)]
                assert task[4] == ends[-1]
                policy = sum(((h > 6144) + (h > 9216)) << (2 * i) for i, h in enumerate(ends))
                assert task[7] & 0xFFFFFFFF == policy
            got = result.cpu()[0]
            assert (got[:, :2044].sort().values == torch.arange(2044)).all()
            pos = 4 * pools + residual - 4096 + torch.arange(4096)[:, None]
            last = pos // 4 * 4 + torch.arange(4)
            assert torch.equal(got[:, 2044:], torch.where(last <= pos, last, -1))


@pytest.mark.parametrize(
    'paged',
    [
        pytest.param(False, id='prefill-bsnd-b1-q4096-update-query-and-tail'),
        pytest.param(True, id='decode-pa-b8-q6-update-lengths-and-pages'),
    ],
)
def test_graph_replay_matches_eager_with_precomputed_and_joint_plans(npu_runtime, aot_runtime, pki_core_groups, paged):
    import flashinfer

    dev = torch.device('npu', torch.npu.current_device())
    b, s = (8, 6) if paged else (1, 4096)
    cap = 8192 if paged else 2048
    layout = 'PA_BBND' if paged else 'BSND'
    rng = torch.Generator().manual_seed(950)

    def fp8(*shape):
        return torch.randint(-4, 5, shape, generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn).to(dev)

    q = fp8(b, s, 16, 128)
    k = fp8(4096, 16, 1, 128) if paged else fp8(1, cap, 1, 128)
    w = torch.ones(q.shape[:-1], device=dev)
    ks = torch.ones(k.shape[:-1], device=dev)
    tail = torch.zeros(b, device=dev, dtype=torch.int64)
    lengths = torch.full((b,), cap, device=dev, dtype=torch.int64) if paged else None
    pages = torch.arange(4096, dtype=torch.int32).reshape(8, 512).to(dev) if paged else None

    def plan():
        return flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            tail,
            max_seqlen_q=s,
            max_seqlen_k=cap,
            layout_k=layout,
            seqused_k=lengths,
        )

    def main(metadata, query=q):
        return flashinfer.hy_v4.pool_key_indexer(
            query,
            k,
            w,
            w,
            ks,
            2048,
            4,
            metadata,
            block_table=pages,
        )

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        fixed = plan()
        other = fp8(*q.shape)

        def joint():
            shared = plan()
            return shared, *main(shared), *main(shared, other)

        calls = dict(metadata=lambda: (plan(),), precomputed=lambda: main(fixed), joint=joint)
        graphs = {}
        for label, call in calls.items():
            for _ in range(3):
                call()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                outputs = call()
            graphs[label] = graph, outputs

        inputs = [q, tail, fixed] + ([lengths, pages] if paged else [])
        ptrs = [x.data_ptr() for x in inputs]
        previous = None
        old_plan = fixed.cpu()
        for step in ['base', 'q', 'tail', 'lengths', 'pages'] if paged else ['base', 'q', 'tail']:
            if step == 'q':
                q.copy_(other)
            elif step == 'tail':
                tail.fill_(3)
            elif step == 'lengths':
                lengths.fill_(3072)
            elif step == 'pages':
                pages.copy_(pages.flip(1))
            fixed.copy_(plan())
            assert ptrs == [x.data_ptr() for x in inputs]
            expected = fixed.cpu()
            assert expected[1].item() == 0
            for label, (graph, outputs) in graphs.items():
                refs = [x.cpu() for x in calls[label]()]
                for x in outputs:
                    if x.numel():
                        x.fill_(-99)
                graph.replay()
                for got, ref in zip(outputs, refs, strict=True):
                    assert got.dtype == ref.dtype and torch.equal(got.cpu(), ref), (step, label)
                if label == 'precomputed':
                    indices = refs[0]
                elif label == 'joint':
                    assert torch.equal(refs[1], indices)
            if previous is not None:
                assert not torch.equal(indices, previous), step
                assert torch.equal(expected, old_plan) == (step in ('q', 'pages'))
                if step == 'lengths':
                    assert expected[0].item() == old_plan[0].item() == FAST_VERSION
                    mode, old_mode = expected[14].item(), old_plan[14].item()
                    if pki_core_groups == BALANCED_CORE_GROUPS:
                        assert (old_mode, mode) == (BALANCED_DECODE, 0)
                    else:
                        assert old_mode == mode and mode in (0, 1)
                    records = slice(16, 16 + 8 * b)
                    assert old_plan[records].view(b, 8)[:, 5].tolist() == [cap] * b
                    assert expected[records].view(b, 8)[:, 5].tolist() == [3072] * b
                    if mode != 0:
                        # DirectDecode has only request records and capacity words, no task table.
                        assert not expected[128:2064].any()
                        assert torch.equal(expected[128:], old_plan[128:])
                    else:
                        assert not torch.equal(expected[128:], old_plan[128:])
            print(dev, layout, step, 'validated', list(graphs), 'plan', expected[:8].tolist())
            previous, old_plan = indices, expected


@pytest.mark.parametrize(
    'batch,page,capacity',
    [(1, 0, g) for g in (32768, 33231, 33282)] + [(8, 128, 16384), (16, 16, 16384), (16, 128, 16384)],
)
def test_extended_joint_replay(npu_runtime, aot_runtime, batch, page, capacity):
    import flashinfer

    rows = 6 if page else 4096
    rng = torch.Generator().manual_seed(127)
    q = torch.randint(-3, 4, (batch, rows, 16, 128), generator=rng).to(torch.float8_e4m3fn).npu()
    k = torch.randint(-3, 4, (capacity, 1, 128), generator=rng).to(q.dtype).reshape(-1, page or capacity, 1, 128).npu()
    w = torch.ones(q.shape[:-1], device='npu')
    scales = torch.ones(k.shape[:-1], device='npu')
    tail = torch.zeros(batch, dtype=torch.int32, device='npu')
    lengths = tail.new_full((batch,), 8192) if page else None
    table = torch.arange(capacity // page, dtype=torch.int32).repeat(batch, 1).npu() if page else None

    def run():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            tail,
            max_seqlen_q=rows,
            max_seqlen_k=capacity,
            layout_k='PA_BBND' if page else None,
            seqused_k=lengths,
        )
        return flashinfer.hy_v4.pool_key_indexer(q, k, w, w, scales, 2048, 4, plan, block_table=table)[0]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run()
        for residual in (0, 3):
            tail.fill_(residual)
            if page and residual:
                lengths[::2] = 513
                lengths[1::2] = capacity
                table.copy_(table.flip(1))
            expected = run().cpu()
            output.fill_(-99)
            graph.replay()
            assert torch.equal(output.cpu(), expected)
            last = capacity if residual or not page else 8192
            assert expected[-1, -1, 2044].item() == 4 * (last - int(not residual))


def test_decode_graph_switches_between_q6_and_short_query(npu_runtime, aot_runtime, pki_core_groups):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden

    torch, _ = npu_runtime
    q = torch.ones(8, 6, 16, 128).to(torch.float8_e4m3fn).npu()
    k = torch.ones(2, 16, 1, 128).to(q.dtype).npu()
    w = torch.ones(q.shape[:-1]).npu()
    scale = torch.ones(k.shape[:-1]).npu()
    table = torch.zeros(8, 1024, dtype=torch.int32).npu()
    rows = torch.full((8,), 6, dtype=torch.int32).npu()
    pools = torch.tensor([511, 513, 2048, 4096, 4097, 6144, 8192, 16384]).npu()
    tail = torch.arange(8).remainder(4).npu()
    status16, status32 = (rows.new_empty(STATUS_SHAPE) for _ in range(2))

    def joint():
        plan = flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            max_seqlen_q=6,
            max_seqlen_k=16384,
            layout_k='PA_BBND',
            seqused_q=rows,
            seqused_k=pools,
            pool_tail_k=tail,
        )

        def run(key, scales, pages):
            return flashinfer.hy_v4.pool_key_indexer(
                q,
                key,
                w,
                w,
                scales,
                2048,
                4,
                metadata=plan,
                block_table=pages,
            )[0]

        with validation_status(status16):
            page16 = run(k, scale, table)
        with validation_status(status32):
            page32 = run(k.view(1, 32, 1, 128), scale.view(1, 32, 1), table.view(16, 512)[:8])
        return plan, page16, page32

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            joint()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            plan, page16, page32 = joint()
        for active in (6, 5, 6):
            rows.fill_(active)
            graph.replay()
            check_status(status16)
            check_status(status32)
            snapshot = plan.cpu()
            if active == 6:
                assert torch.equal(
                    snapshot,
                    golden(
                        torch, torch.stack((rows.cpu(), pools.cpu(), tail.cpu()), 1), 16384, core_groups=pki_core_groups
                    ),
                )
            else:
                assert snapshot[:3].tolist() == [TILED_VERSION, 0, pki_core_groups] and snapshot[14].item() == 3
            actual16, actual32 = page16.cpu(), page32.cpu()
            assert (actual16[:, active:] == -1).all() and (actual32[:, active:] == -1).all()
            assert (actual16[:, :active, 0] >= 0).all()
            assert torch.equal(actual16.sort().values, actual32.sort().values)
