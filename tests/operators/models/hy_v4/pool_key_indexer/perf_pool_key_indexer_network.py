"""Explicit pytest target: compare A5 PKI and CANN QLIV2 device kernels."""

import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import pytest

from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import FAST_VERSION


PKI = "FiPoolKeyIndexer"
QLI = "QuantLightningIndexerV2"
PAIRED_LONGKV = {
    f'decode-pa-b{batch}-q6-page128-longkv-g{pools}': [pools] * batch
    for pools in (32768, 65536, 262144)
    for batch in (6, 7, 8, 32)
}
PAGE_SWEEP = {
    f'decode-pa-b{batch}-q6-page{page}-sweep': (page, [511, 513, 2048, 4097, 8192, 32768, 33231, 33282] * (batch // 8))
    for batch in (8, 16)
    for page in (16, 32, 64, 128)
}
CASES = {
    **{name: lengths for name, (_, lengths) in PAGE_SWEEP.items()},
    **{
        f'prefill-bsnd-b1-q{q}-g{g}': [g]
        for q in (3488, 2256, 1008, 1824)
        for g in (2048, 3072, 4096, 5120, 6144, 6657, 8705, 32768, 33231, 33282)
        if (q, g) != (3488, 32768)
    },
    **{f"prefill-bsnd-b1-q4096-dynamic-g{g}": [g] for g in (6657, 8705)},
    **{f"prefill-bsnd-b1-q4096-g{g}": [g] for g in (2048, 3072, 4096, 5120, 6144, 31248, 32768, 33231, 33282)},
    "decode-pa-b8-q6-mix": [511, 513, 2048, 4096, 4097, 6144, 8192, 16385],
    "decode-pa-b8-q6-random-g6144": [6144] * 8,
    "decode-pa-b8-q6-long": [32768, 40960, 49152, 57344] * 2,
    "decode-pa-b8-q6-limit65536": [65536] * 8,
    **{f"decode-pa-b{batch}-q6-page{page}-g8192": [8192] * batch for batch, page in ((8, 128), (16, 16), (16, 128))},
    "decode-pa-b16-q6-page128-mix": [511, 513, 2048, 4096, 4097, 6144, 8192, 16385] * 2,
    **{
        f"decode-pa-b{batch}-q6-page{page}-longkv-g{pools}": [pools] * batch
        for batch in (8, 16)
        for page in (16, 128)
        for pools in (32768, 33231, 33282)
        if not (batch == 8 and page == 128 and pools == 32768)
    },
    **PAIRED_LONGKV,
}


def _verify(torch, inputs, lengths, pages, tokens, groups):
    """Check both selection rules against the author's CPU score reference."""
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import fast_scores

    q, k, w, qs, ks = inputs
    batch, rows = q.shape[:2]
    assert tokens.dtype == groups.dtype == torch.int32
    assert tokens.shape == (batch, rows, 2048)
    tokens = tokens.cpu()
    groups = groups.cpu().reshape(batch, rows, 512)
    for b, length in enumerate(lengths):
        if pages is None:
            keys, scales = k[b, :, 0].float(), ks[b]
        for start in range(0, rows, 32):
            chunk = slice(start, start + 32)
            query = q[b, chunk].float()
            if pages is None:
                scores = fast_scores(torch, query @ keys.T, w[b, chunk], qs[b, chunk], scales)
            else:
                # Keep only reduced scores across tiles for the global stable cutoff.
                scores = query.new_empty((len(query), length))
                page = k.shape[1]
                tile = (32768 // page) * page
                for lo in range(0, length, tile):
                    hi = min(lo + tile, length)
                    blocks = pages[b, lo // page : (hi + page - 1) // page].long()
                    # CPU advanced indexing does not support FP8 on all Torch versions.
                    keys = k.view(torch.uint8)[blocks].view(k.dtype).reshape(-1, 128)[: hi - lo]
                    scales = ks[blocks].flatten()[: hi - lo]
                    scores[:, lo:hi] = fast_scores(torch, query @ keys.float().T, w[b, chunk], qs[b, chunk], scales)
            for row, score in enumerate(scores, start):
                pos = length * 4 + b % 4 - rows + row
                history = pos // 4
                line = tokens[b, row]
                pools = score[:history].argsort(descending=True, stable=True)[:511]
                # Only the order between historical pools is unspecified.
                past = 4 * pools.numel()
                selected = line[:past].reshape(-1, 4)
                assert (selected.diff(dim=1) == 1).all(), (PKI, b, row, 'pool order')
                assert torch.equal(selected[:, 0].sort().values, pools.sort().values * 4), (PKI, b, row)
                end = past + pos % 4 + 1
                assert torch.equal(line[past:end], torch.arange(4 * history, pos + 1)), (PKI, b, row, 'prefix')
                assert (line[end:] == -1).all(), (PKI, b, row, 'padding')

                # QLIV2 returns complete pools, including a just-completed pool.
                # Equal-score membership at its cutoff need not match PKI.
                visible = (pos + 1) // 4
                count = min(visible, 512)
                raw = groups[b, row]
                ids = raw[:count].long()
                assert (raw[count:] == -1).all() and ids.unique().numel() == count
                assert ((ids >= 0) & (ids < visible)).all(), (QLI, b, row)
                assert torch.equal(score[ids].sort(descending=True).values, score[:visible].topk(count).values), (
                    QLI,
                    b,
                    row,
                )


def _prepare(torch, lengths, page=16, rows=4096, omit_max=False, *, paired=False):
    import flashinfer
    from cann_ops_transformer import quant_lightning_indexer_v2 as v2
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

    batch = len(lengths)
    paged = batch > 1
    rows = 6 if paged else rows
    layout = "PA_BBND" if paged else "BSND"
    width = (max(lengths) + page - 1) // page
    shape = (batch * width, page, 1) if paged else (1, lengths[0], 1)
    rng = torch.Generator().manual_seed(950)

    def fp8(dims):
        return torch.randint(-4, 5, dims, generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)

    # Integral FP8 and dyadic scales keep CPU dot products and sums exact.
    query = fp8((batch, rows, 16, 128))
    key = fp8((*shape, 128))
    weight = torch.randint(1, 9, query.shape[:-1], generator=rng).float()
    qscale = torch.randint(1, 5, weight.shape, generator=rng).float() / 4
    kscale = torch.randint(1, 5, shape, generator=rng).float() / 4
    inputs = query, key, weight, qscale, kscale
    q, k, w, qs, ks = (x.npu() for x in inputs)
    pages = table = None
    if paged:
        pages = torch.randperm(shape[0], generator=rng, dtype=torch.int32).reshape(batch, width)
        table = pages.npu()
    used = torch.tensor(lengths, dtype=torch.int32, device=q.device)
    tail = (torch.arange(batch, dtype=torch.int32) % 4).npu()
    common = dict(
        layout_q="BSND",
        layout_k=layout,
        mask_mode=3,
        cmp_ratio=4,
        max_seqlen_q=rows,
        seqused_k=used,
        cmp_residual_k=tail,
    )
    meta = dict(batch_size=batch, max_seqlen_k=max(lengths), **common)
    active = used.new_full((batch,), rows) if omit_max else None

    def make_plan():
        return flashinfer.hy_v4.pool_key_indexer_metadata(
            16,
            2048,
            4,
            pool_tail_k=tail,
            seqused_k=used,
            layout_k=layout,
            seqused_q=active,
            max_seqlen_q=None if omit_max else rows,
            max_seqlen_k=max(lengths),
        )

    plan = make_plan()
    words = plan.cpu()
    assert words[:4].tolist() == [FAST_VERSION, 0, 32, batch]
    if paired:
        assert words[12].item() == rows
        if batch == 32:
            # Fast v6 direct decode has one task per request and no task table.
            assert words[14].item() == 1 and words[4].item() == batch
            assert words[2064].item() == max(lengths) + 1
        else:
            # B6/B7/B8 reserve four consecutive slots per request, then zero-fill.
            assert words[4].item() == 32 and words[113].item() == max(lengths) + 1
            tasks = words[128 : 128 + 32 * 8].reshape(32, 8)
            active_slots = 4 * batch
            assert tasks[:active_slots, 0].tolist() == [i // 4 for i in range(active_slots)]
            assert tasks[:active_slots, 5].tolist() == [4] * active_slots
            assert tasks[:active_slots, 7].tolist() == [0, 1, 2, 3] * batch
            assert not tasks[active_slots:].any()
    if not paged:
        assert words[10].item() == rows
        print('BSND fast plan', words[:5].tolist(), 'pools', words[21].item(), flush=True)
    baseline = v2.quant_lightning_indexer_metadata(16, 1, 128, 512, 1, **meta)
    assert baseline is not None and baseline.numel() and baseline.device == q.device

    def pki(plan=plan):
        return flashinfer.hy_v4.pool_key_indexer(
            q,
            k,
            w,
            qs,
            ks,
            2048,
            4,
            metadata=plan,
            block_table=table,
        )[0]

    def qli(baseline=baseline):
        return v2.quant_lightning_indexer(
            q, k, w, qs, ks, 512, 1, metadata=baseline, block_table=table, return_value=0, **common
        )[0]

    status = plan.new_empty((32, 16))
    with validation_status(status):
        tokens = pki()
    check_status(status)
    _verify(torch, inputs, lengths, pages, tokens, qli())
    return {PKI: pki, QLI: qli}, {
        PKI: lambda: pki(make_plan()),
        QLI: lambda: qli(v2.quant_lightning_indexer_metadata(16, 1, 128, 512, 1, **meta)),
    }


def _samples(directory, order, *, joint=False):
    traces = list(directory.rglob("trace_view.json"))
    assert len(traces) == 1, f"Expected one NPU Profiler trace in {directory}, got {traces}"
    data = json.loads(traces[0].read_text(encoding="utf-8"))
    events = data if isinstance(data, list) else data["traceEvents"]
    kernels = sorted(
        (float(e["ts"]), e["name"], float(e["dur"]))
        for e in events
        if (joint or e.get("name") in (PKI, QLI))
        and e.get("ph") == "X"
        and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
    )
    assert all(math.isfinite(us) and us > 0 for _, _, us in kernels), directory
    if joint:
        # CANN reports the QLI plan as an AICPU kernel, sometimes with an
        # aclnn wrapper prefix. Keep all constituent durations for audit.
        records = {PKI: [], QLI: []}
        index = 0
        for op in order:
            stages = []
            while index < len(kernels):
                _, name, duration = kernels[index]
                if name.split('_')[-1] != op + 'Metadata':
                    break
                stages.append((name, duration))
                index += 1
            assert stages and index < len(kernels) and kernels[index][1] == op, (
                directory,
                op,
                index,
                kernels[index : index + 3],
            )
            stages.append(kernels[index][1:])
            records[op].append(stages)
            index += 1
        assert index == len(kernels), (directory, kernels[index:])
        return records
    assert [name for _, name, _ in kernels] == order, f"Incomplete or unexpected device launches: {directory}"
    return {op: [us for _, name, us in kernels if name == op] for op in (PKI, QLI)}


def _profile(torch, calls, directory, pairs, reverse, *, joint=False):
    import torch_npu.profiler as prof

    def order(n):
        return [op for i in range(n) for op in ((QLI, PKI) if (i + reverse) % 2 else (PKI, QLI))]

    for op in order(8):
        calls[op]()
    torch.npu.synchronize()
    launches = order(pairs)
    with prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        on_trace_ready=prof.tensorboard_trace_handler(str(directory)),
    ):
        for op in launches:
            calls[op]()
        torch.npu.synchronize()
    return _samples(directory, launches, joint=joint)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("scenario", [*CASES, 'decode-pa-b8-q6-page128-omitmax', 'decode-pa-b16-q6-page128-omitmax'])
def test_pool_key_indexer_main_kernel_vs_qliv2(npu_runtime, aot_runtime, scenario):
    torch, _ = npu_runtime
    limit = float(os.getenv("PKI_PERF_MAX_RATIO", "1.0"))
    pairs = int(os.getenv("PKI_PERF_PAIRS", "31"))
    assert 0 < limit <= 1 and pairs >= 25, "require 0 < PKI_PERF_MAX_RATIO <= 1 and PKI_PERF_PAIRS >= 25"
    root = Path(os.getenv("PKI_PERF_DIR", "build/pki-perf")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=scenario + "-", dir=root))
    print(f"{scenario}: device={torch.npu.current_device()} max_ratio={limit} reports={directory}", flush=True)
    rows = int(scenario.split('-q')[1].split('-')[0])
    page = int(scenario.split('-page', 1)[1].split('-', 1)[0]) if '-page' in scenario else 16
    omit = scenario.endswith('omitmax')
    lengths = [8192] * (16 if 'b16-' in scenario else 8) if omit else CASES[scenario]
    calls, joint = _prepare(torch, lengths, page, rows, omit, paired=scenario in PAIRED_LONGKV)
    samples = {PKI: [], QLI: []}
    for attempt in range(2):
        batch = _profile(torch, calls, directory / f"round{attempt + 1}", pairs, attempt)
        for op in samples:
            samples[op].extend(batch[op])
        times = {op: median(values) for op, values in samples.items()}
        ratio = times[PKI] / times[QLI]
        noisy = any(median(abs(x - times[op]) for x in values) > 0.05 * times[op] for op, values in samples.items())
        confirm = attempt == 0 and (noisy or ratio >= 0.97 * limit)
        report = dict(
            scenario=scenario,
            lengths=lengths,
            device=torch.npu.current_device(),
            max_ratio=limit,
            median_us=times,
            ratio=ratio,
            confirm=confirm,
            samples_us=samples,
        )
        (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{scenario}: {times} us ratio={ratio:.5f} max={limit} confirm={confirm}", flush=True)
        if not confirm:
            break
    records = _profile(torch, joint, directory / 'combined', pairs, False, joint=True)
    combined = {op: [sum(duration for _, duration in stages) for stages in runs] for op, runs in records.items()}
    report['joint_device_kernels_us'] = records
    report['metadata_and_main_samples_us'] = combined
    report['metadata_and_main_median_us'] = {op: median(v) for op, v in combined.items()}
    report['metadata_and_main_ratio'] = median(combined[PKI]) / median(combined[QLI])
    print(
        scenario,
        'combined device us',
        report['metadata_and_main_median_us'],
        'ratio',
        report['metadata_and_main_ratio'],
    )
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    assert ratio <= limit, f"{scenario}: {times} us, ratio={ratio} > {limit}; {directory}"
