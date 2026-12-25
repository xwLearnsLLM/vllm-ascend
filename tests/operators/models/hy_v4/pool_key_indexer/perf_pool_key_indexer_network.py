"""Explicit pytest target: compare A5 PKI and CANN QLIV2 device kernels."""

import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import pytest

from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import STATUS_SHAPE
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import (
    BALANCED_CORE_GROUPS,
    BALANCED_DECODE,
    FAST_VERSION,
    LEGACY_CORE_SLOTS,
    PREFILL_WIDE_VERSION,
    TILED_VERSION,
    device_core_groups,
    golden as plan_golden,
)


PKI = "FiPoolKeyIndexer"
QLI = "QuantLightningIndexerV2"
DECODE_BATCHES = (6, 7, 8, 32)
Q8_CASES = {
    f'decode-pa-b{batch}-q8-page128-g{pools}': [pools] * batch
    for pools in (8192, 32768, 262144)
    for batch in DECODE_BATCHES
}
Q6_ADDED = {f'decode-pa-b{batch}-q6-page128-g8192': [8192] * batch for batch in DECODE_BATCHES if batch != 8}
# Published per-card Ascend950DT dense FP8/HBM reference, decimal units.
DT_PEAK = dict(model='Ascend950DT', dense_fp8_tflops=865.0752, hbm_tbps=4.0)
PAIRED_LONGKV = {
    f'decode-pa-b{batch}-q6-page128-longkv-g{pools}': [pools] * batch
    for pools in (32768, 65536, 262144)
    for batch in DECODE_BATCHES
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


def _verify(torch, inputs, lengths, pages, tokens, groups=None):
    """Check both selection rules against the author's CPU score reference."""
    from flashinfer.operators.models.hy_v4.pool_key_indexer.cases import fast_scores

    q, k, w, qs, ks = inputs
    batch, rows = q.shape[:2]
    assert tokens.dtype == torch.int32 and tokens.shape == (batch, rows, 2048)
    tokens = tokens.cpu()
    if groups is not None:
        assert groups.dtype == torch.int32 and groups.shape == (batch, rows, 1, 512)
        groups = groups.cpu().squeeze(2)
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

                if groups is None:
                    continue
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


def _inputs(torch, lengths, page, rows, paged):
    batch = len(lengths)
    width = (max(lengths) + page - 1) // page
    shape = (batch * width, page, 1) if paged else (1, lengths[0], 1)
    rng = torch.Generator().manual_seed(950)

    def fp8(dims):
        return torch.randint(-4, 5, dims, generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)

    # Integral FP8 and dyadic scales keep CPU dot products and sums exact.
    # Retain the exact legacy RNG draw order. Q8 prepends two rows so that its
    # last six queries see the same inputs and causal positions as Q6.
    q8 = paged and rows == 8
    query = fp8((batch, 6 if q8 else rows, 16, 128))
    key = fp8((*shape, 128))
    weight = torch.randint(1, 9, query.shape[:-1], generator=rng).float()
    qscale = torch.randint(1, 5, weight.shape, generator=rng).float() / 4
    kscale = torch.randint(1, 5, shape, generator=rng).float() / 4
    pages = torch.randperm(shape[0], generator=rng, dtype=torch.int32).reshape(batch, width) if paged else None
    if q8:
        extra = fp8((batch, 2, 16, 128))
        # Byte view also works with Torch builds lacking CPU FP8 cat.
        query = torch.cat((extra.view(torch.uint8), query.view(torch.uint8)), dim=1).view(query.dtype)
        weight = torch.cat((torch.randint(1, 9, extra.shape[:-1], generator=rng).float(), weight), dim=1)
        qscale = torch.cat((torch.randint(1, 5, extra.shape[:-1], generator=rng).float() / 4, qscale), dim=1)
    return (query, key, weight, qscale, kscale), pages


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def _indexer_work(inputs, lengths, pages, plan, status, used, tail, tokens, baseline, groups):
    q, _, w, qs, _ = inputs
    rows, heads, dim = q.shape[1:]
    # Common numerator for the comparison: exclude the current pool even
    # when QLIV2 scores it at a pool boundary. FMA = two operations.
    history = sum((4 * length + b % 4 - rows + r) // 4 for b, length in enumerate(lengths) for r in range(rows))
    inputs_once = dict(
        query=_nbytes(q),
        key=sum(lengths) * dim * inputs[1].element_size(),
        weights=_nbytes(w),
        query_scale=_nbytes(qs),
        key_scale=sum(lengths) * inputs[4].element_size(),
    )
    if pages is not None:
        page = inputs[1].shape[1]
        inputs_once['block_table'] = sum((length + page - 1) // page for length in lengths) * pages.element_size()
    io = {PKI: dict(inputs_once, metadata=_nbytes(plan), indices=_nbytes(tokens), status=_nbytes(status))}
    if groups is not None:
        io[QLI] = dict(
            inputs_once,
            metadata=_nbytes(baseline),
            seqused_k=_nbytes(used),
            cmp_residual_k=_nbytes(tail),
            indices=_nbytes(groups),
        )
    return 2 * heads * dim * history, io


def _effective_metrics(work, times, device_name):
    flops, io = work
    peak = DT_PEAK if device_name.partition('_')[0] == DT_PEAK['model'] else None
    rates = {}
    for op, us in times.items():
        logical_bytes = sum(io[op].values())
        tflops = flops / (us * 1e6)
        gbps = logical_bytes / (us * 1e3)
        rates[op] = dict(
            strict_history_dot_flops=flops,
            effective_tflops=tflops,
            logical_bytes=logical_bytes,
            logical_bytes_by_tensor=io[op],
            logical_gbps=gbps,
            effective_mfu=tflops / peak['dense_fp8_tflops'] if peak else None,
            logical_mbu=gbps / (peak['hbm_tbps'] * 1e3) if peak else None,
        )
    return dict(
        basis='main kernel median; strict-history dot work; used input/output payload once, not physical traffic',
        peak_reference=peak,
        by_op=rates,
    )


def _prepare(torch, lengths, page, rows, omit_max=False, *, cores=None, paged, paired=False, pki_only=False):
    import flashinfer
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

    batch = len(lengths)
    layout = "PA_BBND" if paged else "BSND"
    q8 = paged and rows == 8
    inputs, pages = _inputs(torch, lengths, page, rows, paged)
    q, k, w, qs, ks = (x.npu() for x in inputs)
    if cores is None:
        cores = device_core_groups(torch, q.device.index)
    table = pages.npu() if paged else None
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
    if q8:
        expected = {
            0: TILED_VERSION,
            1: 0,
            2: cores,
            3: batch,
            4: batch,
            12: 8,
            14: 3,
            2064: max(lengths) + 1,
            2065: 0 if omit_max else rows,
        }
        actual = {index: words[index].item() for index in expected}
        assert actual == expected, ('Q8 Fast v7', actual, expected)
    elif paged:
        records = torch.tensor([(rows, pools, b % 4) for b, pools in enumerate(lengths)])
        options = dict(layout_k=layout, max_seqlen_q=None if omit_max else rows, max_seqlen_k=max(lengths))
        expected = plan_golden(torch, records, core_groups=cores, options=options)
        assert torch.equal(words[:16], expected[:16])
    else:
        version = FAST_VERSION if cores <= LEGACY_CORE_SLOTS else PREFILL_WIDE_VERSION
        assert words[:4].tolist() == [version, 0, cores, batch]
    if paired:
        if words[14].item() in (1, BALANCED_DECODE):
            # Direct and balanced v6 decode are driven by request records.
            assert words[2064].item() == max(lengths) + 1
        elif words[12].item() == 2:
            assert words[113].item() == max(lengths) + 1
            assert words[80:105].tolist() == list(range(25))
        else:
            # Paired B6/B7/B8 cases reserve four consecutive slots per request.
            assert words[113].item() == max(lengths) + 1
            tasks = words[128 : 128 + LEGACY_CORE_SLOTS * 8].reshape(LEGACY_CORE_SLOTS, 8)
            active_slots = 4 * batch
            assert tasks[:active_slots, 0].tolist() == [i // 4 for i in range(active_slots)]
            assert tasks[:active_slots, 5].tolist() == [4] * active_slots
            assert tasks[:active_slots, 7].tolist() == [0, 1, 2, 3] * batch
            assert not tasks[active_slots:].any()
    if not paged:
        assert words[10].item() == rows
        print('BSND fast plan', words[:5].tolist(), 'pools', words[21].item(), flush=True)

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

    status = plan.new_empty(STATUS_SHAPE)
    with validation_status(status):
        tokens = pki()
    check_status(status)
    calls, joint = {PKI: pki}, {PKI: lambda: pki(make_plan())}
    groups = baseline = None
    qli_probe = dict(status='not_requested', evidence='PKI_PERF_Q8_PKI_ONLY=1')
    if not pki_only:
        from cann_ops_transformer import quant_lightning_indexer_v2 as v2

        def make_baseline():
            return v2.quant_lightning_indexer_metadata(16, 1, 128, 512, 1, **meta)

        def qli(metadata):
            return v2.quant_lightning_indexer(
                q, k, w, qs, ks, 512, 1, metadata=metadata, block_table=table, return_value=0, **common
            )[0]

        stage = 'metadata'
        try:
            baseline = make_baseline()
            if baseline is None or not baseline.numel() or baseline.device != q.device:
                raise RuntimeError('QLIV2 metadata is absent, empty or on the wrong device')
            if q8:
                torch.npu.synchronize()
            stage = 'main'
            result = qli(baseline)
            if q8:
                torch.npu.synchronize()
        except RuntimeError as error:
            if not q8:
                raise
            # Preserve the actual rejection; a runtime error alone does not
            # prove the shape is unsupported (it could be a runtime failure).
            qli_probe = dict(status='probe_error', stage=stage, error=str(error))
        else:
            groups = result
            qli_probe = dict(status='verified')
            calls[QLI] = lambda: qli(baseline)
            joint[QLI] = lambda: qli(make_baseline())
    _verify(torch, inputs, lengths, pages, tokens, groups)
    work = _indexer_work(inputs, lengths, pages, plan, status, used, tail, tokens, baseline, groups)
    plan_words = {str(index): words[index].item() for index in (0, 1, 2, 3, 4, 12, 14, 2064, 2065)}
    return calls, joint, work, qli_probe, plan_words


def _samples(directory, order, *, joint=False):
    traces = list(directory.rglob("trace_view.json"))
    assert len(traces) == 1, f"Expected one NPU Profiler trace in {directory}, got {traces}"
    data = json.loads(traces[0].read_text(encoding="utf-8"))
    events = data if isinstance(data, list) else data["traceEvents"]
    # Joint launches with tied timestamps must retain the profiler's event order.
    kernels = sorted(
        (
            (float(e["ts"]), e["name"], float(e["dur"]), e["args"].get("Physic Stream Id", e.get("tid")))
            for e in events
            if (joint or e.get("name") in (PKI, QLI))
            and e.get("ph") == "X"
            and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
        ),
        key=lambda kernel: kernel[:1] if joint else kernel[:3],
    )
    assert all(math.isfinite(us) and us > 0 for _, _, us, _ in kernels), directory
    if joint:
        # CANN reports the QLI plan as an AICPU kernel, sometimes with an
        # aclnn wrapper prefix. Keep all constituent durations for audit.
        records = {op: [] for op in dict.fromkeys(order)}
        index = 0
        for op in order:
            stages = []
            while index < len(kernels):
                _, name, duration, _ = kernels[index]
                if name.split('_')[-1] != op + 'Metadata':
                    break
                stages.append((name, duration))
                index += 1
            # CANN can clear PKI's status before Main. Count exactly one such
            # kernel only between the matching Metadata and Main on the same stream.
            if stages and op == PKI and index + 1 < len(kernels) and kernels[index][1].casefold() == 'memset':
                init, main = kernels[index : index + 2]
                stream = kernels[index - 1][3]
                assert main[1] == op and (init[3], main[3]) == (stream, stream), (
                    directory,
                    op,
                    index,
                    kernels[index - 1 : index + 2],
                )
                stages.append(init[1:3])
                index += 1
            assert stages and index < len(kernels) and kernels[index][1] == op, (
                directory,
                op,
                index,
                kernels[index : index + 3],
            )
            stages.append(kernels[index][1:3])
            records[op].append(stages)
            index += 1
        assert index == len(kernels), (directory, kernels[index:])
        return records
    assert [name for _, name, _, _ in kernels] == order, f"Incomplete or unexpected device launches: {directory}"
    return {op: [us for _, name, us, _ in kernels if name == op] for op in dict.fromkeys(order)}


def _profile(torch, calls, directory, pairs, reverse, *, joint=False):
    import torch_npu.profiler as prof

    def order(n):
        if QLI not in calls:
            return [PKI] * n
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
@pytest.mark.parametrize(
    "scenario",
    [*CASES, 'decode-pa-b8-q6-page128-omitmax', 'decode-pa-b16-q6-page128-omitmax', *Q6_ADDED, *Q8_CASES],
)
def test_pool_key_indexer_main_kernel_vs_qliv2(npu_runtime, aot_runtime, pki_core_groups, scenario):
    torch, _ = npu_runtime
    required = 1.10 if pki_core_groups == BALANCED_CORE_GROUPS else 1.0
    limit = float(os.getenv("PKI_PERF_MAX_RATIO", str(required)))
    pairs = int(os.getenv("PKI_PERF_PAIRS", "31"))
    assert 0 < limit <= required and pairs >= 25, (
        f"require 0 < PKI_PERF_MAX_RATIO <= {required} and PKI_PERF_PAIRS >= 25"
    )
    root = Path(os.getenv("PKI_PERF_DIR", "build/pki-perf")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=scenario + "-", dir=root))
    print(f"{scenario}: device={torch.npu.current_device()} max_ratio={limit} reports={directory}", flush=True)
    rows = int(scenario.split('-q')[1].split('-')[0])
    page = int(scenario.split('-page', 1)[1].split('-', 1)[0]) if '-page' in scenario else 16
    omit = scenario.endswith('omitmax')
    paged = scenario.startswith('decode-pa-')
    lengths = [8192] * (16 if 'b16-' in scenario else 8) if omit else (CASES | Q6_ADDED | Q8_CASES)[scenario]
    device_name = str(torch.npu.get_device_name(torch.npu.current_device()))
    calls, joint, work, qli_probe, plan_words = _prepare(
        torch,
        lengths,
        page,
        rows,
        omit,
        cores=pki_core_groups,
        paged=paged,
        paired=scenario in PAIRED_LONGKV or scenario in Q6_ADDED,
        pki_only=scenario in Q8_CASES and os.getenv('PKI_PERF_Q8_PKI_ONLY') == '1',
    )
    samples = {op: [] for op in calls}
    report = dict(
        scenario=scenario,
        lengths=lengths,
        rows=rows,
        page=page if paged else None,
        input_seed=950,
        device=torch.npu.current_device(),
        device_name=device_name,
        max_ratio=limit,
        qliv2=qli_probe,
        pki_plan_words=plan_words,
    )
    summary = directory / 'summary.json'
    summary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for attempt in range(2):
        batch = _profile(torch, calls, directory / f"round{attempt + 1}", pairs, attempt)
        for op in samples:
            samples[op].extend(batch[op])
        times = {op: median(values) for op, values in samples.items()}
        ratio = times[PKI] / times[QLI] if QLI in times else None
        noisy = any(median(abs(x - times[op]) for x in values) > 0.05 * times[op] for op, values in samples.items())
        confirm = attempt == 0 and (noisy or (ratio is not None and ratio >= 0.97 * limit))
        report.update(
            median_us=times,
            ratio=ratio,
            gate_passed=ratio <= limit if ratio is not None else None,
            confirm=confirm,
            samples_us=samples,
            effective_metrics=_effective_metrics(work, times, device_name),
        )
        summary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        ratio_text = f'{ratio:.5f}' if ratio is not None else f'N/A ({qli_probe["status"]})'
        print(f"{scenario}: {times} us ratio={ratio_text} max={limit} confirm={confirm}", flush=True)
        if not confirm:
            break
    records = _profile(torch, joint, directory / 'combined', pairs, False, joint=True)
    combined = {op: [sum(duration for _, duration in stages) for stages in runs] for op, runs in records.items()}
    report['joint_device_kernels_us'] = records
    report['metadata_and_main_samples_us'] = combined
    report['metadata_and_main_median_us'] = {op: median(v) for op, v in combined.items()}
    joint_times = report['metadata_and_main_median_us']
    report['metadata_and_main_ratio'] = joint_times[PKI] / joint_times[QLI] if QLI in joint_times else None
    print(
        scenario,
        'combined device us',
        report['metadata_and_main_median_us'],
        'ratio',
        report['metadata_and_main_ratio'],
    )
    summary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if qli_probe['status'] == 'probe_error':
        pytest.fail(f'{scenario}: QLIV2 probe failed; PKI-only timing saved: {summary}; {qli_probe}')
    if ratio is not None:
        assert ratio <= limit, f"{scenario}: {times} us, ratio={ratio} > {limit}; {directory}"
