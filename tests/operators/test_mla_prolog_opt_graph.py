"""Ascend950 NPUGraph replay for the public MXFP8 MLA Prolog."""

from unittest.mock import patch

import pytest

from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
from flashinfer.operators.attention.mla_prolog_opt import cases

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]


def _capture(torch, inputs, options, tokens):
    # Keep layer weights shared but give each graph distinct fixed input addresses.
    args = list(inputs)
    for index in (0, 7, 8, 11, 12):
        value = inputs[index][:tokens]
        args[index] = value.view(torch.uint8).clone().view(value.dtype)
    args[9] = inputs[9].view(torch.uint8).clone().view(inputs[9].dtype)
    assert args[11].dtype == torch.int64
    mla_prolog_opt(*args, **options)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = mla_prolog_opt(*args, **options)
    assert outputs[2] is args[9] and outputs[3] is args[10]
    return graph, args, outputs


def _check_replay(torch, graph, args, outputs, options):
    cache = args[9].view(torch.uint8)
    cache.fill_(0xA5)
    graph.replay()
    torch.npu.synchronize()
    # Snapshot before eager execution so accidental output reuse cannot hide a failed replay.
    actual = tuple(value.view(torch.uint8).cpu() for value in outputs)
    eager_args = list(args)
    eager_args[9] = torch.full_like(cache, 0xA5).view(args[9].dtype)
    expected = mla_prolog_opt(*eager_args, **options)
    torch.npu.synchronize()
    assert len(outputs) == len(expected) == 7
    for i, (out, ref) in enumerate(zip(outputs, expected, strict=True)):
        assert (out.shape, out.dtype, out.device) == (ref.shape, ref.dtype, ref.device)
        assert torch.equal(actual[i], ref.view(torch.uint8).cpu()), f"replay mismatch at output {i}"

    rows = actual[2].view(-1, 656)
    slots = args[11].cpu()
    used = torch.zeros(len(rows), dtype=torch.bool)
    used[slots[slots >= 0]] = True
    assert (rows[~used] == 0xA5).all()
    assert (rows[used] != 0xA5).any(dim=1).all()
    return actual[0]


@pytest.mark.parametrize("layout", [0, 1])
def test_capture_replays_new_values(npu_runtime, layout):
    """Interleave captures on both sides of the D192 split-K threshold."""
    torch, torch_npu = npu_runtime
    with torch.inference_mode():
        inputs, options, _ = cases.sample(torch, torch_npu, model="h6144", tokens=16, storage="nz")
        options.update(query_layout=layout, backend="catlass_dsl")
        graphs = {tokens: _capture(torch, inputs, options, tokens) for tokens in (4, 8, 16)}
        previous = {}
        for change in ("initial", "token", "scale", "slots"):
            for tokens, (graph, args, outputs) in graphs.items():
                if change == "token":
                    args[0].view(torch.uint8)[0].zero_()
                elif change == "scale":
                    # Rescale only half of the MX groups so RMSNorm cannot cancel it.
                    args[12].view(torch.uint8)[:, :96].fill_(124)
                elif change == "slots":
                    slots = torch.arange(127, 127 - tokens, -1, dtype=torch.int64)
                    slots[-1] = -1
                    args[11].copy_(slots)
                query = _check_replay(torch, graph, args, outputs, options)
                if tokens in previous:
                    assert torch.equal(previous[tokens], query) == (change == "slots")
                previous[tokens] = query


@pytest.mark.parametrize("layout", [0, 1])
def test_capture_packed_scales(npu_runtime, layout):
    """Warm up with ND scales, then replay packed scales at fixed addresses."""
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, torch_npu = npu_runtime
    with torch.inference_mode():
        inputs, options, _ = cases.sample(torch, torch_npu, model="h6144", tokens=6, storage="nz")
        options.update(query_layout=layout, backend="catlass_dsl")
        args = list(inputs)
        args[11] = args[11].int()
        warm_query = mla_prolog_opt(*args, **options)[0].view(torch.uint8).cpu()
        for i in (13, 14, 15):
            codes = args[i].view(torch.uint8)
            packed = codes.reshape(codes.shape[0], -1, 2).transpose(0, 1).contiguous()
            args[i] = packed.view(args[i].dtype)

        # The graph must own its scalar values even when warmup used different ones.
        options.update(eps_cq=0.125, eps_ckv=0.25, qc_qr_scale=0.5, kc_scale=1.5)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with patch.object(runner, "_prepare_scale_b", side_effect=AssertionError("unexpected scale reorder")):
            with torch.npu.graph(graph):
                outputs = mla_prolog_opt(*args, **options)

        for index in (None, 13, 14, 15):
            if index is not None:
                codes = args[index].view(torch.uint8)
                codes[: codes.shape[0] // 2].fill_(124)
                original = inputs[index].view(torch.uint8)
                original[:, : original.shape[1] // 2].fill_(124)
            query = _check_replay(torch, graph, inputs, outputs, options)
            if index is None:
                assert not torch.equal(query, warm_query)


@pytest.mark.parametrize("layout", [0, 1])
def test_prefill_reuses_packed_scales(npu_runtime, layout):
    """Use one set of NZ weights across a full PCP chunk and shorter tails."""
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, torch_npu = npu_runtime
    with torch.inference_mode():
        inputs = [v.npu() for v in cases._inputs(torch, "h6144", 2048)]
        for i in (1, 2, 4):
            inputs[i] = torch_npu.npu_format_cast(inputs[i], 29)
        packed = []
        for scale in inputs[13:16]:
            pairs = scale.view(torch.uint8).reshape(scale.shape[0], -1, 2)
            packed.append(pairs.transpose(0, 1).contiguous().view(scale.dtype))

        options = dict(query_layout=layout, weight_layout=1, backend="catlass_dsl")
        for tokens in (2048, 513, 1):
            args = list(inputs)
            for i in (0, 7, 8, 11, 12):
                args[i] = inputs[i][:tokens]
            args[11] = args[11].int()
            args[9].view(torch.uint8).fill_(0x35)
            expected = tuple(v.view(torch.uint8).cpu() for v in mla_prolog_opt(*args, **options))
            args[9].view(torch.uint8).fill_(0x35)
            args[13:16] = packed
            with patch.object(runner, "_prepare_scale_b", side_effect=AssertionError("unexpected scale reorder")):
                actual = mla_prolog_opt(*args, **options)
            assert len(actual) == len(expected) == 7
            for i, (value, ref) in enumerate(zip(actual, expected, strict=True)):
                assert torch.equal(value.view(torch.uint8).cpu(), ref), (tokens, layout, i)


def test_capture_requires_warmup(npu_runtime, monkeypatch):
    """A cold capture must fail before attempting a CATLASS compile."""
    from catlass import tla
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, _ = npu_runtime
    with torch.inference_mode():
        args = tuple(arg.npu() for arg in cases._inputs(torch, "h6144", 4))
        monkeypatch.setattr(runner, "_COMPILED", {})
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
        with patch.object(tla, "compile", side_effect=AssertionError("JIT during capture")):
            with pytest.raises(RuntimeError, match="(?i)warm"):
                mla_prolog_opt(*args, backend="catlass_dsl")


def test_capture_bypasses_eager_plan(npu_runtime):
    """Capture must record dynamic index conversion even with identical versioned inputs."""
    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, model="dcp", tokens=16, storage="nd")
    options.update(query_head_major=1, backend="catlass_dsl")
    eager = mla_prolog_opt(*args, **options)
    assert mla_prolog_opt(*args, **options)[0] is eager[0]
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = mla_prolog_opt(*args, **options)
    assert outputs[0].data_ptr() != eager[0].data_ptr()
    args[11].copy_(torch.arange(16, 32, dtype=torch.int64))
    _check_replay(torch, graph, args, outputs, options)


def test_async_rebind_streams(npu_runtime):
    """Alternate two streams, with strided KV writeback and distinct launch extents."""
    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, model="h6144", tokens=16, storage="nz")
    options.update(query_layout=1, backend="catlass_dsl")
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    launches = []
    for i, tokens in enumerate((4, 16)):
        inputs = list(args)
        for j in (0, 7, 8, 11, 12):
            inputs[j] = inputs[j][:tokens]
        inputs[11] = torch.arange(tokens, dtype=torch.int64, device=args[0].device) + 32 * i
        expected = mla_prolog_opt(*inputs, **options)
        reference = tuple(t.view(torch.uint8).cpu() for t in expected)
        storage = torch.full((1, 256, 1, 656), 0x35, dtype=torch.uint8, device=args[0].device)
        inputs[9] = storage[:, ::2].view(args[9].dtype)
        args[9].view(torch.uint8).fill_(0x35)
        launches.append((inputs, storage, reference))
    torch.npu.synchronize()
    latest = {}
    with patch.object(torch.npu, "synchronize", side_effect=AssertionError("unexpected device wait")):
        for _ in range(8):
            for stream, (inputs, storage, _) in zip(streams, launches, strict=True):
                with torch.npu.stream(stream):
                    storage.fill_(0x35)
                    output = mla_prolog_opt(*inputs, **options)
                    assert output[2] is inputs[9]
                    inputs[10] = inputs[10].new_empty(0)
                    latest[stream] = output
    torch.npu.synchronize()
    for stream, (_, storage, expected) in zip(streams, launches, strict=True):
        output = latest[stream]
        assert (storage[:, 1::2].cpu() == 0x35).all()
        for result, ref in zip(output, expected, strict=True):
            assert torch.equal(result.view(torch.uint8).cpu(), ref)
