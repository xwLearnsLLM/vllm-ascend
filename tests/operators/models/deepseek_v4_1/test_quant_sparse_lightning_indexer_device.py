# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Device and host-path tests for DeepSeek V4.1 QSLI."""

import pytest
import torch

from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer
from flashinfer.operators.models.deepseek_v4_1.quant_sparse_lightning_indexer import cases

OP = "deepseek_v4_1.quant_sparse_lightning_indexer"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("cores", [28, 32, 33, 36, 64])
def test_decode_planner_grid(npu_runtime, monkeypatch, cores):
    """Exercise the two-warp, 72-segment and two-stage planners on one NPU."""
    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import runner

    monkeypatch.setattr(runner, "_num_ai_cores", lambda device: cores)
    args, options, expected = cases.sample(*npu_runtime, **cases.CASE_PARAMETERS[0])
    assert args[-1]._qsli_plan.aiv_ranges.shape == (2 * cores, 2)
    for _ in range(2):
        outputs = quant_sparse_lightning_indexer(*args, **options)
        for output, reference in zip(outputs, expected):
            assert torch.equal(output.cpu(), reference)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_snapshot_and_dynamic_topk(npu_runtime):
    """Check FIRST retry, KV snapshot reuse, a change of K and logical output order."""
    args, options, expected = cases.sample(*npu_runtime, **cases.CASE_PARAMETERS[2])
    query, cache, weights, meta = args
    for invalid in (0, 4097, True, 512.0):
        with pytest.raises(ValueError, match="topk"):
            quant_sparse_lightning_indexer(*args, topk=invalid)
    first = quant_sparse_lightning_indexer(*args, **options)
    for result, ref in zip(first, expected):
        assert torch.equal(result.cpu(), ref)
    # Any accidental REUSE read from the original KV now sees zero-filled pages.
    cache.zero_()
    assert torch.equal(quant_sparse_lightning_indexer(*args, topk=513), first[0])
    # A larger K selects every candidate token, in original logical order.
    full = quant_sparse_lightning_indexer(
        query,
        cache,
        weights,
        meta,
        topk=1024,
        kernel_id="catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950",
    ).cpu()
    positions = torch.arange(1024)
    assert torch.equal(full, (positions // 8 * 16 + 8 + positions % 8).expand_as(full))
    # The cached runner must forward the current K and output flags on every call.
    indices, logits = quant_sparse_lightning_indexer(*args, topk=513, return_logits=True)
    assert torch.equal(indices, first[0])
    assert torch.equal(logits, first[2])


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_page_reorder_and_partial_rows(npu_runtime):
    """Check single-page winners, empty pages, ties and the partial-row fallback in one launch."""
    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer._deepselect_reference_tla import (
        select_logits,
    )

    scores = torch.zeros((12, 16384), dtype=torch.bfloat16)
    for page in range(8):
        start = page * 2048
        scores[page, start : start + 512] = torch.arange(1, 513).bfloat16()
    scores[8, ::32] = 2
    scores[9, ::8] = 1
    scores[10, 1::32] = 3
    lengths = torch.tensor([16384] * 10 + [16383, 7], dtype=torch.int32, device="npu")
    candidates = torch.arange(1, 4096, 2, dtype=torch.int32).repeat(12, 1).npu()
    scores = scores.npu()
    # Sort the selected compact positions through the generic path to keep identical cutoff ties.
    compact, values = select_logits(scores, lengths, topk=512, return_value=True)
    expected = torch.where(compact < 0, -1, compact // 8 * 16 + 8 + compact % 8)
    for return_value in (False, True):
        result, actual_values = select_logits(
            scores, lengths, topk=512, return_value=return_value, candidate_blocks=candidates
        )
        assert torch.equal(result, expected)
        if return_value:
            assert torch.equal(actual_values, values)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_warm_decode_respects_dispatch(npu_runtime, monkeypatch):
    """Warm snapshots still honor a scoped runner, changed policy and output options."""
    from dataclasses import replace

    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import runner
    from flashinfer.operators.models.deepseek_v4_1.quant_sparse_lightning_indexer import _warm
    from flashinfer.runtime import clear_dispatch_cache, current_hardware
    from flashinfer.runtime.registry import KernelRegistry, get_global_registry, kernel_registry_scope

    if runner._native() is None:
        pytest.skip("The optional QSLI host binding is unavailable")
    args, options, expected = cases.sample(*npu_runtime, **cases.CASE_PARAMETERS[0])
    for _ in range(3):
        assert torch.equal(quant_sparse_lightning_indexer(*args).cpu(), expected[0])

    # A private signature must not keep a runner alive after cache invalidation.
    clear_dispatch_cache()
    assert torch.equal(quant_sparse_lightning_indexer(*args).cpu(), expected[0])
    with monkeypatch.context() as env:
        env.setenv("FLASHINFER_NPU_DISABLE_DISPATCH_CACHE", "1")
        assert torch.equal(quant_sparse_lightning_indexer(*args).cpu(), expected[0])

    descriptor = get_global_registry().get("catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950")
    marker = object()
    scoped = KernelRegistry([replace(descriptor, runner=lambda *args, **kwargs: marker)])
    scoped.freeze()
    with kernel_registry_scope(scoped):
        for _ in range(2):
            assert quant_sparse_lightning_indexer(*args) is marker
    with monkeypatch.context() as env:
        env.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
        with pytest.raises(RuntimeError):
            quant_sparse_lightning_indexer(*args)
    for name in (
        "FLASHINFER_NPU_DISABLE_FASTPATH",
        "FLASHINFER_NPU_VALIDATE_VALUES",
        "FLASHINFER_NPU_FASTPATH_QUERY_FORMATS",
    ):
        with monkeypatch.context() as env:
            env.setenv(name, "1")
            assert _warm._profiles(get_global_registry(), OP, current_hardware()) is None
            assert torch.equal(quant_sparse_lightning_indexer(*args).cpu(), expected[0])
    assert torch.equal(quant_sparse_lightning_indexer(*args).cpu(), expected[0])
    for value, reference in zip(quant_sparse_lightning_indexer(*args, **options), expected, strict=True):
        assert torch.equal(value.cpu(), reference)


@pytest.fixture
def model_decode(npu_runtime):
    """T=6, context=131072, 1024 logical pages, 2048 blocks and 16384 visible tokens."""
    from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer_metadata

    inputs, planner_args, expected = cases.decode_inputs(npu_runtime[0], **cases.CASE_PARAMETERS[0], spacing=8)
    lengths, table, _, _, candidates, _, block = planner_args
    assert table.shape == (6, 1024)
    compact = torch.full_like(lengths, candidates.shape[1] * block)

    def prepare():
        return quant_sparse_lightning_indexer_metadata(*planner_args, compact_lens=compact)

    return inputs, prepare, expected


@pytest.fixture
def warm_native(model_decode, monkeypatch):
    """Prime all three launchers and count only successful native submissions."""
    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import runner

    inputs, prepare, expected = model_decode
    native = runner._native()
    assert native is not None, "The native-path regression requires the QSLI Host binding"
    warm = prepare()
    for _ in range(2):
        assert torch.equal(quant_sparse_lightning_indexer(*inputs, warm).cpu(), expected[0])

    calls = []

    def counted(fn, name):
        def submit(*args):
            result = fn(*args)
            if result is not None:
                calls.append(name)
            return result

        return submit

    monkeypatch.setattr(native, "prepare", counted(native.prepare, "prepare"))
    monkeypatch.setattr(native, "decode", counted(native.decode, "decode"))
    return calls


def _check_full_outputs(inputs, meta, expected):
    actual = quant_sparse_lightning_indexer(*inputs, meta, return_value=True, return_logits=True)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value.cpu(), reference, atol=0, rtol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_native_planner_model_shape(model_decode, warm_native):
    """A fresh plan must own a distinct snapshot and preserve its FIRST/REUSE state."""
    inputs, prepare, expected = model_decode
    a, b = prepare(), prepare()
    assert warm_native == ["prepare", "prepare"]
    assert a.data_ptr() != b.data_ptr()
    assert a._qsli_plan.mapping.data_ptr() != b._qsli_plan.mapping.data_ptr()
    for meta in (a, b, a, b):
        assert torch.equal(quant_sparse_lightning_indexer(*inputs, meta).cpu(), expected[0])
        assert not meta._paged_sparse_mqa_state[1]
    assert warm_native == ["prepare", "prepare"] + ["decode"] * 4


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_native_planner_build_failure(model_decode, monkeypatch):
    """Isolate the loader cache so a simulated compiler failure cannot affect other tests."""
    from functools import lru_cache

    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import _metadata_launch, runner
    from flashinfer.jit.errors import JitCompilationError

    inputs, prepare, expected = model_decode
    attempts = 0

    def fail_build():
        nonlocal attempts
        attempts += 1
        raise JitCompilationError(
            "simulated build failure", kernel_id="catlass_dsl/qsli_host", spec_fingerprint="0" * 64
        )

    monkeypatch.setattr(_metadata_launch, "load_qsli_launcher", fail_build)
    monkeypatch.setattr(runner, "_native", lru_cache(maxsize=1)(runner._native.__wrapped__))
    monkeypatch.setattr(runner, "model_profile", None)
    for _ in range(2):
        meta = prepare()
        for first in (True, False):
            assert meta._paged_sparse_mqa_state[1] is first
            assert torch.equal(quant_sparse_lightning_indexer(*inputs, meta).cpu(), expected[0])
        _check_full_outputs(inputs, meta, expected)
    assert attempts == 1
    assert runner.model_profile is None


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_native_vs_python_decode(model_decode, warm_native, monkeypatch):
    """Compare both planners with the CPU oracle, including dense logits and optional values."""
    from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer import runner

    inputs, prepare, expected = model_decode
    native_meta, native_full = prepare(), prepare()
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_native", lambda: None)
        patch.setattr(runner, "model_profile", None)
        python_meta, python_full = prepare(), prepare()
        indices = [quant_sparse_lightning_indexer(*inputs, python_meta) for _ in range(2)]
        for _ in range(2):
            _check_full_outputs(inputs, python_full, expected)
    assert warm_native == ["prepare", "prepare"]
    for reference in indices:
        result = quant_sparse_lightning_indexer(*inputs, native_meta)
        assert torch.equal(result, reference)
        assert torch.equal(result.cpu(), expected[0])
        _check_full_outputs(inputs, native_full, expected)
    assert warm_native == ["prepare", "prepare", "decode", "decode"]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_warm_snapshot_stream_switch(model_decode, warm_native):
    """Order a non-default stream after FIRST and verify REUSE reads the snapshot."""
    inputs, prepare, expected = model_decode
    meta = prepare()
    first = quant_sparse_lightning_indexer(*inputs, meta)
    current = torch.npu.current_stream()
    other = torch.npu.Stream()
    other.wait_stream(current)
    with torch.npu.stream(other):
        inputs[1].zero_()
        reuse = quant_sparse_lightning_indexer(*inputs, meta)
    current.wait_stream(other)
    assert torch.equal(first.cpu(), expected[0])
    assert torch.equal(reuse, first)
    _check_full_outputs(inputs, meta, expected)
    assert warm_native == ["prepare", "decode", "decode"]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_warm_snapshot_memory_release(model_decode, warm_native):
    """Launcher caches must release each snapshot, plan arena and transient operand."""
    import gc
    import weakref

    (query, cache, weights), prepare, _ = model_decode
    meta = prepare()
    current = weights.clone()
    for _ in range(2):
        quant_sparse_lightning_indexer(query, cache, current, meta)
    torch.npu.synchronize()
    assert warm_native == ["prepare", "decode", "decode"]
    assert meta._qsli_reuse
    refs = [weakref.ref(t) for t in (meta, meta._qsli_plan.mapping, meta._qsli_snapshot.words, current)]
    del meta, current
    gc.collect()
    assert all(ref() is None for ref in refs)
