# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Public numerical and snapshot tests for DeepSeek V4.1 QSLI."""

import pytest
import torch

from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer
from flashinfer.operators.models.deepseek_v4_1.quant_sparse_lightning_indexer import cases
from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.quant_sparse_lightning_indexer"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    """Compare all requested outputs from the registered backend with the CPU oracle."""
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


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
        query, cache, weights, meta, topk=1024, kernel_id="catlass_dsl/deepseek_v4_1/qsli/Ascend950"
    ).cpu()
    positions = torch.arange(1024)
    assert torch.equal(full, (positions // 8 * 16 + 8 + positions % 8).expand_as(full))
    # The cached runner must forward the current K and output flags on every call.
    indices, logits = quant_sparse_lightning_indexer(*args, topk=513, return_logits=True)
    assert torch.equal(indices, first[0])
    assert torch.equal(logits, first[2])
