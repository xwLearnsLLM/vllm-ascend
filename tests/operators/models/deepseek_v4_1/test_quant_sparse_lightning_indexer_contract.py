# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Host-only namespace, registration and validation tests."""

import inspect

import pytest
import torch

import flashinfer
from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_sparse_lightning_indexer.implementation import IMPLEMENTATION
from flashinfer.operators.catalog import definition


def test_public_namespace_and_runner():
    """Check the model-only export, its signature and the registered Decode runner."""
    from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer, quant_sparse_lightning_indexer_metadata

    model = flashinfer.deepseek_v4_1
    assert not hasattr(model, "qsli")
    assert not hasattr(flashinfer, "qsli")
    for function in (quant_sparse_lightning_indexer, quant_sparse_lightning_indexer_metadata):
        assert function.__name__ in model.__all__
        assert getattr(model, function.__name__) is function
        assert not hasattr(flashinfer, function.__name__)
    assert not hasattr(model, "quant_sparse_lightning_indexer_prefill")
    operator = definition("deepseek_v4_1.quant_sparse_lightning_indexer")
    assert operator.domain == operator.model == "deepseek_v4_1"
    assert operator.public_signature == inspect.signature(quant_sparse_lightning_indexer)
    parameters = operator.public_signature.parameters
    assert tuple(parameters) == (
        "q",
        "kv_cache",
        "weights",
        "metadata",
        "topk",
        "return_value",
        "return_logits",
        "backend",
        "kernel_id",
    )
    assert parameters["topk"].default == 512
    descriptor = IMPLEMENTATION.bind()
    assert descriptor.kernel_id == "catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950"
    assert descriptor.op == operator.op
    assert inspect.signature(quant_sparse_lightning_indexer_metadata).parameters["compact_lens"].default is None


@pytest.mark.parametrize("page, block, capacity", [(96, 8, 64), (64, 4, 64), (128, 8, 17), (64, 16, 1636)])
def test_metadata_limits(page, block, capacity):
    """Reject unsupported page sizes, block sizes, misaligned capacities and UB overflow."""
    lengths = torch.ones(2, dtype=torch.int32)
    with pytest.raises(ValueError, match="page_kv|sparse_block_kv|num_max_sparse_blocks"):
        flashinfer.deepseek_v4_1.quant_sparse_lightning_indexer_metadata(
            lengths, lengths[:, None], lengths, page, lengths[:, None].expand(2, capacity), torch.int8, block
        )


def test_reject_unprepared_metadata():
    """Reject tensors that lack the planner's FIRST/REUSE state."""
    with pytest.raises(TypeError, match="metadata"):
        flashinfer.deepseek_v4_1.quant_sparse_lightning_indexer(None, None, None, torch.empty(0))
