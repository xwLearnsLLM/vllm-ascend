# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Check host dispatch and storage binding of the 16K training suffix."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention.training_suffix import launch_full_suffix


@pytest.mark.parametrize("capturing,admit", [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize("cores", [32, 56])
def test_training_suffix(monkeypatch, capturing, admit, cores):
    full = SimpleNamespace(whole_sparse_rows=Mock(return_value=admit), launch_full=Mock())
    modules = "flash_lab_dsl.operators._sparse_forward."
    monkeypatch.setitem(sys.modules, modules + "_full_kv_launch", full)
    monkeypatch.setitem(sys.modules, modules + "_smla_launch", SimpleNamespace(_i32_cached=Mock()))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)

    # Use meta tensors for the large inputs. The first 2048 queries use the native kernel.
    seq, width = 16384, 2048
    key = torch.empty((1, seq, 1, 512), dtype=torch.bfloat16)
    rope = torch.empty((1, seq, 1, 64), dtype=torch.bfloat16)
    query = torch.empty((1, seq, 64, 512), dtype=torch.bfloat16, device="meta")
    query_rope = torch.empty((1, seq, 64, 64), dtype=torch.bfloat16, device="meta")
    output = torch.empty_like(query)
    rows = torch.empty((1, seq, 1, width), dtype=torch.int32, device="meta")
    maxima = torch.empty((seq * 2, 32))
    sums = torch.empty_like(maxima)

    prefix = launch_full_suffix(query, key, rows, query_rope, rope, output, maxima, sums, 0.0625, cores)
    if capturing:
        full.whole_sparse_rows.assert_not_called()
    else:
        checked, first_visible, ratio, capacity = full.whole_sparse_rows.call_args.args
        assert (checked.shape, first_visible, ratio, capacity) == ((seq - 2048, width), 2049, 1, seq)
    if capturing or not admit:
        assert prefix == seq
        full.launch_full.assert_not_called()
        return

    assert prefix == 2048
    args, kwargs = full.launch_full.call_args
    assert args[1] is args[2]  # The launcher infers separate KV/RoPE planes from the content width.
    assert args[2].data_ptr() == key.data_ptr() and args[2].shape == (seq, 512)
    assert kwargs["rotary"][1] is kwargs["rotary"][2]
    assert kwargs["rotary"][2].data_ptr() == rope.data_ptr()
    assert args[7].storage_offset() == prefix * 64 * 512
    assert args[8].data_ptr() == maxima[2 * prefix :].data_ptr()
    assert kwargs["sums"].data_ptr() == sums[2 * prefix :].data_ptr()
