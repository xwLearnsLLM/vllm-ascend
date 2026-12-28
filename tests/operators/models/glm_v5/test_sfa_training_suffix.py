# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Check host dispatch and storage binding of the 16K training suffix."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import (
    kernels,
    training_suffix,
)


@pytest.mark.parametrize("capturing,admit", [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize("cores", [32, 56])
def test_training_suffix(monkeypatch, capturing, admit, cores):
    check = Mock(return_value=admit)
    launch = Mock()
    modules = "flash_lab_dsl.operators."
    device = SimpleNamespace(attention_device=lambda _: SimpleNamespace(mixed_blocks=cores))
    monkeypatch.setitem(sys.modules, modules + "_attention_device", device)
    modules += "_sparse_forward."
    monkeypatch.setitem(
        sys.modules,
        modules + "_full_kv_check",
        SimpleNamespace(full_sparse_index_check=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        modules + "_full_kv_kernel",
        SimpleNamespace(sparse_attention_full_tile_kernel=Mock()),
    )
    monkeypatch.setitem(sys.modules, modules + "_smla_launch", SimpleNamespace(_i32_cached=Mock()))
    monkeypatch.setattr(training_suffix, "_whole_rows", check)
    monkeypatch.setattr(training_suffix, "_bind", lambda tensor: tensor)
    monkeypatch.setattr(kernels, "_cached_compile", Mock(return_value=launch))
    npu = SimpleNamespace(is_current_stream_capturing=lambda: capturing, current_stream=Mock())
    monkeypatch.setattr(torch, "npu", npu, raising=False)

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

    prefix = training_suffix.launch_full_suffix(query, key, rows, query_rope, rope, output, maxima, sums, 0.0625, cores)
    if capturing:
        check.assert_not_called()
    else:
        _, checked, first_visible, capacity, blocks, _ = check.call_args.args
        assert (checked.shape, first_visible, capacity, blocks) == (
            (seq - 2048, width),
            2049,
            seq,
            cores,
        )
    if capturing or not admit:
        assert prefix == seq
        launch.assert_not_called()
        return

    assert prefix == 2048
    launch.assert_called_once()
    args, kwargs = launch.call_args
    assert kwargs["block_num"] == cores
    assert args[1] is args[2]  # The launcher infers separate KV/RoPE planes from the content width.
    assert args[2].data_ptr() == key.data_ptr() and args[2].shape == (seq, 512)
    assert args[5] is args[6] and args[6].data_ptr() == rope.data_ptr()
    assert args[10].storage_offset() == prefix * 64 * 512
    assert args[11].data_ptr() == maxima[2 * prefix :].data_ptr()
    assert args[12].data_ptr() == sums[2 * prefix :].data_ptr()
