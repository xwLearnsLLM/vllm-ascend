# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Exercise the model-facing Ascend950 specializations and fallback routes."""

import sys
from inspect import signature
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import (
    layout,
    sparse_flash_attention,
)


def tensor(*shape, dtype=torch.bfloat16):
    t = Mock(spec=torch.Tensor)
    t.shape, t.ndim, t.dtype = torch.Size(shape), len(shape), dtype
    t.device = SimpleNamespace(type="npu")
    t.numel.return_value = t.shape.numel()
    return t


@pytest.mark.parametrize(
    "pages, pool_pages, expected",
    [
        (8, 8, "input"),
        (9, 9, "mapped"),
        (8192, 8192, "mapped"),
        (8192, 8193, "bucketed"),
        (8192, 131072, "bucketed"),
        (8192, 131073, "physical"),
    ],
)
def test_paged_row_mode(pages, pool_pages, expected):
    assert layout._row_mode(pages, pool_pages) == expected


def test_model_parameters_exclude_only_unused_options():
    model = signature(sparse_flash_attention).parameters
    legacy = signature(layout.sparse_flash_attention).parameters
    removed = {"actual_seq_lengths_query", "sinks", "pre_tokens", "next_tokens"}
    assert set(model) == set(legacy) - removed
    assert removed <= set(legacy)
    assert model["sparse_mode"].default == 3
    assert model["attention_mode"].default == 2
    assert legacy["attention_mode"].default == 0
    for name in removed:
        with pytest.raises(TypeError, match=name):
            sparse_flash_attention(None, None, None, None, **{name: legacy[name].default})


@pytest.mark.parametrize("paged", [False, True])
def test_model_and_legacy_pass_the_same_kernel_arguments(monkeypatch, paged):
    n = 16 if paged else 16384
    prefix = (4, 128) if paged else (1, n)
    q, k = tensor(1, n, 64, 512), tensor(*prefix, 1, 512)
    ids = tensor(1, n, 1, 2048, dtype=torch.int32)
    qr, kr = tensor(1, n, 64, 64), tensor(*prefix, 1, 64)
    table = tensor(1, 4, dtype=torch.int32) if paged else None
    lengths = tensor(1, dtype=torch.int32) if paged else None
    kv = "PA_BSND" if paged else "BSND"
    kernel, original = Mock(), Mock()
    dispatch = SimpleNamespace(run_paged=kernel) if paged else SimpleNamespace(run_bsnd_training=kernel)
    monkeypatch.setitem(sys.modules, layout.__package__ + ".kernels", dispatch)
    monkeypatch.setattr(layout, "_run_flash_lab", original)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(get_device_name=lambda device: "Ascend950DT"),
        raising=False,
    )
    options = dict(
        block_table=table,
        actual_seq_lengths_kv=lengths,
        query_rope=qr,
        key_rope=kr,
        scale_value=0.125,
        layout_kv=kv,
        attention_mode=2,
        return_softmax_lse=not paged,
    )
    direct_options = {name: value for name, value in options.items() if name != "attention_mode"}
    assert sparse_flash_attention(q, k, k, ids, **direct_options) is kernel.return_value
    bound = signature(layout.sparse_flash_attention).bind(q, k, k, ids, **options)
    bound.apply_defaults()
    assert layout.sparse_flash_attention(*bound.args) is kernel.return_value
    assert layout.sparse_flash_attention(q, k, k, ids, **options) is kernel.return_value
    assert kernel.call_count == 3
    assert kernel.call_args_list == [kernel.call_args] * 3
    original.assert_not_called()

    # Explicit unsupported options must reach Flash Lab unchanged.
    for name, value in dict(
        actual_seq_lengths_query=tensor(1, dtype=torch.int32),
        sinks=tensor(64),
        pre_tokens=128,
        next_tokens=0,
        sparse_mode=0,
    ).items():
        changed = dict(bound.arguments, **{name: value})
        assert layout.sparse_flash_attention(**changed) is original.return_value
        original.assert_called_once_with(*changed.values())
        original.reset_mock()
    assert sparse_flash_attention(q, k, k, ids, sparse_mode=0, **options) is original.return_value
    original.assert_called_once_with(*dict(bound.arguments, sparse_mode=0).values())
    assert kernel.call_count == 3


@pytest.mark.parametrize(
    ("case", "paged"),
    [
        ("model_paged", True),
        ("model_dense", False),
        ("tnd", False),
        ("explicit_q_lengths", False),
        ("separate_value", False),
        ("stats", False),
    ],
)
@pytest.mark.parametrize("model", ["Ascend950DT", "Ascend950PR_9579", "Ascend910B"])
def test_flash_lab_layout_dispatch(monkeypatch, case, paged, model):
    dispatch = Mock()
    monkeypatch.setitem(sys.modules, layout.__package__ + ".kernels", SimpleNamespace(run_paged=dispatch))
    original = Mock()
    flash_lab = ModuleType("flash_lab_dsl.operators")
    flash_lab.attention_forward_dsl = SimpleNamespace(sparse_flash_attention=original)
    monkeypatch.setitem(sys.modules, "flash_lab_dsl.operators", flash_lab)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: model), raising=False)
    q, key = tensor(1, 16, 64, 512), tensor(4, 128, 1, 512)
    value = tensor(*key.shape) if case == "separate_value" else key
    ids = tensor(1, 16, 1, 2048, dtype=torch.int32)
    table, lengths = tensor(1, 4, dtype=torch.int32), tensor(1, dtype=torch.int32)
    qr, kr = tensor(1, 16, 64, 64), tensor(4, 128, 1, 64)
    dense = case == "model_dense"
    result = layout.sparse_flash_attention(
        q,
        key,
        value,
        ids,
        None if dense else table,
        lengths if case == "explicit_q_lengths" else None,
        lengths,
        qr,
        kr,
        scale_value=0.125,
        attention_mode=2,
        return_softmax_lse=case == "stats",
        layout_query="TND" if case == "tnd" else "BSND",
        layout_kv="BSND" if dense else "PA_BSND",
    )
    if paged and model != "Ascend910B":
        dispatch.assert_called_once_with(q, key, ids, table, lengths, qr, kr, 0.125)
        original.assert_not_called()
        assert result is dispatch.return_value
    else:
        original.assert_called_once()
        assert original.call_args.args[:4] == (q, key, value, ids)
        assert original.call_args.args[-1] == (case == "stats")
        dispatch.assert_not_called()
        assert result is original.return_value


@pytest.mark.parametrize(
    ("length", "stats", "expected"),
    [
        (16384, True, True),
        (16384, False, False),
        (8192, True, False),
    ],
)
@pytest.mark.parametrize("model", ["Ascend950DT", "Ascend950PR_9579", "Ascend910B"])
def test_bsnd_training_route(monkeypatch, length, stats, expected, model):
    train, original = Mock(), Mock()
    monkeypatch.setitem(sys.modules, layout.__package__ + ".kernels", SimpleNamespace(run_bsnd_training=train))
    flash_lab = ModuleType("flash_lab_dsl.operators")
    flash_lab.attention_forward_dsl = SimpleNamespace(sparse_flash_attention=original)
    monkeypatch.setitem(sys.modules, "flash_lab_dsl.operators", flash_lab)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: model), raising=False)
    q, k = tensor(1, length, 64, 512), tensor(1, length, 1, 512)
    qr, kr = tensor(1, length, 64, 64), tensor(1, length, 1, 64)
    ids = tensor(1, length, 1, 2048, dtype=torch.int32)
    result = layout.sparse_flash_attention(
        q, k, k, ids, query_rope=qr, key_rope=kr, return_softmax_lse=stats, attention_mode=2, scale_value=0.0625
    )
    if expected and model != "Ascend910B":
        train.assert_called_once_with(q, k, ids, qr, kr, 0.0625)
        original.assert_not_called()
        assert result is train.return_value
    else:
        original.assert_called_once()
        train.assert_not_called()
        assert result is original.return_value
