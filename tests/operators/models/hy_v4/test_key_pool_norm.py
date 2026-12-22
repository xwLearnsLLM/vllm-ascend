# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""KeyPoolNorm public API, cache mutation and complete-group semantics."""

import pytest

import flashinfer
from flashinfer.operators.models.hy_v4.key_pool_norm import cases


def test_model_namespace():
    from flashinfer.hy_v4 import key_pool_norm
    from flashinfer.operators.catalog import definition

    assert key_pool_norm is flashinfer.hy_v4.key_pool_norm
    assert "key_pool_norm" in flashinfer.hy_v4.__all__
    assert not hasattr(flashinfer, "key_pool_norm")
    assert not hasattr(flashinfer.attention, "key_pool_norm")
    assert definition("hy_v4.key_pool_norm").relative_directory == "models/hy_v4/key_pool_norm"


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("params", cases.CASE_PARAMETERS)
def test_complete_groups(npu_runtime, aot_runtime, params):
    import torch
    import torch_npu

    inputs, kwargs, expected = cases.sample(torch, torch_npu, **params)
    actual = flashinfer.hy_v4.key_pool_norm(*inputs, **kwargs)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    atol, rtol = cases.tolerances(params)[0]
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.requires_soc("Ascend950")
def test_cache_update(npu_runtime, aot_runtime):
    import torch

    x = torch.randn(1, 5, 128)
    wk = torch.eye(128)
    gate = torch.zeros_like(wk)
    ape = torch.zeros(4, 128)
    cache = torch.full((2, 8, 256), -2.0)
    table = torch.ones(1, 1, dtype=torch.int32)
    start = torch.zeros(1, dtype=torch.int32)
    args = [t.npu() for t in (x, wk, gate, ape, cache, table, start)]
    result = flashinfer.hy_v4.key_pool_norm(
        *args, backend=flashinfer.Backend.ASCENDC, kernel_id="ascendc/hy_v4/key_pool_norm/native/Ascend950"
    )
    torch.testing.assert_close(result.cpu()[:, 0], x[:, :4].mean(1))
    cache[1, 4, :128] = x[0, 4]
    cache[1, 4, 128:] = 0
    torch.testing.assert_close(args[4].cpu(), cache)


def test_meta():
    import torch

    w = torch.empty(128, 128, device="meta")
    ape = w[:4]
    for seq in (0, 3, 4, 5, 7, 8, 9):
        x = torch.empty(16, seq, 128, device="meta")
        y = flashinfer.hy_v4.key_pool_norm(x, w, w, ape, rms_norm_weight=w[0])
        assert y.shape == (16, seq // 4, 128) and y.dtype == torch.bfloat16
        assert flashinfer.hy_v4.key_pool_norm(x, w, w, ape).dtype == torch.float32
        factor = torch.empty(16, seq // 4, 32, device="meta")
        rotated = flashinfer.hy_v4.key_pool_norm(x, w, w, ape, rms_norm_weight=w[0], cos=factor, sin=factor)
        assert rotated.shape == y.shape and rotated.dtype == y.dtype
    for removed in ("norm_weight", "norm_bias", "seqused"):
        with pytest.raises(TypeError, match=removed):
            flashinfer.hy_v4.key_pool_norm(x, w, w, ape, **{removed: None})
    cache = torch.empty(16, 4, 256, device="meta")
    table = torch.empty(16, 1, device="meta", dtype=torch.int32)
    start = table[:, 0]
    assert flashinfer.hy_v4.key_pool_norm(x, w, w, ape, cache, table, start).shape == (16, 3, 128)
    cu = torch.empty(17, device="meta", dtype=torch.int32)
    th = flashinfer.hy_v4.key_pool_norm(x.flatten(0, 1), w, w, ape, cache, table, start, cu_seqlens=cu)
    assert th.shape == (52, 128)
    for partial in (
        (cache, None, None),
        (None, table, None),
        (None, None, start),
        (cache, table, None),
        (cache, None, start),
        (None, table, start),
    ):
        with pytest.raises(ValueError, match="all None or all provided"):
            flashinfer.hy_v4.key_pool_norm(x, w, w, ape, *partial)
    with pytest.raises(ValueError, match="RMSNorm"):
        flashinfer.hy_v4.key_pool_norm(x, w, w, ape, cache, table, start, rms_norm_weight=w[0])
    with pytest.raises(ValueError, match="FP32 BSH"):
        flashinfer.hy_v4.key_pool_norm(x.flatten(0, 1), w, w, ape, cu_seqlens=start)
    with pytest.raises(ValueError, match="FP32"):
        flashinfer.hy_v4.key_pool_norm(x, w, w, ape, rms_norm_weight=w[0].bfloat16())


def test_rope_constraints():
    import torch

    x = torch.empty(2, 9, 128, device="meta")
    w = torch.empty(128, 128, device="meta")
    factor = torch.empty(2, 2, 32, device="meta")
    options = dict(cos=factor, sin=factor, rms_norm_weight=w[0])
    for invalid in (
        dict(cos=None),
        dict(sin=None),
        dict(rms_norm_weight=None),
        dict(rotary_mode=0),
        dict(cos=factor.bfloat16()),
        dict(sin=factor[:, :1].contiguous()),
        dict(cos=factor[:1]),
        dict(sin=factor.flatten(0, 1)),
        dict(cos=torch.empty(2, 2, 64, device="meta")),
        dict(
            state_cache=torch.empty(3, 16, 256, device="meta"),
            cache_block_table=torch.empty(2, 1, device="meta", dtype=torch.int32),
            start_pos=torch.empty(2, device="meta", dtype=torch.int32),
        ),
    ):
        with pytest.raises(ValueError, match="RoPE"):
            flashinfer.hy_v4.key_pool_norm(x, w, w, w[:4], **(options | invalid))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "batch,seq,mode,dtype",
    [
        (batch, seq, mode, "float32")
        for batch, seq in ((16, 4), (1024, 4), (3, 9))
        for mode in ("plain", "fused", "rope", "cached", "packed")
    ]
    + [(16, 4, mode, dtype) for mode in ("cached", "packed") for dtype in ("float16", "bfloat16")],
)
def test_key_pool_norm_graph_replay(device_runtime, aot_runtime, batch, seq, mode, dtype):
    """Replay with new data at fixed addresses and compare all defined outputs with eager."""
    torch, _ = device_runtime
    inputs, options, _ = cases.sample(
        torch, None, batch=batch, seq=seq, fused=mode in ("fused", "rope"), rope=mode == "rope"
    )
    x, wk, gate, ape = inputs
    x.nan_to_num_()
    if dtype != "float32":
        x, wk, gate = (t.repeat_interleave(8, dim=-1).to(getattr(torch, dtype)) for t in (x, wk, gate))
    original = x.clone()
    if mode == "rope":
        original_sin = options["sin"].clone()
    cached = mode in ("cached", "packed")
    if cached:
        cache = torch.zeros(batch + 1, 16, 256, device=x.device)
        table = torch.arange(1, batch + 1, dtype=torch.int32, device=x.device).view(batch, 1)
        start = torch.zeros(batch, dtype=torch.int32, device=x.device)
        options.update(state_cache=cache, cache_block_table=table, start_pos=start)
    if mode == "packed":
        x = x.flatten(0, 1)
        original = original.flatten(0, 1)
        options["cu_seqlens"] = torch.arange(batch + 1, dtype=torch.int32, device=x.device) * seq

    def prepare(index):
        x.copy_(original if index == 0 else -original)
        if mode == "rope":
            options["sin"].copy_(original_sin if index == 0 else -original_sin)
        if cached:
            start.fill_(index)
            cache.fill_(0.25 + index)

    def run():
        return flashinfer.hy_v4.key_pool_norm(x, wk, gate, ape, **options)

    def valid(result):
        # Start 0 and 1 produce the same number of complete groups for S=4 and S=9.
        if mode == "packed":
            return result[: batch * (seq // 4)]
        return result[:, : seq // 4]

    expected = []
    for index in (0, 1):
        prepare(index)
        expected.append((valid(run()).clone(), cache.clone() if cached else None))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            output = run()
        for index in (0, 1, 0, 1):
            prepare(index)
            output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            reference, state = expected[index]
            torch.testing.assert_close(valid(output), reference, rtol=0, atol=0)
            if cached:
                torch.testing.assert_close(cache, state, rtol=0, atol=0)
    finally:
        graph.reset()
