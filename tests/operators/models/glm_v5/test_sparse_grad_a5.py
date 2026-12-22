# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Model-specialized SFAG and SMLAG CATLASS DSL tests."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from flashinfer.catlass_dsl.models.glm_v5 import (
    sparse_flash_attention_grad as sfag_a5,
    sparse_flash_mla_grad as smlag_a5,
)
from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels._attention_device import (
    attention_device as sfag_attention_device,
)
from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels._attention_device import (
    attention_device as smlag_attention_device,
)


_ISOLATED_MODULES = (
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels._attention_grad_pipeline",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels._attention_grad_rope",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels._attention_grad_boundary",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels.sfag_kernels",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels.sfag",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels._attention_grad_pipeline",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels._attention_grad_rope",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels._attention_grad_boundary",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag_kernels",
    "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag",
)


def _isolate_attention_modules(monkeypatch):
    for mod in _ISOLATED_MODULES:
        parent_name, attr = mod.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            if hasattr(parent, attr):
                monkeypatch.delattr(parent, attr)
            else:
                monkeypatch.setattr(parent, attr, None, raising=False)
                delattr(parent, attr)
        if mod in sys.modules:
            monkeypatch.delitem(sys.modules, mod)
        else:
            monkeypatch.setitem(sys.modules, mod, None)
            del sys.modules[mod]


def test_model_entries_are_explicitly_exported():
    assert sfag_a5.__all__ == ["sparse_flash_attention_grad", "run_sfag"]
    assert smlag_a5.__all__ == ["sparse_flash_mla_grad", "run_smlag"]


def test_operator_modules_resolve_all_relative_imports(monkeypatch):
    catlass = ModuleType("catlass")
    catlass.__path__ = []
    tla = ModuleType("catlass.tla")
    runtime = ModuleType("catlass.tla.runtime")

    class Tensor:
        pass

    class Constexpr:
        @classmethod
        def __class_getitem__(cls, _item):
            return cls

    tla.Tensor = Tensor
    tla.Constexpr = Constexpr
    tla.Float32 = object()
    tla.Int32 = object()
    tla.kernel = lambda function: function
    tla.jit = lambda function: function
    runtime.from_dlpack = lambda *args, **kwargs: None
    catlass.tla = tla
    monkeypatch.setitem(sys.modules, "catlass", catlass)
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)
    monkeypatch.setitem(sys.modules, "catlass.tla.runtime", runtime)
    _isolate_attention_modules(monkeypatch)

    sfag = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels.sfag")
    smlag = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag")
    assert sfag.run_sfag.__module__ == sfag.__name__
    assert smlag.run_smlag.__module__ == smlag.__name__


def test_attention_device_respects_cube_and_vector_counts(monkeypatch):
    devices = {
        torch.device("cpu"): SimpleNamespace(
            name="Ascend950PR",
            cube_core_num=28,
            vector_core_num=56,
            L2_cache_size=112 << 20,
        ),
        torch.device("meta"): SimpleNamespace(
            name="Ascend950Other",
            cube_core_num=32,
            vector_core_num=48,
            L2_cache_size=96 << 20,
        ),
    }
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(get_device_properties=devices.__getitem__),
        raising=False,
    )
    for device_fn in (sfag_attention_device, smlag_attention_device):
        devices[torch.device("meta")].vector_core_num = 48
        read = device_fn.__wrapped__
        pr = read(torch.device("cpu"))
        other = read(torch.device("meta"))
        assert (pr.mixed_blocks, pr.l2_bytes) == (28, 112 << 20)
        assert (other.mixed_blocks, other.l2_bytes) == (24, 96 << 20)

        devices[torch.device("meta")].vector_core_num = 1
        with pytest.raises(RuntimeError, match="no resident Cube/Vector"):
            read(torch.device("meta"))


def _assert_gradients(actual, expected, *, atol=0.002, rtol=0.008):
    assert len(actual) == len(expected)
    for result, target in zip(actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.numel():
            result, target = result.cpu(), target.cpu()
            error = (result.float() - target.float()).abs()
            assert error.max().item() <= atol
            assert (error <= 1.0e-4 + rtol * target.abs()).float().mean().item() >= 0.999


def _sample(shape, generator):
    return torch.empty(shape, dtype=torch.bfloat16).uniform_(-0.2, 0.2, generator=generator)


def _sfag_reference(query, key_score, key_value, query_rope, key_rope, indices, dy):
    outputs, maxima, sums = [], [], []
    scale = 576**-0.5
    for row, selected in enumerate(indices):
        keys = key_score[0, selected, 0]
        values = key_value[0, selected, 0]
        ropes = key_rope[0, selected, 0]
        scores = (query[0, row] @ keys.T + query_rope[0, row] @ ropes.T) * scale
        maximum = scores.max(-1).values
        total = (scores - maximum[:, None]).exp().sum(-1)
        probabilities = (scores - maximum[:, None]).exp() / total[:, None]
        value_weights = probabilities.detach().to(dy.dtype).float()
        output = probabilities @ values.detach() + value_weights @ (values - values.detach())
        outputs.append(output)
        maxima.append(maximum)
        sums.append(total)
    saved = torch.stack(outputs)[None]
    saved.backward(dy.float())
    stats = torch.stack(maxima)[None, None], torch.stack(sums)[None, None]
    return saved.detach(), stats


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_sfag_full_tile_matches_independent_autograd():
    generator = torch.Generator().manual_seed(37)
    rows, kv_rows = 3, 2080
    query = _sample((1, rows, 64, 512), generator)
    key = _sample((1, kv_rows, 1, 512), generator)
    query_rope = _sample((1, rows, 64, 64), generator)
    key_rope = _sample((1, kv_rows, 1, 64), generator)
    indices = torch.randperm(2048, generator=generator).repeat(rows, 1)
    indices[:, -1] = indices[:, 0]
    dy = _sample(query.shape, generator)

    leaves = [tensor.float().requires_grad_() for tensor in (query, key, key, query_rope, key_rope)]
    saved, stats = _sfag_reference(*leaves, indices, dy)
    actual = sfag_a5.run_sfag(
        query.detach().npu(),
        key.detach().npu(),
        indices.int().view(1, rows, 1, 2048).npu(),
        dy.npu(),
        saved.to(query.dtype).npu(),
        stats[0].detach().npu(),
        stats[1].detach().npu(),
        query_rope.detach().npu(),
        key_rope.detach().npu(),
        576**-0.5,
    )
    expected = [leaf.grad.to(query.dtype) for leaf in leaves]
    _assert_gradients(actual, expected)


def _smlag_reference(query, original, compressed, rope_inputs, indices, dy, *, round_value_weights=False):
    outputs, stats, norms = [], [], []
    scale = (576 if rope_inputs else 512) ** -0.5
    query_rope, original_rope, compressed_rope = rope_inputs or (None, None, None)
    rows = query.shape[1]
    original_rows = original.shape[1]
    for row, selected in enumerate(indices):
        valid = selected >= 0
        positions = selected[valid]
        stop = original_rows - rows + row + 1
        window = slice(max(0, stop - 128), stop)
        keys = torch.cat((original[0, window, 0], compressed[0, positions, 0]))
        scores = query[0, row] @ keys.T
        if rope_inputs:
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, positions, 0]))
            scores = scores + query_rope[0, row] @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        if round_value_weights:
            # The fused and FP16 ratio-4 paths still use input-precision weights for dV.
            value_weights = probabilities.detach().to(dy.dtype).float()
            output = probabilities @ keys.detach() + value_weights @ (keys - keys.detach())
        else:
            output = probabilities @ keys
        outputs.append(output)
        stats.append(scores.logsumexp(-1))
        norm = torch.zeros(selected.shape, dtype=torch.float32)
        window_length = keys.shape[0] - positions.shape[0]
        norm[valid] = probabilities[:, window_length:].mean(0).detach()
        norms.append(norm)
    saved = torch.stack(outputs)[None]
    saved.backward(dy.float())
    return (
        saved.detach(),
        torch.stack(stats)[None, None],
        torch.stack(norms)[None, :, None],
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    ("use_rope", "full_tile"),
    [(False, True), (True, True), (True, False)],
    ids=["no_rope", "three_way_rope", "rope_boundary"],
)
def test_smlag_matches_independent_autograd(use_rope, full_tile):
    generator = torch.Generator().manual_seed(2026)
    rows = 2
    original_rows, compressed_rows = (132, 2050) if full_tile else (9, 4)
    query = _sample((1, rows, 64, 512), generator)
    original = _sample((1, original_rows, 1, 512), generator)
    compressed = _sample((1, compressed_rows, 1, 512), generator)
    dy = _sample(query.shape, generator)
    rope = ()
    if use_rope:
        rope = tuple(_sample((*tensor.shape[:-1], 64), generator) for tensor in (query, original, compressed))
    if full_tile:
        indices = torch.arange(2048).flip([0]).repeat(rows, 1)
        indices[:, -1] = indices[:, 0]
    else:
        indices = torch.tensor([[2, 0, 2], [2, 0, 2]])
        indices = torch.cat((indices, torch.full((rows, 2045), -1)), dim=1)

    inputs = (query, original, compressed, *rope)
    leaves = [tensor.float().requires_grad_() for tensor in inputs]
    leaf_rope = tuple(leaves[3:]) if use_rope else ()
    saved, lse, norm = _smlag_reference(*leaves[:3], leaf_rope, indices, dy, round_value_weights=full_tile)
    actual = smlag_a5.run_smlag(
        query.detach().npu(),
        dy.npu(),
        saved.to(query.dtype).npu(),
        lse.detach().npu(),
        original.detach().npu(),
        compressed.detach().npu(),
        indices.int().view(1, rows, 1, 2048).npu(),
        (576 if use_rope else 512) ** -0.5,
        *(tensor.detach().npu() for tensor in rope),
    )
    gradients = [leaf.grad.to(query.dtype) for leaf in leaves]
    empty = norm.new_empty(0)
    empty_q = torch.empty(0, dtype=query.dtype)
    expected = (
        *gradients[:3],
        empty,
        empty,
        norm,
        *(gradients[3:] if use_rope else (empty_q, empty_q, empty_q)),
    )
    _assert_gradients(actual, expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("cmp_ratio", [1, 4])
def test_smlag_bf16_boundary_preserves_probability_residual(cmp_ratio):
    # One original and two compressed tokens. Only channel 0 affects scores.
    query = torch.zeros((1, 1, 64, 512), dtype=torch.bfloat16)
    query[:, :, 32:, 0] = 0.69140625
    original = torch.zeros((1, 1, 1, 512), dtype=query.dtype)
    original[..., 0] = 1
    compressed = torch.zeros((1, 2, 1, 512), dtype=query.dtype)
    indices = torch.full((1, 1, 1, 128), -1, dtype=torch.int32)
    indices[..., :2] = torch.arange(2, dtype=torch.int32)

    # Opposing head contributions expose rounding in P.T @ dO. Channel 1
    # has zero key gradient, so the reference needs only the value term.
    dy = torch.zeros_like(query)
    dy[:, :, :32, 1] = 3
    dy[:, :, 32:, 1] = -2
    keys = torch.cat((original, compressed), dim=1)[0, :, 0].float()
    scores = query[0, 0].float() @ keys.T
    prob = scores.softmax(dim=-1)
    saved = torch.zeros_like(query)
    saved[0, 0, :, 0] = prob[:, 0]
    lse = scores.logsumexp(dim=-1).view(1, 1, 1, 64)
    expected = (prob.T @ dy[0, 0, :, 1].float()).to(query.dtype)

    _, dori, dcmp, *_ = smlag_a5.run_smlag(
        query.npu(),
        dy.npu(),
        saved.npu(),
        lse.npu(),
        original.npu(),
        compressed.npu(),
        indices.npu(),
        1.0,
        cmp_ratio=cmp_ratio,
    )
    actual = torch.cat((dori[0, :, 0, 1].cpu(), dcmp[0, :, 0, 1].cpu()))
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.015)


def _ratio1_forward_reference(query, original, compressed, rope, indices, scale):
    outputs, stats, norms = [], [], []
    rows = query.shape[1]
    for row in range(rows):
        stop = original.shape[1] - rows + row + 1
        window = slice(stop - 128, stop)
        selected = indices[0, row, 0]
        keys = torch.cat((original[0, window, 0], compressed[0, selected, 0])).float()
        scores = query[0, row].float() @ keys.T
        if rope:
            query_rope, original_rope, compressed_rope = rope
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, selected, 0])).float()
            scores = scores + query_rope[0, row].float() @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        outputs.append((probabilities @ keys).to(query.dtype))
        stats.append(scores.logsumexp(-1))
        norms.append(probabilities[:, 128:].mean(0))
    norm = torch.zeros_like(indices, dtype=torch.float32)
    norm[0, :, 0] = torch.stack(norms)
    return torch.stack(outputs)[None], torch.stack(stats)[None, None], norm


def _ratio1_cpu_gradients(inputs, rope, indices, dy, samples, scale):
    leaves = [tensor.float().requires_grad_() for tensor in (*inputs, *rope)]
    query, original, compressed = leaves[:3]
    query_rope, original_rope, compressed_rope = (*leaves[3:], None, None, None)[:3]
    outputs, norms = [], []
    rows = query.shape[1]
    for row in samples:
        stop = original.shape[1] - rows + row + 1
        window = slice(stop - 128, stop)
        selected = indices[row]
        keys = torch.cat((original[0, window, 0], compressed[0, selected, 0]))
        scores = query[0, row] @ keys.T
        if rope:
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, selected, 0]))
            scores = scores + query_rope[0, row] @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        outputs.append(probabilities @ keys)
        norms.append(probabilities[:, 128:].mean(0))
    saved = torch.stack(outputs)
    saved.backward(dy[0, list(samples)].float())
    gradients = [leaf.grad.to(inputs[0].dtype) for leaf in leaves]
    norm = torch.zeros((1, rows, 1, indices.shape[1]), dtype=torch.float32)
    for index, row in enumerate(samples):
        norm[0, row, 0] = norms[index]
    empty = norm.new_empty(0)
    empty_q = torch.empty(0, dtype=inputs[0].dtype)
    return (
        *gradients[:3],
        empty,
        empty,
        norm,
        *(gradients[3:] if rope else (empty_q, empty_q, empty_q)),
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("use_rope", [False, True], ids=["no_rope", "three_way_rope"])
def test_smlag_uncompressed_dual_bank_matches_independent_autograd(use_rope):
    generator = torch.Generator().manual_seed(91)
    rows, original_rows, compressed_rows = 129, 256, 2177
    query = _sample((1, rows, 64, 512), generator)
    original = _sample((1, original_rows, 1, 512), generator)
    compressed = _sample((1, compressed_rows, 1, 512), generator)
    rope = ()
    if use_rope:
        rope = tuple(_sample((*tensor.shape[:-1], 64), generator) for tensor in (query, original, compressed))
    indices = torch.arange(2048).flip([0]).repeat(rows, 1)
    indices[:, -1] = indices[:, 0]
    samples = (0, 1, 127, 128)
    dy = torch.zeros_like(query)
    dy[0, list(samples)] = _sample((len(samples), 64, 512), generator)
    scale = (576 if use_rope else 512) ** -0.5

    inputs = (query, original, compressed)
    device_inputs = tuple(tensor.npu() for tensor in inputs)
    device_rope = tuple(tensor.npu() for tensor in rope)
    device_indices = indices.int().view(1, rows, 1, 2048).npu()
    out, lse, forward_norms = _ratio1_forward_reference(
        *device_inputs,
        device_rope,
        device_indices,
        scale,
    )
    actual = smlag_a5.run_smlag(
        *device_inputs[:1],
        dy.npu(),
        out,
        lse,
        *device_inputs[1:],
        device_indices,
        scale,
        *device_rope,
        cmp_ratio=1,
    )
    expected = _ratio1_cpu_gradients(inputs, rope, indices, dy, samples, scale)
    expected = (*expected[:5], forward_norms.cpu(), *expected[6:])
    atol, rtol = (0.002, 0.012) if use_rope else (0.006, 0.012)
    _assert_gradients(actual, expected, atol=atol, rtol=rtol)


def _install_catlass_stub(monkeypatch):
    catlass = ModuleType("catlass")
    catlass.__path__ = []
    tla = ModuleType("catlass.tla")
    runtime = ModuleType("catlass.tla.runtime")

    class Tensor:
        pass

    class Constexpr:
        @classmethod
        def __class_getitem__(cls, _item):
            return cls

    tla.Tensor = Tensor
    tla.Constexpr = Constexpr
    tla.Float32 = lambda v: v
    tla.Int32 = lambda v: v
    tla.kernel = lambda function: function
    tla.jit = lambda function: function
    runtime.from_dlpack = lambda *args, **kwargs: None
    catlass.tla = tla
    monkeypatch.setitem(sys.modules, "catlass", catlass)
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)
    monkeypatch.setitem(sys.modules, "catlass.tla.runtime", runtime)
    _isolate_attention_modules(monkeypatch)
    sfag = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels.sfag")
    smlag = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag")
    sfag_boundary = importlib.import_module(
        "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels._attention_grad_boundary"
    )
    smlag_boundary = importlib.import_module(
        "flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels._attention_grad_boundary"
    )
    return sfag, smlag, (sfag_boundary, smlag_boundary)


def _cpu_boundary_product(left, right, *, transpose_left=False, transpose_right=False):
    lhs = left.float().transpose(1, 2) if transpose_left else left.float()
    rhs = right.float().transpose(1, 2) if transpose_right else right.float()
    return torch.bmm(lhs, rhs)


def test_public_signatures_match_documented_interfaces(monkeypatch):
    import inspect

    sfag, smlag, _ = _install_catlass_stub(monkeypatch)
    sfag_params = list(inspect.signature(sfag.sparse_flash_attention_grad).parameters.values())
    assert [p.name for p in sfag_params] == [
        "query",
        "key",
        "value",
        "sparse_indices",
        "d_out",
        "attn_out",
        "softmax_max",
        "softmax_sum",
        "scale_value",
        "sparse_block_size",
        "query_rope",
        "key_rope",
        "sinks",
        "actual_seq_qlen",
        "actual_seq_kvlen",
        "layout",
        "sparse_mode",
        "win_left",
        "win_right",
        "attention_mode",
    ]
    assert all(p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for p in sfag_params[:10])
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in sfag_params[10:])

    smlag_params = list(inspect.signature(smlag.sparse_flash_mla_grad).parameters.values())
    assert [p.name for p in smlag_params] == [
        "q",
        "dout",
        "attn_out",
        "softmax_lse",
        "ori_kv",
        "cmp_kv",
        "cmp_sparse_indices",
        "softmax_scale",
        "cmp_ratio",
        "ori_sparse_indices",
        "cu_seqlens_q",
        "cu_seqlens_ori_kv",
        "cu_seqlens_cmp_kv",
        "seqused_q",
        "seqused_ori_kv",
        "seqused_cmp_kv",
        "cmp_residual_kv",
        "ori_topk_length",
        "cmp_topk_length",
        "sinks",
        "metadata",
        "ori_mask_mode",
        "cmp_mask_mode",
        "ori_win_left",
        "ori_win_right",
        "layout_q",
        "layout_kv",
        "query_rope",
        "ori_key_rope",
        "cmp_key_rope",
    ]
    assert all(p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for p in smlag_params[:9])
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in smlag_params[9:])
    smlag_defaults = {p.name: p.default for p in smlag_params}
    assert (
        smlag_defaults["ori_mask_mode"],
        smlag_defaults["cmp_mask_mode"],
        smlag_defaults["ori_win_left"],
        smlag_defaults["ori_win_right"],
    ) == (4, 3, 127, 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_rope", [False, True])
def test_sfag_generalized_bsnd_boundary_matches_autograd(monkeypatch, dtype, use_rope):
    heads = 64
    sfag, _, (sfag_boundary, _) = _install_catlass_stub(monkeypatch)
    monkeypatch.setattr(sfag_boundary, "_boundary_product", _cpu_boundary_product)

    generator = torch.Generator().manual_seed(101 + heads + int(use_rope))
    batch, rows, kv_rows, topk = 2, 2, 4, 1024
    query = torch.empty((batch, rows, heads, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    key = torch.empty((batch, kv_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    dy = torch.empty_like(query).uniform_(-0.2, 0.2, generator=generator)
    qr = (
        torch.empty((batch, rows, heads, 64), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
        if use_rope
        else None
    )
    kr = (
        torch.empty((batch, kv_rows, 1, 64), dtype=dtype).uniform_(-0.2, 0.2, generator=generator) if use_rope else None
    )

    indices = torch.full((batch, rows, 1, topk), 0, dtype=torch.int32)
    for b in range(batch):
        for r in range(rows):
            vis = kv_rows - rows + r + 1
            indices[b, r, 0, :vis] = torch.arange(vis, dtype=torch.int32).flip(0)

    scale = (576 if use_rope else 512) ** -0.5
    outs, maxs, sums = [], [], []
    exp_dq, exp_dk, exp_dv, exp_dqr, exp_dkr = [], [], [], [], []
    for b in range(batch):
        q_leaf = query[b : b + 1].float().requires_grad_()
        k_leaf = key[b : b + 1].float().requires_grad_()
        v_leaf = key[b : b + 1].float().requires_grad_()
        qr_leaf = qr[b : b + 1].float().requires_grad_() if use_rope else None
        kr_leaf = kr[b : b + 1].float().requires_grad_() if use_rope else None
        row_outs, row_maxs, row_sums = [], [], []
        for r in range(rows):
            vis = kv_rows - rows + r + 1
            sel = indices[b, r, 0, :vis].long()
            k_sel = k_leaf[0, sel, 0]
            v_sel = v_leaf[0, sel, 0]
            sc = q_leaf[0, r] @ k_sel.T
            if use_rope:
                sc = sc + qr_leaf[0, r] @ kr_leaf[0, sel, 0].T
            sc = sc * scale
            mx = sc.max(-1).values
            sm = (sc - mx[:, None]).exp().sum(-1)
            prob = (sc - mx[:, None]).exp() / sm[:, None]
            vw = prob.detach().to(dtype).float()
            row_outs.append(prob @ v_sel.detach() + vw @ (v_sel - v_sel.detach()))
            row_maxs.append(mx)
            row_sums.append(sm)
        out_b = torch.stack(row_outs)[None]
        out_b.backward(dy[b : b + 1].float())
        outs.append(out_b.detach().to(dtype))
        maxs.append(torch.stack(row_maxs)[None, None].detach())
        sums.append(torch.stack(row_sums)[None, None].detach())
        exp_dq.append(q_leaf.grad.to(dtype))
        exp_dk.append(k_leaf.grad.to(dtype))
        exp_dv.append(v_leaf.grad.to(dtype))
        if use_rope:
            exp_dqr.append(qr_leaf.grad.to(dtype))
            exp_dkr.append(kr_leaf.grad.to(dtype))

    out = torch.cat(outs, dim=0)
    smax = torch.cat(maxs, dim=0)
    ssum = torch.cat(sums, dim=0)

    dq_list, dk_list, dv_list, dqr_list, dkr_list = [], [], [], [], []
    for b in range(batch):
        res = sfag._sfag_single_sequence(
            query[b : b + 1],
            key[b : b + 1],
            key[b : b + 1],
            indices[b : b + 1],
            dy[b : b + 1],
            out[b : b + 1],
            smax[b : b + 1],
            ssum[b : b + 1],
            scale,
            qr[b : b + 1] if use_rope else None,
            kr[b : b + 1] if use_rope else None,
        )
        dq_list.append(res[0])
        dk_list.append(res[1])
        dv_list.append(res[2])
        if use_rope:
            dqr_list.append(res[3])
            dkr_list.append(res[4])
        else:
            assert res[3].shape == (0,) and res[3].dtype == dtype
            assert res[4].shape == (0,) and res[4].dtype == dtype
        assert res[5].shape == (0,) and res[5].dtype == torch.float32

    _assert_gradients([torch.cat(dq_list, 0)], [torch.cat(exp_dq, 0)], atol=0.005, rtol=0.015)
    _assert_gradients([torch.cat(dk_list, 0)], [torch.cat(exp_dk, 0)], atol=0.005, rtol=0.015)
    _assert_gradients([torch.cat(dv_list, 0)], [torch.cat(exp_dv, 0)], atol=0.005, rtol=0.015)
    if use_rope:
        _assert_gradients([torch.cat(dqr_list, 0)], [torch.cat(exp_dqr, 0)], atol=0.005, rtol=0.015)
        _assert_gradients([torch.cat(dkr_list, 0)], [torch.cat(exp_dkr, 0)], atol=0.005, rtol=0.015)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_rope", [False, True])
def test_smlag_bsnd_boundary_matches_autograd(monkeypatch, dtype, use_rope):
    heads = 64
    _, smlag, (_, smlag_boundary) = _install_catlass_stub(monkeypatch)
    monkeypatch.setattr(smlag_boundary, "_boundary_product", _cpu_boundary_product)
    monkeypatch.setattr(
        smlag,
        "attention_device",
        lambda _dev: SimpleNamespace(mixed_blocks=28, l2_bytes=112 << 20),
    )

    generator = torch.Generator().manual_seed(202 + heads + int(use_rope))
    rows, ori_rows, cmp_rows, topk = 2, 6, 4, 128
    q = torch.empty((1, rows, heads, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    ori = torch.empty((1, ori_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    cmp = torch.empty((1, cmp_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    dy = torch.empty_like(q).uniform_(-0.2, 0.2, generator=generator)
    rope = ()
    if use_rope:
        rope = tuple(
            torch.empty((*t.shape[:-1], 64), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
            for t in (q, ori, cmp)
        )
    indices = torch.full((rows, topk), -1, dtype=torch.int32)
    indices[:, :3] = torch.tensor([[2, 0, 2], [2, 0, 2]], dtype=torch.int32)
    scale = (576 if use_rope else 512) ** -0.5

    leaves = [t.float().requires_grad_() for t in (q, ori, cmp, *rope)]
    saved, lse, norm = _smlag_reference(
        *leaves[:3],
        tuple(leaves[3:]) if use_rope else (),
        indices,
        dy,
        round_value_weights=dtype == torch.float16,
    )
    actual = smlag._smlag_single_sequence(
        q,
        dy,
        saved.to(dtype),
        lse.detach(),
        ori,
        cmp,
        indices.view(1, rows, 1, topk),
        None,
        None,
        None,
        torch.zeros(1, dtype=torch.int32),
        None,
        None,
        scale,
        4,
        *(rope if use_rope else (None, None, None)),
    )
    grads = [leaf.grad.to(dtype) for leaf in leaves]
    empty = torch.empty(0, dtype=torch.float32)
    empty_q = torch.empty(0, dtype=dtype)
    expected = (
        *grads[:3],
        empty,
        empty,
        norm,
        *(grads[3:] if use_rope else (empty_q, empty_q, empty_q)),
    )
    _assert_gradients(actual, expected, atol=0.005, rtol=0.015)


def test_sfag_and_smlag_fused_dispatch_large_topk_allocates_work_indices(monkeypatch):
    import contextlib

    sfag, smlag, _ = _install_catlass_stub(monkeypatch)
    fake_caps = SimpleNamespace(mixed_blocks=16, l2_bytes=64 << 20)
    monkeypatch.setattr(sfag, "attention_device", lambda _dev: fake_caps)
    monkeypatch.setattr(smlag, "attention_device", lambda _dev: fake_caps)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(device=lambda _d: contextlib.nullcontext()),
        raising=False,
    )

    sfag_calls = []

    def fake_sfag_stage(kernel, tensors, scalars=(), constants=(), *, blocks=None):
        sfag_calls.append((kernel.__name__, tuple(t.shape for t in tensors), constants, blocks))
        # Zero status tensor (index -2) so fused check passes.
        tensors[-2].zero_()

    monkeypatch.setattr(sfag, "_stage", fake_sfag_stage)
    for topk, has_rope, expected_work_shape in (
        (1024, False, (1,)),
        (2048, True, (1,)),
        (4096, False, (32, 4096)),
        (8192, True, (32, 8192)),
    ):
        sfag_calls.clear()
        rows, kv_rows = 2, topk + 16
        q = torch.zeros((1, rows, 64, 512), dtype=torch.float16)
        k = torch.zeros((1, kv_rows, 1, 512), dtype=torch.float16)
        idx = torch.zeros((1, rows, 1, topk), dtype=torch.int32)
        smax = torch.zeros((1, 1, rows, 64), dtype=torch.float32)
        ssum = torch.ones((1, 1, rows, 64), dtype=torch.float32)
        qr = torch.zeros((1, rows, 64, 64), dtype=torch.float16) if has_rope else None
        kr = torch.zeros((1, kv_rows, 1, 64), dtype=torch.float16) if has_rope else None
        out_tensors = sfag._sfag_single_sequence(q, k, k, idx, q, q, smax, ssum, 512**-0.5, qr, kr)
        assert len(sfag_calls) == 1
        assert sfag_calls[0][0] == "_sfag_cvc"
        assert sfag_calls[0][1][-1] == expected_work_shape
        assert sfag_calls[0][2][-1] is has_rope
        if not has_rope:
            assert out_tensors[3].shape == (0,) and out_tensors[4].shape == (0,)

    smlag_calls = []

    def fake_smlag_stage(kernel, tensors, scalars=(), constants=(), *, blocks=None):
        smlag_calls.append((kernel.__name__, tuple(t.shape for t in tensors), constants, blocks))
        # Zero status tensor (index -3 for _smlag_cvc, -2 for _smlag_rope_cvc).
        if kernel.__name__ == "_smlag_cvc":
            tensors[-3].zero_()
        else:
            tensors[-2].zero_()

    monkeypatch.setattr(smlag, "_stage", fake_smlag_stage)
    for topk, use_rope, expected_work_shape in (
        (2048, False, (1,)),
        (4096, False, (32, 2048)),
        (8192, False, (32, 4096)),
        (2048, True, (1,)),
        (4096, True, (32, 4224)),
        (8192, True, (32, 8320)),
    ):
        smlag_calls.clear()
        rows, ori_rows, cmp_rows = 2, 132, topk + 16
        q = torch.zeros((1, rows, 64, 512), dtype=torch.float16)
        ori = torch.zeros((1, ori_rows, 1, 512), dtype=torch.float16)
        cmp = torch.zeros((1, cmp_rows, 1, 512), dtype=torch.float16)
        lse = torch.zeros((1, 1, rows, 64), dtype=torch.float32)
        idx = torch.zeros((1, rows, 1, topk), dtype=torch.int32)
        res = torch.zeros((1,), dtype=torch.int32)
        qr = torch.zeros((1, rows, 64, 64), dtype=torch.float16) if use_rope else None
        okr = torch.zeros((1, ori_rows, 1, 64), dtype=torch.float16) if use_rope else None
        ckr = torch.zeros((1, cmp_rows, 1, 64), dtype=torch.float16) if use_rope else None
        smlag._smlag_single_sequence(
            q,
            q,
            q,
            lse,
            ori,
            cmp,
            idx,
            None,
            None,
            None,
            res,
            None,
            None,
            512**-0.5,
            4,
            qr,
            okr,
            ckr,
        )
        assert len(smlag_calls) == 1
        assert smlag_calls[0][1][-1] == expected_work_shape


@pytest.mark.parametrize("heads", [32, 128])
def test_sparse_grad_catlass_rejects_unsupported_heads(monkeypatch, heads):
    sfag, smlag, _ = _install_catlass_stub(monkeypatch)
    q = torch.empty((1, 2, heads, 512), dtype=torch.bfloat16)
    k = torch.empty((1, 4, 1, 512), dtype=q.dtype)
    idx = torch.empty((1, 2, 1, 1024), dtype=torch.int32)
    stats = torch.empty((1, 1, 2, heads), dtype=torch.float32)
    with pytest.raises(ValueError, match="N1=64"):
        sfag.sparse_flash_attention_grad(q, k, k, idx, q, q, stats, stats, 1.0, 1)
    with pytest.raises(ValueError, match="N1=64"):
        smlag.sparse_flash_mla_grad(q, q, q, stats, k, k, idx, 1.0, 1)


def test_sparse_grad_validation_rejections(monkeypatch):
    sfag, smlag, _ = _install_catlass_stub(monkeypatch)

    q = torch.zeros((1, 2, 64, 512), dtype=torch.bfloat16)
    k = torch.zeros((1, 4, 1, 512), dtype=torch.bfloat16)
    idx = torch.zeros((1, 2, 1, 1024), dtype=torch.int32)
    s = torch.zeros((1, 1, 2, 64), dtype=torch.float32)
    qr = torch.zeros((1, 2, 64, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supplied together"):
        sfag.sparse_flash_attention_grad(q, k, k, idx, q, q, s, s, 1.0, 1, query_rope=qr, key_rope=None)

    with pytest.raises(ValueError, match="scale_value"):
        sfag.sparse_flash_attention_grad(q, k, k, idx, q, q, s, s, 0.0, 1)
    with pytest.raises(ValueError, match="softmax_scale"):
        smlag.sparse_flash_mla_grad(q, q, q, s, k, k, idx[:, :, :, :128], -1.0, 1)

    with pytest.raises(ValueError, match="CATLASS SFAG expects"):
        sfag.sparse_flash_attention_grad(q, k, k, idx, q, q, s, s, 1.0, 1, layout="TND")
    with pytest.raises(ValueError, match="CATLASS SFAG expects"):
        sfag.sparse_flash_attention_grad(
            q,
            k,
            k,
            idx,
            q,
            q,
            s,
            s,
            1.0,
            1,
            actual_seq_qlen=torch.tensor([2], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="CATLASS SFAG expects"):
        sfag.sparse_flash_attention_grad(
            q,
            k,
            k,
            idx,
            q,
            q,
            s,
            s,
            1.0,
            1,
            actual_seq_kvlen=torch.tensor([4], dtype=torch.int32),
        )

    idx_bad_k = torch.zeros((1, 2, 1, 100), dtype=torch.int32)
    with pytest.raises(ValueError, match="CATLASS SMLAG supports"):
        smlag.sparse_flash_mla_grad(q, q, q, s, k, k, idx_bad_k, 1.0, 4)
    with pytest.raises(ValueError, match="layout_q == layout_kv"):
        smlag.sparse_flash_mla_grad(
            q,
            q,
            q,
            s,
            k,
            k,
            idx[:, :, :, :128],
            1.0,
            4,
            layout_q="TND",
            layout_kv="BSND",
        )
    with pytest.raises(ValueError, match="CATLASS SMLAG supports"):
        smlag.sparse_flash_mla_grad(
            q,
            q,
            q,
            s,
            k,
            k,
            idx[:, :, :, :128],
            1.0,
            4,
            ori_topk_length=torch.ones((1, 2, 1), dtype=torch.int32),
        )
    for key in ("cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv"):
        with pytest.raises(ValueError, match="CATLASS SMLAG supports"):
            smlag.sparse_flash_mla_grad(
                q,
                q,
                q,
                s,
                k,
                k,
                idx[:, :, :, :128],
                1.0,
                4,
                **{key: torch.tensor([0, 2], dtype=torch.int32)},
            )


def _causal_smlag_ratio4_reference(
    query,
    original,
    compressed,
    query_rope,
    original_rope,
    compressed_rope,
    indices,
    dy,
    scale,
):
    """Independent FP32 autograd reference for SMLAG cmp_ratio=4 with S1=S2 and three-way RoPE."""
    rows = query.shape[1]
    topk = indices.shape[-1]
    qf = query[0].float().detach().requires_grad_(True)
    qrf = query_rope[0].float().detach().requires_grad_(True)
    orif = original[0, :, 0].float().detach().requires_grad_(True)
    cmpf = compressed[0, :, 0].float().detach().requires_grad_(True)
    orirf = original_rope[0, :, 0].float().detach().requires_grad_(True)
    cmprf = compressed_rope[0, :, 0].float().detach().requires_grad_(True)

    outs, lses, norms = [], [], []
    for i in range(rows):
        w_start = max(0, i - 127)
        w_k = orif[w_start : i + 1]
        w_kr = orirf[w_start : i + 1]
        vis = min((i + 1) // 4, topk)
        if vis > 0:
            c_ids = indices[i, :vis].long()
            kk = torch.cat((w_k, cmpf[c_ids]), dim=0)
            kkr = torch.cat((w_kr, cmprf[c_ids]), dim=0)
        else:
            kk, kkr = w_k, w_kr
        sc = (qf[i] @ kk.T + qrf[i] @ kkr.T) * scale
        lse_i = torch.logsumexp(sc, dim=-1)
        p_i = (sc - lse_i[:, None]).exp()
        outs.append(p_i @ kk)
        lses.append(lse_i)
        n_row = torch.zeros(topk, dtype=torch.float32)
        if vis > 0:
            n_row[:vis] = p_i[:, w_k.shape[0] :].mean(0)
        norms.append(n_row)

    out_ref = torch.stack(outs, dim=0)
    lse_ref = torch.stack(lses, dim=0)
    norm_ref = torch.stack(norms, dim=0)
    (out_ref * dy[0].float()).sum().backward()

    dt = query.dtype
    empty = torch.empty(0, dtype=torch.float32)
    expected = (
        qf.grad.to(dt).unsqueeze(0),
        orif.grad.to(dt).view_as(original),
        cmpf.grad.to(dt).view_as(compressed),
        empty,
        empty,
        norm_ref.view(1, rows, 1, topk),
        qrf.grad.to(dt).unsqueeze(0),
        orirf.grad.to(dt).view_as(original_rope),
        cmprf.grad.to(dt).view_as(compressed_rope),
    )
    return (
        out_ref.detach().to(dt).unsqueeze(0),
        lse_ref.detach().view(1, 1, rows, 64),
        expected,
    )


def _assert_dense_bf16_gradients(actual, expected):
    """ULP-aware check for dense multi-row BF16 accumulation (1 BF16 ULP = 2^-7 * 2^exp)."""
    assert len(actual) == len(expected)
    for result, target in zip(actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.numel():
            r_f = result.detach().cpu().float()
            t_f = target.detach().cpu().float()
            error = (r_f - t_f).abs()
            peak = t_f.abs().max().item()
            if peak > 0.0 and target.dtype == torch.bfloat16:
                import math

                ulp = math.ldexp(1.0, math.floor(math.log2(peak)) - 7)
                max_atol = max(0.002, 2.0 * ulp)
            else:
                max_atol = 0.002
            assert error.max().item() <= max_atol, f"max_abs={error.max().item()} > {max_atol} (peak={peak})"
            t_norm = t_f.pow(2).sum().sqrt().item()
            if t_norm > 0.0:
                l2_rel = error.pow(2).sum().sqrt().item() / t_norm
                assert l2_rel <= 0.005, f"l2_rel={l2_rel} > 0.005"
            assert (error <= 5.0e-4 + 0.016 * t_f.abs()).float().mean().item() >= 0.998


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sfag_fused_prefix_three_stage_matches_autograd(monkeypatch, dtype):
    """End-to-end A5 test for SFAG fused_prefix (S1 > 128) and tile_lag=1 pipeline across row 127/128."""
    sfag_mod = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad.kernels.sfag")
    orig_stage = sfag_mod._stage
    launched = []

    def spy_stage(kernel, *args, **kwargs):
        launched.append(kernel.__name__)
        return orig_stage(kernel, *args, **kwargs)

    monkeypatch.setattr(sfag_mod, "_stage", spy_stage)

    generator = torch.Generator().manual_seed(131)
    rows, kv_rows, topk = 256, 1024, 1024
    query = _sample((1, rows, 64, 512), generator).to(dtype)
    key = _sample((1, kv_rows, 1, 512), generator).to(dtype)
    query_rope = _sample((1, rows, 64, 64), generator).to(dtype)
    key_rope = _sample((1, kv_rows, 1, 64), generator).to(dtype)
    dy = _sample(query.shape, generator).to(dtype)
    scale = 576**-0.5

    row_ids = torch.arange(rows, dtype=torch.int32)
    slots = torch.arange(topk, dtype=torch.int32)[None, :]
    vis = (kv_rows - rows + row_ids + 1)[:, None]
    indices = torch.where(slots < vis, (slots * 7) % vis, torch.tensor(-1, dtype=torch.int32))
    # Inject a duplicate active index on rows >= 128 to exercise atomic accumulation
    indices[128:, 1] = indices[128:, 0]

    qf = query[0].float().detach().requires_grad_(True)
    kf = key[0, :, 0].float().detach().requires_grad_(True)
    vf = key[0, :, 0].float().detach().requires_grad_(True)
    qrf = query_rope[0].float().detach().requires_grad_(True)
    krf = key_rope[0, :, 0].float().detach().requires_grad_(True)
    outs, smaxs, ssums = [], [], []
    for i in range(rows):
        v_cnt = min(kv_rows - rows + i + 1, topk)
        c_ids = indices[i, :v_cnt].long()
        sc = (qf[i] @ kf[c_ids].T + qrf[i] @ krf[c_ids].T) * scale
        m_i = sc.max(dim=-1).values
        e_i = (sc - m_i[:, None]).exp()
        s_i = e_i.sum(dim=-1)
        p_i = e_i / s_i[:, None]
        outs.append(p_i @ vf[c_ids])
        smaxs.append(m_i)
        ssums.append(s_i)
    out_ref = torch.stack(outs, dim=0)
    (out_ref * dy[0].float()).sum().backward()

    actual = sfag_a5.run_sfag(
        query.npu(),
        key.npu(),
        indices.view(1, rows, 1, topk).npu(),
        dy.npu(),
        out_ref.detach().to(dtype).unsqueeze(0).npu(),
        torch.stack(smaxs, dim=0).detach().view(1, 1, rows, 64).npu(),
        torch.stack(ssums, dim=0).detach().view(1, 1, rows, 64).npu(),
        query_rope.npu(),
        key_rope.npu(),
        scale,
    )
    assert "_sfag_cvc" in launched
    expected = (
        qf.grad.to(dtype).unsqueeze(0),
        kf.grad.to(dtype).view_as(key),
        vf.grad.to(dtype).view_as(key),
        qrf.grad.to(dtype).unsqueeze(0),
        krf.grad.to(dtype).view_as(key_rope),
    )
    if dtype == torch.bfloat16:
        _assert_dense_bf16_gradients(actual, expected)
    else:
        _assert_gradients(actual, expected)
    for boundary_row in (127, 128):
        assert torch.allclose(
            actual[0][0, boundary_row].cpu().float(),
            expected[0][0, boundary_row].float(),
            atol=0.002,
            rtol=0.008,
        )
        assert torch.allclose(
            actual[3][0, boundary_row].cpu().float(),
            expected[3][0, boundary_row].float(),
            atol=0.002,
            rtol=0.008,
        )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_smlag_compressed_prefix_fused_matches_autograd_across_prefix_boundary(monkeypatch, dtype):
    """End-to-end A5 test for SMLAG cmp_ratio=4 fused_compressed_prefix (S1=S2=512, cmp=128=K2) and row 127/128."""
    smlag_mod = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag")
    orig_stage = smlag_mod._stage
    launched = []

    def spy_stage(kernel, *args, **kwargs):
        launched.append(kernel.__name__)
        return orig_stage(kernel, *args, **kwargs)

    monkeypatch.setattr(smlag_mod, "_stage", spy_stage)

    generator = torch.Generator().manual_seed(137)
    rows, cmp_rows, topk = 512, 128, 128
    query = _sample((1, rows, 64, 512), generator).to(dtype)
    original = _sample((1, rows, 1, 512), generator).to(dtype)
    compressed = _sample((1, cmp_rows, 1, 512), generator).to(dtype)
    query_rope = _sample((1, rows, 64, 64), generator).to(dtype)
    original_rope = _sample((1, rows, 1, 64), generator).to(dtype)
    compressed_rope = _sample((1, cmp_rows, 1, 64), generator).to(dtype)
    dy = _sample(query.shape, generator).to(dtype)
    scale = 576**-0.5

    row_ids = torch.arange(rows, dtype=torch.int32)
    slots = torch.arange(topk, dtype=torch.int32)[None, :]
    vis = ((row_ids + 1) // 4)[:, None]
    indices = torch.where(slots < vis, (slots * 7) % vis.clamp_min(1), torch.tensor(-1, dtype=torch.int32))

    attn_out, lse, expected = _causal_smlag_ratio4_reference(
        query,
        original,
        compressed,
        query_rope,
        original_rope,
        compressed_rope,
        indices,
        dy,
        scale,
    )
    actual = smlag_a5.run_smlag(
        query.npu(),
        dy.npu(),
        attn_out.npu(),
        lse.npu(),
        original.npu(),
        compressed.npu(),
        indices.view(1, rows, 1, topk).npu(),
        scale,
        query_rope.npu(),
        original_rope.npu(),
        compressed_rope.npu(),
        cmp_ratio=4,
    )
    assert "_smlag_rope_cvc" in launched
    if dtype == torch.bfloat16:
        _assert_dense_bf16_gradients(actual, expected)
    else:
        _assert_gradients(actual, expected)
    for boundary_row in (127, 128):
        assert torch.allclose(
            actual[0][0, boundary_row].cpu().float(),
            expected[0][0, boundary_row].float(),
            atol=0.002,
            rtol=0.008,
        )
        assert torch.allclose(
            actual[5][0, boundary_row].cpu().float(),
            expected[5][0, boundary_row].float(),
            atol=1e-4,
            rtol=1e-3,
        )
        assert torch.allclose(
            actual[6][0, boundary_row].cpu().float(),
            expected[6][0, boundary_row].float(),
            atol=0.002,
            rtol=0.008,
        )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_smlag_compressed_prefix_short_kv_routes_safely_without_oob(monkeypatch):
    """Regression test for P0 OOB guard: S1=132, ori=132, cmp=33 < K2=128 must route safely without OOB."""
    smlag_mod = importlib.import_module("flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad.kernels.smlag")
    orig_stage = smlag_mod._stage
    launched = []

    def spy_stage(kernel, *args, **kwargs):
        launched.append(kernel.__name__)
        return orig_stage(kernel, *args, **kwargs)

    monkeypatch.setattr(smlag_mod, "_stage", spy_stage)

    generator = torch.Generator().manual_seed(149)
    rows, cmp_rows, topk = 132, 33, 128
    dtype = torch.bfloat16
    query = _sample((1, rows, 64, 512), generator).to(dtype)
    original = _sample((1, rows, 1, 512), generator).to(dtype)
    compressed = _sample((1, cmp_rows, 1, 512), generator).to(dtype)
    query_rope = _sample((1, rows, 64, 64), generator).to(dtype)
    original_rope = _sample((1, rows, 1, 64), generator).to(dtype)
    compressed_rope = _sample((1, cmp_rows, 1, 64), generator).to(dtype)
    dy = _sample(query.shape, generator).to(dtype)
    scale = 576**-0.5

    row_ids = torch.arange(rows, dtype=torch.int32)
    slots = torch.arange(topk, dtype=torch.int32)[None, :]
    vis = ((row_ids + 1) // 4)[:, None]
    indices = torch.where(slots < vis, slots, torch.tensor(-1, dtype=torch.int32))

    attn_out, lse, expected = _causal_smlag_ratio4_reference(
        query,
        original,
        compressed,
        query_rope,
        original_rope,
        compressed_rope,
        indices,
        dy,
        scale,
    )
    actual = smlag_a5.run_smlag(
        query.npu(),
        dy.npu(),
        attn_out.npu(),
        lse.npu(),
        original.npu(),
        compressed.npu(),
        indices.view(1, rows, 1, topk).npu(),
        scale,
        query_rope.npu(),
        original_rope.npu(),
        compressed_rope.npu(),
        cmp_ratio=4,
    )
    assert "_smlag_rope_cvc" not in launched
    _assert_dense_bf16_gradients(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sfag_boundary_ignores_minus_one_padding_and_rejects_other_negatives(monkeypatch, dtype):
    """P1 regression: SFAG boundary path ignores -1 padding like CPU reference, while rejecting < -1."""
    sfag, _, (sfag_boundary, _) = _install_catlass_stub(monkeypatch)
    monkeypatch.setattr(sfag_boundary, "_boundary_product", _cpu_boundary_product)

    generator = torch.Generator().manual_seed(163)
    rows, kv_rows, heads, topk = 2, 4, 64, 1024
    query = torch.empty((1, rows, heads, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    key = torch.empty((1, kv_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    dy = torch.empty_like(query).uniform_(-0.2, 0.2, generator=generator)
    scale = 512**-0.5

    # [0, -1, ...] when visible >= 3 must be masked cleanly without raising ValueError
    indices = torch.full((1, rows, 1, topk), -1, dtype=torch.int32)
    indices[0, 0, 0, 0] = 0
    indices[0, 1, 0, 0] = 0
    indices[0, 1, 0, 2] = 2

    q_leaf = query[0].float().requires_grad_()
    k_leaf = key[0, :, 0].float().requires_grad_()
    v_leaf = key[0, :, 0].float().requires_grad_()
    outs, smaxs, ssums = [], [], []
    for r in range(rows):
        sel = indices[0, r, 0]
        valid = (sel >= 0) & (sel <= kv_rows - rows + r)
        safe = sel.clamp(min=0).long()
        sc = (q_leaf[r] @ k_leaf[safe].T) * scale
        sc = sc.masked_fill(~valid[None, :], float("-inf"))
        m = sc.amax(dim=-1)
        p = torch.where(valid[None, :], (sc - m[:, None]).exp(), torch.zeros_like(sc))
        s = p.sum(dim=-1)
        w = p / s[:, None].clamp(min=1e-30)
        vw = w.detach().to(dtype).float()
        v_sel = v_leaf[safe]
        outs.append(w @ v_sel.detach() + vw @ (v_sel - v_sel.detach()))
        smaxs.append(m)
        ssums.append(s)
    out_ref = torch.stack(outs, dim=0)
    (out_ref * dy[0].float()).sum().backward()

    saved_out = out_ref.detach().to(dtype).unsqueeze(0)
    smax = torch.stack(smaxs, dim=0).detach().view(1, 1, rows, heads)
    ssum = torch.stack(ssums, dim=0).detach().view(1, 1, rows, heads)
    actual = sfag._sfag_single_sequence(
        query,
        key,
        key,
        indices,
        dy,
        saved_out,
        smax,
        ssum,
        scale,
        None,
        None,
    )
    expected = (
        q_leaf.grad.to(dtype).unsqueeze(0),
        k_leaf.grad.to(dtype).view_as(key),
        v_leaf.grad.to(dtype).view_as(key),
        torch.empty(0, dtype=dtype),
        torch.empty(0, dtype=dtype),
        torch.empty(0, dtype=torch.float32),
    )
    if dtype == torch.bfloat16:
        _assert_dense_bf16_gradients(actual, expected)
    else:
        _assert_gradients(actual, expected)

    bad_indices = indices.clone()
    bad_indices[0, 0, 0, 1] = -2
    with pytest.raises(ValueError, match="outside its query's visible KV range"):
        sfag._sfag_single_sequence(
            query,
            key,
            key,
            bad_indices,
            dy,
            saved_out,
            smax,
            ssum,
            scale,
            None,
            None,
        )


def test_smlag_partial_seqused_cmp_kv_falls_back_to_boundary(monkeypatch):
    """P2 regression: S3=132, seqused_cmp_kv=129, topk=128 must fall back to boundary path as documented."""
    _, smlag_mod, (_, smlag_boundary) = _install_catlass_stub(monkeypatch)
    monkeypatch.setattr(smlag_boundary, "_boundary_product", _cpu_boundary_product)
    monkeypatch.setattr(
        smlag_mod,
        "attention_device",
        lambda _device: SimpleNamespace(mixed_blocks=32, l2_bytes=192 * 1024 * 1024),
    )

    def fail_stage(*_args, **_kwargs):
        raise AssertionError("fused kernel _stage must not be called when seqused_cmp_kv < S3")

    monkeypatch.setattr(smlag_mod, "_stage", fail_stage)

    generator = torch.Generator().manual_seed(173)
    rows, ori_rows, cmp_rows, used_cmp, topk = 2, 132, 132, 129, 128
    dtype = torch.float16
    query = torch.empty((1, rows, 64, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    ori = torch.empty((1, ori_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    cmp = torch.empty((1, cmp_rows, 1, 512), dtype=dtype).uniform_(-0.2, 0.2, generator=generator)
    dy = torch.empty_like(query).uniform_(-0.2, 0.2, generator=generator)
    indices = torch.arange(topk, dtype=torch.int32).view(1, 1, 1, topk).repeat(1, rows, 1, 1)
    scale = 512**-0.5

    leaves = [t.float().requires_grad_() for t in (query, ori, cmp)]
    q_f, ori_f, cmp_f = leaves
    outs, lses, norms = [], [], []
    for r in range(rows):
        diag = ori_rows - rows + r
        w_k = ori_f[0, max(0, diag - 127) : diag + 1, 0]
        c_ids = indices[0, r, 0].long()
        kk = torch.cat((w_k, cmp_f[0, c_ids, 0]), dim=0)
        sc = (q_f[0, r] @ kk.T) * scale
        lse_r = torch.logsumexp(sc, dim=-1)
        p_r = (sc - lse_r[:, None]).exp()
        vw = p_r.detach().to(dtype).float()
        outs.append(p_r @ kk.detach() + vw @ (kk - kk.detach()))
        lses.append(lse_r)
        norms.append(p_r[:, w_k.shape[0] :].mean(0).detach())
    out_ref = torch.stack(outs, dim=0)
    (out_ref * dy[0].float()).sum().backward()

    actual = smlag_mod._smlag_single_sequence(
        query,
        dy,
        out_ref.detach().to(dtype).unsqueeze(0),
        torch.stack(lses, dim=0).detach().view(1, 1, rows, 64),
        ori,
        cmp,
        indices,
        None,
        None,
        torch.tensor([used_cmp], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        None,
        None,
        scale,
        4,
        None,
        None,
        None,
    )
    empty_f = torch.empty(0, dtype=torch.float32)
    empty_q = torch.empty(0, dtype=dtype)
    expected = (
        q_f.grad.to(dtype),
        ori_f.grad.to(dtype),
        cmp_f.grad.to(dtype),
        empty_f,
        empty_f,
        torch.stack(norms, dim=0).view(1, rows, 1, topk),
        empty_q,
        empty_q,
        empty_q,
    )
    _assert_gradients(actual, expected)
