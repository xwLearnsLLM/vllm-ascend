# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Check public CATLASS dispatch and the model output ABI."""

from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.operators.models.glm_v5.sparse_flash_attention.operator import (
    infer,
    validate_values,
)
from flashinfer.operators.runtime import public_function
from tests.operators.conftest import check_public_case, public_cases

OP = "glm_v5.sparse_flash_attention"
BACKEND = "catlass_dsl"
KERNEL_ID = "catlass_dsl/glm_v5/sparse_flash_attention/Ascend950"


def arguments(paged, device):
    # Metadata only, including the large training shape.
    def tensor(shape, dtype=torch.bfloat16):
        value = Mock(shape=torch.Size(shape), dtype=dtype, device=device)
        value.numel.return_value = value.shape.numel()
        return value

    n = 8 if paged else 16384
    q = tensor((1, n, 64, 512))
    k = tensor((2, 128, 1, 512) if paged else (1, n, 1, 512))
    bound = signature(public_function(OP)).bind(
        q,
        k,
        k,
        tensor((1, n, 1, 2048), torch.int32),
        0.125,
        query_rope=tensor((*q.shape[:-1], 64)),
        key_rope=tensor((*k.shape[:-1], 64)),
        block_table=tensor((1, 2), torch.int32) if paged else None,
        actual_seq_lengths_kv=tensor((1,), torch.int32) if paged else None,
        layout_kv="PA_BSND" if paged else "BSND",
        return_softmax_lse=not paged,
    )
    bound.apply_defaults()
    return dict(bound.arguments)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize(
    "model,cores", [("Ascend950DT_9582", 32), ("Ascend950PR", 56), ("Ascend950PR_9579", 56), ("Ascend 950DT", 32)]
)
def test_public_infer_and_dispatch(monkeypatch, paged, model, cores):
    from flashinfer.operators.runtime import _invocation_signature
    from flashinfer.operators.models.glm_v5.sparse_flash_attention.operator import OPERATOR
    from flashinfer.runtime import DispatchError, HardwareSignature, dispatch

    device = SimpleNamespace(type="npu")
    npu = Mock()
    npu.get_device_name.return_value = model
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    args = arguments(paged, device)
    call = infer(args, {})
    assert dict(call.specializations) == {"sfa_model_case": "paged" if paged else "training"}
    assert call.outputs[1].shape == call.outputs[2].shape == ((0,) if paged else (1, 1, 16384, 64))
    tensors = call.inputs + tuple(
        SimpleNamespace(shape=s.shape, dtype=s.dtype, is_contiguous=lambda: True) for s in call.outputs
    )
    spec = _invocation_signature(OPERATOR, tensors, call)
    assert dispatch(spec, HardwareSignature("Ascend950", cores), backend=BACKEND).kernel_id == KERNEL_ID
    assert not infer(args, None).specializations  # fake path never inspects storage or hardware
    changed = dict(
        args,
        value=Mock(shape=args["key"].shape, dtype=args["key"].dtype, device=device),
    )
    assert not infer(changed, {}).specializations
    npu.get_device_name.return_value = "Ascend910B"
    denied = infer(args, {})
    assert not denied.specializations
    with pytest.raises(DispatchError, match="sfa_model_case"):
        dispatch(
            _invocation_signature(OPERATOR, tensors, denied),
            HardwareSignature("Ascend950", cores),
            backend=BACKEND,
        )


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_glm_v5_sfa_public_namespace():
    import flashinfer
    from flashinfer.glm_v5 import sparse_flash_attention

    assert "glm_v5" in flashinfer.__all__
    assert "sparse_flash_attention" in flashinfer.glm_v5.__all__
    assert "sparse_flash_attention" not in flashinfer.__all__
    assert not hasattr(flashinfer.attention, "sparse_flash_attention")
    assert sparse_flash_attention is flashinfer.glm_v5.sparse_flash_attention


def test_glm_v5_and_deepseek_sfa_are_independent():
    import flashinfer
    from flashinfer.operators.catalog import definition

    glm_v5 = flashinfer.glm_v5.sparse_flash_attention
    deepseek = flashinfer.deepseek.sparse_flash_attention
    assert glm_v5 is public_function(OP)
    assert glm_v5 is not deepseek
    assert not hasattr(flashinfer, "sparse_flash_attention")
    for unused in ("pre_tokens", "next_tokens", "actual_seq_lengths_query"):
        assert unused not in signature(glm_v5).parameters
        assert unused in signature(deepseek).parameters

    # Call both Torch registrations in one process, including fake and out variants.
    q = torch.empty((1, 8, 64, 512), dtype=torch.bfloat16, device="meta")
    k = q.new_empty((2, 128, 1, 512))
    ids = q.new_empty((1, 8, 1, 2048), dtype=torch.int32)
    options = dict(
        block_table=ids.new_empty((1, 2)),
        actual_seq_lengths_kv=ids.new_empty((1,)),
        query_rope=q.new_empty((1, 8, 64, 64)),
        key_rope=q.new_empty((2, 128, 1, 64)),
        layout_kv="PA_BSND",
    )
    for name, fn, opts in (
        (OP, glm_v5, options),
        ("deepseek.sparse_flash_attention", deepseek, dict(options, return_softmax_lse=True)),
    ):
        inputs = (q, k, k, ids, 0.125)
        expected = (1, 1, 8, 64) if opts.get("return_softmax_lse") else (0,)
        outputs = fn(*inputs, **opts)
        assert [tuple(x.shape) for x in outputs] == [tuple(q.shape), expected, expected]
        returned = fn(*inputs, **opts, out=outputs)
        assert all(a is b for a, b in zip(returned, outputs))
        tensors, _, _ = definition(name).metadata(*inputs, **opts)
        assert tensors[-1].shape == expected
    assert not hasattr(torch.ops.flashinfer, "sparse_flash_attention")
    assert torch.ops.flashinfer.deepseek_sparse_flash_attention.default is not None
    assert torch.ops.flashinfer.glm_v5_sparse_flash_attention.default is not None


@pytest.mark.parametrize(
    "key, value",
    [
        ("sparse_mode", 0),
        ("sparse_block_size", 2),
        ("attention_mode", 0),
        ("query_rope", None),
        ("key_rope", None),
        ("block_table", None),
        ("actual_seq_lengths_kv", None),
        ("return_softmax_lse", True),
    ],
)
def test_reject_wrong_glm_v5_metadata(key, value):
    args = arguments(True, SimpleNamespace(type="npu"))
    args[key] = value
    with pytest.raises(ValueError, match=key):
        infer(args, None)


def test_paged_capacity_exceeds_int32():
    args = arguments(True, SimpleNamespace(type="npu"))
    args["block_table"].shape = (1, 2**24)
    with pytest.raises(ValueError, match="int32"):
        infer(args, None)


def test_glm_v5_requires_visible_prefix():
    q = torch.zeros((1, 2, 1, 512))
    ids = torch.tensor([[[[1, 0]], [[0, 1]]]], dtype=torch.int32)
    args = dict(
        query=q,
        key=q,
        sparse_indices=ids,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="BSND",
        actual_seq_lengths_kv=None,
        block_table=None,
    )
    with pytest.raises(ValueError, match="visible"):
        validate_values(args)
    ids[0, 0, 0] = torch.tensor([0, 0])
    with pytest.raises(ValueError, match="visible"):
        validate_values(args)
    ids[0, 0, 0, 1] = -1
    validate_values(args)


def test_glm_v5_uses_device_validation(monkeypatch):
    from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import runner

    check = Mock()
    monkeypatch.setattr(runner, "validate_on_device", check)
    args = arguments(True, SimpleNamespace(type="npu"))
    validate_values(args)
    check.assert_called_once_with(args)
    args["sparse_indices"].cpu.assert_not_called()
    args["actual_seq_lengths_kv"].cpu.assert_not_called()
    args["block_table"].cpu.assert_not_called()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_device_validation_matches_host_and_rechecks_mutated_inputs():
    import torch_npu

    # Batch 0 has only one live page. Batch 1 crosses the 1024-column
    # boundary of a SIMT block. Both lengths and pages can change in place.
    ids = torch.full((2, 8, 1, 2048), -1, dtype=torch.int32)
    table = torch.arange(32, dtype=torch.int32).view(2, 16)
    lengths = torch.tensor([1, 2048], dtype=torch.int32)
    table[0, 1] = -1
    ids[1, -1, 0] = torch.arange(2048, dtype=torch.int32)
    args = dict(
        query=torch.empty(2, 8, 64, 512, dtype=torch.bfloat16),
        key=torch.empty(32, 128, 1, 512, dtype=torch.bfloat16),
        sparse_indices=ids,
        block_table=table,
        actual_seq_lengths_kv=lengths,
        layout_query="BSND",
        layout_kv="PA_BSND",
        sparse_block_size=1,
    )
    device = {k: torch_npu.npu_format_cast(v.npu(), 2) if torch.is_tensor(v) else v for k, v in args.items()}
    validate_values(args)
    validate_values(device)
    for name, pos, bad in (
        ("actual_seq_lengths_kv", 0, -1),
        ("actual_seq_lengths_kv", 1, 2049),
        ("block_table", (1, 15), 32),
        ("block_table", (0, 0), -1),
        ("sparse_indices", (1, 7, 0, 2047), 2048),
        ("sparse_indices", (1, 7, 0, 1023), -1),
        ("sparse_indices", (1, 7, 0, 0), -2),
        ("sparse_indices", (0, 0, 0, 0), 0),
        ("sparse_indices", (1, 0, 0, 0), 2047),
        ("sparse_indices", (0, 7, 0, slice(0, 2)), 0),
    ):
        before = args[name][pos].clone()
        args[name][pos] = bad
        device[name].copy_(args[name])
        with pytest.raises(ValueError) as expected:
            validate_values(args)
        with pytest.raises(ValueError) as observed:
            validate_values(device)
        assert str(observed.value) == str(expected.value)
        args[name][pos] = before
        device[name].copy_(args[name])
        validate_values(device)


@pytest.mark.parametrize("paged", [False, True])
def test_runner_writes_framework_buffers(monkeypatch, paged):
    import sys
    from flashinfer.catlass_dsl.models.glm_v5 import sparse_flash_attention as package
    from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import runner

    kernel = Mock()
    monkeypatch.setitem(sys.modules, package.__name__ + ".kernels", kernel)
    monkeypatch.setattr(package, "kernels", kernel, raising=False)
    format_query = Mock(return_value=2)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=format_query))
    monkeypatch.setattr(runner.config, "jit_disabled", lambda: False)
    args = arguments(paged, SimpleNamespace(type="npu"))
    call = infer(args, None)
    out = tuple(torch.empty(1) for _ in call.outputs)
    runner.run(*call.inputs, *out, **call.attributes)
    if paged:
        assert kernel.run_paged_into.call_args.args[-1] is out[0]
    else:
        assert kernel.run_bsnd_into.call_args.args[-3:] == out
    format_query.return_value = 29
    with pytest.raises(ValueError, match="ND"):
        runner.run(*call.inputs, *out, **call.attributes)
    monkeypatch.setattr(runner.config, "jit_disabled", lambda: True)
    with pytest.raises(RuntimeError, match="JIT"):
        runner.run(*call.inputs, *out, **call.attributes)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("paged", [True, False], ids=["paged", "16k_training"])
def test_public_sfa_on_a5(paged):
    import flashinfer
    import torch_npu

    def nd(t):
        return torch_npu.npu_format_cast(t.npu(), 2)

    n, length = (8, 256) if paged else (16384, 16384)
    count = (torch.arange(n) + length - n + 1).clamp(max=2048)
    cols = torch.arange(2048, dtype=torch.int32).expand(n, -1)
    ids = nd(cols.masked_fill(cols >= count[:, None], -1).reshape(1, n, 1, 2048))
    q = nd(torch.zeros(1, n, 64, 512, dtype=torch.bfloat16))
    k = torch.zeros(1, length, 1, 512, dtype=torch.bfloat16)
    k[:, 1::2, :, 0] = 2
    kwargs = dict(layout_kv="BSND", return_softmax_lse=True)
    if paged:
        k = k.view(2, 128, 1, 512).flip((0,))
        kwargs.update(
            layout_kv="PA_BSND",
            return_softmax_lse=False,
            block_table=nd(torch.tensor([[1, 0]], dtype=torch.int32)),
            actual_seq_lengths_kv=nd(torch.tensor([length], dtype=torch.int32)),
        )
    k = nd(k)
    qr = nd(torch.zeros((*q.shape[:-1], 64), dtype=torch.bfloat16))
    kr = nd(torch.zeros((*k.shape[:-1], 64), dtype=torch.bfloat16))
    stats_shape = (0,) if paged else (1, 1, n, 64)
    provided = (nd(torch.empty_like(q)), *(nd(torch.empty(stats_shape)) for _ in range(2)))
    result = flashinfer.glm_v5.sparse_flash_attention(
        q,
        k,
        k,
        ids,
        0.125,
        query_rope=qr,
        key_rope=kr,
        backend=BACKEND,
        out=provided,
        **kwargs,
    )
    assert all(a is b for a, b in zip(result, provided))
    rows = [0, 1, n // 2, n - 1]
    expected = torch.zeros(len(rows), 64, 512)
    expected[:, :, 0] = (2 * (count[rows] // 2) / count[rows])[:, None]
    torch.testing.assert_close(result[0][0, rows].float().cpu(), expected, atol=0.008, rtol=0.008)
    if paged:
        assert result[1].shape == result[2].shape == (0,)
    else:
        torch.testing.assert_close(result[1].cpu(), torch.zeros(stats_shape), atol=0, rtol=0)
        torch.testing.assert_close(result[2][0, 0].cpu(), count[:, None].float().expand(n, 64))

    # The same input storage must be checked again before writing to out.
    ids[0, 0, 0, 0] = length - n + 1
    provided[0].fill_(7)
    with pytest.raises(ValueError, match="visible"):
        flashinfer.glm_v5.sparse_flash_attention(
            q, k, k, ids, 0.125, query_rope=qr, key_rope=kr, backend=BACKEND, out=provided, **kwargs
        )
    assert (provided[0] == 7).all().item()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_paged_sfa_refreshes_physical_rows():
    import flashinfer
    import torch_npu

    def nd(t):
        return torch_npu.npu_format_cast(t.npu(), 2)

    # More than eight pages selects the physical mapping prepass. Reuse the same
    # buffers, changing the page map and the sparse indices between calls.
    q = nd(torch.zeros(1, 1, 64, 512, dtype=torch.bfloat16))
    qr = nd(torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16))
    pool = torch.zeros(9, 128, 1, 512, dtype=torch.bfloat16)
    pool[1, 0].fill_(1)
    pool[1, 1].fill_(2)
    k = nd(pool)
    kr = nd(torch.zeros(9, 128, 1, 64, dtype=torch.bfloat16))
    table = nd(torch.arange(9, dtype=torch.int32).view(1, 9))
    used = nd(torch.tensor([1152], dtype=torch.int32))
    ids = nd(torch.full((1, 1, 1, 2048), -1, dtype=torch.int32))
    for page, offset, expected in ((0, 0, 0), (1, 0, 1), (1, 1, 2)):
        table[0, 0], table[0, 1] = page, 1 - page
        ids[0, 0, 0, 0] = offset
        result, _, _ = flashinfer.glm_v5.sparse_flash_attention(
            q,
            k,
            k,
            ids,
            0.125,
            query_rope=qr,
            key_rope=kr,
            block_table=table,
            actual_seq_lengths_kv=used,
            layout_kv="PA_BSND",
            backend=BACKEND,
        )
        actual = result.cpu()
        torch.testing.assert_close(actual, torch.full_like(actual, expected), atol=0, rtol=0)
