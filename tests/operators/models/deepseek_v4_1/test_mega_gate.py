"""Numerical acceptance for deepseek_v4_1.mega_gate: the public call against the author's CPU golden."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.mega_gate"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


@pytest.fixture
def gate_runtime(npu_runtime, aot_runtime):
    return npu_runtime


@pytest.mark.requires_soc("Ascend950")
def test_logical_stride_and_out(gate_runtime):
    import flashinfer
    from flashinfer.operators.models.deepseek_v4_1.mega_gate.cases import sample

    torch, torch_npu = gate_runtime
    args, kwargs, expected = sample(torch, torch_npu, m=19, t=4, shared=2, mode="mixed")
    buffer = torch.full((19, 8), -9, dtype=torch.int64, device=args[0].device)
    logical = buffer[:, :4]
    logical.copy_(kwargs["unmapped_topk_idx"])
    kwargs["unmapped_topk_idx"] = logical
    out = tuple(torch.empty_like(v, device=args[0].device) for v in expected)
    result = flashinfer.deepseek_v4_1.mega_gate(*args, **kwargs, out=out)
    for actual, target, allocated in zip(result, expected, out):
        assert actual is allocated
        torch.testing.assert_close(actual.cpu(), target, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(logical.cpu(), expected[0][:, :4] // 2)
    assert (buffer[:, 4:] == -9).all().item()


def test_mega_gate_targets():
    from flashinfer.runtime import get_global_registry

    targets = {d.target_soc for d in get_global_registry().descriptors() if d.op == OP}
    assert targets == {"Ascend950"}


@pytest.mark.parametrize("soc", ["Ascend910B", "Ascend910C"])
@pytest.mark.parametrize("m", [0, 1])
def test_unsupported_soc(monkeypatch, soc, m):
    from types import SimpleNamespace

    import flashinfer.runtime
    from flashinfer.operators.models.deepseek_v4_1.mega_gate.operator import _handler

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(flashinfer.runtime, "current_hardware", lambda: SimpleNamespace(soc_model=soc))
    x = torch.empty(m, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=f"Mega Gate requires Ascend950, got {soc}"):
        _handler(False, False)(None, x, x.new_empty(4, 128), 2, False, 0, 1.0, 0)


def test_model_namespace():
    import flashinfer
    from flashinfer.deepseek_v4_1 import mega_gate

    assert mega_gate is flashinfer.deepseek_v4_1.mega_gate
    assert "mega_gate" in flashinfer.deepseek_v4_1.__all__
    assert not hasattr(getattr(flashinfer, "deepseek", None), "mega_gate")
    assert not hasattr(flashinfer, "mega_gate")
    assert not hasattr(flashinfer.fused_moe, "mega_gate")


def test_meta_empty_and_invalid_pairs():
    torch = pytest.importorskip("torch")
    import flashinfer

    x = torch.empty(0, 128, dtype=torch.bfloat16, device="meta")
    weight = x.new_empty((8, 128))
    args = (x, weight, 2, True, 1, 1.0, 0)
    ids, values = flashinfer.deepseek_v4_1.mega_gate(*args)
    assert ids.shape == values.shape == (0, 3)
    with pytest.raises(ValueError, match="pairs"):
        flashinfer.deepseek_v4_1.mega_gate(*args, image_bias=x.new_empty(8, dtype=torch.float32))


@pytest.mark.requires_soc("Ascend950")
def test_random_and_mask_priority(gate_runtime):
    import flashinfer
    from flashinfer.operators.models.deepseek_v4_1.mega_gate.cases import sample

    torch, torch_npu = gate_runtime
    args, kwargs, _ = sample(torch, torch_npu, m=19, t=4, shared=2, mode="mixed")
    kwargs["force_random"] = torch.ones_like(kwargs["mask"])
    ids, weights = flashinfer.deepseek_v4_1.mega_gate(*args, **kwargs)
    ids, weights = ids.cpu(), weights.cpu()
    active = kwargs["mask"].cpu()
    assert (ids[~active] == -1).all() and (weights[~active] == 0).all()
    assert (kwargs["unmapped_topk_idx"].cpu() == -1).all()
    selected = ids[active].sort().values
    assert (selected >= 0).all() and (selected < 260).all()
    assert (selected[:, 1:] > selected[:, :-1]).all()
    assert (weights[active] >= 0).all() and (weights[active] <= 1).all()


@pytest.mark.requires_soc("Ascend950")
def test_deterministic_batch_invariance(gate_runtime):
    import flashinfer

    torch, _ = gate_runtime
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        x = torch.randn((128, 4096), device="npu", dtype=torch.bfloat16)
        weight = torch.randn((384, 4096), device="npu", dtype=torch.bfloat16) / 64
        for topk in (6, 12, 24):
            args = (weight, topk, False, 0, 1.5, 0)
            ids, weights = flashinfer.deepseek_v4_1.mega_gate(x, *args)
            small_ids, small_weights = flashinfer.deepseek_v4_1.mega_gate(x[1:4], *args)
            assert torch.equal(small_ids, ids[1:4])
            assert torch.equal(small_weights.view(torch.int32), weights[1:4].view(torch.int32))
    finally:
        torch.set_deterministic_debug_mode(previous)
