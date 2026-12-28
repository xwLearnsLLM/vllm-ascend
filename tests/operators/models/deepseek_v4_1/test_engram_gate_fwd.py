"""Numerical acceptance for deepseek_v4_1.engram_gate_fwd: flashinfer.deepseek_v4_1.<op> against the author's CPU golden."""

import sys
import types
from contextlib import nullcontext

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.engram_gate_fwd"
BACKEND = "tilelang"


# This script deliberately does not take ``aot_runtime``. That fixture builds
# the local Ascend C packages and sets FLASHINFER_NPU_JIT_DISABLE=1, which makes
# a backend that compiles at call time unavailable. The backend is also pinned
# on the call, so the script keeps testing TileLang if another implementation of
# the same operator is declared later.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


@pytest.mark.parametrize(
    ("cores", "tokens", "masked", "inplace", "expected_hint"),
    (
        (56, 96, False, False, "NORMAL_LV"),
        (56, 384, True, False, "NORMAL_LV"),
        (56, 96, True, False, "NOTALLOC_KEEP"),
        (56, 97, False, False, "NOTALLOC_KEEP"),
        (64, 96, False, False, "NOTALLOC_KEEP"),
        (72, 96, False, False, "NOTALLOC_KEEP"),
        (56, 96, False, True, "NOTALLOC_KEEP"),
    ),
)
def test_runner_cache_hint_and_alias(monkeypatch, cores, tokens, masked, inplace, expected_hint):
    torch = pytest.importorskip("torch")
    from flashinfer import config
    from flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.runner import TileLangEngramGateRunner

    compiler_calls = []
    launch_calls = []

    def factory(*args):
        compiler_calls.append(args)
        return lambda *launch_args: launch_calls.append(launch_args)

    language = types.SimpleNamespace(dtype=lambda value: value, bfloat16=torch.bfloat16)
    monkeypatch.setitem(sys.modules, "tilelang", types.SimpleNamespace(language=language))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.kernels",
        types.SimpleNamespace(get_engram_gate_fwd_kernel_asc=factory),
    )
    monkeypatch.setattr(config, "jit_disabled", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(
            get_device_properties=lambda device: types.SimpleNamespace(vector_core_num=cores),
            device=lambda device: nullcontext(),
        ),
        raising=False,
    )
    x = torch.empty((tokens, 4, 5120), dtype=torch.bfloat16)
    output = x if inplace else torch.empty_like(x)
    mask = torch.empty(tokens, dtype=torch.bool) if masked else None
    runner = TileLangEngramGateRunner(None)
    for _ in range(2):
        runner(
            x,
            None,
            None,
            None,
            mask,
            output,
            None,
            None,
            None,
            None,
            eps=1e-5,
            clamp_value=1e-4,
            save_for_backward=False,
        )
    assert len(compiler_calls) == 1
    assert compiler_calls[0][-3:] == (inplace, cores, expected_hint)
    assert len(launch_calls) == 2
    assert launch_calls[0][5] is (None if inplace else output)
    with pytest.raises(ValueError, match="in-place output"):
        runner(x, None, None, None, mask, x, None, None, None, None, eps=1e-5, clamp_value=1e-4, save_for_backward=True)


def test_runner_compilation_cache_separates_attributes(monkeypatch):
    torch = pytest.importorskip("torch")
    from flashinfer import config
    from flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.runner import TileLangEngramGateRunner

    compiled = []
    launched = []

    def factory(*args):
        compiled.append(args)
        return lambda *args: launched.append(args)

    language = types.SimpleNamespace(dtype=lambda value: value, bfloat16=torch.bfloat16)
    monkeypatch.setitem(sys.modules, "tilelang", types.SimpleNamespace(language=language))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.kernels",
        types.SimpleNamespace(get_engram_gate_fwd_kernel_asc=factory),
    )
    monkeypatch.setattr(config, "jit_disabled", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(
            get_device_properties=lambda device: types.SimpleNamespace(vector_core_num=56),
            device=lambda device: nullcontext(),
        ),
        raising=False,
    )
    runner = TileLangEngramGateRunner(None)
    x = torch.empty((96, 4, 5120), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    stats = tuple(torch.empty((96, 4)) for _ in range(4))

    def call(*, eps=1e-5, clamp=1e-4, save=False, value=None):
        runner(x, None, None, value, None, out, *stats, eps=eps, clamp_value=clamp, save_for_backward=save)

    call()
    call()
    assert len(compiled) == 1
    assert launched[-1][6:] == (None, None, None, None)
    call(eps=2e-5)
    call(clamp=2e-4)
    call(save=True)
    assert launched[-1][6:] == stats
    call(value=torch.empty(5120, dtype=torch.bfloat16))
    call(value=torch.empty(5120, dtype=torch.float32))
    assert len(compiled) == 6
    assert compiled[0][-1] == "NORMAL_LV"
    assert all(args[-1] == "NOTALLOC_KEEP" for args in compiled[3:])


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(("tokens", "masked"), ((6, False), (96, False), (384, True)))
def test_inplace_matches_out_of_place(npu_runtime, tokens, masked):
    torch, _ = npu_runtime
    from flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.runner import TileLangEngramGateRunner

    torch.manual_seed(91)
    x = torch.randn((tokens, 4, 5120), dtype=torch.bfloat16).npu()
    kv = torch.randn((tokens, 5, 5120), dtype=torch.bfloat16).npu()
    weight = torch.randn((4, 5120), dtype=torch.float32).npu()
    mask = (torch.arange(tokens) % 4 == 0).npu() if masked else None
    inplace = x.clone()
    out = torch.empty_like(x)
    runner = TileLangEngramGateRunner(None)
    for hidden, target in ((x, out), (inplace, inplace)):
        runner(
            hidden,
            kv,
            weight,
            None,
            mask,
            target,
            None,
            None,
            None,
            None,
            eps=1e-5,
            clamp_value=1e-4,
            save_for_backward=False,
        )
    torch.npu.synchronize()
    assert torch.equal(out.view(torch.int16), inplace.view(torch.int16))
