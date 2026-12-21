"""Numerical, contract, routing and graph coverage for deepseek_v4_1.mla_epilogue_950."""

import os
from dataclasses import replace

import pytest

from flashinfer.npu import graph_requirements
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    InferenceSpec,
    InputSignature,
    dispatch,
    get_global_registry,
)
from tests.operators.conftest import check_public_case, public_cases


OP = "deepseek_v4_1.mla_epilogue_950"
KERNEL_ID = "catlass_dsl/deepseek_v4_1/mla_epilogue_950/Ascend950"
BACKEND = "catlass_dsl"
DTYPES = (
    "bfloat16",
    "float8_e4m3fn",
    "float8_e4m3fn",
    "float8_e8m0fnu",
    "float8_e8m0fnu",
    "float32",
    "float32",
    "bfloat16",
)
SHAPES = (
    (96, 64, 512),
    (8192, 4096),
    (5120, 8192),
    (8192, 128),
    (5120, 256),
    (96, 64),
    (96, 64),
    (96, 5120),
)
INFERENCE = InferenceSpec(compute_dtype="float32", accumulator_dtype="float32")


def _signature():
    return InputSignature(
        OP,
        DTYPES,
        SHAPES,
        physical_layouts=("ND",) * 8,
        specializations=(("tensor_contract", "supported"),),
        inference=INFERENCE,
    )


def test_model_namespace_exposure():
    import flashinfer

    assert hasattr(flashinfer, "deepseek_v4_1")
    assert hasattr(flashinfer.deepseek_v4_1, "mla_epilogue_950")
    assert not hasattr(flashinfer, "mla_epilogue_950")


def test_mla_epilogue_950_catalog(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL_ID) == (GraphCapability.CAPTURE_SAFE, ())
    assert descriptor.source.locator == "catlass_dsl/models/deepseek_v4_1/mla_epilogue_950/mla_epilogue_950.py"
    assert (
        dispatch(
            _signature(),
            HardwareSignature("Ascend950", 32),
            kernel_id=KERNEL_ID,
        ).kernel_id
        == KERNEL_ID
    )
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(
            _signature(),
            HardwareSignature("Ascend910B", 24),
            kernel_id=KERNEL_ID,
        )
    with pytest.raises(DispatchError):
        dispatch(
            replace(_signature(), physical_layouts=("NZ",) * 8),
            HardwareSignature("Ascend950", 32),
            kernel_id=KERNEL_ID,
        )
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        descriptor.runner(*((None,) * 8))


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def _make_inputs(device, t, ng):
    import torch

    # Zeroed activations keep every MX group exact: the payloads, the E8M0
    # scales and the requantized K-dimension result all stay at zero.
    x = torch.zeros((t, ng * 8, 512), dtype=torch.bfloat16, device=device)
    woa = torch.zeros((ng * 1024, 4096), dtype=torch.float8_e4m3fn, device=device)
    wob = torch.zeros((5120, ng * 1024), dtype=torch.float8_e4m3fn, device=device)
    descale_woa = torch.full(
        (ng * 1024, 128),
        127,
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e8m0fnu)
    descale_wob = torch.full(
        (5120, ng * 32),
        127,
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e8m0fnu)
    rope_sin = torch.zeros((t, 64), dtype=torch.float32, device=device)
    rope_cos = torch.ones((t, 64), dtype=torch.float32, device=device)
    return (x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_t96_attention_epilogue_on_nondefault_stream(monkeypatch):
    import torch

    import flashinfer

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)

    with torch.npu.stream(stream):
        out = flashinfer.deepseek_v4_1.mla_epilogue_950(*_make_inputs(device, 96, 8), backend=BACKEND)
        first = out[0, 0] + 1
    stream.synchronize()

    assert out.shape == (96, 5120)
    assert out.dtype == torch.bfloat16
    assert first.item() == 1
    assert torch.equal(out.cpu(), torch.zeros((96, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_t256_attention_epilogue_uses_full_cube_grid(monkeypatch):
    import torch

    import flashinfer

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)

    out = flashinfer.deepseek_v4_1.mla_epilogue_950(*_make_inputs(device, 256, 8), backend=BACKEND)
    torch.npu.synchronize()

    assert out.shape == (256, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((256, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("t, ng", [(8, 1), (16, 2)])
def test_generic_pipeline_on_device(monkeypatch, t, ng):
    """Shapes outside the single-tile fused path use the four kernel pipeline."""
    import torch

    import flashinfer

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)

    out = flashinfer.deepseek_v4_1.mla_epilogue_950(*_make_inputs(device, t, ng), backend=BACKEND)
    torch.npu.synchronize()

    assert out.shape == (t, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), torch.zeros((t, 5120), dtype=torch.bfloat16))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_matches_eager(monkeypatch):
    import torch

    import flashinfer

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args = list(_make_inputs(device, 96, 8))
    args[1].view(torch.uint8).fill_(0x20)
    args[2].view(torch.uint8).fill_(0x20)
    args = tuple(args)

    # Only a warm-up call populates the artifact cache; no prepare step.
    warm = flashinfer.deepseek_v4_1.mla_epilogue_950(*args, backend=BACKEND)
    torch.npu.synchronize()
    assert warm.shape == (96, 5120)
    graph = torch.npu.NPUGraph()
    capture_stream = torch.npu.Stream(device=device)
    with torch.npu.graph(graph, stream=capture_stream, auto_dispatch_capture=False):
        captured = flashinfer.deepseek_v4_1.mla_epilogue_950(*args, backend=BACKEND)
    # Without a prepare plan the output buffer is allocated inside capture and
    # is only filled when the graph replays.
    graph.replay()
    torch.npu.synchronize()
    assert torch.count_nonzero(captured).item() == 0

    ramp = torch.linspace(-0.5, 0.5, steps=args[0].numel(), dtype=torch.float32).to(torch.bfloat16).reshape_as(args[0])
    args[0].copy_(ramp)
    torch.npu.synchronize()
    expected = flashinfer.deepseek_v4_1.mla_epilogue_950(*args, backend=BACKEND)
    torch.npu.synchronize()
    assert torch.count_nonzero(expected).item() > 0

    captured.zero_()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(captured, expected)
