"""Model precision against the original PR's independent CPU golden."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.operators.mixed_quant_group_matmul_activation_quant_down import golden

from flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down import (
    cases,
)

MODEL_CASES = json.loads((Path(__file__).parent / "model_precision_24.json").read_text(encoding="utf-8"))


def _device_bytes(torch, path, shape, dtype=None):
    raw = torch.from_numpy(np.fromfile(path, dtype=np.uint8)).npu()
    return (raw if dtype is None else raw.view(dtype)).reshape(shape)


def _packed_stage(torch, input_dir, stage, routes, channels):
    count = len(routes)
    aux = np.fromfile(input_dir / f"input_{stage}_weight_aux.bin", dtype=np.uint8).reshape(count, -1)
    norm = np.fromfile(input_dir / f"input_{stage}_norm_scale.bin", dtype=np.uint8).reshape(count, -1)
    scale = np.concatenate([aux[i] if bit else norm[i] for i, bit in enumerate(routes)])
    table = np.concatenate([aux[i] for i, bit in enumerate(routes) if not bit]) if 0 in routes else None
    scale_tensor = torch.from_numpy(scale.copy()).reshape(-1, channels).npu()
    table_tensor = torch.from_numpy(table.copy()).npu() if table is not None else None
    return scale_tensor, table_tensor


def _bf16_float(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def _match_rate(actual, expected, rtol, atol):
    observed = _bf16_float(actual).astype(np.float64)
    reference = _bf16_float(expected).astype(np.float64)
    assert np.isfinite(observed).all() and np.isfinite(reference).all()
    return float(np.mean(np.abs(observed - reference) <= atol + rtol * np.abs(reference)) * 100)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("case", MODEL_CASES["cases"], ids=lambda case: case["name"])
def test_model_precision(npu_runtime, aot_runtime, tmp_path, case):
    """Keep all 24 model shapes, routes, seeds and the PR's per-expert criterion."""
    torch, _ = npu_runtime
    groups = case["group_list"]
    variant = case.get("swiglu_variant", 0)
    golden.generate(
        len(groups),
        case["k"],
        case["n"],
        case["d"],
        np.asarray(groups, dtype=np.int64),
        np.asarray(case["gate_up_w4"], dtype=np.int64),
        np.asarray(case["down_w4"], dtype=np.int64),
        case.get("seed", 1234),
        case.get("x_mode", "normal"),
        variant,
        root=tmp_path,
    )
    inputs = tmp_path / "input"
    m, k, n, d, e = sum(groups), case["k"], case["n"], case["d"], len(groups)
    gate_scale, gate_table = _packed_stage(torch, inputs, "gate_up", case["gate_up_w4"], n)
    down_scale, down_table = _packed_stage(torch, inputs, "down", case["down_w4"], d)
    args = (
        _device_bytes(torch, inputs / "input_x.bin", (m, k), torch.float8_e4m3fn),
        _device_bytes(torch, inputs / "input_gate_up_weight.bin", (-1,)),
        gate_scale,
        _device_bytes(torch, inputs / "input_down_weight.bin", (-1,)),
        down_scale,
        _device_bytes(torch, inputs / "input_x_scale.bin", (m, k // 64, 2), torch.float8_e8m0fnu),
        torch.tensor(groups, dtype=torch.int64).npu(),
        _device_bytes(torch, inputs / "input_is_gate_up_weight_w4.bin", ((e + 31) // 32,), torch.uint32),
        _device_bytes(torch, inputs / "input_is_down_weight_w4.bin", ((e + 31) // 32,), torch.uint32),
    )
    options = {
        "activation_type": ("swiglu", "swiglu_clamped", "situ_glu")[variant],
        "gate_up_weight_table": gate_table,
        "down_weight_table": down_table,
    }
    from flashinfer.gemm import mixed_quant_group_matmul_activation_quant_down as call

    actual = call(*args, **options).cpu().view(torch.uint16).numpy()
    expected = np.fromfile(tmp_path / "output/golden_output.bin", dtype="<u2").reshape(m, d)
    precision = MODEL_CASES["precision"]
    threshold = precision["required_match_rate"]
    rates = {"overall": _match_rate(actual, expected, precision["rtol"], precision["atol"])}
    start = 0
    for expert, count in enumerate(groups):
        if count:
            rates[f"expert_{expert}"] = _match_rate(
                actual[start : start + count],
                expected[start : start + count],
                precision["rtol"],
                precision["atol"],
            )
        start += count
    assert all(rate >= threshold for rate in rates.values()), f"{case['name']}: {rates}"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mixed_quant_torch_activation(npu_runtime, aot_runtime):
    from flashinfer.gemm import mixed_quant_group_matmul_activation_quant_down as call

    torch, torch_npu = npu_runtime
    for configuration in cases.CASE_PARAMETERS:
        args, options, expected = cases.sample(torch, torch_npu, **configuration)
        result = call(*args, **options)
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    args, options, _ = cases.sample(torch, torch_npu, route="mixed")
    for key, value in (
        ("activation_type", None),
        ("activation_type", "gelu_tanh"),
        ("group_list_type", 0),
        ("group_list_type", 2),
    ):
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            call(*args, **dict(options, **{key: value}))
    for key in ("gate_up_weight_table", "down_weight_table"):
        with pytest.raises(ValueError, match="table"):
            call(*args, **dict(options, **{key: None}))
    for index, replacement, message in (
        (2, args[2].view(torch.int64), "dtype"),
        (4, args[4][:1], "rows"),
        (2, args[2].T.contiguous().T, "contiguous"),
    ):
        with pytest.raises(ValueError, match=message):
            call(*args[:index], replacement, *args[index + 1 :], **options)
    from flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down.operator import validate_values

    names = (
        "x",
        "gate_up_weight",
        "gate_up_weight_scale",
        "down_weight",
        "down_weight_scale",
        "x_scale",
        "group_list",
        "is_gate_up_weight_w4",
        "is_down_weight_w4",
    )
    device_args = dict(zip(names, args))
    host_args = {name: tensor.cpu() for name, tensor in device_args.items()}
    validate_values(host_args)
    for name, message in (
        ("x_scale", "x_scale"),
        ("gate_up_weight_scale", "W2 scale"),
        ("down_weight_scale", "W4 scale"),
    ):
        bad = host_args[name].clone()
        bad.view(torch.uint8).flatten()[0] = 255
        with pytest.raises(ValueError, match=message):
            validate_values(dict(host_args, **{name: bad}))
        validate_values(dict(device_args, **{name: bad.to(args[0].device)}))
