"""Torch functional, out, metadata and routing acceptance for fused W13."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "kimi_v3_1.grouped_matmul_situ_quant"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.real_compile
@pytest.mark.parametrize(
    ("e", "m", "transposed", "fmt"),
    [
        (14, 28, False, 2),
        (28, 2689, False, 2),
        (28, 4096, True, 2),
        (28, 28, True, 29),
        (14, 1345, False, 29),
        (14, 1, False, 50),
        (28, 2689, True, 50),
    ],
)
def test_model_call_auto_dispatch(npu_runtime, e, m, transposed, fmt):
    import flashinfer
    from flashinfer.operators.models.kimi_v3_1.grouped_matmul_situ_quant.cases import sample

    torch, torch_npu = npu_runtime
    args, _, expected = sample(torch, torch_npu, m=m, e=e, group_list_type=1)
    if fmt != 2:
        options = {}
        if fmt == 50:
            options = dict(customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2)
        weight = torch_npu.npu_format_cast(args[1].view(torch.uint8), 29, **options)
        assert int(torch_npu.get_npu_format(weight)) == fmt
        args = (args[0], weight, *args[2:])
    if transposed:
        args = (args[0], args[1].transpose(1, 2), args[2].transpose(1, 2), *args[3:])
    op = flashinfer.kimi_v3_1.grouped_matmul_situ_quant
    ends = args[-1].cumsum(0)
    for actual in (
        op(*args, 1),
        op(*args, group_list_type=1),
        op(*args[:-1], ends, 0),
        op(*args[:-1], ends, group_list_type=0),
    ):
        for tensor, reference in zip(actual, expected):
            assert torch.equal(tensor.cpu().view(torch.uint8), reference.view(torch.uint8))


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.real_compile
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_out_stream_and_invalid_routing(npu_runtime, group_list_type, monkeypatch):
    import flashinfer
    from flashinfer.operators.models.kimi_v3_1.grouped_matmul_situ_quant.cases import sample

    torch, torch_npu = npu_runtime
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        args, options, expected = sample(torch, torch_npu, m=14, e=14, group_list_type=group_list_type)
        out = tuple(torch.empty_like(t, device=args[0].device) for t in expected)
        actual = flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, **options, out=out)
        assert all(a is b for a, b in zip(actual, out))
        for tensor, reference in zip(out, expected):
            assert torch.equal(tensor.cpu().view(torch.uint8), reference.view(torch.uint8))
        # Keep the final endpoint or total valid while introducing a negative count.
        monkeypatch.setenv("FLASHINFER_NPU_VALIDATE_VALUES", "1")
        invalid = [2, 1] + [14] * 12 if group_list_type == 0 else [15, -1] + [0] * 12
        bad_args = (*args[:4], torch.tensor(invalid, device=args[0].device, dtype=torch.int64))
        with pytest.raises(ValueError, match="partition"):
            flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*bad_args, **options, backend=BACKEND)
        bad_args = (*args[:4], args[4] + 1)
        with pytest.raises(ValueError, match="partition"):
            flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*bad_args, **options, backend=BACKEND)


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.real_compile
@pytest.mark.parametrize(("e", "m", "limit"), [(14, 225, 31), (28, 1, 8), (14, 2241, 17)])
def test_runtime_cube_count(npu_runtime, monkeypatch, e, m, limit):
    import flashinfer
    from flashinfer.catlass_dsl._launcher import PreparedLaunch
    from flashinfer.operators.models.kimi_v3_1.grouped_matmul_situ_quant.cases import sample

    torch, torch_npu = npu_runtime
    args, options, expected = sample(torch, torch_npu, m=m, e=e, group_list_type=1)
    properties = torch.npu.get_device_properties(args[0].device)
    cores = min(limit, int(properties.cube_core_num))
    launch = PreparedLaunch.__call__
    launches = []

    def record_launch(self, arguments, tensors, *, block_num):
        launches.append(block_num)
        return launch(self, arguments, tensors, block_num=block_num)

    class LimitedDevice:
        cube_core_num = cores

        def __getattr__(self, name):
            return getattr(properties, name)

    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device=None: LimitedDevice())
    monkeypatch.setattr(PreparedLaunch, "__call__", record_launch)
    actual = flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, **options, backend=BACKEND)
    assert launches == [cores]
    for tensor, reference in zip(actual, expected):
        assert torch.equal(tensor.cpu().view(torch.uint8), reference.view(torch.uint8))


def test_torch_meta():
    import torch
    import flashinfer

    assert not hasattr(flashinfer, "grouped_matmul_situ_quant")
    assert not hasattr(flashinfer.gemm, "grouped_matmul_situ_quant")
    e, m = 28, 4096

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    args = (
        tensor((m, 3584), torch.float8_e4m3fn),
        tensor((e, 6144, 1792), torch.float4_e2m1fn_x2),
        tensor((e, 6144, 56, 2), torch.float8_e8m0fnu),
        tensor((m, 56, 2), torch.uint8),
        tensor((e,), torch.int64),
    )
    output, scale = flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, 1, backend=BACKEND)
    assert (output.shape, output.dtype) == ((m, 3072), torch.float8_e4m3fn)
    assert (scale.shape, scale.dtype) == ((m, 48, 2), torch.float8_e8m0fnu)
    for rows in (0, 4097, 4192):
        with pytest.raises(ValueError, match="M=1"):
            flashinfer.kimi_v3_1.grouped_matmul_situ_quant(
                tensor((rows, 3584), args[0].dtype), *args[1:3], tensor((rows, 56, 2), args[3].dtype), args[4], 1
            )
    with pytest.raises(ValueError, match="x requires"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(tensor((m, 3583), args[0].dtype), *args[1:], 1)
    bad_weight = tensor((e, 6143, 1792), args[1].dtype)
    for weight, weight_scale in ((bad_weight, args[2]), (bad_weight.transpose(1, 2), args[2].transpose(1, 2))):
        with pytest.raises(ValueError, match="weight requires"):
            flashinfer.kimi_v3_1.grouped_matmul_situ_quant(args[0], weight, weight_scale, *args[3:], 1)
    with pytest.raises(ValueError, match="x requires"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(tensor(args[0].shape, args[1].dtype), *args[1:], 1)
    with pytest.raises(ValueError, match="weight requires"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(args[0], tensor(args[1].shape, args[0].dtype), *args[2:], 1)
    with pytest.raises(TypeError, match="group_list_type"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args)
    with pytest.raises(TypeError, match="group_list_type"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, out=(output, scale))
    with pytest.raises(ValueError, match="weight_scale"):
        torch.ops.flashinfer.kimi_v3_1_grouped_matmul_situ_quant(*args[:2], args[3], *args[3:], 1)
    for name in ("beta", "linear_beta"):
        with pytest.raises(TypeError, match=name):
            flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, 1, **{name: 1.0})
    with pytest.raises(ValueError, match="group_list_type"):
        flashinfer.kimi_v3_1.grouped_matmul_situ_quant(*args, group_list_type=2)
