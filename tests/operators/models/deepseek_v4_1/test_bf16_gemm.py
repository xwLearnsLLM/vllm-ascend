"""Exercise the fixed-N/K DSV4.1 BF16 GEMM."""

import pytest

from flashinfer.operators.models.deepseek_v4_1.bf16_gemm.cases import CASE_PARAMETERS, sample, verify_mutation

KERNEL_ID = "ascendc/deepseek_v4_1/bf16_gemm/runtime_tiled/Ascend950"


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "m,n", (*CASE_PARAMETERS, (256, 129280), (257, 129280), (512, 129280), (640, 129280), (768, 129280))
)
def test_bf16_gemm_aot(npu_runtime, aot_runtime, m, n):
    from flashinfer import deepseek_v4_1
    from flashinfer.aclnn._ops import ensure_registered

    torch, _ = npu_runtime
    args, expected = sample(*npu_runtime, m, n)
    ensure_registered()
    for call, selection in (
        (deepseek_v4_1.bf16_gemm, {}),
        (
            torch.ops.flashinfer.deepseek_v4_1_bf16_gemm,
            {"epilogue": "identity", "backend": "ascendc", "kernel_id": KERNEL_ID},
        ),
    ):
        args[2].fill_(float("nan"))
        assert call(*args, **selection) is None
        verify_mutation(torch, args, expected)


def test_bf16_gemm_rejects_unsupported_shape():
    torch = pytest.importorskip("torch")

    from flashinfer.operators.models.deepseek_v4_1.bf16_gemm.operator import _validate

    a = torch.empty((1, 64), device="meta", dtype=torch.bfloat16)
    b = torch.empty((128, 64), device="meta", dtype=torch.bfloat16)
    d = torch.empty((1, 128), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supports only"):
        _validate(a, b, d)
    a = torch.empty((1, 5120), device="meta", dtype=torch.bfloat16)
    b = torch.empty((1024, 5120), device="meta", dtype=torch.bfloat16)
    d = torch.empty((1, 1024), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires torch.float32"):
        _validate(a, b, d)


def test_bf16_gemm_epilogue():
    torch = pytest.importorskip("torch")

    from flashinfer import deepseek_v4_1
    from flashinfer.aclnn._ops import ensure_registered

    a = torch.empty((1, 5120), device="meta", dtype=torch.bfloat16)
    b = torch.empty((1024, 5120), device="meta", dtype=torch.bfloat16)
    d = torch.empty((1, 1024), device="meta", dtype=torch.float32)

    ensure_registered()
    for call in (deepseek_v4_1.bf16_gemm, torch.ops.flashinfer.deepseek_v4_1_bf16_gemm):
        for epilogue in (None, "identity", "Identity"):
            assert call(a, b, d, epilogue=epilogue) is None
        with pytest.raises(ValueError, match="only supports the Identity epilogue"):
            call(a, b, d, epilogue="alpha")
