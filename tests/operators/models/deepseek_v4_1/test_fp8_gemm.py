"""Exercise the fixed-N/K DSV4.1 MXFP8 GEMM."""

import pytest

from flashinfer.operators.models.deepseek_v4_1.fp8_gemm.cases import CASE_PARAMETERS, sample, verify_mutation

KERNEL_ID = "ascendc/deepseek_v4_1/fp8_gemm/native/Ascend950"


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("m", (*CASE_PARAMETERS, 127, 129, 320, 512))
@pytest.mark.parametrize("packed_fp4", (False, True), ids=("fp8", "fp4"))
def test_fp8_gemm_aot(npu_runtime, aot_runtime, m, packed_fp4):
    from flashinfer import deepseek_v4_1
    from flashinfer.aclnn._ops import ensure_registered

    torch, _ = npu_runtime
    args, expected = sample(*npu_runtime, m, padded_scales=m == 15, packed_fp4=packed_fp4)
    ensure_registered()
    for call, selection in (
        (deepseek_v4_1.fp8_gemm, {}),
        (
            torch.ops.flashinfer.deepseek_v4_1_fp8_gemm,
            {"epilogue": "identity", "backend": "ascendc", "kernel_id": KERNEL_ID},
        ),
    ):
        args[2].fill_(float("nan"))
        assert call(*args, **selection) is None
        verify_mutation(torch, args, expected)


def test_fp8_gemm_rejects_unsupported_shape():
    torch = pytest.importorskip("torch")

    from flashinfer.operators.models.deepseek_v4_1.fp8_gemm.operator import _validate

    a = torch.empty((1, 64), device="meta", dtype=torch.float8_e4m3fn)
    b = torch.empty((128, 64), device="meta", dtype=torch.float8_e4m3fn)
    scale = torch.empty((1, 1), device="meta", dtype=torch.int16)
    d = torch.empty((1, 128), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supports only"):
        _validate((a, scale), (b, scale), d, None)
    with pytest.raises(ValueError, match="requires recipe"):
        _validate((a, scale), (b, scale), d, (1, 1, 128))


def test_fp8_gemm_rejects_mixed_or_unpacked_fp4():
    torch = pytest.importorskip("torch")

    from flashinfer.operators.models.deepseek_v4_1.fp8_gemm.operator import _validate

    m, n = 15, 1792
    d = torch.empty((m, n), device="meta", dtype=torch.bfloat16)
    a_scale = torch.empty_strided((m, 80), (1, m), device="meta", dtype=torch.int16)
    b_scale = torch.empty_strided((n, 80), (1, n), device="meta", dtype=torch.int16)
    a = torch.empty((m, 2560), device="meta", dtype=torch.int8)
    b_fp8 = torch.empty((n, 5120), device="meta", dtype=torch.float8_e4m3fn)
    b_unpacked = torch.empty((n, 5120), device="meta", dtype=torch.int8)
    with pytest.raises(ValueError, match="requires two E4M3FN or two packed E2M1"):
        _validate((a, a_scale), (b_fp8, b_scale), d, None)
    with pytest.raises(ValueError, match="supports only"):
        _validate((a, a_scale), (b_unpacked, b_scale), d, None)


def test_fp8_gemm_epilogue():
    torch = pytest.importorskip("torch")

    from flashinfer import deepseek_v4_1
    from flashinfer.aclnn._ops import ensure_registered

    a = (
        torch.empty((1, 5120), device="meta", dtype=torch.float8_e4m3fn),
        torch.empty_strided((1, 80), (1, 1), device="meta", dtype=torch.int16),
    )
    b = (
        torch.empty((1792, 5120), device="meta", dtype=torch.float8_e4m3fn),
        torch.empty_strided((1792, 80), (1, 1792), device="meta", dtype=torch.int16),
    )
    d = torch.empty((1, 1792), device="meta", dtype=torch.bfloat16)

    ensure_registered()
    for call in (deepseek_v4_1.fp8_gemm, torch.ops.flashinfer.deepseek_v4_1_fp8_gemm):
        for epilogue in (None, "identity", "Identity"):
            assert call(a, b, d, epilogue=epilogue) is None
        with pytest.raises(ValueError, match="only supports the Identity epilogue"):
            call(a, b, d, epilogue="alpha")
