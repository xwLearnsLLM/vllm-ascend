"""Fixed-shape MXFP8 and packed MXFP4 GEMM for DSV4.1."""

from flashinfer.operators.definition import OperatorDefinition

__all__ = ("fp8_gemm",)

OP = "deepseek_v4_1.fp8_gemm"
K = 5120
N = 1792
RECIPE = (1, 1, 32)


def _validate(a, b, d, recipe, *, epilogue=None):
    if epilogue not in (None, "identity", "Identity"):
        raise ValueError("DeepSeek FP8 GEMM only supports the Identity epilogue")

    import torch

    if recipe is not None and tuple(recipe) != RECIPE:
        raise ValueError("DeepSeek FP8 GEMM requires recipe=(1, 1, 32)")
    if len(a) != 2 or len(b) != 2:
        raise ValueError("DeepSeek FP8 GEMM operands must each pair data with its packed scales")
    a, sfa = a
    b, sfb = b
    tensors = (a, b, sfa, sfb, d)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("DeepSeek FP8 GEMM requires rank-2 tensors")
    if any(tensor.device != d.device for tensor in tensors):
        raise ValueError("DeepSeek FP8 GEMM tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in (a, b, d)):
        raise ValueError("DeepSeek FP8 GEMM requires contiguous NT operands and output")
    m = a.size(0)
    if m > (1 << 31) - 1:
        raise ValueError("DeepSeek FP8 GEMM M must fit int32")
    if a.dtype != b.dtype or a.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError("DeepSeek FP8 GEMM requires two E4M3FN or two packed E2M1 inputs")
    width = K // 2 if a.dtype == torch.int8 else K
    if a.size(1) != width or b.shape != (N, width):
        raise ValueError("DeepSeek FP8 GEMM supports only (K, N) = (5120, 1792)")
    if d.shape != (m, N) or d.dtype != torch.bfloat16:
        raise ValueError("DeepSeek FP8 GEMM requires BF16 d with shape [M, 1792]")
    for scale, rows in ((sfa, m), (sfb, N)):
        if scale.dtype != torch.int16 or scale.shape != (rows, K // 64):
            raise ValueError("DeepSeek FP8 GEMM requires packed int16 UE8M0 scales with shape [rows, 80]")
        if rows and (scale.stride(0) != 1 or scale.stride(1) < rows):
            raise ValueError("DeepSeek FP8 GEMM requires column-major UE8M0 scales")
    return tensors


def _execute(a, b, d, *, recipe=None, epilogue=None, backend=None, kernel_id=None):
    import torch
    import torch_npu

    from flashinfer.runtime import build_signature, current_hardware
    from flashinfer.runtime.runner import resolve_operator_runner

    tensors = _validate(a, b, d, recipe, epilogue=epilogue)
    if d.device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError("DeepSeek FP8 GEMM requires NPU tensors")
    if any(torch_npu.get_npu_format(tensor) != 2 for tensor in tensors):
        raise ValueError("DeepSeek FP8 GEMM requires ND tensors")
    if not d.numel():
        return
    with torch.npu.device(d.device):
        _, runner = resolve_operator_runner(
            OP,
            tensors,
            {},
            lambda: build_signature(OP, tensors),
            backend=backend,
            kernel_id=kernel_id,
            hardware=current_hardware(),
        )
        runner(*tensors)


def fp8_gemm(a, b, d, *, recipe=None, epilogue=None, backend=None, kernel_id=None):
    """Write dequantized a @ b.T into BF16 d. Each operand is (data, packed_scale)."""
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.deepseek_v4_1_fp8_gemm(
        a,
        b,
        d,
        recipe=recipe,
        epilogue=epilogue,
        backend=getattr(backend, "value", backend),
        kernel_id=kernel_id,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    def meta(a, b, d, *, recipe=None, epilogue=None, backend=None, kernel_id=None):
        _validate(a, b, d, recipe, epilogue=epilogue)

    schema = (
        "(Tensor[] a, Tensor[] b, Tensor(a!) d, *, int[]? recipe=None, "
        "str? epilogue=None, str? backend=None, str? kernel_id=None) -> ()"
    )
    return (AscendCOp(OPERATOR.torch_name, schema, _execute, meta, ("d",)),)


OPERATOR = OperatorDefinition(
    name="fp8_gemm",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    public_entry="flashinfer.operators.models.deepseek_v4_1.fp8_gemm.operator:fp8_gemm",
    torch_declarations=torch_declarations,
    description="DSV4.1 MXFP8 or packed MXFP4 GEMM with K32 UE8M0 scales.",
)
