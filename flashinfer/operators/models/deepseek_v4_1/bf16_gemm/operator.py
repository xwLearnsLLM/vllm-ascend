"""BF16 GEMM for the DSV4.1 C2 projection and LM head."""

from flashinfer.operators.definition import OperatorDefinition

__all__ = ("bf16_gemm",)

OP = "deepseek_v4_1.bf16_gemm"
K = 5120
INT32_MAX = (1 << 31) - 1


def _validate(a, b, d, *, epilogue=None):
    if epilogue not in (None, "identity", "Identity"):
        raise ValueError("DeepSeek BF16 GEMM only supports the Identity epilogue")

    import torch

    tensors = (a, b, d)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("DeepSeek BF16 GEMM requires rank-2 tensors")
    if any(tensor.device != d.device for tensor in tensors):
        raise ValueError("DeepSeek BF16 GEMM tensors must share one device")
    if any(not tensor.is_contiguous() for tensor in (a, b, d)):
        raise ValueError("DeepSeek BF16 GEMM requires contiguous NT operands and output")
    m = a.size(0)
    if m > (1 << 31) - 1:
        raise ValueError("DeepSeek BF16 GEMM M must fit int32")
    n = b.size(0)
    if a.size(1) != K or b.size(1) != K or n not in (1024, 129280):
        raise ValueError("DeepSeek BF16 GEMM supports only (K, N) = (5120, 1024) or (5120, 129280)")
    if d.shape != (m, n):
        raise ValueError("DeepSeek BF16 GEMM requires d with shape [M, N]")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("DeepSeek BF16 GEMM requires two BF16 inputs")
    output_dtype = torch.float32 if n == 1024 else torch.bfloat16
    if d.dtype != output_dtype:
        raise ValueError(f"DeepSeek BF16 GEMM with N={n} requires {output_dtype} output")


def _execute(a, b, d, *, epilogue=None, backend=None, kernel_id=None):
    import torch
    import torch_npu

    from flashinfer.runtime import build_signature, current_hardware
    from flashinfer.runtime.runner import resolve_operator_runner

    _validate(a, b, d, epilogue=epilogue)
    if d.device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError("DeepSeek BF16 GEMM requires NPU tensors")
    if any(torch_npu.get_npu_format(tensor) != 2 for tensor in (a, b, d)):
        raise ValueError("DeepSeek BF16 GEMM requires ND tensors")
    if not d.numel():
        return

    tensors = (a, b, d)
    with torch.npu.device(d.device):
        _, runner = resolve_operator_runner(
            OP,
            tensors,
            {},
            lambda: build_signature(OP, tensors, specializations={"tensor_contiguity": "111"}),
            backend=backend,
            kernel_id=kernel_id,
            hardware=current_hardware(),
        )
        runner(*tensors)


def bf16_gemm(a, b, d, *, epilogue=None, backend=None, kernel_id=None):
    """Write a @ b.T into d for one of the two DSV4.1 BF16 projections."""
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.deepseek_v4_1_bf16_gemm(
        a, b, d, epilogue=epilogue, backend=getattr(backend, "value", backend), kernel_id=kernel_id
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    def meta(a, b, d, *, epilogue=None, backend=None, kernel_id=None):
        _validate(a, b, d, epilogue=epilogue)

    schema = "(Tensor a, Tensor b, Tensor(a!) d, *, str? epilogue=None, str? backend=None, str? kernel_id=None) -> ()"
    return (AscendCOp(OPERATOR.torch_name, schema, _execute, meta, ("d",)),)


OPERATOR = OperatorDefinition(
    name="bf16_gemm",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    public_entry="flashinfer.operators.models.deepseek_v4_1.bf16_gemm.operator:bf16_gemm",
    torch_declarations=torch_declarations,
    description="DSV4.1 BF16 C2 projection and LM head with in-place output.",
)
