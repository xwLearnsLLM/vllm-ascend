"""Ascend 950 AOT implementation of DSV4.1 BF16 GEMM."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.deepseek_v4_1.bf16_gemm.operator import OPERATOR

from .runner import make_runner

BF16 = "bfloat16"
FP32 = "float32"

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id="ascendc/deepseek_v4_1/bf16_gemm/runtime_tiled/Ascend950",
    support=Support(soc_models=("Ascend950",), min_aicore=28, dtypes=(BF16, FP32)),
    build=BuildConfig(
        device="op_kernel/native.cpp",
        host=("op_host/bf16_gemm.cpp",),
        op_type="FiDeepSeekBf16Gemm",
        tiling="FiDeepSeekBf16GemmTiling",
        device_entry="fi_deepseek_bf16_gemm",
        includes=("op_kernel/arch35", "op_host", "op_jit"),
        shared_header_dirs=(
            "csrc/kernels/models/deepseek_v4_1/gemm_common/op_kernel/arch35",
            "csrc/kernels/models/deepseek_v4_1/gemm_common/op_host",
        ),
        cmake="CMakeLists.txt",
        workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("a", "input", BF16, ("M", "K")),
            TensorParameter("b", "input", BF16, ("N", "K")),
            TensorParameter("out", "output", BF16, ("M", "N")),
        ),
        dimensions=(
            ShapeConstraint("M", 1, 2**31 - 1),
            ShapeConstraint("N", 1024, 129280),
            ShapeConstraint("K", 5120, 5120),
        ),
        dtype_signatures=((BF16, BF16, BF16), (BF16, BF16, FP32)),
        attributes=(AttributeParameter("fp32_output", "bool", False),),
    ),
    runner_factory=make_runner,
)
