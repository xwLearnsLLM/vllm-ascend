"""Ascend 950 AOT implementation of DSV4.1 MXFP8 GEMM."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.deepseek_v4_1.fp8_gemm.operator import OPERATOR

from .runner import make_runner

FP8 = "float8_e4m3fn"
PACKED_FP4 = "int8"
BF16 = "bfloat16"
INT16 = "int16"

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    support=Support(soc_models=("Ascend950",), min_aicore=28, dtypes=(FP8, PACKED_FP4, BF16, INT16)),
    build=BuildConfig(
        device="op_kernel/native.cpp",
        host=("op_host/fp8_gemm.cpp",),
        op_type="FiDeepSeekFp8Gemm",
        tiling="FiDeepSeekFp8GemmTiling",
        device_entry="fi_deepseek_fp8_gemm",
        includes=("op_kernel/arch35", "op_host"),
        shared_header_dirs=(
            "csrc/kernels/models/deepseek_v4_1/gemm_common/op_kernel/arch35",
            "csrc/kernels/models/deepseek_v4_1/gemm_common/op_host",
        ),
        cmake="CMakeLists.txt",
        workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("a", "input", FP8, ("M", "StoredK")),
            TensorParameter("b", "input", FP8, ("N", "StoredK")),
            TensorParameter("sfa", "input", INT16, ("M", 80), allow_strided=True),
            TensorParameter("sfb", "input", INT16, ("N", 80), allow_strided=True),
            TensorParameter("d", "output", BF16, ("M", "N")),
        ),
        dimensions=(
            ShapeConstraint("M", 1, 2**31 - 1),
            ShapeConstraint("N", 1792, 1792),
            ShapeConstraint("StoredK", 2560, 5120, multiple_of=2560),
        ),
        dtype_signatures=((FP8, FP8, INT16, INT16, BF16), (PACKED_FP4, PACKED_FP4, INT16, INT16, BF16)),
    ),
    runner_factory=make_runner,
)
