#ifndef FI_FP8_ENTRY
#include "kernel_operator.h"
#endif
#include <gemm/tiled_fp8_gemm.hpp>

#ifdef FI_FP8_ENTRY
extern "C" __global__ __mix__(1, FI_FP8_VECTORS) void FI_FP8_ENTRY(flashinfer::deepseek::Fp8TilingData data)
{
    flashinfer::deepseek::tiled::run_model<FI_FP8_N, FI_FP8_K, FI_FP8_DIRECT, FI_FP8_OUT, FI_FP8_OPERAND>(data);
}
#else
extern "C" __global__ __aicore__ void fi_deepseek_fp8_gemm(GM_ADDR a, GM_ADDR b, GM_ADDR sfa, GM_ADDR sfb, GM_ADDR d,
                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(flashinfer::deepseek::Fp8TilingData);
    GET_TILING_DATA(data, tiling);
    data.a = reinterpret_cast<uintptr_t>(a);
    data.b = reinterpret_cast<uintptr_t>(b);
    data.d = reinterpret_cast<uintptr_t>(d);
    data.sfa = reinterpret_cast<uintptr_t>(sfa);
    data.sfb = reinterpret_cast<uintptr_t>(sfb);
    if (data.stride_a == 2560)
        flashinfer::deepseek::tiled::run_model<1792, 5120, false, bfloat16_t, float4_e2m1x2_t>(data);
    else
        flashinfer::deepseek::tiled::run_model<1792, 5120, false>(data);
}
#endif
