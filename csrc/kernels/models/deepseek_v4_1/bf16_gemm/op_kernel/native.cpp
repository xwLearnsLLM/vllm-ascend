#ifndef FI_BF16_ENTRY
#include "kernel_operator.h"
#endif
#include <gemm/tiled_bf16_gemm.hpp>

#ifdef FI_BF16_ENTRY
extern "C" __global__ __mix__(1, FI_BF16_VECTORS) void FI_BF16_ENTRY(flashinfer::deepseek::Bf16TilingData data)
{
    flashinfer::deepseek::tiled::run_model<FI_BF16_N, FI_BF16_K, FI_BF16_DIRECT, FI_BF16_OUT>(data);
}
#else
extern "C" __global__ __aicore__ void fi_deepseek_bf16_gemm(GM_ADDR a, GM_ADDR b, GM_ADDR d, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(flashinfer::deepseek::Bf16TilingData);
    GET_TILING_DATA(data, tiling);
    data.a = reinterpret_cast<uintptr_t>(a);
    data.b = reinterpret_cast<uintptr_t>(b);
    data.d = reinterpret_cast<uintptr_t>(d);
    if (data.n == 1024)
        flashinfer::deepseek::tiled::run_model<1024, 5120, false, float>(data);
    else if (data.n == 129280)
        flashinfer::deepseek::tiled::run_model<129280, 5120, false, bfloat16_t>(data);
}
#endif
