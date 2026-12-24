// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "lih_tiling.h"
#if (__CCE_AICORE__ == 220) || defined(VLLM_HISPARSE_QLIH_ARCH22)
#include "lih_arch22.h"
#else
#include "lih_kernel.h"
#endif

extern "C" __global__ __aicore__ void hisparse_quant_lightning_indexer_hit(
    GM_ADDR weights, GM_ADDR qScale, GM_ADDR query, GM_ADDR kScale, GM_ADDR key, GM_ADDR table,
    GM_ADDR ends, GM_ADDR lengths, GM_ADDR valid, GM_ADDR slots, GM_ADDR empty, GM_ADDR meta,
    GM_ADDR scores, GM_ADDR topSrc, GM_ADDR topDst, GM_ADDR topCounts,
    GM_ADDR copySrc, GM_ADDR copyDst, GM_ADDR copyCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(LihTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
#if (__CCE_AICORE__ == 220) || defined(VLLM_HISPARSE_QLIH_ARCH22)
    demand22::Run(pipe, data, weights, qScale, query, kScale, key, table, ends, lengths, valid, slots, empty,
                  meta, scores, topSrc, topDst, topCounts, copySrc, copyDst, copyCounts, GetUserWorkspace(workspace));
#else
    qlih::demand::Kernel kernel;
    kernel.t = data;
    kernel.x = {(__gm__ int *)ends, (__gm__ int *)lengths, (__gm__ int *)meta, (__gm__ int *)empty,
        (__gm__ int16_t *)slots, (__gm__ int *)topSrc, (__gm__ int *)topDst, (__gm__ int *)topCounts,
        (__gm__ int *)copySrc, (__gm__ int *)copyDst, (__gm__ int *)copyCounts};
    kernel.Run(&pipe, *(__gm__ int *)valid, weights, qScale, query, kScale, key, table, scores,
               GetUserWorkspace(workspace));
#endif
}
