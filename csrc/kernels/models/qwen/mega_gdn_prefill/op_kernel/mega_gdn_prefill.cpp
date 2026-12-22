// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#if __CCE_AICORE__ != 220
#error "MegaGdnPrefill requires arch22 (A2/A3)"
#else
#include "lib/matmul_intf.h"
#include "arch22/block.h"

extern "C" __global__ __aicore__ void mega_gdn_prefill(GM_ADDR x, GM_ADDR qkvz, GM_ADDR qs, GM_ADDR ba, GM_ADDR bs,
                                                       GM_ADDR conv, GM_ADDR aLog, GM_ADDR dt, GM_ADDR gamma, GM_ADDR o,
                                                       GM_ADDR os, GM_ADDR convCache, GM_ADDR ssmCache, GM_ADDR indices,
                                                       GM_ADDR initial, GM_ADDR starts, GM_ADDR attentionOut,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(mega_gdn::BlockTiling);
    GET_TILING_DATA_WITH_STRUCT(mega_gdn::BlockTiling, t, tiling);
    mega_gdn::BlockArgs args{x, qkvz, qs,        ba,       bs,      conv,    aLog,   dt,          gamma,
                             o, os,   convCache, ssmCache, indices, initial, starts, attentionOut};
    auto ws = AscendC::GetUserWorkspace(workspace);
    if (TILING_KEY_IS(10)) {
        mega_gdn::bf_model::Run<false>(args, ws, t);
    } else if (TILING_KEY_IS(11)) {
        mega_gdn::bf_model::Run<true>(args, ws, t);
    } else if (TILING_KEY_IS(20)) {
        mega_gdn::spatial_batch::Run<true, false>(args, ws, t);
    } else if (TILING_KEY_IS(21)) {
        mega_gdn::spatial_batch::Run<true, true>(args, ws, t);
    } else if (TILING_KEY_IS(30)) {
        mega_gdn::spatial_batch::Run<false, false>(args, ws, t);
    } else if (TILING_KEY_IS(31)) {
        mega_gdn::spatial_batch::Run<false, true>(args, ws, t);
    } else if (TILING_KEY_IS(1)) {
        mega_gdn::request_batch::RunBatched(args, ws, t);
    } else if (TILING_KEY_IS(0)) {
        mega_gdn::RunGeneric(args, ws, t);
    }
    // Release the cross-core synchronization register after the last MIX barrier.
    AscendC::PipeBarrier<PIPE_ALL>();
    set_ffts_base_addr(0);
}
#endif
