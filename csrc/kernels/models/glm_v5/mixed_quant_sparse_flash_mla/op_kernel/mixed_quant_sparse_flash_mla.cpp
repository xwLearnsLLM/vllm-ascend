/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "FiMixedQuantSparseFlashMla Ascend C requires arch22 (Ascend910B / Ascend910C)"
#endif

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "arch22/mixed_quant_sparse_flash_mla_qm2_kernel.h"

extern "C" __global__ __aicore__ void fi_mixed_quant_sparse_flash_mla(GM_ADDR query, GM_ADDR ori_kv, GM_ADDR cmp_kv,
                                                                      GM_ADDR ori_block_table, GM_ADDR cmp_block_table,
                                                                      GM_ADDR cmp_sparse_indices, GM_ADDR ori_lengths,
                                                                      GM_ADDR cmp_lengths, GM_ADDR cu_seqlens_q,
                                                                      GM_ADDR attention_out, GM_ADDR softmax_lse,
                                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    REGISTER_TILING_DEFAULT(optiling::MixedQuantSparseFlashMlaQm2TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe pipe;
    __gm__ uint8_t* userWs = GetUserWorkspace(workspace);
    GET_TILING_DATA_WITH_STRUCT(optiling::MixedQuantSparseFlashMlaQm2TilingData, cfg, tiling);
    MqsmlaQm2::Kernel runner;
    runner.Init(pipe, cfg, query, ori_kv, cmp_kv, ori_block_table, cmp_block_table, cmp_sparse_indices, cu_seqlens_q,
                nullptr, ori_lengths, cmp_lengths, attention_out, softmax_lse, userWs);
    runner.Process();
}
