/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if (__CCE_AICORE__ != 220)
#error "FiGlmFlashKda requires arch22 (A2/A3)"
#else
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "flash_kda_tiling_key.h"
#include "arch22/flash_kda.h"

template <uint32_t NATIVE_VARIANT>
__global__ __aicore__ void fi_glm_flash_kda(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog,
                                            GM_ADDR dtBias, GM_ADDR initialState, GM_ADDR cuSeqlens,
                                            GM_ADDR checkpointOffsets, GM_ADDR attnOut, GM_ADDR finalState,
                                            GM_ADDR checkpointOutput, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(NATIVE_VARIANT >= 1 && NATIVE_VARIANT <= 5);
    constexpr bool IsPersistent = (NATIVE_VARIANT == 3 || NATIVE_VARIANT == 5);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(tiling);
    if (packet->state.version != FlashKdaC32Core::StateIOVersion || packet->metadataVersion != (IsPersistent ? 2 : 1)) {
        return;
    }
    const uint32_t activeAic = uint32_t(packet->plan.activeAic);
    const uint32_t realHeads = uint32_t(packet->heads);
    const float lower = *reinterpret_cast<const __gm__ float*>(tiling + 200);
    const uint32_t states = uint32_t(packet->sequences * packet->heads);
    GM_ADDR seed = initialState;
    if (packet->hasInitial) {
        seed = userWorkspace + packet->state.seedOffset;
#if defined(__DAV_C220_VEC__)
        FlashKdaC32StateIO::PrepareSeed(initialState, seed, states, packet->state.valueFirst != 0, activeAic);
#endif
    }
    GM_ADDR stateOutput = packet->exportState && (IsPersistent || packet->state.valueFirst)
                              ? userWorkspace + packet->state.finalOffset
                              : finalState;
    GM_ADDR ckptCanonical = packet->ckptEnabled ? (userWorkspace + packet->ckptOffset) : nullptr;
    GM_ADDR ckptOffsetsPtr = packet->ckptEnabled ? checkpointOffsets : nullptr;

    if constexpr (NATIVE_VARIANT == 1) {
        FlashKdaC32::H4Dense::Run(q, k, v, g, beta, aLog, dtBias, seed, userWorkspace, attnOut, stateOutput, tiling,
                                  tiling + 48, lower, activeAic, ckptOffsetsPtr, ckptCanonical);
    } else if constexpr (NATIVE_VARIANT == 2) {
        FlashKdaC32::H8Dense::Run(q, k, v, g, beta, aLog, dtBias, seed, userWorkspace, attnOut, stateOutput, tiling,
                                  tiling + 48, lower, activeAic, ckptOffsetsPtr, ckptCanonical);
    } else if constexpr (NATIVE_VARIANT == 3) {
        FlashKdaC32::Persistent::Run(q, k, v, g, beta, aLog, dtBias, seed, cuSeqlens, userWorkspace, attnOut,
                                     stateOutput, finalState, tiling, lower, realHeads, activeAic, ckptOffsetsPtr,
                                     ckptCanonical);
    } else if constexpr (NATIVE_VARIANT == 4) {
        FlashKdaC32::H4DenseCp::Run(q, k, v, g, beta, aLog, dtBias, seed, userWorkspace, attnOut, stateOutput, tiling,
                                    tiling + 48, lower, activeAic, ckptOffsetsPtr, ckptCanonical);
    } else if constexpr (NATIVE_VARIANT == 5) {
        FlashKdaC32::H4PersistentCp::Run(q, k, v, g, beta, aLog, dtBias, seed, cuSeqlens, userWorkspace, attnOut,
                                         stateOutput, finalState, tiling, lower, activeAic, ckptOffsetsPtr,
                                         ckptCanonical);
    }

    const bool needTransposeFinal = (!IsPersistent && packet->exportState && packet->state.valueFirst);
    const bool needExportCkpt = (packet->ckptEnabled != 0);
    if (needTransposeFinal || needExportCkpt) {
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if (needTransposeFinal) {
            FlashKdaC32StateIO::TransposeFinal(stateOutput, finalState, states, activeAic);
        }
        if (needExportCkpt) {
            KdaForward::Arch22::Chunk32::PersistentCommon::ExportCanonical(ckptCanonical, checkpointOutput, tiling,
                                                                           realHeads, activeAic, ckptOffsetsPtr);
        }
#endif
    }
}
#endif  // arch22
