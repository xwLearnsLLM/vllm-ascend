#include "add_rms_norm_moe_config.h"
#include "lib/matmul_intf.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "AddRmsNormMoe requires arch22"
#endif
#include "arch22/add_rms_norm_moe_prefix.h"
#include "arch22/add_rms_norm_moe_expert_finish.h"

extern "C" __global__ __aicore__ void fi_add_rms_norm_moe(GM_ADDR attentionOut, GM_ADDR residualIn, GM_ADDR normGamma,
                                                          GM_ADDR routerWeight, GM_ADDR expertGateUpWeight,
                                                          GM_ADDR expertGateUpScale, GM_ADDR expertGateUpAssist,
                                                          GM_ADDR expertDownWeight, GM_ADDR expertDownScale,
                                                          GM_ADDR expertDownAssist, GM_ADDR sharedGateUpWeight,
                                                          GM_ADDR sharedDownWeight, GM_ADDR sharedGateWeight, GM_ADDR y,
                                                          GM_ADDR residualOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
    if (data.rows == 0) {
        return;
    }
    const add_rms_norm_moe::PrefixWorkspaceOffsets offsets{
        data.normOrShared,    data.qTokens,       data.qTokenScale,       data.routerLogits,     data.sharedGateUp,
        data.sharedActivated, data.sharedGate,    data.probabilities,     data.pOfSlot,          data.slotOfP,
        data.shardCounts,     data.expertOffsets, data.expertTileOffsets, data.routedTokenScale,
    };
    const add_rms_norm_moe::PrefixInputs prefix{
        attentionOut,
        residualIn,
        normGamma,
        routerWeight,
        sharedGateUpWeight,
        sharedDownWeight,
        sharedGateWeight,
        residualOut,
        workspace,
        offsets,
        data.rows,
        data.hiddenSize,
        data.intermediate,
        data.experts,
        data.topK,
        data.epsilon,
        data.roundBeforeRms != 0,
    };
    add_rms_norm_moe::ExpertPipelineInputs expert{
        workspace + data.qTokens,
        workspace + data.qTokenScale,
        workspace + data.slotOfP,
        workspace + data.expertOffsets,
        workspace + data.expertTileOffsets,
        workspace + data.expertSlots,
        workspace + data.hidden,
        workspace + data.hiddenScale,
        expertGateUpWeight,
        expertGateUpScale,
        expertGateUpAssist,
        data.expertSlotBytes,
        data.expertAccumulatorOffset,
        data.expertRawOffset,
        data.rows,
        data.hiddenSize,
        data.intermediate,
        data.experts,
        data.topK,
        workspace + data.control,
        workspace + data.control + 4096,
    };
    const add_rms_norm_moe::ExpertFinishInputs finish{
        expertDownWeight,
        expertDownScale,
        expertDownAssist,
        workspace + data.expertStripe,
        workspace + data.pOfSlot,
        workspace + data.probabilities,
        workspace + data.normOrShared,
        workspace + data.sharedGate,
        y,
    };
    add_rms_norm_moe::ProcessPrefix(prefix);
    if (data.routedTokenScale != 0) {
        expert.routedTokenScale = workspace + data.routedTokenScale;
    }
    if (data.hiddenSize == 2048) {
        add_rms_norm_moe::ProcessInterleavedExperts(expert, finish);
        return;
    }
    add_rms_norm_moe::ProcessExpertGmm1(expert);
    if ASCEND_IS_AIV {
        Catlass::Arch::CrossCoreFlag sharedDownReady{3};
        Catlass::Arch::CrossCoreWaitFlag(sharedDownReady);
    }
    add_rms_norm_moe::ProcessExpertGmm2(expert, finish);
}
