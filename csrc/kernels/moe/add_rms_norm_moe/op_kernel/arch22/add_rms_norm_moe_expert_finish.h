#pragma once

#include "add_rms_norm_moe_combine.h"
#include "add_rms_norm_moe_expert_pipeline.h"

namespace add_rms_norm_moe {

struct ExpertFinishInputs {
    GM_ADDR w2;
    GM_ADDR w2Scale;
    GM_ADDR w2Assist;
    GM_ADDR stripe;
    GM_ADDR pOfSlot;
    GM_ADDR probabilities;
    GM_ADDR sharedOut;
    GM_ADDR sharedGate;
    GM_ADDR y;
};

template <bool deferCombine = false, bool fixedGeometry = false>
__aicore__ inline void ProcessExpertGmm2(const ExpertPipelineInputs& inputs, const ExpertFinishInputs& finish)
{
    using namespace Catlass::Arch;
    const uint32_t hidden = fixedGeometry ? 2048 : inputs.hidden;
    const uint32_t intermediate = fixedGeometry ? 512 : inputs.intermediate;
    constexpr uint32_t groupSize = 256;
    constexpr uint32_t stripeWidth = 2048;
    constexpr uint32_t groups = 1;
    constexpr uint32_t panelsPerHandoff = ADD_RMS_NORM_MOE_GMM2_MULTI_TASK_HANDOFF;
    static_assert(panelsPerHandoff == 4 || panelsPerHandoff == 8 || panelsPerHandoff == 16);
    static_assert(panelsPerHandoff <= ADD_RMS_NORM_MOE_PANELS_PER_HANDOFF);
    ExpertWorkQueue queue;
    queue.Init(inputs);
    auto slotBase = inputs.slots + static_cast<uint64_t>(queue.owner) * rawSlotsPerCube * inputs.slotBytes;
    CrossCoreFlag stripeFinished{4};
    CrossCoreFlag hiddenReady{5};
    CrossCoreFlag rawReady{6};
    CrossCoreFlag rawFree{7};

    if ASCEND_IS_AIC {
        // Keep the CATLASS L1/L0 buffers and event state live across K groups.
        Catlass::Arch::Resource<msd_probe::Arch> resource;
        msd_probe::ResidentAMmad matmul(resource);
        CrossCoreWaitFlag(hiddenReady);
        for (uint32_t stripeCol = 0; stripeCol < hidden; stripeCol += stripeWidth) {
            uint32_t panel = 0;
            uint32_t cachedExpert = inputs.experts;
            bool reuseDownWeight = false;
            for (uint32_t task = queue.begin; task < queue.end; ++task) {
                const auto work = queue.GetWork(task);
                auto activation =
                    inputs.hiddenA4 + static_cast<uint64_t>(work.firstPosition - inputs.hiddenRowBase) * intermediate;
                const uint64_t weightElements = static_cast<uint64_t>(work.expert) * intermediate * hidden;
                auto weight = finish.w2 + weightElements / 2;
                matmul.LoadActivation(activation, intermediate, work.validRows);
                const bool fillDownWeight = work.expert != cachedExpert;
                if (fillDownWeight) {
                    cachedExpert = work.expert;
                    reuseDownWeight = hidden == 2048 && intermediate == 512 && task + 1 < queue.ExpertEnd(work.expert);
                }
                for (uint32_t column = stripeCol; column < stripeCol + stripeWidth; column += msd_probe::kColumns) {
                    for (uint32_t group = 0; group < groups; ++group, ++panel) {
                        if (panel >= rawSlotsPerCube * panelsPerHandoff && panel % panelsPerHandoff == 0) {
                            CrossCoreWaitFlag(rawFree);
                        }
                        auto raw = slotBase + RawPanelOffset(panel, inputs.slotBytes, panelsPerHandoff);
                        constexpr uint32_t cacheFirstPanel =
                            stripeWidth / msd_probe::kColumns - ADD_RMS_NORM_MOE_DOWN_CACHE_PANELS;
                        const uint32_t downPanel = (column - stripeCol) / msd_probe::kColumns;
                        if (reuseDownWeight && downPanel >= cacheFirstPanel) {
                            const uint32_t residentPanel = downPanel - cacheFirstPanel;
                            if (fillDownWeight) {
                                matmul.MultiplyDownCached<true>(weight, raw, hidden, column, residentPanel);
                            } else {
                                matmul.MultiplyDownCached<false>(weight, raw, hidden, column, residentPanel);
                            }
                        } else {
                            matmul.MultiplyPerChannel(weight, raw, intermediate, hidden, column);
                        }
                        if (panel % panelsPerHandoff == panelsPerHandoff - 1) {
                            CrossCoreSetFlag<0x2, PIPE_FIX>(rawReady);
                        }
                    }
                }
            }
            if (panel % panelsPerHandoff != 0) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(rawReady);
            }
            const uint32_t handoffs = (panel + panelsPerHandoff - 1) / panelsPerHandoff;
            const uint32_t pending = handoffs < rawSlotsPerCube ? handoffs : rawSlotsPerCube;
            for (uint32_t slotId = 0; slotId < pending; ++slotId) {
                CrossCoreWaitFlag(rawFree);
            }
            if constexpr (!deferCombine) {
                CrossCoreWaitFlag(stripeFinished);
            }
        }
    } else {
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t rank = AscendC::GetBlockIdx();
        const uint32_t vectors = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        AscendC::TPipe pipe;
        // Both GMMs use the same expert-tile owner. Only the two local
        // vector lanes must publish their hidden rows before this cube starts.
        Catlass::Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(hiddenReady);

        for (uint32_t stripeCol = 0; stripeCol < hidden; stripeCol += stripeWidth) {
            uint32_t panel = 0;
            AddRmsNormMoeMsdEpilogue epilogue;
            epilogue.Init(pipe);
            for (uint32_t task = queue.begin; task < queue.end; ++task) {
                const auto work = queue.GetWork(task);
                for (uint32_t column = stripeCol; column < stripeCol + stripeWidth; column += msd_probe::kColumns) {
                    uint32_t scaleRows = groups;
                    epilogue.PrepareColumnScales(finish.w2Scale,
                                                 static_cast<uint64_t>(work.expert) * scaleRows * hidden + column,
                                                 groups, hidden);
                    if (panel % panelsPerHandoff == 0) {
                        CrossCoreWaitFlag(rawReady);
                    }
                    auto raw = slotBase + RawPanelOffset(panel, inputs.slotBytes, panelsPerHandoff);
                    const bool finalPanel =
                        task + 1 == queue.end && column + msd_probe::kColumns == stripeCol + stripeWidth;
                    const bool earlyRelease = (panel + groups) % panelsPerHandoff == 0 || finalPanel;
                    const bool releasedByPrefetch =
                        panel % panelsPerHandoff == panelsPerHandoff - 1 && column != stripeCol;
                    epilogue.AccumulatePerChannelPanel(raw, lane, work.validRows,
                                                       earlyRelease && !releasedByPrefetch ? rawFree.id : 0xff);
                    panel += groups;
                    const bool lastTask =
                        task + 1 == queue.end && column + msd_probe::kColumns == stripeCol + stripeWidth;
                    if ((panel % panelsPerHandoff == 0 || lastTask) && !earlyRelease) {
                        CrossCoreBarrier<0x1, PIPE_MTE3>();
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(rawFree);
                    }
                    auto assist =
                        finish.w2Assist + (static_cast<uint64_t>(work.expert) * hidden + column) * sizeof(float);
                    GM_ADDR nextRaw = nullptr;
                    // The next panel has the same routing rows and is already published.
                    if (panel % panelsPerHandoff != 0 && column + msd_probe::kColumns < stripeCol + stripeWidth) {
                        nextRaw = slotBase + RawPanelOffset(panel, inputs.slotBytes, panelsPerHandoff);
                    }
                    epilogue.StoreGmm2(
                        finish.stripe, assist, inputs.hiddenScale, work.firstPosition, work.validRows, lane,
                        stripeWidth, column - stripeCol, inputs.hiddenRowBase, nextRaw,
                        nextRaw != nullptr && panel % panelsPerHandoff == panelsPerHandoff - 1 ? rawFree.id : 0xff);
                }
            }
            epilogue.FinishGmm2Stores();
            if constexpr (deferCombine) {
                pipe.Reset();
                continue;
            }
            CrossCoreBarrier<0x0, PIPE_MTE3>();
            pipe.Reset();
            AddRmsNormMoeCombine merge;
            merge.Init({finish.stripe, finish.pOfSlot, finish.probabilities, finish.sharedOut, finish.sharedGate,
                        finish.y, inputs.rows, hidden, inputs.topK},
                       pipe);
            merge.ProcessStripe(stripeCol, rank, vectors);
            CrossCoreBarrier<0x0, PIPE_MTE3>();
            CrossCoreSetFlag<0x2, PIPE_MTE3>(stripeFinished);
            pipe.Reset();
        }
    }
}

// This path uses one output stripe. Keep each owner's GMM1 and GMM2 tiles
// close together while allowing all owners to combine their outputs once.
__aicore__ inline void ProcessInterleavedExperts(ExpertPipelineInputs inputs, const ExpertFinishInputs& finish)
{
    using namespace Catlass::Arch;
    ExpertWorkQueue queue;
    queue.Init(inputs);
    const uint32_t tasks = queue.end - queue.begin;
    inputs.chunkTasks = ADD_RMS_NORM_MOE_INTERLEAVE_EXPERT_TASKS;
    constexpr uint32_t rowsPerTask = msd_probe::kRows / 2;
    const uint64_t windowRows = static_cast<uint64_t>(inputs.chunkTasks) * rowsPerTask;
    const bool compact = static_cast<uint64_t>(inputs.rows) * inputs.topK > windowRows * AscendC::GetBlockNum();
    if (compact) {
        const uint64_t offset = windowRows * queue.owner;
        inputs.hiddenA4 += offset * inputs.intermediate;
        inputs.hiddenScale += offset * sizeof(float);
    }
    for (uint32_t start = 0; start < tasks; start += inputs.chunkTasks) {
        inputs.chunkStart = start;
        if (compact) {
            inputs.hiddenRowBase = queue.GetWork(queue.begin + start).firstPosition;
        }
        ProcessExpertGmm1(inputs);
        ProcessExpertGmm2<true>(inputs, finish);
    }
    if ASCEND_IS_AIV {
        CrossCoreFlag sharedDownReady{3};
        CrossCoreWaitFlag(sharedDownReady);
        CrossCoreBarrier<0x0, PIPE_MTE3>();
        AscendC::TPipe pipe;
        AddRmsNormMoeCombine merge;
        merge.Init({finish.stripe, finish.pOfSlot, finish.probabilities, finish.sharedOut, finish.sharedGate, finish.y,
                    inputs.rows, inputs.hidden, inputs.topK},
                   pipe);
        const uint32_t rank = AscendC::GetBlockIdx();
        const uint32_t vectors = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        merge.ProcessStripe(0, rank, vectors);
    }
}

}  // namespace add_rms_norm_moe
