#pragma once

#include "catlass/arch/cross_core_sync.hpp"
#include "add_rms_norm_moe_vector.h"
#include "add_rms_norm_moe_cube.h"
#include "add_rms_norm_moe_routing.h"

namespace add_rms_norm_moe {

struct PrefixWorkspaceOffsets {
    uint64_t normalized;
    uint64_t qToken;
    uint64_t qScale;
    uint64_t logits;
    uint64_t sharedGateUp;
    uint64_t sharedActivated;
    uint64_t sharedGate;
    uint64_t probabilities;
    uint64_t pOfSlot;
    uint64_t slotOfP;
    uint64_t shardCounts;
    uint64_t expertOffsets;
    uint64_t expertTileOffsets;
    uint64_t routedTokenScale{};
};

struct PrefixInputs {
    GM_ADDR attention;
    GM_ADDR residual;
    GM_ADDR gamma;
    GM_ADDR routerWeight;
    GM_ADDR sharedGateUpWeight;
    GM_ADDR sharedDownWeight;
    GM_ADDR sharedGateWeight;
    GM_ADDR residualOut;
    GM_ADDR workspace;
    PrefixWorkspaceOffsets offsets;
    uint32_t rows;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t experts;
    uint32_t topK;
    float epsilon;
    bool roundBeforeRms;
};

__aicore__ inline uint32_t ProjectionWaveRows(uint32_t rows)
{
    if (rows == 32768) {
        return 5632;
    }
    constexpr uint32_t waveAlignment = 640;
    constexpr uint32_t minimumWave = waveAlignment;
    constexpr uint32_t maximumFlags = ADD_RMS_NORM_MOE_PROJECTION_WAVE_COUNT;
    static_assert(maximumFlags >= 2 && maximumFlags <= 8);
    const auto alignedRows = (static_cast<uint64_t>(rows) + maximumFlags * waveAlignment - 1) /
                             (maximumFlags * waveAlignment) * waveAlignment;
    return alignedRows < minimumWave ? minimumWave : static_cast<uint32_t>(alignedRows);
}

__aicore__ inline void PrepareRoutedTokenScales(const PrefixInputs& inputs, AscendC::TPipe& pipe, uint32_t shard,
                                                uint32_t shards)
{
    using namespace AscendC;
    constexpr uint32_t batch = 1024;
    TBuf<TPosition::VECCALC> tokenBuffer, indexBuffer, resultBuffer;
    pipe.InitBuffer(tokenBuffer, (inputs.rows + 7) / 8 * 32);
    pipe.InitBuffer(indexBuffer, batch * sizeof(uint32_t));
    pipe.InitBuffer(resultBuffer, batch * sizeof(float));
    auto token = tokenBuffer.Get<float>();
    auto indices = indexBuffer.Get<uint32_t>();
    auto result = resultBuffer.Get<float>();
    GlobalTensor<float> tokenSource, routed;
    GlobalTensor<uint32_t> slot;
    tokenSource.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs.workspace + inputs.offsets.qScale));
    routed.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs.workspace + inputs.offsets.routedTokenScale));
    slot.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inputs.workspace + inputs.offsets.slotOfP));
    const auto tokenBytes = static_cast<uint32_t>(inputs.rows * sizeof(float));
    DataCopyPad(token, tokenSource, DataCopyExtParams{1, tokenBytes, 0, 0, 0},
                DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>((8 - inputs.rows % 8) % 8), 0.0f});
    const uint64_t routes = static_cast<uint64_t>(inputs.rows) * inputs.topK;
    const uint64_t step = static_cast<uint64_t>(shards) * batch;
    for (uint64_t begin = static_cast<uint64_t>(shard) * batch; begin < routes; begin += step) {
        const uint32_t remaining = static_cast<uint32_t>(routes - begin);
        const uint32_t live = remaining < batch ? remaining : batch;
        DataCopy(indices, slot[begin], live);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ShiftRight(indices, indices, static_cast<uint32_t>(3), live);
        PipeBarrier<PIPE_V>();
        ShiftLeft(indices, indices, static_cast<uint32_t>(2), live);
        PipeBarrier<PIPE_V>();
        Gather(result, token, indices, 0, live);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(routed[begin], result, live);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

__aicore__ inline void ActivateProjectionWave(const PrefixInputs& inputs, AscendC::TPipe& pipe, uint32_t shard,
                                              uint32_t shards, uint64_t row, uint32_t count)
{
    const auto& offset = inputs.offsets;
    const auto workspace = inputs.workspace;
    const SharedActivationInputs shared{
        workspace + offset.normalized + 2 * row * inputs.hidden,
        workspace + offset.sharedGateUp + 4 * row * inputs.intermediate,
        inputs.sharedGateWeight,
        workspace + offset.sharedActivated + 2 * row * inputs.intermediate,
        workspace + offset.sharedGate + 2 * row,
        count,
        inputs.hidden,
        inputs.intermediate,
        shards,
    };
    AddRmsNormMoeSharedActivation activation;
    activation.Init(shared, pipe, true);
    activation.ProcessShard(shard);
    AscendC::PipeBarrier<PIPE_ALL>();
    pipe.Reset();
}

__aicore__ inline void ProcessPrefix(const PrefixInputs& inputs)
{
    auto workspace = inputs.workspace;
    const auto& offset = inputs.offsets;
    Catlass::Arch::CrossCoreFlag normReady{0};
    Catlass::Arch::CrossCoreFlag projectionReady{1};
    Catlass::Arch::CrossCoreFlag activatedReady{2};
    Catlass::Arch::CrossCoreFlag routingComplete{0};
    Catlass::Arch::CrossCoreFlag sharedDownReady{3};
    const uint32_t waveRows = ProjectionWaveRows(inputs.rows);
    const bool pipelineShared =
        inputs.rows == 32768 && inputs.hidden == 2048 && inputs.intermediate == 512 && inputs.experts == 256;
    if ASCEND_IS_AIC {
        constexpr uint32_t logitsBytes = sizeof(float);
        for (uint32_t start = 0; start < inputs.rows;) {
            const uint32_t left = inputs.rows - start;
            const uint32_t count = left < waveRows ? left : waveRows;
            Catlass::Arch::CrossCoreWaitFlag(normReady);
            const uint64_t row = start;
            const ProjectionInputs projections{
                workspace + offset.normalized + 2 * row * inputs.hidden,
                inputs.routerWeight,
                inputs.sharedGateUpWeight,
                workspace + offset.logits + logitsBytes * row * inputs.experts,
                workspace + offset.sharedGateUp + 4 * row * inputs.intermediate,
                count,
                inputs.hidden,
                inputs.experts,
                inputs.intermediate,
            };
            ProcessProjections(projections, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
            if (pipelineShared) {
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(projectionReady);
            }
            start += count;
        }
        if (!pipelineShared) {
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(projectionReady);
        }
        Catlass::Arch::CrossCoreWaitFlag(activatedReady);
        const SharedDownInputs down{
            workspace + offset.sharedActivated,
            inputs.sharedDownWeight,
            workspace + offset.normalized,
            inputs.rows,
            inputs.hidden,
            inputs.intermediate,
        };
        ProcessSharedDown(down, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(sharedDownReady);
        Catlass::Arch::CrossCoreWaitFlag(routingComplete);
    } else {
        // On MIX_AIC_1_2, AIV block indices already enumerate both subblocks.
        const uint32_t shard = AscendC::GetBlockIdx();
        const uint32_t shards = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        AscendC::TPipe pipe;
        for (uint32_t start = 0; start < inputs.rows;) {
            const uint32_t left = inputs.rows - start;
            const uint32_t count = left < waveRows ? left : waveRows;
            const uint64_t row = start;
            const uint64_t dataOffset = row * inputs.hidden;
            const NormQuantInputs norm{
                inputs.attention + 2 * dataOffset,
                inputs.residual + 2 * dataOffset,
                inputs.gamma,
                inputs.residualOut + 2 * dataOffset,
                workspace + offset.normalized + 2 * dataOffset,
                workspace + offset.qToken + dataOffset,
                workspace + offset.qScale + 4 * row,
                count,
                inputs.hidden,
                inputs.epsilon,
                inputs.roundBeforeRms,
            };
            AddRmsNormMoeVector vector;
            vector.InitNormQuant(norm, pipe);
            vector.ProcessNormQuant(shard, shards);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(normReady);
            pipe.Reset();
            if (pipelineShared && start != 0) {
                Catlass::Arch::CrossCoreWaitFlag(projectionReady);
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                ActivateProjectionWave(inputs, pipe, shard, shards, row - waveRows, waveRows);
            }
            if (pipelineShared && count == left) {
                Catlass::Arch::CrossCoreWaitFlag(projectionReady);
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                ActivateProjectionWave(inputs, pipe, shard, shards, row, count);
            }
            start += count;
        }

        if (!pipelineShared) {
            Catlass::Arch::CrossCoreWaitFlag(projectionReady);
        }
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        pipe.Reset();
        const RoutingInputs route{
            workspace + offset.logits,
            workspace + offset.probabilities,
            workspace + offset.pOfSlot,
            workspace + offset.slotOfP,
            workspace + offset.shardCounts,
            workspace + offset.expertOffsets,
            workspace + offset.expertTileOffsets,
            inputs.rows,
            inputs.experts,
            inputs.topK,
            shards,
        };
        const SharedActivationInputs shared{
            workspace + offset.normalized,
            workspace + offset.sharedGateUp,
            inputs.sharedGateWeight,
            workspace + offset.sharedActivated,
            workspace + offset.sharedGate,
            inputs.rows,
            inputs.hidden,
            inputs.intermediate,
            shards,
        };
        AddRmsNormMoeRouting routing;
        AddRmsNormMoeSharedActivation activation;
        routing.Init(route, pipe);
        if (!pipelineShared) {
            activation.Init(shared, pipe);
        }
        if (!pipelineShared) {
            activation.ProcessShard(shard);
        }
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(activatedReady);
        routing.BuildShard(shard);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        routing.BuildParallelPrefixes(shard);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        routing.ScatterShard(shard);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        if (inputs.offsets.routedTokenScale != 0) {
            pipe.Reset();
            PrepareRoutedTokenScales(inputs, pipe, shard, shards);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        }
        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(routingComplete);
    }
}

}  // namespace add_rms_norm_moe
