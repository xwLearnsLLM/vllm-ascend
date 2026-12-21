#pragma once

#include "catlass/arch/cross_core_sync.hpp"
#include "add_rms_norm_moe_msd_cube.h"
#include "add_rms_norm_moe_msd_epilogue.h"
#include "add_rms_norm_moe_msd_pack.h"

namespace add_rms_norm_moe {

inline constexpr uint32_t rawSlotsPerCube = 2;

__aicore__ inline uint64_t RawPanelOffset(uint32_t panel, uint64_t slotBytes, uint32_t panelsPerHandoff)
{
    constexpr uint64_t tileBytes = msd_probe::kResultElements * sizeof(int32_t);
    return (panel / panelsPerHandoff) % rawSlotsPerCube * slotBytes + (panel % panelsPerHandoff) * tileBytes;
}

__aicore__ inline uint64_t UpRawPanelOffset(uint32_t panel, uint64_t slotBytes, uint32_t panelsPerHandoff,
                                            uint32_t upRawSlots)
{
    constexpr uint64_t tileBytes = msd_probe::kResultElements * sizeof(int32_t);
    return (panel / panelsPerHandoff) % upRawSlots * slotBytes + (panel % panelsPerHandoff) * tileBytes;
}

struct ExpertPipelineInputs {
    GM_ADDR qToken;
    GM_ADDR qTokenScale;
    GM_ADDR slotOfP;
    GM_ADDR expertOffsets;
    GM_ADDR expertTileOffsets;
    GM_ADDR slots;
    GM_ADDR hiddenA4;
    GM_ADDR hiddenScale;
    GM_ADDR w1;
    GM_ADDR w1Scale;
    GM_ADDR w1Assist;
    uint64_t slotBytes;
    uint64_t accOffset;
    uint64_t rawOffset;
    uint32_t rows;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t experts;
    uint32_t topK;
    GM_ADDR rawUnity = nullptr;
    GM_ADDR retryFlags = nullptr;
    uint32_t hiddenRowBase = 0;
    uint32_t chunkStart = 0;
    uint32_t chunkTasks = 0;
    GM_ADDR routedTokenScale = nullptr;
};

struct ExpertWork {
    uint32_t expert;
    uint32_t firstPosition;
    uint32_t validRows;
};

class ExpertWorkQueue {
public:
    __aicore__ inline void Init(const ExpertPipelineInputs& inputs);
    __aicore__ inline ExpertWork GetWork(uint32_t work);
    __aicore__ inline uint32_t ExpertEnd(uint32_t expert) const
    {
        const uint32_t limit = expertTileOffsets_.GetValue(expert + 1);
        return limit < end ? limit : end;
    }
    uint32_t begin = 0;
    uint32_t end = 0;
    uint32_t owner = 0;

private:
    AscendC::GlobalTensor<int32_t> expertOffsets_;
    AscendC::GlobalTensor<int32_t> expertTileOffsets_;
    uint32_t experts_ = 0;
};

__aicore__ inline void ExpertWorkQueue::Init(const ExpertPipelineInputs& inputs)
{
    constexpr uint32_t vectorsPerCube = 2;
    owner = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        owner /= vectorsPerCube;
    }
    experts_ = inputs.experts;
    expertOffsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.expertOffsets), experts_ + 1);
    expertTileOffsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.expertTileOffsets), experts_ + 1);
    const uint32_t tasks = expertTileOffsets_.GetValue(experts_);
    const uint32_t cubes = AscendC::GetBlockNum();
    const uint32_t rounds = (tasks + cubes - 1) / cubes;
    const uint32_t active = (tasks + rounds - 1) / rounds;
    if (owner < active) {
        {
            begin = static_cast<uint64_t>(tasks) * owner / active;
            end = static_cast<uint64_t>(tasks) * (owner + 1) / active;
        }
    }
    if (inputs.chunkTasks != 0) {
        const uint32_t available = end - begin;
        const uint32_t skipped = inputs.chunkStart < available ? inputs.chunkStart : available;
        begin += skipped;
        const uint32_t remaining = end - begin;
        end = begin + (inputs.chunkTasks < remaining ? inputs.chunkTasks : remaining);
    }
}

__aicore__ inline ExpertWork ExpertWorkQueue::GetWork(uint32_t work)
{
    constexpr uint32_t rowsPerTask = msd_probe::kRows / 2;
    uint32_t lower = 0;
    uint32_t upper = experts_;
    while (upper - lower > 1) {
        const uint32_t mid = lower + (upper - lower) / 2;
        if (static_cast<uint32_t>(expertTileOffsets_.GetValue(mid)) <= work) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    const uint32_t tileBegin = expertTileOffsets_.GetValue(lower);
    const uint32_t positionBegin = expertOffsets_.GetValue(lower);
    const uint32_t positionEnd = expertOffsets_.GetValue(lower + 1);
    const uint32_t position = positionBegin + (work - tileBegin) * rowsPerTask;
    const uint32_t remain = positionEnd - position;
    return {lower, position, remain < rowsPerTask ? remain : rowsPerTask};
}

__aicore__ inline void ProcessExpertGmm1(const ExpertPipelineInputs& inputs)
{
    using namespace Catlass::Arch;
    const uint32_t hidden = inputs.hidden;
    const uint32_t intermediate = inputs.intermediate;
    constexpr uint32_t kGroupSize = 256;
    constexpr uint32_t nTileSize = msd_probe::kColumns;
    constexpr uint32_t slotsPerCube = 2;
    const uint32_t width = intermediate * 2;
    constexpr uint32_t groups = 1;
    constexpr uint32_t maxHandoffPanels = ADD_RMS_NORM_MOE_PANELS_PER_HANDOFF;
    const uint32_t panelsPerHandoff = groups < maxHandoffPanels ? groups : maxHandoffPanels;
    ExpertWorkQueue queue;
    queue.Init(inputs);
    auto slotBase = inputs.slots + static_cast<uint64_t>(queue.owner) * rawSlotsPerCube * inputs.slotBytes;
    // The existing owner partition has room for more activation/assembly
    // slots once the one-panel raw ring is separated from those slots.
    constexpr uint32_t requestedPackSlots = 4;
    constexpr uint64_t tileBytes = msd_probe::kResultElements * sizeof(int32_t);
    const uint64_t compactRawStride = panelsPerHandoff * tileBytes;
    const uint64_t ownerCapacity = rawSlotsPerCube * inputs.slotBytes;
    constexpr uint32_t requestedRawSlots = 8;
    const uint64_t packCapacity = requestedPackSlots * inputs.rawOffset;
    const bool extraSlotsFit = packCapacity + requestedRawSlots * compactRawStride <= ownerCapacity;
    const uint32_t upRawSlots = extraSlotsFit ? requestedRawSlots : rawSlotsPerCube;
    const bool compact = packCapacity + upRawSlots * compactRawStride <= ownerCapacity;
    const uint32_t packSlots = compact ? requestedPackSlots : slotsPerCube;
    const uint64_t packSlotStride = compact ? inputs.rawOffset : inputs.slotBytes;
    const uint64_t rawSlotStride = compact ? compactRawStride : inputs.slotBytes;
    auto rawBase = slotBase + (compact ? packSlots * packSlotStride : inputs.rawOffset);
    CrossCoreFlag packedReady[slotsPerCube]{{4}, {5}};
    CrossCoreFlag rawReady{6};
    CrossCoreFlag rawFree{7};

    if ASCEND_IS_AIC {
        // Keep the CATLASS L1/L0 buffers and event state live across K groups.
        Catlass::Arch::Resource<msd_probe::Arch> resource;
        msd_probe::ResidentAMmad matmul(resource);
        uint32_t currentExpert = inputs.experts;
        bool useWeightCache = false;
        uint32_t panel = 0;
        for (uint32_t task = queue.begin; task < queue.end; ++task) {
            const uint32_t index = (task - queue.begin) & (packSlots - 1);
            auto slot = slotBase + index * packSlotStride;
            const auto work = queue.GetWork(task);
            const uint64_t weightElements = static_cast<uint64_t>(work.expert) * hidden * width;
            auto weight = inputs.w1 + weightElements / 2;
            CrossCoreWaitFlag(packedReady[index % slotsPerCube]);
            const bool warmWeightCache = work.expert == currentExpert && useWeightCache;
            if (warmWeightCache) {
                matmul.BeginPartialActivation(slot, hidden, work.validRows);
            } else {
                matmul.LoadActivation(slot, hidden, work.validRows);
            }
            const uint32_t gateWidth = intermediate;
            constexpr uint32_t cachePanel = ADD_RMS_NORM_MOE_CACHE_PANEL_INDEX;
            const uint32_t cachedColumn = gateWidth == 0
                                              ? cachePanel * msd_probe::kColumns
                                              : cachePanel / 2 * msd_probe::kColumns + cachePanel % 2 * gateWidth;
            if (work.expert != currentExpert) {
                currentExpert = work.expert;
                useWeightCache = hidden / kGroupSize == 8 && cachePanel < width / msd_probe::kColumns &&
                                 cachedColumn < width && task + 1 < queue.ExpertEnd(work.expert);
                if (useWeightCache) {
                    matmul.LoadWeights(weight, hidden, width, cachedColumn, 1);
                }
            }
            matmul.StartWeightPrefetch(weight, hidden, width, 0, width, gateWidth, 0, useWeightCache);
            if (warmWeightCache) {
                matmul.FinishPartialActivation(slot, hidden);
            }
            for (uint32_t columnIndex = 0; columnIndex < width; columnIndex += nTileSize) {
                const uint32_t indexN = columnIndex / nTileSize;
                const uint32_t col = indexN / 2 * nTileSize + (indexN % 2) * intermediate;
                for (uint32_t group = 0; group < groups; ++group, ++panel) {
                    if (panel >= upRawSlots * panelsPerHandoff && panel % panelsPerHandoff == 0) {
                        CrossCoreWaitFlag(rawFree);
                    }
                    auto raw = rawBase + UpRawPanelOffset(panel, rawSlotStride, panelsPerHandoff, upRawSlots);
                    if (useWeightCache && col == cachedColumn) {
                        matmul.MultiplyPerChannel<true>(weight, raw, hidden, width, col);
                    } else {
                        matmul.MultiplyPerChannel<false, true>(weight, raw, hidden, width, col);
                    }
                    if (panel % panelsPerHandoff == panelsPerHandoff - 1) {
                        CrossCoreSetFlag<0x2, PIPE_FIX>(rawReady);
                    }
                }
            }
        }
        const uint32_t handoffs = panel / panelsPerHandoff;
        const uint32_t pending = handoffs < upRawSlots ? handoffs : upRawSlots;
        for (uint32_t slotId = 0; slotId < pending; ++slotId) {
            CrossCoreWaitFlag(rawFree);
        }
    } else {
        const uint32_t lane = AscendC::GetSubBlockIdx();
        AscendC::TPipe pipe;
        uint32_t panel = 0;
        const bool reuseEpilogue = hidden == 2048;
        AddRmsNormMoeMsdEpilogue persistentEpilogue;
        if (reuseEpilogue && queue.begin < queue.end) {
            persistentEpilogue.Init(pipe);
        }
        for (uint32_t batch = queue.begin; batch < queue.end; batch += packSlots) {
            const uint32_t batchEnd = queue.end - batch < packSlots ? queue.end : batch + packSlots;
            AddRmsNormMoeMsdPack pack;
            const MsdPackInputs packInputs{inputs.qToken, inputs.slotOfP, inputs.rows, hidden, inputs.topK};
            if (reuseEpilogue) {
                pack.InitBorrowed(packInputs, persistentEpilogue.PackActivationScratch(),
                                  persistentEpilogue.PackIndexScratch());
            } else {
                pack.Init(packInputs, pipe);
            }
            for (uint32_t task = batch; task < batchEnd; ++task) {
                const auto work = queue.GetWork(task);
                const uint32_t index = task - batch;
                pack.PackLane(slotBase + index * packSlotStride, work.firstPosition, work.validRows, lane);
                AscendC::PipeBarrier<PIPE_ALL>();
                CrossCoreBarrier<0x1, PIPE_MTE3>();
                CrossCoreSetFlag<0x2, PIPE_MTE3>(packedReady[index % slotsPerCube]);
            }
            if (!reuseEpilogue) {
                pipe.Reset();
            }
            AddRmsNormMoeMsdEpilogue localEpilogue;
            auto& epilogue = reuseEpilogue ? persistentEpilogue : localEpilogue;
            if (!reuseEpilogue) {
                epilogue.Init(pipe);
            }
            for (uint32_t task = batch; task < batchEnd; ++task) {
                auto slot = slotBase + (task - batch) * packSlotStride;
                const auto work = queue.GetWork(task);
                if (inputs.routedTokenScale != nullptr) {
                    epilogue.PrepareTokenScales(inputs.routedTokenScale, nullptr, work.firstPosition, work.validRows,
                                                inputs.topK, lane);
                } else {
                    epilogue.PrepareTokenScales(inputs.qTokenScale, inputs.slotOfP, work.firstPosition, work.validRows,
                                                inputs.topK, lane);
                }
                for (uint32_t columnIndex = 0; columnIndex < width; columnIndex += nTileSize) {
                    const uint32_t indexN = columnIndex / nTileSize;
                    const uint32_t col = indexN / 2 * nTileSize + (indexN % 2) * intermediate;
                    uint32_t scaleRows = groups;
                    epilogue.PrepareColumnScales(
                        inputs.w1Scale, static_cast<uint64_t>(work.expert) * scaleRows * width + col, groups, width);
                    for (uint32_t group = 0; group < groups; group += panelsPerHandoff, panel += panelsPerHandoff) {
                        CrossCoreWaitFlag(rawReady);
                        auto raw = rawBase + UpRawPanelOffset(panel, rawSlotStride, panelsPerHandoff, upRawSlots);
                        if (col >= intermediate) {
                            epilogue.AccumulatePipelinedBundle<true>(raw, group, panelsPerHandoff, lane,
                                                                     work.validRows);
                        } else {
                            epilogue.AccumulatePipelinedBundle(raw, group, panelsPerHandoff, lane, work.validRows);
                        }
                        CrossCoreBarrier<0x1, PIPE_MTE3>();
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(rawFree);
                    }
                    epilogue.ProcessActivationPanel(
                        slot + inputs.accOffset,
                        inputs.w1Assist + static_cast<uint64_t>(work.expert) * width * sizeof(float), intermediate, col,
                        work.validRows, lane);
                }
                epilogue.RequantizeGmm1(slot + inputs.accOffset,
                                        inputs.w1Assist + static_cast<uint64_t>(work.expert) * width * sizeof(float),
                                        inputs.qTokenScale, inputs.slotOfP, inputs.hiddenA4, inputs.hiddenScale,
                                        work.firstPosition, work.validRows, intermediate, inputs.topK, lane,
                                        inputs.hiddenRowBase);
            }
            if (reuseEpilogue) {
                // Raw and accumulator UB become the next pack's scratch.
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                pipe.Reset();
            }
        }
    }
}

}  // namespace add_rms_norm_moe
