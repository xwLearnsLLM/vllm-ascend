#pragma once

#include "kernel_operator.h"

namespace add_rms_norm_moe {

// The Cube tile contains 128 physical rows ordered high, low per logical row.
// Each Vector lane owns 64 physical rows and keeps one FP32 N tile live
// between consecutive Kgroups. Its caller owns inter-core ready/free flags.
class AddRmsNormMoeMsdEpilogue {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe);
    __aicore__ inline AscendC::LocalTensor<int8_t> PackActivationScratch()
    {
        static_assert(elementsPerLane * sizeof(int32_t) >= rowsPerLane * 2048);
        return raw_.Get<int8_t>();
    }
    __aicore__ inline AscendC::LocalTensor<int32_t> PackIndexScratch()
    {
        return accum_.Get<int32_t>();
    }

    __aicore__ inline void PrepareColumnScales(GM_ADDR scaleBase, uint64_t panel, uint32_t groups, uint32_t width);
    __aicore__ inline void AccumulatePerChannelPanel(GM_ADDR rawTile, uint32_t lane, uint32_t validRows,
                                                     uint8_t rawFreeId);
    template <bool preserveWork = false>
    __aicore__ inline void AccumulatePipelinedBundle(GM_ADDR rawTile, uint32_t firstGroup, uint32_t groups,
                                                     uint32_t lane, uint32_t validRows);
    template <bool preserveWork>
    __aicore__ inline void AccumulateBatchedRaw(GM_ADDR rawTile, uint32_t firstGroup, uint32_t groups, uint32_t lane,
                                                uint32_t activeRows);
    __aicore__ inline void Accumulate(GM_ADDR rawTile, GM_ADDR colScaleBits, uint32_t lane, bool firstGroup,
                                      uint32_t validRows = 64, uint32_t scaleGroup = 0, bool releaseRaw = true);
    __aicore__ inline void PrepareTokenScales(GM_ADDR qScale, GM_ADDR slotOfP, uint32_t firstPosition,
                                              uint32_t validRows, uint32_t topK, uint32_t lane);
    __aicore__ inline void ProcessActivationPanel(GM_ADDR assembly, GM_ADDR assist, uint32_t intermediate,
                                                  uint32_t column, uint32_t validRows, uint32_t lane);
    __aicore__ inline void StoreGmm1(GM_ADDR assembly, uint32_t width, uint32_t column, uint32_t lane,
                                     uint32_t validRows = 64);
    __aicore__ inline void RequantizeGmm1(GM_ADDR assembly, GM_ADDR assist, GM_ADDR qTokenScale, GM_ADDR slotOfP,
                                          GM_ADDR hiddenA4, GM_ADDR hiddenScale, uint32_t firstPosition,
                                          uint32_t validRows, uint32_t intermediate, uint32_t topK, uint32_t lane,
                                          uint32_t hiddenRowBase = 0);
    __aicore__ inline void FinishGmm2Stores();
    __aicore__ inline void StoreGmm2(GM_ADDR stripeOut, GM_ADDR assist, GM_ADDR hiddenScale, uint32_t firstPosition,
                                     uint32_t validRows, uint32_t lane, uint32_t stripeWidth = 256,
                                     uint32_t stripeOffset = 0, uint32_t hiddenRowBase = 0, GM_ADDR nextRaw = nullptr,
                                     uint8_t prefetchReleaseFlag = 0xff);

private:
    static constexpr uint32_t rowsPerLane = 32;
    static constexpr uint32_t physicalRows = 2 * rowsPerLane;
    static constexpr uint32_t columns = 256;
    static constexpr uint32_t workRows = 32;
    static constexpr uint32_t maxWidth = 2048;
    static constexpr uint32_t maxIntermediate = 1024;
    static constexpr uint32_t elementsPerLane = physicalRows * columns;

    __aicore__ inline void ReleaseRawSlot(uint8_t flag)
    {
        if ASCEND_IS_AIV {
            Catlass::Arch::CrossCoreBarrier<0x1, PIPE_MTE2>();
            Catlass::Arch::CrossCoreFlag released{flag};
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(released);
        }
    }

    template <AscendC::HardEvent event>
    __aicore__ inline void Wait() const
    {
        AscendC::SetFlag<event>(EVENT_ID0);
        AscendC::WaitFlag<event>(EVENT_ID0);
    }

    __aicore__ inline uint32_t LiveRows(uint32_t validRows, uint32_t lane) const
    {
        const uint32_t begin = lane * rowsPerLane;
        const uint32_t available = validRows > begin ? validRows - begin : 0;
        return available < rowsPerLane ? available : rowsPerLane;
    }

    __aicore__ inline void Recombine(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> hi,
                                     AscendC::LocalTensor<float> lo, AscendC::LocalTensor<float> assist, float scale,
                                     uint32_t width) const;

    AscendC::TBuf<AscendC::TPosition::VECCALC> columnScaleTable_;
    uint64_t cachedExpertScaleBase_{UINT64_MAX};
    uint32_t cachedExpertScaleColumn_{0};
    __aicore__ inline AscendC::LocalTensor<float> ColumnScales()
    {
        return columnScaleTable_.Get<float>()[cachedExpertScaleColumn_];
    }
    AscendC::TBuf<AscendC::TPosition::VECCALC> tokenScales_;
    bool perChannelFullPrefetched_{false};
    bool perChannelPrefetched_{false};
    AscendC::TBuf<AscendC::TPosition::VECCALC> hiddenScaleBlocks_;
    uint32_t cachedHiddenFirst_{UINT32_MAX};
    AscendC::TBuf<AscendC::TPosition::VECCALC> expertAssist_;
    GM_ADDR cachedAssistBase_{nullptr};
    uint32_t storeSequence_{0};
    AscendC::TBuf<AscendC::TPosition::VECCALC> raw_, accum_, work_, bits_, colScale_, gatherIndex_;
};

__aicore__ inline void AddRmsNormMoeMsdEpilogue::Init(AscendC::TPipe& pipe)
{
    using namespace AscendC;
    pipe.InitBuffer(raw_, elementsPerLane * sizeof(int32_t));
    pipe.InitBuffer(hiddenScaleBlocks_, rowsPerLane * 32);
    pipe.InitBuffer(expertAssist_, 2048 * sizeof(float));
    pipe.InitBuffer(accum_, elementsPerLane * sizeof(float));
    constexpr uint32_t allocatedWorkRows = workRows;
    pipe.InitBuffer(work_, allocatedWorkRows * columns * sizeof(float));
    pipe.InitBuffer(gatherIndex_, columns * sizeof(uint32_t));
    pipe.InitBuffer(columnScaleTable_, 4096 * sizeof(float));
    pipe.InitBuffer(tokenScales_, rowsPerLane * 32);
    auto index = gatherIndex_.Get<uint32_t>();
    for (uint32_t column = 0; column < columns; ++column) {
        index.SetValue(column, column * sizeof(uint64_t));
    }
    Wait<HardEvent::S_V>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::PrepareColumnScales(GM_ADDR scaleBase, uint64_t panel, uint32_t groups,
                                                                     uint32_t width)
{
    using namespace AscendC;
    GlobalTensor<uint64_t> scaleGm;
    cachedExpertScaleColumn_ = panel % width;
    const uint64_t expertBase = panel - cachedExpertScaleColumn_;
    if (cachedExpertScaleBase_ == expertBase) {
        return;
    }
    cachedExpertScaleBase_ = expertBase;
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(scaleBase) + expertBase);
    auto raw = raw_.Get<uint64_t>();
    if (perChannelPrefetched_) {
        raw = raw[elementsPerLane / 4];
    }
    // At most H=4096. Both the packed row and the unpacked FP32 row fit in
    // their existing buffers, even when the lower raw half is in flight.
    static_assert(elementsPerLane * sizeof(int32_t) / 2 >= 4096 * sizeof(uint64_t));
    DataCopy(raw, scaleGm, width);
    Wait<HardEvent::MTE2_V>();
    auto table = columnScaleTable_.Get<float>();
    auto indices = gatherIndex_.Get<uint32_t>();
    for (uint32_t column = 0; column < width; column += columns) {
        Gather(table[column], raw[column].ReinterpretCast<float>(), indices, 0, columns);
    }
    Wait<HardEvent::V_MTE2>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::Accumulate(GM_ADDR rawTile, GM_ADDR colScaleBits, uint32_t lane,
                                                            bool firstGroup, uint32_t validRows, uint32_t scaleGroup,
                                                            bool releaseRaw)
{
    using namespace AscendC;
    const uint32_t activePhysicalRows = 2 * LiveRows(validRows, lane);
    if (activePhysicalRows == 0) {
        return;
    }
    using Raw = int32_t;
    GlobalTensor<Raw> rawGm;
    rawGm.SetGlobalBuffer(reinterpret_cast<__gm__ Raw*>(rawTile), 2 * validRows * columns);
    auto raw = raw_.Get<Raw>();
    auto accum = accum_.Get<float>();
    auto product = work_.Get<float>();
    auto scale = ColumnScales()[scaleGroup * columns];
    DataCopy(raw, rawGm[lane * elementsPerLane], activePhysicalRows * columns);
    Wait<HardEvent::MTE2_V>();
    constexpr uint32_t vectorFp32Elements = 64;
    constexpr uint8_t rowBlocks = columns * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, rowBlocks, rowBlocks, 0};

    static_assert(std::is_same_v<Raw, int32_t>);
    const uint32_t elements = activePhysicalRows * columns;
    auto scaled = firstGroup ? accum : raw.ReinterpretCast<float>();
    Cast(scaled, raw, RoundMode::CAST_NONE, elements);
    PipeBarrier<PIPE_V>();
    for (uint32_t col = 0; col < columns; col += vectorFp32Elements) {
        Mul(scaled[col], scaled[col], scale[col], vectorFp32Elements, static_cast<uint8_t>(activePhysicalRows),
            broadcast);
    }
    PipeBarrier<PIPE_V>();
    if (!firstGroup) {
        Add(accum, accum, scaled, elements);
        PipeBarrier<PIPE_V>();
    }
    Wait<HardEvent::V_MTE2>();
    // The MTE3 flag may recycle a bundle only after all its MTE2 reads.
    if (releaseRaw) {
        Wait<HardEvent::MTE2_MTE3>();
    }
}

template <bool preserveWork>
__aicore__ inline void AddRmsNormMoeMsdEpilogue::AccumulateBatchedRaw(GM_ADDR rawTile, uint32_t firstGroup,
                                                                      uint32_t groups, uint32_t lane,
                                                                      uint32_t activeRows)
{
    using namespace AscendC;
    constexpr uint32_t groupsPerLoad = ADD_RMS_NORM_MOE_BATCH_RAW_GROUPS;
    constexpr uint32_t rowsPerLoad = physicalRows / (2 * groupsPerLoad);
    constexpr uint32_t bufferElements = elementsPerLane / 2;
    constexpr uint32_t bytesPerBlock = 32;
    constexpr uint32_t tileBlocks = 2 * elementsPerLane * sizeof(int32_t) / bytesPerBlock;
    using Raw = int32_t;
    constexpr uint32_t rawRowBlocks = columns * sizeof(Raw) / bytesPerBlock;
    constexpr uint32_t rawPanelElements = 2 * elementsPerLane * sizeof(int32_t) / sizeof(Raw);
    constexpr uint32_t vectorElements = 64;
    constexpr uint8_t rowBlocks = columns * sizeof(float) / bytesPerBlock;
    const BinaryRepeatParams broadcast{1, 1, 1, rowBlocks, rowBlocks, 0};

    GlobalTensor<Raw> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ Raw*>(rawTile));
    auto raw = raw_.Get<Raw>();
    auto accum = accum_.Get<float>();
    auto scales = ColumnScales();
    const uint32_t groupChunks = groups / groupsPerLoad;
    const uint32_t rowChunks = (activeRows + rowsPerLoad - 1) / rowsPerLoad;
    const uint32_t jobs = rowChunks * groupChunks;

    for (uint32_t job = 0; job < jobs + 1; ++job) {
        if (job < jobs) {
            const uint32_t row = job / groupChunks * rowsPerLoad;
            const uint32_t group = job % groupChunks * groupsPerLoad;
            const uint32_t remaining = activeRows - row;
            const uint32_t rows = remaining < rowsPerLoad ? remaining : rowsPerLoad;
            const uint16_t blocks = static_cast<uint16_t>(rows * rawRowBlocks);
            const uint32_t slot = job % 2;
            const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
            const DataCopyParams copy{groupsPerLoad, blocks, static_cast<uint16_t>(tileBlocks - blocks), 0};
            if (job >= 2) {
                WaitFlag<HardEvent::V_MTE2>(event);
            }
            DataCopy(raw[slot * bufferElements], gm[group * rawPanelElements + lane * elementsPerLane + row * columns],
                     copy);
            SetFlag<HardEvent::MTE2_V>(event);
        }
        if (job == 0) {
            continue;
        }

        const uint32_t current = job - 1;
        const uint32_t row = current / groupChunks * rowsPerLoad;
        const uint32_t group = current % groupChunks * groupsPerLoad;
        const uint32_t remaining = activeRows - row;
        const uint8_t rows = static_cast<uint8_t>(remaining < rowsPerLoad ? remaining : rowsPerLoad);
        const uint32_t elements = rows * columns;
        const uint32_t slot = current % 2;
        const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
        const auto recycleEvent = event;
        auto rawSlot = raw[slot * bufferElements];
        auto product = rawSlot.ReinterpretCast<float>();
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(product, rawSlot, RoundMode::CAST_NONE, groupsPerLoad * elements);
        PipeBarrier<PIPE_V>();
        {
            for (uint32_t g = 0; g < groupsPerLoad; ++g) {
                auto scaled = product[g * elements];
                auto scale = scales[(firstGroup + group + g) * columns];
                for (uint32_t col = 0; col < columns; col += vectorElements) {
                    Mul(scaled[col], scaled[col], scale[col], vectorElements, rows, broadcast);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        auto out = accum[row * columns];
        uint32_t firstAdd = 0;
        if (firstGroup + group == 0) {
            Add(out, product, product[elements], elements);
            if constexpr (groupsPerLoad > 2) {
                PipeBarrier<PIPE_V>();
            }
            firstAdd = 2;
        }
        for (uint32_t g = firstAdd; g < groupsPerLoad; ++g) {
            Add(out, out, product[g * elements], elements);
            if (g + 1 != groupsPerLoad) {
                PipeBarrier<PIPE_V>();
            }
        }
        if (current + 2 < jobs) {
            SetFlag<HardEvent::V_MTE2>(recycleEvent);
        }
    }
    Wait<HardEvent::V_MTE2>();
    Wait<HardEvent::MTE2_MTE3>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::AccumulatePerChannelPanel(GM_ADDR rawTile, uint32_t lane,
                                                                           uint32_t validRows, uint8_t rawFreeId)
{
    using namespace AscendC;
    const uint32_t activeRows = 2 * LiveRows(validRows, lane);
    if (activeRows == 0) {
        if (rawFreeId != 0xff) {
            ReleaseRawSlot(rawFreeId);
        }
        return;
    }
    constexpr uint32_t vectorElements = 64;
    constexpr uint8_t rowBlocks = columns * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, rowBlocks, rowBlocks, 0};

    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawTile));
    auto raw = raw_.Get<int32_t>();
    auto accum = accum_.Get<float>();
    const uint32_t elements = activeRows * columns;
    if (perChannelPrefetched_) {
        constexpr uint32_t prefetchedElements = elementsPerLane / 2;
        if (!perChannelFullPrefetched_ && elements > prefetchedElements) {
            DataCopy(raw[prefetchedElements], gm[lane * elementsPerLane + prefetchedElements],
                     elements - prefetchedElements);
            Wait<HardEvent::MTE2_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        perChannelPrefetched_ = false;
        perChannelFullPrefetched_ = false;
    } else {
        DataCopy(raw, gm[lane * elementsPerLane], elements);
        Wait<HardEvent::MTE2_V>();
    }
    if (rawFreeId != 0xff) {
        ReleaseRawSlot(rawFreeId);
    }
    Cast(accum, raw, RoundMode::CAST_NONE, elements);
    PipeBarrier<PIPE_V>();
    const auto scales = ColumnScales();
    for (uint32_t col = 0; col < columns; col += vectorElements) {
        Mul(accum[col], accum[col], scales[col], vectorElements, activeRows, broadcast);
    }
    Wait<HardEvent::V_MTE2>();
}

template <bool preserveWork>
__aicore__ inline void AddRmsNormMoeMsdEpilogue::AccumulatePipelinedBundle(GM_ADDR rawTile, uint32_t firstGroup,
                                                                           uint32_t groups, uint32_t lane,
                                                                           uint32_t validRows)
{
    using namespace AscendC;
    constexpr uint32_t rowsPerTransfer = physicalRows / 2;
    constexpr bool earlyRefill = !preserveWork;
    constexpr uint32_t bufferElements = rowsPerTransfer * columns;
    constexpr uint32_t tileElements = 2 * elementsPerLane;
    constexpr uint32_t vectorElements = 64;
    constexpr uint8_t rowBlocks = columns * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, rowBlocks, rowBlocks, 0};
    const uint32_t activeRows = 2 * LiveRows(validRows, lane);
    constexpr uint32_t minGroups = ADD_RMS_NORM_MOE_BATCH_RAW_MIN_GROUPS;
    static_assert(ADD_RMS_NORM_MOE_BATCH_RAW_GROUPS == 2 || ADD_RMS_NORM_MOE_BATCH_RAW_GROUPS == 4);
    if (activeRows != 0 && groups == 8) {
        if (activeRows == physicalRows) {
            AccumulateBatchedRaw<preserveWork>(rawTile, firstGroup, 8, lane, physicalRows);
        } else {
            AccumulateBatchedRaw<preserveWork>(rawTile, firstGroup, 8, lane, activeRows);
        }
        return;
    }
    if (activeRows != 0 && groups >= minGroups && groups % ADD_RMS_NORM_MOE_BATCH_RAW_GROUPS == 0) {
        AccumulateBatchedRaw<preserveWork>(rawTile, firstGroup, groups, lane, activeRows);
        return;
    }
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawTile));
    auto raw = raw_.Get<int32_t>();
    auto accum = accum_.Get<float>();
    auto scales = ColumnScales();
    auto productBuffer = work_.Get<float>();
    constexpr uint32_t slots = 2;

    for (uint32_t row = 0; row < activeRows; row += rowsPerTransfer) {
        const uint32_t remaining = activeRows - row;
        const uint8_t rows = static_cast<uint8_t>(remaining < rowsPerTransfer ? remaining : rowsPerTransfer);
        const uint32_t elements = rows * columns;
        const uint32_t source = lane * elementsPerLane + row * columns;
        DataCopy(raw, gm[source], elements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (groups > 1) {
            DataCopy(raw[bufferElements], gm[source + tileElements], elements);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        auto out = accum[row * columns];
        for (uint32_t g = 0, slot = 0; g < groups; ++g, slot = (slot + 1 == slots ? 0 : slot + 1)) {
            const auto event = slot == 1 ? EVENT_ID1 : EVENT_ID0;
            auto buffer = raw[slot * bufferElements];
            const bool initial = firstGroup + g == 0;
            auto product = initial ? out : (earlyRefill ? productBuffer : buffer.ReinterpretCast<float>());
            auto scale = scales[(firstGroup + g) * columns];
            WaitFlag<HardEvent::MTE2_V>(event);
            Cast(product, buffer, RoundMode::CAST_NONE, elements);
            if constexpr (earlyRefill) {
                // The converted product is now in a different UB region.
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
                if (g + slots < groups) {
                    DataCopy(buffer, gm[source + (g + slots) * tileElements], elements);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col < columns; col += vectorElements) {
                Mul(product[col], product[col], scale[col], vectorElements, rows, broadcast);
            }
            if (!initial) {
                PipeBarrier<PIPE_V>();
                Add(out, out, product, elements);
            }
            if constexpr (earlyRefill) {
                PipeBarrier<PIPE_V>();
            } else {
                // Refill only the slot consumed by Vector.
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
                if (g + slots < groups) {
                    DataCopy(buffer, gm[source + (g + slots) * tileElements], elements);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
            }
        }
    }
    Wait<HardEvent::V_MTE2>();
    Wait<HardEvent::MTE2_MTE3>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::PrepareTokenScales(GM_ADDR qScale, GM_ADDR slotOfP,
                                                                    uint32_t firstPosition, uint32_t validRows,
                                                                    uint32_t topK, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t used = LiveRows(validRows, lane);
    if (used == 0) {
        return;
    }
    if (slotOfP == nullptr) {
        GlobalTensor<float> routed;
        routed.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qScale));
        auto compact = raw_.Get<float>();
        const uint8_t pad = static_cast<uint8_t>((8 - used % 8) % 8);
        DataCopyPad(compact, routed[firstPosition + lane * rowsPerLane],
                    DataCopyExtParams{1, used * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{true, 0, pad, 0.0f});
        Wait<HardEvent::MTE2_V>();
        Brcb(tokenScales_.Get<float>(), compact, (used + 7) / 8, {1, 8});
        Wait<HardEvent::V_MTE2>();
        return;
    }
    GlobalTensor<int32_t> slots;
    GlobalTensor<float> scales;
    slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotOfP));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qScale));
    auto indices = raw_.Get<int32_t>();
    DataCopyPad(indices, slots[firstPosition + lane * rowsPerLane],
                DataCopyExtParams{1, used * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    Wait<HardEvent::MTE2_S>();
    auto tokenScale = tokenScales_.Get<float>();
    for (uint32_t r = 0; r < used; ++r) {
        DataCopyPad(tokenScale[r * 8], scales[static_cast<uint32_t>(indices.GetValue(r)) / topK],
                    DataCopyExtParams{1, sizeof(float), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    }
    constexpr uint32_t valuesPerBlock = 32 / sizeof(float);
    auto compact = raw_.Get<float>()[rowsPerLane];
    auto gather = indices.ReinterpretCast<uint32_t>();
    Wait<HardEvent::MTE2_V>();
    // The vector gather reuses the slot indices just read by the scalar pipe.
    Wait<HardEvent::S_V>();
    ShiftLeft(gather, gatherIndex_.Get<uint32_t>(), static_cast<uint32_t>(2), rowsPerLane);
    Duplicate(compact, 0.0f, rowsPerLane);
    PipeBarrier<PIPE_V>();
    Gather(compact, tokenScale, gather, 0, used);
    PipeBarrier<PIPE_V>();
    Brcb(tokenScale, compact, (used + valuesPerBlock - 1) / valuesPerBlock, {1, 8});
    Wait<HardEvent::V_MTE2>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::ProcessActivationPanel(GM_ADDR assembly, GM_ADDR assist,
                                                                        uint32_t intermediate, uint32_t column,
                                                                        uint32_t validRows, uint32_t lane)
{
    using namespace AscendC;
    const uint32_t used = LiveRows(validRows, lane);
    if (used == 0) {
        return;
    }
    const bool isGate = column < intermediate;
    const bool localAssembly = intermediate == 2 * columns;
    auto accum = accum_.Get<float>();
    auto scratch = raw_.Get<float>();
    auto assistLocal = localAssembly ? expertAssist_.Get<float>() : scratch;
    auto temp = localAssembly ? scratch : scratch[columns];
    auto gates = work_.Get<float>();
    // The integer handoff is finished before activation consumes raw_.
    auto up = localAssembly && column == intermediate ? scratch[elementsPerLane / 2] : temp;
    auto tokenScale = tokenScales_.Get<float>();
    GlobalTensor<float> assistGm, out;
    assistGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assist));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assembly));
    {
        DataCopy(assistLocal, assistGm[column], columns);
        Wait<HardEvent::MTE2_V>();
    }
    constexpr uint32_t vectorWidth = 64;
    constexpr uint8_t rowBlocks = columns * sizeof(float) / 32;
    const UnaryRepeatParams highStride{1, 1, rowBlocks, 2 * rowBlocks};
    const BinaryRepeatParams lowStride{1, 1, 1, rowBlocks, rowBlocks, 2 * rowBlocks};
    const BinaryRepeatParams assistStride{1, 1, 1, rowBlocks, rowBlocks, 0};

    for (uint32_t r = 0; r < used; r += workRows) {
        const uint8_t live = static_cast<uint8_t>(used - r < workRows ? used - r : workRows);
        auto dest = isGate ? gates[r * columns] : up;
        Muls(dest, accum[r * columns], 16.0f, live * columns);
        PipeBarrier<PIPE_V>();
        Add(dest, dest, accum[(used + r) * columns], live * columns);
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 0; n < columns; n += vectorWidth) {
            Add(dest[n], dest[n], assistLocal[n], vectorWidth, live, assistStride);
        }
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams tokenStride{1, 1, 0, rowBlocks, rowBlocks, 1};
        for (uint32_t n = 0; n < columns; n += vectorWidth) {
            Mul(dest[n], dest[n], tokenScale[r * 8], vectorWidth, live, tokenStride);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t elements = live * columns;
        if (isGate) {
            Muls(temp, dest, -1.0f, elements);
            PipeBarrier<PIPE_V>();
            Exp(temp, temp, elements);
            PipeBarrier<PIPE_V>();
            Adds(temp, temp, 1.0f, elements);
            PipeBarrier<PIPE_V>();
            Div(dest, dest, temp, elements);
            PipeBarrier<PIPE_V>();
        } else {
            Mul(dest, gates[r * columns], dest, elements);

            if (localAssembly) {
                // Assemble the in-UB products only after Vector retires the panel.
                PipeBarrier<PIPE_V>();
                continue;
            }
            Wait<HardEvent::V_MTE3>();
            const DataCopyParams store{live, rowBlocks, 0,
                                       static_cast<uint16_t>((intermediate - columns) * sizeof(float) / 32)};
            DataCopy(out[static_cast<uint64_t>(lane * rowsPerLane + r) * intermediate + column - intermediate], dest,
                     store);
            Wait<HardEvent::MTE3_V>();
            Wait<HardEvent::MTE3_MTE2>();
        }
    }
    Wait<HardEvent::V_MTE2>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::StoreGmm1(GM_ADDR assembly, uint32_t width, uint32_t column,
                                                           uint32_t lane, uint32_t validRows)
{
    using namespace AscendC;
    const uint16_t live = static_cast<uint16_t>(2 * LiveRows(validRows, lane));
    if (live == 0) {
        return;
    }
    GlobalTensor<float> dest;
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assembly), static_cast<uint64_t>(2 * physicalRows) * width);
    const DataCopyParams copy{live, columns * sizeof(float) / 32, 0,
                              static_cast<uint16_t>((width - columns) * sizeof(float) / 32)};
    Wait<HardEvent::V_MTE3>();
    DataCopy(dest[static_cast<uint64_t>(lane * physicalRows) * width + column], accum_.Get<float>(), copy);
    Wait<HardEvent::MTE3_S>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::Recombine(AscendC::LocalTensor<float> dst,
                                                           AscendC::LocalTensor<float> hi,
                                                           AscendC::LocalTensor<float> lo,
                                                           AscendC::LocalTensor<float> assist, float scale,
                                                           uint32_t width) const
{
    using namespace AscendC;
    const int32_t size = static_cast<int32_t>(width);
    Muls(dst, hi, 16.0f, size);
    PipeBarrier<PIPE_V>();
    Add(dst, dst, lo, size);
    PipeBarrier<PIPE_V>();
    Add(dst, dst, assist, size);
    PipeBarrier<PIPE_V>();
    Muls(dst, dst, scale, size);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::StoreGmm2(GM_ADDR stripeOut, GM_ADDR assist, GM_ADDR hiddenScale,
                                                           uint32_t firstPosition, uint32_t validRows, uint32_t lane,
                                                           uint32_t stripeWidth, uint32_t stripeOffset,
                                                           uint32_t hiddenRowBase, GM_ADDR nextRaw,
                                                           uint8_t prefetchReleaseFlag)
{
    using namespace AscendC;
    const uint32_t used = LiveRows(validRows, lane);
    if (used == 0) {
        if (prefetchReleaseFlag != 0xff) {
            ReleaseRawSlot(prefetchReleaseFlag);
        }
        return;
    }
    const uint32_t first = firstPosition + lane * rowsPerLane;
    GlobalTensor<float> scaleGm;
    GlobalTensor<float> assistGm;
    GlobalTensor<bfloat16_t> out;
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hiddenScale));
    assistGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assist), columns);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(stripeOut));
    out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto accum = accum_.Get<float>();
    // Keep the first raw DMA slot available while storing the current panel.
    auto raw = raw_.Get<float>()[elementsPerLane / 2];
    auto assistLocal = raw;
    auto scales = raw[columns];
    static_assert(workRows >= rowsPerLane);
    auto row = accum;
    constexpr uint32_t valuesPerBlock = 32 / sizeof(float);
    auto scaleBlocks = hiddenScaleBlocks_.Get<float>();
    const auto storeEvent = storeSequence_ % 2 == 0 ? EVENT_ID5 : EVENT_ID6;
    auto result = work_.Get<bfloat16_t>()[(storeSequence_ % 2) * rowsPerLane * columns];
    if (storeSequence_ >= 2) {
        WaitFlag<HardEvent::MTE3_V>(storeEvent);
    }

    {
        // StoreGmm2 processes one expert stripe at a time. The cached row is
        // read-only until the next expert begins or the stripe is retired.
        auto assistBase = assist - stripeOffset * sizeof(float);
        auto local = expertAssist_.Get<float>();
        if (cachedAssistBase_ != assistBase) {
            cachedAssistBase_ = assistBase;
            assistGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assistBase), stripeWidth);
            DataCopy(local, assistGm, stripeWidth);
        }
        assistLocal = local[stripeOffset];
    }
    if (cachedHiddenFirst_ == first) {
        Wait<HardEvent::MTE2_V>();
    } else {
        cachedHiddenFirst_ = first;
        const uint8_t pad = static_cast<uint8_t>((valuesPerBlock - used % valuesPerBlock) % valuesPerBlock);
        DataCopyPad(scales, scaleGm[first - hiddenRowBase],
                    DataCopyExtParams{1, used * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{true, 0, pad, 0.0f});
        Wait<HardEvent::MTE2_V>();
        Brcb(scaleBlocks, scales, (used + valuesPerBlock - 1) / valuesPerBlock, {1, 8});
        PipeBarrier<PIPE_V>();
        // Later Vector operations use the cached scale rather than raw scratch.
        Wait<HardEvent::V_MTE2>();
    }
    if (nextRaw != nullptr) {
        GlobalTensor<int32_t> nextPanel;
        nextPanel.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(nextRaw));
        const uint32_t activeElements = 2 * used * columns;
        const uint32_t capacity = prefetchReleaseFlag == 0xff ? elementsPerLane / 2 : elementsPerLane;
        DataCopy(raw_.Get<int32_t>(), nextPanel[lane * elementsPerLane],
                 activeElements < capacity ? activeElements : capacity);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        perChannelPrefetched_ = true;
        perChannelFullPrefetched_ = prefetchReleaseFlag != 0xff;
        if (perChannelFullPrefetched_) {
            ReleaseRawSlot(prefetchReleaseFlag);
        }
    }
    constexpr uint32_t vectorWidth = 64;
    constexpr uint8_t compactStride = columns * sizeof(float) / 32;
    constexpr uint8_t interleavedStride = 2 * compactStride;
    const UnaryRepeatParams highStride{1, 1, compactStride, interleavedStride};
    const BinaryRepeatParams lowStride{1, 1, 1, compactStride, compactStride, interleavedStride};
    const BinaryRepeatParams assistStride{1, 1, 1, compactStride, compactStride, 0};

    constexpr uint32_t rowsPerStore = workRows;
    for (uint32_t r = 0; r < used; r += rowsPerStore) {
        const uint8_t live = static_cast<uint8_t>(used - r < rowsPerStore ? used - r : rowsPerStore);
        Muls(row, accum[r * columns], 16.0f, live * columns);
        PipeBarrier<PIPE_V>();
        Add(row, row, accum[(used + r) * columns], live * columns);
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < columns; col += vectorWidth) {
            Add(row[col], row[col], assistLocal[col], vectorWidth, live, assistStride);
        }
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams tokenStride{1, 1, 0, compactStride, compactStride, 1};
        for (uint32_t col = 0; col < columns; col += vectorWidth) {
            Mul(row[col], row[col], scaleBlocks[r * valuesPerBlock], vectorWidth, live, tokenStride);
        }
        PipeBarrier<PIPE_V>();
        Cast(result[r * columns], row, RoundMode::CAST_RINT, live * columns);
        PipeBarrier<PIPE_V>();
    }
    Wait<HardEvent::V_MTE3>();
    const DataCopyParams store{static_cast<uint16_t>(used), columns * sizeof(bfloat16_t) / 32, 0,
                               static_cast<uint16_t>((stripeWidth - columns) * sizeof(bfloat16_t) / 32)};
    DataCopy(out[static_cast<uint64_t>(first) * stripeWidth + stripeOffset], result, store);
    SetFlag<HardEvent::MTE3_V>(storeEvent);
    ++storeSequence_;
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::FinishGmm2Stores()
{
    using namespace AscendC;
    if (storeSequence_ != 0) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    if (storeSequence_ >= 2) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }
    Wait<HardEvent::MTE3_MTE2>();
}

__aicore__ inline void AddRmsNormMoeMsdEpilogue::RequantizeGmm1(GM_ADDR assembly, GM_ADDR assist, GM_ADDR qTokenScale,
                                                                GM_ADDR slotOfP, GM_ADDR hiddenA4, GM_ADDR hiddenScale,
                                                                uint32_t firstPosition, uint32_t validRows,
                                                                uint32_t intermediate, uint32_t topK, uint32_t lane,
                                                                uint32_t hiddenRowBase)
{
    using namespace AscendC;
    const uint32_t used = LiveRows(validRows, lane);
    if (used == 0) {
        return;
    }
    const uint32_t first = firstPosition + lane * rowsPerLane;
    const uint32_t width = 2 * intermediate;
    const int32_t n = static_cast<int32_t>(intermediate);
    GlobalTensor<float> input;
    GlobalTensor<float> assistGm, qScaleGm, hiddenScaleGm;
    GlobalTensor<int32_t> slotOfPGm;
    GlobalTensor<int8_t> hiddenGm;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assembly), static_cast<uint64_t>(2 * physicalRows) * width);
    assistGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assist), width);
    qScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qTokenScale));
    slotOfPGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotOfP));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(hiddenA4));
    hiddenScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hiddenScale));

    const bool localAssembly = intermediate == 2 * columns;
    const uint32_t rowsPerBatch = localAssembly ? rowsPerLane : (intermediate <= 512 ? 16 : 8);
    constexpr uint32_t batchFloatCapacity = elementsPerLane / 2;
    constexpr uint32_t scalarStride = 32 / sizeof(float);
    auto raw = raw_.Get<float>();
    auto local = accum_.Get<float>();
    auto high = localAssembly ? local : raw;
    auto low = localAssembly ? raw : raw[batchFloatCapacity];
    auto result = local;
    if (localAssembly) {
        constexpr uint16_t blocks = columns * sizeof(float) / 32;
        const DataCopyParams interleave{static_cast<uint16_t>(used), blocks, 0, blocks};
        DataCopy(local, raw[elementsPerLane / 2], interleave);
        PipeBarrier<PIPE_V>();
        DataCopy(local[columns], raw, interleave);
        PipeBarrier<PIPE_V>();
    }
    // Requantization runs after accumulation, so work_ is available for metadata.
    static_assert(workRows * columns >= 4 * maxWidth);
    auto metadata = work_.Get<float>();
    auto assistLocal = metadata;
    auto scratch = metadata[maxWidth];
    auto slots = metadata[2 * maxWidth].ReinterpretCast<int32_t>();
    auto inputScales = metadata[2 * maxWidth + rowsPerLane];
    auto stats = inputScales[rowsPerBatch * scalarStride];
    auto outputScales = stats[rowsPerBatch * scalarStride];
    auto nibbleMask = metadata[3 * maxWidth].ReinterpretCast<int16_t>();
    // Packed rows and digit scratch alias only dead parts of raw after the
    // batch reductions. They do not occupy the reusable FP32 result buffer.
    auto packed = raw.ReinterpretCast<int8_t>();
    auto digits = raw[maxWidth].ReinterpretCast<int8_t>();
    auto halfValue = scratch.ReinterpretCast<half>();
    const int32_t maskElements = localAssembly ? 128 : rowsPerBatch * n / 2;
    Duplicate(nibbleMask, static_cast<int16_t>(0x0F0F), maskElements);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < used; r += rowsPerBatch) {
        const uint16_t live = static_cast<uint16_t>(used - r < rowsPerBatch ? used - r : rowsPerBatch);
        const uint64_t source = static_cast<uint64_t>(lane * rowsPerLane + r) * n;
        if (localAssembly) {
            result = local[r * n];
        } else {
            DataCopy(result, input[source], live * n);
            Wait<HardEvent::MTE2_V>();
        }
        const uint32_t stride = n;
        const int32_t elements = live * n;
        auto magnitudes = localAssembly ? low : high;
        Abs(magnitudes, result, elements);
        PipeBarrier<PIPE_V>();
        constexpr int32_t floatsPerRepeat = 64;
        constexpr int32_t floatsPerBlock = 32 / sizeof(float);
        const int32_t chunksPerRow = n / floatsPerRepeat;
        const uint32_t chunks = live * chunksPerRow;
        constexpr uint32_t maxChunks = 128;
        const uint8_t firstChunks = static_cast<uint8_t>(chunks < maxChunks ? chunks : maxChunks);
        WholeReduceMax(scratch, magnitudes, floatsPerRepeat, firstChunks, 1, 1, floatsPerRepeat / floatsPerBlock,
                       ReduceOrder::ORDER_ONLY_VALUE);
        if (chunks > maxChunks) {
            WholeReduceMax(scratch[maxChunks], magnitudes[maxChunks * floatsPerRepeat], floatsPerRepeat,
                           static_cast<uint8_t>(chunks - maxChunks), 1, 1, floatsPerRepeat / floatsPerBlock,
                           ReduceOrder::ORDER_ONLY_VALUE);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stats, scratch, chunksPerRow, live, scalarStride, 1, chunksPerRow / floatsPerBlock,
                       ReduceOrder::ORDER_ONLY_VALUE);
        Wait<HardEvent::V_S>();

        const uint32_t quantCount = live * intermediate;
        const uint16_t quantGap = static_cast<uint16_t>((stride - intermediate) * sizeof(float) / 32);
        const uint16_t quantBlocks = static_cast<uint16_t>(intermediate * sizeof(float) / 32);
        auto quantized = high;
        auto halfBatch = high.ReinterpretCast<half>();
        auto ints = low.ReinterpretCast<int32_t>();
        auto int8Value = raw[localAssembly ? 0 : 3 * maxWidth].ReinterpretCast<int8_t>();
        auto lowDigit = raw[localAssembly ? 2 * maxWidth : 5 * maxWidth].ReinterpretCast<int8_t>();
        auto output = raw[localAssembly ? 4 * maxWidth : 6 * maxWidth].ReinterpretCast<int8_t>();
        if (!localAssembly) {
            DataCopy(quantized, result, DataCopyParams{live, quantBlocks, quantGap, 0});
        }
        bool needsClamp = !localAssembly;
        for (uint32_t j = 0; j < live; ++j) {
            const float maximum = stats.GetValue(j * scalarStride);
            const float quantScale = maximum / 127.0f;
            outputScales.SetValue(r + j, quantScale);
            // A finite normal divisor bounds every rounded |x / scale| by
            // 127. Rows with maximum zero use a divisor of 1.
            const bool regularScale = quantScale >= 0x1p-126f && quantScale < 0x1p127f;
            const bool zeroRow = maximum == 0.0f;
            needsClamp |= !regularScale && !zeroRow;
            Duplicate(low[j * intermediate], quantScale == 0.0f ? 1.0f : quantScale, n);
        }
        PipeBarrier<PIPE_V>();
        Div(quantized, quantized, low, quantCount);
        PipeBarrier<PIPE_V>();
        if (needsClamp) {
            Mins(quantized, quantized, 127.0f, quantCount);
            PipeBarrier<PIPE_V>();
            Maxs(quantized, quantized, -128.0f, quantCount);
            PipeBarrier<PIPE_V>();
        }
        Cast(ints, quantized, RoundMode::CAST_RINT, quantCount);
        PipeBarrier<PIPE_V>();
        // Every rounded INT32 is in [-128, 127], which FP16 represents exactly.
        SetDeqScale(static_cast<half>(1.0f));
        Cast(halfBatch, ints, RoundMode::CAST_NONE, quantCount);
        PipeBarrier<PIPE_V>();
        Cast(int8Value, halfBatch, RoundMode::CAST_NONE, quantCount);
        PipeBarrier<PIPE_V>();
        Muls(halfBatch, halfBatch, static_cast<half>(0.0625f), quantCount);
        PipeBarrier<PIPE_V>();
        auto outputLow = output[quantCount / 2];
        Cast(output.ReinterpretCast<int4b_t>(), halfBatch, RoundMode::CAST_FLOOR, quantCount);
        if (localAssembly) {
            const BinaryRepeatParams broadcastMask{1, 1, 1, 8, 8, 0};
            And(lowDigit.ReinterpretCast<int16_t>(), int8Value.ReinterpretCast<int16_t>(), nibbleMask, 128,
                static_cast<uint8_t>(quantCount / 256), broadcastMask);
        } else {
            And(lowDigit.ReinterpretCast<int16_t>(), int8Value.ReinterpretCast<int16_t>(), nibbleMask, quantCount / 2);
        }
        PipeBarrier<PIPE_V>();
        Cast(halfBatch, lowDigit, RoundMode::CAST_NONE, quantCount);
        PipeBarrier<PIPE_V>();
        Adds(halfBatch, halfBatch, static_cast<half>(-8), quantCount);
        PipeBarrier<PIPE_V>();
        Cast(outputLow.ReinterpretCast<int4b_t>(), halfBatch, RoundMode::CAST_NONE, quantCount);
        Wait<HardEvent::V_MTE3>();
        const uint32_t digitBytes = intermediate / 2;
        const uint64_t base = static_cast<uint64_t>(first - hiddenRowBase) * intermediate;
        DataCopy(hiddenGm[base + r * digitBytes], output, live * digitBytes);
        DataCopy(hiddenGm[base + (used + r) * digitBytes], outputLow, live * digitBytes);
        if (!localAssembly) {
            Wait<HardEvent::MTE3_MTE2>();
        }
    }
    Wait<HardEvent::S_MTE3>();
    DataCopyPad(hiddenScaleGm[first - hiddenRowBase], outputScales,
                DataCopyExtParams{1, used * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
    Wait<HardEvent::MTE3_S>();
}

}  // namespace add_rms_norm_moe
