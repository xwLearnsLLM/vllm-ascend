#pragma once

#include "kernel_operator.h"

namespace add_rms_norm_moe {

struct MsdPackInputs {
    GM_ADDR quantized;
    GM_ADDR slotOfP;
    uint32_t tokens;
    uint32_t hidden;
    uint32_t topK;
};

class AddRmsNormMoeMsdPack {
public:
    __aicore__ inline void Init(const MsdPackInputs& inputs, AscendC::TPipe& pipe);
    __aicore__ inline void InitBorrowed(const MsdPackInputs& inputs, AscendC::LocalTensor<int8_t> token,
                                        AscendC::LocalTensor<int32_t> slots)
    {
        BindInputs(inputs);
        borrowedToken_ = token;
        borrowedSlots_ = slots;
        borrowed_ = true;
    }
    __aicore__ inline void PackLane(GM_ADDR packedSlot, uint32_t firstPosition, uint32_t validRows, uint32_t lane);

private:
    static constexpr uint32_t rowsPerLane = 32;
    static constexpr uint32_t banks = 2;

    template <AscendC::HardEvent event>
    __aicore__ inline void Wait(AscendC::TEventID id = EVENT_ID0) const
    {
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }

    __aicore__ inline void BindInputs(const MsdPackInputs& inputs);
    AscendC::LocalTensor<int8_t> borrowedToken_;
    AscendC::LocalTensor<int32_t> borrowedSlots_;
    bool borrowed_{false};
    uint32_t hidden_{0};
    uint32_t topK_{0};
    AscendC::GlobalTensor<int8_t> quantized_;
    AscendC::GlobalTensor<int32_t> slotOfP_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> token_, digits_, half_, mask_, slots_, packed_;
};

__aicore__ inline void AddRmsNormMoeMsdPack::BindInputs(const MsdPackInputs& inputs)
{
    hidden_ = inputs.hidden;
    topK_ = inputs.topK;
    quantized_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(inputs.quantized),
                               static_cast<uint64_t>(inputs.tokens) * hidden_);
    slotOfP_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.slotOfP),
                             static_cast<uint64_t>(inputs.tokens) * topK_);
}

__aicore__ inline void AddRmsNormMoeMsdPack::Init(const MsdPackInputs& inputs, AscendC::TPipe& pipe)
{
    using namespace AscendC;
    BindInputs(inputs);
    pipe.InitBuffer(token_, rowsPerLane * hidden_);
    pipe.InitBuffer(slots_, rowsPerLane * sizeof(int32_t));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void AddRmsNormMoeMsdPack::PackLane(GM_ADDR packedSlot, uint32_t firstPosition, uint32_t validRows,
                                                      uint32_t lane)
{
    using namespace AscendC;
    const uint32_t start = lane * rowsPerLane;
    const uint32_t available = validRows > start ? validRows - start : 0;
    const uint32_t used = available < rowsPerLane ? available : rowsPerLane;
    auto slots = borrowed_ ? borrowedSlots_ : slots_.Get<int32_t>();

    if (used != 0) {
        const DataCopyExtParams copy{1, used * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(slots, slotOfP_[static_cast<uint64_t>(firstPosition) + start], copy,
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Wait<HardEvent::MTE2_S>();
    }
    GlobalTensor<int8_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedSlot), 2 * rowsPerLane * hidden_);
    auto token = borrowed_ ? borrowedToken_ : token_.Get<int8_t>();
    for (uint32_t row = 0; row < used; ++row) {
        const uint32_t tokenId = static_cast<uint32_t>(slots.GetValue(row)) / topK_;
        DataCopy(token[row * hidden_], quantized_[static_cast<uint64_t>(tokenId) * hidden_], hidden_);
    }
    if (used < rowsPerLane) {
        Duplicate(token[used * hidden_].ReinterpretCast<int16_t>(), static_cast<int16_t>(0),
                  (rowsPerLane - used) * hidden_ / 2);
        Wait<HardEvent::V_MTE3>();
    }
    Wait<HardEvent::MTE2_MTE3>();
    const uint64_t base = static_cast<uint64_t>(start) * hidden_;
    const uint32_t digitBytes = hidden_ / 2;
    if (used != 0) {
        const uint16_t digitBlocks = static_cast<uint16_t>(digitBytes / 32);
        const DataCopyParams plane{static_cast<uint16_t>(used), digitBlocks, digitBlocks, 0};
        DataCopy(output[base], token, plane);
        DataCopy(output[base + used * digitBytes], token[digitBytes], plane);
    }
    if (used < rowsPerLane) {
        DataCopy(output[base + used * hidden_], token[used * hidden_], (rowsPerLane - used) * hidden_);
    }
    Wait<HardEvent::MTE3_MTE2>();
}

}  // namespace add_rms_norm_moe
