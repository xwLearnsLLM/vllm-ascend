#pragma once

#include "kernel_operator.h"

namespace add_rms_norm_moe {

struct CombineInputs {
    GM_ADDR stripe;
    GM_ADDR pOfSlot;
    GM_ADDR probabilities;
    GM_ADDR sharedOut;
    GM_ADDR sharedGate;
    GM_ADDR y;
    uint32_t rows;
    uint32_t hidden;
    uint32_t topK;
};

// The caller publishes the completed S8a stripe before entering ProcessStripe
// and keeps it live until all token owners have returned.
class AddRmsNormMoeCombine {
public:
    __aicore__ inline void Init(const CombineInputs& inputs, AscendC::TPipe& pipe);
    __aicore__ inline void ProcessStripe(uint32_t stripeCol, uint32_t vectorRank, uint32_t vectorCount);

private:
    static constexpr uint32_t columns = 2048;
    static constexpr uint32_t rowsPerTask = 16;
    static constexpr uint32_t tokensPerBatch = 1;
    static constexpr uint32_t maxTopK = 10;
    static constexpr uint32_t inputSlots = 2;
    static_assert(tokensPerBatch == 1);

    template <AscendC::HardEvent event>
    __aicore__ inline void Wait() const
    {
        AscendC::SetFlag<event>(EVENT_ID0);
        AscendC::WaitFlag<event>(EVENT_ID0);
    }

    __aicore__ inline void LoadRows(uint64_t rowOffset, uint32_t taskRow, uint32_t live, uint32_t slot,
                                    uint32_t (&validSlots)[tokensPerBatch]);
    __aicore__ inline void ProcessRows(uint64_t rowOffset, uint32_t taskRow, uint32_t live, uint32_t slot,
                                       const uint32_t (&validSlots)[tokensPerBatch]);

    uint32_t rows_{0};
    uint32_t hidden_{0};
    uint32_t topK_{0};
    uint32_t routes_{0};
    using ProbabilityScalar = float;
    AscendC::GlobalTensor<ProbabilityScalar> probabilities_;
    AscendC::GlobalTensor<bfloat16_t> stripe_, sharedOut_, sharedGate_, y_;
    AscendC::GlobalTensor<int32_t> pOfSlot_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> routeRow_, sharedRow_, weights_, gates_, indices_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> weightsFp32_, gatesFp32_, running_, work_;
};

__aicore__ inline void AddRmsNormMoeCombine::Init(const CombineInputs& inputs, AscendC::TPipe& pipe)
{
    using namespace AscendC;
    rows_ = inputs.rows;
    hidden_ = inputs.hidden;
    topK_ = inputs.topK;
    routes_ = rows_ * topK_;
    const uint64_t hiddenElements = static_cast<uint64_t>(rows_) * hidden_;
    stripe_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.stripe),
                            static_cast<uint64_t>(routes_) * columns);
    stripe_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    pOfSlot_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.pOfSlot), routes_);
    probabilities_.SetGlobalBuffer(reinterpret_cast<__gm__ ProbabilityScalar*>(inputs.probabilities), routes_);
    sharedOut_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedOut), hiddenElements);
    sharedGate_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedGate), rows_);
    y_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.y), hiddenElements);

    pipe.InitBuffer(routeRow_, inputSlots * maxTopK * tokensPerBatch * columns * sizeof(bfloat16_t));
    pipe.InitBuffer(sharedRow_, inputSlots * tokensPerBatch * columns * sizeof(bfloat16_t));
    pipe.InitBuffer(weights_, rowsPerTask * maxTopK * sizeof(bfloat16_t));
    pipe.InitBuffer(gates_, rowsPerTask * sizeof(bfloat16_t));
    pipe.InitBuffer(indices_, rowsPerTask * maxTopK * sizeof(int32_t));
    pipe.InitBuffer(weightsFp32_, rowsPerTask * maxTopK * sizeof(float));
    pipe.InitBuffer(gatesFp32_, rowsPerTask * sizeof(float));
    pipe.InitBuffer(running_, tokensPerBatch * columns * sizeof(float));
    pipe.InitBuffer(work_, maxTopK * tokensPerBatch * columns * sizeof(float));
}

__aicore__ inline void AddRmsNormMoeCombine::LoadRows(uint64_t rowOffset, uint32_t taskRow, uint32_t live,
                                                      uint32_t slot, uint32_t (&validSlots)[tokensPerBatch])
{
    using namespace AscendC;
    auto route = routeRow_.Get<bfloat16_t>()[slot * maxTopK * tokensPerBatch * columns];
    auto shared = sharedRow_.Get<bfloat16_t>()[slot * tokensPerBatch * columns];
    auto indices = indices_.Get<int32_t>();
    for (uint32_t t = 0; t < live; ++t) {
        validSlots[t] = 0;
        DataCopy(shared[t * columns], sharedOut_[rowOffset + static_cast<uint64_t>(t) * hidden_], columns);
    }
    for (uint32_t j = 0; j < topK_; ++j) {
        for (uint32_t t = 0; t < live; ++t) {
            const int32_t p = indices.GetValue((taskRow + t) * topK_ + j);
            auto input = route[(j * live + t) * columns];
            if (p >= 0 && static_cast<uint32_t>(p) < routes_) {
                DataCopy(input, stripe_[static_cast<uint64_t>(p) * columns], columns);
                validSlots[t] |= 1U << j;
            } else {
                Duplicate(input.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), columns);
            }
        }
    }
}

__aicore__ inline void AddRmsNormMoeCombine::ProcessRows(uint64_t rowOffset, uint32_t taskRow, uint32_t live,
                                                         uint32_t slot, const uint32_t (&validSlots)[tokensPerBatch])
{
    using namespace AscendC;
    auto route = routeRow_.Get<bfloat16_t>()[slot * maxTopK * tokensPerBatch * columns];
    auto shared = sharedRow_.Get<bfloat16_t>()[slot * tokensPerBatch * columns];
    auto weights = weightsFp32_.Get<float>();
    auto gates = gatesFp32_.Get<float>();
    auto sum = running_.Get<float>();
    auto work = work_.Get<float>();
    const int32_t batchWidth = static_cast<int32_t>(live * columns);
    PipeBarrier<PIPE_V>();
    Cast(work, route, RoundMode::CAST_NONE, topK_ * batchWidth);
    Duplicate(sum, 0.0f, batchWidth);
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0; j < topK_; ++j) {
        for (uint32_t t = 0; t < live; ++t) {
            auto row = work[(j * live + t) * columns];
            auto result = sum[t * columns];
            if ((validSlots[t] & (1U << j)) == 0) {
                Add(result, result, row, columns);
                continue;
            }
            const float weight = weights.GetValue((taskRow + t) * topK_ + j);
            // BF16 probabilities at least 2^-9 are multiples of 2^-16.
            // A BF16 product then has at most 16 significant bits and no bit
            // below 2^-149, so FP32 represents it exactly before accumulation.
            if (weight >= 0x1p-9f) {
                Axpy(result, row, weight, static_cast<int32_t>(columns));
            } else {
                Muls(row, row, weight, columns);
                PipeBarrier<PIPE_V>();
                Add(result, result, row, columns);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    Cast(route, sum, RoundMode::CAST_RINT, batchWidth);
    Cast(work, shared, RoundMode::CAST_NONE, batchWidth);
    PipeBarrier<PIPE_V>();
    for (uint32_t t = 0; t < live; ++t) {
        auto row = work[t * columns];
        Muls(row, row, gates.GetValue(taskRow + t), columns);
    }
    PipeBarrier<PIPE_V>();
    Cast(shared, work, RoundMode::CAST_RINT, batchWidth);
    PipeBarrier<PIPE_V>();
    Cast(sum, route, RoundMode::CAST_NONE, batchWidth);
    Cast(work, shared, RoundMode::CAST_NONE, batchWidth);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, work, batchWidth);
    PipeBarrier<PIPE_V>();
    Cast(shared, sum, RoundMode::CAST_RINT, batchWidth);
    Wait<HardEvent::V_MTE3>();
    for (uint32_t t = 0; t < live; ++t) {
        DataCopy(y_[rowOffset + static_cast<uint64_t>(t) * hidden_], shared[t * columns], columns);
    }
    Wait<HardEvent::MTE3_MTE2>();
}

__aicore__ inline void AddRmsNormMoeCombine::ProcessStripe(uint32_t stripeCol, uint32_t vectorRank,
                                                           uint32_t vectorCount)
{
    using namespace AscendC;
    auto indices = indices_.Get<int32_t>();
    auto weights = weights_.Get<bfloat16_t>();
    auto gates = gates_.Get<bfloat16_t>();
    auto weightsFp32 = weightsFp32_.Get<float>();
    auto inputWeights = weightsFp32;
    auto gatesFp32 = gatesFp32_.Get<float>();
    const uint64_t step = static_cast<uint64_t>(vectorCount) * rowsPerTask;

    for (uint64_t token = static_cast<uint64_t>(vectorRank) * rowsPerTask; token < rows_; token += step) {
        const uint32_t left = rows_ - static_cast<uint32_t>(token);
        const uint32_t count = left < rowsPerTask ? left : rowsPerTask;
        const uint32_t slots = count * topK_;
        const uint64_t base = token * topK_;
        DataCopyPad(indices, pOfSlot_[base],
                    DataCopyExtParams{1, slots * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(inputWeights, probabilities_[base],
                    DataCopyExtParams{1, slots * static_cast<uint32_t>(sizeof(ProbabilityScalar)), 0, 0, 0},
                    DataCopyPadExtParams<ProbabilityScalar>{false, 0, 0, 0});
        DataCopyPad(gates, sharedGate_[token],
                    DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
        Wait<HardEvent::MTE2_V>();
        // GateTopK publishes FP32. The split path rounds weights at Unpermute.
        Cast(weights, weightsFp32, RoundMode::CAST_RINT, static_cast<int32_t>(slots));
        PipeBarrier<PIPE_V>();
        Cast(weightsFp32, weights, RoundMode::CAST_NONE, static_cast<int32_t>(slots));
        Cast(gatesFp32, gates, RoundMode::CAST_NONE, static_cast<int32_t>(count));
        Wait<HardEvent::V_S>();

        uint32_t validSlots[inputSlots][tokensPerBatch];
        const uint64_t rowOffset = token * hidden_ + stripeCol;
        LoadRows(rowOffset, 0, 1, 0, validSlots[0]);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t slot = row % inputSlots;
            const uint32_t nextSlot = (row + 1) % inputSlots;
            if (row + 1 < count) {
                LoadRows(rowOffset + (row + 1) * hidden_, row + 1, 1, nextSlot, validSlots[nextSlot]);
                SetFlag<HardEvent::MTE2_V>(nextSlot == 0 ? EVENT_ID1 : EVENT_ID2);
            }
            WaitFlag<HardEvent::MTE2_V>(slot == 0 ? EVENT_ID1 : EVENT_ID2);
            ProcessRows(rowOffset + row * hidden_, row, 1, slot, validSlots[slot]);
        }
        // Finish scalar reads of the index, weight and gate buffers before reuse.
        Wait<HardEvent::S_MTE2>();
        Wait<HardEvent::S_V>();
    }
}

}  // namespace add_rms_norm_moe
