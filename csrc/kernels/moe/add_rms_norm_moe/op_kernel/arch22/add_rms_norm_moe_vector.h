#pragma once

#include "kernel_operator.h"

namespace add_rms_norm_moe {

struct NormQuantInputs {
    GM_ADDR attention;
    GM_ADDR residual;
    GM_ADDR gamma;
    GM_ADDR residualOut;
    GM_ADDR normalized;
    GM_ADDR quantized;
    GM_ADDR scale;
    uint32_t rows;
    uint32_t hidden;
    float epsilon;
    bool roundBeforeRms;
};

class AddRmsNormMoeVector {
public:
    __aicore__ inline void InitNormQuant(const NormQuantInputs& inputs, AscendC::TPipe& pipe);
    __aicore__ inline void ProcessNormQuant(uint32_t vectorRank, uint32_t vectorCount);

private:
    static constexpr uint32_t maxHidden_4096 = 4096;
    static constexpr uint32_t rowsPerStripe_16 = 16;
    static constexpr float quantLimit_127 = 127.0f;
    static constexpr uint32_t batchElements = 8192;
    static constexpr uint32_t maxBatchRows = 4;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gammaFp32Buffer_;

    uint32_t rows_ = 0;
    uint32_t hidden_ = 0;
    float epsilon_ = 0;
    bool roundBeforeRms_ = false;
    AscendC::GlobalTensor<bfloat16_t> attention_;
    AscendC::GlobalTensor<bfloat16_t> residual_;
    AscendC::GlobalTensor<bfloat16_t> gamma_;
    AscendC::GlobalTensor<bfloat16_t> residualOut_;
    AscendC::GlobalTensor<bfloat16_t> normalized_;
    AscendC::GlobalTensor<int8_t> quantized_;
    AscendC::GlobalTensor<float> scale_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> aBuffer_, bBuffer_, gammaBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuffer_, workBuffer_, scratchBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qBuffer_, reduceBuffer_, scalesBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> packMask_;
};

__aicore__ inline void AddRmsNormMoeVector::InitNormQuant(const NormQuantInputs& inputs, AscendC::TPipe& pipe)
{
    rows_ = inputs.rows;
    hidden_ = inputs.hidden;
    epsilon_ = inputs.epsilon;
    roundBeforeRms_ = inputs.roundBeforeRms;
    const uint64_t elements = static_cast<uint64_t>(rows_) * hidden_;
    attention_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.attention), elements);
    residual_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.residual), elements);
    gamma_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.gamma), hidden_);
    residualOut_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.residualOut), elements);
    normalized_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.normalized), elements);
    quantized_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(inputs.quantized), elements);
    scale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs.scale), rows_);
    const uint32_t slots = hidden_ <= 2048 ? 2 : 1;
    pipe.InitBuffer(aBuffer_, slots * batchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(bBuffer_, slots * batchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(gammaBuffer_, hidden_ * sizeof(bfloat16_t));
    pipe.InitBuffer(gammaFp32Buffer_, hidden_ * sizeof(float));
    pipe.InitBuffer(xBuffer_, batchElements * sizeof(float));
    pipe.InitBuffer(workBuffer_, batchElements * sizeof(float));
    pipe.InitBuffer(scratchBuffer_, batchElements * sizeof(float));
    pipe.InitBuffer(qBuffer_, batchElements * sizeof(int8_t));
    pipe.InitBuffer(reduceBuffer_, maxBatchRows * 32);
    pipe.InitBuffer(scalesBuffer_, rowsPerStripe_16 * sizeof(float));
    pipe.InitBuffer(packMask_, 128 * sizeof(int16_t));
}

__aicore__ inline void AddRmsNormMoeVector::ProcessNormQuant(uint32_t vectorRank, uint32_t vectorCount)
{
    using namespace AscendC;
    constexpr uint32_t scalarStride = 32 / sizeof(float);
    const uint32_t batchRows = batchElements / hidden_;
    auto inputA = aBuffer_.Get<bfloat16_t>();
    auto inputB = bBuffer_.Get<bfloat16_t>();
    auto gamma = gammaBuffer_.Get<bfloat16_t>();
    auto gammaFp32 = gammaFp32Buffer_.Get<float>();
    auto x = xBuffer_.Get<float>();
    auto work = workBuffer_.Get<float>();
    auto scratch = scratchBuffer_.Get<float>();
    auto q = qBuffer_.Get<int8_t>();
    auto stat = reduceBuffer_.Get<float>();
    auto scales = scalesBuffer_.Get<float>();
    auto mask = packMask_.Get<int16_t>();
    const BinaryRepeatParams broadcastMask{1, 1, 1, 8, 8, 0};

    DataCopy(gamma, gamma_, hidden_);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(gammaFp32, gamma, RoundMode::CAST_NONE, hidden_);
    Duplicate(mask, static_cast<int16_t>(0x0F0F), 128);
    PipeBarrier<PIPE_V>();

    for (uint32_t start = vectorRank * rowsPerStripe_16; start < rows_; start += vectorCount * rowsPerStripe_16) {
        const uint32_t end = rows_ - start < rowsPerStripe_16 ? rows_ - start : rowsPerStripe_16;
        for (uint32_t begin = 0; begin < end; begin += batchRows) {
            const uint32_t rows = end - begin < batchRows ? end - begin : batchRows;
            const uint32_t elements = rows * hidden_;
            const uint64_t offset = static_cast<uint64_t>(start + begin) * hidden_;
            auto a = inputA;
            auto b = inputB;
            if (hidden_ <= 2048) {
                const uint32_t slot = begin / batchRows % 2;
                const uint32_t nextSlot = 1 - slot;
                const auto event = slot == 0 ? EVENT_ID1 : EVENT_ID2;
                const auto nextEvent = nextSlot == 0 ? EVENT_ID1 : EVENT_ID2;
                a = inputA[slot * batchElements];
                b = inputB[slot * batchElements];
                if (begin == 0) {
                    DataCopy(a, attention_[offset], elements);
                    DataCopy(b, residual_[offset], elements);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
                if (begin + batchRows < end) {
                    const uint32_t left = end - begin - batchRows;
                    const uint32_t nextRows = left < batchRows ? left : batchRows;
                    const uint64_t nextOffset = offset + static_cast<uint64_t>(batchRows) * hidden_;
                    DataCopy(inputA[nextSlot * batchElements], attention_[nextOffset], nextRows * hidden_);
                    DataCopy(inputB[nextSlot * batchElements], residual_[nextOffset], nextRows * hidden_);
                    SetFlag<HardEvent::MTE2_V>(nextEvent);
                }
                WaitFlag<HardEvent::MTE2_V>(event);
            } else {
                DataCopy(a, attention_[offset], elements);
                DataCopy(b, residual_[offset], elements);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            Cast(x, a, RoundMode::CAST_NONE, elements);
            Cast(work, b, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Add(x, x, work, elements);
            PipeBarrier<PIPE_V>();
            Cast(a, x, RoundMode::CAST_RINT, elements);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(residualOut_[offset], a, elements);
            PipeBarrier<PIPE_V>();
            if (roundBeforeRms_) {
                Cast(x, a, RoundMode::CAST_NONE, elements);
                PipeBarrier<PIPE_V>();
            }
            Mul(work, x, x, elements);
            Duplicate(stat, 0.0f, rows * scalarStride);
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < rows; ++row) {
                ReduceSum(stat[row * scalarStride], work[row * hidden_], scratch, hidden_);
                PipeBarrier<PIPE_V>();
            }
            Muls(stat, stat, 1.0f / hidden_, rows * scalarStride);
            PipeBarrier<PIPE_V>();
            Adds(stat, stat, epsilon_, rows * scalarStride);
            PipeBarrier<PIPE_V>();
            Sqrt(stat, stat, rows * scalarStride);
            Duplicate(work, 1.0f, rows * scalarStride);
            PipeBarrier<PIPE_V>();
            Div(stat, work, stat, rows * scalarStride);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t row = 0; row < rows; ++row) {
                auto src = x[row * hidden_];
                Muls(src, src, stat.GetValue(row * scalarStride), hidden_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < rows; ++row) {
                auto src = x[row * hidden_];
                Mul(src, src, gammaFp32, hidden_);
            }
            PipeBarrier<PIPE_V>();
            Cast(b, x, RoundMode::CAST_RINT, elements);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(normalized_[offset], b, elements);
            if (hidden_ <= 2048) {
                // Both prefetched input buffers may be reused after their BF16 stores.
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            Cast(x, b, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Abs(work, x, elements);
            PipeBarrier<PIPE_V>();
            constexpr uint32_t floatsPerRepeat = 64;
            const uint32_t chunksPerRow = hidden_ / floatsPerRepeat;
            WholeReduceMax(scratch, work, floatsPerRepeat, static_cast<uint8_t>(rows * chunksPerRow), 1, 1,
                           floatsPerRepeat / scalarStride, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            WholeReduceMax(stat, scratch, chunksPerRow, static_cast<uint8_t>(rows), scalarStride, 1,
                           chunksPerRow / scalarStride, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t row = 0; row < rows; ++row) {
                const float rowScale = stat.GetValue(row * scalarStride) / quantLimit_127;
                scales.SetValue(begin + row, rowScale);
                Duplicate(work[row * hidden_], rowScale == 0 ? 1.0f : rowScale, hidden_);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Div(x, x, work, elements);
            PipeBarrier<PIPE_V>();

            auto ints = scratch.ReinterpretCast<int32_t>();
            auto rounded = work.ReinterpretCast<half>();
            auto digits = scratch.ReinterpretCast<int8_t>();
            auto packed = x.ReinterpretCast<int8_t>();
            Cast(ints, x, RoundMode::CAST_RINT, elements);
            PipeBarrier<PIPE_V>();
            SetDeqScale(static_cast<half>(1.0f));
            Cast(rounded, ints, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Cast(q, rounded, RoundMode::CAST_RINT, elements);
            PipeBarrier<PIPE_V>();
            Cast(rounded, q, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Muls(rounded, rounded, static_cast<half>(0.0625f), elements);
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t col = row * hidden_;
                Cast(packed[col].ReinterpretCast<int4b_t>(), rounded[col], RoundMode::CAST_FLOOR, hidden_);
            }
            And(digits.ReinterpretCast<int16_t>(), q.ReinterpretCast<int16_t>(), mask, 128,
                static_cast<uint8_t>(elements / 256), broadcastMask);
            PipeBarrier<PIPE_V>();
            Cast(rounded, digits, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Adds(rounded, rounded, static_cast<half>(-8), elements);
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t col = row * hidden_;
                Cast(packed[col + hidden_ / 2].ReinterpretCast<int4b_t>(), rounded[col], RoundMode::CAST_NONE, hidden_);
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(quantized_[offset], packed, elements);
            if (hidden_ > 2048) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if (hidden_ <= 2048) {
                // A prefetched input can let V run before MTE2 sees the writeback fence.
                // Keep the shared packed-output UB alive until MTE3 has consumed it.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams copy{1, static_cast<uint32_t>(end * sizeof(float)), 0, 0, 0};
        DataCopyPad(scale_[start], scales, copy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

}  // namespace add_rms_norm_moe
