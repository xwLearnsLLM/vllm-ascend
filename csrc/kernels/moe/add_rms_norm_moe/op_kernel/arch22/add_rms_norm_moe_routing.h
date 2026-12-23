#pragma once

#include "kernel_operator.h"

namespace add_rms_norm_moe {

struct RoutingInputs {
    GM_ADDR logits;
    GM_ADDR probabilities;
    GM_ADDR pOfSlot;
    GM_ADDR slotOfP;
    GM_ADDR shardCounts;
    GM_ADDR expertOffsets;
    GM_ADDR expertTileOffsets;
    uint32_t tokens;
    uint32_t experts;
    uint32_t topK;
    uint32_t shards;
};

// All AIVs finish BuildShard before AIV 0 runs BuildPrefixes. ScatterShard
// starts only after the prefix writes are visible to all participating AIVs.
class AddRmsNormMoeRouting {
public:
    __aicore__ inline void Init(const RoutingInputs& inputs, AscendC::TPipe& pipe);
    __aicore__ inline void BuildShard(uint32_t shard);
    __aicore__ inline void BuildPrefixes();
    __aicore__ inline void BuildParallelPrefixes(uint32_t shard);
    __aicore__ inline void ScatterShard(uint32_t shard);

private:
    static constexpr uint32_t maxExperts = 512;
    static constexpr uint32_t maxTopK = 10;
    static constexpr uint32_t alignedTopK = 16;
    static constexpr uint32_t expertTileRows = 64;
    static constexpr uint32_t int32PerDmaBlock = 8;

    template <AscendC::HardEvent event>
    __aicore__ inline void Wait() const
    {
        AscendC::SetFlag<event>(EVENT_ID0);
        AscendC::WaitFlag<event>(EVENT_ID0);
    }

    __aicore__ inline uint32_t ShardBoundary(uint32_t shard) const
    {
        return static_cast<uint32_t>(static_cast<uint64_t>(tokens_) * shard / shards_);
    }

    static constexpr uint32_t scatterBatchRows = 128;
    static constexpr uint32_t maxShardRoutes = 8192;
    __aicore__ inline void ScatterSmallShard(uint32_t shard, uint32_t first, uint32_t end);

    __aicore__ inline void SelectTopK(AscendC::LocalTensor<float> logits, float* best, int32_t* bestId);
    __aicore__ inline void SelectRow(uint32_t token, AscendC::LocalTensor<int32_t> histogram);
    __aicore__ inline void MergeTopKGroups(AscendC::LocalTensor<float> sorted, AscendC::LocalTensor<float> merged);
    __aicore__ inline void MergeTopKFinal(AscendC::LocalTensor<float> sorted, AscendC::LocalTensor<float> merged);
    __aicore__ inline void ResolveTopK(AscendC::LocalTensor<float> logits, AscendC::LocalTensor<float> sorted,
                                       float* best, int32_t* bestId);
    __aicore__ inline void PublishRow(uint32_t token, AscendC::LocalTensor<int32_t> histogram, const float* best,
                                      const int32_t* bestId);
    __aicore__ inline uint32_t RoutingBatchSize() const
    {
        return experts_ <= 256 ? 8 : 4;
    }
    __aicore__ inline void SelectBatch(uint32_t token, uint32_t count, AscendC::LocalTensor<int32_t> histogram);

    uint32_t tokens_{0};
    uint32_t experts_{0};
    uint32_t topK_{0};
    uint32_t shards_{0};
    using RoutingScalar = float;
    AscendC::GlobalTensor<RoutingScalar> logits_, probabilities_;
    AscendC::GlobalTensor<int32_t> pOfSlot_, slotOfP_, counts_, offsets_, tileOffsets_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBf16_, rowFp32_, expFp32_, probabilitiesBf16_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> histogram_, running_, routeIds_, scatter_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsetsUb_, tileOffsetsUb_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expertRoutes_, packedStarts_, batchIds_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expertIds_, sortedPairs_, mergedPairs_;
};

__aicore__ inline void AddRmsNormMoeRouting::Init(const RoutingInputs& inputs, AscendC::TPipe& pipe)
{
    tokens_ = inputs.tokens;
    experts_ = inputs.experts;
    topK_ = inputs.topK;
    shards_ = inputs.shards;
    const uint64_t routes = static_cast<uint64_t>(tokens_) * topK_;

    logits_.SetGlobalBuffer(reinterpret_cast<__gm__ RoutingScalar*>(inputs.logits),
                            static_cast<uint64_t>(tokens_) * experts_);
    probabilities_.SetGlobalBuffer(reinterpret_cast<__gm__ RoutingScalar*>(inputs.probabilities), routes);
    pOfSlot_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.pOfSlot), routes);
    slotOfP_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.slotOfP), routes);
    counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.shardCounts),
                            static_cast<uint64_t>(shards_) * experts_);
    offsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.expertOffsets), experts_ + 1);
    tileOffsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs.expertTileOffsets), experts_ + 1);

    pipe.InitBuffer(rowFp32_, maxExperts * sizeof(float));
    pipe.InitBuffer(expFp32_, alignedTopK * sizeof(float));
    pipe.InitBuffer(histogram_, maxExperts * sizeof(int32_t));
    pipe.InitBuffer(running_, maxExperts * sizeof(int32_t));
    pipe.InitBuffer(routeIds_, alignedTopK * sizeof(int32_t));
    pipe.InitBuffer(scatter_, maxTopK * int32PerDmaBlock * sizeof(int32_t));
    pipe.InitBuffer(offsetsUb_, (maxExperts + int32PerDmaBlock) * sizeof(int32_t));
    pipe.InitBuffer(tileOffsetsUb_, (maxExperts + int32PerDmaBlock) * sizeof(int32_t));
    pipe.InitBuffer(expertIds_, maxExperts * sizeof(uint32_t));
    pipe.InitBuffer(sortedPairs_, 2 * maxExperts * sizeof(float));
    pipe.InitBuffer(mergedPairs_, 2 * maxExperts * sizeof(float));
    pipe.InitBuffer(expertRoutes_, (maxShardRoutes + maxExperts * int32PerDmaBlock) * sizeof(int32_t));
    pipe.InitBuffer(packedStarts_, maxExperts * sizeof(int32_t));
    pipe.InitBuffer(batchIds_, scatterBatchRows * maxTopK * sizeof(int32_t));
    auto expertIds = expertIds_.Get<uint32_t>();
    for (uint32_t expert = 0; expert < experts_; ++expert) {
        expertIds.SetValue(expert, expert);
    }
    Wait<AscendC::HardEvent::S_V>();
}

__aicore__ inline void AddRmsNormMoeRouting::SelectTopK(AscendC::LocalTensor<float> logits, float* best,
                                                        int32_t* bestId)
{
    using namespace AscendC;
    auto sorted = sortedPairs_.Get<float>();
    auto merged = mergedPairs_.Get<float>();
    Sort32(sorted, logits, expertIds_.Get<uint32_t>(), experts_ / 32);
    PipeBarrier<PIPE_V>();
    MergeTopKGroups(sorted, merged);
    PipeBarrier<PIPE_V>();
    MergeTopKFinal(sorted, merged);
    Wait<HardEvent::V_S>();
    ResolveTopK(logits, sorted, best, bestId);
}

__aicore__ inline void AddRmsNormMoeRouting::MergeTopKGroups(AscendC::LocalTensor<float> sorted,
                                                             AscendC::LocalTensor<float> merged)
{
    using namespace AscendC;
    constexpr uint32_t sortWidth = 32;
    constexpr uint32_t mergeWidth = 4 * sortWidth;
    MrgSort4Info params;
    params.ifExhaustedSuspension = false;
    params.repeatTimes = 1;
    params.validBit = 15;
    for (uint32_t i = 0; i < 4; ++i) {
        // Keep one extra value to preserve the existing cutoff tie check.
        params.elementLengths[i] = static_cast<uint16_t>(topK_ + 1);
    }
    for (uint32_t offset = 0; offset < experts_; offset += mergeWidth) {
        MrgSortSrcList<float> src;
        src.src1 = sorted[2 * offset];
        src.src2 = sorted[2 * (offset + sortWidth)];
        src.src3 = sorted[2 * (offset + 2 * sortWidth)];
        src.src4 = sorted[2 * (offset + 3 * sortWidth)];
        MrgSort(merged[2 * offset], src, params);
    }
}

__aicore__ inline void AddRmsNormMoeRouting::MergeTopKFinal(AscendC::LocalTensor<float> sorted,
                                                            AscendC::LocalTensor<float> merged)
{
    using namespace AscendC;
    constexpr uint32_t mergeWidth = 128;
    MrgSort4Info params;
    params.ifExhaustedSuspension = false;
    params.repeatTimes = 1;
    MrgSortSrcList<float> src;
    src.src1 = merged;
    src.src2 = merged[2 * mergeWidth];
    src.src3 = experts_ == maxExperts ? merged[4 * mergeWidth] : merged;
    src.src4 = experts_ == maxExperts ? merged[6 * mergeWidth] : merged;
    params.validBit = experts_ == maxExperts ? 15 : 3;
    for (uint32_t i = 0; i < 4; ++i) {
        // Keep one extra value to preserve the existing cutoff tie check.
        params.elementLengths[i] = static_cast<uint16_t>(topK_ + 1);
    }
    MrgSort(sorted, src, params);
}

__aicore__ inline void AddRmsNormMoeRouting::ResolveTopK(AscendC::LocalTensor<float> logits,
                                                         AscendC::LocalTensor<float> sorted, float* best,
                                                         int32_t* bestId)
{
    auto indices = sorted.ReinterpretCast<int32_t>();
    if (topK_ == 8) {
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            best[j] = sorted.GetValue(2 * j);
            bestId[j] = indices.GetValue(2 * j + 1);
        }
        // Sorted values must be strictly descending for both tie loops to be inert.
        bool distinct = best[7] > sorted.GetValue(16);
#pragma unroll
        for (uint32_t j = 0; j < 7; ++j) {
            distinct = distinct && best[j] > best[j + 1];
        }
        if (distinct) {
            return;
        }
    } else {
        for (uint32_t j = 0; j < topK_; ++j) {
            best[j] = sorted.GetValue(2 * j);
            bestId[j] = indices.GetValue(2 * j + 1);
        }
    }
    // Preserve the smaller expert ID for tied logits at the cutoff regardless
    // of the ordering chosen by the vector sort hardware.
    const float cutoff = best[topK_ - 1];
    if (cutoff == sorted.GetValue(2 * topK_)) {
        uint32_t start = topK_ - 1;
        while (start != 0 && best[start - 1] == cutoff) {
            --start;
        }
        for (uint32_t expert = 0; start < topK_ && expert < experts_; ++expert) {
            if (logits.GetValue(expert) == cutoff) {
                bestId[start++] = static_cast<int32_t>(expert);
            }
        }
    }
    for (uint32_t j = 1; j < topK_; ++j) {
        uint32_t pos = j;
        const int32_t expert = bestId[j];
        while (pos != 0 && best[pos - 1] == best[j] && bestId[pos - 1] > expert) {
            bestId[pos] = bestId[pos - 1];
            --pos;
        }
        bestId[pos] = expert;
    }
}

__aicore__ inline void AddRmsNormMoeRouting::SelectRow(uint32_t token, AscendC::LocalTensor<int32_t> histogram)
{
    using namespace AscendC;
    auto logits = rowFp32_.Get<float>();
    auto input = logits;
    DataCopy(input, logits_[static_cast<uint64_t>(token) * experts_], experts_);
    Wait<HardEvent::MTE2_V>();
    float best[maxTopK];
    int32_t bestId[maxTopK];
    SelectTopK(logits, best, bestId);

    PublishRow(token, histogram, best, bestId);
}

__aicore__ inline void AddRmsNormMoeRouting::PublishRow(uint32_t token, AscendC::LocalTensor<int32_t> histogram,
                                                        const float* best, const int32_t* bestId)
{
    using namespace AscendC;
    auto exponent = expFp32_.Get<float>();
    auto ids = routeIds_.Get<int32_t>();
    auto probabilities = exponent;

    // Softmax preserves logits order. Its denominator cancels when selected
    // probabilities are renormalized, so exponentiate only selected logits.
    for (uint32_t j = 0; j < topK_; ++j) {
        exponent.SetValue(j, best[j] - best[0]);
        ids.SetValue(j, bestId[j]);
        const uint32_t expert = static_cast<uint32_t>(bestId[j]);
        histogram.SetValue(expert, histogram.GetValue(expert) + 1);
    }
    Wait<HardEvent::S_V>();
    Exp(exponent, exponent, static_cast<int32_t>(topK_));
    Wait<HardEvent::V_S>();
    float sum = 0.0f;
    for (uint32_t j = 0; j < topK_; ++j) {
        sum += exponent.GetValue(j);
    }
    Muls(exponent, exponent, 1.0f / sum, static_cast<int32_t>(topK_));
    PipeBarrier<PIPE_V>();
    Wait<HardEvent::V_MTE3>();
    Wait<HardEvent::S_MTE3>();

    const uint64_t base = static_cast<uint64_t>(token) * topK_;
    DataCopyPad(probabilities_[base], probabilities,
                DataCopyExtParams{1, topK_ * static_cast<uint32_t>(sizeof(RoutingScalar)), 0, 0, 0});
    DataCopyPad(pOfSlot_[base], ids, DataCopyExtParams{1, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0});
    Wait<HardEvent::MTE3_S>();
}

__aicore__ inline void AddRmsNormMoeRouting::SelectBatch(uint32_t token, uint32_t count,
                                                         AscendC::LocalTensor<int32_t> histogram)
{
    using namespace AscendC;
    constexpr uint32_t scratchFloats = maxShardRoutes + maxExperts * int32PerDmaBlock;
    static_assert(8 * (5 * 256 + 2 * alignedTopK) <= scratchFloats);
    static_assert(4 * (5 * maxExperts + 2 * alignedTopK) <= scratchFloats);
    const uint32_t routeBatch = RoutingBatchSize();
    // The packed route scratch remains unused until ScatterShard.
    auto scratch = expertRoutes_.Get<float>();
    auto sorted = scratch[routeBatch * experts_];
    auto merged = sorted[2 * routeBatch * experts_];
    DataCopy(scratch, logits_[static_cast<uint64_t>(token) * experts_], count * experts_);
    Wait<HardEvent::MTE2_V>();
    for (uint32_t row = 0; row < count; ++row) {
        Sort32(sorted[2 * row * experts_], scratch[row * experts_], expertIds_.Get<uint32_t>(), experts_ / 32);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < count; ++row) {
        MergeTopKGroups(sorted[2 * row * experts_], merged[2 * row * experts_]);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < count; ++row) {
        MergeTopKFinal(sorted[2 * row * experts_], merged[2 * row * experts_]);
    }
    Wait<HardEvent::V_S>();
    auto logitsOut = merged[2 * routeBatch * experts_];
    auto idsOut = logitsOut[routeBatch * alignedTopK].ReinterpretCast<int32_t>();
    for (uint32_t row = 0; row < count; ++row) {
        float best[maxTopK];
        int32_t bestId[maxTopK];
        ResolveTopK(scratch[row * experts_], sorted[2 * row * experts_], best, bestId);
        for (uint32_t col = 0; col < topK_; ++col) {
            logitsOut.SetValue(row * alignedTopK + col, best[col] - best[0]);
            const uint32_t expert = static_cast<uint32_t>(bestId[col]);
            const int32_t countSoFar = histogram.GetValue(expert);
            idsOut.SetValue(row * alignedTopK + col, bestId[col]);
            histogram.SetValue(expert, countSoFar + 1);
        }
    }
    Wait<HardEvent::S_V>();
    for (uint32_t row = 0; row < count; ++row) {
        const auto scores = logitsOut[row * alignedTopK];
        Exp(scores, scores, static_cast<int32_t>(topK_));
    }
    Wait<HardEvent::V_S>();
    for (uint32_t row = 0; row < count; ++row) {
        const auto scores = logitsOut[row * alignedTopK];
        float sum = 0.0f;
        for (uint32_t col = 0; col < topK_; ++col) {
            sum += scores.GetValue(col);
        }
        Wait<HardEvent::S_V>();
        Muls(scores, scores, 1.0f / sum, static_cast<int32_t>(topK_));
    }
    Wait<HardEvent::V_MTE3>();
    Wait<HardEvent::S_MTE3>();
    const DataCopyExtParams store{1, topK_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    for (uint32_t row = 0; row < count; ++row) {
        const uint64_t base = static_cast<uint64_t>(token + row) * topK_;
        DataCopyPad(probabilities_[base], logitsOut[row * alignedTopK], store);
        DataCopyPad(pOfSlot_[base], idsOut[row * alignedTopK], store);
    }
    Wait<HardEvent::MTE3_MTE2>();
    Wait<HardEvent::MTE3_S>();
}

__aicore__ inline void AddRmsNormMoeRouting::BuildShard(uint32_t shard)
{
    using namespace AscendC;
    auto histogram = histogram_.Get<int32_t>();
    for (uint32_t expert = 0; expert < experts_; ++expert) {
        histogram.SetValue(expert, 0);
    }
    const uint32_t end = ShardBoundary(shard + 1);
    const uint32_t routeBatch = RoutingBatchSize();
    for (uint32_t token = ShardBoundary(shard); token < end; token += routeBatch) {
        const uint32_t remaining = end - token;
        SelectBatch(token, remaining < routeBatch ? remaining : routeBatch, histogram);
    }
    Wait<HardEvent::S_MTE3>();
    DataCopy(counts_[static_cast<uint64_t>(shard) * experts_], histogram, experts_);
    Wait<HardEvent::MTE3_S>();
}

__aicore__ inline void AddRmsNormMoeRouting::BuildPrefixes()
{
    using namespace AscendC;
    auto totals = running_.Get<int32_t>();
    auto histogram = histogram_.Get<int32_t>();
    auto offsets = offsetsUb_.Get<int32_t>();
    auto tiles = tileOffsetsUb_.Get<int32_t>();
    Duplicate(totals, static_cast<int32_t>(0), static_cast<int32_t>(experts_));
    PipeBarrier<PIPE_V>();
    for (uint32_t shard = 0; shard < shards_; ++shard) {
        DataCopy(histogram, counts_[static_cast<uint64_t>(shard) * experts_], experts_);
        Wait<HardEvent::MTE2_V>();
        Add(totals, totals, histogram, static_cast<int32_t>(experts_));
        Wait<HardEvent::V_MTE2>();
    }
    Wait<HardEvent::V_S>();

    int32_t offset = 0;
    int32_t tile = 0;
    for (uint32_t expert = 0; expert < experts_; ++expert) {
        const int32_t count = totals.GetValue(expert);
        totals.SetValue(expert, offset);
        offsets.SetValue(expert, offset);
        tiles.SetValue(expert, tile);
        offset += count;
        tile += count / expertTileRows + (count % expertTileRows != 0);
    }
    offsets.SetValue(experts_, offset);
    tiles.SetValue(experts_, tile);
    const DataCopyExtParams entries{1, (experts_ + 1) * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    Wait<HardEvent::S_MTE3>();
    DataCopyPad(offsets_, offsets, entries);
    DataCopyPad(tileOffsets_, tiles, entries);
    Wait<HardEvent::MTE3_S>();

    for (uint32_t shard = 0; shard < shards_; ++shard) {
        const uint64_t base = static_cast<uint64_t>(shard) * experts_;
        DataCopy(histogram, counts_[base], experts_);
        Wait<HardEvent::MTE2_S>();
        for (uint32_t expert = 0; expert < experts_; ++expert) {
            const int32_t start = totals.GetValue(expert);
            totals.SetValue(expert, start + histogram.GetValue(expert));
            histogram.SetValue(expert, start);
        }
        Wait<HardEvent::S_MTE3>();
        DataCopy(counts_[base], histogram, experts_);
        Wait<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void AddRmsNormMoeRouting::BuildParallelPrefixes(uint32_t shard)
{
    using namespace AscendC;
    constexpr uint32_t expertsPerBlock = 16;
    constexpr uint32_t intsPerDmaBlock = 32 / sizeof(int32_t);
    const uint32_t expertBlocks = experts_ / expertsPerBlock;
    const uint32_t first = shard * expertBlocks / shards_ * expertsPerBlock;
    const uint32_t end = (shard + 1) * expertBlocks / shards_ * expertsPerBlock;
    const uint32_t columns = end - first;
    const uint16_t blocks = columns / intsPerDmaBlock;
    const uint16_t stride = (experts_ - columns) / intsPerDmaBlock;
    auto packedCounts = expertRoutes_.Get<int32_t>();
    auto totals = running_.Get<int32_t>();
    if (columns != 0) {
        const DataCopyParams load{static_cast<uint16_t>(shards_), blocks, stride, 0};
        DataCopy(packedCounts, counts_[first], load);
        Duplicate(totals, static_cast<int32_t>(0), static_cast<int32_t>(columns));
        Wait<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < shards_; ++row) {
            Add(totals, totals, packedCounts[row * columns], static_cast<int32_t>(columns));
            PipeBarrier<PIPE_V>();
        }
        Wait<HardEvent::V_MTE3>();
        DataCopy(offsets_[first], totals, columns);
    }
    Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
    if (shard == 0) {
        auto offsets = offsetsUb_.Get<int32_t>();
        auto tiles = tileOffsetsUb_.Get<int32_t>();
        DataCopy(totals, offsets_, experts_);
        Wait<HardEvent::MTE2_S>();
        int32_t offset = 0;
        int32_t tile = 0;
        for (uint32_t expert = 0; expert < experts_; ++expert) {
            const int32_t count = totals.GetValue(expert);
            offsets.SetValue(expert, offset);
            tiles.SetValue(expert, tile);
            offset += count;
            tile += count / expertTileRows + (count % expertTileRows != 0);
        }
        offsets.SetValue(experts_, offset);
        tiles.SetValue(experts_, tile);
        const DataCopyExtParams entries{1, (experts_ + 1) * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        Wait<HardEvent::S_MTE3>();
        DataCopyPad(offsets_, offsets, entries);
        DataCopyPad(tileOffsets_, tiles, entries);
    }
    Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
    if (columns != 0) {
        DataCopy(totals, offsets_[first], columns);
        Wait<HardEvent::MTE2_S>();
        for (uint32_t row = 0; row < shards_; ++row) {
            for (uint32_t column = 0; column < columns; ++column) {
                const uint32_t index = row * columns + column;
                const int32_t next = totals.GetValue(column);
                totals.SetValue(column, next + packedCounts.GetValue(index));
                packedCounts.SetValue(index, next);
            }
        }
        const DataCopyParams store{static_cast<uint16_t>(shards_), blocks, 0, stride};
        Wait<HardEvent::S_MTE3>();
        DataCopy(counts_[first], packedCounts, store);
        Wait<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void AddRmsNormMoeRouting::ScatterShard(uint32_t shard)
{
    const uint32_t first = ShardBoundary(shard);
    const uint32_t endOfShard = ShardBoundary(shard + 1);
    if ((endOfShard - first) * topK_ <= maxShardRoutes) {
        if (first < endOfShard) {
            ScatterSmallShard(shard, first, endOfShard);
        }
        return;
    }
    using namespace AscendC;
    auto cursor = histogram_.Get<int32_t>();
    auto ids = routeIds_.Get<int32_t>();
    auto scatter = scatter_.Get<int32_t>();
    const DataCopyExtParams routeRow{1, topK_ * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    const DataCopyExtParams oneSlot{1, sizeof(int32_t), 0, 0, 0};
    DataCopy(cursor, counts_[static_cast<uint64_t>(shard) * experts_], experts_);
    const uint32_t end = ShardBoundary(shard + 1);
    for (uint32_t token = ShardBoundary(shard); token < end; ++token) {
        const uint64_t base = static_cast<uint64_t>(token) * topK_;
        DataCopyPad(ids, pOfSlot_[base], routeRow, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Wait<HardEvent::MTE2_S>();
        for (uint32_t j = 0; j < topK_; ++j) {
            const uint32_t expert = static_cast<uint32_t>(ids.GetValue(j));
            const int32_t position = cursor.GetValue(expert);
            cursor.SetValue(expert, position + 1);
            ids.SetValue(j, position);
            scatter.SetValue(j * int32PerDmaBlock, static_cast<int32_t>(base + j));
        }
        Wait<HardEvent::S_MTE3>();
        for (uint32_t j = 0; j < topK_; ++j) {
            // Exact-length DMA lets adjacent shards own disjoint words even
            // when an expert's shard boundary falls inside a physical block.
            DataCopyPad(slotOfP_[static_cast<uint32_t>(ids.GetValue(j))], scatter[j * int32PerDmaBlock], oneSlot);
        }
        DataCopyPad(pOfSlot_[base], ids, routeRow);
        Wait<HardEvent::MTE3_S>();
    }
    if (ShardBoundary(shard) == end) {
        Wait<HardEvent::MTE2_S>();
    }
}

__aicore__ inline void AddRmsNormMoeRouting::ScatterSmallShard(uint32_t shard, uint32_t first, uint32_t end)
{
    using namespace AscendC;
    auto cursor = histogram_.Get<int32_t>();
    auto start = running_.Get<int32_t>();
    auto counts = offsetsUb_.Get<int32_t>();
    auto packedStarts = packedStarts_.Get<int32_t>();
    auto packedRoutes = expertRoutes_.Get<int32_t>();
    auto ids = batchIds_.Get<int32_t>();
    const uint64_t base = static_cast<uint64_t>(shard) * experts_;
    DataCopy(cursor, counts_[base], experts_);
    DataCopy(start, counts_[base], experts_);
    if (shard + 1 < shards_) {
        DataCopy(counts, counts_[base + experts_], experts_);
    } else {
        DataCopyPad(counts, offsets_[1],
                    DataCopyExtParams{1, experts_ * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    }
    Wait<HardEvent::MTE2_S>();

    uint32_t packed = 0;
    for (uint32_t expert = 0; expert < experts_; ++expert) {
        packedStarts.SetValue(expert, static_cast<int32_t>(packed));
        const uint32_t entries = counts.GetValue(expert) - start.GetValue(expert);
        packed += (entries + int32PerDmaBlock - 1) / int32PerDmaBlock * int32PerDmaBlock;
    }

    for (uint32_t token = first; token < end; token += scatterBatchRows) {
        const uint32_t left = end - token;
        const uint32_t entries = (left < scatterBatchRows ? left : scatterBatchRows) * topK_;
        const uint64_t firstSlot = static_cast<uint64_t>(token) * topK_;
        const DataCopyExtParams copy{1, entries * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(ids, pOfSlot_[firstSlot], copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Wait<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < entries; ++i) {
            const uint32_t expert = static_cast<uint32_t>(ids.GetValue(i));
            const int32_t position = cursor.GetValue(expert);
            const auto target = packedStarts.GetValue(expert) + position - start.GetValue(expert);
            packedRoutes.SetValue(target, static_cast<int32_t>(firstSlot + i));
            cursor.SetValue(expert, position + 1);
            ids.SetValue(i, position);
        }
        Wait<HardEvent::S_MTE3>();
        DataCopyPad(pOfSlot_[firstSlot], ids, copy);
        Wait<HardEvent::MTE3_MTE2>();
    }
    Wait<HardEvent::S_MTE3>();
    for (uint32_t expert = 0; expert < experts_; ++expert) {
        const auto firstPosition = start.GetValue(expert);
        const uint32_t entries = counts.GetValue(expert) - firstPosition;
        if (entries != 0) {
            DataCopyPad(slotOfP_[firstPosition], packedRoutes[packedStarts.GetValue(expert)],
                        DataCopyExtParams{1, entries * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0});
        }
    }
    Wait<HardEvent::MTE3_S>();
    // The next phase reuses the prefix tables for DMA input.
    Wait<HardEvent::S_MTE2>();
}

struct SharedActivationInputs {
    GM_ADDR normalized;
    GM_ADDR sharedGateUp;
    GM_ADDR sharedGateWeight;
    GM_ADDR sharedActivated;
    GM_ADDR sharedGate;
    uint32_t tokens;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t shards;
};

class AddRmsNormMoeSharedActivation {
public:
    __aicore__ inline void Init(const SharedActivationInputs& inputs, AscendC::TPipe& pipe, bool standalone = false);
    __aicore__ inline void ProcessShard(uint32_t shard);

private:
    template <AscendC::HardEvent event>
    __aicore__ inline void Wait() const
    {
        AscendC::SetFlag<event>(EVENT_ID0);
        AscendC::WaitFlag<event>(EVENT_ID0);
    }

    uint32_t batch_{0};
    AscendC::TBuf<AscendC::TPosition::VECCALC> upFp32_, gateIndex_, reductions_;
    uint32_t tokens_{0};
    uint32_t hidden_{0};
    uint32_t intermediate_{0};
    uint32_t shards_{0};
    AscendC::GlobalTensor<bfloat16_t> normalized_, gateUp_, weight_, activated_, gate_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputBf16_, gateUpBf16_, weightBf16_, gateBf16_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputFp32_, workFp32_, weightFp32_, reduceFp32_;
};

__aicore__ inline void AddRmsNormMoeSharedActivation::Init(const SharedActivationInputs& inputs, AscendC::TPipe& pipe,
                                                           bool standalone)
{
    tokens_ = inputs.tokens;
    hidden_ = inputs.hidden;
    intermediate_ = inputs.intermediate;
    shards_ = inputs.shards;
    normalized_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.normalized),
                                static_cast<uint64_t>(tokens_) * hidden_);
    gateUp_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedGateUp),
                            static_cast<uint64_t>(tokens_) * 2 * intermediate_);
    weight_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedGateWeight), hidden_);
    activated_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedActivated),
                               static_cast<uint64_t>(tokens_) * intermediate_);
    gate_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedGate), tokens_);
    batch_ = hidden_ <= 2048 ? 4 : 2;
    if (standalone && hidden_ == 2048 && intermediate_ == 512) {
        batch_ = 8;
    }
    pipe.InitBuffer(inputBf16_, batch_ * hidden_ * sizeof(bfloat16_t));
    pipe.InitBuffer(gateUpBf16_, batch_ * 2 * intermediate_ * sizeof(bfloat16_t));
    pipe.InitBuffer(weightBf16_, hidden_ * sizeof(bfloat16_t));
    pipe.InitBuffer(gateBf16_, 32);
    pipe.InitBuffer(inputFp32_, batch_ * hidden_ * sizeof(float));
    const uint32_t workElements = batch_ * intermediate_ > hidden_ ? batch_ * intermediate_ : hidden_;
    pipe.InitBuffer(workFp32_, workElements * sizeof(float));
    pipe.InitBuffer(weightFp32_, hidden_ * sizeof(float));
    pipe.InitBuffer(reduceFp32_, 32);
    pipe.InitBuffer(upFp32_, batch_ * intermediate_ * sizeof(float));
    pipe.InitBuffer(gateIndex_, 32);
    pipe.InitBuffer(reductions_, batch_ * 32);
}

__aicore__ inline void AddRmsNormMoeSharedActivation::ProcessShard(uint32_t shard)
{
    using namespace AscendC;
    const uint32_t first = static_cast<uint32_t>(static_cast<uint64_t>(tokens_) * shard / shards_);
    const uint32_t end = static_cast<uint32_t>(static_cast<uint64_t>(tokens_) * (shard + 1) / shards_);
    if (first == end) {
        return;
    }
    auto inputBf16 = inputBf16_.Get<bfloat16_t>();
    auto gateUpBf16 = gateUpBf16_.Get<bfloat16_t>();
    auto weightBf16 = weightBf16_.Get<bfloat16_t>();
    auto gateBf16 = gateBf16_.Get<bfloat16_t>();
    auto input = inputFp32_.Get<float>();
    auto work = workFp32_.Get<float>();
    auto weight = weightFp32_.Get<float>();
    auto reduced = reduceFp32_.Get<float>();
    DataCopy(weightBf16, weight_, hidden_);
    Wait<HardEvent::MTE2_V>();
    Cast(weight, weightBf16, RoundMode::CAST_NONE, static_cast<int32_t>(hidden_));
    PipeBarrier<PIPE_V>();

    auto values = reductions_.Get<float>();
    auto indices = gateIndex_.Get<uint32_t>();
    auto up = upFp32_.Get<float>();
    // Gather loads a full 32-byte index block even for a short batch.
    for (uint32_t j = 0; j < 8; ++j) {
        indices.SetValue(j, j < batch_ ? 32 * j : 0);
    }
    Wait<HardEvent::S_V>();
    for (uint32_t token = first; token < end; token += batch_) {
        const uint32_t left = end - token;
        const uint32_t live = left < batch_ ? left : batch_;
        const uint64_t hiddenBase = static_cast<uint64_t>(token) * hidden_;
        const uint64_t intermediateBase = static_cast<uint64_t>(token) * intermediate_;
        DataCopy(inputBf16, normalized_[hiddenBase], live * hidden_);
        DataCopy(gateUpBf16, gateUp_[2 * intermediateBase], 2 * live * intermediate_);
        Wait<HardEvent::MTE2_V>();
        Cast(input, inputBf16, RoundMode::CAST_NONE, live * hidden_);
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < live; ++j) {
            auto row = input[j * hidden_];
            Mul(row, row, weight, hidden_);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < live; ++j) {
            ReduceSum(values[j * 8], input[j * hidden_], work, hidden_);
            PipeBarrier<PIPE_V>();
        }
        Gather(reduced, values, indices, 0, live);
        PipeBarrier<PIPE_V>();
        Cast(gateBf16, reduced, RoundMode::CAST_RINT, live);
        PipeBarrier<PIPE_V>();
        Cast(reduced, gateBf16, RoundMode::CAST_NONE, live);
        PipeBarrier<PIPE_V>();
        Muls(reduced, reduced, -1.0f, live);
        PipeBarrier<PIPE_V>();
        Exp(reduced, reduced, live);
        PipeBarrier<PIPE_V>();
        Adds(reduced, reduced, 1.0f, live);
        PipeBarrier<PIPE_V>();
        Reciprocal(reduced, reduced, live);
        PipeBarrier<PIPE_V>();
        Cast(gateBf16, reduced, RoundMode::CAST_RINT, live);

        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t offset = j * intermediate_;
            Cast(input[offset], gateUpBf16[2 * offset], RoundMode::CAST_NONE, intermediate_);
            Cast(up[offset], gateUpBf16[2 * offset + intermediate_], RoundMode::CAST_NONE, intermediate_);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t elements = live * intermediate_;
        Muls(work, input, -1.0f, elements);
        PipeBarrier<PIPE_V>();
        Exp(work, work, elements);
        PipeBarrier<PIPE_V>();
        Adds(work, work, 1.0f, elements);
        PipeBarrier<PIPE_V>();
        Div(input, input, work, elements);
        PipeBarrier<PIPE_V>();
        Mul(input, input, up, elements);
        PipeBarrier<PIPE_V>();
        Cast(gateUpBf16, input, RoundMode::CAST_RINT, elements);
        Wait<HardEvent::V_MTE3>();
        DataCopy(activated_[intermediateBase], gateUpBf16, elements);
        DataCopyPad(gate_[token], gateBf16,
                    DataCopyExtParams{1, live * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0});
        Wait<HardEvent::MTE3_MTE2>();
    }
}

}  // namespace add_rms_norm_moe
