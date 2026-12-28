// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_QLIH_ARCH35_SCORE_VECTOR_H
#define VLLM_QLIH_ARCH35_SCORE_VECTOR_H

#include "kernel_operator.h"
#include "qlih_constants.h"
#include "qlih_ub.h"
#include "qlih_sync.h"
#include "qlih_score_vf.h"
#include "qlih_topk.h"

namespace qlih {

struct QliV2ScoreVectorLayout {
    uint64_t resultBytes;
    uint64_t weightSource;
    uint64_t weight;
    uint64_t keyScale;
    uint64_t queryScale;
    uint64_t output;
    QliV2TopKOffsets topk;
    uint64_t end;
};

__aicore__ inline uint64_t AlignScoreUbOffset(uint64_t offset)
{
    return (offset + ALIGNMENT_BYTES - 1U) / ALIGNMENT_BYTES * ALIGNMENT_BYTES;
}

__aicore__ inline bool BuildScoreVectorLayout(uint32_t heads, uint32_t queryTile, QliV2ScoreVectorLayout& layout)
{
    if (heads == 0U || heads > VECTOR_U16_LANES || queryTile == 0U || queryTile > REQUEST_ROUTE_LIMIT ||
        (queryTile & 1U) != 0U) {
        return false;
    }
    const uint64_t routes = (queryTile + 1U) / 2U;
    const uint64_t mBase = heads * queryTile;
    layout = QliV2ScoreVectorLayout{};
    layout.resultBytes = mBase * 2U * VECTOR_U32_LANES * sizeof(float);
    uint64_t cursor = layout.resultBytes;
    layout.weightSource = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_BYTES * sizeof(bfloat16_t));
    layout.weight = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_U16_LANES * sizeof(float));
    layout.keyScale = cursor;
    cursor = AlignScoreUbOffset(cursor + 2U * TOPK * sizeof(float));
    layout.queryScale = cursor;
    cursor = AlignScoreUbOffset(cursor + routes * VECTOR_U16_LANES * sizeof(float));
    layout.output = cursor;
    cursor = AlignScoreUbOffset(cursor + 2U * routes * VECTOR_U16_LANES * sizeof(uint16_t));
    // The two score groups borrow the front of the idle TopK buffer.
    // A retained split row uses output through merged; the second uses
    // prefetched, leaving indices, selected scores and scratch available.
    // SelectRows waits for MTE3 before either TopK layout can reuse it.
    static_assert(2U * 2U * SCORE_STORE_ROW_ELEMENTS <= TOPK_MERGE_SCORE_ELEMENTS);
    static_assert(TOPK_MERGE_SCORE_ELEMENTS % VECTOR_BYTES == 0);
    layout.topk.merged = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_MERGE_SCORE_ELEMENTS * sizeof(uint16_t));
    layout.topk.indices = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SELECTED_INDEX_CAPACITY * sizeof(int32_t));
    layout.topk.selectedScores = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SELECTED_INDEX_CAPACITY * sizeof(uint16_t));
    layout.topk.scratch = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_SCRATCH_WORD_COUNT * sizeof(uint32_t));
    layout.topk.prefetched = cursor;
    cursor = AlignScoreUbOffset(cursor + TOPK_MERGE_SCORE_ELEMENTS * sizeof(uint16_t));
    layout.end = cursor;
    return layout.end <= UB_BYTES && layout.resultBytes <= SINGLE_PASS_UB_START;
}

template <class SinkType>
class QliV2ScoreVectorImpl {
public:
    __aicore__ inline bool Init(const AscendC::LocalTensor<uint8_t>& arena, const QliV2ScoreVectorLayout& layout,
                                uint32_t heads, uint32_t queryTile, uint32_t aivId, uint32_t weightStride,
                                uint32_t scaleStride, uint32_t blockTableWidth, uint32_t scoreRowPitch,
                                const AscendC::GlobalTensor<bfloat16_t>& weights,
                                const AscendC::GlobalTensor<float>& queryScale,
                                const AscendC::GlobalTensor<float>& keyScale,
                                const AscendC::GlobalTensor<int32_t>& blockTable,
                                const AscendC::GlobalTensor<uint16_t>& scoreOutput, bool disableKeyL2)
    {
        if (layout.end > UB_BYTES) {
            return false;
        }
        heads_ = heads;
        queryTile_ = queryTile;
        mBase_ = heads * queryTile;
        aivId_ = aivId;
        parity_ = aivId & 1U;
        weightStride_ = weightStride;
        scaleStride_ = scaleStride;
        blockTableWidth_ = blockTableWidth;
        scoreRowPitch_ = scoreRowPitch;
        weightsGm_ = weights;
        queryScaleGm_ = queryScale;
        keyScaleGm_ = keyScale;
        if (disableKeyL2) {
            keyScaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        blockTableGm_ = blockTable;
        scoreOutputGm_ = scoreOutput;
        result_ = arena.ReinterpretCast<float>();
        weightSource_ = arena[layout.weightSource].template ReinterpretCast<bfloat16_t>();
        weight_ = arena[layout.weight].template ReinterpretCast<float>();
        keyScale_ = arena[layout.keyScale].template ReinterpretCast<float>();
        queryScale_ = arena[layout.queryScale].template ReinterpretCast<float>();
        output_ = arena[layout.output].template ReinterpretCast<uint16_t>();
        // TopK scratch is idle until SelectRows fences both score DMAs.
        // Its two 4 KiB buffers are disjoint from both retained local rows.
        static_assert(SCORE_OUTPUT_SLOTS * SCORE_STORE_ROW_ELEMENTS * sizeof(uint16_t) <=
                      TOPK_SCRATCH_WORD_COUNT * sizeof(uint32_t));
        pooled_ = arena[layout.topk.scratch].template ReinterpretCast<uint16_t>();
        // Split rows can retain scores in the otherwise idle TopK score
        // buffers. Keep both rows disjoint from the selection scratch.
        localPitch_ = (layout.topk.prefetched - layout.output) / sizeof(uint16_t);
        topk_.Init(arena, layout.topk);
        return true;
    }

    __aicore__ inline SinkType& Sink()
    {
        return topk_.sink;
    }

    __aicore__ inline void AllocEvents()
    {
        scaleReady_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
        AivSetFlag(0U);
        AivSetFlag(1U);
        using namespace AscendC;
        auto* pipe = GetTPipePtr();
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            scoreReady_[slot] = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::V_MTE3>());
            scoreFree_[slot] = static_cast<event_t>(pipe->AllocEventID<AscendC::HardEvent::MTE3_V>());
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
        }
    }

    __aicore__ inline void FreeEvents()
    {
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
        }
        GlobalWritePipeBarrier();
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(scaleReady_);
        using namespace AscendC;
        auto* pipe = GetTPipePtr();
        for (uint32_t slot = 0; slot < SCORE_OUTPUT_SLOTS; ++slot) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(scoreFree_[slot]);
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(scoreReady_[slot]);
        }
    }

    __aicore__ inline void SetScoreStorage(const AscendC::GlobalTensor<uint16_t>& storage, uint32_t directLength,
                                           uint32_t pooledLength)
    {
        scoreGm_ = storage;
        directLength_ = directLength;
        pooledLength_ = pooledLength;
    }

    __aicore__ inline void BeginGroup(uint32_t batch, uint32_t queryBegin, uint32_t group, uint32_t active,
                                      uint64_t scoreBase, uint32_t splitPages = 0U)
    {
        batch_ = batch;
        queryBegin_ = queryBegin;
        group_ = group;
        active_ = active;
        scoreBase_ = scoreBase;
        // Unsplit publication borrows the score buffers for hit classification.
        // Only retain a shard that fits entirely in each local score buffer.
        local_ = splitPages >= TOPK / BLOCK_SIZE && splitPages <= TOPK_MERGE_SCORE_ELEMENTS / BLOCK_SIZE;
        outputPitch_ = local_ ? localPitch_ : SCORE_STORE_ROW_ELEMENTS;
        const uint32_t firstCount = (active + 1U) / 2U;
        firstRow_ = parity_ * firstCount;
        ownedRows_ = parity_ == 0U ? firstCount : active / 2U;
    }

    __aicore__ inline void BeginSingleQuery(uint32_t batch, uint32_t queryBegin, uint64_t scoreBase)
    {
        BeginGroup(batch, queryBegin, 0U, 1U, scoreBase);
        // Both AIVs score the same query. Parity selects the Key page,
        // so it must not advance the weight or query-scale row.
        firstRow_ = 0U;
        ownedRows_ = 1U;
        LoadWeights();
    }

    __aicore__ inline void ComputeSingleQueryPair(uint32_t pair, uint32_t pairCount, uint32_t scanLength,
                                                  uint32_t resultSlot)
    {
        const uint32_t s2 = 2U * pair + parity_;
        constexpr uint32_t pairsPerScale = CUBE_TILE_ROWS / 2U;
        if (pair == 0U) LoadKeyScale(s2, scanLength, 2U);
        if (pair % pairsPerScale == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
            if (pair + pairsPerScale < pairCount) LoadKeyScale(s2 + CUBE_TILE_ROWS, scanLength, 2U);
        }
        const uint32_t group = (pair / SCORE_STORE_PAGES) & 1U;
        const uint32_t page = pair % SCORE_STORE_PAGES;
        auto output = output_[group * 2U * SCORE_STORE_ROW_ELEMENTS];
        AivWaitFlag(2U + resultSlot);
        if (page == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
        ComputeSingleQueryScore(output[page * BLOCK_SIZE], s2, resultSlot);
        AivSetFlag(resultSlot);
        const uint32_t pages = page + 1U;
        if (pages == SCORE_STORE_PAGES || pair + 1U == pairCount) {
            StoreSingleQueryScores(output, s2 - 2U * page, pages, group, true);
        }
    }

    __aicore__ inline void ComputeSingleQueryTail(uint32_t s2, uint32_t scanLength, uint32_t resultSlot)
    {
        if (parity_ == 0U) {
            LoadKeyScale(s2, scanLength);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
        }
        AivWaitFlag(2U + resultSlot);
        if (parity_ == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[0]);
            ComputeSingleQueryScore(output_, s2, resultSlot);
        }
        AivSetFlag(resultSlot);
        if (parity_ == 0U) StoreSingleQueryScores(output_, s2, 1U, 0U, false);
    }

    __aicore__ inline void SelectSingleQueryHalf(uint32_t length, uint64_t partial,
                                                 AscendC::GlobalTensor<uint32_t>& partialPayload,
                                                 AscendC::GlobalTensor<uint16_t>& partialScores)
    {
        const uint32_t middle = ((length + BLOCK_SIZE - 1U) / BLOCK_SIZE + 1U) / 2U * BLOCK_SIZE;
        const uint32_t begin = parity_ == 0U ? 0U : middle;
        const uint32_t count = parity_ == 0U ? middle : length - middle;
        topk_.ProcessRow(scoreGm_, scoreBase_, begin, count, count, true, partialPayload, partialScores,
                         partial + parity_ * TOPK, 0U);
    }

    __aicore__ inline void ComputeWeighted(uint32_t s2, uint32_t beginS2, uint32_t endS2, uint32_t scanLength,
                                           uint32_t resultSlot, bool alignScaleToShard)
    {
        if (ownedRows_ == 0U) {
            AivWaitFlag(2U + resultSlot);
            AivSetFlag(resultSlot);
            return;
        }
        const uint32_t relative = s2 - beginS2;
        const uint32_t scalePage = alignScaleToShard ? relative : s2;
        const uint32_t pageInScale = scalePage % CUBE_TILE_ROWS;
        const uint32_t scaleSlot = (scalePage / CUBE_TILE_ROWS) & 1U;
        if (relative == 0U || pageInScale == 0U) {
            const uint32_t shardEnd = endS2 * BLOCK_SIZE;
            const uint32_t limit = alignScaleToShard && shardEnd < scanLength ? shardEnd : scanLength;
            if (relative == 0U) {
                LoadWeights();
                LoadKeyScaleGroup(s2 - pageInScale, limit, scaleSlot, 0U, 1U);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
            const uint32_t next = s2 - pageInScale + CUBE_TILE_ROWS;
            if (next < endS2) LoadKeyScaleGroup(next, limit, scaleSlot ^ 1U, 0U, 1U);
        }
        const uint32_t scaleOffset = scaleSlot * TOPK + pageInScale * BLOCK_SIZE;
        // Restart grouping at each shard, including odd and partial first pages.
        const uint32_t group = (relative / SCORE_STORE_PAGES) & 1U;
        const uint32_t page = relative % SCORE_STORE_PAGES;
        const uint32_t base = local_ ? (relative - page) * BLOCK_SIZE : group * 2U * SCORE_STORE_ROW_ELEMENTS;
        auto output = (__ubuf__ uint16_t*)output_[base + page * VECTOR_U16_LANES].GetPhyAddr();
        auto qk = (__ubuf__ float*)result_[resultSlot * VECTOR_U32_LANES].GetPhyAddr();
        auto weights = (__ubuf__ float*)weight_.GetPhyAddr();
        auto scales = (__ubuf__ float*)keyScale_[scaleOffset].GetPhyAddr();
        AivWaitFlag(2U + resultSlot);
        if (page == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
        }
        if (pooledLength_) {
            const uint32_t pooledOffset = group * SCORE_STORE_ROW_ELEMENTS + page * BLOCK_SIZE;
            auto pooled = (__ubuf__ uint16_t*)pooled_[pooledOffset].GetPhyAddr();
            WeightedScoreHeads<true, true>(output, qk, mBase_ * VECTOR_U32_LANES, weights, heads_, scales, outputPitch_,
                                           pooled);
        } else if (ownedRows_ == 2U) {
            WeightedScoreHeads<true>(output, qk, mBase_ * VECTOR_U32_LANES, weights, heads_, scales, outputPitch_);
        } else {
            WeightedScoreHeads<false>(output, qk, mBase_ * VECTOR_U32_LANES, weights, heads_, scales, outputPitch_);
        }
        // FIX may reuse the QK bank as soon as V consumes it. The score
        // output ring is independent and MTE3 only reads that ring.
        AivSetFlag(resultSlot);
        const uint32_t pages = page + 1U;
        if (pages != SCORE_STORE_PAGES && s2 + 1U != endS2) return;

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        static_assert(BLOCK_SIZE == VECTOR_U16_LANES);
        constexpr uint32_t pageBytes = BLOCK_SIZE * sizeof(uint16_t);
        static_assert(pageBytes % ALIGNMENT_BYTES == 0U);
        const uint32_t start = (s2 - page) * BLOCK_SIZE;
        if (directLength_) {
            // A direct writer owns one row. The last page may contain
            // only Q2's protected token, which is published after TopK.
            StoreScorePrefix(scoreGm_, scoreBase_, output_[base], start, pages * BLOCK_SIZE, directLength_);
        } else {
            StoreScratchRows(output_[base], start, pages);
            if (pooledLength_) {
                StoreScorePrefix(scoreOutputGm_, uint64_t(batch_) * scoreRowPitch_,
                                 pooled_[group * SCORE_STORE_ROW_ELEMENTS], start, pages * BLOCK_SIZE, pooledLength_);
            }
        }
        // Reuse either UB buffer only after both stores for this group.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
    }

private:
    __aicore__ inline void StoreScorePrefix(AscendC::GlobalTensor<uint16_t>& scores, uint64_t offset,
                                            AscendC::LocalTensor<uint16_t> data, uint32_t start, uint32_t count,
                                            uint32_t length)
    {
        if (start >= length) return;
        if (count > length - start) count = length - start;
        const AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(uint16_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(scores[offset + start], data, copy);
    }

    __aicore__ inline void StoreScratchRows(AscendC::LocalTensor<uint16_t> data, uint32_t start, uint32_t pages)
    {
        const uint32_t copyBytes = pages * BLOCK_SIZE * sizeof(uint16_t);
        // UB gaps count 32-byte blocks, GM gaps count bytes. The final
        // transfer writes exactly the pages owned by this shard.
        const uint32_t ubGap = (outputPitch_ - pages * BLOCK_SIZE) / (ALIGNMENT_BYTES / sizeof(uint16_t));
        const uint32_t gmGap = scoreRowPitch_ * sizeof(uint16_t) - copyBytes;
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(ownedRows_), copyBytes, ubGap, gmGap, 0U};
        AscendC::DataCopyPad(scoreGm_[scoreBase_ + firstRow_ * scoreRowPitch_ + start], data, copy);
    }

public:
    __aicore__ inline void SelectRows(uint32_t routes, uint32_t beginS2, uint32_t endS2, uint32_t scanLength,
                                      uint32_t partialBase, uint32_t partialCount, uint32_t partialIndex,
                                      AscendC::GlobalTensor<uint32_t>& partialPayload,
                                      AscendC::GlobalTensor<uint16_t>& partialScores)
    {
        if (ownedRows_ == 0U) {
            return;
        }
        // Fence all GM score stores before reusing or clearing local scores.
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
        const uint32_t tokenStart = beginS2 * BLOCK_SIZE;
        const uint32_t shardTokens = (endS2 - beginS2) * BLOCK_SIZE;
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t scoreRow = firstRow_ + row;
            uint32_t end = scanLength - routes + group_ * queryTile_ + scoreRow + 1U;
            const uint32_t shardEnd = endS2 * BLOCK_SIZE;
            if (end > shardEnd) {
                end = shardEnd;
            }
            const uint32_t length = end > tokenStart ? end - tokenStart : 0U;
            const uint32_t route = group_ * queryTile_ + scoreRow;
            const uint64_t output = static_cast<uint64_t>(queryBegin_ + route) * TOPK;
            const uint64_t partial = PartialRowOffset(partialBase, partialCount, queryTile_, scoreRow) +
                                     static_cast<uint64_t>(partialIndex) * TOPK;
            if (local_ && length >= TOPK) {
                topk_.ProcessLocalRow(output_[row * outputPitch_], tokenStart, length, partialPayload, partialScores,
                                      partial);
                continue;
            }
            topk_.ProcessRow(scoreGm_, scoreBase_ + scoreRow * scoreRowPitch_, tokenStart, length, shardTokens,
                             partialCount > 1, partialPayload, partialScores, partial, output);
        }
    }

    __aicore__ inline void PublishShortRows(uint32_t routes, uint32_t scanLength,
                                            AscendC::GlobalTensor<uint32_t>& partialPayload,
                                            AscendC::GlobalTensor<uint16_t>& partialScores)
    {
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t scoreRow = firstRow_ + row;
            const uint32_t route = group_ * queryTile_ + scoreRow;
            const uint32_t visible = scanLength - routes + route + 1U;
            topk_.ProcessRow(scoreGm_, scoreBase_ + scoreRow * scoreRowPitch_, 0U, visible, visible, false,
                             partialPayload, partialScores, 0U, static_cast<uint64_t>(queryBegin_ + route) * TOPK,
                             false);
        }
    }

private:
    static constexpr uint32_t SCORE_OUTPUT_SLOTS = 2U;

    __aicore__ inline void ComputeSingleQueryScore(AscendC::LocalTensor<uint16_t> output, uint32_t s2,
                                                   uint32_t resultSlot)
    {
        const uint32_t scaleOffset = ((s2 / CUBE_TILE_ROWS) & 1U) * TOPK + s2 % CUBE_TILE_ROWS * BLOCK_SIZE;
        WeightedScoreHeads<false>((__ubuf__ uint16_t*)output.GetPhyAddr(),
                                  (__ubuf__ float*)result_[resultSlot * heads_ * BLOCK_SIZE].GetPhyAddr(),
                                  VECTOR_U32_LANES, (__ubuf__ float*)weight_.GetPhyAddr(), heads_,
                                  (__ubuf__ float*)keyScale_[scaleOffset].GetPhyAddr(), SCORE_STORE_ROW_ELEMENTS);
    }

    __aicore__ inline void StoreSingleQueryScores(AscendC::LocalTensor<uint16_t> output, uint32_t firstPage,
                                                  uint32_t pages, uint32_t group, bool interleaved)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(scoreReady_[group]);
        constexpr uint32_t pageBytes = BLOCK_SIZE * sizeof(uint16_t);
        if (directLength_ && !interleaved) {
            StoreScorePrefix(scoreGm_, scoreBase_, output, firstPage * BLOCK_SIZE, BLOCK_SIZE, directLength_);
        } else {
            const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(pages), pageBytes, 0U,
                                                  interleaved ? pageBytes : 0U, 0U};
            AscendC::DataCopyPad(scoreGm_[scoreBase_ + firstPage * BLOCK_SIZE], output, copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scoreFree_[group]);
    }

    __aicore__ inline void LoadWeights()
    {
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            const uint32_t route = group_ * queryTile_ + firstRow_ + row;
            AscendC::DataCopyExtParams weightCopy{1U, static_cast<uint32_t>(heads_ * sizeof(bfloat16_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<bfloat16_t> weightPad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(weightSource_[row * VECTOR_BYTES],
                                 weightsGm_[static_cast<uint64_t>(queryBegin_ + route) * weightStride_], weightCopy,
                                 weightPad);
            AscendC::DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(heads_ * sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<float> scalePad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(queryScale_[row * VECTOR_U16_LANES],
                                 queryScaleGm_[static_cast<uint64_t>(queryBegin_ + route) * heads_], scaleCopy,
                                 scalePad);
        }
        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            auto weight = weight_[row * VECTOR_U16_LANES];
            AscendC::Cast(weight, weightSource_[row * VECTOR_BYTES], AscendC::RoundMode::CAST_NONE, heads_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < ownedRows_; ++row) {
            auto weight = weight_[row * VECTOR_U16_LANES];
            AscendC::Mul(weight, weight, queryScale_[row * VECTOR_U16_LANES], heads_);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadKeyScale(uint32_t s2, uint32_t scanLength, uint32_t step = 1U)
    {
        const uint32_t group = s2 / CUBE_TILE_ROWS;
        LoadKeyScaleGroup(group * CUBE_TILE_ROWS, scanLength, group & 1U, s2 % step, step);
    }

    __aicore__ inline void LoadKeyScaleGroup(uint32_t scaleGroup, uint32_t scanLength, uint32_t slot,
                                             uint32_t firstPage, uint32_t step)
    {
        uint32_t length = scanLength - scaleGroup * BLOCK_SIZE;
        if (length > TOPK) {
            length = TOPK;
        }
        auto destination = keyScale_[slot * TOPK];
        const uint32_t tail = length % BLOCK_SIZE;
        if (tail != 0U) {
            AscendC::Duplicate(destination[length - tail], 0.0F, BLOCK_SIZE);
        }
        SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
        const uint32_t fullPages = length / BLOCK_SIZE;
        const uint32_t tableBase = batch_ * blockTableWidth_ + scaleGroup;
        const AscendC::DataCopyExtParams fullCopy{1U, BLOCK_SIZE * sizeof(float), 0U, 0U, 0U};
        const AscendC::DataCopyPadExtParams<float> fullPad{false, 0U, 0U, 0.0F};
        if (step == 1U && fullPages == CUBE_TILE_ROWS) {
#pragma unroll 4
            for (uint32_t page = 0; page < CUBE_TILE_ROWS; ++page) {
                CopyKeyScalePage(destination, tableBase, page, fullCopy, fullPad);
            }
        } else {
            // An interleaved reader needs only the scale pages it computes.
            for (uint32_t page = firstPage; page < fullPages; page += step) {
                CopyKeyScalePage(destination, tableBase, page, fullCopy, fullPad);
            }
        }
        if (tail != 0U && fullPages % step == firstPage) {
            const AscendC::DataCopyExtParams tailCopy{1U, static_cast<uint32_t>(tail * sizeof(float)), 0U, 0U, 0U};
            constexpr uint32_t dmaElements = ALIGNMENT_BYTES / sizeof(float);
            const uint8_t padding = static_cast<uint8_t>((dmaElements - tail % dmaElements) % dmaElements);
            const AscendC::DataCopyPadExtParams<float> tailPad{true, 0U, padding, 0.0F};
            CopyKeyScalePage(destination, tableBase, fullPages, tailCopy, tailPad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
    }

    __aicore__ inline void CopyKeyScalePage(const AscendC::LocalTensor<float>& destination, uint32_t tableBase,
                                            uint32_t page, const AscendC::DataCopyExtParams& copy,
                                            const AscendC::DataCopyPadExtParams<float>& pad)
    {
        const int32_t physical = blockTableGm_.GetValue(tableBase + page);
        AscendC::DataCopyPad(destination[page * BLOCK_SIZE],
                             keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, pad);
    }

    event_t scaleReady_{};
    AscendC::GlobalTensor<bfloat16_t> weightsGm_;
    AscendC::GlobalTensor<float> queryScaleGm_;
    AscendC::GlobalTensor<float> keyScaleGm_;
    AscendC::GlobalTensor<int32_t> blockTableGm_;
    AscendC::GlobalTensor<uint16_t> scoreGm_;
    AscendC::GlobalTensor<uint16_t> scoreOutputGm_;
    AscendC::LocalTensor<float> result_;
    AscendC::LocalTensor<bfloat16_t> weightSource_;
    AscendC::LocalTensor<float> weight_;
    AscendC::LocalTensor<float> keyScale_;
    AscendC::LocalTensor<float> queryScale_;
    AscendC::LocalTensor<uint16_t> output_;
    AscendC::LocalTensor<uint16_t> pooled_;
    QliV2TopKImpl<SinkType> topk_;
    event_t scoreReady_[SCORE_OUTPUT_SLOTS]{};
    event_t scoreFree_[SCORE_OUTPUT_SLOTS]{};
    uint32_t heads_ = 0U;
    uint32_t queryTile_ = 0U;
    uint32_t mBase_ = 0U;
    uint32_t aivId_ = 0U;
    uint32_t parity_ = 0U;
    uint32_t weightStride_ = 0U;
    uint32_t scaleStride_ = 0U;
    uint32_t blockTableWidth_ = 0U;
    uint32_t scoreRowPitch_ = 0U;
    uint32_t directLength_ = 0U;
    uint32_t pooledLength_ = 0U;
    uint32_t localPitch_ = 0U;
    uint32_t outputPitch_ = SCORE_STORE_ROW_ELEMENTS;
    bool local_ = false;
    uint32_t batch_ = 0U;
    uint32_t queryBegin_ = 0U;
    uint32_t group_ = 0U;
    uint32_t active_ = 0U;
    uint32_t firstRow_ = 0U;
    uint32_t ownedRows_ = 0U;
    uint64_t scoreBase_ = 0U;
};

}  // namespace qlih

#endif
