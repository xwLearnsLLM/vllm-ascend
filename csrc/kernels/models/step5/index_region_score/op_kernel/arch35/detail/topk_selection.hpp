// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#ifndef INDEXER_REGION_SCORE_DETAIL_TOPK_SELECTION_HPP
#define INDEXER_REGION_SCORE_DETAIL_TOPK_SELECTION_HPP

#include "row_topk.hpp"
#include "request.hpp"

namespace IndexerRegionScore {
namespace FusedSelect {
using namespace AscendC;
using namespace Attention::Common::TopK;
using Attention::Common::TopK::AlignUp;

class Selector final : public Attention::Common::TopK::RowTopK {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
    friend struct IdCompactBatchPolicy;
#endif
public:
    template <class Arguments>
    __aicore__ inline void Init(const Arguments& args)
    {
        const auto& t = args.tiling;
        groups_ = t.groups;
        totalTokens_ = t.totalTokens;
        tokens_ = t.batchCount != 0U ? t.batchCount : t.totalTokens;
        batchBegin_ = t.batchBegin;
        scoreStrideGroup_ = t.outputStrideGroup;
        scoreStrideToken_ = t.outputStrideToken;
        maxRegionLen_ = Min(t.seqK, static_cast<uint32_t>(t.outputStrideToken));
        topK_ = args.TopK();
        selectedStride_ = AlignUp(topK_ + 1U, 8U);
        regionSize_ = t.regionSize;
        numRequests_ = t.numRequests;
        cachedRequest_ = t.numRequests;
        usedCubeCores_ = t.usedCubeCores;
        scores_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.output));
        selectedIds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(args.gbsaIdx));
        counts_ = reinterpret_cast<__gm__ int32_t*>(args.counts);
        actualKvLengths_ = reinterpret_cast<__gm__ int32_t*>(args.actualKvLengths);
        cuSeqLens_ = reinterpret_cast<__gm__ int32_t*>(args.cuSeqLens);
        args.pipe->InitBuffer(ub_, SelectionWorkspace::kBytes);
        LocalTensor<uint8_t> base = ub_.Get<uint8_t>();
        score_ = base[SelectionWorkspace::kScore].ReinterpretCast<float>();
        index_ = base[SelectionWorkspace::kIndex].ReinterpretCast<uint32_t>();
        sortTmp_ = base[SelectionWorkspace::kSort].ReinterpretCast<float>();
        chunkSorted_ = base[SelectionWorkspace::kChunk].ReinterpretCast<float>();
        retained_ = base[SelectionWorkspace::kRetained].ReinterpretCast<float>();
        merge_ = base[SelectionWorkspace::kMerge].ReinterpretCast<float>();
        orderValues_ = base[SelectionWorkspace::kOrderValues].ReinterpretCast<float>();
        orderIndices_ = base[SelectionWorkspace::kOrderIds].ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void Process()
    {
        RowPartition partition;
        if (!PrepareRows(partition)) {
            return;
        }
        ProcessRows(partition);
    }

    __aicore__ inline void ProcessRequests(GM_ADDR plan)
    {
        if (plan == nullptr) {
            Process();
            return;
        }
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(plan));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm[0]);
        const uint32_t encoded = gm.GetValue(0U);
        preferFinalPrefix_ = (encoded & (1U << 31U)) != 0U;
        const uint32_t count = encoded & 0xffU;
        if (count == 0U) {
            Process();
            return;
        }
        const uint32_t worker = GetBlockIdx();
        const uint32_t group = worker / 4U;
        if (group < count) {
            const uint32_t requests = gm.GetValue(group / 2U + 1U) >> ((group % 2U) * 16U);
            ProcessRow((requests & 0xffU) * 4U + worker % 4U);
            const uint32_t second = (requests >> 8U) & 0xffU;
            if (second != 0xffU) {
                ProcessRow(second * 4U + worker % 4U);
            }
        }
        FinishGbsaWrites();
    }

private:
    struct RowPartition {
        uint64_t rows;
        uint32_t workerCount;
        uint32_t worker;
    };

    __aicore__ inline void ProcessRows(const RowPartition& partition)
    {
        const auto firstIds = orderIndices_;
        auto nextIds = firstIds;
        // Amortize the extra UB slice over two steady-state writes between fill and drain.
        constexpr uint32_t kMinimumPipelinedRows = 4U;
        const uint64_t lastRequiredRow =
            partition.worker + static_cast<uint64_t>(kMinimumPipelinedRows - 1U) * partition.workerCount;
        overlapGbsaStores_ =
            topK_ % 64U == 0U && 2U * selectedStride_ <= kMaxTopK + 8U && lastRequiredRow < partition.rows;
        if (overlapGbsaStores_) {
            nextIds = firstIds[selectedStride_];
        }
        for (uint64_t row = partition.worker; row < partition.rows; row += partition.workerCount) {
            ProcessRow(static_cast<uint32_t>(row));
            if (overlapGbsaStores_) {
                const auto written = orderIndices_;
                orderIndices_ = nextIds;
                nextIds = written;
            }
        }
        FinishGbsaWrites();
        orderIndices_ = firstIds;
    }

    __aicore__ inline void FinishGbsaWrites() const
    {
        if (gbsaStorePending_) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }

    // Each GBSA row occupies whole DMA units.
    __aicore__ inline bool PrepareRows(RowPartition& partition) const
    {
        if (topK_ == 0U || topK_ > kMaxTopK || groups_ == 0U || tokens_ == 0U || usedCubeCores_ == 0U) {
            return false;
        }
        partition.rows = static_cast<uint64_t>(groups_) * tokens_;
        partition.workerCount = usedCubeCores_ * GetTaskRation();
        partition.worker = GetBlockIdx();
        return partition.worker < partition.workerCount && partition.worker < partition.rows;
    }

    __aicore__ inline uint32_t FindRequest(uint32_t token) const
    {
        // 请求前缀和单调，异常输入由 Host 校验。
        if (numRequests_ <= 1U) {
            return 0U;
        }
        uint32_t lo = 0U;
        uint32_t hi = numRequests_;
        while (lo + 1U < hi) {
            const uint32_t mid = (lo + hi) / 2U;
            if (cuSeqLens_[mid] <= static_cast<int32_t>(token)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline uint32_t HistoryLength(uint32_t token) const
    {
        if (numRequests_ == 0U) {
            return 0U;
        }
        const uint32_t request = FindRequest(token);
        const int64_t requestStart = cuSeqLens_[request];
        const int64_t localToken = static_cast<int64_t>(token) - requestStart;
        // Share scoring's zero-based position derived from the effective KV length.
        if (cachedRequest_ != request) {
            const uint32_t requestEnd = static_cast<uint32_t>(cuSeqLens_[request + 1U]);
            cachedFirstPosition_ = IndexerRegionScorePaged::RequestFirstTokenPosition(
                actualKvLengths_[request], static_cast<uint32_t>(requestStart), requestEnd);
            cachedRequest_ = request;
        }
        const int64_t position = cachedFirstPosition_ + (localToken < 0 ? 0 : localToken);
        if (position <= 0 || regionSize_ == 0U) {
            cachedCurrentRegion_ =
                regionSize_ == 0U
                    ? 0
                    : static_cast<int32_t>(position / regionSize_ - (position < 0 && position % regionSize_ != 0));
            return 0U;
        }
        const uint64_t visible = static_cast<uint64_t>(position) / regionSize_;
        cachedCurrentRegion_ = static_cast<int32_t>(visible);
        const uint64_t candidates = visible;
        return candidates >= maxRegionLen_ ? maxRegionLen_ : static_cast<uint32_t>(candidates);
    }

    __aicore__ inline void SelectHistoryTopK(uint32_t group, uint32_t token, uint32_t history, uint32_t& retained)
    {
        if (topK_ <= kSmallHeapMaxTopK) {
            if (history > kRadixTile) {
                SelectHistoryTopKRadixHeapSmall(group, token, history, retained);
            } else if (history >= kSmallRadixMinElements) {
                SelectHistoryTopKRadix(group, token, history);
            } else {
                SelectHistoryTopKShortHeap(group, token, history, retained);
            }
            return;
        }
        if (history <= topK_) {
            SelectHistoryTopKShortRow(group, token, history);
            return;
        }
        bool nativeWindow = false;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
        nativeWindow = topK_ <= SelectionWorkspace::kJointExtra && history > kRadixTile;
#endif
        // IRS owns the row-length choice between independent TopK entries.
        if (history <= SparseTopK::kMaxElements && (!nativeWindow || topK_ <= kNativeTopK)) {
            SelectWholeRowPrefixTopK<WholeRowPrefixMode::Compact>(group, token, history);
            return;
        }
        if (history > SparseTopK::kMaxElements &&
            (topK_ <= kNativeTopK || (!nativeWindow && history > WidePrefixWorkspace::kMaxElements)) &&
            (topK_ <= kNativeTopK ? TryStreamTopK<StreamTopKWorkspace::kScan>(group, token, history)
                                  : TryStreamTopK<kRadixTile>(group, token, history))) {
            return;
        }
        if (!nativeWindow && history <= WidePrefixWorkspace::kMaxElements) {
            SelectWholeRowPrefixTopK<WholeRowPrefixMode::Wide>(group, token, history);
        } else {
            SelectHistoryTopKWindows(group, token, history);
        }
    }

    __aicore__ inline void Store(uint32_t row, uint32_t retained)
    {
        if (selectionOutput_ == SelectionOutput::ConsecutiveIds) {
            ArithProgression<int32_t>(orderIndices_.ReinterpretCast<int32_t>(), 0, 1, topK_);
        }
        const bool idsFromVector =
            selectionOutput_ == SelectionOutput::ConsecutiveIds || selectionOutput_ == SelectionOutput::AscendingIds;
        if (!idsFromVector) {
            SortIds(retained);
        }
        auto ids = orderIndices_.ReinterpretCast<int32_t>();
        const bool alignedTail = idsFromVector && topK_ % 64U == 0U;
        if (idsFromVector) {
            if (alignedTail) {
                Duplicate(ids[topK_], -1, selectedStride_ - topK_);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        StoreGbsa(row, ids, cachedCurrentRegion_, alignedTail);
    }

    __aicore__ inline void StoreGbsa(uint32_t row, LocalTensor<int32_t> ids, int32_t current, bool tailPadded)
    {
        uint32_t live = topK_;
        if (ids.GetValue(topK_ - 1U) == -1) {
            uint32_t begin = 0U;
            while (begin < live) {
                const uint32_t middle = begin + (live - begin) / 2U;
                if (ids.GetValue(middle) == -1) {
                    live = middle;
                } else {
                    begin = middle + 1U;
                }
            }
        }
        uint64_t globalRow = static_cast<uint64_t>(row) + batchBegin_;
        if (groups_ > 1U && tokens_ != totalTokens_) {
            globalRow += static_cast<uint64_t>(row / tokens_) * (totalTokens_ - tokens_);
        }
        if (!tailPadded) {
            for (uint32_t column = topK_; column < selectedStride_; ++column) {
                ids.SetValue(column, -1);
            }
        }
        ids.SetValue(live++, current);
        // The previous row used the other UB slice. Retire its DMA before
        // issuing the next write so that only one completion event is live.
        if (gbsaStorePending_) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams copy{1U, selectedStride_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(selectedIds_[globalRow * selectedStride_], ids, copy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        // Each row owns one int32; bypass DCache avoids sharing cached lines
        // between the AIVs that own adjacent rows.
        WriteGmBypassDCache(counts_ + globalRow, static_cast<int32_t>(live));
        if (overlapGbsaStores_) {
            gbsaStorePending_ = true;
        } else {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        selectionOutput_ = SelectionOutput::SelectedIds;
        const uint32_t group = row / tokens_;
        const uint32_t token = row - group * tokens_ + batchBegin_;
        const uint32_t history = HistoryLength(token);

        uint32_t retained = 0U;
        if (history != 0U) {
            SelectHistoryTopK(group, token, history, retained);
        }
        Store(row, retained);
    }

    uint32_t totalTokens_ = 0U;
    bool overlapGbsaStores_ = false;
    bool gbsaStorePending_ = false;
    uint32_t groups_ = 0U;
    uint32_t tokens_ = 0U;
    uint32_t maxRegionLen_ = 0U;
    uint32_t selectedStride_ = 0U;
    uint32_t regionSize_ = 0U;
    uint32_t numRequests_ = 0U;
    uint32_t usedCubeCores_ = 0U;
    GlobalTensor<int32_t> selectedIds_;
    __gm__ int32_t* counts_ = nullptr;
    __gm__ int32_t* actualKvLengths_ = nullptr;
    __gm__ int32_t* cuSeqLens_ = nullptr;
    mutable uint32_t cachedRequest_ = 0U;
    mutable int64_t cachedFirstPosition_ = 0;
    mutable int32_t cachedCurrentRegion_ = 0;
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
// Shares Selector state and general selection primitives.

struct IdCompactBatchPolicy {
    static constexpr uint32_t kUnderKBatchCapacity = 4U;
    static constexpr uint32_t kUnderKSlotElements = kNativeTopK;
    struct UnderKBatchRow {
        uint64_t scoreOffset;
        uint32_t row;
        uint32_t history;
        int32_t currentRegion;
    };
    struct UnderKBatch {
        UnderKBatchRow rows[kUnderKBatchCapacity];
        uint32_t count;
        uint32_t group;
        uint32_t request;
    };
    static_assert(sizeof(UnderKBatch) <= 128U, "underK descriptors exceed frozen budget");

    __aicore__ static inline void Process(Selector& selector)
    {
        Selector::RowPartition partition;
        if (!selector.PrepareRows(partition)) {
            return;
        }
        const uint64_t ownedRows = 1U + (partition.rows - 1U - partition.worker) / partition.workerCount;
        const uint32_t savedRequest = selector.cachedRequest_;
        const int64_t savedFirstPosition = selector.cachedFirstPosition_;
        bool allLegacy = false;
        if (selector.batchBegin_ == 0U && selector.tokens_ == selector.totalTokens_ && selector.numRequests_ != 0U &&
            static_cast<uint64_t>(selector.numRequests_) < ownedRows) {
            bool complete = true;
            bool hasRows = false;
            uint32_t previousEnd = 0U;
            for (uint32_t request = 0U; request < selector.numRequests_; ++request) {
                const int32_t requestBegin = selector.cuSeqLens_[request];
                const int32_t requestEnd = selector.cuSeqLens_[request + 1U];
                if (requestBegin < 0 || requestEnd < requestBegin ||
                    static_cast<uint32_t>(requestBegin) != previousEnd ||
                    static_cast<uint32_t>(requestEnd) > selector.tokens_) {
                    complete = false;
                    break;
                }
                previousEnd = static_cast<uint32_t>(requestEnd);
                if (requestBegin == requestEnd) {
                    continue;
                }
                hasRows = true;
                // Every later history in this request is at least its first history.
                if (selector.HistoryLength(static_cast<uint32_t>(requestBegin)) <= selector.topK_) {
                    complete = false;
                    break;
                }
            }
            allLegacy = complete && hasRows && previousEnd == selector.tokens_;
        }
        selector.cachedRequest_ = savedRequest;
        selector.cachedFirstPosition_ = savedFirstPosition;
        if (allLegacy) {
            selector.ProcessRows(partition);
            return;
        }
        UnderKBatch batch{};
        for (uint64_t row = partition.worker; row < partition.rows; row += partition.workerCount) {
            const uint32_t group = static_cast<uint32_t>(row) / selector.tokens_;
            const uint32_t token = static_cast<uint32_t>(row) - group * selector.tokens_ + selector.batchBegin_;
            const uint32_t request = selector.FindRequest(token);
            const uint32_t history = selector.HistoryLength(token);
            if (batch.count != 0U && (batch.group != group || batch.request != request || history > selector.topK_)) {
                Flush(selector, batch);
            }
            if (history > selector.topK_) {
                selector.ProcessRow(static_cast<uint32_t>(row));
                continue;
            }
            batch.group = group;
            batch.request = request;
            batch.rows[batch.count++] = {selector.ScoreOffset(group, token), static_cast<uint32_t>(row), history,
                                         selector.cachedCurrentRegion_};
            if (batch.count == kUnderKBatchCapacity) {
                Flush(selector, batch);
            }
        }
        Flush(selector, batch);
        selector.FinishGbsaWrites();
    }

    __aicore__ static inline void Flush(Selector& selector, UnderKBatch& batch)
    {
        if (batch.count == 0U) {
            return;
        }
        LocalTensor<uint8_t> base = selector.ub_.Get<uint8_t>();
        const uint32_t idSlotElements = kUnderKSlotElements + 8U;
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            const uint32_t history = batch.rows[slot].history;
            if (history != 0U) {
                LocalTensor<float> scores = base[SelectionWorkspace::kSort + slot * kUnderKSlotElements * sizeof(float)]
                                                .ReinterpretCast<float>();
                DataCopyExtParams copy{1U, static_cast<uint32_t>(history * sizeof(float)), 0U, 0U, 0U};
                DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
                DataCopyPad(scores, selector.scores_[batch.rows[slot].scoreOffset], copy, pad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            LocalTensor<uint32_t> ids = base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)]
                                            .ReinterpretCast<uint32_t>();
            Duplicate(ids, 0xffffffffU, idSlotElements);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            if (batch.rows[slot].history != 0U) {
                CompactValidIds<float>(
                    reinterpret_cast<__ubuf__ uint32_t*>(
                        base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(
                        base[SelectionWorkspace::kSort + slot * kUnderKSlotElements * sizeof(float)].GetPhyAddr()),
                    batch.rows[slot].history, kInvalidScore);
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            LocalTensor<int32_t> ids = base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)]
                                           .ReinterpretCast<int32_t>();
            selector.StoreGbsa(batch.rows[slot].row, ids, batch.rows[slot].currentRegion, true);
        }
        batch.count = 0U;
    }
};

template <class Arguments>
__aicore__ __attribute__((noinline)) static void RunIdCompactBatch(const Arguments& arguments)
{
    if ASCEND_IS_AIC {
        return;
    }
    Selector selector;
    selector.Init(arguments);
    IdCompactBatchPolicy::Process(selector);
}

#endif

// 评分与寻址资源释放并全核同步后，运行独立 AIV 选择流水。
template <class Arguments>
__aicore__ inline void Run(const Arguments& arguments)
{
    if ASCEND_IS_AIC {
        return;
    }
    Selector selector;
    selector.Init(arguments);
    selector.ProcessRequests(arguments.requestPlan);
}

}  // namespace FusedSelect
}  // namespace IndexerRegionScore

#endif  // 头文件保护结束。
