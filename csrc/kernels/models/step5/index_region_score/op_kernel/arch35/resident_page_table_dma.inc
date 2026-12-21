// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Shared page-table DMA and descriptor encoding. Packed Key also stages its local half.
class PageDmaProducer {
public:
    __aicore__ inline PageDmaProducer(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

#if IRS_SPLIT_KEY_PAGE_DMA
    __aicore__ inline void Init(GM_ADDR table, GM_ADDR key)
#else
    __aicore__ inline void Init(GM_ADDR table)
#endif
    {
#if IRS_SPLIT_KEY_PAGE_DMA
        pipe_->InitBuffer(keyHalf_, 256U * 256U);
        pipe_->InitBuffer(keyNz_, 2U * kKeyNzPanelBytes);
        key_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(key));
        keyHalfReady_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        keyNzReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        keyHalfFree_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(kSplitKeyAddressesReady);
        // Scale in 256-byte units only when all valid offsets fit uint32_t.
        const uint64_t scale = t_.cacheStridePage / 256U;
        vectorOffsets_ = t_.cacheStridePage % 256U == 0U && scale != 0U &&
            scale <= UINT32_MAX && t_.numPhysicalPages != 0U &&
            t_.numPhysicalPages - 1U <= UINT32_MAX / scale;
        pipe_->InitBuffer(tableBuffer_, 256U);
        pipe_->InitBuffer(pageOffsets_, 128U);
        pipe_->InitBuffer(pageInvalid_, 64U);
        if (vectorOffsets_) {
            pageVectorReady_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
            pageVectorDone_ = pipe_->AllocEventID<HardEvent::V_S>();
        }
#else
        pipe_->InitBuffer(tableBuffer_, 128U);
#endif
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
        pageReady_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
    }

#if IRS_SPLIT_KEY_PAGE_DMA
    __aicore__ inline void BeginBand(uint32_t firstMacro)
    {
        bandFirstMacro_ = firstMacro;
    }
#endif

    __aicore__ inline void IssuePageTable(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        if ((ordinal & 1U) != GetSubBlockIdx()) {
            return;
        }
        pendingOrdinal_ = ordinal;
#if IRS_SPLIT_KEY_PAGE_DMA
        pendingKeySlot_ = (macro - bandFirstMacro_) % 3U;
#endif
        pagePending_ = true;
        const uint64_t firstPage = static_cast<uint64_t>(macro) * 32U;
        pendingFallback_ = request >= t_.numRequests || firstPage > t_.pageCols ||
            32U > t_.pageCols - firstPage;
        if (pendingFallback_) {
            return;
        }
        const uint64_t index = static_cast<uint64_t>(request) * t_.blockTableStrideRequest + firstPage;
        DataCopy(tableBuffer_.Get<int32_t>(), meta_[index], 32U);
#if IRS_SPLIT_KEY_PAGE_DMA
        if (vectorOffsets_) {
            SetFlag<HardEvent::MTE2_V>(pageVectorReady_);
            WaitFlag<HardEvent::MTE2_V>(pageVectorReady_);
            asc_vf_call<PreparePageOffsets>(
                reinterpret_cast<__ubuf__ uint32_t *>(pageOffsets_.Get<uint32_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t *>(pageInvalid_.Get<uint32_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t *>(tableBuffer_.Get<int32_t>().GetPhyAddr()),
                static_cast<uint32_t>(t_.cacheStridePage / 256U), t_.numPhysicalPages);
            SetFlag<HardEvent::V_S>(pageVectorDone_);
            return;
        }
#endif
        SetFlag<HardEvent::MTE2_S>(pageReady_);
    }

    __aicore__ inline void ResolvePageTable()
    {
        if (!pagePending_) {
            return;
        }
        if (!pendingFallback_) {
#if IRS_SPLIT_KEY_PAGE_DMA
            if (vectorOffsets_) {
                WaitFlag<HardEvent::V_S>(pageVectorDone_);
            } else
#endif
            {
                WaitFlag<HardEvent::MTE2_S>(pageReady_);
            }
        }
        pagePending_ = false;
        if (produced_ >= kPageDmaDepth / 2U) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
        }
        ++produced_;
        auto local = tableBuffer_.Get<int32_t>();
        const auto *page = reinterpret_cast<__ubuf__ const int32_t *>(local.GetPhyAddr());
        auto *msg = PageDmaRing() + pendingOrdinal_ % kPageDmaDepth;
        if (pendingFallback_) {
            msg->count = 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
#if IRS_SPLIT_KEY_PAGE_DMA
            halfPending_ = true;
            halfValid_ = false;
            return;
        }
        bool valid = vectorOffsets_ ? pageInvalid_.Get<uint32_t>().GetValue(0U) == 0U : true;
        if (!vectorOffsets_) {
            for (uint32_t index = 0U; index < 32U; ++index) {
                valid = valid && static_cast<uint32_t>(page[index]) < t_.numPhysicalPages;
            }
        }
        if (!valid) {
            msg->count = 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
            halfPending_ = true;
            halfValid_ = false;
            return;
        }
        constexpr uint32_t aicPages = 16U;
#else
            return;
        }
        constexpr uint32_t aicPages = 32U;
#endif
        uint32_t count = 0U;
        uint32_t i = 0U;
        for (; i < aicPages;) {
            const uint32_t current = static_cast<uint32_t>(page[i]);
            if (current >= t_.numPhysicalPages) {
                break;
            }
            uint32_t matrices = 1U;
            uint64_t sourceStride = 0U;
            if (i + 1U < aicPages) {
                const uint32_t next = static_cast<uint32_t>(page[i + 1U]);
                if (next > current && next < t_.numPhysicalPages) {
                    const uint32_t delta = next - current;
#if IRS_SPLIT_KEY_PAGE_DMA
                    sourceStride = vectorOffsets_ ? PageOffset(page, i + 1U) - PageOffset(page, i) :
                        static_cast<uint64_t>(delta) * t_.cacheStridePage;
#else
                    sourceStride = static_cast<uint64_t>(delta) * t_.cacheStridePage;
#endif
                    matrices = 2U;
                    while (i + matrices < aicPages) {
                        const uint32_t following = static_cast<uint32_t>(page[i + matrices]);
                        const uint32_t previous = static_cast<uint32_t>(page[i + matrices - 1U]);
                        if (following >= t_.numPhysicalPages || following <= previous ||
                            following - previous != delta) {
                            break;
                        }
                        ++matrices;
                    }
                }
            }
            const uint64_t header =
#if IRS_SPLIT_KEY_PAGE_DMA
                PageOffset(page, i) |
#else
                static_cast<uint64_t>(current) * t_.cacheStridePage |
#endif
                (static_cast<uint64_t>(i) << 40U) | (static_cast<uint64_t>(matrices - 1U) << 45U);
            msg->packed[count][0] = header;
            msg->packed[count][1] = sourceStride;
            ++count;
            i += matrices;
        }
#if IRS_SPLIT_KEY_PAGE_DMA
        msg->count = i == aicPages ? count : 0U;
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
        WaitFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
        auto bytes = keyHalf_.Get<uint8_t>();
        if (vectorOffsets_ && pageInvalid_.Get<uint32_t>().GetValue(8U) == 0U) {
            const DataCopyExtParams single{1U, 16U * 256U, 0U, 0U, 0U};
#pragma unroll
            for (uint32_t index = 16U; index < 32U; ++index) {
                DataCopyPad(bytes[(index - 16U) * 16U * 256U], key_[PageOffset(page, index)],
                    single, DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
            }
        } else {
            uint32_t index = 16U;
            while (index < 32U) {
                const uint32_t pageId = static_cast<uint32_t>(page[index]);
                uint32_t run = 1U;
                while (index + run < 32U &&
                       static_cast<uint32_t>(page[index + run]) == pageId + run) {
                    ++run;
                }
                const uint64_t offset = PageOffset(page, index);
                const DataCopyExtParams params{static_cast<uint16_t>(run), 16U * 256U,
                    static_cast<uint32_t>(t_.cacheStridePage - 16U * 256U), 0U, 0U};
                DataCopyPad(bytes[(index - 16U) * 16U * 256U], key_[offset], params,
                    DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
                index += run;
            }
        }
        SetFlag<HardEvent::MTE2_V>(keyHalfReady_);
        halfPending_ = true;
        halfValid_ = true;
#else
        msg->count = i == 32U ? count : 0U;
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
#endif
    }

    __aicore__ inline void Produce(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        IssuePageTable(request, macro, ordinal);
        ResolvePageTable();
    }

#if IRS_SPLIT_KEY_PAGE_DMA
    __aicore__ inline void FlushKeyHalf()
    {
        if (!halfPending_) {
            return;
        }
        if (halfValid_) {
            constexpr uint32_t ndPanelBytes = kKeyNzRows * kDimension;
            WaitFlag<HardEvent::MTE2_V>(keyHalfReady_);
            auto *nd = reinterpret_cast<__ubuf__ uint16_t *>(keyHalf_.Get<uint16_t>().GetPhyAddr());
            auto *nz = reinterpret_cast<__ubuf__ uint16_t *>(keyNz_.Get<uint16_t>().GetPhyAddr());
            for (uint32_t panel = 0U; panel < 2U; ++panel) {
                asc_vf_call<PackKeyNz128>(nz + panel * kKeyNzPanelBytes / sizeof(uint16_t),
                    nd + panel * ndPanelBytes / sizeof(uint16_t));
            }
            SetFlag<HardEvent::V_MTE3>(keyNzReady_);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(kSplitKeySlotFree);
            WaitFlag<HardEvent::V_MTE3>(keyNzReady_);
            const uint64_t destination = SplitKeyAddresses()[pendingKeySlot_].value;
            auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(destination + 256U * kKeyNzC0Bytes);
            auto *src = reinterpret_cast<__ubuf__ uint8_t *>(nz);
            for (uint32_t panel = 0U; panel < 2U; ++panel) {
                AscendC::CopyUbufToCbuf(dst + panel * kKeyNzRows * kKeyNzC0Bytes,
                    src + panel * kKeyNzPanelBytes, kKeyNzFragments, kKeyNzRows,
                    kKeyNzPitch - kKeyNzRows, kMacroColumns - kKeyNzRows);
            }
            SetFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
        } else {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(kSplitKeySlotFree);
        }
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(kSplitKeyReady);
        halfPending_ = false;
    }

    __aicore__ inline void Finish()
    {
        FlushKeyHalf();
        WaitFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(keyHalfReady_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(keyNzReady_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(keyHalfFree_);
        if (vectorOffsets_) {
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(pageVectorReady_);
            pipe_->ReleaseEventID<HardEvent::V_S>(pageVectorDone_);
        }
#else
    __aicore__ inline void Finish()
    {
#endif
        for (uint32_t i = 0U; i < PagedMin(kPageDmaDepth / 2U, produced_); ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(pageReady_);
    }

private:
    const PagedTilingData &t_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> tableBuffer_;
#if IRS_SPLIT_KEY_PAGE_DMA
    __aicore__ inline uint64_t PageOffset(__ubuf__ const int32_t *page, uint32_t index)
    {
        return vectorOffsets_ ? static_cast<uint64_t>(pageOffsets_.Get<uint32_t>().GetValue(index)) << 8U :
            static_cast<uint64_t>(static_cast<uint32_t>(page[index])) * t_.cacheStridePage;
    }
    TBuf<TPosition::VECCALC> pageOffsets_, pageInvalid_;
    TEventID pageVectorReady_, pageVectorDone_;
    bool vectorOffsets_ = false;
    TBuf<TPosition::VECCALC> keyHalf_, keyNz_;
    GlobalTensor<uint8_t> key_;
    TEventID keyHalfReady_, keyNzReady_, keyHalfFree_;
    uint32_t bandFirstMacro_ = 0U;
    uint32_t pendingKeySlot_ = 0U;
    bool halfPending_ = false;
    bool halfValid_ = false;
#endif
    GlobalTensor<int32_t> meta_;
    TEventID pageReady_;
    uint32_t produced_ = 0U;
    uint32_t pendingOrdinal_ = 0U;
    bool pagePending_ = false;
    bool pendingFallback_ = false;
};
