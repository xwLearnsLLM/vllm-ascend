// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Shared resident Cube stage, expanded in each existing scheduling namespace.
#if IRS_PAGE_DMA_STAGES
#if IRS_PACKED_KEY_STAGES
template <uint32_t KeySlots, uint32_t QueryPanelTokens>
class CubeStages {
    static_assert(KeySlots == 3U && kSlots == 2U);
    static_assert(QueryPanelTokens * kHeadCount % 16U == 0U);
    static_assert(kSlots * QueryPanelTokens * kHeadCount * kDimension +
        KeySlots * kPagedKeyL1Bytes <= Catlass::Arch::Ascend950::L1_SIZE);
    static constexpr uint32_t kQueryRows = QueryPanelTokens;
#else
class CubeStages {
    static constexpr uint32_t kQueryRows = kQueryBand;
    static constexpr bool BalancedRows = true;
#endif
#elif IRS_ADAPTIVE_RESIDENT_STAGES
template <Residency Mode, class KeyAdapter = Key>
class CubeStages {
    static constexpr uint32_t kQueryRows = Mode == Residency::Key ? 2U * kQueryBand :
        (Mode == Residency::Rotate ? kRowsPerCube : kQueryBand);
    static constexpr uint32_t kQuerySlots = Mode == Residency::Key ? 1U : kSlots;
    static_assert((kQuerySlots * kQueryRows * kHeadCount + kSlots * kMacroColumns) *
        kDimension * kQkElementBytes <= 512U * 1024U);

#else
template <bool BalancedRows = false>
class CubeStages {
    static constexpr uint32_t kQueryRows = kQueryBand;
#endif
#if IRS_ADAPTIVE_RESIDENT_STAGES
    static constexpr uint32_t kElementBytes = kQkElementBytes;
    static constexpr uint32_t kLocalOperandSlots = kOperandSlots;
#else
    static constexpr uint32_t kQuerySlots = kSlots;
    static constexpr uint32_t kElementBytes = 1U;
    static constexpr uint32_t kLocalOperandSlots = kSlots;
#endif
    using Coord = WorkCoord;
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

#if IRS_PAGE_DMA_STAGES || IRS_ADAPTIVE_RESIDENT_STAGES
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu)
#else
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu, bool descriptors)
#endif
    {
        SetMMRowMajor();
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(q));
        pipe_->InitBuffer(qL1_, kQuerySlots * kQueryRows * kHeadCount * kDimension * kElementBytes);
        pipe_->InitBuffer(qL0_, kLocalOperandSlots * kL0Rows * kDimension * kElementBytes);
        pipe_->InitBuffer(kL0_, kLocalOperandSlots * kColumns * kDimension * kElementBytes);
        pipe_->InitBuffer(cL0_, kSlots * kL0Rows * kColumns * sizeof(float));
        for (uint32_t i = 0U; i < kSlots; ++i) {
#if IRS_PACKED_KEY_STAGES
            pipe_->InitBuffer(result_[i], kDecodeRows * kHeadCount * kColumns * sizeof(float));
#else
            pipe_->InitBuffer(result_[i], kL0Rows * kColumns * sizeof(float));
#endif
            operandFree_[i] = pipe_->AllocEventID<HardEvent::M_MTE1>();
            resultFree_[i] = pipe_->AllocEventID<HardEvent::FIX_M>();
            SetFlag<HardEvent::M_MTE1>(operandFree_[i]);
            SetFlag<HardEvent::FIX_M>(resultFree_[i]);
            queryReady_[i] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            queryFree_[i] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[i]);
#if IRS_PAGE_DMA_STAGES
            // Retain the Page DMA event allocation order even without lookahead.
            lookaheadReady_[i] = pipe_->AllocEventID<HardEvent::MTE1_M>();
#endif
        }
        operandsReady_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        cubeReady_ = pipe_->AllocEventID<HardEvent::M_FIX>();
        key_.Init(k, table, cu, &t_, pipe_);
#if !IRS_PAGE_DMA_STAGES && !IRS_ADAPTIVE_RESIDENT_STAGES
        pageDmaEnabled_ = descriptors;
#endif
    }

    __aicore__ inline void PrepareBand(const Coord &work)
    {
#if !IRS_PAGE_DMA_STAGES && IRS_QUERY_RESIDENT_GUARDED
        bandVisible_ = ResidentVisible(t_, work.band.firstPosition +
            work.band.endQuery - work.band.firstQuery - 1U);
#endif
#if IRS_PAGE_DMA_STAGES
        decodeWork_ = work;
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        descriptorBegin_ = work.firstMacro + 1U;
        descriptorEnd_ = fullEnd - work.firstMacro > 1U ? fullEnd : descriptorBegin_;
        dualDecode_ = descriptorEnd_ > descriptorBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
#endif
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
#if IRS_PAGE_DMA_STAGES
        preparedMacro_ = work.firstMacro;
#endif
    }

    __aicore__ inline void BeginMacro(const Coord &work, uint32_t macro, uint32_t extent)
    {
#if IRS_PACKED_KEY_STAGES
        keySlot_ = (macro - work.firstMacro) % KeySlots;
#else
        keySlot_ = (macro - work.firstMacro) % kSlots;
#endif
        lastMacro_ = macro + 1U == work.endMacro;
#if IRS_PAGE_DMA_STAGES
#if IRS_PACKED_KEY_STAGES
        pendingKeyPrefetch_ = !lastMacro_ &&
            preparedMacro_ < PagedMin(work.endMacro - 1U, macro + KeySlots - 1U);
#else
        pendingKeyPrefetch_ = !lastMacro_ && preparedMacro_ < macro + 1U;
        if (pendingKeyPrefetch_ && work.band.endQuery - work.band.firstQuery != kDecodeRows) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = macro + 1U;
            pendingKeyPrefetch_ = false;
        }
#endif
#else
        if (!lastMacro_) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
        }
#endif
#if IRS_ADAPTIVE_RESIDENT_STAGES
        if constexpr (Mode == Residency::Rotate) {
            if (pendingPanel_ == kSlots) {
                IssueQueryPanel(work.band, work.band.firstQuery, keySlot_);
            }
        }
#endif
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryRows * kQueryRows;
        if (activePanel_ < kSlots && panels_[activePanel_].base == base) {
            return;
        }
        if (activePanel_ < kSlots) {
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
            activePanel_ = kSlots;
        }
        if (pendingPanel_ < kSlots && panels_[pendingPanel_].base != base) {
            DrainSpeculativePanel();
        }
        if (pendingPanel_ == kSlots) {
            IssueQueryPanel(band, base, 0U);
        }
        activePanel_ = pendingPanel_;
        pendingPanel_ = kSlots;
        WaitFlag<HardEvent::MTE2_MTE1>(queryReady_[activePanel_]);
#if IRS_ADAPTIVE_RESIDENT_STAGES
        if constexpr (Mode != Residency::Key) {
#endif
            const uint32_t next = base + kQueryRows;
            if (next < band.endQuery) {
                IssueQueryPanel(band, next, 1U - activePanel_);
            } else
#if IRS_ADAPTIVE_RESIDENT_STAGES
            if constexpr (Mode == Residency::Query)
#endif
            {
                if (base != band.firstQuery && !lastMacro_) {
                    IssueQueryPanel(band, band.firstQuery, 1U - activePanel_);
                }
            }
#if IRS_ADAPTIVE_RESIDENT_STAGES
        }
#endif
    }

    __aicore__ inline void Step(const Band &, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        const uint32_t operandSlot = slot % kLocalOperandSlots;
        const uint32_t m = PagedAlignUp(tile.rows * kHeadCount, 16U);
        const uint32_t n = PagedAlignUp(tile.columns, 16U);
        auto a = qL0_.Get<QkInputType>();
        auto bOperand = kL0_.Get<QkInputType>();
        auto c = cL0_.Get<float>();
        WaitFlag<HardEvent::M_MTE1>(operandFree_[operandSlot]);
        const auto &panel = panels_[activePanel_];
        LoadNz(a[operandSlot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryRows * kHeadCount * kDimension],
            (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
        LoadNz(bOperand[operandSlot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
            tile.key - keyBase_, keyRows_, n);
        SetFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::FIX_M>(resultFree_[slot]);
        using Operand = Catlass::Gemm::GemmType<QkInputType, Catlass::layout::RowMajor>;
        using TileMmad = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::Ascend950, Operand, Operand, void>;
        TileMmad{}(c[slot * kL0Rows * kColumns], a[operandSlot * kL0Rows * kDimension],
            bOperand[operandSlot * kColumns * kDimension], m, n, kDimension);
        SetFlag<HardEvent::M_MTE1>(operandFree_[operandSlot]);
        SetFlag<HardEvent::M_FIX>(cubeReady_);
        WaitFlag<HardEvent::M_FIX>(cubeReady_);
#if IRS_ADAPTIVE_RESIDENT_STAGES
        if (UseDualFix(tile)) {
            ResidentScoreOps::PublishScore<Sync, true>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else {
            MmadBlock::PublishPartitionedCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        }
#else
#if IRS_PAGE_DMA_STAGES
        const bool dualDecode = dualDecode_;
#else
        constexpr bool dualDecode = false;
#endif
#if !IRS_PACKED_KEY_STAGES
        if (BalancedRows && !dualDecode && !UseDualFix(tile)) {
#if IRS_PAGE_DMA_STAGES || IRS_QUERY_RESIDENT_GUARDED
            MmadBlock::PublishPartitionedCubeResult<true>(kHeadCount, c, result_[slot].Get<float>(),
#else
            MmadBlock::PublishPartitionedCubeResult(kHeadCount, c, result_[slot].Get<float>(),
#endif
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        } else
#endif
        if (tile.rows <= kRowsPerVec && !dualDecode) {
            ResidentScoreOps::PublishScore<Sync, false>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else if (dualDecode || UseDualFix(tile)) {
            ResidentScoreOps::PublishScore<Sync, true>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else {
            MmadBlock::PublishCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, tile.columns, slot);
        }
#endif
#if IRS_PAGE_DMA_STAGES
        if (pendingKeyPrefetch_) {
#if IRS_PACKED_KEY_STAGES
            const uint32_t macro = keyBase_ / kMacroColumns;
            const uint32_t lastPrefetch = PagedMin(decodeWork_.endMacro - 1U, macro + KeySlots - 1U);
            for (uint32_t next = preparedMacro_ + 1U; next <= lastPrefetch; ++next) {
                PrepareKey(decodeWork_, next, (next - decodeWork_.firstMacro) % KeySlots);
            }
            preparedMacro_ = lastPrefetch;
#else
            const uint32_t nextMacro = keyBase_ / kMacroColumns + 1U;
            PrepareKey(decodeWork_, nextMacro, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = nextMacro;
#endif
            pendingKeyPrefetch_ = false;
        }
#endif
    }

    __aicore__ inline void EndMacro()
    {
        key_.ReleaseKeyMacroSlot(keySlot_);
#if IRS_ADAPTIVE_RESIDENT_STAGES
        if constexpr (Mode == Residency::Rotate) {
            if (activePanel_ < kSlots) {
                SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
                activePanel_ = kSlots;
            }
        }
#endif
    }

    __aicore__ inline void FinishBand()
    {
        if (activePanel_ < kSlots) {
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
            activePanel_ = kSlots;
        }
        if (pendingPanel_ < kSlots) {
            DrainSpeculativePanel();
        }
    }

    __aicore__ inline void Finish()
    {
        key_.Release();
        for (uint32_t i = 0U; i < kSlots; ++i) {
            Sync::AicWaitCubeReady(i);
            WaitFlag<HardEvent::M_MTE1>(operandFree_[i]);
            WaitFlag<HardEvent::FIX_M>(resultFree_[i]);
            pipe_->ReleaseEventID<HardEvent::M_MTE1>(operandFree_[i]);
            pipe_->ReleaseEventID<HardEvent::FIX_M>(resultFree_[i]);
#if IRS_PAGE_DMA_STAGES
            pipe_->ReleaseEventID<HardEvent::MTE1_M>(lookaheadReady_[i]);
#endif
            WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(queryReady_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(queryFree_[i]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE1_M>(operandsReady_);
        pipe_->ReleaseEventID<HardEvent::M_FIX>(cubeReady_);
        SetMMColumnMajor();
    }

private:
    struct QueryPanel {
        uint32_t base;
        uint32_t paddedRows;
    };

    __aicore__ inline void IssueQueryPanel(const Band &band, uint32_t base, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[slot]);
        const uint32_t rows = PagedMin(kQueryRows, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryRows * kHeadCount * kDimension],
            query_[static_cast<uint64_t>(base) * t_.qStrideToken], rows, kDimension,
            panels_[slot].paddedRows);
        SetFlag<HardEvent::MTE2_MTE1>(queryReady_[slot]);
        pendingPanel_ = slot;
    }

    __aicore__ inline void DrainSpeculativePanel()
    {
        WaitFlag<HardEvent::MTE2_MTE1>(queryReady_[pendingPanel_]);
        SetFlag<HardEvent::MTE1_MTE2>(queryFree_[pendingPanel_]);
        pendingPanel_ = kSlots;
    }

    __aicore__ inline void PrepareKey(const Coord &work, uint32_t macro, uint32_t slot)
    {
#if !IRS_PAGE_DMA_STAGES && IRS_QUERY_RESIDENT_GUARDED
        const uint32_t count = PagedMin(kMacroColumns, bandVisible_ - macro * kMacroColumns);
#else
        const uint32_t count = Extent(t_, work.band, macro);
#endif
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
#if IRS_ADAPTIVE_RESIDENT_STAGES
            PagedAlignUp(count, 16U));
#elif IRS_PAGE_DMA_STAGES
            PagedAlignUp(count, 16U), macro >= descriptorBegin_ && macro < descriptorEnd_ &&
#if IRS_PACKED_KEY_STAGES
                PagedAlignUp(count, t_.summariesPerPage) == kMacroColumns ?
#else
                count == kMacroColumns ?
#endif
                &pageDmaSequence_ : nullptr);
#else
            PagedAlignUp(count, 16U), pageDmaEnabled_ ? &pageDmaSequence_ : nullptr);
#endif
    }

    const PagedTilingData &t_;
    TPipe *pipe_;
#if IRS_ADAPTIVE_RESIDENT_STAGES
    KeyAdapter key_;
#elif IRS_PACKED_KEY_STAGES
    ScalarPagedKeyResidentBringup<false, true, false, true, KeySlots, true> key_;
#else
    Key key_;
#endif
    GlobalTensor<QkInputType> query_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A2> qL0_;
    TBuf<TPosition::B2> kL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TEventID operandFree_[kSlots];
#if IRS_PAGE_DMA_STAGES
    TEventID lookaheadReady_[kSlots];
#endif
    TEventID resultFree_[kSlots];
    TEventID queryReady_[kSlots], queryFree_[kSlots], operandsReady_, cubeReady_;
    uint32_t sequence_ = 0U;
    QueryPanel panels_[kSlots];
    uint32_t activePanel_ = kSlots;
    uint32_t pendingPanel_ = kSlots;
    bool lastMacro_ = false;
    uint32_t keySlot_ = 0U;
    uint32_t keyRows_ = 0U;
    uint32_t keyBase_ = 0U;
#if IRS_PAGE_DMA_STAGES
    uint32_t pageDmaSequence_ = 0U;
    Tasks::Coord decodeWork_;
    uint32_t preparedMacro_ = 0U;
    bool dualDecode_ = false;
    bool pendingKeyPrefetch_ = false;
    uint32_t descriptorBegin_ = 0U;
    uint32_t descriptorEnd_ = 0U;
#elif !IRS_ADAPTIVE_RESIDENT_STAGES
    uint32_t pageDmaSequence_ = 0U;
#if IRS_QUERY_RESIDENT_GUARDED
    uint32_t bandVisible_ = 0U;
#endif
    bool pageDmaEnabled_ = false;
#endif
};
