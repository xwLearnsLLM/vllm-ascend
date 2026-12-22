// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP
#define INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP

#include <cstdint>
#include "kernel_operator.h"
#include "../../../include/arch35/tiling_data_def.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/ascend950/copy_gm_to_l1.hpp"

namespace IndexerRegionScorePaged {

using namespace AscendC;

// SDK emits one native kernel variant per query dtype. Q and K share this type.
#if defined(DTYPE_QUERY)
using QkInputType = DTYPE_QUERY;
#else
using QkInputType = fp8_e4m3fn_t;
#endif
constexpr uint32_t kQkElementBytes = sizeof(QkInputType);
__aicore__ inline uint32_t QkInputDim(const PagedTilingData& data)
{
    if constexpr (kQkElementBytes == 1U) {
        return 256U;
    }
    return data.proxyDim;
}

constexpr uint32_t kPagedKeyMacro = kQkElementBytes == 1U ? 512U : 256U;
constexpr uint32_t kPagedMaxPagesPerMacro = kPagedKeyMacro;  // 页大小 S 至少为 1
constexpr uint32_t kPagedProxyDim = 256U;
constexpr uint32_t kPagedInputC0 = 32U / kQkElementBytes;
constexpr uint32_t kPagedNAlignment = 16U;
constexpr uint32_t kPagedKeyL1Bytes = kPagedKeyMacro * kPagedProxyDim * kQkElementBytes;
constexpr uint32_t kPagedKeyL1Slots = 2U;

__aicore__ __attribute__((always_inline)) inline void LoadNz(LocalTensor<QkInputType> dst, LocalTensor<QkInputType> src,
                                                             uint32_t rowStart, uint32_t pitch, uint32_t rows,
                                                             uint32_t dim = kPagedProxyDim)
{
    LoadData2DParamsV2 params;
    params.mStartPosition = rowStart / 16U;
    params.kStartPosition = 0U;
    params.mStep = rows / 16U;
    params.kStep = dim / kPagedInputC0;
    params.srcStride = pitch / 16U;
    params.dstStride = rows / 16U;
    params.ifTranspose = false;
    LoadData(dst, src, params);
}

// 两种适配器共享 L1 双槽与事件生命周期，仅地址准备和请求范围不同。
template <uint32_t KeySlots = kPagedKeyL1Slots>
class KeyResidentAdapterStorage {
protected:
    enum KeySlotState : uint8_t {
        kKeySlotFree = 0U,
        kKeySlotReady = 1U,
        kKeySlotConsumed = 2U,
        // Release 已耗尽最后的空闲许可，该状态不可复用。
        kKeySlotDrained = 3U,
    };

public:
    __aicore__ inline void Release()
    {
        if ASCEND_IS_AIC {
            DrainKeyMacroSlots();
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(keyReady_[slot]);
                pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(keyFree_[slot]);
            }
        }
    }

    __aicore__ inline void WaitKeyMacroReady(uint32_t slot)
    {
        if (slot >= KeySlots || keySlotState_[slot] != kKeySlotReady) {
            return;
        }
        WaitFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotConsumed;
    }

    __aicore__ inline void ReleaseKeyMacroSlot(uint32_t slot)
    {
        if (slot >= KeySlots || keySlotState_[slot] != kKeySlotConsumed) {
            return;
        }
        SetFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        keySlotState_[slot] = kKeySlotFree;
    }

    __aicore__ inline LocalTensor<QkInputType> GetKeyL1(uint32_t slot) const
    {
        return kL1_[slot];
    }

protected:
    template <uint32_t SlotBytes = kPagedKeyL1Bytes>
    __aicore__ inline void InitKeyMacroSlots()
    {
        if ASCEND_IS_AIC {
            pipe_->InitBuffer(kL1PoolBuf_, KeySlots * SlotBytes);
            LocalTensor<QkInputType> kL1Pool = kL1PoolBuf_.Get<QkInputType>();
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                kL1_[slot] = kL1Pool[slot * (SlotBytes / kQkElementBytes)];
                keyReady_[slot] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
                keyFree_[slot] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
                keySlotState_[slot] = kKeySlotFree;
                // 允许先准备任一双缓冲槽。
                SetFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
            }
        }
    }

    __aicore__ inline void DrainKeyMacroSlots()
    {
        for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
            if (keySlotState_[slot] == kKeySlotReady) {
                WaitKeyMacroReady(slot);
            }
            if (keySlotState_[slot] == kKeySlotConsumed) {
                ReleaseKeyMacroSlot(slot);
            }
            if (keySlotState_[slot] == kKeySlotFree) {
                // 每槽初始化一个空闲许可，释放事件前须耗尽最后许可（含未使用槽）。
                WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
                keySlotState_[slot] = kKeySlotDrained;
            }
        }
    }

    PagedTilingData tiling_{};
    TPipe* pipe_ = nullptr;
    TBuf<TPosition::A1> kL1PoolBuf_;
    LocalTensor<QkInputType> kL1_[KeySlots];
    TEventID keyReady_[KeySlots];
    TEventID keyFree_[KeySlots];
    KeySlotState keySlotState_[KeySlots];
};

using KeyResidentAdapterBase = KeyResidentAdapterStorage<>;

__aicore__ inline Nd2NzParams MakeKeyCopyParams(uint32_t rows, uint32_t dimension, uint32_t alignedRows,
                                                uint32_t destinationStride = 0U, uint32_t matrices = 1U,
                                                uint64_t sourceStride = 0U)
{
    Nd2NzParams copy;
    copy.ndNum = matrices;
    copy.nValue = rows;
    copy.dValue = dimension;
    copy.srcNdMatrixStride = sourceStride;
    copy.srcDValue = dimension;
    copy.dstNzC0Stride = alignedRows;
    copy.dstNzNStride = 1U;
    copy.dstNzMatrixStride = destinationStride;
    return copy;
}

template <class Element>
struct BlockKeyLoader {
    using Source = Catlass::Gemm::GemmType<Element, Catlass::layout::RowMajor>;
    using Copy = Catlass::Gemm::Tile::CopyGmToL1GMMPTD<Catlass::Arch::Ascend950, Source>;

    CATLASS_DEVICE static void CopyNdMatrices(AscendC::LocalTensor<Element> const& destination,
                                              AscendC::GlobalTensor<Element> const& source, uint32_t rows,
                                              uint32_t dimension, uint32_t alignedRows, uint32_t matrixCount,
                                              uint64_t sourceMatrixStride, uint32_t destinationMatrixStride)
    {
        if (sourceMatrixStride <= UINT32_MAX) {
            const auto sourceLayout = Catlass::layout::RowMajor::template MakeLayout<Element>(rows, dimension);
            const auto destinationLayout = Catlass::layout::zN::template MakeLayout<Element>(alignedRows, dimension);
            Copy{}(destination, source, destinationLayout, sourceLayout, matrixCount,
                   static_cast<uint32_t>(sourceMatrixStride), 1U, destinationMatrixStride, alignedRows);
            return;
        }
        const auto params =
            MakeKeyCopyParams(rows, dimension, alignedRows, destinationMatrixStride, matrixCount, sourceMatrixStride);
        AscendC::DataCopy(destination, source, params);
    }

    CATLASS_DEVICE static void CopyRun(AscendC::LocalTensor<Element> const& destination,
                                       AscendC::GlobalTensor<Element> const& source, uint32_t rows, uint32_t dimension,
                                       uint32_t alignedRows)
    {
        CopyNdMatrices(destination, source, rows, dimension, alignedRows, 1U, 0U, 0U);
    }
};

__aicore__ __attribute__((always_inline)) inline bool ReadKeyRequestSpan(const GlobalTensor<int32_t>& cuSeqLens,
                                                                         uint32_t totalTokens, uint32_t request,
                                                                         uint32_t& begin, uint32_t& end)
{
    // 此路径运行于 AIC Scalar，直接读取 cu_seqlens 和 block-table，避免搬运标量元数据导致 AIC/AIV 工作列表不一致。
    const int32_t tokenBegin = cuSeqLens.GetValue(request);
    const int32_t tokenEnd = cuSeqLens.GetValue(request + 1U);
    // Host 仅能校验 cu_seq_lens.shape == N+1；此处继续校验数值以避免生成无效 Q GM 地址。
    if (tokenBegin < 0 || tokenEnd < tokenBegin || static_cast<uint32_t>(tokenEnd) > totalTokens) {
        return false;
    }
    begin = static_cast<uint32_t>(tokenBegin);
    end = static_cast<uint32_t>(tokenEnd);
    return true;
}

// 本文件实现分页缓存的 Key 常驻 Scalar 元数据路径及 GM 到 L1 的 NZ 适配。

constexpr uint32_t kCachedPageIds = 256U / sizeof(int32_t);

struct CachedPageRuns {
    bool valid;
    bool affine;
    bool adjacent;
    int64_t delta;
};

template <bool ForwardOnly, bool TrackAdjacent>
__aicore__ inline CachedPageRuns ScanCachedPageRuns(GlobalTensor<int32_t> table, uint64_t first, uint32_t count,
                                                    uint32_t physicalPages, bool enabled, bool checkAffine,
                                                    int32_t* pages)
{
    CachedPageRuns runs{enabled, enabled && count > 1U, false, 0};
    if (enabled) {
        for (uint32_t i = 0U; i < count; ++i) {
            const int32_t page = table.GetValue(first + i);
            pages[i] = page;
            if (checkAffine && i > 0U) {
                const int64_t delta = static_cast<int64_t>(page) - pages[i - 1U];
                if (i == 1U) {
                    runs.delta = delta;
                }
                runs.affine = runs.affine && (!ForwardOnly || delta > 0) && delta == runs.delta;
            }
            runs.valid = runs.valid && page >= 0 && static_cast<uint32_t>(page) < physicalPages;
            if constexpr (TrackAdjacent) {
                if (i > 0U && static_cast<int64_t>(page) == static_cast<int64_t>(pages[i - 1U]) + 1) {
                    runs.adjacent = true;
                }
            }
        }
    }
    return runs;
}

__aicore__ inline bool UseStridedPagedKeyCopy(uint64_t pageStride, uint64_t regionStride, uint32_t pageRows,
                                              uint32_t dimension, uint32_t physicalPages, uint32_t regions)
{
    const uint64_t sourceLimit = (uint64_t{1} << 40U) / sizeof(QkInputType);
    return pageRows > 0U && pageRows <= kPagedKeyMacro / 2U && regions >= 2U * pageRows && regionStride == dimension &&
           pageStride > static_cast<uint64_t>(pageRows) * dimension && physicalPages < sourceLimit / pageStride;
}

// Preserve the caller's DMA backend while sharing forward-pair discovery.
template <bool CatlassCopy>
__aicore__ inline uint32_t CopyCachedKeyPages(const PagedTilingData& tiling, LocalTensor<QkInputType> destination,
                                              GlobalTensor<QkInputType> source, const int32_t* pages, uint32_t count,
                                              uint32_t alignedRows, bool pairPages, uint64_t maxDelta)
{
    const uint32_t destinationStride = tiling.summariesPerPage * kPagedInputC0;
    auto copy = MakeKeyCopyParams(tiling.summariesPerPage, QkInputDim(tiling), alignedRows, destinationStride);
    uint32_t copies = 0U;
    for (uint32_t i = 0U; i < count;) {
        uint32_t matrices = 1U;
        uint64_t sourceStride = 0U;
        if (pairPages && i + 1U < count) {
            const int64_t delta = static_cast<int64_t>(pages[i + 1U]) - pages[i];
            if (delta > 0 && static_cast<uint64_t>(delta) < maxDelta) {
                matrices = 2U;
                sourceStride = static_cast<uint64_t>(delta) * tiling.cacheStridePage;
            }
        }
        const uint64_t offset = static_cast<uint64_t>(static_cast<uint32_t>(pages[i])) * tiling.cacheStridePage;
        if constexpr (CatlassCopy) {
            BlockKeyLoader<QkInputType>::CopyNdMatrices(destination[i * destinationStride], source[offset],
                                                        tiling.summariesPerPage, QkInputDim(tiling), alignedRows,
                                                        matrices, sourceStride, destinationStride);
        } else {
            copy.ndNum = matrices;
            copy.srcNdMatrixStride = sourceStride;
            DataCopy(destination[i * destinationStride], source[offset], copy);
        }
        i += matrices;
        ++copies;
    }
    return copies;
}

__aicore__ inline void ClearKeySlot(LocalTensor<QkInputType> destination, uint32_t bytes)
{
    InitConstValueParams<uint16_t> params(1U, static_cast<uint16_t>(bytes / 32U), 0U, 0U);
    InitConstValue(destination.template ReinterpretCast<uint16_t>(), params);
    PipeBarrier<PIPE_MTE2>();
}

// Share page coordinates and tail clipping while retaining each DMA backend.
template <bool PairPages>
__aicore__ inline uint32_t CopyStreamingKeyPages(const PagedTilingData& tiling, LocalTensor<QkInputType> destination,
                                                 GlobalTensor<QkInputType> source, GlobalTensor<int32_t> table,
                                                 uint64_t tableBase, uint32_t pageCount, uint32_t firstOffset,
                                                 uint32_t kCount, uint32_t alignedRows, bool combinePages,
                                                 const int32_t* pageIds = nullptr, bool cachePages = false)
{
    const uint32_t rowsPerPage = tiling.summariesPerPage;
    uint32_t copies = 0U;
    uint32_t pendingIndex = pageCount;
    int32_t pendingPage = 0;
    auto copy = MakeKeyCopyParams(rowsPerPage, QkInputDim(tiling), alignedRows, rowsPerPage * kPagedInputC0);
    for (uint32_t i = 0U; i < pageCount;) {
        const int32_t page =
            pendingIndex == i ? pendingPage : (cachePages ? pageIds[i] : table.GetValue(tableBase + i));
        const bool valid = page >= 0 && static_cast<uint32_t>(page) < tiling.numPhysicalPages;
        const uint32_t pageRow = i * rowsPerPage;
        const uint32_t logicalRow = pageRow > firstOffset ? pageRow - firstOffset : 0U;
        const uint32_t inPage = i == 0U ? firstOffset : 0U;
        const uint32_t remaining = kCount - logicalRow;
        uint32_t length = 1U;
        copy.ndNum = 1U;
        copy.srcNdMatrixStride = 0U;
        if constexpr (PairPages) {
            if (combinePages && valid && inPage == 0U && i + 1U < pageCount && remaining >= 2U * rowsPerPage) {
                const int32_t next = cachePages ? pageIds[i + 1U] : table.GetValue(tableBase + i + 1U);
                pendingIndex = i + 1U;
                pendingPage = next;
                if (next > page && static_cast<uint32_t>(next) < tiling.numPhysicalPages) {
                    length = 2U;
                    copy.ndNum = 2U;
                    copy.srcNdMatrixStride =
                        static_cast<uint64_t>(static_cast<uint32_t>(next) - static_cast<uint32_t>(page)) *
                        tiling.cacheStridePage;
                }
            }
        } else if (combinePages || !valid) {
            while (i + length < pageCount) {
                const int32_t next = cachePages ? pageIds[i + length] : table.GetValue(tableBase + i + length);
                const bool nextValid = next >= 0 && static_cast<uint32_t>(next) < tiling.numPhysicalPages;
                if (nextValid != valid ||
                    (valid && static_cast<int64_t>(next) != static_cast<int64_t>(page) + length)) {
                    break;
                }
                ++length;
            }
        }
        if (valid) {
            const uint64_t offset = static_cast<uint64_t>(static_cast<uint32_t>(page)) * tiling.cacheStridePage +
                                    static_cast<uint64_t>(inPage) * tiling.cacheStrideRegion;
            const uint32_t available = (PairPages ? 1U : length) * rowsPerPage - inPage;
            const uint32_t rows = available < remaining ? available : remaining;
            if constexpr (PairPages) {
                copy.nValue = rows;
                DataCopy(destination[logicalRow * kPagedInputC0], source[offset], copy);
            } else {
                BlockKeyLoader<QkInputType>::CopyRun(destination[logicalRow * kPagedInputC0], source[offset], rows,
                                                     QkInputDim(tiling), alignedRows);
            }
        }
        ++copies;
        i += length;
    }
    return copies;
}

// Strided pages can share one DMA even when their physical IDs are not consecutive.
__aicore__ __attribute__((noinline)) inline uint32_t CopyStridedPagedKeyMacro(
    const PagedTilingData& tiling, LocalTensor<QkInputType> destination, GlobalTensor<QkInputType> source,
    GlobalTensor<int32_t> table, uint32_t request, uint32_t kStart, uint32_t kCount, uint32_t alignedRows,
    uint32_t slotBytes, bool sourceBounds)
{
    const uint32_t rowsPerPage = tiling.summariesPerPage;
    const uint32_t firstPage = kStart / rowsPerPage;
    const uint32_t firstOffset = kStart % rowsPerPage;
    const uint32_t pageCount = (firstOffset + kCount + rowsPerPage - 1U) / rowsPerPage;
    if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro || firstPage > tiling.pageCols ||
        pageCount > tiling.pageCols - firstPage) {
        return 0U;
    }
    const uint32_t dimension = QkInputDim(tiling);
    const uint64_t tableBase = static_cast<uint64_t>(request) * tiling.blockTableStrideRequest + firstPage;
    const uint32_t destinationPageStride = rowsPerPage * kPagedInputC0;
    int32_t pageIds[kCachedPageIds];
    const bool fullSlot = firstOffset == 0U && kCount == kPagedKeyMacro && alignedRows == kPagedKeyMacro &&
                          kCount % rowsPerPage == 0U &&
                          static_cast<uint64_t>(kCount) * dimension * sizeof(QkInputType) == slotBytes;
    const bool cachePages = fullSlot && pageCount <= kCachedPageIds;
    const auto runs = ScanCachedPageRuns<false, false>(table, tableBase, pageCount, tiling.numPhysicalPages, cachePages,
                                                       true, pageIds);
    if (!runs.valid) {
        ClearKeySlot(destination, slotBytes);
    }
    auto copy = MakeKeyCopyParams(rowsPerPage, dimension, alignedRows, destinationPageStride);
    if (runs.valid && runs.affine && runs.delta > 0 && sourceBounds) {
        copy.ndNum = pageCount;
        copy.srcNdMatrixStride = static_cast<uint64_t>(runs.delta) * tiling.cacheStridePage;
        const uint64_t sourceOffset = static_cast<uint64_t>(static_cast<uint32_t>(pageIds[0])) * tiling.cacheStridePage;
        DataCopy(destination, source[sourceOffset], copy);
        return 1U;
    }
    if (runs.valid) {
        return CopyCachedKeyPages<false>(tiling, destination, source, pageIds, pageCount, alignedRows,
                                         sourceBounds && !runs.affine, UINT64_MAX);
    }
    return CopyStreamingKeyPages<true>(tiling, destination, source, table, tableBase, pageCount, firstOffset, kCount,
                                       alignedRows, sourceBounds, pageIds, cachePages);
}

struct alignas(32) PageDmaMessage {
    uint64_t packed[32][2];
    uint32_t count;
    uint32_t padding[7];
};
static_assert(sizeof(PageDmaMessage) == 544U);
constexpr uint32_t kPageDmaDepth = 4U;
static_assert(kPageDmaDepth * sizeof(PageDmaMessage) <= 3U * 1024U);
constexpr uint16_t kPageDmaReady = 6U;
constexpr uint16_t kPageDmaConsumed = 7U;
constexpr uint32_t kPageDmaPeerOffset = 16U;
constexpr uint64_t kPageDmaOffsetMask = (uint64_t{1} << 40U) - 1U;
constexpr uint16_t kSplitKeySlotFree = 8U;
constexpr uint16_t kSplitKeyReady = 9U;
constexpr uint16_t kSplitKeyAddressesReady = 12U;
struct alignas(32) SplitKeyAddress {
    uint64_t value;
    uint64_t padding[3];
};
static_assert(kPageDmaDepth * (sizeof(PageDmaMessage) + sizeof(SplitKeyAddress)) <= 3U * 1024U);
__aicore__ inline __ssbuf__ SplitKeyAddress* SplitKeyAddresses()
{
    return reinterpret_cast<__ssbuf__ SplitKeyAddress*>(
        reinterpret_cast<__ssbuf__ uint8_t*>(AscendC::GetSsbufBaseAddr()) + kPageDmaDepth * sizeof(PageDmaMessage));
}

__aicore__ inline __ssbuf__ PageDmaMessage* PageDmaRing()
{
    return reinterpret_cast<__ssbuf__ PageDmaMessage*>(AscendC::GetSsbufBaseAddr());
}

template <bool PARTIAL_PAGES, bool PAIR_PAGES = false, bool STRIDED = false, bool SHARED_DMA = false,
          uint32_t KeySlots = kPagedKeyL1Slots, bool SplitKey = false, bool D128 = false>
class ScalarPagedKeyResidentBringup final : public KeyResidentAdapterStorage<KeySlots> {
    using Base = KeyResidentAdapterStorage<KeySlots>;
    using Base::InitKeyMacroSlots;
    using Base::keyFree_;
    using Base::keyReady_;
    using Base::keySlotState_;
    using Base::kKeySlotFree;
    using Base::kKeySlotReady;
    using Base::kL1_;
    using Base::pipe_;
    using Base::tiling_;

    static constexpr uint32_t kSlotBytes = D128 ? 256U * 128U * 2U : kPagedKeyL1Bytes;
    static_assert(!D128 || (!PAIR_PAGES && !SHARED_DMA && !SplitKey && KeySlots == kPagedKeyL1Slots));

public:
    __aicore__ inline void Init(GM_ADDR pagedKeySummary, GM_ADDR blockTable, GM_ADDR cuSeqLens,
                                const PagedTilingData* tiling, TPipe* pipe)
    {
        tiling_ = *tiling;
        InitPageLayout();
        pipe_ = pipe;
        pagedKeySummaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType*>(pagedKeySummary));
        blockTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
        cuSeqLensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqLens));
        if constexpr (!D128) {
            if (QkInputDim(tiling_) == 256U || !pagesContiguous_) {
                InitAffineBounds();
            }
        }
        this->template InitKeyMacroSlots<kSlotBytes>();
        if constexpr (SplitKey) {
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                splitPending_[slot] = false;
                SplitKeyAddresses()[slot].value = reinterpret_cast<uint64_t>(kL1_[slot].GetPhyAddr());
            }
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kSplitKeyAddressesReady);
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kSplitKeyAddressesReady + kPageDmaPeerOffset);
        }
    }

    // 此接口将分页 K 宏转换为 Key 常驻 L1 操作数，Cube 路径需等待就绪并在消费后释放槽位。
    __aicore__ inline uint32_t PrepareKeyMacroToL1(uint32_t request, uint32_t kStart, uint32_t kCount, uint32_t slot,
                                                   uint32_t kRowsAlign, uint32_t* pageDmaSequence = nullptr)
    {
        if (request >= tiling_.numRequests || kCount == 0U || kCount > kPagedKeyMacro || kStart >= tiling_.seqK ||
            kCount > tiling_.seqK - kStart || slot >= KeySlots || kRowsAlign < kCount || kRowsAlign > kPagedKeyMacro ||
            (kRowsAlign % kPagedNAlignment) != 0U) {
            return 0U;
        }
        if (keySlotState_[slot] != kKeySlotFree) {
            return 0U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        uint32_t runCount = 0U;
        if constexpr (PAIR_PAGES && sizeof(QkInputType) == 1U) {
            if (pageDmaSequence != nullptr) {
                runCount = CopyPageDmaMessage(slot, *pageDmaSequence);
            }
        }
        if (runCount == 0U) {
            if constexpr (STRIDED) {
                runCount = CopyStridedPagedKeyMacro(tiling_, kL1_[slot], pagedKeySummaryGm_, blockTableGm_, request,
                                                    kStart, kCount, kRowsAlign, kSlotBytes, affineSourceBounds_);
            } else {
                runCount = ScanStandardMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
            }
        }
        if (runCount == 0U) {
            // Host Tiling 保证此错误不可达；仍填零 K 宏以免 AIC/AIV 遍历失步并在 C_READY 死锁。
            ZeroKeyL1Slot(slot);
            runCount = 1U;
        }
        SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotReady;
        return runCount;
    }

    __aicore__ inline void WaitKeyMacroReady(uint32_t slot)
    {
        Base::WaitKeyMacroReady(slot);
        if constexpr (SplitKey) {
            if (splitPending_[slot]) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(kSplitKeyReady + splitPeer_[slot] * kPageDmaPeerOffset);
                splitPending_[slot] = false;
            }
        }
    }

    __aicore__ inline bool GetRequestTokenSpan(uint32_t request, uint32_t& begin, uint32_t& end)
    {
        return request < tiling_.numRequests &&
               ReadKeyRequestSpan(cuSeqLensGm_, tiling_.totalTokens, request, begin, end);
    }

private:
    bool splitPending_[SplitKey ? KeySlots : 1U];
    uint32_t splitPeer_[SplitKey ? KeySlots : 1U];

    __aicore__ inline uint32_t CopyPageDmaMessage(uint32_t slot, uint32_t& sequence)
    {
        uint16_t peerOffset = kPageDmaPeerOffset;
        if constexpr (SHARED_DMA) {
            peerOffset = (sequence & 1U) * kPageDmaPeerOffset;
        }
        if constexpr (SplitKey) {
            splitPeer_[slot] = sequence & 1U;
            splitPending_[slot] = true;
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(kSplitKeySlotFree + peerOffset);
        }
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaReady + peerOffset);
        const auto* msg = PageDmaRing() + sequence++ % kPageDmaDepth;
        const uint32_t count = msg->count;
        auto copy = MakeKeyCopyParams(16U, 256U, 512U, 16U * kPagedInputC0);
        for (uint32_t i = 0U; i < count; ++i) {
            const uint64_t header = msg->packed[i][0];
            if constexpr (SHARED_DMA) {
                copy.ndNum = 1U + static_cast<uint32_t>((header >> 45U) & 31U);
            } else {
                copy.ndNum = 1U + static_cast<uint32_t>((header >> 45U) & 1U);
            }
            copy.srcNdMatrixStride = msg->packed[i][1];
            const uint32_t row = static_cast<uint32_t>((header >> 40U) & 31U) * 16U;
            DataCopy(kL1_[slot][row * kPagedInputC0], pagedKeySummaryGm_[header & kPageDmaOffsetMask], copy);
        }
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaConsumed + peerOffset);
        return count;
    }

    __aicore__ inline void InitPageLayout()
    {
        pagesContiguous_ =
            tiling_.cacheStridePage == static_cast<uint64_t>(tiling_.summariesPerPage) * QkInputDim(tiling_);
        if constexpr (D128) {
            InitAffineBounds();
        }
    }

    __aicore__ inline void InitAffineBounds()
    {
        // Check launch-invariant source bounds once.
        const uint64_t sourceElementLimit = (uint64_t{1} << 40U) / sizeof(QkInputType);
        affineMaxPageDelta_ = tiling_.cacheStridePage > 0U ? sourceElementLimit / tiling_.cacheStridePage : 0U;
        affineSourceBounds_ =
            (!D128 || (sizeof(QkInputType) == 2U && QkInputDim(tiling_) == 128U)) &&
            tiling_.cacheStrideRegion == QkInputDim(tiling_) &&
            tiling_.cacheStridePage >= static_cast<uint64_t>(tiling_.summariesPerPage) * QkInputDim(tiling_) &&
            tiling_.numPhysicalPages < affineMaxPageDelta_;
    }

    __aicore__ inline void ZeroKeyL1Slot(uint32_t slot)
    {
        ClearKeySlot(kL1_[slot], kSlotBytes);
    }

    __aicore__ inline uint32_t ScanStandardMacroPageRuns(uint32_t request, uint32_t kStart, uint32_t kCount,
                                                         uint32_t slot, uint32_t kRowsAlign)
    {
        const uint32_t firstPage = kStart / tiling_.summariesPerPage;
        const uint32_t firstOffset = PARTIAL_PAGES ? kStart % tiling_.summariesPerPage : 0U;
        const uint32_t pageCount = (firstOffset + kCount + tiling_.summariesPerPage - 1U) / tiling_.summariesPerPage;
        if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro || firstPage > tiling_.pageCols ||
            pageCount > tiling_.pageCols - firstPage) {
            return 0U;
        }
        const uint64_t tableBase = static_cast<uint64_t>(request) * tiling_.blockTableStrideRequest + firstPage;
        if constexpr (!PARTIAL_PAGES) {
            // Bound scalar metadata to 256 bytes; smaller pages retain the streaming scanner.
            int32_t pageIds[kCachedPageIds];
            // Only a full-slot overwrite can benefit from the metadata pre-scan.
            // Tail, partial-page and smaller-D slots retain the streaming scanner.
            const bool fullSlotCoverage =
                kCount == kPagedKeyMacro && kRowsAlign == kPagedKeyMacro && kStart % tiling_.summariesPerPage == 0U &&
                kCount % tiling_.summariesPerPage == 0U &&
                static_cast<uint64_t>(kCount) * QkInputDim(tiling_) * sizeof(QkInputType) == kSlotBytes;
            const bool cachePages = fullSlotCoverage && pageCount <= kCachedPageIds;
            const auto runs = ScanCachedPageRuns<!(PAIR_PAGES && sizeof(QkInputType) == 1U), true>(
                blockTableGm_, tableBase, pageCount, tiling_.numPhysicalPages, cachePages,
                D128 || QkInputDim(tiling_) == 256U, pageIds);
            const bool hasAdjacentRun = runs.adjacent && pagesContiguous_;
            // Skip clear only when legal full pages overwrite every allocated slot byte.
            // D128 in a D256-sized slot deliberately keeps the conservative clear.
            const bool fullOverwrite = runs.valid && fullSlotCoverage;
            if (!fullOverwrite) {
                ZeroKeyL1Slot(slot);
            }
            if constexpr (sizeof(QkInputType) == 2U || sizeof(QkInputType) == 1U) {
                if (D128 || QkInputDim(tiling_) == 256U) {
                    // Preserve every original per-page NZ address in one positive-affine multi-ND copy.
                    // Contiguous delta-one pages keep merged loading; strided delta-one pages use multi-ND.
                    // Tail, partial, invalid and non-affine macros retain the original loader.
                    if (fullOverwrite && runs.affine && (runs.delta > 1 || (runs.delta == 1 && !pagesContiguous_)) &&
                        affineSourceBounds_ && static_cast<uint64_t>(runs.delta) < affineMaxPageDelta_) {
                        const uint64_t sourceOffset =
                            static_cast<uint64_t>(static_cast<uint32_t>(pageIds[0])) * tiling_.cacheStridePage;
                        BlockKeyLoader<QkInputType>::CopyNdMatrices(
                            kL1_[slot], pagedKeySummaryGm_[sourceOffset], tiling_.summariesPerPage, QkInputDim(tiling_),
                            kRowsAlign, pageCount, static_cast<uint64_t>(runs.delta) * tiling_.cacheStridePage,
                            tiling_.summariesPerPage * kPagedInputC0);
                        return 1U;
                    }
                }
            }
            if constexpr (PAIR_PAGES && sizeof(QkInputType) == 1U) {
                // Constant non-positive strides cannot form a forward pair.
                if (fullOverwrite && !hasAdjacentRun && affineSourceBounds_ && !runs.affine) {
                    return CopyCachedKeyPages<true>(tiling_, kL1_[slot], pagedKeySummaryGm_, pageIds, pageCount,
                                                    kRowsAlign, true, affineMaxPageDelta_);
                }
            }
            if (fullOverwrite && !hasAdjacentRun) {
                const auto nd2nz = MakeKeyCopyParams(tiling_.summariesPerPage, QkInputDim(tiling_), kRowsAlign);
                const uint32_t destinationPageStride = tiling_.summariesPerPage * kPagedInputC0;
                const uint64_t cacheStridePage = tiling_.cacheStridePage;
                uint32_t i = 0U;
                for (; i + 4U <= pageCount; i += 4U) {
                    uint64_t offsets[4];
#pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) {
                        offsets[j] = static_cast<uint64_t>(pageIds[i + j]) * cacheStridePage;
                    }
#pragma unroll
                    for (uint32_t j = 0; j < 4; ++j) {
                        DataCopy(kL1_[slot][(i + j) * destinationPageStride], pagedKeySummaryGm_[offsets[j]], nd2nz);
                    }
                }
                for (; i < pageCount; ++i) {
                    const uint64_t sourceOffset =
                        static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * cacheStridePage;
                    DataCopy(kL1_[slot][i * destinationPageStride], pagedKeySummaryGm_[sourceOffset], nd2nz);
                }
                return pageCount;
            }

            return CopyStreamingKeyPages<false>(tiling_, kL1_[slot], pagedKeySummaryGm_, blockTableGm_, tableBase,
                                                pageCount, 0U, kCount, kRowsAlign, pagesContiguous_, pageIds,
                                                cachePages);
        } else {
            // Invalid pages and unused K rows stay zero while valid page runs overwrite them.
            ZeroKeyL1Slot(slot);
            return CopyStreamingKeyPages<false>(tiling_, kL1_[slot], pagedKeySummaryGm_, blockTableGm_, tableBase,
                                                pageCount, firstOffset, kCount, kRowsAlign, pagesContiguous_);
        }
    }

    uint64_t affineMaxPageDelta_ = 0U;
    bool affineSourceBounds_ = false;
    bool pagesContiguous_ = false;
    GlobalTensor<QkInputType> pagedKeySummaryGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<int32_t> cuSeqLensGm_;
};

template <bool PARTIAL_PAGES, bool STRIDED = false, bool D128 = false>
struct PagedCacheStrategyImpl {
    static constexpr bool IS_PAGED = true;
    using Adapter = ScalarPagedKeyResidentBringup<PARTIAL_PAGES, false, STRIDED, false, kPagedKeyL1Slots, false, D128>;

    __aicore__ static inline void InitAdapter(Adapter& adapter, GM_ADDR keySummary, GM_ADDR blockTable,
                                              GM_ADDR cuSeqLens, const PagedTilingData* tiling, AscendC::TPipe* pipe)
    {
        adapter.Init(keySummary, blockTable, cuSeqLens, tiling, pipe);
    }
};

using StridedPagedCacheStrategy = PagedCacheStrategyImpl<true, true>;
using StridedPagedD128KeyCacheStrategy = PagedCacheStrategyImpl<true, true, true>;

using PagedCacheStrategy = PagedCacheStrategyImpl<false>;
using PartialPagedCacheStrategy = PagedCacheStrategyImpl<true>;
using PagedD128KeyCacheStrategy = PagedCacheStrategyImpl<false, false, true>;
using PartialPagedD128KeyCacheStrategy = PagedCacheStrategyImpl<true, false, true>;

}  // namespace IndexerRegionScorePaged

#endif  // INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP
