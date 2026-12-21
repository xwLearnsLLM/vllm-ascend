#pragma once

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"

namespace add_rms_norm_moe::msd_probe {

inline constexpr uint32_t kRows = 128;  // 64 logical rows with interleaved high and low MSD rows.
inline constexpr uint32_t kColumns = 256;
inline constexpr uint32_t kGroupK = 256;
inline constexpr uint32_t kResultElements = kRows * kColumns;
using Arch = Catlass::Arch::AtlasA2;
using Input = AscendC::int4b_t;
using InputA = Catlass::layout::RowMajor;
using InputB = Catlass::layout::zN;
using Output = Catlass::layout::RowMajor;
using L1Shape = Catlass::GemmShape<kRows, kColumns, kGroupK>;
using L0Shape = Catlass::GemmShape<kRows, kColumns, 128>;
using Dispatch = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
using AType = Catlass::Gemm::GemmType<Input, InputA>;
using BType = Catlass::Gemm::GemmType<Input, InputB>;
using RawCType = Catlass::Gemm::GemmType<int32_t, Output>;
using Mmad = Catlass::Gemm::Block::BlockMmad<Dispatch, L1Shape, L0Shape, AType, BType, RawCType>;
static_assert(std::is_same_v<Mmad::ElementAccumulator, int32_t>);
using HalfCType = Catlass::Gemm::GemmType<half, Output>;
using HalfDispatch = Catlass::Gemm::MmadAtlasA2W4A4MatmulPerTokenPerChannelDequant<1, 2, 2, 2, 1, false, false>;
using HalfTileCopy = Catlass::Gemm::Tile::QuantTileCopy<Arch, AType, BType, HalfCType, void,
                                                        Catlass::Gemm::Tile::ScaleGranularity::PER_CHANNEL>;
using HalfMmad =
    Catlass::Gemm::Block::BlockMmad<HalfDispatch, L1Shape, L1Shape, AType, BType, HalfCType, void, HalfTileCopy>;

using K256Mmad = Catlass::Gemm::Block::BlockMmad<Dispatch, L1Shape, L1Shape, AType, BType, RawCType>;

class ResidentAMmad : public K256Mmad {
public:
    __aicore__ explicit ResidentAMmad(Catlass::Arch::Resource<Arch>& resource) : K256Mmad(resource)
    {
        constexpr uint32_t offset = (L1A_SIZE + L1B_SIZE) * STAGES;
        static_assert(offset + 16 * L1A_SIZE <= Arch::L1_SIZE);
        resident_ = resource.l1Buf.template GetBufferByByte<Input>(offset);
        // GMM2 uses two K256 A groups. This view overlays the existing
        // GMM1 residency area, and only the active GMM phase uses it.
        constexpr uint32_t downWeightOffset = offset + 2 * L1A_SIZE;
        constexpr uint32_t downCacheGroups = 2 * ADD_RMS_NORM_MOE_DOWN_CACHE_PANELS;
        static_assert(downWeightOffset + downCacheGroups * L1B_SIZE <= Arch::L1_SIZE);
        downResidentB_ = resource.l1Buf.template GetBufferByByte<Input>(downWeightOffset);
        // The resident panel walks eight K groups without consuming the lookahead B buffers.
        static_assert(8 % STAGES == 0);
        constexpr uint32_t weightOffset = offset + 8 * L1A_SIZE;
        static_assert(weightOffset + 8 * L1B_SIZE <= Arch::L1_SIZE);
        // GMM1 enables this cache only when its activation uses eight K groups.
        residentB_ = resource.l1Buf.template GetBufferByByte<Input>(weightOffset);
    }

    __aicore__ inline void LoadWeights(GM_ADDR weight, uint32_t inner, uint32_t width, uint32_t firstColumn,
                                       uint32_t panelCount)
    {
        using namespace AscendC;
        const uint32_t groups = inner / kGroupK;
        const auto bInL1 = LayoutBInL1::MakeLayout<Input>(kGroupK, kColumns);
        const auto fullB = InputB::MakeLayout<Input>(inner, width);
        const auto logicalB = fullB.GetTileLayout(Catlass::MakeCoord(kGroupK, kColumns));
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        for (uint32_t panel = 0; panel < panelCount; ++panel) {
            for (uint32_t group = 0; group < groups; ++group) {
                GlobalTensor<Input> b;
                const auto offset =
                    fullB.GetOffset(Catlass::MakeCoord(group * kGroupK, firstColumn + panel * kColumns));
                b.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(weight + offset / 2));
                copyGmToL1B(Weight(panel * groups + group), b, bInL1, logicalB);
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
    }

    __aicore__ inline void LoadActivation(GM_ADDR packed, uint32_t hidden, uint32_t logicalRows)
    {
        using namespace AscendC;
        rows_ = logicalRows * 2;
        const auto l1Layout = LayoutAInL1::MakeLayout<Input>(kRows, kGroupK);
        const InputA layout{rows_, kGroupK, hidden};
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        for (uint32_t group = 0; group < hidden / kGroupK; ++group) {
            GlobalTensor<Input> a;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(packed + group * kGroupK / 2));
            copyGmToL1A(Activation(group), a, l1Layout, layout);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
    }

    __aicore__ inline void BeginPartialActivation(GM_ADDR packed, uint32_t hidden, uint32_t logicalRows)
    {
        using namespace AscendC;
        rows_ = logicalRows * 2;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        CopyActivationGroups(packed, hidden, 0, 2);
    }

    __aicore__ inline void FinishPartialActivation(GM_ADDR packed, uint32_t hidden)
    {
        using namespace AscendC;
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        CopyActivationGroups(packed, hidden, 2, hidden / kGroupK);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        activationTailPending_ = true;
    }

    __aicore__ inline void StartWeightPrefetch(GM_ADDR weight, uint32_t inner, uint32_t width, uint32_t columnBase,
                                               uint32_t columns, uint32_t gateWidth, uint32_t firstPanel = 0,
                                               bool skipResidentPanel = false)
    {
        prefetchWeight_ = weight;
        prefetchInner_ = inner;
        prefetchWidth_ = width;
        prefetchColumn_ = columnBase;
        prefetchGateWidth_ = gateWidth;
        const uint32_t groups = inner / kGroupK;
        prefetchCount_ = (columns / kColumns) * groups;
        prefetchNext_ = firstPanel * groups;
        prefetchSkipBegin_ = skipResidentPanel ? ADD_RMS_NORM_MOE_CACHE_PANEL_INDEX * groups : prefetchCount_;
        for (uint32_t slot = 0; slot < STAGES && prefetchNext_ < prefetchCount_; ++slot) {
            PrefetchWeight((l1ListId + slot) % STAGES);
        }
    }

    template <bool reuseA = false, bool keepA = false, bool useResidentB = false, bool prefetched = false,
              bool downCache = false, bool fillDownCache = false>
    __aicore__ inline void Multiply(GM_ADDR weight, GM_ADDR partial, uint32_t hidden, uint32_t width, uint32_t group,
                                    uint32_t column, uint32_t weightPanel = 0, bool initialize = true,
                                    bool store = true)
    {
        using namespace AscendC;
        const uint32_t alignedRows = ::RoundUp(rows_, L1AAlignHelper::M_ALIGNED);
        const auto aInL1 = LayoutAInL1::MakeLayout<Input>(kRows, kGroupK);
        const auto aInL0 = LayoutAInL0::MakeLayout<Input>(alignedRows, kGroupK);
        const auto bInL1 = LayoutBInL1::MakeLayout<Input>(kGroupK, kColumns);
        const auto bInL0 = LayoutBInL0::MakeLayout<Input>(kGroupK, kColumns);
        const auto cInL0 = LayoutCInL0::MakeLayoutInL0C(Catlass::MakeCoord(alignedRows, kColumns));
        const auto fullB = InputB::MakeLayout<Input>(hidden, width);
        const auto logicalB = fullB.GetTileLayout(Catlass::MakeCoord(kGroupK, kColumns));
        const Output logicalC{rows_, kColumns};
        GlobalTensor<Input> b;
        GlobalTensor<int32_t> c;
        b.SetGlobalBuffer(
            reinterpret_cast<__gm__ Input*>(weight + fullB.GetOffset(Catlass::MakeCoord(group * kGroupK, column)) / 2));
        c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partial));

        const uint32_t stage = l1ListId;
        const uint32_t aSlot = l0AListId;
        const uint32_t bSlot = l0BListId;
        if constexpr (fillDownCache) {
            static_assert(downCache && useResidentB && !prefetched);
            WaitFlag<HardEvent::MTE1_MTE2>(l1BEventList[stage]);
            copyGmToL1B(DownWeight(weightPanel), b, bInL1, logicalB);
            SetFlag<HardEvent::MTE2_MTE1>(l1BEventList[stage]);
        } else if constexpr (!useResidentB && !prefetched) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1BEventList[stage]);
            copyGmToL1B(l1BTensorList[stage], b, bInL1, logicalB);
            SetFlag<HardEvent::MTE2_MTE1>(l1BEventList[stage]);
        }

        if constexpr (!reuseA) {
            if (group == 2 && activationTailPending_) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                activationTailPending_ = false;
            }
            WaitFlag<HardEvent::M_MTE1>(l0AEventList[aSlot]);
            copyL1ToL0A(l0ATensorList[aSlot], Activation(group), aInL0, aInL1);
        }
        WaitFlag<HardEvent::M_MTE1>(l0BEventList[bSlot]);
        if constexpr (useResidentB) {
            if constexpr (downCache) {
                if constexpr (fillDownCache) {
                    WaitFlag<HardEvent::MTE2_MTE1>(l1BEventList[stage]);
                }
                copyL1ToL0B(l0BTensorList[bSlot], DownWeight(weightPanel), bInL0, bInL1);
                if constexpr (fillDownCache) {
                    SetFlag<HardEvent::MTE1_MTE2>(l1BEventList[stage]);
                }
            } else {
                copyL1ToL0B(l0BTensorList[bSlot], Weight(weightPanel), bInL0, bInL1);
            }
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(l1BEventList[stage]);
            copyL1ToL0B(l0BTensorList[bSlot], l1BTensorList[stage], bInL0, bInL1);
            SetFlag<HardEvent::MTE1_MTE2>(l1BEventList[stage]);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        tileMmad(l0CTensor, l0ATensorList[aSlot], l0BTensorList[bSlot], alignedRows, kColumns, kGroupK, initialize,
                 store ? 0b11 : 0b10);
        if constexpr (!keepA) {
            SetFlag<HardEvent::M_MTE1>(l0AEventList[aSlot]);
            l0AListId = (aSlot + 1) % STAGES;
        }
        SetFlag<HardEvent::M_MTE1>(l0BEventList[bSlot]);
        if (store) {
            copyL0CToGm(c, l0CTensor, logicalC, cInL0, 0b11);
        }
        if constexpr (prefetched) {
            if (prefetchNext_ < prefetchCount_) {
                PrefetchWeight(stage);
            }
        }
        l1ListId = (stage + 1) % STAGES;
        l0BListId = (bSlot + 1) % STAGES;
    }

    template <bool fill>
    __aicore__ inline void MultiplyDownCached(GM_ADDR weight, GM_ADDR partial, uint32_t width, uint32_t column,
                                              uint32_t residentPanel)
    {
        constexpr uint32_t inner = 2 * kGroupK;
        const uint32_t first = residentPanel * 2;
        Multiply<false, false, true, false, true, fill>(weight, partial, inner, width, 0, column, first, true, false);
        Multiply<false, false, true, false, true, fill>(weight, partial, inner, width, 1, column, first + 1, false,
                                                        true);
    }

    template <bool residentWeight = false, bool prefetched = false>
    __aicore__ inline void MultiplyPerChannel(GM_ADDR weight, GM_ADDR partial, uint32_t inner, uint32_t width,
                                              uint32_t column, uint32_t residentPanel = 0)
    {
        const uint32_t kTiles = inner / kGroupK;
        if (kTiles == 8) {
            MultiplyFixedK<8, residentWeight, prefetched>(weight, partial, width, column, residentPanel);
            return;
        }
        if (kTiles == 2) {
            MultiplyFixedK<2, residentWeight, prefetched>(weight, partial, width, column, residentPanel);
            return;
        }
        for (uint32_t kTile = 0; kTile < kTiles; ++kTile) {
            Multiply<false, false, residentWeight, prefetched>(weight, partial, inner, width, kTile, column,
                                                               residentPanel * kTiles + kTile, kTile == 0,
                                                               kTile + 1 == kTiles);
        }
    }

    template <uint32_t kTiles, bool residentWeight, bool prefetched>
    __aicore__ inline void MultiplyFixedK(GM_ADDR weight, GM_ADDR partial, uint32_t width, uint32_t column,
                                          uint32_t residentPanel)
    {
#pragma unroll
        for (uint32_t kTile = 0; kTile < kTiles; ++kTile) {
            Multiply<false, false, residentWeight, prefetched>(weight, partial, kTiles * kGroupK, width, kTile, column,
                                                               residentPanel * kTiles + kTile, kTile == 0,
                                                               kTile + 1 == kTiles);
        }
    }

private:
    static_assert(2 * STAGES <= 6);
    bool activationTailPending_ = false;

    __aicore__ inline void CopyActivationGroups(GM_ADDR packed, uint32_t hidden, uint32_t begin, uint32_t end)
    {
        using AscendC::GlobalTensor;
        const auto l1Layout = LayoutAInL1::MakeLayout<Input>(kRows, kGroupK);
        const InputA layout{rows_, kGroupK, hidden};
        for (uint32_t group = begin; group < end; ++group) {
            GlobalTensor<Input> a;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(packed + group * kGroupK / 2));
            copyGmToL1A(Activation(group), a, l1Layout, layout);
        }
    }

    __aicore__ inline void PrefetchWeight(uint32_t stage)
    {
        using namespace AscendC;
        const uint32_t groups = prefetchInner_ / kGroupK;
        if (prefetchNext_ == prefetchSkipBegin_) {
            prefetchNext_ += groups;
            if (prefetchNext_ >= prefetchCount_) {
                return;
            }
        }
        const uint32_t panel = prefetchNext_ / groups;
        const uint32_t group = prefetchNext_ % groups;
        const uint32_t column = prefetchGateWidth_ == 0 ? prefetchColumn_ + panel * kColumns
                                                        : panel / 2 * kColumns + (panel % 2) * prefetchGateWidth_;
        const auto full = InputB::MakeLayout<Input>(prefetchInner_, prefetchWidth_);
        const auto tile = full.GetTileLayout(Catlass::MakeCoord(kGroupK, kColumns));
        const auto inL1 = LayoutBInL1::MakeLayout<Input>(kGroupK, kColumns);
        GlobalTensor<Input> b;
        const uint64_t offset = full.GetOffset(Catlass::MakeCoord(group * kGroupK, column));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(prefetchWeight_ + offset / 2));
        WaitFlag<HardEvent::MTE1_MTE2>(l1BEventList[stage]);
        copyGmToL1B(l1BTensorList[stage], b, inL1, tile);
        SetFlag<HardEvent::MTE2_MTE1>(l1BEventList[stage]);
        ++prefetchNext_;
    }

    GM_ADDR prefetchWeight_ = nullptr;
    uint32_t prefetchInner_ = 0;
    uint32_t prefetchWidth_ = 0;
    uint32_t prefetchColumn_ = 0;
    uint32_t prefetchGateWidth_ = 0;
    uint32_t prefetchCount_ = 0;
    uint32_t prefetchNext_ = 0;
    uint32_t prefetchSkipBegin_ = 0;
    __aicore__ inline AscendC::LocalTensor<Input> Activation(uint32_t group) const
    {
        return resident_[group * kRows * kGroupK];
    }

    __aicore__ inline AscendC::LocalTensor<Input> Weight(uint32_t panel) const
    {
        return residentB_[panel * kGroupK * kColumns];
    }

    AscendC::LocalTensor<Input> residentB_;
    __aicore__ inline AscendC::LocalTensor<Input> DownWeight(uint32_t group) const
    {
        return downResidentB_[group * kGroupK * kColumns];
    }

    AscendC::LocalTensor<Input> downResidentB_;
    AscendC::LocalTensor<Input> resident_;
    uint32_t rows_ = 0;
};

__aicore__ inline void SetOperands(AscendC::GlobalTensor<Input>& a, AscendC::GlobalTensor<Input>& b, GM_ADDR packedA,
                                   GM_ADDR packedNzB, uint32_t group)
{
    a.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(packedA + uint64_t{group} * kRows * kGroupK / 2));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(packedNzB + uint64_t{group} * kGroupK * kColumns / 2));
}

// Each task is one independent K-group with a packed left operand and already-NZ right operand.
__aicore__ inline void ProcessCubeGroups(GM_ADDR packedA, GM_ADDR packedNzB, GM_ADDR partial, uint32_t groups)
{
    const InputA layoutA{kRows, kGroupK};
    const InputB layoutB = InputB::MakeLayout<Input>(kGroupK, kColumns);
    const Output layoutC{kRows, kColumns};
    Catlass::Arch::Resource<Arch> resource;
    Mmad matmul(resource);
    for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += AscendC::GetBlockNum()) {
        AscendC::GlobalTensor<Input> a;
        AscendC::GlobalTensor<Input> b;
        AscendC::GlobalTensor<int32_t> c;
        SetOperands(a, b, packedA, packedNzB, group);
        c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partial) + uint64_t{group} * kResultElements);
        matmul(a, layoutA, b, layoutB, c, layoutC, Catlass::GemmCoord{kRows, kColumns, kGroupK});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Exercise the source strides in an S4 slot and a full expert NZ weight.
template <typename Matmul>
__aicore__ inline void ProcessS4Panel(Matmul& matmul, GM_ADDR packedA, GM_ADDR fullNzB, GM_ADDR partial,
                                      uint32_t hidden, uint32_t columns, uint32_t firstK, uint32_t firstN,
                                      uint32_t logicalRows = kRows / 2)
{
    const uint32_t rows = logicalRows * 2;
    constexpr uint32_t inner = kGroupK;
    const InputA layoutA{rows, inner, hidden};
    const auto fullLayoutB = InputB::MakeLayout<Input>(hidden, columns);
    const auto layoutB = fullLayoutB.GetTileLayout(Catlass::MakeCoord(inner, kColumns));
    const Output layoutC{rows, kColumns};
    const uint64_t weightOffset = fullLayoutB.GetOffset(Catlass::MakeCoord(firstK, firstN));
    AscendC::GlobalTensor<Input> a;
    AscendC::GlobalTensor<Input> b;
    AscendC::GlobalTensor<int32_t> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(packedA + firstK / 2));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(fullNzB + weightOffset / 2));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(partial));
    matmul(a, layoutA, b, layoutB, c, layoutC, Catlass::GemmCoord{rows, kColumns, inner});
}

__aicore__ inline void ProcessS4Panel(GM_ADDR packedA, GM_ADDR fullNzB, GM_ADDR partial, uint32_t hidden,
                                      uint32_t columns, uint32_t firstK, uint32_t firstN,
                                      uint32_t logicalRows = kRows / 2)
{
    Catlass::Arch::Resource<Arch> resource;
    Mmad matmul(resource);
    ProcessS4Panel(matmul, packedA, fullNzB, partial, hidden, columns, firstK, firstN, logicalRows);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Independent VDEQF16 candidate. This intentionally exposes the FP16 store
// and does not stand in for the official FP32 stream or K-group accumulation.
__aicore__ inline void ProcessHalfGroups(GM_ADDR packedA, GM_ADDR packedNzB, GM_ADDR weightScale, GM_ADDR partial,
                                         uint32_t groups)
{
    const InputA layoutA{kRows, kGroupK};
    const InputB layoutB = InputB::MakeLayout<Input>(kGroupK, kColumns);
    const Output layoutC{kRows, kColumns};
    const Catlass::layout::VectorLayout layoutScale{kColumns};
    Catlass::Arch::Resource<Arch> resource;
    HalfMmad matmul(resource);
    for (uint32_t group = AscendC::GetBlockIdx(); group < groups; group += AscendC::GetBlockNum()) {
        AscendC::GlobalTensor<Input> a;
        AscendC::GlobalTensor<Input> b;
        AscendC::GlobalTensor<uint64_t> scale;
        AscendC::GlobalTensor<half> c;
        SetOperands(a, b, packedA, packedNzB, group);
        scale.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(weightScale) + uint64_t{group} * kColumns);
        c.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(partial) + uint64_t{group} * kResultElements);
        matmul(scale, layoutScale, a, layoutA, b, layoutB, c, layoutC, Catlass::GemmCoord{kRows, kColumns, kGroupK},
               Callback{}, Callback{});
    }
    matmul.SynchronizeBlock();
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace add_rms_norm_moe::msd_probe
