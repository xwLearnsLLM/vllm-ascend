// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_RESIDENT_SCORE_OPS_HPP
#define FLASHINFER_IRS_RESIDENT_SCORE_OPS_HPP

namespace IndexerRegionScorePaged {

__aicore__ inline uint32_t ResidentVisible(const PagedTilingData& t, int64_t position)
{
    return VisibleCompleteRegions(position, t.regionSize, t.seqK);
}

struct TopKRequestCosts {
    uint32_t values[32];
    uint32_t count = 0U;
    bool valid = true;
    bool uniform = true;

    __aicore__ inline void Observe(uint32_t request, uint32_t begin, uint32_t end, uint32_t visible)
    {
        valid = valid && request == count && request < 32U && begin == request * 4U && end == (request + 1U) * 4U;
        if (!valid) return;
        // Reuse Score's exact visible length, including the streaming seed cost.
        values[request] =
            visible +
            (visible > Attention::Common::TopK::Fp32::kMaxElements ? IndexerRegionScore::FusedSelect::kRadixTile : 0U);
        uniform = uniform && (request == 0U || values[request] == values[0U]);
        ++count;
    }
};

}  // namespace IndexerRegionScorePaged

namespace IndexerRegionScorePaged::ResidentGeometry {
constexpr uint32_t kHeadCount = PAGED_H;
constexpr uint32_t kRowsPerCube = PAGED_MQ_MAX;
constexpr uint32_t kRowsPerVec = PAGED_QUERIES_PER_AIV_MAX;
constexpr uint32_t kL0Rows = PAGED_M_MAX;
constexpr uint32_t kColumns = PAGED_NR;
constexpr uint32_t kDimension = PAGED_D;
constexpr uint32_t kSlots = PAGED_PIPE_SLOTS;
constexpr uint32_t kWeightPitch = PAGED_H4_WEIGHT_ROW_STRIDE;
}  // namespace IndexerRegionScorePaged::ResidentGeometry

namespace IndexerRegionScorePaged::ResidentScoreOps {

template <uint32_t ROWS, uint32_t DST_PITCH = PAGED_NR>
__simd_vf__ inline void ReduceDualRows(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* weights)
{
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> zero;
    MicroAPI::Duplicate(zero, 0.0F, mask);
    for (uint16_t row = 0; row < ROWS; ++row) {
        auto source = src + row * PAGED_H * PAGED_NR;
        auto rowWeights = weights + row * PAGED_H4_WEIGHT_ROW_STRIDE;
        MicroAPI::RegTensor<float> inputLo, inputHi, weight, lo, hi;
        MicroAPI::LoadAlign(inputLo, source);
        MicroAPI::LoadAlign(inputHi, source + 64U);
        MicroAPI::Max(inputLo, inputLo, zero, mask);
        MicroAPI::Max(inputHi, inputHi, zero, mask);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, rowWeights);
        MicroAPI::Mul(lo, inputLo, weight, mask);
        MicroAPI::Mul(hi, inputHi, weight, mask);
        for (uint16_t head = 1; head < PAGED_H; ++head) {
            MicroAPI::LoadAlign(inputLo, source + head * PAGED_NR);
            MicroAPI::LoadAlign(inputHi, source + head * PAGED_NR + 64U);
            MicroAPI::Max(inputLo, inputLo, zero, mask);
            MicroAPI::Max(inputHi, inputHi, zero, mask);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, rowWeights + head);
            MicroAPI::MulAddDst(lo, inputLo, weight, mask);
            MicroAPI::MulAddDst(hi, inputHi, weight, mask);
        }
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * DST_PITCH, lo, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * DST_PITCH + 64U, hi, mask);
    }
}

template <uint32_t Rows, uint32_t Pitch = PAGED_NR>
__aicore__ __attribute__((always_inline)) inline void ReduceDual(LocalTensor<float> score, LocalTensor<float> result,
                                                                 LocalTensor<float> weights)
{
    asc_vf_call<ReduceDualRows<Rows, Pitch>>(reinterpret_cast<__ubuf__ float*>(score.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ float*>(result.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()));
}

template <class Tile>
__aicore__ __attribute__((always_inline)) inline void StorePrefixRows(const PagedTilingData& t, TEventID storeReady,
                                                                      GlobalTensor<float>& output,
                                                                      LocalTensor<float> score, int64_t position,
                                                                      uint32_t query, uint32_t localRows,
                                                                      const Tile& tile)
{
    SetFlag<HardEvent::V_MTE3>(storeReady);
    WaitFlag<HardEvent::V_MTE3>(storeReady);
    for (uint32_t row = 0U; row < localRows; ++row) {
        const uint32_t visible = ResidentVisible(t, position + row);
        if (visible > tile.key) {
            const uint32_t columns = PagedMin(visible - tile.key, tile.columns);
            const DataCopyExtParams params{1U, static_cast<uint32_t>(columns * sizeof(float)), 0U, 0U, 0U};
            const uint64_t offset = static_cast<uint64_t>(query + row - t.batchBegin) * t.outputStrideToken + tile.key;
            DataCopyPad(output[offset], score[row * PAGED_NR], params);
        }
    }
}

template <class Sync, bool DUAL>
__aicore__ __attribute__((always_inline)) inline void PublishScore(LocalTensor<float> destination,
                                                                   LocalTensor<float> source, TEventID resultFree,
                                                                   uint32_t m, uint32_t n, uint32_t slot)
{
    if constexpr (DUAL) {
        Sync::AicWaitCubeReady(slot);
    } else {
        CrossCoreWaitFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kVecToCube + slot);
    }
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
    RegionScoreBlockMmad::InitFixpipe<DUAL>(params, m, n, m);
    Fixpipe<float, float, PAGED_FIX_TO_UB_ROW_MAJOR>(destination, source, params);
    if constexpr (DUAL) {
        Sync::AicArriveCubeDone(slot);
    } else {
        CrossCoreSetFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kCubeToVec + slot);
    }
    SetFlag<HardEvent::FIX_M>(resultFree);
}

}  // namespace IndexerRegionScorePaged::ResidentScoreOps

#endif
