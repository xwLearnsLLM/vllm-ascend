// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_PACKED_KEY_SCORE_HPP
#define FLASHINFER_IRS_PACKED_KEY_SCORE_HPP

// Included after the resident scheduler and tile definitions in
// guarded_resident_query_score.hpp. The two AIVs alternate Key preparation
// while retaining independent Score reduction and store queues.

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial::PackedKeyDma {

__aicore__ inline uint32_t FullMacroEnd(const PagedTilingData& t, const Tasks::Coord& work)
{
    const uint32_t end = SharedDma::FullMacroEnd(t, work);
    if (end < work.endMacro) {
        const uint32_t count = Extent(t, work.band, end);
        const uint64_t paddedEnd = (static_cast<uint64_t>(end) + 1U) * kMacroColumns;
        // A partial logical tail may still occupy every physical page of a macro.
        // Read those pages intact while retaining the true Score extent and mask.
        if (PagedAlignUp(count, t.summariesPerPage) == kMacroColumns && paddedEnd <= t.seqK &&
            paddedEnd / t.summariesPerPage <= t.pageCols) {
            return end + 1U;
        }
    }
    return end;
}

constexpr uint32_t kKeyNzRows = 128U;
constexpr uint32_t kKeyNzC0Bytes = 32U;
constexpr uint32_t kKeyNzFragments = kDimension / kKeyNzC0Bytes;
constexpr uint32_t kKeyNzPitch = kKeyNzRows + kKeyNzFragments;
constexpr uint32_t kKeyNzPanelBytes = kKeyNzPitch * kDimension;

__simd_vf__ inline void PreparePageOffsets(__ubuf__ uint32_t* offsets, __ubuf__ uint32_t* invalidCount,
                                           __ubuf__ uint32_t* pages, uint32_t scale, uint32_t pageLimit)
{
    uint32_t count = 32U;
    auto active = MicroAPI::UpdateMask<uint32_t>(count);
    MicroAPI::RegTensor<uint32_t> ids, scaled, limit, one, zero, invalid, total;
    MicroAPI::MaskReg outside;
    MicroAPI::LoadAlign(ids, pages);
    MicroAPI::Duplicate(limit, pageLimit);
    MicroAPI::Duplicate(one, 1U);
    MicroAPI::Duplicate(zero, 0U);
    MicroAPI::Compare<uint32_t, CMPMODE::GE>(outside, ids, limit, active);
    MicroAPI::Select(invalid, one, zero, outside);
    MicroAPI::Reduce<MicroAPI::ReduceType::SUM>(total, invalid, active);
    MicroAPI::Muls(scaled, ids, scale, active);
    MicroAPI::StoreAlign(offsets, scaled, active);
    count = 1U;
    auto single = MicroAPI::UpdateMask<uint32_t>(count);
    MicroAPI::StoreAlign(invalidCount, total, single);

    // Preserve merged DMA whenever the AIV half contains adjacent physical pages.
    count = 15U;
    auto pairs = MicroAPI::UpdateMask<uint32_t>(count);
    MicroAPI::RegTensor<uint32_t> nextIndex, nextId, expected;
    MicroAPI::Arange(reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(nextIndex), 16);
    MicroAPI::Gather(ids, pages, nextIndex, pairs);
    MicroAPI::Adds(nextIndex, nextIndex, 1U, pairs);
    MicroAPI::Gather(nextId, pages, nextIndex, pairs);
    MicroAPI::Adds(expected, ids, 1U, pairs);
    MicroAPI::Compare<uint32_t, CMPMODE::EQ>(outside, nextId, expected, pairs);
    MicroAPI::Select(invalid, one, zero, outside);
    MicroAPI::Reduce<MicroAPI::ReduceType::SUM>(total, invalid, pairs);
    MicroAPI::StoreAlign(invalidCount + 8U, total, single);
}

__simd_vf__ inline void PackKeyNz128(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src)
{
    constexpr uint32_t elementsPerBlock = kKeyNzC0Bytes / sizeof(uint16_t);
    constexpr uint32_t elementsPerRow = kDimension / sizeof(uint16_t);
    auto mask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    for (uint32_t row = 0U; row < kKeyNzRows; ++row) {
        MicroAPI::RegTensor<uint16_t> value;
        MicroAPI::LoadAlign<uint16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(value, src + row * elementsPerRow, 1U,
                                                                               mask);
        MicroAPI::StoreAlign<uint16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + row * elementsPerBlock, value,
                                                                                kKeyNzPitch, mask);
    }
}

#define IRS_SPLIT_KEY_PAGE_DMA 1
#include "resident_page_table_dma.inc"
#undef IRS_SPLIT_KEY_PAGE_DMA

#define IRS_PACKED_KEY_STAGES 1
#include "resident_page_dma_stages.inc"
#undef IRS_PACKED_KEY_STAGES

}  // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial::PackedKeyDma

#endif
