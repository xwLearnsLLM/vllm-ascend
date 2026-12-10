/* Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under CANN Open Software License Agreement v2.0. */
#ifndef FLASHINFER_MIXED_QUANT_FLASH_ATTN_TILING_H
#define FLASHINFER_MIXED_QUANT_FLASH_ATTN_TILING_H

#include <cstdint>
#include <cstring>

namespace mixed_quant_flash_attn {
enum class KvLayout : int32_t { BNBD, BBND, NZ, Invalid };

inline KvLayout ParseKvLayout(const char* layout)
{
    if (layout != nullptr) {
        if (std::strcmp(layout, "PA_BNBD") == 0) return KvLayout::BNBD;
        if (std::strcmp(layout, "PA_BBND") == 0) return KvLayout::BBND;
        if (std::strcmp(layout, "PA_NZ") == 0) return KvLayout::NZ;
    }
    return KvLayout::Invalid;
}

constexpr int32_t kQueryTile = 32;
constexpr int32_t kDecodeQueryTile = 16;
constexpr int32_t kHeadDim128 = 128;
constexpr int32_t kHeadDim256 = 256;
constexpr int32_t kKvTileD128 = 512;
constexpr int32_t kKvTileD256 = 256;
constexpr int32_t kLseAlign = 8;
constexpr int32_t kRecordWords = 16;
constexpr int32_t kFdReduceRows = 4;

// The kernel entry uses KERNEL_TYPE_MIX_AIC_1_2 and assigns two AIVs to each AIC.
constexpr int32_t kVectorCoresPerCube = 2;

constexpr bool HasMixedCoreRatio(int64_t cube, int64_t vector)
{
    return cube > 0 && vector == cube * kVectorCoresPerCube;
}

constexpr uint32_t KvOutputBufferBytes(uint32_t alignedHeadDim, uint32_t kvTile)
{
    // One antiquant output slot, including the space reserved for scaling data.
    return alignedHeadDim * kvTile / 2 + 1024;
}

constexpr int64_t MaxFdSplits(uint32_t headDim, uint32_t kvTile)
{
    // Reserve LSE and three output tiles before charging max and sum per split.
    return (static_cast<int64_t>(KvOutputBufferBytes(headDim, kvTile) / sizeof(float)) -
            kFdReduceRows * (kLseAlign + 3LL * headDim)) /
           (2 * kFdReduceRows * kLseAlign);
}

struct ConfigParams {
    int32_t s1;
    int32_t s2;
    int32_t d;
    int32_t dv;
};

#define Config_S1Aligned16_S2Aligned512_DAligned128_DVAligned128 0
#define Config_S1Aligned32_S2Aligned512_DAligned128_DVAligned128 1
#define Config_S1Aligned16_S2Aligned256_DAligned256_DVAligned256 2
#define Config_S1Aligned32_S2Aligned256_DAligned256_DVAligned256 3

// Config values index this table directly.
static constexpr ConfigParams ConfigValue[] = {
    {kDecodeQueryTile, kKvTileD128, kHeadDim128, kHeadDim128},
    {kQueryTile, kKvTileD128, kHeadDim128, kHeadDim128},
    {kDecodeQueryTile, kKvTileD256, kHeadDim256, kHeadDim256},
    {kQueryTile, kKvTileD256, kHeadDim256, kHeadDim256},
};

inline uint8_t SelectKernelConfig(int64_t dim, int64_t maxQueryLength)
{
    const bool decode = maxQueryLength == 1;
    if (dim == kHeadDim256) {
        return decode ? Config_S1Aligned16_S2Aligned256_DAligned256_DVAligned256
                      : Config_S1Aligned32_S2Aligned256_DAligned256_DVAligned256;
    }
    return decode ? Config_S1Aligned16_S2Aligned512_DAligned128_DVAligned128
                  : Config_S1Aligned32_S2Aligned512_DAligned128_DVAligned128;
}

constexpr bool EnableFlashDecode(int64_t maxKvLength, int32_t kvRows)
{
    return maxKvLength == -1 || maxKvLength > kvRows;
}

constexpr bool SupportedHeadDim(int64_t dim)
{
    return dim == kHeadDim128 || dim == kHeadDim256;
}

// QFA records: header, all section/AIC records, then all section/AIV records.
enum HeaderWord { Sections, HasFd, QueryTileRows, KvTile, CubeCores, VectorCores, IsS1G, NeedInitOutput = 15 };
enum FaWord { BnBegin, MBegin, S2Begin, BnEnd, MEnd, S2End, FirstPartial };
enum FdWord { FdBn, FdM, FdPartial, FdSplits, FdRow, FdRows };

constexpr int32_t kStatsWords = kQueryTile * kLseAlign;
template <int32_t HeadDim>
constexpr int32_t kPartialWords = 2 * kStatsWords + kQueryTile * HeadDim;

// Ascend950 reserves up to 108 core records (36 AIC + 72 AIV) per (batch, head) section,
// matching MAX_ASCEND950_CORES and Python schedule_capacity().
constexpr int64_t kScheduleRecordsPerBatchHead = 108;
constexpr int64_t kScheduleAlignmentWords = 4096;

constexpr int64_t ScheduleCapacity(int64_t batch, int64_t heads)
{
    return (kRecordWords * (1 + kScheduleRecordsPerBatchHead * batch * heads) + kScheduleAlignmentWords - 1) /
           kScheduleAlignmentWords * kScheduleAlignmentWords;
}

struct CacheStrides {
    int64_t page;
    int64_t head;
};

struct MixedQuantFlashAttnTiling {
    CacheStrides k;
    CacheStrides v;
    CacheStrides kScale;
    CacheStrides vScale;
    int32_t tokens;
    int32_t queryHeads;
    int32_t kvHeads;
    int32_t pages;
    int32_t pageTokens;
    int32_t pageSlots;
    int32_t batch;
    int32_t cubeCores;
    int32_t metadataWords;
    int32_t maskMode;
    int32_t hasUsedQuery;
    int32_t returnLse;
    int32_t maxQueryLength;
    int32_t maxKvLength;
    float softmaxScale;
    int32_t headDim;
    KvLayout kvLayout;
    int32_t scaleIsE8M0;
};
}  // namespace mixed_quant_flash_attn

#endif
