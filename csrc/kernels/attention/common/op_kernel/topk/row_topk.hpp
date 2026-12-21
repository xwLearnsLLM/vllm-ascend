// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#ifndef ATTENTION_COMMON_ROW_TOPK_HPP
#define ATTENTION_COMMON_ROW_TOPK_HPP

#include <cstdint>
#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "topk_fp32.hpp"

namespace Attention::Common::TopK {
namespace SparseTopK = Fp32;
using namespace AscendC;

// Tile and ISA capacities shared by the row selection callers.
constexpr uint32_t kScoreTile = 1024U;
constexpr uint32_t kRadixTile = 8192U;
constexpr uint32_t kMaxTopK = SparseTopK::kMaxKeepCount;
constexpr uint32_t kNativeTopK = 512U;
constexpr uint32_t kSmallHeapMaxTopK = 7U;
constexpr uint32_t kDmaBlockBytes = 32U;
constexpr uint32_t kWorkspaceAlignment = 4U * 1024U;
constexpr uint32_t kPairElements = 2U;
constexpr uint32_t kRadixBlockElements = SparseTopK::kHistogramInputElements;
constexpr uint32_t kSmallRadixMinElements = SparseTopK::kKeyLanes;

__aicore__ constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

// Compact positions are bounded independently of the maximum row length.
struct WidePrefixWorkspace {
    static constexpr uint32_t kMaxElements = 6U * kRadixTile;
    static constexpr uint32_t kMaxPositions = kRadixTile;
    static constexpr uint32_t kPositions = kMaxElements * sizeof(uint32_t);
    static constexpr uint32_t kHistogram = kPositions + kMaxPositions * sizeof(uint32_t);
    static constexpr uint32_t kBytes =
        kHistogram + SparseTopK::DefaultHighPrefixWorkspace::kCountOffset * sizeof(uint32_t) + kDmaBlockBytes;
};
static_assert(WidePrefixWorkspace::kMaxElements < UINT16_MAX);

struct StreamTopKWorkspace {
    static constexpr uint32_t kSeed = kRadixTile;
    static constexpr uint32_t kScan = (3U * kRadixTile) / 2U;
    static constexpr uint32_t kRefreshSlack = 3U * kScoreTile;
    static constexpr uint32_t kCapacity = 2U * kRadixTile;
    static constexpr uint32_t kIds = kCapacity * sizeof(uint32_t);
    static constexpr uint32_t kTile = 2U * kIds;
    static constexpr uint32_t kHistogram = kTile + 2U * kScan * sizeof(float);
    static constexpr uint32_t kBytes =
        kHistogram + SparseTopK::DefaultHighPrefixWorkspace::kCountOffset * sizeof(uint32_t) + kDmaBlockBytes;
};

struct SelectionWorkspace {
    static constexpr uint32_t kScore = 0U;
    static constexpr uint32_t kIndex = kScore + kScoreTile * sizeof(float);
    static constexpr uint32_t kSort = kIndex + kScoreTile * sizeof(uint32_t);
    static constexpr uint32_t kChunk = kSort + kRadixTile * sizeof(uint32_t);
    static constexpr uint32_t kRetained = kChunk + kScoreTile * kPairElements * sizeof(float);
    static constexpr uint32_t kMerge = kRetained + kRadixTile * sizeof(uint32_t) + kDmaBlockBytes;
    static constexpr uint32_t kJointExtra = kMaxTopK / kPairElements;
    static constexpr uint32_t kOrderValues = kMerge + (kRadixTile + kJointExtra) * sizeof(uint32_t);
    static constexpr uint32_t kOrdinaryIds = kOrderValues + kMaxTopK * sizeof(float);
    static constexpr uint32_t kOrderIds = AlignUp(
        kOrdinaryIds > WidePrefixWorkspace::kBytes ? kOrdinaryIds : WidePrefixWorkspace::kBytes, kDmaBlockBytes);
    static constexpr uint32_t kBytes = AlignUp(kOrderIds + (kMaxTopK + 8U) * sizeof(uint32_t), kWorkspaceAlignment);
};
static_assert(SelectionWorkspace::kOrderIds >= SelectionWorkspace::kOrdinaryIds + kMaxTopK * sizeof(uint32_t));
static_assert(SelectionWorkspace::kOrdinaryIds % kDmaBlockBytes == 0U);
static_assert(SelectionWorkspace::kOrderIds % kDmaBlockBytes == 0U);
static_assert(SelectionWorkspace::kOrderIds >= SparseTopK::kWorkspaceBytes);
static_assert(SelectionWorkspace::kOrderIds >= StreamTopKWorkspace::kBytes);
constexpr float kInvalidScore = -__builtin_inff();  // Lowest ordered score; visibility is bounded separately.
// 相同分数保留逻辑编号升序，稳定基数排序维持平局次序。
constexpr Reg::CastTrait kIdIntToFloat = {Reg::RegLayout::UNKNOWN, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_ROUND};

__aicore__ inline uint32_t Min(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

__aicore__ inline uint32_t Align32(uint32_t value)
{
    return (value + 31U) / 32U * 32U;
}

__simd_vf__ void ExtractAscendingIds(__ubuf__ uint32_t* indices, __ubuf__ uint32_t* sortedPairs, uint32_t topK)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    for (uint32_t offset = 0U; offset < topK; offset += 64U) {
        Reg::RegTensor<uint32_t> gatherIndex;
        Reg::RegTensor<uint32_t> ids;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(gatherIndex), static_cast<int32_t>(offset));
        Reg::Muls(gatherIndex, gatherIndex, 2U, all);
        Reg::Adds(gatherIndex, gatherIndex, 1U, all);
        Reg::Gather(ids, sortedPairs, gatherIndex, all);
        Reg::StoreAlign<uint32_t>(indices + offset, ids, all);
    }
}

enum class IdSortLayout { HeapLiveIds, IndexedKeys };

// 各布局共用负编号排序输入及无效尾部，键或哨兵决定候选有效性。
template <IdSortLayout layout>
__simd_vf__ void PrepareIdsSort(__ubuf__ float* values, __ubuf__ uint32_t* indices, __ubuf__ uint32_t* source,
                                uint32_t retained, uint32_t alignedCount, __ubuf__ uint32_t* selected = nullptr,
                                uint32_t inputCount = 0U)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> retainedLimit, zero, invalidId;
    Reg::RegTensor<float> negativeInfinity;
    Reg::Duplicate(retainedLimit, retained);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(invalidId, 0xffffffffU);
    Reg::Duplicate(negativeInfinity, -__builtin_inff());
    Reg::RegTensor<uint32_t> inputLimit;
    if constexpr (layout == IdSortLayout::IndexedKeys) {
        Reg::Duplicate(inputLimit, inputCount);
    }
    for (uint32_t offset = 0U; offset < alignedCount; offset += 64U) {
        Reg::RegTensor<uint32_t> lanes, ids;
        Reg::RegTensor<float> idFloat, negativeId;
        Reg::MaskReg valid;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lanes), static_cast<int32_t>(offset));
        Reg::Compare<uint32_t, CMPMODE::LT>(valid, lanes, retainedLimit, all);
        if constexpr (layout == IdSortLayout::IndexedKeys) {
            Reg::RegTensor<uint32_t> safeIds, key;
            Reg::MaskReg inRange, hasKey;
            Reg::LoadAlign<uint32_t>(ids, selected + offset);
            Reg::Compare<uint32_t, CMPMODE::LT>(inRange, ids, inputLimit, all);
            Reg::And(inRange, inRange, valid, all);
            Reg::Select(safeIds, ids, zero, inRange);
            Reg::Gather(key, source, safeIds, all);
            Reg::Compare<uint32_t, CMPMODE::GT>(hasKey, key, zero, all);
            Reg::And(valid, inRange, hasKey, all);
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat, reinterpret_cast<Reg::RegTensor<int32_t>&>(safeIds), all);
        } else {
            // Load live heap IDs before overwriting this block in place.
            // Padded lanes use initialized slot zero; an empty heap is never read.
            Reg::RegTensor<uint32_t> safePositions;
            Reg::Select(safePositions, lanes, zero, valid);
            if (retained != 0U) {
                Reg::Gather(ids, source, safePositions, all);
            } else {
                Reg::Duplicate(ids, 0U);
            }
        }
        if constexpr (layout != IdSortLayout::IndexedKeys) {
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat, reinterpret_cast<Reg::RegTensor<int32_t>&>(ids), all);
        }
        Reg::Muls(negativeId, idFloat, -1.0F, all);
        Reg::Select(negativeId, negativeId, negativeInfinity, valid);
        Reg::Select(ids, ids, invalidId, valid);
        Reg::StoreAlign<float>(values + offset, negativeId, all);
        Reg::StoreAlign<uint32_t>(indices + offset, ids, all);
    }
}

// 合并编号写入临时区，所有旧映射读取完成后再回写。
enum class GatherResult { Keys, SortKeys };

template <GatherResult Result = GatherResult::Keys>
__simd_vf__ void GatherMergedCandidates(__ubuf__ uint32_t* outKeys, __ubuf__ uint32_t* mergedIds,
                                        __ubuf__ uint32_t* selectedPositions, __ubuf__ uint32_t* candidateKeys,
                                        __ubuf__ uint32_t* previousIds, uint32_t previousCount, uint32_t physicalPrefix,
                                        uint32_t topK, uint32_t count, uint32_t start)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> zero, previousLimit, prefixLimit, topKLimit, countLimit, invalidId;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(previousLimit, previousCount);
    Reg::Duplicate(prefixLimit, physicalPrefix);
    Reg::Duplicate(topKLimit, topK);
    Reg::Duplicate(countLimit, count);
    Reg::Duplicate(invalidId, UINT32_MAX);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t offset = 0U; offset < (topK + 63U) / 64U * 64U; offset += 64U) {
        Reg::RegTensor<uint32_t> positions, lanes, safePositions, safeOld, newPositions;
        Reg::RegTensor<uint32_t> key, id, newId;
        Reg::MaskReg inTopK, inCount, isOld, valid, hasKey;
        Reg::LoadAlign<uint32_t>(positions, selectedPositions + offset);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lanes), static_cast<int32_t>(offset));
        Reg::Compare<uint32_t, CMPMODE::LT>(inTopK, lanes, topKLimit, all);
        Reg::Compare<uint32_t, CMPMODE::LT>(inCount, positions, countLimit, all);
        Reg::And(valid, inTopK, inCount, all);
        Reg::Select(safePositions, positions, zero, valid);
        Reg::Compare<uint32_t, CMPMODE::LT>(isOld, safePositions, previousLimit, all);
        Reg::Select(safeOld, safePositions, zero, isOld);
        Reg::Gather(key, candidateKeys, safePositions, all);
        Reg::Gather(id, previousIds, safeOld, all);
        // Prefix holes contain zero keys, so their wrapped new IDs are masked below.
        Reg::Sub(newPositions, safePositions, prefixLimit, all);
        Reg::Adds(newId, newPositions, start, all);
        Reg::Select(id, id, newId, isOld);
        Reg::Compare<uint32_t, CMPMODE::GT>(hasKey, key, zero, all);
        Reg::And(valid, valid, hasKey, all);
        if constexpr (Result == GatherResult::SortKeys) {
            Reg::RegTensor<float> idFloat, negativeId, negativeInfinity;
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat, reinterpret_cast<Reg::RegTensor<int32_t>&>(id), all);
            Reg::Muls(negativeId, idFloat, -1.0F, all);
            Reg::Duplicate(negativeInfinity, -__builtin_inff());
            Reg::Select(negativeId, negativeId, negativeInfinity, valid);
            Reg::StoreAlign<float>(reinterpret_cast<__ubuf__ float*>(outKeys) + offset, negativeId, all);
        } else {
            Reg::Select(key, key, zero, valid);
            Reg::StoreAlign<uint32_t>(outKeys + offset, key, all);
        }
        Reg::Select(id, id, invalidId, valid);
        Reg::StoreAlign<uint32_t>(mergedIds + offset, id, all);
    }
}

__simd_vf__ void CopyPaddedWords(__ubuf__ uint32_t* dest, __ubuf__ uint32_t* source, uint32_t count)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t offset = 0U; offset < (count + 63U) / 64U * 64U; offset += 64U) {
        Reg::RegTensor<uint32_t> id;
        Reg::LoadAlign<uint32_t>(id, source + offset);
        Reg::StoreAlign<uint32_t>(dest + offset, id, all);
    }
}

// 小分数或同分的大编号更差，平局优先保留小编号。
__aicore__ inline bool ScoreWorse(float a, uint32_t ai, float b, uint32_t bi)
{
    return a < b || (a == b && ai > bi);
}

__simd_vf__ void CompactWideHighPrefix(__ubuf__ uint32_t* positions, __ubuf__ uint32_t* keys,
                                       __ubuf__ uint32_t* histogram, uint32_t aligned)
{
    using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
    SparseTopK::Detail::CompactHighPrefixPositions(positions, keys, histogram + Offsets::kBucket0Offset,
                                                   histogram + Offsets::kBucket1Offset,
                                                   histogram + Offsets::kCountOffset, aligned);
}

template <typename ScoreT, bool IncludeThreshold = false>
__simd_vf__ void CompactValidIds(__ubuf__ uint32_t* output, __ubuf__ ScoreT* scores, uint32_t count, ScoreT threshold)
{
    using SparseTopK::kKeyLanes;
    Reg::RegTensor<ScoreT> limit;
    Reg::Duplicate(limit, threshold);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore unalign;
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<ScoreT> values;
        Reg::RegTensor<uint32_t> id, packed;
        Reg::MaskReg valid;
        Reg::LoadAlign(values, scores + offset);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(id), static_cast<int32_t>(offset));
        if constexpr (IncludeThreshold) {
            Reg::Compare<ScoreT, CMPMODE::GE>(valid, values, limit, active);
        } else {
            Reg::Compare<ScoreT, CMPMODE::GT>(valid, values, limit, active);
        }
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, id, valid);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(output, packed, unalign);
    }
    Reg::StoreUnAlignPost(output, unalign);
}

template <bool Full>
__simd_callee__ inline void SqueezeStreamPositions(__ubuf__ uint32_t* positions, __ubuf__ float* raw,
                                                   __ubuf__ uint32_t* countOut, uint32_t count, float threshold,
                                                   float futureFloor)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> cut, floor;
    Reg::RegTensor<uint32_t> ids, step;
    Reg::Duplicate(cut, threshold);
    Reg::Duplicate(floor, futureFloor);
    Reg::Duplicate(step, kKeyLanes);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(ids), 0);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore unalign;
    for (uint32_t offset = 0; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = all;
        if constexpr (!Full) active = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<float> values;
        Reg::RegTensor<uint32_t> packed;
        Reg::MaskReg selected, aboveFloor;
        Reg::LoadAlign(values, raw + offset);
        Reg::Compare<float, CMPMODE::GT>(selected, values, cut, active);
        Reg::Compare<float, CMPMODE::GE>(aboveFloor, values, floor, active);
        Reg::And(selected, selected, aboveFloor, all);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, ids, selected);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(positions, packed, unalign);
        Reg::Add(ids, ids, step, all);
    }
    Reg::StoreUnAlignPost(positions, unalign);
    asc_mem_bar(VST_VLD);
    asc_storealign_squeeze_status(countOut);
    asc_mem_bar(VST_LD);
}

template <bool FromRaw, bool Refresh, bool Positive = false>
__simd_callee__ inline void GatherStreamCandidatesInline(__ubuf__ uint32_t* destKeys, __ubuf__ uint32_t* destIds,
                                                         __ubuf__ uint32_t* inputKeys, __ubuf__ uint32_t* inputIds,
                                                         __ubuf__ uint32_t* selected, uint32_t count, uint32_t start)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> zero, signBit, ones, base;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(signBit, 0x80000000U);
    Reg::Duplicate(ones, UINT32_MAX);
    Reg::Duplicate(base, start);
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<uint32_t> position, key, id;
        Reg::LoadAlign(position, selected + offset);
        Reg::Select(position, position, zero, active);
        Reg::Gather(key, inputKeys, position, all);
        if constexpr (FromRaw && Positive) {
            Reg::Xor(key, key, signBit, all);
        } else if constexpr (FromRaw) {
            Reg::RegTensor<float> zeroFloat;
            Reg::Duplicate(zeroFloat, 0.0f);
            SparseTopK::EncodeFp32Key(key, key, zero, signBit, ones, zeroFloat, all);
        }
        if constexpr (Refresh) {
            Reg::Gather(id, inputIds, position, all);
        } else {
            Reg::Add(id, position, base, all);
        }
        Reg::Select(key, key, zero, active);
        Reg::StoreAlign(destKeys + offset, key, all);
        Reg::StoreAlign(destIds + offset, id, all);
    }
}

template <bool FromRaw, bool Refresh>
__simd_vf__ void GatherStreamCandidates(__ubuf__ uint32_t* destKeys, __ubuf__ uint32_t* destIds,
                                        __ubuf__ uint32_t* inputKeys, __ubuf__ uint32_t* inputIds,
                                        __ubuf__ uint32_t* selected, uint32_t count, uint32_t start)
{
    GatherStreamCandidatesInline<FromRaw, Refresh>(destKeys, destIds, inputKeys, inputIds, selected, count, start);
}

template <bool FindGreater>
__simd_callee__ inline void ProbeStreamData(__ubuf__ uint32_t* input, __ubuf__ uint32_t* flag, uint32_t count,
                                            uint32_t reference)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    auto none = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALLF>();
    Reg::RegTensor<uint32_t> one, zero, limit;
    Reg::Duplicate(one, 1U);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(limit, reference);
    Reg::MaskReg seen = none;
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        Reg::RegTensor<uint32_t> key;
        Reg::MaskReg selected;
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::LoadAlign(key, input + offset);
        if constexpr (FindGreater) {
            Reg::Compare<float, CMPMODE::GT>(selected, reinterpret_cast<Reg::RegTensor<float>&>(key),
                                             reinterpret_cast<Reg::RegTensor<float>&>(limit), active);
        } else {
            Reg::Compare<uint32_t, CMPMODE::NE>(selected, key, limit, active);
        }
        Reg::Or(seen, seen, selected, all);
    }
    Reg::RegTensor<uint32_t> lanes, sum;
    Reg::Select(lanes, one, zero, seen);
    Reg::Reduce<Reg::ReduceType::SUM>(sum, lanes, all);
    uint32_t lane = 1U;
    auto single = Reg::UpdateMask<uint32_t>(lane);
    Reg::StoreAlign(flag, sum, single);
}

__simd_vf__ void DetectStreamUniformSeed(__ubuf__ uint32_t* input, __ubuf__ uint32_t* flag, uint32_t count,
                                         uint32_t key)
{
    ProbeStreamData<false>(input, flag, count, key);
}

__simd_vf__ void InitUniformStream(__ubuf__ uint32_t* keys, __ubuf__ uint32_t* ids, uint32_t keep, uint32_t key)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> reference, zero;
    Reg::Duplicate(reference, key);
    Reg::Duplicate(zero, 0U);
    for (uint32_t offset = 0U; offset < keep; offset += kKeyLanes) {
        uint32_t remaining = keep - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<uint32_t> id, values;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(id), static_cast<int32_t>(offset));
        Reg::Select(values, reference, zero, active);
        Reg::StoreAlign(keys + offset, values, all);
        Reg::StoreAlign(ids + offset, id, all);
    }
}

template <uint32_t Scan, bool Positive, bool Uniform = false>
__simd_vf__ void AppendStreamCandidates(__ubuf__ uint32_t* destKeys, __ubuf__ uint32_t* destIds, __ubuf__ uint32_t* raw,
                                        __ubuf__ uint32_t* positions, __ubuf__ uint32_t* countOut, uint32_t count,
                                        uint32_t start, float threshold, float futureFloor)
{
    if constexpr (Uniform) {
        ProbeStreamData<true>(raw, countOut, count, __builtin_bit_cast(uint32_t, threshold));
        asc_mem_bar(VST_LD);
    }
    if (!Uniform || countOut[0] != 0U) {
        if (count == Scan) {
            SqueezeStreamPositions<true>(positions, reinterpret_cast<__ubuf__ float*>(raw), countOut, count, threshold,
                                         futureFloor);
        } else {
            SqueezeStreamPositions<false>(positions, reinterpret_cast<__ubuf__ float*>(raw), countOut, count, threshold,
                                          futureFloor);
        }
        const uint32_t accepted = countOut[0] / sizeof(uint32_t);
        GatherStreamCandidatesInline<true, false, Positive>(destKeys, destIds, raw, nullptr, positions, accepted,
                                                            start);
    }
}

__simd_vf__ void FindStreamFutureFloor(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output, uint32_t count)
{
    SparseTopK::Detail::PrefixStageFence();
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> floor;
    Reg::Duplicate(floor, UINT32_MAX);
    for (uint32_t offset = 0U; offset < count; offset += SparseTopK::kKeyLanes) {
        Reg::RegTensor<uint32_t> value;
        Reg::MaskReg less;
        Reg::LoadAlign(value, input + offset);
        Reg::Compare<uint32_t, CMPMODE::LT>(less, value, floor, all);
        Reg::Select(floor, value, floor, less);
    }
    Reg::RegTensor<uint32_t> minimum;
    Reg::Reduce<Reg::ReduceType::MIN>(minimum, floor, all);
    uint32_t one = 1U;
    auto first = Reg::UpdateMask<uint32_t>(one);
    Reg::StoreAlign(output, minimum, first);
}

enum class StreamRankMode { PrefixReady, Refresh, Final };

template <StreamRankMode Mode>
__simd_vf__ void RankStreamCandidates(__ubuf__ uint32_t* keys, __ubuf__ uint32_t* mapping, __ubuf__ uint32_t* output,
                                      __ubuf__ uint32_t* histogram, uint32_t count, uint32_t aligned, uint32_t keep)
{
    using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
    using SparseTopK::Detail::PrefixStageFence;
    auto b0 = histogram + Offsets::kBucket0Offset;
    auto b1 = histogram + Offsets::kBucket1Offset;
    auto b2 = histogram + Offsets::kBucket2Offset;
    auto b3 = histogram + Offsets::kBucket3Offset;
    auto rank = histogram + Offsets::kRankOffset;
    const uint16_t loops = aligned / kRadixBlockElements;
    if constexpr (Mode != StreamRankMode::PrefixReady) {
        SparseTopK::Detail::FindHighPrefixRank(keys, histogram, b0, b1, b2, rank, loops, aligned - keep + 1U);
    }
    SparseTopK::Detail::RefineLowSuffixRank(keys, histogram, b0, b1, b2, b3, rank, loops);
    PrefixStageFence();
    if constexpr (Mode == StreamRankMode::Final) {
        SparseTopK::Detail::GatherPrefixFinalIds(output, keys, mapping, rank, count, keep);
    } else {
        SparseTopK::Detail::GatherPrefixFinalIds<true>(output, keys, nullptr, rank, count, keep);
        PrefixStageFence();
        GatherStreamCandidatesInline<false, true>(keys, mapping, keys, mapping, output, keep, 0U);
    }
}

// Caller policies own dispatch, masking, and output.
class RowTopK {
protected:
    enum class WholeRowPrefixMode { Compact, Wide };

    enum class SelectionOutput {
        SelectedIds,
        AscendingIds,
        ConsecutiveIds,
    };

    __aicore__ inline void HeapSwap(uint32_t left, uint32_t right)
    {
        const float score = orderValues_.GetValue(left);
        const uint32_t id = orderIndices_.GetValue(left);
        orderValues_.SetValue(left, orderValues_.GetValue(right));
        orderIndices_.SetValue(left, orderIndices_.GetValue(right));
        orderValues_.SetValue(right, score);
        orderIndices_.SetValue(right, id);
    }

    // 最小堆根保存当前最差候选。
    __aicore__ inline void SiftScoreHeap(uint32_t root, uint32_t count)
    {
        while (2U * root + 1U < count) {
            uint32_t child = 2U * root + 1U;
            if (child + 1U < count && ScoreWorse(orderValues_.GetValue(child + 1U), orderIndices_.GetValue(child + 1U),
                                                 orderValues_.GetValue(child), orderIndices_.GetValue(child))) {
                ++child;
            }
            if (!ScoreWorse(orderValues_.GetValue(child), orderIndices_.GetValue(child), orderValues_.GetValue(root),
                            orderIndices_.GetValue(root))) {
                return;
            }
            HeapSwap(child, root);
            root = child;
        }
    }

    __aicore__ inline void Consider(float value, uint32_t id, uint32_t& retained)
    {
        // The caller supplies visible IDs; ordered comparison rejects NaN.
        if (!(value >= kInvalidScore)) {
            return;
        }
        if (retained < topK_) {
            uint32_t pos = retained++;
            while (pos > 0U) {
                const uint32_t parent = (pos - 1U) / 2U;
                if (!ScoreWorse(value, id, orderValues_.GetValue(parent), orderIndices_.GetValue(parent))) {
                    break;
                }
                orderValues_.SetValue(pos, orderValues_.GetValue(parent));
                orderIndices_.SetValue(pos, orderIndices_.GetValue(parent));
                pos = parent;
            }
            orderValues_.SetValue(pos, value);
            orderIndices_.SetValue(pos, id);
        } else if (ScoreWorse(orderValues_.GetValue(0U), orderIndices_.GetValue(0U), value, id)) {
            orderValues_.SetValue(0U, value);
            orderIndices_.SetValue(0U, id);
            SiftScoreHeap(0U, retained);
        }
    }

    __aicore__ inline void SelectHistoryTopKShortHeap(uint32_t group, uint32_t token, uint32_t history,
                                                      uint32_t& retained)
    {
        retained = 0U;
        const uint64_t rowOffset = ScoreOffset(group, token);
        DataCopyExtParams params{1U, static_cast<uint32_t>(history * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(score_, scores_[rowOffset], params, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < history; ++i) {
            Consider(score_.GetValue(i), i, retained);
        }
    }

    __aicore__ inline void FilterRadixCandidates(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> keys,
                                                 uint32_t aligned)
    {
        LocalTensor<uint32_t> hist = chunkSorted_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> bucket0 = hist[1U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket1 = hist[2U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket2 = hist[3U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket3 = hist[4U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> kth = hist[5U * SparseTopK::kHistogramBins];
        SparseTopK::SelectRadixWindow(ids, keys, hist, bucket0, bucket1, bucket2, bucket3, kth, topK_, aligned);
    }

    __aicore__ inline void CollectRadixHeapCandidates(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> keys,
                                                      uint32_t count, uint32_t start, uint32_t& retained)
    {
        const uint32_t candidateCount = count > topK_ ? topK_ : count;
        for (uint32_t i = 0U; i < candidateCount; ++i) {
            const uint32_t localId = count > topK_ ? ids.GetValue(i) : i;
            if (localId < count) {
                const uint32_t key = keys.GetValue(localId);
                if (key != 0U) {
                    Consider(DecodeRadixKey(key), start + localId, retained);
                }
            }
        }
    }

    __aicore__ inline void CheckUniformRadixTile(uint32_t count)
    {
        // 最大最小值及求和联合检查同分有效行，拒绝 NaN。
        constexpr uint32_t kReductionStride = kDmaBlockBytes / sizeof(float);
        ReduceMax(score_, sortTmp_, merge_, static_cast<int32_t>(count), false);
        PipeBarrier<PIPE_V>();
        ReduceMin(score_[kReductionStride], sortTmp_, merge_, static_cast<int32_t>(count), false);
        PipeBarrier<PIPE_V>();
        ReduceSum(score_[2U * kReductionStride], sortTmp_, merge_, static_cast<int32_t>(count));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float minimum = score_.GetValue(kReductionStride);
        const float maximum = score_.GetValue(0U);
        const float total = score_.GetValue(2U * kReductionStride);
        if (minimum == maximum && maximum >= kInvalidScore && total == maximum * static_cast<float>(count)) {
            selectionOutput_ = SelectionOutput::ConsecutiveIds;
            // 单窗口路径直接返回连续编号。
            return;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void SortAscendingIds(LocalTensor<uint32_t> ids,
                                                                           LocalTensor<float> scratch, uint32_t repeats)
    {
        Sort<float, true>(merge_, orderValues_, ids, scratch, repeats);
        PipeBarrier<PIPE_V>();
        ExtractAscendingIds(reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ uint32_t*>(merge_.GetPhyAddr()), topK_);
    }

    __aicore__ inline void TryAscendingRadixIds(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> keys, uint32_t count)
    {
        // 无效候选已填充负无穷及无效编号，统一按编号进行向量排序。
        const uint32_t alignedTopK = (topK_ + 63U) / 64U * 64U;
        PipeBarrier<PIPE_V>();
        PrepareIdsSort<IdSortLayout::IndexedKeys>(reinterpret_cast<__ubuf__ float*>(orderValues_.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), topK_,
                                                  alignedTopK, reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                                  count);
        PipeBarrier<PIPE_V>();
        SortAscendingIds(orderIndices_, sortTmp_, alignedTopK / 32U);
        selectionOutput_ = SelectionOutput::AscendingIds;
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline float DecodeRadixKey(uint32_t key) const
    {
        const uint32_t bits = (key & 0x80000000U) != 0U ? key ^ 0x80000000U : ~key;
        return __builtin_bit_cast(float, bits);
    }

    // 小 K 每块基数筛选后合入小堆，避免重复基数合并。
    __aicore__ inline void SelectHistoryTopKRadixHeapSmall(uint32_t group, uint32_t token, uint32_t history,
                                                           uint32_t& retained)
    {
        const uint64_t rowOffset = ScoreOffset(group, token);
        LocalTensor<uint32_t> ids = sortTmp_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> keys = merge_.ReinterpretCast<uint32_t>();
        retained = 0U;
        for (uint32_t start = 0U; start < history; start += kRadixTile) {
            const uint32_t count = Min(kRadixTile, history - start);
            const uint32_t aligned = AlignUp(count, kRadixBlockElements);
            QueueScoreTile(merge_, rowOffset + start, count, EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), count, aligned,
                                        kInvalidScore);
            PipeBarrier<PIPE_V>();
            if (count > topK_) {
                FilterRadixCandidates(ids, keys, aligned);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            CollectRadixHeapCandidates(ids, keys, count, start, retained);
        }
    }

    __aicore__ inline void QueueScoreTile(LocalTensor<float> tile, uint64_t row, uint32_t count, int32_t event)
    {
        DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        DataCopyPad(tile, scores_[row], cp, pad);
        SetFlag<HardEvent::MTE2_V>(event);
    }

    template <uint32_t Scan>
    __aicore__ inline bool TryStreamTopK(uint32_t group, uint32_t token, uint32_t history)
    {
        using WS = StreamTopKWorkspace;
        using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
        auto base = ub_.Get<uint8_t>();
        auto keys = reinterpret_cast<__ubuf__ uint32_t*>(base.GetPhyAddr());
        auto ids = reinterpret_cast<__ubuf__ uint32_t*>(base[WS::kIds].GetPhyAddr());
        auto tile = base[WS::kTile].ReinterpretCast<float>();
        auto raw = reinterpret_cast<__ubuf__ uint32_t*>(tile.GetPhyAddr());
        auto h = base[WS::kHistogram].ReinterpretCast<uint32_t>();
        auto hist = reinterpret_cast<__ubuf__ uint32_t*>(h.GetPhyAddr());
        auto output = reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr());
        const uint64_t row = ScoreOffset(group, token);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(tile, row, WS::kSeed, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SparseTopK::PrepareFp32Keys(raw, WS::kSeed, WS::kSeed, kInvalidScore);
        SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(raw, nullptr, hist, WS::kSeed, topK_);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t key = (h.GetValue(Offsets::kBucket0Offset) << SparseTopK::kHighByteShift) |
                       (h.GetValue(Offsets::kBucket1Offset) << SparseTopK::kSecondByteShift);
        if (key == 0U) return false;
        const uint32_t seedCount = topK_ + h.GetValue(Offsets::kRankOffset) - 1U;
        bool uniform = false;
        if (seedCount == WS::kSeed) {
            auto stage = tile.ReinterpretCast<uint32_t>();
            const uint32_t seedKey = stage.GetValue(0U);
            DetectStreamUniformSeed(raw, hist + Offsets::kCountOffset, WS::kSeed, seedKey);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            uniform = h.GetValue(Offsets::kCountOffset) == 0U;
            if (uniform) {
                key = seedKey;
                InitUniformStream(keys, ids, topK_, key);
            }
        }
        if (!uniform) {
            CompactWideHighPrefix(ids, raw, hist, WS::kSeed);
            PipeBarrier<PIPE_V>();
            GatherStreamCandidates<false, false>(keys, ids, raw, nullptr, ids, seedCount, 0U);
            const uint32_t padded = AlignUp(seedCount, SparseTopK::kKeyLanes);
            const uint32_t seedAligned = AlignUp(padded, kRadixBlockElements);
            if (seedAligned != padded) {
                Duplicate(base[padded * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, seedAligned - padded);
            }
            RankStreamCandidates<StreamRankMode::PrefixReady>(keys, ids, output, hist, seedCount, seedAligned, topK_);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            key = h.GetValue(Offsets::kRankOffset);
        }
        uint32_t size = AlignUp(topK_, SparseTopK::kKeyLanes);
        float futureFloor = kInvalidScore;
        bool triedFutureFloor = false;
        auto tiles = tile;
        uint32_t stage = 0U;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(tiles, row + WS::kSeed, Min(history - WS::kSeed, Scan), EVENT_ID0);
        for (uint32_t begin = WS::kSeed; begin < history; begin += Scan) {
            const uint32_t count = Min(history - begin, Scan);
            WaitFlag<HardEvent::MTE2_V>(stage == 0U ? EVENT_ID0 : EVENT_ID1);
            const uint32_t next = begin + count;
            if (next < history) {
                QueueScoreTile(tiles[(1U - stage) * Scan], row + next, Min(history - next, Scan),
                               stage == 0U ? EVENT_ID1 : EVENT_ID0);
            }
            if (size + AlignUp(count, SparseTopK::kKeyLanes) > WS::kCapacity ||
                (topK_ <= kNativeTopK && history >= 2U * WidePrefixWorkspace::kMaxElements &&
                 size > topK_ + WS::kRefreshSlack)) {
                const uint32_t aligned = AlignUp(size, kRadixBlockElements);
                if (aligned != size)
                    Duplicate(base[size * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, aligned - size);
                bool prefixReady = false;
                bool compacted = false;
                // The final ping1 DMA has finished, so ping0 is free for positions.
                if (preferFinalPrefix_ && Scan == WS::kScan && stage == 1U && next == history &&
                    size + AlignUp(count, SparseTopK::kKeyLanes) > WS::kCapacity) {
                    SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(keys, nullptr, hist, aligned, topK_);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    prefixReady = true;
                    const uint32_t compactCount = topK_ + h.GetValue(Offsets::kRankOffset) - 1U;
                    const uint32_t padded = AlignUp(compactCount, SparseTopK::kKeyLanes);
                    if (compactCount <= Scan && padded + AlignUp(count, SparseTopK::kKeyLanes) <= WS::kCapacity) {
                        const uint32_t pivot = (h.GetValue(Offsets::kBucket0Offset) << SparseTopK::kHighByteShift) |
                                               (h.GetValue(Offsets::kBucket1Offset) << SparseTopK::kSecondByteShift);
                        CompactWideHighPrefix(raw, keys, hist, aligned);
                        PipeBarrier<PIPE_V>();
                        GatherStreamCandidates<false, true>(keys, ids, keys, ids, raw, compactCount, 0U);
                        PipeBarrier<PIPE_V>();
                        key = key > pivot ? key : pivot;
                        size = padded;
                        compacted = true;
                    }
                }
                if (!compacted) {
                    if (prefixReady) {
                        RankStreamCandidates<StreamRankMode::PrefixReady>(keys, ids, output, hist, size, aligned,
                                                                          topK_);
                    } else {
                        RankStreamCandidates<StreamRankMode::Refresh>(keys, ids, output, hist, size, aligned, topK_);
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    key = h.GetValue(Offsets::kRankOffset);
                    size = AlignUp(topK_, SparseTopK::kKeyLanes);
                }
            }
            auto chunk = reinterpret_cast<__ubuf__ uint32_t*>(tiles[stage * Scan].GetPhyAddr());
            if (uniform) {
                AppendStreamCandidates<Scan, false, true>(keys + size, ids + size, chunk, ids + size,
                                                          hist + Offsets::kCountOffset, count, begin,
                                                          DecodeRadixKey(key), futureFloor);
            } else if (history >= 4U * WidePrefixWorkspace::kMaxElements && (key & SparseTopK::kKeySignBit) != 0U) {
                AppendStreamCandidates<Scan, true>(keys + size, ids + size, chunk, ids + size,
                                                   hist + Offsets::kCountOffset, count, begin, DecodeRadixKey(key),
                                                   futureFloor);
            } else {
                AppendStreamCandidates<Scan, false>(keys + size, ids + size, chunk, ids + size,
                                                    hist + Offsets::kCountOffset, count, begin, DecodeRadixKey(key),
                                                    futureFloor);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const uint32_t accepted = h.GetValue(Offsets::kCountOffset) / sizeof(uint32_t);
            size += AlignUp(accepted, SparseTopK::kKeyLanes);
            uniform = uniform && accepted == 0U;
            if (!triedFutureFloor && topK_ == kNativeTopK && next < history && accepted > WS::kRefreshSlack) {
                triedFutureFloor = true;
                // The consumed ping slot is dead; the next DMA owns the other slot.
                // K valid future scores certify that a winner cannot lie below their minimum.
                auto certificate = tiles[stage * Scan];
                const auto event = stage == 0U ? EVENT_ID0 : EVENT_ID1;
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
                QueueScoreTile(certificate, row + history - topK_, topK_, event);
                WaitFlag<HardEvent::MTE2_V>(event);
                auto words = reinterpret_cast<__ubuf__ uint32_t*>(certificate.GetPhyAddr());
                SparseTopK::PrepareFp32Keys(words, topK_, topK_, kInvalidScore);
                FindStreamFutureFloor(words, hist + Offsets::kCountOffset, topK_);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const uint32_t floorKey = h.GetValue(Offsets::kCountOffset);
                if (floorKey != 0U) futureFloor = DecodeRadixKey(floorKey);
            }
            stage = 1U - stage;
        }
        const uint32_t aligned = AlignUp(size, kRadixBlockElements);
        if (aligned != size) {
            Duplicate(base[size * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, aligned - size);
        }
        if (size == AlignUp(topK_, SparseTopK::kKeyLanes)) {
            CopyPaddedWords(output, ids, topK_);
        } else {
            RankStreamCandidates<StreamRankMode::Final>(keys, ids, output, hist, size, aligned, topK_);
        }
        selectionOutput_ = SelectionOutput::AscendingIds;
        return true;
    }

    // Wide rows keep their bounded positions workspace and exact underfill handling.
    __aicore__ inline void FinishWidePrefixTopK(LocalTensor<uint8_t> base, uint32_t history, uint32_t aligned)
    {
        using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
        auto keys = base.ReinterpretCast<uint32_t>();
        auto positions = base[WidePrefixWorkspace::kPositions].ReinterpretCast<uint32_t>();
        auto hist = base[WidePrefixWorkspace::kHistogram].ReinterpretCast<uint32_t>();
        auto input = reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr());
        auto mapping = reinterpret_cast<__ubuf__ uint32_t*>(positions.GetPhyAddr());
        auto histogram = reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr());
        SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(input, nullptr, histogram, aligned, topK_);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // After subtracting lower bins, rank - 1 is the number of extra prefix candidates.
        const uint32_t compactCount = topK_ + hist.GetValue(Offsets::kRankOffset) - 1U;
        auto output = reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr());
        if (compactCount > WidePrefixWorkspace::kMaxPositions) {
            // Key zero marks invalid entries. Valid scores include kInvalidScore,
            // whose sortable key has a nonzero high halfword.
            if ((hist.GetValue(Offsets::kBucket0Offset) | hist.GetValue(Offsets::kBucket1Offset)) == 0U) {
                Duplicate(orderIndices_, UINT32_MAX, topK_);
                PipeBarrier<PIPE_V>();
                CompactValidIds<uint32_t>(output, input, history, 0U);
            } else {
                SparseTopK::Detail::SelectLowSuffixVF<Offsets, true>(input, nullptr, histogram, output, history,
                                                                     aligned, topK_);
            }
        } else {
            CompactWideHighPrefix(mapping, input, histogram, aligned);
            SparseTopK::Detail::SelectLowSuffixVF<>(input, mapping, histogram, output, compactCount,
                                                    AlignUp(compactCount, kRadixBlockElements), topK_);
        }
    }

    template <WholeRowPrefixMode Mode>
    __aicore__ inline void SelectWholeRowPrefixTopK(uint32_t group, uint32_t token, uint32_t history)
    {
        auto base = ub_.Get<uint8_t>();
        auto keys = base.ReinterpretCast<uint32_t>();
        const uint32_t aligned = AlignUp(history, kRadixBlockElements);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(keys.ReinterpretCast<float>(), ScoreOffset(group, token), history, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), history, aligned,
                                    kInvalidScore);
        if constexpr (Mode == WholeRowPrefixMode::Wide) {
            FinishWidePrefixTopK(base, history, aligned);
        } else {
            // Dispatch guarantees supported dimensions; sparse rows receive invalid-ID padding.
            SparseTopK::SelectHighPrefixIds<>(base, orderIndices_, history, topK_);
        }
        selectionOutput_ = SelectionOutput::AscendingIds;
    }

    // A row with at most K candidates only needs preparation and final ordering.
    __aicore__ inline void SelectHistoryTopKShortRow(uint32_t group, uint32_t token, uint32_t history)
    {
        auto raw = merge_.ReinterpretCast<float>();
        DataCopyExtParams copy{1U, history * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(raw, scores_[ScoreOffset(group, token)], copy, pad);
        Duplicate(orderIndices_, UINT32_MAX, topK_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        CompactValidIds<float, true>(reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(raw.GetPhyAddr()), history, kInvalidScore);
        selectionOutput_ = SelectionOutput::AscendingIds;
    }

    // Both window fallbacks share raw tiles bounded by the existing combined-key region.
    __aicore__ inline void SelectHistoryTopKWindows(uint32_t group, uint32_t token, uint32_t history)
    {
        constexpr uint32_t combinedCapacity =
            (SelectionWorkspace::kOrderValues - SelectionWorkspace::kMerge) / sizeof(uint32_t);
        constexpr uint32_t incomingCapacity =
            (SelectionWorkspace::kMerge - SelectionWorkspace::kRetained) / sizeof(uint32_t);
        static_assert(combinedCapacity % kRadixBlockElements == 0U);
        static_assert(kRadixBlockElements % SparseTopK::kKeyLanes == 0U);
        static_assert(combinedCapacity > kMaxTopK);
        // Compacted positions may reuse the histogram storage after the final radix pass.
        static_assert(combinedCapacity * sizeof(uint32_t) <= SelectionWorkspace::kRetained - SelectionWorkspace::kSort);
        static_assert(incomingCapacity >= kRadixTile);
        // Prefix <= AlignUp(K, histogram block), so prefix + tile <= combinedCapacity.
        // At K=4096: combined capacity 10240, tile 6144, padded merge <=10240.
        static_assert((combinedCapacity - kMaxTopK) / kRadixBlockElements * kRadixBlockElements == 6144U);
        const uint32_t capacityTile = (combinedCapacity - topK_) / kRadixBlockElements * kRadixBlockElements;
        const uint32_t tile = Min(kRadixTile, capacityTile);
        const uint64_t row = ScoreOffset(group, token);
        auto positions = sortTmp_.ReinterpretCast<uint32_t>();
        auto keys = merge_.ReinterpretCast<uint32_t>();
        auto ranked = orderValues_.ReinterpretCast<uint32_t>();
        auto previousIds = orderIndices_;
        auto mergedIds = ub_.Get<uint8_t>()[SelectionWorkspace::kOrdinaryIds].ReinterpretCast<uint32_t>();
        const uint32_t tiles = history / tile + (history % tile != 0U);
        if ((tiles & 1U) != 0U) {
            previousIds = mergedIds;
            mergedIds = orderIndices_;
        }
        uint32_t retained = 0U;
        previousIds.SetValue(0U, UINT32_MAX);
        auto outKeys = reinterpret_cast<__ubuf__ uint32_t*>(ranked.GetPhyAddr());
        auto pos = reinterpret_cast<__ubuf__ uint32_t*>(positions.GetPhyAddr());
        auto input = reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr());
        for (uint32_t start = 0U; start < history;) {
            auto oldIds = reinterpret_cast<__ubuf__ uint32_t*>(previousIds.GetPhyAddr());
            auto outIds = reinterpret_cast<__ubuf__ uint32_t*>(mergedIds.GetPhyAddr());
            const uint32_t count = Min(tile, history - start);
            const uint32_t physicalPrefix = AlignUp(retained, SparseTopK::kKeyLanes);
            const uint32_t combined = physicalPrefix + count;
            const uint32_t alignedCombined = AlignUp(combined, kRadixBlockElements);
            DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyPad(merge_[physicalPrefix], scores_[row + start], copy, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (retained != 0U) {
                // Prefix copy and incoming DMA write disjoint aligned regions.
                CopyPaddedWords(input, outKeys, physicalPrefix);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SparseTopK::PrepareFp32Keys(input + physicalPrefix, count, alignedCombined - physicalPrefix, kInvalidScore);
            PipeBarrier<PIPE_V>();
            FilterRadixCandidates(positions, keys, alignedCombined);
            PipeBarrier<PIPE_V>();
            const bool terminal = start + count == history;
            if (terminal) {
                GatherMergedCandidates<GatherResult::SortKeys>(outKeys, outIds, pos, input, oldIds, retained,
                                                               physicalPrefix, topK_, combined, start);
            } else {
                GatherMergedCandidates<>(outKeys, outIds, pos, input, oldIds, retained, physicalPrefix, topK_, combined,
                                         start);
            }
            PipeBarrier<PIPE_V>();
            if (terminal) {
                // Candidate buffers are dead here; retained_ holds the final ID sort scratch.
                static_assert(SelectionWorkspace::kMerge - SelectionWorkspace::kRetained >=
                              kMaxTopK * kPairElements * sizeof(float));
                const uint32_t aligned = Align32(topK_);
                SortAscendingIds(mergedIds, retained_, aligned / 32U);
                selectionOutput_ = SelectionOutput::AscendingIds;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            auto swapIds = previousIds;
            previousIds = mergedIds;
            mergedIds = swapIds;
            retained = topK_;
            start += count;
        }
    }

    __aicore__ inline void SelectHistoryTopKRadix(uint32_t group, uint32_t token, uint32_t history)
    {
        const uint64_t rowOffset = ScoreOffset(group, token);
        LocalTensor<uint32_t> keys = sortTmp_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> ids = merge_.ReinterpretCast<uint32_t>();
        const uint32_t aligned = AlignUp(history, kRadixBlockElements);
        QueueScoreTile(sortTmp_, rowOffset, history, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CheckUniformRadixTile(history);
        if (selectionOutput_ == SelectionOutput::ConsecutiveIds) {
            return;
        }
        SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()), history, aligned,
                                    kInvalidScore);
        PipeBarrier<PIPE_V>();
        FilterRadixCandidates(ids, keys, aligned);
        TryAscendingRadixIds(ids, keys, history);
    }

    __aicore__ inline void SortIds(uint32_t retained)
    {
        const uint32_t aligned = Align32(topK_);
        auto values = reinterpret_cast<__ubuf__ float*>(orderValues_.GetPhyAddr());
        auto indices = reinterpret_cast<__ubuf__ uint32_t*>(orderIndices_.GetPhyAddr());
        // 负编号降序对应逻辑编号升序。
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PrepareIdsSort<IdSortLayout::HeapLiveIds>(values, indices, indices, retained, aligned);
        PipeBarrier<PIPE_V>();
        SortAscendingIds(orderIndices_, sortTmp_, aligned / 32U);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline uint64_t ScoreOffset(uint32_t group, uint32_t globalToken) const
    {
        return static_cast<uint64_t>(group) * scoreStrideGroup_ +
               static_cast<uint64_t>(globalToken - batchBegin_) * scoreStrideToken_;
    }

    uint32_t batchBegin_ = 0U;
    bool preferFinalPrefix_ = false;
    uint64_t scoreStrideGroup_ = 0U;
    uint64_t scoreStrideToken_ = 0U;
    uint32_t topK_ = 0U;
    SelectionOutput selectionOutput_ = SelectionOutput::SelectedIds;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<float> scores_;
    LocalTensor<float> score_, sortTmp_, chunkSorted_, retained_, merge_, orderValues_;
    LocalTensor<uint32_t> index_, orderIndices_;
};

}  // namespace Attention::Common::TopK
#endif  // ATTENTION_COMMON_ROW_TOPK_HPP
