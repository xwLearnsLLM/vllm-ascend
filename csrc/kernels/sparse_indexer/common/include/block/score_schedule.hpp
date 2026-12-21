/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#ifndef FLASHINFER_SPARSE_INDEXER_BLOCK_SCORE_SCHEDULE_HPP
#define FLASHINFER_SPARSE_INDEXER_BLOCK_SCORE_SCHEDULE_HPP

#include <cstdint>

#include "catlass/detail/macros.hpp"

namespace SparseIndexer::Common::Block {

struct ScoreWorkRange {
    uint64_t first;
    uint64_t end;
};

struct GridScoreWorkRange {
    uint32_t first;
    uint32_t count;
    uint32_t remainder;
};

// parts is positive. Keep the ceiling form safe when total is near UINT64_MAX.
CATLASS_DEVICE constexpr uint64_t CeilScoreWork(uint64_t total, uint32_t parts)
{
    return total / parts + (total % parts != 0U);
}

// A policy supplies its legal-cut/reload bound and the cost of producing a plan.
// Every participant evaluates the same global bound before choosing a partition.
// parts is positive; the threshold sum must fit uint64_t for a cost comparison.
CATLASS_DEVICE constexpr bool PreferBalancedScoreWork(uint64_t total, uint64_t originalPeak, uint32_t parts,
                                                      uint64_t boundaryCost, uint64_t planningCost = 0U)
{
    return originalPeak > CeilScoreWork(total, parts) + boundaryCost + planningCost;
}

// Grid owners at the beginning receive one remainder tile each. The callers
// decide the work unit and may use the remainder to rotate the next request.
CATLASS_DEVICE constexpr GridScoreWorkRange SplitGridScoreWork(uint32_t total, uint32_t parts, uint32_t owner)
{
    const uint32_t base = total / parts;
    const uint32_t remainder = total % parts;
    const bool larger = owner < remainder;
    return {owner * base + (larger ? owner : remainder), base + (larger ? 1U : 0U), remainder};
}

// pairs is positive, cut is in [0, pairs], and total * cut fits uint64_t.
CATLASS_DEVICE constexpr uint64_t ScoreWorkTarget(uint64_t total, uint32_t pairs, uint32_t cut)
{
    return total * cut / pairs;
}

CATLASS_DEVICE constexpr ScoreWorkRange SplitScoreWork(uint64_t total, uint32_t pairs, uint32_t pair)
{
    return {ScoreWorkTarget(total, pairs, pair), ScoreWorkTarget(total, pairs, pair + 1U)};
}

// The wide model allows totals near UINT64_MAX. Split before multiplying so
// every intermediate remains representable for cut in [0, pairs].
CATLASS_DEVICE constexpr uint64_t WideScoreWorkTarget(uint64_t total, uint32_t pairs, uint32_t cut)
{
    return total / pairs * cut + (total % pairs) * cut / pairs;
}

CATLASS_DEVICE constexpr ScoreWorkRange SplitWideScoreWork(uint64_t total, uint32_t pairs, uint32_t pair)
{
    return {WideScoreWorkTarget(total, pairs, pair), WideScoreWorkTarget(total, pairs, pair + 1U)};
}

// The count + 1 entries form a nondecreasing prefix. Equal entries represent
// empty work items. A target at or beyond the total returns count.
template <class T>
CATLASS_DEVICE uint32_t FindScoreWorkItem(const T* prefix, uint32_t count, T target)
{
    uint32_t first = 0U;
    uint32_t after = count;
    while (first < after) {
        const uint32_t middle = first + (after - first) / 2U;
        if (prefix[middle + 1U] <= target) {
            first = middle + 1U;
        } else {
            after = middle;
        }
    }
    return first;
}

}  // namespace SparseIndexer::Common::Block

#endif  // FLASHINFER_SPARSE_INDEXER_BLOCK_SCORE_SCHEDULE_HPP
