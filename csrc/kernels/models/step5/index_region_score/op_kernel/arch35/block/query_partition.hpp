// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef INDEXER_REGION_SCORE_QUERY_PARTITION_HPP
#define INDEXER_REGION_SCORE_QUERY_PARTITION_HPP

namespace IndexerRegionScorePaged {

struct ScoreRowPartition {
    uint32_t scoreStart;
    uint32_t scoreCount;
    uint32_t sourceRowStart;
    uint32_t sourceRowCount;
    uint32_t ubRowOffset;
};

// Keep all groups and heads of a real Query row on the same AIV. The aligned
// Fixpipe window may contain preceding head rows, which the consumer skips.
__aicore__ inline ScoreRowPartition PartitionScoreRows(uint32_t queryCount, uint32_t groupCount, uint32_t heads,
                                                       uint32_t subBlock, uint32_t singleQueryOwner = 0U)
{
    const uint32_t firstQueries = (queryCount + 1U) / 2U;
    uint32_t queryStart = subBlock == 0U ? 0U : firstQueries;
    uint32_t localQueries = subBlock == 0U ? firstQueries : queryCount - firstQueries;
    if (queryCount == 1U) {
        queryStart = 0U;
        localQueries = subBlock == singleQueryOwner ? 1U : 0U;
    }
    const uint32_t scoreStart = queryStart * groupCount;
    const uint32_t scoreCount = localQueries * groupCount;
    const uint32_t firstRow = scoreStart * heads;
    const uint32_t sourceRowStart = firstRow / 16U * 16U;
    const uint32_t endRow = (scoreStart + scoreCount) * heads;
    const uint32_t sourceRowEnd = (endRow + 15U) / 16U * 16U;
    return {scoreStart, scoreCount, sourceRowStart, scoreCount == 0U ? 0U : sourceRowEnd - sourceRowStart,
            firstRow - sourceRowStart};
}

}  // namespace IndexerRegionScorePaged

#endif
