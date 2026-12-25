#pragma once
#include "../../common/pool_key_indexer_plan.h"

namespace pki_blocks {
namespace wire = pki_plan;

__aicore__ inline uint32_t Q8Stride(uint32_t pools, uint32_t parts)
{
    constexpr uint32_t align = wire::ShardAlignment;
    const uint32_t group = parts == wire::LocalShards ? wire::LocalShards * align : wire::MinMixedQ8Parts * align;
    return (pools + group - 1) / group * align;
}

template <class WordPtr>
__aicore__ inline bool CanShardQ8(WordPtr req, uint32_t parts)
{
    constexpr uint32_t budget = wire::Slots - 1;
    const uint32_t stride = Q8Stride(req[wire::FastPools], parts), start = req[wire::FastStart];
    const uint32_t lastOrigin = (parts - 1) * stride;
    // All eight rows must fill every list, and every shard-local ID must fit in u16.
    return stride >= budget && stride <= wire::LegacyMaxPools && start / wire::PoolTokens >= lastOrigin + budget &&
           (start + wire::LaunchRows - 1) / wire::PoolTokens <= lastOrigin + wire::LegacyMaxPools;
}

// Partition only at the measured page/length admission point. Spend extra
// slots on the longest shards, preserving the shard-local u16 limit.
template <class WordPtr>
__aicore__ inline bool PlanQ8Mixed(WordPtr batch, uint32_t cores, uint32_t page, uint32_t* parts)
{
    constexpr uint32_t batches = wire::DecodeBatch, minParts = wire::MinMixedQ8Parts;
    if (!wire::CanUseMixedQ8(cores, page)) return false;
    uint32_t used = 0, costs[batches]{};
    for (uint32_t b = 0; b < batches; ++b) {
        const auto req = batch + b * wire::BatchWords;
        if (req[wire::FastPools] < wire::MinMixedQ8Pools || !CanShardQ8(req, wire::LocalShards)) return false;
        parts[b] = CanShardQ8(req, minParts) ? minParts : wire::LocalShards;
        if (parts[b] == minParts) costs[b] = Q8Stride(req[wire::FastPools], minParts);
        used += parts[b];
    }
    if (used > cores) return false;
    for (; used < cores; ++used) {
        uint32_t best = 0;
        for (uint32_t b = 1; b < batches; ++b) {
            if (costs[b] > costs[best]) best = b;
        }
        if (!costs[best]) break;
        parts[best] = wire::LocalShards;
        costs[best] = 0;
    }
    return true;
}

// With a request-local rendezvous, short shards can publish raw keys;
// workspace-backed 32-bit IDs also allow three shards beyond 192K pools.
template <class WordPtr>
__aicore__ inline bool PlanQ8Narrow(WordPtr records, uint32_t batches, uint32_t* parts)
{
    constexpr uint32_t minParts = wire::MinMixedQ8Parts, maxParts = wire::LocalShards;
    const uint32_t base = batches * maxParts <= wire::BalancedCoreGroups ? maxParts : minParts;
    uint32_t costs[wire::DecodeBatch]{};
    for (uint32_t b = 0; b < batches; ++b) {
        const auto rec = records + b * wire::BatchWords;
        const uint32_t g = rec[wire::FastPools];
        if (g < 4096 || !wire::SafeDecodeSplit(g, rec[wire::FastStart], base)) return false;
        parts[b] = base;
        if (base < maxParts && wire::SafeDecodeSplit(g, rec[wire::FastStart], maxParts))
            costs[b] = wire::DecodeStride(g, base);
    }
    for (uint32_t used = base * batches; used < wire::BalancedCoreGroups; ++used) {
        uint32_t best = 0;
        for (uint32_t b = 1; b < batches; ++b) {
            if (costs[b] > costs[best]) best = b;
        }
        if (!costs[best]) break;
        parts[best] = maxParts;
        costs[best] = 0;
    }
    return true;
}
}  // namespace pki_blocks
