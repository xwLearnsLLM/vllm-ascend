#include "kernel_operator.h"
#include "../../common/pool_key_indexer_plan.h"
namespace wire = pki_plan;
#include "pool_key_indexer_metadata_scheduler.h"

#include "pool_key_indexer_metadata_tiling.h"
#if __CCE_AICORE__ != 310
#error "A5 required"
#endif
__aicore__ inline int64_t ReadLength(GM_ADDR x, uint32_t i, uint32_t wide)
{
    return wide ? reinterpret_cast<__gm__ int64_t*>(x)[i] : reinterpret_cast<__gm__ int32_t*>(x)[i];
}
// The final 96 words are reserved for the general schedule.
__aicore__ inline void RowPlan(__gm__ uint32_t* words, uint32_t total, uint32_t group)
{
    bool sync = false;
    uint32_t b = 0;
    for (uint32_t core = 0; core < wire::CoreGroups; ++core) {
        auto job = words + wire::JobBase + wire::JobWords * core;
        uint32_t row = core * group, part = 0, merge = 0;
        if (total && total <= wire::CoreGroups / 2) {
            row = core % total;
            part = core / total;
            if (!row) b = 0;
            bool packed = words[wire::Flags] & wire::Packed;
            const auto batchCount = words[wire::Batches];
            auto records = words + wire::HeaderWords;
            if (packed) {
                while (b + 1 < batchCount && row >= records[(b + 1) * wire::BatchWords + wire::QueryBase]) ++b;
            } else {
                b = row / (total / batchCount);
            }
            auto doc = records + wire::BatchWords * b;
            uint32_t localRow = row - (packed ? doc[wire::QueryBase] : b * (total / batchCount));
            uint32_t parts = localRow < doc[wire::Rows] ? doc[wire::Parts] : 1;
            if (part >= parts) row = total;
            if (!part && parts > 1) merge = parts;
            sync |= merge != 0;
        }
        job[wire::FirstRow] = row;
        job[wire::Part] = part;
        job[wire::MergeCount] = merge;
    }
    words[wire::RowAdvance] = wire::CoreGroups * group;
    words[wire::NeedsMerge] = sync;
}

// All plans start with a 16-word header and eight words per request.
extern "C" __global__ __aicore__ void fi_pool_key_indexer_metadata(GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                                                   GM_ADDR poolTailK, GM_ADDR plan, GM_ADDR workspace,
                                                                   GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PkiMetaData);
    GET_TILING_DATA(t, tiling);
    auto words = reinterpret_cast<__gm__ uint32_t*>(plan);
    auto header = words, batches = words + wire::HeaderWords, offsets = words + wire::PrefixBase,
         tasks = words + wire::TaskBase;
    constexpr uint32_t maxTasks = wire::MaxTasks, maxMerges = 0, minTiles = UINT32_MAX;
    uint32_t batchCount = t.batches, cores = t.cores;
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t flags = t.mask & wire::FlagMask;
    const bool prefill = batchCount == 1 && !(flags & wire::Paged);
    if (!(flags & wire::General)) {
        bool fallback = false;
        if (prefill) {
            // Only dense prefill uses 16-bit WaveJob offsets.
            const auto rows = (flags & wire::HasQ) ? ReadLength(sequsedQ, 0, t.wide & 1) : t.rows;
            const auto pools = (flags & wire::HasK) ? ReadLength(sequsedK, 0, t.wide & 2) : t.capacity;
            // Equality can start in pool zero. Normalize checks the tail; Vector emits CurrentPrefix.
            fallback = rows < wire::LaunchRows || rows > t.rows || pools < rows / wire::PoolTokens ||
                       pools > wire::MaxLongPools;
        } else if (flags & wire::HasQ) {
            // Without sequsedQ the host already requires exactly six rows.
            for (uint32_t i = 0; i < batchCount; ++i) {
                if (ReadLength(sequsedQ, i, t.wide & 1) != wire::DecodeRows) {
                    fallback = true;
                    break;
                }
            }
        }
        if (fallback)
            flags |= wire::General | (prefill ? 0 : wire::Paged) | (wire::PoolTokens << wire::PoolShift) |
                     (wire::Slots << wire::SlotShift);
    }
    AscendC::LocalTensor<int32_t> zeros(AscendC::TPosition::VECCALC, 0, wire::PlanWords);
    AscendC::GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
    AscendC::Duplicate(zeros, int32_t(0), wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(output, zeros, wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    // Zero denotes an unspecified capacity; an explicit zero-pool limit encodes as one.
    const uint32_t encodedLimit = (t.mask & wire::UnknownPools) ? 0 : t.capacity + 1;
    if (flags & wire::General) {
        words[wire::Version] = wire::GeneralVersion;
        words[wire::Status] = pki::BadLength;
        words[wire::Flags] = flags;
        words[wire::Batches] = batchCount;
        words[wire::Heads] = 4U << ((t.mask >> wire::HeadShift) & wire::HeadMask);
        words[wire::RowLimit] = (t.mask & wire::UnknownRows) ? 0 : t.rows;
        words[wire::PoolLimitPlusOne] = encodedLimit;
        uint32_t poolTokens = (flags >> wire::PoolShift) & wire::PoolMask;
        int64_t qBase = 0, kBase = 0;
        bool longPlan = false;
        bool cuQ = flags & wire::Packed, cuK = cuQ && !(flags & wire::Paged);
        if ((cuQ && ReadLength(sequsedQ, 0, t.wide & 1)) || (cuK && ReadLength(sequsedK, 0, t.wide & 2))) return;
        for (uint32_t i = 0; i < batchCount; ++i) {
            int64_t rows = (flags & wire::HasQ) ? ReadLength(sequsedQ, i + cuQ, t.wide & 1) : t.rows;
            int64_t pools = (flags & wire::HasK) ? ReadLength(sequsedK, i + cuK, t.wide & 2) : t.capacity;
            int64_t tailTokens = ReadLength(poolTailK, i, t.wide & 4);
            if (rows < 0 || pools < 0 || tailTokens < 0 || tailTokens >= poolTokens) return;
            if (cuQ) rows -= qBase;
            if (cuK) pools -= kBase;
            if (rows < 0 || (!rows && !cuQ) || rows > t.rows || pools < 0 || pools > t.capacity ||
                rows > pools * poolTokens + tailTokens)
                return;
            auto dst = batches + wire::BatchWords * i;
            dst[wire::QueryBase] = qBase;
            dst[wire::KeyBase] = kBase;
            dst[wire::Rows] = rows;
            dst[wire::Pools] = pools;
            dst[wire::StartToken] = pools * poolTokens + tailTokens - rows;
            longPlan |= pools > wire::LegacyMaxPools;
            // Require even the shortest active history to fill the last list.
            constexpr uint32_t listAlignment = 32 / sizeof(uint16_t), minSplitPools = 8192, maxParts = 8;
            uint32_t slots = flags >> wire::SlotShift;
            uint32_t stride = (slots - 1 + listAlignment - 1) & ~(listAlignment - 1);
            uint32_t parts = 1;
            while (!longPlan && parts < maxParts && 2 * parts * stride <= slots * poolTokens &&
                   pools >= parts * minSplitPools && 2 * parts * batchCount * t.rows <= wire::CoreGroups &&
                   dst[wire::StartToken] / poolTokens >
                       (2 * parts - 1) * (pools / (2 * parts * wire::ShardAlignment)) * wire::ShardAlignment + slots -
                           1)
                parts *= 2;
            dst[wire::Parts] = parts;
            dst[wire::ListStride] = stride;
            dst[wire::ShardPools] = ((pools / parts) / wire::ShardAlignment) * wire::ShardAlignment;
            qBase += rows;
            kBase += pools;
        }
        // A later long request also disables earlier splits: the general
        // output-row scratch format only carries 16-bit logical pool IDs.
        if (longPlan) {
            for (uint32_t i = 0; i < batchCount; ++i) {
                auto dst = batches + wire::BatchWords * i;
                dst[wire::Parts] = 1;
                dst[wire::ShardPools] = dst[wire::Pools] / wire::ShardAlignment * wire::ShardAlignment;
            }
        }
        words[wire::TotalRows] = qBase;
        words[wire::TotalPools] = kBase;
        uint32_t total = cuQ ? qBase : batchCount * t.rows;
        // Unknown BSND stride: issue cyclic physical rows, never split or pair.
        bool pair = !longPlan && words[wire::Heads] <= wire::MaxPairHeads &&
                    !(flags & (wire::HasQ | wire::Packed | wire::Paged)) && !(t.rows & 1) &&
                    total >= 2 * wire::CoreGroups;
        RowPlan(words, total, pair ? 2 : 1);
        words[wire::Status] = pki::Ready;
        return;
    }
    auto h = reinterpret_cast<__gm__ pki::Header*>(header);
    auto b = reinterpret_cast<__gm__ pki::Batch*>(batches);
    h->version = wire::FastVersion;
    h->status = pki::Building;
    h->cores = cores;
    h->batches = batchCount;
    h->maxTasks = maxTasks;
    h->maxMerges = maxMerges;
    h->qTile = prefill ? wire::PrefillTile : wire::DecodeTile;
    h->kTile = wire::TilePools;
    h->tasks = 0;
    h->merges = 0;
    h->partialBytes = 0;
    uint64_t total = 0;
    uint32_t longest = 0;
    for (uint32_t i = 0; i < batchCount; ++i) {
        int64_t rows = (t.mask & wire::HasQ) ? ReadLength(sequsedQ, i, t.wide & 1) : t.rows;
        int64_t pools = (t.mask & wire::HasK) ? ReadLength(sequsedK, i, t.wide & 2) : t.capacity;
        int64_t tail = ReadLength(poolTailK, i, t.wide & 4);
        pki::Batch entry;
        if (rows > t.rows || (!prefill && rows != wire::DecodeRows) || pools > t.capacity ||
            !pki::Normalize(entry, rows, pools, tail, i * wire::DecodeRows, 0)) {
            h->status = pki::BadLength;
            return;
        }
        b[i].qOffset = entry.qOffset;
        b[i].poolOffset = entry.poolOffset;
        b[i].rows = entry.rows;
        b[i].pools = entry.pools;
        b[i].start = entry.start;
        b[i].splits = entry.splits;
        if (entry.pools > longest) longest = entry.pools;
        total += entry.rows;
    }
    h->totalRows = total;
    if (prefill) {
        words[wire::PrefillCapacity] = encodedLimit;
        words[wire::PrefillTag] = wire::DynamicTag;
        words[wire::PrefillRowLimit] = (t.mask & wire::UnknownRows) ? 0 : t.rows;
        // Distribute launches before packing them into per-core records.
        const uint32_t start = b[0].start;
        const uint32_t groups = total / wire::LaunchRows;
        const uint32_t spare = groups % wire::CoreGroups;
        // Split the shortest histories only when every shard can supply a full list.
        const uint32_t parts = spare ? pki::Min(pki::Min(wire::MaxWaveParts, wire::CoreGroups / spare),
                                                start / (wire::PoolTokens * wire::WaveMinPools))
                                     : 1;
        const bool split = groups >= wire::CoreGroups && parts >= wire::MinWaveParts;
        const uint32_t launches = groups - (split ? spare : 0);
        words[wire::WaveParts] = split ? parts : 0;
        words[wire::WaveRows] = split ? spare * wire::LaunchRows : 0;
        if (split) {
            auto wave = reinterpret_cast<__gm__ wire::WaveJob*>(words + wire::WaveBase);
            pki::ScheduleWave(wave, spare, parts, start);
        }
        // Keep the 1/2/4 packing for shorter queries, then double to 8/16 as needed.
        uint32_t perTask = 1;
        while (launches > perTask * wire::MaxTasks) perTask *= 2;
        h->qTile = perTask * wire::LaunchRows;
        // When a core gets one extra launch, give it shorter histories.
        // On a nearly full wave this also reduces long-context tail latency.
        const uint32_t extra = launches % wire::CoreGroups;
        const bool skew = extra && (extra >= wire::CoreGroups / 2 ||
                                    uint64_t(b[0].pools) * wire::PoolTokens < wire::SkewContextRatio * total);
        uint32_t issued = 0;
        for (uint32_t core = 0; core < wire::CoreGroups; ++core) {
            offsets[core] = issued;
            const uint32_t launchesOnCore = launches / wire::CoreGroups + (core < extra);
            const uint32_t width = !skew ? wire::CoreGroups : (core < extra ? extra : wire::CoreGroups - extra);
            const uint32_t shift = skew && core >= extra ? extra * (launches / wire::CoreGroups) : 0;
            for (uint32_t j = 0; j < launchesOnCore; j += perTask) {
                auto dst = tasks + issued++ * wire::TaskWords;
                const uint32_t count = pki::Min(launchesOnCore - j, perTask);
                const uint32_t first = (split ? spare : 0) + core + shift + j * width;
                uint32_t policy = 0, end = 0;
                for (uint32_t l = 0; l < count; ++l) {
                    const uint32_t row = (first + l * width) * wire::LaunchRows;
                    end = pki::History(start + row + wire::LaunchRows - 1);
                    const uint32_t kind = end <= wire::MaxPrefillPools ? wire::Compact
                                          : end <= wire::LongWindow    ? wire::Wide
                                                                       : wire::Streaming;
                    policy |= kind << (l * wire::StrategyBits);
                }
                dst[wire::BeginRow] = first * wire::LaunchRows;
                dst[wire::BeginPool] = skew ? width * wire::LaunchRows : 0;
                dst[wire::RowCount] = count * wire::LaunchRows;
                dst[wire::EndPool] = end;
                dst[wire::Merge] = UINT32_MAX;
                dst[wire::Reserved] = policy;
            }
        }
        offsets[wire::CoreGroups] = issued;
        h->tasks = issued;
        h->status = pki::Ready;
        return;
    }
    const bool large = batchCount == wire::LargeBatch;
    words[wire::DecodeRowLimit] = (t.mask & wire::UnknownRows) ? 0 : t.rows;
    const bool legacy = (batchCount == wire::DecodeBatch || large) && longest <= wire::LegacyMaxPools;
    if (!legacy) {
        const bool fourWay = batchCount >= wire::MinShardBatch && batchCount <= wire::DecodeBatch;
        h->cores = wire::CoreGroups;
        h->tasks = fourWay ? wire::CoreGroups : batchCount;
        h->qTile = wire::DecodeRows;
        if (fourWay) {
            words[wire::DecodeCapacity] = encodedLimit;
            pki::ScheduleFourWay(b, tasks, batchCount);
        } else {
            // Core c owns requests c, c+32, ... . Prefixes and tasks would
            // overwrite batch records; only the trailing capacity is stored.
            words[wire::DirectDecode] = 1;
            words[wire::FullCapacity] = encodedLimit;
        }
        h->status = pki::Ready;
        return;
    }
    words[large ? wire::LargeCapacity : wire::DecodeCapacity] = encodedLimit;
    if (large) tasks = words + wire::LargeTasks;
    constexpr uint32_t splitThreshold = 6144, shortPools = 4096, rawFourWayLimit = 8192;
    // B16: reserve one core per request, then spend the remaining cores on
    // the longest shards. A four-way list fits exactly in one output row.
    if (large || longest > wire::RawPoolsPerRow) {
        h->cores = wire::CoreGroups;
        h->tasks = wire::CoreGroups;
        h->qTile = wire::DecodeRows;
        uint32_t parts[wire::LargeBatch];
        for (uint32_t i = 0; i < batchCount; ++i) parts[i] = 1;
        // Pack pairs of short requests onto one core only when a long shard
        // dominates the wave. Extra tasks follow the capacity word.
        uint32_t paired = 0;
        if (large && longest > rawFourWayLimit) {
            // Two serial requests must fit below one normal shard. For
            // shorter waves include only requests near the direct-write limit.
            const uint32_t pairLimit = longest > wire::RawPoolsPerRow ? shortPools / 2 : 2 * wire::Slots;
            uint32_t pending = batchCount;
            for (uint32_t i = 0; i < batchCount; ++i) {
                if (b[i].pools > pairLimit) continue;
                if (pending == batchCount) {
                    pending = i;
                    continue;
                }
                words[wire::LargeCapacity + 1 + pending] = i + 1;
                parts[i] = 0;
                ++paired;
                pending = batchCount;
            }
        }
        for (uint32_t free = batchCount - paired; free < wire::CoreGroups; ++free) {
            uint32_t best = batchCount, cost = 0;
            for (uint32_t i = 0; i < batchCount; ++i) {
                const uint32_t pools = b[i].pools;
                // Raw keys need no output-row scratch. A fifth core avoids a
                // second window on the last shard just above 16K pools.
                const bool rawFive = pools > 4 * 4096 && pools <= 5 * (4096 - wire::ShardAlignment);
                const uint32_t maxParts = pools > wire::RawPoolsPerRow ? wire::MaxWaveParts : (rawFive ? 5 : 4);
                if (parts[i] >= maxParts || pools < shortPools) continue;
                const uint32_t tiles = pki::CeilDiv(pools, parts[i] * wire::ShardAlignment);
                if (tiles > cost) {
                    best = i;
                    cost = tiles;
                }
            }
            if (best == batchCount) break;
            ++parts[best];
        }
        uint32_t core = 0;
        for (uint32_t i = 0; i < batchCount; ++i) {
            const uint32_t count = parts[i], pools = b[i].pools;
            if (!count) {
                b[i].splits = 1;
                continue;
            }
            const uint32_t stride = pki::CeilDiv(pools, count * wire::ShardAlignment) * wire::ShardAlignment;
            b[i].splits = count;
            for (uint32_t s = 0; s < count; ++s) {
                auto dst = tasks + wire::TaskWords * core++;
                dst[wire::Request] = i;
                dst[wire::RawKeys] = count > 1 && stride <= 4096 && pools <= wire::RawPoolsPerRow;
                dst[wire::PoolStride] = stride;
                dst[wire::ShardBegin] = s * stride;
                dst[wire::ShardEnd] =
                    s + 1 == count ? (b[i].start + wire::DecodeRows - 1) / wire::PoolTokens : (s + 1) * stride;
                dst[wire::Shards] = count;
                dst[wire::MergeRow] =
                    count > 1 && s * wire::DecodeTile < wire::DecodeRows ? s * wire::DecodeTile : UINT32_MAX;
                dst[wire::ShardId] = s;
            }
        }
        h->status = pki::Ready;
        return;
    }
    constexpr uint32_t localParts = wire::CoreGroups / wire::DecodeBatch, borrowedParts = 2 * localParts - 1;
    if (batchCount == wire::DecodeBatch && longest >= splitThreshold) {
        // Direct core slots. A short mirror lends three slots to a raw-key job.
        h->cores = wire::CoreGroups;
        h->tasks = wire::CoreGroups;
        h->qTile = wire::DecodeRows;
        for (uint32_t i = 0; i < batchCount; ++i) {
            uint32_t pools = b[i].pools, peer = batchCount - 1 - i;
            bool borrow = b[peer].pools < shortPools && pools > rawFourWayLimit && pools <= wire::RawPoolsPerRow;
            uint32_t parts = pools < shortPools ? 1 : (borrow ? borrowedParts : localParts);
            const uint32_t borrowedTile = borrowedParts * wire::ShardAlignment;
            uint32_t stride =
                (borrow ? (pools + borrowedTile - 1) / borrowedTile : pools / (localParts * wire::ShardAlignment)) *
                wire::ShardAlignment;
            b[i].splits = parts;
            for (uint32_t s = 0; s < parts; ++s) {
                uint32_t core = s < localParts ? localParts * i + s : localParts * peer + s - localParts + 1;
                auto dst = tasks + wire::TaskWords * core;
                dst[wire::Request] = i;
                dst[wire::RawKeys] = borrow || (parts == localParts && pools <= rawFourWayLimit);
                dst[wire::PoolStride] = stride;
                dst[wire::ShardBegin] = s * stride;
                dst[wire::ShardEnd] =
                    s + 1 == parts ? (b[i].start + wire::DecodeRows - 1) / wire::PoolTokens : (s + 1) * stride;
                dst[wire::Shards] = parts;
                dst[wire::MergeRow] =
                    parts > 1 && s * wire::DecodeTile < wire::DecodeRows ? wire::DecodeTile * s : UINT32_MAX;
                dst[wire::ShardId] = s;
            }
        }
        h->status = pki::Ready;
        return;
    }
    pki::Schedule(h, b, reinterpret_cast<__gm__ uint32_t*>(offsets), reinterpret_cast<__gm__ pki::Task*>(tasks),
                  static_cast<__gm__ pki::Merge*>(nullptr), minTiles);
}
