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
__aicore__ inline void RowPlan(__gm__ uint32_t* words, uint32_t total, uint32_t group, uint32_t cores, uint32_t jobBase)
{
    bool sync = false;
    uint32_t b = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        auto job = words + jobBase + wire::JobWords * core;
        uint32_t row = core * group, part = 0, merge = 0;
        if (total && total <= cores / 2) {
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
    words[wire::RowAdvance] = cores * group;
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
    constexpr uint32_t maxTasks = wire::MaxTasks, maxMerges = 0;
    const uint32_t batchCount = t.batches, cores = t.cores;
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    uint32_t flags = t.mask & wire::FlagMask;
    const bool model = !(flags & wire::General), paged = flags & wire::Paged;
    AscendC::LocalTensor<int32_t> zeros(AscendC::TPosition::VECCALC, 0, wire::PlanWords);
    AscendC::GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
    AscendC::Duplicate(zeros, int32_t(0), wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(output, zeros, wire::PlanWords);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if (!cores || cores > wire::MaxCoreGroups) {
        words[wire::Status] = pki::BadConfig;
        return;
    }
    // Zero denotes an unspecified capacity; an explicit zero-pool limit encodes as one.
    const uint32_t encodedLimit = (t.mask & wire::UnknownPools) ? 0 : t.capacity + 1;
    const uint32_t rowLimit = (t.mask & wire::UnknownRows) ? 0 : t.rows;
    uint32_t total = 0, longest = 0;
    if (model) {
        words[wire::Status] = pki::Building;
        // PA needs blocks for any non-Q6 request; dense needs one full block in the batch.
        bool blocks = false;
        for (uint32_t i = 0; i < batchCount; ++i) {
            const int64_t rows = (flags & wire::HasQ) ? ReadLength(sequsedQ, i, t.wide & 1) : t.rows;
            const int64_t pools = (flags & wire::HasK) ? ReadLength(sequsedK, i, t.wide & 2) : t.capacity;
            const int64_t tail = ReadLength(poolTailK, i, t.wide & 4);
            if (rows <= 0 || rows > t.rows || pools < 0 || pools > t.capacity || tail < 0 || tail >= wire::PoolTokens ||
                rows > pools * wire::PoolTokens + tail) {
                words[wire::Version] = paged ? wire::FastVersion : wire::DenseVersionForCores(cores);
                words[wire::Status] = pki::BadLength;
                return;
            }
            auto record = batches + i * wire::BatchWords;
            if (paged) record[wire::QueryLow] = i * wire::DecodeRows;  // v7 overwrites this with QueryBlockEnd.
            record[wire::FastRows] = rows;
            record[wire::FastPools] = pools;
            record[wire::FastStart] = pools * wire::PoolTokens + tail - rows;
            record[wire::Splits] = 1;
            if (pools > longest) longest = pools;
            total += rows;
            blocks |= paged ? rows != wire::DecodeRows : rows >= wire::LaunchRows;
        }
        if (!paged && !blocks) {
            flags |= wire::ModelGeneralFlags;
        } else if (paged ? blocks : (batchCount != 1 || longest > wire::MaxLongPools)) {
            pki::ScheduleBlocks(words, batchCount, total, cores, paged, encodedLimit, rowLimit);
            return;
        }
    }
    if (flags & wire::General) {
        const uint32_t version = wire::GeneralVersionForCores(cores);
        words[wire::Version] = version;
        if (version == wire::WideGeneralVersion) words[wire::GeneralCores] = cores;
        words[wire::Status] = pki::BadLength;
        words[wire::Flags] = flags;
        words[wire::Batches] = batchCount;
        words[wire::Heads] = 4U << ((t.mask >> wire::HeadShift) & wire::HeadMask);
        words[wire::RowLimit] = rowLimit;
        words[wire::PoolLimitPlusOne] = encodedLimit;
        uint32_t poolTokens = (flags >> wire::PoolShift) & wire::PoolMask;
        int64_t qBase = 0, kBase = 0;
        bool longPlan = false;
        bool cuQ = flags & wire::Packed, cuK = cuQ && !(flags & wire::Paged);
        if ((cuQ && ReadLength(sequsedQ, 0, t.wide & 1)) || (cuK && ReadLength(sequsedK, 0, t.wide & 2))) return;
        for (uint32_t i = 0; i < batchCount; ++i) {
            auto dst = batches + wire::BatchWords * i;
            int64_t rows, pools;
            uint32_t start;
            if (model) {
                // Dense batches with no full query block reuse the validated lengths.
                rows = dst[wire::FastRows];
                pools = dst[wire::FastPools];
                start = dst[wire::FastStart];
            } else {
                rows = (flags & wire::HasQ) ? ReadLength(sequsedQ, i + cuQ, t.wide & 1) : t.rows;
                pools = (flags & wire::HasK) ? ReadLength(sequsedK, i + cuK, t.wide & 2) : t.capacity;
                int64_t tailTokens = ReadLength(poolTailK, i, t.wide & 4);
                if (rows < 0 || pools < 0 || tailTokens < 0 || tailTokens >= poolTokens) return;
                if (cuQ) rows -= qBase;
                if (cuK) pools -= kBase;
                if (rows < 0 || (!rows && !cuQ) || rows > t.rows || pools < 0 || pools > t.capacity ||
                    rows > pools * poolTokens + tailTokens)
                    return;
                start = pools * poolTokens + tailTokens - rows;
            }
            dst[wire::QueryBase] = qBase;
            dst[wire::KeyBase] = kBase;
            dst[wire::Rows] = rows;
            dst[wire::Pools] = pools;
            dst[wire::StartToken] = start;
            longPlan |= pools > wire::LegacyMaxPools;
            // Require even the shortest active history to fill the last list.
            constexpr uint32_t listAlignment = 32 / sizeof(uint16_t), minSplitPools = 8192, maxParts = 8;
            uint32_t slots = flags >> wire::SlotShift;
            uint32_t stride = (slots - 1 + listAlignment - 1) & ~(listAlignment - 1);
            uint32_t parts = 1;
            while (!longPlan && parts < maxParts && 2 * parts * stride <= slots * poolTokens &&
                   pools >= parts * minSplitPools && 2 * parts * batchCount * t.rows <= cores &&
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
                    !(flags & (wire::HasQ | wire::Packed | wire::Paged)) && !(t.rows & 1) && total >= 2 * cores;
        RowPlan(words, total, pair ? 2 : 1, cores, wire::GeneralJobBase(version));
        words[wire::Status] = pki::Ready;
        return;
    }
    // Only dense B1 waves and all-Q6 PA schedules reach this point.
    const bool prefill = !paged;
    const uint32_t groups = total / wire::LaunchRows;
    const uint32_t spare = groups % cores;
    const uint32_t start = batches[wire::FastStart];
    const uint32_t parts = prefill ? wire::UsedWaveParts(groups, cores, spare, start) : 0;
    const uint32_t launches = groups - (parts ? spare : 0);
    const uint32_t perTask = prefill ? pki::PrefillPacking(launches, cores) : 0;
    if (prefill && !perTask) {
        pki::ScheduleBlocks(words, batchCount, total, cores, false, encodedLimit, rowLimit);
        return;
    }
    auto h = reinterpret_cast<__gm__ pki::Header*>(header);
    auto b = reinterpret_cast<__gm__ pki::Batch*>(batches);
    const uint32_t version = prefill ? wire::DenseVersionForCores(cores) : wire::FastVersion;
    h->version = version;
    h->cores = cores;
    h->batches = batchCount;
    h->maxTasks = maxTasks;
    h->maxMerges = maxMerges;
    h->qTile = prefill ? perTask * wire::LaunchRows : wire::DecodeTile;
    h->kTile = wire::TilePools;
    h->tasks = 0;
    h->merges = 0;
    h->partialBytes = 0;
    h->totalRows = total;
    if (prefill) {
        auto fields = words + wire::DenseBase(version);
        fields[wire::DenseCapacity] = encodedLimit;
        fields[wire::DenseTag] = wire::DynamicTag;
        fields[wire::DenseRowLimit] = rowLimit;
        // Distribute launches before packing them into per-core records.
        fields[wire::DenseWaveParts] = parts;
        fields[wire::DenseWaveRows] = parts ? spare * wire::LaunchRows : 0;
        if (parts) {
            auto wave = reinterpret_cast<__gm__ wire::WaveJob*>(words + wire::WaveBase);
            pki::ScheduleWave(wave, spare, parts, start, cores);
        }
        // When a core gets one extra launch, give it shorter histories.
        // On a nearly full wave this also reduces long-context tail latency.
        const uint32_t extra = launches % cores;
        const bool skew = wire::SkewPrefill(extra, cores, b[0].pools, total);
        h->tasks = pki::SchedulePrefill(offsets, tasks, cores, launches, parts ? spare : 0, perTask, start, skew);
        h->status = pki::Ready;
        return;
    }
    const bool large = batchCount == wire::LargeBatch;
    words[wire::DecodeRowLimit] = rowLimit;
    if (wire::CanBalanceDecode(batchCount, cores) && (large || batchCount == wire::DecodeBatch) &&
        longest >= wire::DecodeShardThreshold) {
        h->qTile = wire::DecodeRows;
        h->tasks = pki::BalanceDecode(b, batchCount, cores);
        words[wire::DirectDecode] = wire::BalancedDecode;
        words[wire::FullCapacity] = encodedLimit;
        h->status = pki::Ready;
        return;
    }
    const bool fourWay = wire::CanUseFourWay(batchCount, cores);
    const bool legacy = (batchCount == wire::DecodeBatch || large) && longest <= wire::LegacyMaxPools;
    const bool compact = batchCount == wire::DecodeBatch && cores >= wire::DecodeCores;
    if (!legacy || (cores < wire::LegacyCoreGroups && !compact)) {
        h->tasks = fourWay ? wire::LegacyCoreGroups : batchCount;
        h->qTile = wire::DecodeRows;
        if (fourWay) {
            words[wire::DecodeCapacity] = encodedLimit;
            pki::ScheduleFourWay(b, tasks, batchCount);
        } else {
            // Core c owns requests c, c+C, ... . Direct consumers read the
            // trailing capacity rather than fields that can alias batch records.
            words[wire::DirectDecode] = 1;
            words[wire::FullCapacity] = encodedLimit;
            if (legacy) words[large ? wire::LargeCapacity : wire::DecodeCapacity] = encodedLimit;  // v6 compatibility
        }
        h->status = pki::Ready;
        return;
    }
    words[large ? wire::LargeCapacity : wire::DecodeCapacity] = encodedLimit;
    if (large) tasks = words + wire::LargeTasks;
    constexpr uint32_t shortPools = 4096, rawFourWayLimit = 8192;
    const bool legacyShards = cores >= wire::LegacyCoreGroups && (large || longest >= wire::DecodeShardThreshold);
    // B16: reserve one core per request, then spend the remaining cores on
    // the longest shards. A four-way list fits exactly in one output row.
    if (legacyShards && (large || longest > wire::RawPoolsPerRow)) {
        h->tasks = wire::LegacyCoreGroups;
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
        for (uint32_t free = batchCount - paired; free < wire::LegacyCoreGroups; ++free) {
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
    constexpr uint32_t localParts = wire::LocalShards, borrowedParts = 2 * localParts - 1;
    if (legacyShards) {
        // Direct core slots. A short mirror lends three slots to a raw-key job.
        h->tasks = wire::LegacyCoreGroups;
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
    pki::ScheduleCompactDecode(h, b, offsets, reinterpret_cast<__gm__ pki::Task*>(tasks));
}
