#pragma once
#include <stdint.h>

// Wire offsets are uint32 words, not bytes. The fast and general layouts
// overlay the same allocation. Only general plans publish cyclic row jobs.
namespace pki_plan {
// Version 6 includes explicit per-core wave jobs. A v4 consumer must not
// interpret a padded decode tensor as a batch of tightly packed 6-row inputs.
constexpr uint32_t FastVersion = 6, GeneralVersion = 5, BlockVersion = 7;
constexpr uint32_t WideGeneralVersion = 8, WideDenseVersion = 9;
constexpr uint32_t MaxCoreGroups = 36, LegacyCoreGroups = 32;
constexpr uint32_t MaxBatch = 256, MaxRows = 32768, MaxPools = 262144;
constexpr uint32_t StatusWordsPerCore = 16, ShardCounterWord = StatusWordsPerCore - 1;
constexpr uint32_t LegacyMaxPools = 65536, MaxLongPools = 65536, MaxTableWidth = 16384;
constexpr uint32_t HeaderWords = 16, BatchWords = 8, TaskWords = 8, JobWords = 3;
constexpr uint32_t PrefixBase = 80, TaskBase = 128, MaxTasks = 256;
constexpr uint32_t DecodeCapacity = PrefixBase + LegacyCoreGroups + 1;
constexpr uint32_t LegacyJobBase = 2080, WideJobBase = HeaderWords + MaxBatch * BatchWords, PlanWords = 2176;
static_assert(DecodeCapacity == 113 && DecodeCapacity < TaskBase, "capacity follows core prefixes");
static_assert(WideJobBase == 2064 && WideJobBase < LegacyJobBase, "general batch records overlap row jobs");
static_assert(TaskBase + MaxTasks * TaskWords == PlanWords, "prefill task capacity");
static_assert(LegacyJobBase + LegacyCoreGroups * JobWords == PlanWords &&
                  WideJobBase + MaxCoreGroups * JobWords == 2172 && 2172 <= PlanWords,
              "general row job capacity");

enum Header : uint32_t {
    Version,
    Status,
    Flags,
    Batches,
    TotalRows,
    TotalPools,
    Heads,
    RowLimit,
    PoolLimitPlusOne,
    GeneralCores,  // v8 only; zero in v5
    RowAdvance = 14,
    NeedsMerge
};
enum FastHeader : uint32_t {
    Cores = 2,
    Tasks = 4,
    Merges,
    TaskLimit,
    MergeLimit,
    PartialLow,
    PartialHigh,
    RowsLow,
    RowsHigh,
    RowTile,
    PoolTile,
    DirectDecode = 14  // 1: PA requests are assigned cyclically from batch records, without a task array
};
enum Batch : uint32_t { QueryBase, KeyBase, Rows, Pools, StartToken, Parts, ListStride, ShardPools };
enum FastBatch : uint32_t { QueryLow, QueryHigh, PoolLow, PoolHigh, FastRows, FastPools, FastStart, Splits };
// v6 paged mode 2: one contiguous run of K shards per request. The runs
// are described by the batch records alone, in request order.
constexpr uint32_t BalancedDecode = 2;
// v7 reuses the fast offsets. Tasks counts query blocks; each record gives
// the exclusive block end for its request. The other three offset words are zero.
constexpr uint32_t BlockMode = DirectDecode, QueryBlockEnd = QueryLow;
enum BlockSchedule : uint32_t { DenseBlocks = 2, PagedBlocks = 3 };
enum Job : uint32_t { FirstRow, Part, MergeCount };
enum Task : uint32_t { Request, BeginRow, RowCount, BeginPool, EndPool, Split, Merge, Reserved };
enum DecodeTask : uint32_t { RawKeys = 1, PoolStride, ShardBegin, ShardEnd, Shards, MergeRow, ShardId };
static_assert(GeneralCores == 9 && NeedsMerge + 1 == HeaderWords && ShardPools + 1 == BatchWords &&
                  Splits + 1 == BatchWords && MergeCount + 1 == JobWords && Reserved + 1 == TaskWords &&
                  ShardId + 1 == TaskWords,
              "plan ABI");

// Metadata length_mask and compute mode are distinct native attributes.
// Fast B1 requires Paged to distinguish PA decode from dense prefill.
constexpr uint32_t HasQ = 1, HasK = 2, General = 4, Packed = 8, Paged = 16;
constexpr uint32_t PoolShift = 5, SlotShift = 13, HeadShift = 25, HeadMask = 7;
constexpr uint32_t PoolMask = 255, SlotMask = 4095, FlagMask = (1U << HeadShift) - 1;
constexpr uint32_t UnknownRows = 1U << 28, UnknownPools = 1U << 29;
constexpr uint32_t ModePaged = 1U << 8, ModePacked = 1U << 9, EmptyKey = 1U << 10;
constexpr uint32_t FastHeads = 16, FastTokens = 2048, PoolTokens = 4, Slots = FastTokens / PoolTokens;
constexpr uint32_t ModelGeneralFlags = General | (PoolTokens << PoolShift) | (Slots << SlotShift);
constexpr uint32_t DecodeMode = ModePaged | PoolTokens, DecodeBatch = 8, DecodeRows = 6, PagePools = 16;
// UB windows count history pools, independent of the query row limit.
constexpr uint32_t MaxPrefillPools = 6144, LongWindow = 9216;
// One uint32_t policy word covers up to 16 independent 8-row Cube launches.
constexpr uint32_t LaunchRows = 8, StrategyBits = 2, MaxLaunchesPerTask = 32 / StrategyBits;
constexpr uint32_t MaxQueryBlocks = MaxBatch * ((MaxRows + LaunchRows - 1) / LaunchRows);
static_assert(MaxTasks % LegacyCoreGroups == 0 && MaxRows == MaxTasks * MaxLaunchesPerTask * LaunchRows,
              "legacy prefill task and policy capacity");
enum WindowPolicy : uint32_t { Compact = 0, Wide = 1, Streaming = 2 };
constexpr uint32_t LegacyDenseBase = DecodeCapacity, WideDenseBase = PrefixBase + MaxCoreGroups + 1;
enum DenseField : uint32_t { DenseCapacity, DenseTag, DenseRowLimit, DenseWaveParts, DenseWaveRows };
constexpr uint32_t DynamicTag = 0x48595032;
static_assert(LegacyDenseBase == 113 && WideDenseBase == 117 && WideDenseBase + DenseWaveRows == 121 &&
                  WideDenseBase + DenseWaveRows < TaskBase,
              "dense fields follow the version's core prefixes");
constexpr uint32_t MaxWaveParts = 8, WaveListWords = 2 * Slots, WideListWords = 3 * Slots;
constexpr uint32_t ShardAlignment = 128;
constexpr uint32_t WaveMinPools = Slots + ShardAlignment;  // one alignment tile beyond the retained list
constexpr uint32_t SkewContextRatio = 12;                  // context/query cutoff for lightly loaded last waves
constexpr uint32_t DecodeRowLimit = HeaderWords - 1;       // zero means unspecified Q stride
constexpr uint32_t VectorLanesPerCore = 2, DecodeTile = VectorLanesPerCore, TilePools = 256;
constexpr uint32_t DecodeTasksPerBatch = DecodeRows / DecodeTile;
// A single-request prefill has space between its batch record and core
// prefixes. Each core owns a K shard and, independently, a pair of merge rows.
constexpr uint32_t WaveBase = HeaderWords + BatchWords, MinWaveParts = 4;
struct WaveJob {
    uint16_t begin, count;  // complete pools; zero count means no shard on this core
    uint8_t row, mergeRow;
};
static_assert(sizeof(WaveJob) == 6 && WaveBase == 24 &&
                  WaveBase + MaxCoreGroups * sizeof(WaveJob) / sizeof(uint32_t) == 78 && 78 <= PrefixBase,
              "prefill wave descriptors overlap core prefixes");
static_assert(MaxLongPools - 1 <= UINT16_MAX &&
                  MaxLongPools / MinWaveParts + MaxWaveParts * ShardAlignment <= UINT16_MAX &&
                  LaunchRows <= MinWaveParts * VectorLanesPerCore && MaxCoreGroups * VectorLanesPerCore <= UINT8_MAX,
              "wave shard and merge bounds");
constexpr uint32_t MinShardBatch = 6, LargeBatch = 16, LargePage = 128;
constexpr uint32_t LocalShards = 4, MinMixedQ8Parts = 3, DecodeShardThreshold = 6144;
constexpr uint32_t MinMixedQ8Pools = 32768;
constexpr uint32_t BalancedCoreGroups = 28;
// Only the C=28 paths use request-local counters. Keep them in the
// inactive status rows, away from scalar stores of per-core error codes.
constexpr uint32_t LocalCounterStride = 8;
static_assert(BalancedCoreGroups * StatusWordsPerCore + LargeBatch * LocalCounterStride <=
                  MaxCoreGroups * StatusWordsPerCore,
              "local counters must fit in the inactive status rows");
// B16 direct jobs have no prefix array. They follow all 16 batch records.
constexpr uint32_t LargeTasks = HeaderWords + LargeBatch * BatchWords;
constexpr uint32_t LargeCapacity = LargeTasks + LegacyCoreGroups * TaskWords;
// DirectDecode overlays the prefix/task areas with up to 256 batch records.
// Test this flag before interpreting B1 prefill or B16 partner fields.
constexpr uint32_t FullCapacity = HeaderWords + MaxBatch * BatchWords;
// v7 has no prefix/task arrays. Its two limits follow all request records
// and precede the general job area. Explicit K capacity is encoded as K+1;
// the Q stride is stored directly. Zero means unspecified in either field.
constexpr uint32_t BlockCapacity = FullCapacity, BlockRowLimit = BlockCapacity + 1;
static_assert(Cores == 2 && Batches == 3 && Tasks == 4 && TaskLimit == 6 && RowsLow == 10 && RowsHigh == 11 &&
                  RowTile == 12 && PoolTile == 13 && BlockMode == 14 && QueryBlockEnd == 0 && FastRows == 4 &&
                  FastPools == 5 && FastStart == 6 && Splits == 7 && MaxQueryBlocks == 1048576 &&
                  BlockCapacity == 2064 && BlockRowLimit == 2065 && BlockRowLimit < LegacyJobBase,
              "query block plan ABI");
static_assert(DirectDecode + 1 == DecodeRowLimit && MaxBatch <= MaxTasks && FullCapacity == 2064 &&
                  LargeCapacity == 400 && LargeCapacity + LargeBatch < FullCapacity,
              "direct decode plan");
static_assert(MaxTableWidth * PagePools >= MaxPools && MaxPools * 128 <= INT32_MAX &&
                  MaxBatch * MaxPools <= INT32_MAX && MaxBatch * MaxRows <= INT32_MAX,
              "plan index bounds");
constexpr uint32_t DecodeCores = DecodeBatch * DecodeTasksPerBatch;
constexpr uint32_t RawPoolsPerRow = 24576, MaxPairHeads = 32;
static_assert(HeaderWords + DecodeBatch * BatchWords == PrefixBase, "fast batch capacity");

#if defined(__NPU_ARCH__)
#define PKI_WIRE_CONSTEXPR __aicore__ constexpr
#else
#define PKI_WIRE_CONSTEXPR constexpr
#endif
PKI_WIRE_CONSTEXPR uint32_t GeneralVersionForCores(uint32_t cores)
{
    return cores > LegacyCoreGroups ? WideGeneralVersion : GeneralVersion;
}
PKI_WIRE_CONSTEXPR bool IsGeneralVersion(uint32_t version)
{
    return version == GeneralVersion || version == WideGeneralVersion;
}
PKI_WIRE_CONSTEXPR uint32_t GeneralJobBase(uint32_t version)
{
    return version == WideGeneralVersion ? WideJobBase : LegacyJobBase;
}
PKI_WIRE_CONSTEXPR uint32_t DenseVersionForCores(uint32_t cores)
{
    return cores > LegacyCoreGroups ? WideDenseVersion : FastVersion;
}
PKI_WIRE_CONSTEXPR uint32_t DenseBase(uint32_t version)
{
    return version == WideDenseVersion ? WideDenseBase : LegacyDenseBase;
}
PKI_WIRE_CONSTEXPR uint32_t MinGroups(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
PKI_WIRE_CONSTEXPR uint32_t WavePartsOrZero(uint32_t parts, uint32_t cores)
{
    return parts >= (cores == BalancedCoreGroups ? 2U : MinWaveParts) ? parts : 0;
}
PKI_WIRE_CONSTEXPR uint32_t UsedWaveParts(uint32_t groups, uint32_t cores, uint32_t spare, uint32_t start)
{
    return groups < cores || !spare
               ? 0
               : WavePartsOrZero(MinGroups(MinGroups(MaxWaveParts, cores / spare), start / (PoolTokens * WaveMinPools)),
                                 cores);
}
PKI_WIRE_CONSTEXPR bool SkewPrefill(uint32_t extra, uint32_t cores, uint32_t pools, uint32_t rows)
{
    return extra && (extra >= cores / 2 || pools * PoolTokens < SkewContextRatio * rows);
}
// The task table rounds each per-group range independently, in units of pack launches.
PKI_WIRE_CONSTEXPR uint32_t PrefillTaskCount(uint32_t launches, uint32_t pack)
{
    return (launches + pack - 1) / pack;
}
PKI_WIRE_CONSTEXPR bool CanUseFourWay(uint32_t batches, uint32_t cores)
{
    return batches >= MinShardBatch && batches <= DecodeBatch && LocalShards * batches <= cores;
}
PKI_WIRE_CONSTEXPR bool CanBalanceDecode(uint32_t batches, uint32_t cores)
{
    return cores == BalancedCoreGroups &&
           ((batches >= MinShardBatch && batches <= DecodeBatch) || batches == LargeBatch);
}
PKI_WIRE_CONSTEXPR uint32_t DecodeStride(uint32_t pools, uint32_t parts)
{
    return (pools + parts * ShardAlignment - 1) / (parts * ShardAlignment) * ShardAlignment;
}
PKI_WIRE_CONSTEXPR bool SafeDecodeSplit(uint32_t pools, uint32_t start, uint32_t parts)
{
    return parts == 1 || (DecodeStride(pools, parts) >= Slots - 1 &&
                          start / PoolTokens >= (parts - 1) * DecodeStride(pools, parts) + Slots - 1);
}
PKI_WIRE_CONSTEXPR bool CanUseMixedQ8(uint32_t cores, uint32_t page)
{
    return cores >= MinMixedQ8Parts * DecodeBatch && cores < LocalShards * DecodeBatch && page == LargePage;
}
constexpr uint32_t WaveScratchBytes(uint32_t cores)
{
    return cores * LaunchRows * WaveListWords * sizeof(uint16_t);
}

#if !defined(__NPU_ARCH__)
// A MIX 1:2 launch needs one AIC and a pair of AIVs per group.
constexpr uint32_t ActiveCoreGroups(uint32_t aic, uint32_t aiv)
{
    return MinGroups(MaxCoreGroups, MinGroups(aic, aiv / VectorLanesPerCore));
}
constexpr bool LegacySyncDomain(uint32_t cores, uint32_t rawAic, uint32_t rawAiv)
{
    return cores == LegacyCoreGroups && rawAic == LegacyCoreGroups && rawAiv == VectorLanesPerCore * LegacyCoreGroups;
}
#endif
#undef PKI_WIRE_CONSTEXPR
}  // namespace pki_plan
