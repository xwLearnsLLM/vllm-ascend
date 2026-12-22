#pragma once
#include <stdint.h>

// Wire offsets are uint32 words, not bytes. The fast and general layouts
// overlay the same allocation. Only general plans publish cyclic row jobs.
namespace pki_plan {
// Version 6 includes explicit per-core wave jobs. A v4 consumer must not
// interpret a padded decode tensor as a batch of tightly packed 6-row inputs.
constexpr uint32_t FastVersion = 6, GeneralVersion = 5;
constexpr uint32_t CoreGroups = 32, MaxBatch = 256, MaxRows = 32768, MaxPools = 262144;
constexpr uint32_t LegacyMaxPools = 65536, MaxLongPools = 65536, MaxTableWidth = 16384;
constexpr uint32_t HeaderWords = 16, BatchWords = 8, TaskWords = 8, JobWords = 3;
constexpr uint32_t PrefixBase = 80, TaskBase = 128, MaxTasks = 256;
constexpr uint32_t DecodeCapacity = PrefixBase + CoreGroups + 1;
constexpr uint32_t JobBase = 2080, PlanWords = 2176;
static_assert(DecodeCapacity == 113 && DecodeCapacity < TaskBase, "capacity follows core prefixes");
static_assert(HeaderWords + MaxBatch * BatchWords <= JobBase, "general batch records overlap row jobs");
static_assert(TaskBase + MaxTasks * TaskWords == PlanWords, "prefill task capacity");
static_assert(JobBase + CoreGroups * JobWords == PlanWords, "row job capacity");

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
enum Job : uint32_t { FirstRow, Part, MergeCount };
enum Task : uint32_t { Request, BeginRow, RowCount, BeginPool, EndPool, Split, Merge, Reserved };
enum DecodeTask : uint32_t { RawKeys = 1, PoolStride, ShardBegin, ShardEnd, Shards, MergeRow, ShardId };
static_assert(NeedsMerge + 1 == HeaderWords && ShardPools + 1 == BatchWords && Splits + 1 == BatchWords &&
                  MergeCount + 1 == JobWords && Reserved + 1 == TaskWords && ShardId + 1 == TaskWords,
              "plan ABI");

// Metadata length_mask and compute mode are distinct native attributes.
// Fast B1 requires Paged to distinguish PA decode from dense prefill.
constexpr uint32_t HasQ = 1, HasK = 2, General = 4, Packed = 8, Paged = 16;
constexpr uint32_t PoolShift = 5, SlotShift = 13, HeadShift = 25, HeadMask = 7;
constexpr uint32_t PoolMask = 255, SlotMask = 4095, FlagMask = (1U << HeadShift) - 1;
constexpr uint32_t UnknownRows = 1U << 28, UnknownPools = 1U << 29;
constexpr uint32_t ModePaged = 1U << 8, ModePacked = 1U << 9, EmptyKey = 1U << 10;
constexpr uint32_t FastHeads = 16, FastTokens = 2048, PoolTokens = 4, Slots = FastTokens / PoolTokens;
constexpr uint32_t DecodeMode = ModePaged | PoolTokens, DecodeBatch = 8, DecodeRows = 6, PagePools = 16;
// UB windows count history pools, independent of the query row limit.
constexpr uint32_t MaxPrefillPools = 6144, LongWindow = 9216;
// One uint32_t policy word covers up to 16 independent 8-row Cube launches.
constexpr uint32_t LaunchRows = 8, StrategyBits = 2, MaxLaunchesPerTask = 32 / StrategyBits;
static_assert(MaxTasks % CoreGroups == 0 && MaxRows <= MaxTasks * MaxLaunchesPerTask * LaunchRows,
              "prefill tasks must fit the per-core ranges and policy words");
enum WindowPolicy : uint32_t { Compact = 0, Wide = 1, Streaming = 2 };
constexpr uint32_t PrefillCapacity = DecodeCapacity, PrefillTag = PrefillCapacity + 1;
constexpr uint32_t DynamicTag = 0x48595032, PrefillRowLimit = PrefillTag + 1;
constexpr uint32_t WaveParts = PrefillRowLimit + 1, WaveRows = WaveParts + 1;
constexpr uint32_t MaxWaveParts = 8, WaveListWords = 2 * Slots;
constexpr uint32_t ShardAlignment = 128;
constexpr uint32_t WaveMinPools = Slots + ShardAlignment;  // one alignment tile beyond the retained list
constexpr uint32_t SkewContextRatio = 12;                  // context/query cutoff for lightly loaded last waves
constexpr uint32_t DecodeRowLimit = HeaderWords - 1;       // zero means unspecified Q stride
constexpr uint32_t VectorLanesPerCore = 2, DecodeTile = VectorLanesPerCore, PrefillTile = 16, TilePools = 256;
// A single-request prefill has space between its batch record and core
// prefixes. Each core owns a K shard and, independently, a pair of merge rows.
constexpr uint32_t WaveBase = HeaderWords + BatchWords, MinWaveParts = 4;
struct WaveJob {
    uint16_t begin, count;  // complete pools; zero count means no shard on this core
    uint8_t row, mergeRow;
};
static_assert(sizeof(WaveJob) == 6 && CoreGroups * sizeof(WaveJob) <= (PrefixBase - WaveBase) * sizeof(uint32_t),
              "prefill wave descriptors overlap core prefixes");
static_assert(MaxLongPools - 1 <= UINT16_MAX &&
                  MaxLongPools / MinWaveParts + MaxWaveParts * ShardAlignment <= UINT16_MAX &&
                  LaunchRows <= MinWaveParts * VectorLanesPerCore && CoreGroups * VectorLanesPerCore <= UINT8_MAX,
              "wave shard and merge bounds");
constexpr uint32_t WaveScratchBytes = CoreGroups * LaunchRows * WaveListWords * sizeof(uint16_t);
constexpr uint32_t MinShardBatch = 6, LargeBatch = 16, LargePage = 128;
// B16 direct jobs have no prefix array. They follow all 16 batch records.
constexpr uint32_t LargeTasks = HeaderWords + LargeBatch * BatchWords;
constexpr uint32_t LargeCapacity = LargeTasks + CoreGroups * TaskWords;
// DirectDecode overlays the prefix/task areas with up to 256 batch records.
// Test this flag before interpreting B1 prefill or B16 partner fields.
constexpr uint32_t FullCapacity = HeaderWords + MaxBatch * BatchWords;
static_assert(DirectDecode + 1 == DecodeRowLimit && MaxBatch <= MaxTasks && FullCapacity == 2064 &&
                  FullCapacity < JobBase && LargeCapacity + LargeBatch < JobBase,
              "direct decode plan");
static_assert(MaxTableWidth * PagePools >= MaxPools && MaxPools * 128 <= INT32_MAX &&
                  MaxBatch * MaxPools <= INT32_MAX && MaxBatch * MaxRows <= INT32_MAX,
              "plan index bounds");
static_assert(WaveRows < TaskBase && PrefillTile == 2 * LaunchRows, "prefill schedule layout");
constexpr uint32_t DecodeCores = DecodeBatch * DecodeRows / DecodeTile;
constexpr uint32_t RawPoolsPerRow = 24576, MaxPairHeads = 32;
static_assert(HeaderWords + DecodeBatch * BatchWords == PrefixBase, "fast batch capacity");
}  // namespace pki_plan
