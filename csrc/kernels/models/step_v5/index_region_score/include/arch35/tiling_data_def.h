// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef INDEXER_REGION_SCORE_TILING_DATA_H
#define INDEXER_REGION_SCORE_TILING_DATA_H

#include <cstddef>
#include <cstdint>

// Kernel 预编译需通过宏解析 TILING_KEY_IS，以下宏枚举 MakeTilingKey 组合。
#define INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK 13
#define INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT 269ULL
#define INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT 525ULL
#define INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE 1037ULL

namespace IndexerRegionScore {
constexpr uint32_t SCORE_PLAN_LINE_BYTES = 128U;

#if defined(__CCE_AICORE__)
#define IRS_SCORE_PLAN_INLINE __aicore__ inline constexpr
#else
#define IRS_SCORE_PLAN_INLINE inline constexpr
#endif

IRS_SCORE_PLAN_INLINE uint32_t LimitScorePlanSlots(uint32_t epochs, uint32_t pairs)
{
    return epochs < pairs ? epochs : pairs;
}

// Bounded execution retains one immutable cut slot per epoch in a core-sized window.
IRS_SCORE_PLAN_INLINE uint32_t ScorePlanWindowSlots(uint32_t totalTokens, uint32_t batchTokens, uint32_t pairs)
{
    return LimitScorePlanSlots(batchTokens == 0U ? 1U : totalTokens / batchTokens + (totalTokens % batchTokens != 0U),
                               pairs);
}

IRS_SCORE_PLAN_INLINE uint64_t ScorePlanWorkspaceBytes(uint32_t requests, uint32_t pairs, uint32_t totalTokens = 0U,
                                                       uint32_t batchTokens = 0U)
{
    return requests <= 1U || pairs <= 1U
               ? 0U
               : (static_cast<uint64_t>(pairs) + 2U) * SCORE_PLAN_LINE_BYTES *
                         ScorePlanWindowSlots(totalTokens, batchTokens, pairs) +
                     static_cast<uint64_t>(pairs) * SCORE_PLAN_LINE_BYTES +
                     (static_cast<uint64_t>(requests) * 8U * sizeof(uint32_t) + SCORE_PLAN_LINE_BYTES - 1U) /
                         SCORE_PLAN_LINE_BYTES * SCORE_PLAN_LINE_BYTES;
}

#undef IRS_SCORE_PLAN_INLINE

inline constexpr uint32_t kSelectionRequestPlan = 1U << 19U;

// 位 [1:0] 为缓存模式：0 连续、1 分页，2/3 保留。
// 位 [5:2] 为 maskMode 原值，预留 0..9，目前支持 3。
// 位 [7:6] 保留。
// 位 [8] 为分页短 Q 驻留流水。
// 位 [9] 为分页自适应驻留流水，设备根据实际请求决定驻留策略。
// 位 [12:10] 为 spec_opt：0 表示通用实现，1 表示模型 Decode，2..7 保留。
// TopK 始终执行；位 [63:13] 必须为零。
// TopK 数量和权重类型仍保存在 POD 中。
constexpr uint32_t TILING_KEY_CACHE_SHIFT = 0U;
constexpr uint32_t TILING_KEY_CACHE_WIDTH = 2U;
constexpr uint32_t TILING_KEY_MASK_SHIFT = TILING_KEY_CACHE_SHIFT + TILING_KEY_CACHE_WIDTH;
constexpr uint64_t TILING_KEY_QUERY_RESIDENT = 1ULL << 8U;
constexpr uint64_t TILING_KEY_ADAPTIVE_RESIDENT = 1ULL << 9U;
constexpr uint32_t TILING_KEY_SPEC_OPT_SHIFT = 10U;
constexpr uint32_t TILING_KEY_SPEC_OPT_WIDTH = 3U;
constexpr uint64_t TILING_KEY_SPEC_OPT_MASK = ((1ULL << TILING_KEY_SPEC_OPT_WIDTH) - 1ULL) << TILING_KEY_SPEC_OPT_SHIFT;
enum class SpecOpt : uint32_t { None = 0U, ModelDecode = 1U };

constexpr uint32_t FP8_RESIDENT_QUERY_TILE_ROWS = 32U;
constexpr uint32_t FP8_RESIDENT_KEY_MACRO_COLUMNS = 512U;
constexpr uint32_t FP8_RESIDENT_KEY_MICRO_COLUMNS = 128U;
constexpr uint32_t FP8_RESIDENT_MAX_REQUESTS = 64U;
constexpr uint32_t FP8_RESIDENT_QUERY_BAND_TILES = 4U;
// 调用方编码前校验模式；不得截断保留值或将 maskMode 折叠为布尔值，以免误选其他策略。
inline constexpr uint64_t MakeTilingKey(uint32_t cacheMode, uint32_t maskMode, SpecOpt specOpt = SpecOpt::None)
{
    return (static_cast<uint64_t>(cacheMode) << TILING_KEY_CACHE_SHIFT) |
           (static_cast<uint64_t>(maskMode) << TILING_KEY_MASK_SHIFT) |
           (static_cast<uint64_t>(specOpt) << TILING_KEY_SPEC_OPT_SHIFT);
}

static_assert(MakeTilingKey(1U, 3U, SpecOpt::ModelDecode) == INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE &&
                  (INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT & TILING_KEY_SPEC_OPT_MASK) == 0U,
              "model decode must have a distinct three-bit spec_opt field");
static_assert(MakeTilingKey(1U, 3U) == INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK &&
                  (MakeTilingKey(1U, 3U) | TILING_KEY_QUERY_RESIDENT) ==
                      INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT &&
                  (MakeTilingKey(1U, 3U) | TILING_KEY_ADAPTIVE_RESIDENT) ==
                      INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT,
              "resident keys must preserve the paged causal layout");

}  // namespace IndexerRegionScore

namespace IndexerRegionScorePaged {
constexpr uint64_t PAGE_LOAD_ALIGNED = 0U;
constexpr uint64_t PAGE_LOAD_WITH_OFFSET = 1U;
enum class ScoreSchedule : uint32_t { Auto = 0U, Rotate = 1U };
// Host 与设备端共用此 POD，所有步长均以元素计。
struct alignas(8) PagedTilingData {
    uint32_t totalTokens;
    uint32_t groups;
    uint32_t headsPerGroup;
    uint32_t proxyDim;
    uint32_t numRequests;
    uint32_t pageCols;
    uint32_t summariesPerPage;
    uint32_t seqK;   // 逻辑 R 长度，不超过 pageCols*summariesPerPage，范围为 uint32。
    uint32_t qTile;  // Q 范围分片的 token 粒度。
    uint32_t kTile;
    uint32_t usedCubeCores;
    uint32_t maskMode;
    // headScale 不为 1.0 时，在加权 ReLU 归约前缩放所有 head 权重。
    float headScale;
    uint32_t keyPagesPerMacro;
    uint32_t qShardCount;  // 连续 Q 范围分片数。
    uint32_t kShardCount;  // 每个 Q 分片的连续 K 宏分片数。
    // Scalar 页段规划器要求正 block_table 页 ID 小于 paged_key_summary 的物理页数。
    uint32_t numPhysicalPages;
    // 类型编码为 0=FP32、1=BF16、2=FP16；AIV 路径将权重扩展为 FP32。
    uint32_t weightDtype;
    uint64_t qStrideToken;
    uint64_t qStrideGroup;
    uint64_t qStrideHead;
    uint64_t weightStrideToken;
    uint64_t weightStrideGroup;
    uint64_t cacheStridePage;
    uint64_t cacheStrideRegion;
    uint64_t blockTableStrideRequest;
    uint64_t outputStrideGroup;
    uint64_t outputStrideToken;
    uint64_t reservedStride0;  // 相对 Kernel workspace 指针的 Scratch 字节偏移。
    // Host 推导的分页搬运模式，非用户属性；0=页对齐，1=支持页内起点。
    uint64_t pageLoadMode;
    uint32_t regionSize;
    // 位 [15:0] 为 topK，位 19 为请求分组计划；输出始终追加当前 region。
    uint32_t selectionConfig;
    // Zero batchTokens preserves the full-Score ABI behavior. Runtime batch
    // coordinates always refer to the original global Q/request positions.
    uint32_t batchTokens;
    uint32_t batchBegin;
    uint32_t batchCount;
    ScoreSchedule scoreSchedule;  // Host may select rotation directly; Auto selects residency on device.
    uint64_t scorePoolOffset;     // bytes relative to the kernel workspace pointer
};
static_assert(offsetof(PagedTilingData, pageLoadMode) == 160, "page-load ABI offset");
static_assert(offsetof(PagedTilingData, regionSize) == 168, "region-size ABI offset");
static_assert(offsetof(PagedTilingData, selectionConfig) == 172, "selection ABI offset");
static_assert(offsetof(PagedTilingData, scoreSchedule) == 188, "score-schedule ABI offset");
static_assert(sizeof(PagedTilingData) % 8 == 0, "paged tiling must be naturally aligned");
static_assert(offsetof(PagedTilingData, keyPagesPerMacro) == 52, "key-pages ABI offset");
static_assert(sizeof(PagedTilingData) == 200, "update every paged tiling-data packer");
}  // namespace IndexerRegionScorePaged

// CANN Tiling 注册宏要求标准 Host 命名空间；此别名供 Host 与设备入口共用。
namespace optiling {
using PagedTilingData = IndexerRegionScorePaged::PagedTilingData;
}  // namespace optiling

#endif
