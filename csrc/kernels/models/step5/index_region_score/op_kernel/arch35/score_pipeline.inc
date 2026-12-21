// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Instantiated in each pipeline namespace with its original scheduler.
// Keep the weighted device plan out of the grid specialization.

#include <type_traits>
#include "../../include/arch35/tiling_data_def.h"
#include "contracts/common.hpp"
#include "sync/subblock_barrier.hpp"
#include "block/key_loader.hpp"
#include "detail/request.hpp"
namespace IRS_SCORE_PIPELINE_NAMESPACE {
#if IRS_SCORE_PIPELINE_WEIGHTED
using namespace IndexerRegionScorePaged;
#endif
using namespace AscendC;

constexpr uint32_t PAGED_H = 4U;
constexpr uint32_t PAGED_D = 256U;
constexpr uint32_t PAGED_MQ_MAX = 32U;
constexpr uint32_t PAGED_K_MACRO = kPagedKeyMacro;
constexpr uint32_t PAGED_NR = 128U;
constexpr uint32_t PAGED_M_MAX = 128U;
constexpr uint32_t PAGED_Q_ROWS_MAX = 256U;
constexpr uint32_t PAGED_PIPE_SLOTS = 2U;
// 16-bit operands occupy the complete 64 KiB L0A/B. One permit protects the
// shared operand slot; FP8 preserves its original two operand slots.
constexpr uint32_t PAGED_OPERAND_SLOTS = kQkElementBytes == 1U ? 2U : 1U;
static_assert(kQkElementBytes == 1U || kQkElementBytes == 2U, "unsupported Q/K element width");
static_assert(kPagedKeyL1Slots * kPagedKeyL1Bytes +
    PAGED_PIPE_SLOTS * PAGED_Q_ROWS_MAX * PAGED_D * kQkElementBytes <= 512U * 1024U,
    "Q/K resident buffers exceed A5 L1 capacity");
static_assert(PAGED_OPERAND_SLOTS * PAGED_M_MAX * PAGED_D * kQkElementBytes <= 64U * 1024U,
    "Q operand exceeds A5 L0A capacity");
static_assert(PAGED_OPERAND_SLOTS * PAGED_NR * PAGED_D * kQkElementBytes <= 64U * 1024U,
    "K operand exceeds A5 L0B capacity");
constexpr uint32_t PAGED_QUERIES_PER_AIV_MAX = PAGED_MQ_MAX / 2U;
constexpr uint32_t PAGED_RESULT_SLOT_ELEMENTS = PAGED_M_MAX * PAGED_NR;
// A single real Q can contain all 32 flattened group rows of an M128/H4 tile.
// Keep the resident 16-row VF contract separate from generic Score capacity.
constexpr uint32_t PAGED_LOCAL_SCORE_ROWS_MAX = PAGED_MQ_MAX;
constexpr uint32_t PAGED_OUTPUT_SLOT_ELEMENTS = PAGED_LOCAL_SCORE_ROWS_MAX * PAGED_NR;
constexpr uint32_t PAGED_WEIGHT_FP32_ELEMENTS = 272U;
constexpr uint32_t PAGED_WEIGHT_INPUT_BYTES = 1024U;
constexpr uint32_t PAGED_H4_WEIGHT_ROW_STRIDE = 32U / sizeof(float);
using RegionScoreSyncPolicy = SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy;
constexpr uint32_t PAGED_SYNC_MODE = RegionScoreSyncPolicy::kSyncMode;
constexpr uint32_t PAGED_C_FREE_EVENT = RegionScoreSyncPolicy::kVecToCube;
constexpr uint32_t PAGED_C_READY_EVENT = RegionScoreSyncPolicy::kCubeToVec;
constexpr uint32_t PAGED_WORK_DRAINED_EVENT = 10U;
constexpr uint32_t PAGED_AIV1_EVENT_OFFSET = RegionScoreSyncPolicy::kAivPairOffset;
constexpr FixpipeConfig PAGED_FIX_TO_UB_ROW_MAJOR = {CO2Layout::ROW_MAJOR, true};
__aicore__ inline uint32_t PagedMin(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

__aicore__ inline uint32_t PagedMax(uint32_t left, uint32_t right)
{
    return left > right ? left : right;
}

__aicore__ inline uint32_t PagedAlignUp(uint32_t value, uint32_t alignment)
{
    return SparseIndexer::Common::AlignUp(value, alignment);
}

#if !IRS_SCORE_PIPELINE_WEIGHTED
__aicore__ __attribute__((always_inline)) inline void ResetScorePipe(TPipe *pipe)
{
    pipe->Reset();
    if ASCEND_IS_AIC {
        // Reset preserves the original M_MTE1 permits but resets their allocation bookkeeping.
        // Reserve IDs 0/1/2 again so the next stage cannot reuse them before Destroy.
        (void)pipe->AllocEventID<HardEvent::M_MTE1>();
        (void)pipe->AllocEventID<HardEvent::M_MTE1>();
        (void)pipe->AllocEventID<HardEvent::M_MTE1>();
    }
}

// Bounded outputs reuse the Score pool only after every pair has finished selection.
__aicore__ __attribute__((always_inline)) inline void BeginBatch(PagedTilingData& t, uint32_t begin, GM_ADDR workspace,
                                                                 GM_ADDR& output)
{
    if (t.batchTokens != 0U) {
        t.batchBegin = begin;
        t.batchCount = PagedMin(t.batchTokens, t.totalTokens - begin);
        output = workspace + t.scorePoolOffset;
    }
}

template <bool ResetLast = false>
__aicore__ __attribute__((always_inline)) inline bool AdvanceBatch(const PagedTilingData& t, uint32_t& begin,
                                                                   TPipe* pipe)
{
    if (t.batchTokens == 0U) {
        return false;
    }
    RegionScoreSyncPolicy::GlobalBarrier();
    begin += t.batchCount;
    if (ResetLast || begin < t.totalTokens) {
        ResetScorePipe(pipe);
    }
    return begin < t.totalTokens;
}

__aicore__ inline bool UseScoreGroupFusion(const PagedTilingData &tiling)
{
    return tiling.groups != 0U && (tiling.groups % 4U) == 0U &&
           tiling.headsPerGroup >= 4U && tiling.headsPerGroup <= PAGED_M_MAX &&
           (tiling.headsPerGroup % 4U) == 0U;
}

__aicore__ inline uint32_t ScoreGroupTile(const PagedTilingData &tiling, bool allowTail = false)
{
    const uint32_t heads = tiling.headsPerGroup;
    const uint32_t capacity = PagedMin(tiling.groups, PAGED_M_MAX / heads);
    for (uint32_t count = capacity; count > 0U; --count) {
        if ((count * heads) % 16U == 0U && (allowTail || tiling.groups % count == 0U)) {
            return count;
        }
    }
    return capacity;
}
#endif

} // namespace IRS_SCORE_PIPELINE_NAMESPACE

#if IRS_SCORE_PIPELINE_WEIGHTED
#include "weighted/block_scheduler.hpp"
#include "weighted/score_plan_prescreen.hpp"
#else
#include "block/block_scheduler.hpp"
#endif
#include "block/block_mmad.hpp"
#include "block/block_reduce_head.hpp"

namespace IRS_SCORE_PIPELINE_NAMESPACE {

#if IRS_SCORE_PIPELINE_WEIGHTED

__aicore__ inline uint32_t ScoreQueryBand(const PagedTilingData &tiling)
{
    const uint32_t groups = IndexerRegionScorePaged::UseScoreGroupFusion(tiling) ? IndexerRegionScorePaged::ScoreGroupTile(tiling) : 1U;
    return (tiling.qTile * groups * tiling.headsPerGroup) % 16U == 0U
        ? 2U * tiling.qTile : tiling.qTile;
}
#endif

// Share the hot loop between single and bounded batches without moving buffer
// setup, release or the TopK barrier across the device call boundary.
#if defined(TILING_KEY_VAR) && TILING_KEY_VAR == INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
#define IRS_SCORE_LOOP_ATTR __attribute__((noinline))
#else
#define IRS_SCORE_LOOP_ATTR inline
#endif

template <typename KeyAdapter>
class KeyResidentCompute final {
    using MmadBlock = IndexerRegionScorePaged::RegionScoreBlockMmad;
    using ReduceHeadBlock = IndexerRegionScorePaged::RegionScoreBlockReduceHead;

    friend struct RegionScoreRequestPolicy;
public:
    __aicore__ inline void Init(GM_ADDR indexQ, GM_ADDR weights,
                                GM_ADDR actualKvLengths, GM_ADDR output,
                                const PagedTilingData *tiling, TPipe *pipe,
                                KeyAdapter *keyAdapter)
    {
        tiling_ = *tiling;
        pipe_ = pipe;
        keyAdapter_ = keyAdapter;
        indexQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(indexQ));
        weightsFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        weightsBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weights));
        weightsFp16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weights));
        actualKvLengthsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(actualKvLengths));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));

        if ASCEND_IS_AIC {
            InitCubeBuffers();
        } else {
            InitVectorBuffers();
        }
#if IRS_SCORE_PIPELINE_WEIGHTED
    }

    __aicore__ inline void ConfigureDeviceSchedule(GM_ADDR cu, GM_ADDR kv, GM_ADDR plan,
        const ScorePartition *prepared = nullptr)
    {
        scheduleCu_ = cu;
        balanceQBand_ = QMacroTile(UseGroupFused() ? GroupTile() : 1U);
        LocalTensor<int32_t> metadata;
        if ASCEND_IS_AIV {
            metadata = acc_.template ReinterpretCast<int32_t>();
        }
        scorePartition_ = prepared != nullptr ? *prepared : PrepareScorePartition(
            tiling_, cu, kv, plan, balanceQBand_, PairCore(), metadata);
#endif
    }

    __aicore__ inline void Release()
    {
        if ASCEND_IS_AIC {
            ReleaseCubeEvents();
        } else {
            DrainOutputStores();
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVector_);
            pipe_->ReleaseEventID<HardEvent::V_S>(vectorToScalar_);
            pipe_->ReleaseEventID<HardEvent::S_V>(scalarToVector_);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(vectorToMte2_);
            pipe_->ReleaseEventID<HardEvent::V_MTE3>(vectorToMte3_);
            for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
                pipe_->ReleaseEventID<HardEvent::MTE3_V>(outputStoreDone_[slot]);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (UseGroupFused()) {
            if ASCEND_IS_AIC {
                ProcessRequests<true, true>();
            } else {
                ProcessRequests<true, false>();
            }
        } else if ASCEND_IS_AIC {
            ProcessRequests<false, true>();
        } else {
            ProcessRequests<false, false>();
        }
    }

private:
    __aicore__ inline void InitResultSlots()
    {
        for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
            pipe_->InitBuffer(mmOutBuf_[slot], PAGED_RESULT_SLOT_ELEMENTS * sizeof(float));
            mmOut_[slot] = mmOutBuf_[slot].Get<float>();
        }
    }

    __aicore__ inline void InitCubeBuffers()
    {
        SetMMRowMajor();
        pipe_->InitBuffer(qL1Buf_, PAGED_PIPE_SLOTS * PAGED_Q_ROWS_MAX * PAGED_D * kQkElementBytes);
        pipe_->InitBuffer(qL0Buf_, PAGED_OPERAND_SLOTS * PAGED_M_MAX * PAGED_D * kQkElementBytes);
        pipe_->InitBuffer(kL0Buf_, PAGED_OPERAND_SLOTS * PAGED_NR * PAGED_D * kQkElementBytes);
        pipe_->InitBuffer(cL0Buf_,
                          PAGED_PIPE_SLOTS * PAGED_M_MAX * PAGED_NR * sizeof(float));
        InitResultSlots();

        LocalTensor<QkInputType> qL1Pool = qL1Buf_.Get<QkInputType>();
        for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
            qL1_[slot] = qL1Pool[slot * PAGED_Q_ROWS_MAX * PAGED_D];
            qReady_[slot] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            qFree_[slot] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            if (slot < PAGED_OPERAND_SLOTS) {
                mToMte1_[slot] = pipe_->AllocEventID<HardEvent::M_MTE1>();
                SetFlag<HardEvent::M_MTE1>(mToMte1_[slot]);
            }
            fixToM_[slot] = pipe_->AllocEventID<HardEvent::FIX_M>();
            SetFlag<HardEvent::MTE1_MTE2>(qFree_[slot]);
            SetFlag<HardEvent::FIX_M>(fixToM_[slot]);
        }
        qL0_ = qL0Buf_.Get<QkInputType>();
        kL0_ = kL0Buf_.Get<QkInputType>();
        cL0_ = cL0Buf_.Get<float>();
        mte1ToM_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        mToFix_ = pipe_->AllocEventID<HardEvent::M_FIX>();
    }

    __aicore__ inline void InitVectorBuffers()
    {
        InitResultSlots();
        pipe_->InitBuffer(accBuf_,
                          PAGED_PIPE_SLOTS * PAGED_OUTPUT_SLOT_ELEMENTS * sizeof(float));
        // 跨步 GM 行分别搬入 32 字节对齐的 UB 行。
        pipe_->InitBuffer(weightUbBuf_, PAGED_WEIGHT_FP32_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(weightInputUbBuf_, PAGED_WEIGHT_INPUT_BYTES);
        pipe_->InitBuffer(cuSeqLensUbBuf_, 2U * sizeof(int32_t));
        pipe_->InitBuffer(visibleUbBuf_, PAGED_LOCAL_SCORE_ROWS_MAX * sizeof(int32_t));
        acc_ = accBuf_.Get<float>();
        weightUb_ = weightUbBuf_.Get<float>();
        weightInputBf16Ub_ = weightInputUbBuf_.Get<bfloat16_t>();
        weightInputFp16Ub_ = weightInputUbBuf_.Get<half>();
        visibleUb_ = visibleUbBuf_.Get<int32_t>();
        mte2ToVector_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        vectorToScalar_ = pipe_->AllocEventID<HardEvent::V_S>();
        scalarToVector_ = pipe_->AllocEventID<HardEvent::S_V>();
        vectorToMte2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        vectorToMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
            outputStoreDone_[slot] = pipe_->AllocEventID<HardEvent::MTE3_V>();
        }
    }

    __aicore__ inline LocalTensor<float> MmOut(uint32_t flatOffset)
    {
        const uint32_t slot = flatOffset / PAGED_RESULT_SLOT_ELEMENTS;
        return mmOut_[slot][flatOffset - slot * PAGED_RESULT_SLOT_ELEMENTS];
    }

    __aicore__ inline void ReleaseCubeEvents()
    {
        for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(qFree_[slot]);
            if (slot < PAGED_OPERAND_SLOTS) {
                WaitFlag<HardEvent::M_MTE1>(mToMte1_[slot]);
                pipe_->ReleaseEventID<HardEvent::M_MTE1>(mToMte1_[slot]);
            }
            WaitFlag<HardEvent::FIX_M>(fixToM_[slot]);
            pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(qReady_[slot]);
            pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(qFree_[slot]);
            pipe_->ReleaseEventID<HardEvent::FIX_M>(fixToM_[slot]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE1_M>(mte1ToM_);
        pipe_->ReleaseEventID<HardEvent::M_FIX>(mToFix_);
        SetMMColumnMajor();
    }

    __aicore__ inline uint32_t PairCore() const
    {
        uint32_t pair = GetBlockIdx();
        if ASCEND_IS_AIV {
            pair /= GetTaskRation();
        }
        return pair;
    }

    __aicore__ inline uint32_t Heads() const
    {
        return tiling_.headsPerGroup;
    }

    __aicore__ inline bool UseGroupFused() const
    {
        return IndexerRegionScorePaged::UseScoreGroupFusion(tiling_);
    }

    __aicore__ inline uint32_t GroupTile() const
    {
        return IndexerRegionScorePaged::ScoreGroupTile(tiling_);
    }

    __aicore__ inline uint32_t RequestGroupTile(uint32_t rows, uint32_t original) const
    {
        // Actual Q1 requests can use one wider M tile followed by an aligned tail.
        const uint32_t wide = IndexerRegionScorePaged::ScoreGroupTile(tiling_, true);
        const uint32_t groups = tiling_.groups, dim = QkInputDim(tiling_);
        return sizeof(QkInputType) == 2U &&
            requestSingleRow_ && rows == 1U && groups <= PAGED_Q_ROWS_MAX / Heads() &&
            tiling_.qStrideHead == dim && tiling_.qStrideGroup == Heads() * dim &&
            groups <= PAGED_WEIGHT_FP32_ELEMENTS / WeightFp32RowStride() &&
            (tiling_.weightDtype == 0U ||
                groups <= PAGED_WEIGHT_INPUT_BYTES / (WeightNativeRowStride() * sizeof(half))) &&
            tiling_.weightStrideGroup >= Heads() && tiling_.weightStrideToken == groups * tiling_.weightStrideGroup &&
            SparseIndexer::Common::CeilDiv(groups, wide) < SparseIndexer::Common::CeilDiv(groups, original)
            ? wide : original;
    }

    __aicore__ inline uint32_t WeightFp32RowStride() const
    {
        return PagedAlignUp(Heads() * sizeof(float), 32U) / sizeof(float);
    }

    __aicore__ inline uint32_t WeightNativeRowStride() const
    {
        return PagedAlignUp(Heads() * sizeof(half), 32U) / sizeof(half);
    }

    __aicore__ inline uint32_t QMicroTile() const
    {
        return tiling_.qTile;
    }

    __aicore__ inline uint32_t QMacroTile(uint32_t groups = 1U) const
    {
        return (QMicroTile() * groups * Heads()) % 16U == 0U
                   ? 2U * QMicroTile()
                   : QMicroTile();
    }

    __aicore__ inline void GetLocalQueryRangeForSubBlock(uint32_t qCount, uint32_t subBlock,
        uint32_t &localQStart, uint32_t &localQCount,
        uint32_t groupCount = 1U, uint32_t queryOrdinal = 0U) const
    {
        const auto part = IndexerRegionScorePaged::PartitionScoreRows(
            qCount / groupCount, groupCount, Heads(), subBlock, queryOrdinal & 1U);
        localQStart = part.scoreStart;
        localQCount = part.scoreCount;
    }

    using RequestScheduler = SparseIndexer::Common::Block::BlockScheduler<RegionScoreRequestPolicy>;
    struct KeyMacro {
        uint32_t start;
        uint32_t count;
        uint32_t index;
    };

    __aicore__ inline RequestScheduler MakeRequestScheduler() const
    {
#if IRS_SCORE_PIPELINE_WEIGHTED
        using Policy = RegionScoreRequestPolicy;
        auto state = Policy::Init(tiling_, PairCore());
        if (scorePartition_.weighted) {
            Policy::UseWeightedRange(state, scorePartition_);
        } else if (scheduleCu_ != nullptr) {
            Policy::RestrictRequests(state, scheduleCu_);
        }
        return RequestScheduler(state);
#else
        return RequestScheduler(RegionScoreRequestPolicy::Init(tiling_, PairCore()));
#endif
    }

    template <bool GROUP_FUSED = false>
    __aicore__ inline void GatherQueryToL1(uint32_t slot, uint32_t group,
        uint32_t qStart, uint32_t qCount, uint32_t qRowsAlign, uint32_t groupCount = 1U)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(qFree_[slot]);
        const uint32_t rowsPerToken = GROUP_FUSED ? groupCount * Heads() : Heads();
        if constexpr (GROUP_FUSED) {
            qRowsAlign = PagedAlignUp(qCount * rowsPerToken, kPagedNAlignment);
        }
        // 将 Q 的每个连续 [H,D] 切片视为 ND 矩阵，组合为与连续缓存相同的 NZ 矩阵。
        const uint64_t sourceOffset = static_cast<uint64_t>(qStart) * tiling_.qStrideToken +
                                      static_cast<uint64_t>(group) * tiling_.qStrideGroup;
        BlockKeyLoader<QkInputType>::CopyNdMatrices(
            qL1_[slot], indexQGm_[sourceOffset], rowsPerToken, QkInputDim(tiling_), qRowsAlign,
            qCount, tiling_.qStrideToken, rowsPerToken * kPagedInputC0);
        SetFlag<HardEvent::MTE2_MTE1>(qReady_[slot]);
    }

    __aicore__ inline void GatherGroupFusedQueryMacro(
        uint32_t macro, uint32_t groupStart, uint32_t groupCount,
        uint32_t qBegin, uint32_t qEnd)
    {
        const uint32_t qMacroTile = QMacroTile(GroupTile());
        const uint32_t qStart = qBegin + macro * qMacroTile;
        const uint32_t qCount =
            PagedMin(qMacroTile, qEnd - qStart);
        const uint32_t slot = macro % PAGED_PIPE_SLOTS;
        GatherQueryToL1<true>(slot, groupStart, qStart, qCount, 0U, groupCount);
    }

    __aicore__ inline void GatherFlatQueryMacro(uint64_t flatQ,
                                                uint32_t queryMacrosPerGroup,
                                                uint32_t qBegin, uint32_t qEnd)
    {
        const uint32_t group = static_cast<uint32_t>(flatQ / queryMacrosPerGroup);
        const uint32_t queryInGroup = static_cast<uint32_t>(flatQ % queryMacrosPerGroup);
        const uint32_t qStart = qBegin + queryInGroup * QMacroTile();
        const uint32_t qCount = PagedMin(QMacroTile(), qEnd - qStart);
        const uint32_t qRowsAlign = PagedAlignUp(qCount * Heads(), 16U);
        const uint32_t slot = static_cast<uint32_t>(flatQ % PAGED_PIPE_SLOTS);
        GatherQueryToL1(slot, group, qStart, qCount, qRowsAlign);
    }

    __aicore__ inline void LoadOperandsToL0(LocalTensor<QkInputType> keyL1,
                                             uint32_t qRowsAlign, uint32_t kRowsAlign,
                                             uint32_t qRowStart, uint32_t kRowStart,
                                             uint32_t mAlign, uint32_t nAlign,
                                             uint32_t resultSlot, uint32_t querySlot)
    {
        WaitFlag<HardEvent::M_MTE1>(mToMte1_[resultSlot % PAGED_OPERAND_SLOTS]);

        LoadNz(qL0_[(resultSlot % PAGED_OPERAND_SLOTS) * PAGED_M_MAX * PAGED_D],
            qL1_[querySlot], qRowStart, qRowsAlign, mAlign, QkInputDim(tiling_));
        LoadNz(kL0_[(resultSlot % PAGED_OPERAND_SLOTS) * PAGED_NR * PAGED_D],
            keyL1, kRowStart, kRowsAlign, nAlign, QkInputDim(tiling_));

        SetFlag<HardEvent::MTE1_M>(mte1ToM_);
        WaitFlag<HardEvent::MTE1_M>(mte1ToM_);
    }

    __aicore__ inline void RunTileMmad(
        uint32_t mAlign, uint32_t nAlign, uint32_t resultSlot)
    {
        MmadBlock::RunTileMmad(tiling_, cL0_, qL0_, kL0_, fixToM_[resultSlot],
            mToMte1_[resultSlot % PAGED_OPERAND_SLOTS], mToFix_, mAlign, nAlign, resultSlot);
    }

    __aicore__ inline void PublishCubeResult(
        uint32_t mAlign, uint32_t nAlign, uint32_t qCount, uint32_t kCount,
        uint32_t resultSlot, uint32_t groupCount, uint32_t queryOrdinal)
    {
        MmadBlock::PublishPartitionedCubeResult(Heads(), cL0_,
            MmOut(resultSlot * PAGED_RESULT_SLOT_ELEMENTS), fixToM_[resultSlot],
            mAlign, nAlign, qCount / groupCount, groupCount, resultSlot, queryOrdinal & 1U);
    }

    __aicore__ inline void ComputeOneTile(LocalTensor<QkInputType> keyL1,
                                           uint32_t qRowsAlign, uint32_t kRowsAlign,
                                           uint32_t qRowStart, uint32_t kRowStart,
                                           uint32_t qCount, uint32_t kCount,
                                           uint32_t resultSlot, uint32_t querySlot,
                                           bool fullyMasked, uint32_t groupCount, uint32_t queryOrdinal)
    {
        // 全屏蔽 tile 仍保持双 AIV 的空闲/就绪协议，AIV 仅写负无穷。
        if (fullyMasked) {
            RegionScoreSyncPolicy::AicWaitCubeReady(resultSlot);
            RegionScoreSyncPolicy::AicArriveCubeDone(resultSlot);
            return;
        }
        const uint32_t mAlign = PagedAlignUp(qCount * Heads(), 16U);
        const uint32_t nAlign = PagedAlignUp(kCount, 16U);
        LoadOperandsToL0(keyL1, qRowsAlign, kRowsAlign, qRowStart, kRowStart,
                         mAlign, nAlign, resultSlot, querySlot);

        RunTileMmad(mAlign, nAlign, resultSlot);

        PublishCubeResult(mAlign, nAlign, qCount, kCount, resultSlot, groupCount, queryOrdinal);
    }

    __aicore__ inline int32_t VisibleRegions(uint32_t requestBegin, uint32_t token) const
    {
        const int64_t position = requestFirstPosition_ + static_cast<int64_t>(token - requestBegin);
        return static_cast<int32_t>(VisibleCompleteRegions(position, tiling_.regionSize, tiling_.seqK));
    }

    __aicore__ inline void PrepareNextKeyMacro(
        uint32_t request, uint32_t kStart, uint32_t coreKEnd,
        uint32_t keyMacroIndex, bool &nextKeyPrepared)
    {
        if (!nextKeyPrepared && kStart + PAGED_K_MACRO < coreKEnd) {
            const uint32_t nextKStart = kStart + PAGED_K_MACRO;
            const uint32_t nextKCount =
                PagedMin(PAGED_K_MACRO, coreKEnd - nextKStart);
            const uint32_t nextKeySlot =
                (keyMacroIndex + 1U) % kPagedKeyL1Slots;
            keyAdapter_->PrepareKeyMacroToL1(
                request, nextKStart, nextKCount, nextKeySlot,
                PagedAlignUp(nextKCount, kPagedNAlignment));
            nextKeyPrepared = true;
        }
    }

    struct RequestTiles {
        RequestScheduler::Coord work;
        uint32_t groupTile;
        uint32_t qMicroTile;
        uint32_t qMacroTile;
        uint32_t queryMacrosPerGroup;
    };

    template <bool GROUP_FUSED>
    __aicore__ inline void ComputeCubeQueryMicro(
        LocalTensor<QkInputType> keyL1, uint32_t qRowsAlign, uint32_t kRowsAlign,
        uint32_t qRowStart, uint32_t qCount, uint32_t qMicroTile,
        uint32_t groupCount, uint32_t queryOrdinal, uint32_t request,
        uint32_t kStart, uint32_t kMacroCount, uint32_t querySlot, int32_t maxVisible,
        uint32_t &streamLoop, bool &nextKeyPrepared, uint32_t coreKEnd, uint32_t keyMacroIndex)
    {
        for (uint32_t kMicro = 0U;
             kMicro < kMacroCount; kMicro += PAGED_NR) {
            const uint32_t kMicroCount =
                PagedMin(PAGED_NR, kMacroCount - kMicro);
            const uint32_t resultSlot =
                streamLoop % PAGED_PIPE_SLOTS;
            const bool fullyMasked = (GROUP_FUSED || (qCount == qMicroTile && kMicroCount == PAGED_NR)) &&
                static_cast<int32_t>(kStart + kMicro) >= maxVisible;
            ComputeOneTile(
                keyL1, qRowsAlign, kRowsAlign,
                qRowStart, kMicro,
                qCount * groupCount, kMicroCount,
                resultSlot, querySlot, fullyMasked, groupCount, queryOrdinal);
            ++streamLoop;

            PrepareNextKeyMacro(request, kStart, coreKEnd,
                                keyMacroIndex, nextKeyPrepared);
        }
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ComputeCubeQueryMacro(
        LocalTensor<QkInputType> keyL1, uint32_t qRowsAlign, uint32_t kRowsAlign,
        uint32_t qMacroCount, uint32_t qMicroTile, uint32_t groupCount, uint32_t rowsPerToken,
        uint32_t request, uint32_t requestQBegin, uint32_t qStart, uint32_t kStart,
        uint32_t kMacroCount, uint32_t querySlot, uint32_t &streamLoop,
        bool &nextKeyPrepared, uint32_t coreKEnd, uint32_t keyMacroIndex)
    {
        for (uint32_t qMicro = 0U; qMicro < qMacroCount;
             qMicro += qMicroTile) {
            const uint32_t qMicroCount = PagedMin(
                qMicroTile, qMacroCount - qMicro);
            int32_t maxVisible = 0;
            if (GROUP_FUSED || qMicroCount == qMicroTile) {
                maxVisible = VisibleRegions(requestQBegin, qStart + qMicro + qMicroCount - 1U);
            }
            ComputeCubeQueryMicro<GROUP_FUSED>(keyL1, qRowsAlign, kRowsAlign, qMicro * rowsPerToken,
                                qMicroCount, qMicroTile, groupCount, qStart + qMicro, request, kStart, kMacroCount,
                                querySlot, maxVisible, streamLoop, nextKeyPrepared,
                                coreKEnd, keyMacroIndex);
        }
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ConsumeQueryMacros(
        LocalTensor<QkInputType> keyL1, uint32_t kRowsAlign, uint64_t queryMacroCount,
        uint32_t queryMacrosPerGroup, uint32_t qMacroTile, uint32_t qMicroTile,
        uint32_t groupStart, uint32_t groupCount, uint32_t qBegin, uint32_t qEnd,
        uint32_t request, uint32_t requestQBegin, uint32_t kStart, uint32_t kMacroCount,
        uint32_t &streamLoop, bool &nextKeyPrepared, uint32_t coreKEnd, uint32_t keyMacroIndex)
    {
        for (uint64_t macro = 0U; macro < queryMacroCount; ++macro) {
            const uint32_t queryInGroup = static_cast<uint32_t>(GROUP_FUSED ? macro : macro % queryMacrosPerGroup);
            const uint32_t qStart = qBegin + queryInGroup * qMacroTile;
            const uint32_t qCount = PagedMin(qMacroTile, qEnd - qStart);
            const uint32_t slot = static_cast<uint32_t>(macro % PAGED_PIPE_SLOTS);
            const uint32_t rowsPerToken = groupCount * Heads();
            const uint32_t qRowsAlign = PagedAlignUp(qCount * rowsPerToken, kPagedNAlignment);
            WaitFlag<HardEvent::MTE2_MTE1>(qReady_[slot]);
            if (macro + 1U < queryMacroCount) {
                if constexpr (GROUP_FUSED) {
                    GatherGroupFusedQueryMacro(static_cast<uint32_t>(macro + 1U), groupStart, groupCount, qBegin, qEnd);
                } else {
                    GatherFlatQueryMacro(macro + 1U, queryMacrosPerGroup, qBegin, qEnd);
                }
            }
            ComputeCubeQueryMacro<GROUP_FUSED>(keyL1, qRowsAlign, kRowsAlign, qCount,
                qMicroTile, groupCount, rowsPerToken, request, requestQBegin,
                qStart, kStart, kMacroCount, slot, streamLoop, nextKeyPrepared, coreKEnd, keyMacroIndex);
            // All operand loads must finish before the producer reuses this Q slot.
            SetFlag<HardEvent::MTE1_MTE2>(qFree_[slot]);
        }
    }

    __aicore__ inline void ConsumeGroupFusedKeyMacro(
        LocalTensor<QkInputType> keyL1, uint32_t kRowsAlign, const RequestTiles &tiles,
        const KeyMacro &macro, uint32_t &streamLoop, bool &nextKeyPrepared)
    {
        const bool packedQuery = tiles.work.qEnd - tiles.work.qBegin == 1U &&
            tiling_.groups > tiles.groupTile && tiling_.groups <= PAGED_Q_ROWS_MAX / Heads() &&
            (tiles.groupTile * Heads()) % kPagedNAlignment == 0U &&
            tiling_.qStrideHead == QkInputDim(tiling_) && tiling_.qStrideGroup == Heads() * QkInputDim(tiling_);
        if (packedQuery) {
            // This Q copy is consumed and released within the current K macro.
            GatherQueryToL1<true>(0U, 0U, tiles.work.qBegin, 1U, 0U, tiling_.groups);
            WaitFlag<HardEvent::MTE2_MTE1>(qReady_[0U]);
            for (uint32_t groupStart = 0U; groupStart < tiling_.groups; groupStart += tiles.groupTile) {
                ComputeCubeQueryMicro<true>(
                    keyL1, PagedAlignUp(tiling_.groups * Heads(), kPagedNAlignment), kRowsAlign,
                    groupStart * Heads(), 1U, tiles.qMicroTile, PagedMin(tiles.groupTile, tiling_.groups - groupStart),
                    tiles.work.qBegin, tiles.work.request, macro.start, macro.count, 0U,
                    VisibleRegions(tiles.work.requestQBegin, tiles.work.qBegin),
                    streamLoop, nextKeyPrepared, tiles.work.kEnd, macro.index);
            }
            SetFlag<HardEvent::MTE1_MTE2>(qFree_[0U]);
            return;
        }
        for (uint32_t groupStart = 0U;
             groupStart < tiling_.groups; groupStart += tiles.groupTile) {
            const uint32_t groupCount =
                PagedMin(tiles.groupTile, tiling_.groups - groupStart);
            GatherGroupFusedQueryMacro(
                0U, groupStart, groupCount, tiles.work.qBegin, tiles.work.qEnd);
            ConsumeQueryMacros<true>(keyL1, kRowsAlign, tiles.queryMacrosPerGroup, tiles.queryMacrosPerGroup,
                tiles.qMacroTile, tiles.qMicroTile, groupStart, groupCount, tiles.work.qBegin, tiles.work.qEnd,
                tiles.work.request, tiles.work.requestQBegin,
                macro.start, macro.count, streamLoop, nextKeyPrepared, tiles.work.kEnd, macro.index);
        }
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ConsumeCubeKeyMacro(
        const RequestTiles &tiles, const KeyMacro &macro, uint32_t &streamLoop)
    {
        const auto [request, requestQBegin, qBegin, qEnd, coreKBegin, coreKEnd] = tiles.work;
        const uint64_t flatQueryMacros = GROUP_FUSED ? 0U :
            static_cast<uint64_t>(tiling_.groups) * tiles.queryMacrosPerGroup;
        const auto [kStart, kMacroCount, keyMacroIndex] = macro;
        const uint32_t keySlot = keyMacroIndex % kPagedKeyL1Slots;
        const uint32_t kRowsAlign = PagedAlignUp(kMacroCount, kPagedNAlignment);
        keyAdapter_->WaitKeyMacroReady(keySlot);
        LocalTensor<QkInputType> keyL1 = keyAdapter_->GetKeyL1(keySlot);

        bool nextKeyPrepared = false;
        if constexpr (GROUP_FUSED) {
            ConsumeGroupFusedKeyMacro(keyL1, kRowsAlign, tiles, macro, streamLoop, nextKeyPrepared);
        } else {
            GatherFlatQueryMacro(0U, tiles.queryMacrosPerGroup, qBegin, qEnd);
            ConsumeQueryMacros<false>(keyL1, kRowsAlign, flatQueryMacros, tiles.queryMacrosPerGroup,
                tiles.qMacroTile, tiles.qMicroTile, 0U, 1U, qBegin, qEnd, request, requestQBegin, kStart, kMacroCount,
                streamLoop, nextKeyPrepared, coreKEnd, keyMacroIndex);
        }
        // 当前 K 宏块须驻留至请求中所有组和 Q 宏块消费完成。
        keyAdapter_->ReleaseKeyMacroSlot(keySlot);
    }

    template <bool GROUP_FUSED, bool CUBE>
    __aicore__ IRS_SCORE_LOOP_ATTR void ProcessRequests()
    {
        if constexpr (!CUBE) {
            for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
                RegionScoreSyncPolicy::AivArriveVecReady(slot);
            }
        }
        uint32_t streamLoop = 0U;
        const uint32_t groupTile = GROUP_FUSED ? GroupTile() : 1U;
        const uint32_t qMicroTile = QMicroTile();
        const uint32_t qMacroTile = QMacroTile(groupTile);
        auto scheduler = MakeRequestScheduler();
        RequestScheduler::Coord work;
        while (scheduler.Next(work, *this)) {
            const RequestTiles tiles{work,
                GROUP_FUSED ? RequestGroupTile(work.qEnd - work.qBegin, groupTile) : 1U,
                qMicroTile, qMacroTile, (work.qEnd - work.qBegin + qMacroTile - 1U) / qMacroTile};
            const uint32_t firstMacro = work.kBegin / PAGED_K_MACRO;
            if constexpr (CUBE) {
                if (tiles.queryMacrosPerGroup == 0U || (!GROUP_FUSED && tiling_.groups == 0U)) {
                    continue;
                }
                const uint32_t count = PagedMin(PAGED_K_MACRO, work.kEnd - work.kBegin);
                keyAdapter_->PrepareKeyMacroToL1(work.request, work.kBegin, count,
                    firstMacro % kPagedKeyL1Slots, PagedAlignUp(count, kPagedNAlignment));
            }
            uint32_t index = firstMacro;
            for (uint32_t k = work.kBegin; k < work.kEnd; k += PAGED_K_MACRO, ++index) {
                const KeyMacro macro{k, PagedMin(PAGED_K_MACRO, work.kEnd - k), index};
                if constexpr (CUBE) {
                    ConsumeCubeKeyMacro<GROUP_FUSED>(tiles, macro, streamLoop);
                } else {
                    ConsumeVectorKeyMacro<GROUP_FUSED>(tiles, macro, streamLoop);
                }
            }
        }
        if constexpr (CUBE) {
            // Consume the final free generation from both Vectors, including unused slots.
            for (uint32_t slot = 0U; slot < PAGED_PIPE_SLOTS; ++slot) {
                RegionScoreSyncPolicy::AicWaitCubeReady(slot);
            }
            CrossCoreSetFlag<PAGED_SYNC_MODE, PIPE_FIX>(PAGED_WORK_DRAINED_EVENT);
            CrossCoreSetFlag<PAGED_SYNC_MODE, PIPE_FIX>(PAGED_WORK_DRAINED_EVENT + PAGED_AIV1_EVENT_OFFSET);
        } else {
            CrossCoreWaitFlag<PAGED_SYNC_MODE, PIPE_V>(PAGED_WORK_DRAINED_EVENT);
        }
    }

    __aicore__ inline bool LoadRequestSpan(uint32_t request,
                                            uint32_t &begin, uint32_t &end)
    {
        if (!keyAdapter_->GetRequestTokenSpan(request, begin, end)) {
            return false;
        }
        requestSingleRow_ = end - begin == 1U;
        requestFirstPosition_ = RequestFirstTokenPosition(
            actualKvLengthsGm_.GetValue(request), begin, end);
        return true;
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void LoadWeightRows(uint32_t qStart, uint32_t groupStart,
        uint32_t groupCount, uint32_t localStart, uint32_t localCount)
    {
        if (localCount == 0U) {
            return;
        }
        const uint64_t sourceOffset =
            static_cast<uint64_t>(qStart + (GROUP_FUSED ? localStart / groupCount : localStart)) * tiling_.weightStrideToken +
            static_cast<uint64_t>(groupStart) * tiling_.weightStrideGroup;
        const bool contiguous = !GROUP_FUSED || (groupCount == tiling_.groups &&
            tiling_.weightStrideToken == groupCount * tiling_.weightStrideGroup);
        if (contiguous) {
            ReduceHeadBlock::LoadWeights(
                tiling_.weightDtype, Heads(), localCount,
                GROUP_FUSED ? tiling_.weightStrideGroup : tiling_.weightStrideToken,
                sourceOffset, weightUb_, weightInputBf16Ub_, weightInputFp16Ub_,
                weightsFp32Gm_, weightsBf16Gm_, weightsFp16Gm_);
        } else {
            for (uint32_t row = 0U; row < localCount; row += groupCount) {
                ReduceHeadBlock::LoadWeights(
                    tiling_.weightDtype, Heads(), groupCount, tiling_.weightStrideGroup,
                    sourceOffset + static_cast<uint64_t>(row / groupCount) * tiling_.weightStrideToken,
                    weightUb_[row * WeightFp32RowStride()],
                    weightInputBf16Ub_[row * WeightNativeRowStride()],
                    weightInputFp16Ub_[row * WeightNativeRowStride()],
                    weightsFp32Gm_, weightsBf16Gm_, weightsFp16Gm_);
            }
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToVector_);
    }

    __aicore__ inline void LoadVisibleRows(uint32_t requestBegin,
        uint32_t qStart, uint32_t groupCount, uint32_t localStart, uint32_t localCount)
    {
        for (uint32_t row = 0U; row < localCount; row += groupCount) {
            const int32_t visible = VisibleRegions(requestBegin, qStart + (localStart + row) / groupCount);
            for (uint32_t group = 0U; group < groupCount; ++group) {
                visibleUb_.SetValue(row + group, visible);
            }
        }
    }

    __aicore__ inline void FinishWeights(uint32_t localQCount)
    {
        WaitFlag<HardEvent::MTE2_V>(mte2ToVector_);
        ReduceHeadBlock::ConvertWeights(
            tiling_.weightDtype, Heads(), localQCount, tiling_.headScale,
            WeightFp32RowStride(), WeightNativeRowStride(),
            weightUb_, weightInputBf16Ub_, weightInputFp16Ub_);
        if (tiling_.weightDtype != 0U || tiling_.headScale != 1.0F) {
            SetFlag<HardEvent::V_S>(vectorToScalar_);
            WaitFlag<HardEvent::V_S>(vectorToScalar_);
        }
    }

    __aicore__ inline void DrainWeightReads()
    {
        SetFlag<HardEvent::V_MTE2>(vectorToMte2_);
        WaitFlag<HardEvent::V_MTE2>(vectorToMte2_);
    }

    __aicore__ inline void GetLocalQueryRange(uint32_t qCount,
                                               uint32_t &localQStart,
                                               uint32_t &localQCount,
        uint32_t groupCount = 1U, uint32_t queryOrdinal = 0U) const
    {
        GetLocalQueryRangeForSubBlock(qCount, GetSubBlockIdx(), localQStart, localQCount,
                           groupCount, queryOrdinal);
    }

    __aicore__ inline uint32_t AcquireOutputStore()
    {
        const uint32_t slot = outputStoreCount_ % PAGED_PIPE_SLOTS;
        if (outputStoreCount_ >= PAGED_PIPE_SLOTS) {
            WaitFlag<HardEvent::MTE3_V>(outputStoreDone_[slot]);
        }
        return slot;
    }

    __aicore__ inline void CommitOutputStore(uint32_t slot)
    {
        SetFlag<HardEvent::MTE3_V>(outputStoreDone_[slot]);
        ++outputStoreCount_;
    }

    __aicore__ inline void DrainOutputStores()
    {
        const uint32_t pending = PagedMin(outputStoreCount_, PAGED_PIPE_SLOTS);
        for (uint32_t slot = 0U; slot < pending; ++slot) {
            WaitFlag<HardEvent::MTE3_V>(outputStoreDone_[slot]);
        }
    }

    __aicore__ inline void StoreRows(uint32_t group, uint32_t firstQ,
                                      uint32_t kStart, uint32_t kCount,
                                      uint32_t rowCount, uint32_t rowStride,
                                      LocalTensor<float> source)
    {
        ReduceHeadBlock::StoreRows(
            tiling_, vectorToMte3_, outputGm_, group, firstQ, kStart, kCount, rowCount, rowStride, source);
    }

    __aicore__ inline void ReduceVariableTile(
        LocalTensor<float> accSlot, LocalTensor<float> mmSlot,
        uint32_t rows, uint32_t cols, uint32_t firstColumn, uint32_t weightOffset = 0U)
    {
        const int32_t tileBegin = static_cast<int32_t>(firstColumn);
        // Local score rows follow request token order, including group-fused rows.
        if (tileBegin >= visibleUb_.GetValue(rows - 1U)) {
            Duplicate(accSlot.ReinterpretCast<uint32_t>(),
                      IndexerRegionScoreVector::H4_NEG_INF_BITS, rows * PAGED_NR);
            return;
        }
        if (static_cast<int64_t>(firstColumn) + cols > visibleUb_.GetValue(0U)) {
            SetFlag<HardEvent::S_V>(scalarToVector_);
            WaitFlag<HardEvent::S_V>(scalarToVector_);
            IndexerRegionScoreVector::WeightedReduceTileVF<true>(
                accSlot, mmSlot, weightUb_[weightOffset], visibleUb_, rows, Heads(),
                WeightFp32RowStride(), cols, tileBegin);
            SetFlag<HardEvent::V_S>(vectorToScalar_);
            WaitFlag<HardEvent::V_S>(vectorToScalar_);
            return;
        }
        IndexerRegionScoreVector::WeightedReduceTileVF<false>(
            accSlot, mmSlot, weightUb_[weightOffset], visibleUb_, rows, Heads(),
            WeightFp32RowStride(), cols, tileBegin);
    }

    template <bool GROUP_FUSED>
    __aicore__ __attribute__((always_inline)) inline void StoreTileRows(
        uint32_t group, uint32_t qStart, uint32_t groupCount,
        uint32_t firstRow, uint32_t rows, uint32_t kStart, uint32_t kCount,
        LocalTensor<float> source)
    {
        if constexpr (GROUP_FUSED) {
            StoreGroupFusedRows(qStart, group, groupCount, firstRow, rows,
                kStart, kCount, PAGED_NR, source);
        } else {
            StoreRows(group, qStart + firstRow, kStart, kCount, rows, PAGED_NR, source);
        }
    }

    template <bool GROUP_FUSED = false>
    __aicore__ inline void StoreVariableTile(
        uint32_t group, uint32_t qStart, uint32_t firstRow, uint32_t rows,
        uint32_t kStart, uint32_t kCount, LocalTensor<float> mmSlot,
        uint32_t groupCount = 1U, uint32_t weightOffset = 0U)
    {
        const uint32_t storeSlot = AcquireOutputStore();
        LocalTensor<float> accSlot = acc_[storeSlot * PAGED_OUTPUT_SLOT_ELEMENTS];
        ReduceVariableTile(accSlot, mmSlot, rows, kCount, kStart, weightOffset);
        StoreTileRows<GROUP_FUSED>(group, qStart, groupCount, firstRow, rows, kStart, kCount, accSlot);
        CommitOutputStore(storeSlot);
    }

    __aicore__ inline void ReduceFullRows(
        const LocalTensor<float> &accSlot,
        const LocalTensor<float> &mmSlot, uint32_t weightOffset = 0U)
    {
        // 单次 VF 对 16 行 H4 权重归约两个 64 列片段，搬运和事件由外层处理。
        IndexerRegionScoreVector::WeightedReduceH4RowsVF<
            2U, PAGED_H4_WEIGHT_ROW_STRIDE>(
            accSlot, mmSlot, weightUb_, weightOffset, PAGED_NR, PAGED_NR);
    }

    __aicore__ inline void StoreGroupFusedRows(
        uint32_t qStart, uint32_t groupStart, uint32_t groupCount,
        uint32_t localScoreStart,
        uint32_t localScoreCount, uint32_t kStart, uint32_t kCount,
        uint32_t rowStride, LocalTensor<float> source)
    {
        const uint32_t localTokenStart = localScoreStart / groupCount;
        const uint32_t localTokenCount = localScoreCount / groupCount;
        if (localTokenCount == 1U && groupCount > 1U) {
            ReduceHeadBlock::template StoreRows<true>(
                tiling_, vectorToMte3_, outputGm_, groupStart,
                qStart + localTokenStart, kStart, kCount, groupCount, rowStride, source);
            return;
        }
        for (uint32_t groupOffset = 0U;
             groupOffset < groupCount; ++groupOffset) {
            StoreRows(
                groupStart + groupOffset,
                qStart + localTokenStart, kStart, kCount,
                localTokenCount, groupCount * rowStride,
                source[groupOffset * rowStride]);
        }
    }

    __aicore__ inline void ReduceCausalFullTile(
        LocalTensor<float> accSlot, LocalTensor<float> mmSlot,
        int32_t tileBegin, bool fullyVisible, bool fullyMasked, uint32_t weightOffset = 0U)
    {
        if (fullyVisible) {
            ReduceFullRows(accSlot, mmSlot, weightOffset);
            return;
        }
        if (fullyMasked) {
            return;
        }
        SetFlag<HardEvent::S_V>(scalarToVector_);
        WaitFlag<HardEvent::S_V>(scalarToVector_);
        IndexerRegionScoreVector::WeightedReduceH4MaskedRowsVF<
            2U, PAGED_H4_WEIGHT_ROW_STRIDE>(
            accSlot, mmSlot, weightUb_, weightOffset, PAGED_NR, PAGED_NR,
            visibleUb_, tileBegin);
        // Scalar may replace visible lengths for the next Q macro only after the VF reads them.
        SetFlag<HardEvent::V_S>(vectorToScalar_);
        WaitFlag<HardEvent::V_S>(vectorToScalar_);
    }

    template <bool GROUP_FUSED = false>
    __aicore__ inline void StoreCausalFullTile(
        uint32_t group, uint32_t qStart, uint32_t firstRow, uint32_t rows,
        uint32_t kStart, uint32_t kCount, uint32_t resultSlot, LocalTensor<float> mmSlot,
        uint32_t groupCount = 1U, uint32_t weightOffset = 0U)
    {
        int32_t minVisible = visibleUb_.GetValue(0U);
        int32_t maxVisible = minVisible;
        for (uint32_t row = 1U; row < rows; ++row) {
            const int32_t visible = visibleUb_.GetValue(row);
            minVisible = visible < minVisible ? visible : minVisible;
            maxVisible = visible > maxVisible ? visible : maxVisible;
        }
        const int32_t tileBegin = static_cast<int32_t>(kStart);
        const int32_t tileEnd = static_cast<int32_t>(kStart + kCount);
        const bool fullyVisible = tileEnd <= minVisible;
        const bool fullyMasked = tileBegin >= maxVisible;
        const uint32_t storeSlot = AcquireOutputStore();
        LocalTensor<float> accSlot = acc_[storeSlot * PAGED_OUTPUT_SLOT_ELEMENTS];
        if (fullyMasked) {
            Duplicate(accSlot.ReinterpretCast<uint32_t>(),
                      IndexerRegionScoreVector::H4_NEG_INF_BITS, rows * PAGED_NR);
        }
        if constexpr (!GROUP_FUSED) {
            RegionScoreSyncPolicy::AivWaitCubeDone(resultSlot);
        }
        ReduceCausalFullTile(accSlot, mmSlot, tileBegin, fullyVisible, fullyMasked, weightOffset);
        StoreTileRows<GROUP_FUSED>(group, qStart, groupCount, firstRow, rows, kStart, kCount, accSlot);
        CommitOutputStore(storeSlot);
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void PostprocessCausalTile(
        uint32_t group, uint32_t qStart, uint32_t qCount, uint32_t kStart,
        uint32_t kCount, uint32_t resultSlot, uint32_t groupCount, uint32_t weightOffset)
    {
        uint32_t firstRow = 0U, rows = 0U;
        GetLocalQueryRange(qCount * groupCount, firstRow, rows, groupCount, qStart);
        if constexpr (GROUP_FUSED) {
            RegionScoreSyncPolicy::AivWaitCubeDone(resultSlot);
        }
        if (rows == 0U) {
            if constexpr (!GROUP_FUSED) {
                RegionScoreSyncPolicy::AivWaitCubeDone(resultSlot);
            }
            return;
        }
        LocalTensor<float> mmSlot = MmOut(resultSlot * PAGED_RESULT_SLOT_ELEMENTS +
            (firstRow * Heads() % 16U) * PAGED_NR);
        // Complete H4 tiles share the visibility check and batched VF reduction.
        if (Heads() == PAGED_H && kCount == PAGED_NR && rows == PAGED_QUERIES_PER_AIV_MAX &&
            (GROUP_FUSED || qCount == PAGED_MQ_MAX)) {
            StoreCausalFullTile<GROUP_FUSED>(group, qStart, firstRow, rows,
                kStart, kCount, resultSlot, mmSlot, groupCount, weightOffset);
            return;
        }
        if constexpr (!GROUP_FUSED) {
            RegionScoreSyncPolicy::AivWaitCubeDone(resultSlot);
        }
        StoreVariableTile<GROUP_FUSED>(group, qStart, firstRow, rows,
            kStart, kCount, mmSlot, groupCount, weightOffset);
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ConsumeVectorResult(
        uint32_t group, uint32_t groupCount, uint32_t qStart, uint32_t qCount,
        uint32_t kStart, uint32_t kCount, uint32_t &streamLoop, uint32_t weightOffset)
    {
        const uint32_t slot = streamLoop % PAGED_PIPE_SLOTS;
        PostprocessCausalTile<GROUP_FUSED>(group, qStart, qCount, kStart, kCount, slot,
            groupCount, weightOffset);
        PipeBarrier<PIPE_V>();
        RegionScoreSyncPolicy::AivArriveVecReady(slot);
        ++streamLoop;
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ProcessVectorQueryMacro(
        uint32_t requestQBegin, uint32_t group, uint32_t groupCount,
        uint32_t qStart, uint32_t qMacroCount, uint32_t qMicroTile,
        uint32_t kStart, uint32_t kMacroCount, uint32_t &streamLoop, bool macroWeights)
    {
        for (uint32_t qMicro = 0U; qMicro < qMacroCount; qMicro += qMicroTile) {
            const uint32_t qCount = PagedMin(qMicroTile, qMacroCount - qMicro);
            uint32_t localStart = 0U;
            uint32_t localCount = 0U;
            const uint32_t firstQ = qStart + qMicro;
            GetLocalQueryRange(qCount * groupCount, localStart, localCount, groupCount, firstQ);
            const bool loadWeights = localCount != 0U && !macroWeights;
            if (loadWeights) {
                LoadWeightRows<GROUP_FUSED>(firstQ, group, groupCount, localStart, localCount);
                LoadVisibleRows(requestQBegin, firstQ, groupCount, localStart, localCount);
                FinishWeights(localCount);
            }
            for (uint32_t kMicro = 0U; kMicro < kMacroCount; kMicro += PAGED_NR) {
                const uint32_t kCount = PagedMin(PAGED_NR, kMacroCount - kMicro);
                ConsumeVectorResult<GROUP_FUSED>(
                    group, groupCount, firstQ, qCount, kStart + kMicro, kCount, streamLoop,
                    macroWeights ? group * WeightFp32RowStride() : 0U);
            }
            // The single weight buffer is reusable only after its last VF read.
            if (loadWeights) {
                DrainWeightReads();
            }
        }
    }

    template <bool GROUP_FUSED>
    __aicore__ inline void ConsumeVectorKeyMacro(
        const RequestTiles &tiles, const KeyMacro &macro, uint32_t &streamLoop)
    {
        const auto [request, requestQBegin, qBegin, qEnd, requestKBegin, requestKEnd] = tiles.work;
        // Repack Q1 weights for this K macro, then release them before the next one.
        const bool macroWeights = GROUP_FUSED &&
            qEnd - qBegin == 1U && tiling_.groups > tiles.groupTile &&
            GetSubBlockIdx() == (qBegin & 1U) &&
            tiling_.groups <= PAGED_WEIGHT_FP32_ELEMENTS / WeightFp32RowStride() &&
            (tiling_.weightDtype == 0U || tiling_.groups <=
                PAGED_WEIGHT_INPUT_BYTES / (WeightNativeRowStride() * sizeof(half))) &&
            tiling_.weightStrideGroup >= Heads() &&
            tiling_.weightStrideToken == tiling_.groups * tiling_.weightStrideGroup;
        if (macroWeights) {
            LoadWeightRows<true>(qBegin, 0U, tiling_.groups, 0U, tiling_.groups);
            LoadVisibleRows(requestQBegin, qBegin, tiles.groupTile, 0U, tiles.groupTile);
            FinishWeights(tiling_.groups);
        }
        for (uint32_t group = 0U; group < tiling_.groups; group += tiles.groupTile) {
            const uint32_t groupCount = GROUP_FUSED ? PagedMin(tiles.groupTile, tiling_.groups - group) : 1U;
            for (uint32_t qStart = qBegin; qStart < qEnd; qStart += tiles.qMacroTile) {
                const uint32_t qCount = PagedMin(tiles.qMacroTile, qEnd - qStart);
                ProcessVectorQueryMacro<GROUP_FUSED>(requestQBegin, group, groupCount,
                    qStart, qCount, tiles.qMicroTile, macro.start, macro.count, streamLoop, macroWeights);
            }
        }
        if (macroWeights) {
            DrainWeightReads();
        }
    }

    PagedTilingData tiling_{};
    TPipe *pipe_ = nullptr;
    KeyAdapter *keyAdapter_ = nullptr;
    int64_t requestFirstPosition_ = 0;
    bool requestSingleRow_ = false;

    GlobalTensor<QkInputType> indexQGm_;
    GlobalTensor<float> weightsFp32Gm_;
    GlobalTensor<bfloat16_t> weightsBf16Gm_;
    GlobalTensor<half> weightsFp16Gm_;
    GlobalTensor<int32_t> actualKvLengthsGm_;
    GlobalTensor<float> outputGm_;

    TEventID qReady_[PAGED_PIPE_SLOTS];
    TEventID qFree_[PAGED_PIPE_SLOTS];
    TEventID mToMte1_[PAGED_PIPE_SLOTS];
    TEventID fixToM_[PAGED_PIPE_SLOTS];
    TEventID mte1ToM_;
    TEventID mToFix_;
    TEventID mte2ToVector_;
    TEventID vectorToScalar_;
    TEventID scalarToVector_;
    TEventID vectorToMte2_;
    TEventID vectorToMte3_;
    TEventID outputStoreDone_[PAGED_PIPE_SLOTS];

    TBuf<TPosition::A1> qL1Buf_;
    TBuf<TPosition::A2> qL0Buf_;
    TBuf<TPosition::B2> kL0Buf_;
    TBuf<TPosition::CO1> cL0Buf_;
    TBuf<TPosition::VECCALC> mmOutBuf_[PAGED_PIPE_SLOTS];
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> weightUbBuf_;
    TBuf<TPosition::VECCALC> weightInputUbBuf_;
    TBuf<TPosition::VECCALC> cuSeqLensUbBuf_;
    TBuf<TPosition::VECCALC> visibleUbBuf_;

    LocalTensor<QkInputType> qL1_[PAGED_PIPE_SLOTS];
    LocalTensor<QkInputType> qL0_;
    LocalTensor<QkInputType> kL0_;
    LocalTensor<float> cL0_;
    LocalTensor<float> mmOut_[PAGED_PIPE_SLOTS];
    LocalTensor<float> acc_;
    LocalTensor<float> weightUb_;
    LocalTensor<bfloat16_t> weightInputBf16Ub_;
    LocalTensor<half> weightInputFp16Ub_;
    LocalTensor<int32_t> visibleUb_;
#if IRS_SCORE_PIPELINE_WEIGHTED
    GM_ADDR scheduleCu_ = nullptr;
    ScorePartition scorePartition_{};
    uint32_t balanceQBand_ = 0U;
#endif
    uint32_t outputStoreCount_ = 0U;
};

#undef IRS_SCORE_LOOP_ATTR

// Single and bounded batches share resource lifetime and execution order.
// Every participant completes selection before the bounded score pool is reused.
template <typename CacheStrategy, typename SelectionStrategy>
class RegionScoreRunner final {
public:
    __aicore__ inline void Run(const ScoreArguments &args, const PagedTilingData &tiling
#if IRS_SCORE_PIPELINE_WEIGHTED
        , const ScorePartition *prepared = nullptr
#endif
        )
    {
        GM_ADDR workspace = args.workspace;
        auto *pipe = args.pipe;
#if IRS_SCORE_PIPELINE_WEIGHTED
        GM_ADDR scorePlan = workspace;
        workspace += DeviceScorePlanBytes(tiling.numRequests, tiling.usedCubeCores, tiling.totalTokens, tiling.batchTokens);
#endif
        GM_ADDR scores = args.output;
        PagedTilingData batch = tiling;
        uint32_t begin = 0U;
        do {
            BeginBatch(batch, begin, workspace, scores);
            typename CacheStrategy::Adapter keyAdapter;
            KeyResidentCompute<typename CacheStrategy::Adapter> compute;
            compute.Init(args.query, args.weights, args.actualKvLengths, scores, &batch, pipe, &keyAdapter);
            CacheStrategy::InitAdapter(keyAdapter, args.keySummary, args.blockTable, args.cuSeqLens, &batch, pipe);
#if IRS_SCORE_PIPELINE_WEIGHTED
            compute.ConfigureDeviceSchedule(args.cuSeqLens, args.actualKvLengths, scorePlan, prepared);
#endif
            compute.Process();
            compute.Release();
            keyAdapter.Release();
            SelectionStrategy::Run(scores, args.actualKvLengths, args.cuSeqLens, args.selectedRegionIds, args.gbsaIdx, batch, pipe);
        } while (AdvanceBatch<true>(batch, begin, pipe));
    }
};

} // 命名空间 IRS_SCORE_PIPELINE_NAMESPACE
