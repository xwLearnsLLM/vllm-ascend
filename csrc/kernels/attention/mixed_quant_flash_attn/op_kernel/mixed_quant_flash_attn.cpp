/* Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under CANN Open Software License Agreement v2.0. */
#include "kernel_operator.h"
#include "arch35/mixed_quant_flash_attn_template_tiling_key.h"
#include "arch35/flash_attention_score_antiquant_kernel.h"

namespace mixed_quant_flash_attn {
namespace {
constexpr int32_t kCausalMaskSize = 2048;

struct QueryTile {
    int32_t batch, head, token, requestOffset, queryLength, kvLength, rows;
};

// Vec1 and Vec2 consume this task one and two stages after MM1.
struct KvTask {
    RunInfo<true> info;
    int32_t partialRow;
    int32_t causalOffset;
};

template <bool HasMask, int32_t QueryRows, int32_t KvRows, int32_t HeadDim, KvLayout KvLayoutType>
struct FiaBlocks {
    // The FP4 KV type selects g32. PER_CHANNEL gives both scales the Q_T storage type.
#define MIXED_QUANT_FLASH_ATTN_FIA_ARGS                                                                       \
    bfloat16_t, fp4x2_e2m1_t, float, bfloat16_t, ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_TND, \
        static_cast<S1TemplateType>(QueryRows), static_cast<S2TemplateType>(KvRows),                          \
        static_cast<DTemplateType>(HeadDim), static_cast<DTemplateType>(HeadDim), PseTypeEnum::PSE_NONE_TYPE, \
        AntiquantTypeEnum::PER_CHANNEL, HasMask, false, false, true, true, false, false
    using Cube = typename std::conditional<g_coreType == AscendC::AIC,
                                           BaseApi::FABlockCubeAntiquant<MIXED_QUANT_FLASH_ATTN_FIA_ARGS>,
                                           BaseApi::FABlockCubeAntiquantDummy<MIXED_QUANT_FLASH_ATTN_FIA_ARGS>>::type;
    using Vec =
        typename std::conditional<g_coreType == AscendC::AIC,
                                  BaseApi::FABlockVecAntiquantDummy<MIXED_QUANT_FLASH_ATTN_FIA_ARGS>,
                                  BaseApi::FABlockVecAntiquant<KvLayoutType, MIXED_QUANT_FLASH_ATTN_FIA_ARGS>>::type;
#undef MIXED_QUANT_FLASH_ATTN_FIA_ARGS
    using Kernel = BaseApi::FlashAttentionScoreAntiquantKernel<Cube, Vec>;
};

template <bool HasMask, int32_t QueryRows, int32_t KvRows, int32_t HeadDim, KvLayout KvLayoutType, bool IsFd>
class MixedQuantFlashAttnKernel : public FiaBlocks<HasMask, QueryRows, KvRows, HeadDim, KvLayoutType>::Kernel {
    using Base = typename FiaBlocks<HasMask, QueryRows, KvRows, HeadDim, KvLayoutType>::Kernel;
    using KV_T = fp4x2_e2m1_t;
    using T = float;
    using Base::bmm1ResBuf;
    using Base::bmm2ResBuf;
    using Base::constInfo;
    using Base::cubeBlock;
    using Base::keyGm;
    using Base::kvAntiquantRes;
    using Base::mm2AL1Buffers;
    using Base::vecBlock;

public:
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR kScale, GM_ADDR vScale, GM_ADDR table,
                                GM_ADDR cuQ, GM_ADDR usedKv, GM_ADDR usedQ, GM_ADDR mask, GM_ADDR schedule, GM_ADDR out,
                                GM_ADDR lse, GM_ADDR workspace, const MixedQuantFlashAttnTiling& tiling, TPipe& pipe)
    {
        cfg = tiling;
        plan.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(schedule));
        queryBoundaries.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuQ));
        usedKvLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedKv));
        usedQLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedQ));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
        softmaxLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        vecBlock.SetPartialWorkspace(workspace);

        this->pipe = &pipe;
        constInfo = {};
        constInfo.subBlockIdx = GetSubBlockIdx();
        constInfo.aivIdx = GetBlockIdx();
        this->aicIdx = GetBlockIdx();
        if ASCEND_IS_AIV {
            this->aicIdx /= GetSubBlockNum();
        }
        constInfo.layoutType = static_cast<uint8_t>(LayOutTypeEnum::LAYOUT_TND);
        constInfo.s1Size = cfg.tokens;
        constInfo.s1BaseSize = QueryRows;
        constInfo.s2BaseSize = KvRows;
        constInfo.n2Size = cfg.kvHeads;
        constInfo.n2G = cfg.queryHeads;
        constInfo.gSize = cfg.queryHeads / cfg.kvHeads;
        constInfo.dSize = HeadDim;
        constInfo.dSizeV = HeadDim;
        constInfo.mm1Ka = cfg.queryHeads * HeadDim;
        constInfo.attentionOutStride = (cfg.queryHeads - 1) * HeadDim * sizeof(bfloat16_t);
        constInfo.blockSize = cfg.pageTokens;
        constInfo.blockTableDim2 = cfg.pageSlots;
        constInfo.keyBnStride = cfg.k.page * 2;
        constInfo.keyN2Stride = cfg.k.head * 2;
        constInfo.valueBnStride = cfg.v.page * 2;
        constInfo.valueN2Stride = cfg.v.head * 2;
        constInfo.kScaleBnStride = cfg.kScale.page;
        constInfo.kScaleN2Stride = cfg.kScale.head;
        constInfo.vScaleBnStride = cfg.vScale.page;
        constInfo.vScaleN2Stride = cfg.vScale.head;
        constInfo.scaleValue = cfg.softmaxScale;
        constInfo.isSoftmaxLseEnable = cfg.returnLse;
        constInfo.keepProb = 1.0f;

        this->attenMaskInfo = {kCausalMaskSize};
        keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ fp4x2_e2m1_t*>(k));
        cubeBlock.InitCubeBlock(q, &pipe, &this->l1BufferManager);
        vecBlock.InitVecBlock(v, out, lse, mask, table, &pipe, this->attenMaskInfo);
        vecBlock.InitQuant(kScale, vScale);
    }

    // FlashInfer metadata supplies the outer (request, head, Q tile) iterator.
    // FIA's inner KV loop and its two drain iterations use the same task ring.
    __aicore__ inline void Process()
    {
        const int32_t sections = plan.GetValue(Sections);
        const int32_t aiv = plan.GetValue(VectorCores);
        const int32_t needInit = plan.GetValue(NeedInitOutput);
        const int32_t isS1G = plan.GetValue(IsS1G);
        constInfo.isGqa = isS1G == 1;
        const int64_t faWords = static_cast<int64_t>(sections) * cfg.cubeCores * kRecordWords;
        const int64_t fdWords = 2 * faWords;
        if (sections <= 0 || plan.GetValue(CubeCores) != cfg.cubeCores || aiv != 2 * cfg.cubeCores || needInit < 0 ||
            needInit > 1 || isS1G < 0 || isS1G > 1 || kRecordWords + faWords + fdWords > cfg.metadataWords) {
            return;
        }
        if (cfg.batch <= kCachedBatch) {
            // The AIC and AIV must agree on the UB offsets of the shared MM results.
            this->pipe->InitBuffer(lengthCache, 3 * kLengthStride * sizeof(int32_t));
            if ASCEND_IS_AIV {
                CacheLengths();
            }
        }
        if constexpr (QueryRows == kDecodeQueryTile) {
            uniformDecode = needInit == 0;
        }
        if (!ValidateLengths(needInit != 0)) {
            return;
        }
        this->InitBuffer();
        if ASCEND_IS_AIV {
            if (needInit != 0) {
                this->pipe->InitBuffer(emptyRows, HeadDim * sizeof(bfloat16_t) + QueryRows * sizeof(float));
                Duplicate(emptyRows.Get<uint16_t>(), static_cast<uint16_t>(0), HeadDim);
                Duplicate(emptyRows.Get<float>()[HeadDim / 2], __builtin_inff(), QueryRows);
                PipeBarrier<PIPE_ALL>();
            }
        }
        vecBlock.setConstAntiTaskParam(constInfo, cfg.scaleIsE8M0 != 0);
        AscendC::ICachePreLoad(4);
        if (needInit != 0) {
            ClearInactiveRows();
        }
        // Every AIV must use the same flag, including those with empty FD records.
        const bool hasFd = IsFd && plan.GetValue(HasFd) != 0;
        const int64_t fdBase = kRecordWords + faWords;
        for (int32_t section = 0; section < sections; ++section) {
            const int64_t faRecord = (1 + static_cast<int64_t>(section) * cfg.cubeCores + this->aicIdx) * kRecordWords;
            RunSection(faRecord);
            DrainStages();
            if constexpr (IsFd) {
                if (hasFd) {
                    if ASCEND_IS_AIV {
                        PipeBarrier<PIPE_ALL>();
                        SyncAll();
                        const int64_t fdRecord =
                            fdBase + (static_cast<int64_t>(section) * aiv + constInfo.aivIdx) * kRecordWords;
                        ReduceSection(fdRecord);
                        PipeBarrier<PIPE_ALL>();
                        // Only a later section can overwrite another AIV's partials.
                        if (section + 1 < sections) {
                            SyncAll();
                        }
                    }
                }
            }
        }
        this->UninitBuffer();
    }

private:
    static constexpr int32_t kCachedBatch = 32;
    static constexpr int32_t kLengthStride = kCachedBatch + 8;  // includes cuQ's final boundary and 32-byte padding

    __aicore__ inline void CacheLengths()
    {
        cachedLengths = lengthCache.Get<int32_t>();
        const uint32_t bytes = cfg.batch * sizeof(int32_t);
        const DataCopyPadExtParams<int32_t> noPad{false, 0, 0, 0};
        DataCopyPad(cachedLengths, queryBoundaries,
                    DataCopyExtParams{1, bytes + static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0}, noPad);
        const DataCopyExtParams lengths{1, bytes, 0, 0, 0};
        DataCopyPad(cachedLengths[kLengthStride], usedKvLengths, lengths, noPad);
        if (cfg.hasUsedQuery) {
            DataCopyPad(cachedLengths[2 * kLengthStride], usedQLengths, lengths, noPad);
        }
        const auto event = static_cast<event_t>(this->pipe->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(event);
        WaitFlag<HardEvent::MTE2_S>(event);
    }

    __aicore__ inline int32_t ReadLength(GlobalTensor<int32_t>& source, int32_t offset, int32_t index)
    {
        if ASCEND_IS_AIV {
            if (cfg.batch <= kCachedBatch) {
                return cachedLengths.GetValue(offset + index);
            }
        }
        return source.GetValue(index);
    }

    __aicore__ inline int32_t QueryLength(int32_t batch, int32_t span)
    {
        return cfg.hasUsedQuery ? ReadLength(usedQLengths, 2 * kLengthStride, batch) : span;
    }

    __aicore__ inline bool ValidateLengths(bool needInit)
    {
        if (ReadLength(queryBoundaries, 0, 0) != 0) {
            return false;
        }
        if (uniformDecode) {
            // A one-token decode that needs no initialization has one active row per request.
            if (cfg.tokens != cfg.batch) {
                return false;
            }
            const int32_t capacity = cfg.pageTokens * cfg.pageSlots;
            const int32_t limit = cfg.maxKvLength == -1 ? capacity : Min(capacity, cfg.maxKvLength);
            for (int32_t b = 0; b < cfg.batch; ++b) {
                const int32_t kvLen = ReadLength(usedKvLengths, kLengthStride, b);
                if (ReadLength(queryBoundaries, 0, b + 1) != b + 1 || kvLen <= 0 || kvLen > limit ||
                    (cfg.hasUsedQuery && ReadLength(usedQLengths, 2 * kLengthStride, b) != 1)) {
                    return false;
                }
            }
            return true;
        }
        int32_t start = 0;
        bool hasInactive = false;
        for (int32_t b = 0; b < cfg.batch; ++b) {
            const int32_t end = ReadLength(queryBoundaries, 0, b + 1);
            if (end < start || end > cfg.tokens) {
                return false;
            }
            const int32_t span = end - start;
            const int32_t qLen = QueryLength(b, span);
            const int32_t kvLen = ReadLength(usedKvLengths, kLengthStride, b);
            if (qLen < 0 || qLen > span || kvLen < 0 || kvLen > cfg.pageTokens * cfg.pageSlots ||
                (cfg.maxQueryLength != -1 && qLen > cfg.maxQueryLength) ||
                (cfg.maxKvLength != -1 && kvLen > cfg.maxKvLength) ||
                (constInfo.isGqa && qLen > INT32_MAX / constInfo.gSize)) {
                return false;
            }
            hasInactive |= qLen == 0 || qLen < span || kvLen == 0 || (HasMask && qLen > kvLen);
            start = end;
        }
        return start == cfg.tokens && (!hasInactive || needInit);
    }

    __aicore__ inline void DrainStages()
    {
        RunStages(false, true, 0, -1, 0);
        RunStages(false, false, 0, -1, 0);
        taskId = 0;
    }

    __aicore__ inline int32_t InactivePrefix(int32_t qLen, int32_t kvLen) const
    {
        return kvLen == 0 ? qLen : (HasMask ? Max(0, qLen - kvLen) : 0);
    }

    __aicore__ inline void ClearInactiveRows()
    {
        if ASCEND_IS_AIV {
            for (int32_t bn = this->aicIdx; bn < cfg.batch * cfg.queryHeads; bn += cfg.cubeCores) {
                const int32_t b = bn / cfg.queryHeads;
                const int32_t start = ReadLength(queryBoundaries, 0, b);
                const int32_t span = ReadLength(queryBoundaries, 0, b + 1) - start;
                const int32_t qLen = QueryLength(b, span);
                const int32_t first = InactivePrefix(qLen, ReadLength(usedKvLengths, kLengthStride, b));
                if (first > 0 || qLen < span) {
                    const QueryTile tile{b, bn % cfg.queryHeads, start, 0, qLen, 0, span};
                    ClearRows(tile, 0, first);
                    ClearRows(tile, qLen, span);
                }
            }
        }
    }

    __aicore__ inline void RunSection(int64_t record)
    {
        const int32_t heads = constInfo.isGqa ? cfg.kvHeads : cfg.queryHeads;
        const int32_t group = constInfo.isGqa ? constInfo.gSize : 1;
        const int32_t bnBegin = plan.GetValue(record + BnBegin);
        const int32_t mBegin = plan.GetValue(record + MBegin);
        const int32_t sBegin = plan.GetValue(record + S2Begin);
        const int32_t bnEnd = plan.GetValue(record + BnEnd);
        const int32_t mEnd = plan.GetValue(record + MEnd);
        const int32_t sEnd = plan.GetValue(record + S2End);
        if (bnBegin == bnEnd && mBegin == mEnd && sBegin == sEnd) {
            return;
        }
        const int32_t firstPartial = plan.GetValue(record + FirstPartial);
        if (bnBegin < 0 || bnBegin > bnEnd || bnEnd > cfg.batch * heads || mBegin < 0 || mEnd < 0 ||
            mEnd > INT32_MAX / QueryRows || sBegin < 0 || sEnd < 0 || sBegin > INT32_MAX / KvRows ||
            sEnd > INT32_MAX / KvRows || firstPartial < 0 || firstPartial >= 2 * cfg.cubeCores) {
            return;
        }
        for (int32_t bn = bnBegin; bn <= bnEnd && bn < cfg.batch * heads; ++bn) {
            const int32_t b = bn / heads;
            const int32_t start = uniformDecode ? b : ReadLength(queryBoundaries, 0, b);
            const int32_t qLen = uniformDecode ? 1 : QueryLength(b, ReadLength(queryBoundaries, 0, b + 1) - start);
            const int32_t kvLen = ReadLength(usedKvLengths, kLengthStride, b);
            const int32_t firstM = bn == bnBegin ? mBegin : 0;
            const int32_t queryRows = qLen * group;
            int32_t lastM = (static_cast<int64_t>(queryRows) + QueryRows - 1) / QueryRows;
            if (bn == bnEnd) {
                lastM = Min(lastM, mEnd + (sEnd != 0));
            }
            for (int32_t m = firstM; m < lastM; ++m) {
                const int32_t local = m * QueryRows;
                const bool first = bn == bnBegin && m == mBegin;
                const bool last = bn == bnEnd && m == mEnd && sEnd != 0;
                const int32_t begin = first ? sBegin : 0;
                const int32_t slot = (begin != 0 || last) ? firstPartial + (!first && sBegin != 0) : -1;
                if (slot >= 2 * cfg.cubeCores) {
                    return;
                }
                const QueryTile tile{
                    b, bn % heads * group, start, local, qLen, kvLen, Min(queryRows - local, QueryRows)};
                RunQueryTile(tile, begin, last ? sEnd : 0, slot);
            }
        }
    }

    __aicore__ inline void ClearRows(const QueryTile& tile, int32_t begin, int32_t end)
    {
        if ASCEND_IS_AIV {
            // Both outputs use immutable UB data so their GM copies can run asynchronously.
            for (int32_t row = begin + constInfo.subBlockIdx; row < end; row += GetSubBlockNum()) {
                const int64_t token = static_cast<int64_t>(tile.token) + row;
                DataCopy(output[(token * cfg.queryHeads + tile.head) * HeadDim], emptyRows.Get<bfloat16_t>(), HeadDim);
            }
            if (cfg.returnLse && constInfo.subBlockIdx == 0 && begin < end) {
                const int64_t offset = static_cast<int64_t>(tile.head) * cfg.tokens + tile.token + begin;
                for (int32_t row = begin; row < end;) {
                    const int32_t rows = Min(end - row, QueryRows);
                    DataCopyPad(softmaxLse[offset + row - begin], emptyRows.Get<float>()[HeadDim / 2],
                                DataCopyExtParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                    row += rows;
                }
            }
        }
    }

    __aicore__ inline void RunQueryTile(const QueryTile& tile, int32_t kvBegin, int32_t kvEnd, int32_t slot)
    {
        const int32_t group = constInfo.isGqa ? constInfo.gSize : 1;
        const int32_t remaining = tile.queryLength * group - tile.requestOffset;
        if (remaining <= 0 || tile.kvLength == 0) {
            return;
        }
        const int32_t firstValid = Max(0, InactivePrefix(tile.queryLength, tile.kvLength) * group - tile.requestOffset);
        const int32_t lastValid = tile.rows;
        if (lastValid <= firstValid) {
            return;
        }
        const int32_t rows = lastValid - firstValid;
        const int32_t firstHalf = (rows + 1) / 2;
        const int32_t subOffset = constInfo.subBlockIdx * firstHalf;
        const int32_t firstRow = tile.requestOffset + firstValid;
        queryStart = tile.token;
        const int64_t token = static_cast<int64_t>(queryStart) + firstRow / group;
        const int32_t lastQuery = (tile.requestOffset + lastValid - 1) / group;
        int32_t lastKv = HasMask ? tile.kvLength - (tile.queryLength - 1 - lastQuery) : tile.kvLength;
        if (kvEnd > 0 && static_cast<int64_t>(kvEnd) * KvRows < lastKv) {
            lastKv = kvEnd * KvRows;
        }
        const int32_t startKv = kvBegin * KvRows;
        if (lastKv <= startKv) {
            return;
        }

        runParam.tensorQOffset = (token * cfg.queryHeads + tile.head + firstRow % group) * HeadDim;
        runParam.attentionOutOffset = ((token + subOffset) * cfg.queryHeads + tile.head) * HeadDim;
        runParam.boIdx = tile.batch;
        runParam.n2oIdx = tile.head / static_cast<int32_t>(constInfo.gSize);
        runParam.gS1Idx = firstRow;
        runParam.actualS1Size = constInfo.isGqa ? tile.queryLength : remaining - firstValid;
        runParam.actualS2Size = tile.kvLength;
        runParam.s1RealSize = rows;
        runParam.s1RealSizeAlign32 = QueryRows;
        runParam.firstHalfS1RealSize = firstHalf;
        runParam.halfS1RealSize = constInfo.subBlockIdx ? rows - firstHalf : firstHalf;
        runParam.s2LineStartIdx = startKv;
        runParam.s2LineEndIdx = lastKv;
        const int32_t partialRow = slot < 0 ? -1 : slot * kQueryTile + firstValid + subOffset;
        lseOffset = static_cast<int64_t>(tile.head) * cfg.tokens + token + subOffset;
        vecOffset = subOffset;
        s2LoopLimit = (static_cast<int64_t>(lastKv) - 1 - startKv) / KvRows;
        const int32_t causalOffset = tile.kvLength - tile.queryLength;
        for (int64_t s2LoopCount = 0; s2LoopCount <= s2LoopLimit; ++s2LoopCount) {
            RunStages(true, true, s2LoopCount, partialRow, causalOffset);
        }
        ++multiCoreInnerIdx;
    }

    __aicore__ inline void SetRunInfo(RunInfo<true>& info, int64_t s2LoopCount)
    {
        // Paged KV starts at logical token zero. Other FIA padding fields are unused.
        info.kvLeftPaddingSize = 0;
        info.boIdx = runParam.boIdx;
        info.n2oIdx = runParam.n2oIdx;
        info.actualS1Size = runParam.actualS1Size;
        info.actualS2Size = runParam.actualS2Size;
        info.attentionOutOffset = runParam.attentionOutOffset;
        info.gS1Idx = runParam.gS1Idx;
        info.s1SizeAcc = queryStart;
        info.s2StartIdx = runParam.s2LineStartIdx;
        info.s2EndIdx = runParam.s2LineEndIdx;
        info.s2LoopCount = s2LoopCount;
        info.s2LoopLimit = s2LoopLimit;
        info.taskId = taskId;
        info.taskIdMod2 = taskId & 1;
        info.taskIdMod3 = taskId % 3;
        info.multiCoreInnerIdx = multiCoreInnerIdx;
        info.multiCoreIdxMod2 = multiCoreInnerIdx & 1;
        info.multiCoreIdxMod3 = multiCoreInnerIdx % 3;
        info.vecCoreOffset = vecOffset;
        info.softmaxLseOffset = lseOffset;
        this->ComputeBmm1Tail(info, runParam);
    }

    // The FIA tile keeps its FA UB allocation. FD reuses one retired KV output
    // buffer after the whole section drains, so the two stages do not add UB pressure.
    static constexpr int32_t kPartialWords = mixed_quant_flash_attn::kPartialWords<HeadDim>;
    static constexpr int32_t kReduceRows = kFdReduceRows;
    static constexpr uint32_t kReductionWords = KvOutputBufferBytes(HeadDim, KvRows) / sizeof(float);
    static constexpr int64_t kMaxFdSplits = MaxFdSplits(HeadDim, KvRows);

    __aicore__ inline void ReduceSection(int64_t record)
    {
        const int32_t count = plan.GetValue(record + FdRows);
        if (count == 0) {
            return;
        }
        const int32_t heads = constInfo.isGqa ? cfg.kvHeads : cfg.queryHeads;
        const int32_t group = constInfo.isGqa ? constInfo.gSize : 1;
        const int32_t bn = plan.GetValue(record + FdBn);
        const int32_t m = plan.GetValue(record + FdM);
        const int32_t slot = plan.GetValue(record + FdPartial);
        const int32_t splits = plan.GetValue(record + FdSplits);
        const int32_t from = plan.GetValue(record + FdRow);
        // AICPU ValidFdSection() and host tiling reject invalid schedules up front;
        // keep these bounds checks as a last-line device guard against corrupted metadata.
        if (bn < 0 || bn >= cfg.batch * heads || m < 0 || m > INT32_MAX / QueryRows || splits < 2 ||
            splits > cfg.cubeCores || slot < 0 || slot > 2 * cfg.cubeCores - splits || from < 0 || from >= QueryRows ||
            count < 1 || count > QueryRows - from) {
            return;
        }
        const int32_t qTile = m * QueryRows;
        const int32_t head = bn % heads * group;
        const int32_t b = bn / heads;
        const int32_t start = uniformDecode ? b : ReadLength(queryBoundaries, 0, b);
        const int32_t qLen = uniformDecode ? 1 : QueryLength(b, ReadLength(queryBoundaries, 0, b + 1) - start);
        const int32_t kvLen = ReadLength(usedKvLengths, kLengthStride, b);
        const int32_t to = Min(from + count, qLen * group - qTile);
        const int32_t valid = Max(from, InactivePrefix(qLen, kvLen) * group - qTile);
        if (cfg.cubeCores > kMaxFdSplits) {
            return;
        }
        reductionScratch = vecBlock.AllocReductionScratch();
        for (int32_t row = valid; row < to; row += kReduceRows) {
            const int32_t rows = Min(to - row, kReduceRows);
            ReduceRows(slot, splits, row, rows, start, qTile + row, head);
        }
        vecBlock.FreeReductionScratch(reductionScratch);
    }

    // Same softmax weights and output accumulation VFs as the FIA FD epilogue.
    __aicore__ inline void ReduceRows(int32_t slot, int32_t splits, int32_t row, int32_t rows, int64_t start,
                                      int32_t queryRow, int32_t head)
    {
        const uint32_t statsWords = splits * rows * kLseAlign;
        const uint32_t rowsWords = rows * HeadDim;
        const uint32_t partOffset = 2 * statsWords + rows * kLseAlign + 2 * rowsWords;
        auto max = reductionScratch;
        auto sum = max[statsWords];
        auto lse = sum[statsWords];
        auto combined = lse[rows * kLseAlign];
        auto narrow = combined[rowsWords].template ReinterpretCast<bfloat16_t>();
        auto part = reductionScratch[partOffset];
        const int64_t base = static_cast<int64_t>(slot) * kPartialWords;
        const uint32_t bytes = rows * kLseAlign * sizeof(float);
        const DataCopyExtParams stats{static_cast<uint16_t>(splits), bytes,
                                      static_cast<uint32_t>(kPartialWords * sizeof(float) - bytes), 0, 0};
        const DataCopyPadExtParams<float> noPad{false, 0, 0, 0};
        DataCopyPad(max, partial[base + row * kLseAlign], stats, noPad);
        DataCopyPad(sum, partial[base + kStatsWords + row * kLseAlign], stats, noPad);
        PipeBarrier<PIPE_ALL>();
        LocalTensor<bfloat16_t> sink;
        ComputeScaleValue_VF(sink, max, sum, lse, rows, splits, cfg.returnLse, false);
        PipeBarrier<PIPE_ALL>();
        if (cfg.returnLse) {
            if (constInfo.isGqa) {
                BaseApi::CopyGroupedLse(softmaxLse, lse, cfg.tokens, start, queryRow, head, constInfo.gSize, rows);
            } else {
                DataCopyPad(softmaxLse[static_cast<int64_t>(head) * cfg.tokens + start + queryRow], lse,
                            DataCopyExtParams{static_cast<uint16_t>(rows), sizeof(float), 0, 0, 0});
            }
        }
        const int32_t splitsPerCopy = (kReductionWords - partOffset) / rowsWords;
        const uint32_t partBytes = rowsWords * sizeof(float);
        const uint32_t partStride = kPartialWords * sizeof(float) - partBytes;
        for (int32_t first = 0; first < splits;) {
            const int32_t count = Min(splitsPerCopy, splits - first);
            DataCopyPad(part, partial[base + first * kPartialWords + 2 * kStatsWords + row * HeadDim],
                        DataCopyExtParams{static_cast<uint16_t>(count), partBytes, partStride, 0, 0}, noPad);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < count; ++i) {
                auto splitOutput = part[i * rowsWords];
                ReduceFinalRes_const_VF<float, HeadDim>(combined, sum, splitOutput, rows, first + i);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            first += count;
        }
        Cast(narrow, combined, RoundMode::CAST_ROUND, rows * HeadDim);
        PipeBarrier<PIPE_ALL>();
        if (constInfo.isGqa) {
            BaseApi::CopyGroupedOutput<HeadDim>(output, narrow, cfg.queryHeads, start, queryRow, head, constInfo.gSize,
                                                rows);
        } else {
            const uint32_t stride = (cfg.queryHeads - 1) * HeadDim * sizeof(bfloat16_t);
            DataCopyPad(output[((start + queryRow) * cfg.queryHeads + head) * HeadDim], narrow,
                        DataCopyExtParams{static_cast<uint16_t>(rows), HeadDim * sizeof(bfloat16_t), 0, stride, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStages(bool notLastTwoLoop, bool notLast, int64_t s2LoopCount, int32_t partialRow,
                                     int32_t causalOffset);

    MixedQuantFlashAttnTiling cfg;
    GlobalTensor<int32_t> plan, queryBoundaries, usedKvLengths, usedQLengths;
    GlobalTensor<bfloat16_t> output;
    GlobalTensor<float> softmaxLse, partial;
    LocalTensor<float> reductionScratch;
    TBuf<TPosition::VECCALC> lengthCache;
    LocalTensor<int32_t> cachedLengths;
    TBuf<TPosition::VECCALC> emptyRows;
    KvTask tasks[4];
    RunParamStr<true> runParam;
    int64_t taskId = 0, subTaskId = 0, multiCoreInnerIdx = 1;
    int64_t s2LoopLimit = 0, lseOffset = 0, vecOffset = 0;
    int32_t queryStart = 0;
    bool uniformDecode = false;
};

// KV-stage body from FlashAttentionScoreAntiquantKernel::Process.
template <bool HasMask, int32_t QueryRows, int32_t KvRows, int32_t HeadDim, KvLayout KvLayoutType, bool IsFd>
__aicore__ inline void MixedQuantFlashAttnKernel<HasMask, QueryRows, KvRows, HeadDim, KvLayoutType, IsFd>::RunStages(
    bool notLastTwoLoop, bool notLast, int64_t s2LoopCount, int32_t partialRow, int32_t causalOffset)
{
    if (notLastTwoLoop) {
        KvTask& task = tasks[taskId & 3];  // 3 is mod 4
        auto& runInfo1 = task.info;
        SetRunInfo(runInfo1, s2LoopCount);
        task.partialRow = partialRow;
        task.causalOffset = causalOffset;
        if ASCEND_IS_AIV {
            GlobalTensor<KV_T> keyGmAnti;
            keyGmAnti = this->keyGm;
            Buffer<BufferType::L1> outBufAntiKey = this->kvAntiquantRes.Get();
            this->vecBlock.AntiquantKey(runInfo1, subTaskId, outBufAntiKey, keyGmAnti, this->constInfo);
            subTaskId++;
        }
        if ASCEND_IS_AIC {
            Buffer<BufferType::L1> inputBufmm1B = this->kvAntiquantRes.Get();
            LocalTensor<T> outputTensorBmm1 = this->bmm1ResBuf[runInfo1.taskIdMod2].template Get<T>();
            this->cubeBlock.IterateBmm1(runInfo1, runParam, subTaskId, inputBufmm1B, outputTensorBmm1, this->constInfo);
            subTaskId++;
        }
    }
    if (taskId >= 1 && notLast) {
        KvTask& task = tasks[(taskId - 1) & 3];  // 3 is mod 4
        auto& runInfo2 = task.info;
        if ASCEND_IS_AIV {
            LocalTensor<T> inputTensorVec1 = this->bmm1ResBuf[runInfo2.taskIdMod2].template Get<T>();
            Buffer<BufferType::L1> outBufVec1 = this->mm2AL1Buffers.Get();
            this->vecBlock.ProcessVec1(runInfo2, this->constInfo, inputTensorVec1, outBufVec1, task.partialRow,
                                       task.causalOffset);
            Buffer<BufferType::L1> outBufAntiValue = this->kvAntiquantRes.Get();
            this->vecBlock.AntiquantValue(runInfo2, subTaskId, outBufAntiValue, this->constInfo);
            subTaskId++;
        }
        if ASCEND_IS_AIC {
            Buffer<BufferType::L1> inputBufmm2A = this->mm2AL1Buffers.Get();
            Buffer<BufferType::L1> inputBufmm2B = this->kvAntiquantRes.Get();
            LocalTensor<T> outputBufmm2 = this->bmm2ResBuf[runInfo2.taskIdMod2].template Get<T>();
            this->cubeBlock.IterateBmm2(subTaskId, runInfo2, inputBufmm2A, inputBufmm2B, outputBufmm2, this->constInfo);
            subTaskId++;
        }
    }
    if (taskId >= 2) {  // Later Than mm1 is 2
        if ASCEND_IS_AIV {
            KvTask& task = tasks[(taskId - 2) & 3];  // 3 is mod 4
            auto& runInfo3 = task.info;
            LocalTensor<T> inputBufVec2 = this->bmm2ResBuf[runInfo3.taskIdMod2].template Get<T>();
            this->vecBlock.ProcessVec2(runInfo3, inputBufVec2, this->constInfo, task.partialRow);
        }
    }
    taskId++;
}
}  // namespace
}  // namespace mixed_quant_flash_attn

template <uint8_t Config, bool HasMask, uint8_t KvLayoutType, bool IsFd>
__global__ __aicore__ void fi_mixed_quant_flash_attn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR kScale, GM_ADDR vScale,
                                                     GM_ADDR table, GM_ADDR cuQ, GM_ADDR usedKv, GM_ADDR usedQ,
                                                     GM_ADDR attnMask, GM_ADDR schedule, GM_ADDR out, GM_ADDR lse,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(mixed_quant_flash_attn::MixedQuantFlashAttnTiling);
    GET_TILING_DATA(tilingData, tiling);
    constexpr auto config = mixed_quant_flash_attn::ConfigValue[Config];
    static_assert(config.d == config.dv, "MixedQuantFlashAttn requires equal D and DV");
    constexpr auto kvLayout = static_cast<mixed_quant_flash_attn::KvLayout>(KvLayoutType);
    TPipe pipe;
    mixed_quant_flash_attn::MixedQuantFlashAttnKernel<HasMask, config.s1, config.s2, config.d, kvLayout, IsFd> op;
    op.Init(q, k, v, kScale, vScale, table, cuQ, usedKv, usedQ, attnMask, schedule, out, lse,
            GetUserWorkspace(workspace), tilingData, pipe);
    op.Process();
}
