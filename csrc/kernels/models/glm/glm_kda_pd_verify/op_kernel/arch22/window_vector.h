// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#pragma once
#include "kernel_operator.h"
#include "window_layout.h"
#include "../glm_kda_pd_verify_tiling_data.h"

namespace glm_pd {
using namespace AscendC;

struct PairMeta {
    bool isPair;
    uint32_t head;
    uint32_t req0, req1;
    int32_t first0, first1;
    int32_t page0, page1;
    uint32_t hs0, hs1;
};

class WindowVector {
    static constexpr uint32_t Channels = 3 * 64 * Width;

    // Compile-time UB offsets in units of Width (128 floats = 512 B; 256 bf16 = 512 B)
    static constexpr uint32_t OFF_GAMMA = 0;         // 1*W fp32
    static constexpr uint32_t OFF_BIAS = 1;          // 1*W fp32
    static constexpr uint32_t OFF_TAPS_Q = 2;        // 4*W fp32
    static constexpr uint32_t OFF_TAPS_K = 6;        // 4*W fp32
    static constexpr uint32_t OFF_TAPS_V = 10;       // 4*W fp32
    static constexpr uint32_t OFF_TAPS_PACKED = 14;  // 4*W fp32 (8*W bf16)
    static constexpr uint32_t OFF_COEFF_RING = 18;   // 4*W fp32 (4 coeff tables * 96f)
    static constexpr uint32_t OFF_BF_ZERO = 22;      // 1*W fp32 (low 64f: 128 bf16 zero; high 64f: 64 fp32 ones)
    static constexpr uint32_t OFF_ALPHA_TMP = 23;    // 1*W fp32
    // Working FP32 (dual-task capacity: 2 * Window = 12 rows)
    static constexpr uint32_t OFF_CONV_ROWS = 24;     // 18*W fp32
    static constexpr uint32_t OFF_CONV_SUM = 42;      // 24*W fp32
    static constexpr uint32_t OFF_CONV_ACT = 66;      // 24*W fp32
    static constexpr uint32_t OFF_ALL_Q = 90;         // 12*W fp32
    static constexpr uint32_t OFF_ALL_K = 102;        // 12*W fp32
    static constexpr uint32_t OFF_ALL_D = 114;        // 14*W fp32
    static constexpr uint32_t OFF_HISTORY = 128;      // 12*W fp32
    static constexpr uint32_t OFF_TMP = 140;          // 24*W fp32
    static constexpr uint32_t OFF_US = 164;           // 12*W fp32
    static constexpr uint32_t OFF_ALL_PRODUCT = 176;  // 48*W fp32
    static constexpr uint32_t OFF_SCALES = 224;       // 1*W fp32
    static constexpr uint32_t OFF_NORM_MASK = 225;    // 1*W fp32
    // Working BF16 (disjoint MTE2 inputs vs MTE3 outputs)
    static constexpr uint32_t OFF_RAW_Q = 226;       // 9*W fp32 (18*W bf16)
    static constexpr uint32_t OFF_RAW_K = 235;       // 9*W fp32 (18*W bf16)
    static constexpr uint32_t OFF_RAW_V = 244;       // 9*W fp32 (18*W bf16)
    static constexpr uint32_t OFF_P_D = 253;         // 6*W fp32 (12*W bf16)
    static constexpr uint32_t OFF_P_GATE = 259;      // 6*W fp32 (12*W bf16)
    static constexpr uint32_t OFF_P_BETA = 265;      // 1*W fp32 (2*W bf16)
    static constexpr uint32_t OFF_OUT_Q = 266;       // 6*W fp32 (12*W bf16)
    static constexpr uint32_t OFF_OUT_KG = 272;      // 6*W fp32 (12*W bf16)
    static constexpr uint32_t OFF_OUT_D = 278;       // 6*W fp32 (12*W bf16)
    static constexpr uint32_t OFF_OUT_PROBES = 284;  // 12*W fp32 (24*W bf16)
    static constexpr uint32_t OFF_OUT_LOW = 296;     // 12*W fp32 (24*W bf16)
    static constexpr uint32_t OFF_OUT_Y = 308;       // 6*W fp32 (12*W bf16)
    static constexpr uint32_t TOTAL_W_FLOATS = 314;

public:
    __aicore__ inline void Init(GM_ADDR qkvPtr, GM_ADDR rawPtr, GM_ADDR gatePtr, GM_ADDR betaPtr, GM_ADDR aPtr,
                                GM_ADDR biasPtr, GM_ADDR gammaPtr, GM_ADDR startsPtr, GM_ADDR pagesPtr, GM_ADDR corrPtr,
                                GM_ADDR kgPtr, GM_ADDR dcPtr, GM_ADDR nkPtr, GM_ADDR yPtr, GM_ADDR workspace,
                                FiGlmKdaPdVerifyTiling config, GM_ADDR tapsPtr, GM_ADDR historyPtr, GM_ADDR acceptedPtr)
    {
        d = config;
        ws = workspace;
        qkv.SetGlobalBuffer((__gm__ bfloat16_t*)qkvPtr);
        raw.SetGlobalBuffer((__gm__ bfloat16_t*)rawPtr);
        gate.SetGlobalBuffer((__gm__ bfloat16_t*)gatePtr);
        rawBeta.SetGlobalBuffer((__gm__ bfloat16_t*)betaPtr);
        weights.SetGlobalBuffer((__gm__ bfloat16_t*)tapsPtr);
        cache.SetGlobalBuffer((__gm__ bfloat16_t*)historyPtr);
        a.SetGlobalBuffer((__gm__ float*)aPtr);
        bias.SetGlobalBuffer((__gm__ float*)biasPtr);
        gamma.SetGlobalBuffer((__gm__ float*)gammaPtr);
        starts.SetGlobalBuffer((__gm__ int32_t*)startsPtr);
        pages.SetGlobalBuffer((__gm__ int32_t*)pagesPtr);
        accepted.SetGlobalBuffer((__gm__ int32_t*)acceptedPtr);
        corr.SetGlobalBuffer((__gm__ float*)corrPtr);
        kg.SetGlobalBuffer((__gm__ bfloat16_t*)kgPtr);
        cacheD.SetGlobalBuffer((__gm__ bfloat16_t*)dcPtr);
        cacheK.SetGlobalBuffer((__gm__ bfloat16_t*)nkPtr);
        y.SetGlobalBuffer((__gm__ bfloat16_t*)yPtr);

        pipe.InitBuffer(memory, TOTAL_W_FLOATS * Width * sizeof(float));
        auto ub = memory.Get<float>();
        DataCopy(ub[OFF_GAMMA * Width], gamma, Width);
        Duplicate(ub[OFF_BF_ZERO * Width].template ReinterpretCast<uint16_t>(), uint16_t(0), Width);
        Duplicate(ub[OFF_BF_ZERO * Width + 64], 1.f, 64);
        PipeBarrier<PIPE_ALL>();

        cachedHeadPrep = 0xFFFFFFFFu;
        cachedHeadFin = 0xFFFFFFFFu;
        cachedAlpha = 0.f;
        historySkip = (d.historyRowStride - Width) >> 4;
        kgSkip = (d.kgStrideS - Width) >> 4;
        histFast = ((reinterpret_cast<uint64_t>(historyPtr) & 31ULL) == 0) && ((d.historyPageStride & 15ULL) == 0) &&
                   ((d.historyRowStride & 15ULL) == 0) && (historySkip <= 65535ULL);
        corrFast = ((reinterpret_cast<uint64_t>(corrPtr) & 31ULL) == 0) && ((d.corrStrideR & 7ULL) == 0) &&
                   ((d.corrStrideH & 7ULL) == 0) && (d.corrStrideS == Width);
        kgFast = ((reinterpret_cast<uint64_t>(kgPtr) & 31ULL) == 0) && ((d.kgStrideR & 15ULL) == 0) &&
                 ((d.kgStrideH & 15ULL) == 0) && ((d.kgStrideS & 15ULL) == 0) && (kgSkip <= 65535ULL);
        dcFast = ((reinterpret_cast<uint64_t>(dcPtr) & 31ULL) == 0) && ((d.decayStrideR & 15ULL) == 0) &&
                 ((d.decayStrideH & 15ULL) == 0) && (d.decayStrideS == Width);
        nkFast = ((reinterpret_cast<uint64_t>(nkPtr) & 31ULL) == 0) && ((d.nkStrideR & 15ULL) == 0) &&
                 ((d.nkStrideH & 15ULL) == 0) && (d.nkStrideS == Width);
        const uint64_t hGap = (d.historyRowStride - Width) * sizeof(bfloat16_t);
        const uint64_t cGap = (d.corrStrideS - Width) * sizeof(float);
        const uint64_t kGap = (d.kgStrideS - Width) * sizeof(bfloat16_t);
        const uint64_t dGap = (d.decayStrideS - Width) * sizeof(bfloat16_t);
        const uint64_t nGap = (d.nkStrideS - Width) * sizeof(bfloat16_t);
        allPad32 = (hGap <= 0xFFFFFFFFULL) && (cGap <= 0xFFFFFFFFULL) && (kGap <= 0xFFFFFFFFULL) &&
                   (dGap <= 0xFFFFFFFFULL) && (nGap <= 0xFFFFFFFFULL);
        histGapBytes = uint32_t(hGap);
        corrGapBytes = uint32_t(cGap);
        kgGapBytes = uint32_t(kGap);
        dcGapBytes = uint32_t(dGap);
        nkGapBytes = uint32_t(nGap);
        prepMte3Mte2Pending = false;
        prepMte3VPending = false;
        prepVecMte2Pending = false;
        finMte3Mte2Pending = false;
        finMte3VPending = false;
        finVecMte2Pending = false;
        prepVecProductPending = false;
        zeroTailPending = false;
    }

    __aicore__ inline void Process()
    {
        auto ub = memory.Get<float>();
        const uint32_t tasks = d.batch * d.heads;
        const uint32_t blocks = GetBlockNum();
        const uint32_t totalAiv = 2 * blocks;
        const uint32_t v = GetBlockIdx();
        const uint32_t coreIdx = v / 2;
        const uint32_t v0 = 2 * coreIdx;
        const uint32_t basePerAiv = tasks / totalAiv;
        const uint32_t extra = tasks % totalAiv;
        const uint32_t myBegin = v * basePerAiv + (v < extra ? v : extra);
        const uint32_t myCount = basePerAiv + (v < extra ? 1 : 0);
        const uint32_t count0 = basePerAiv + (v0 < extra ? 1 : 0);
        const uint32_t numSteps = (count0 + TasksPerStep - 1) / TasksPerStep;

        uint32_t curHead = d.batch > 0 ? (myBegin / d.batch) : 0;
        uint32_t curReq = d.batch > 0 ? (myBegin % d.batch) : 0;
        const uint32_t valid = uint32_t(starts.GetValue(d.batch));
        bool zeroTailIssued = false;

        PairMeta metaRing[WindowPipelineDepth];
        const uint32_t totalIters = numSteps > 0 ? (numSteps + WindowPipelineDepth) : 0;
        for (uint32_t p = 0; p < totalIters; ++p) {
            const uint32_t stage = p % WindowPipelineDepth;
            const uint32_t baseSlot = (v * WindowPipelineDepth + stage) * TasksPerStep;

            if (p >= WindowPipelineDepth && (p - WindowPipelineDepth) < numSteps) {
                if (p + 1 == totalIters && valid < d.tokens) {
                    IssueZeroTail(ub, v, totalAiv, valid);
                    zeroTailIssued = true;
                }
                AscendC::CrossCoreWaitFlag(FlagCubeDoneBase + stage);
                const uint32_t finOff = (p - WindowPipelineDepth) * TasksPerStep;
                if (finOff < myCount) {
                    const PairMeta& fm = metaRing[stage];
                    if (fm.isPair) {
                        FinishPairFull(ub, fm, baseSlot, stage);
                    } else {
                        FinishOne(myBegin + finOff, baseSlot, stage * TasksPerStep);
                        if (myCount - finOff >= 2) {
                            FinishOne(myBegin + finOff + 1, baseSlot + 1, stage * TasksPerStep + 1);
                        }
                    }
                }
            }

            if (p < numSteps) {
                const uint32_t prepOff = p * TasksPerStep;
                if (prepOff < myCount) {
                    PairMeta pm = InspectPair(curHead, curReq, myCount - prepOff);
                    curReq += TasksPerStep;
                    while (curReq >= d.batch) {
                        curReq -= d.batch;
                        ++curHead;
                    }
                    metaRing[stage] = pm;
                    if (pm.isPair) {
                        PreparePairFull(ub, pm, baseSlot, stage);
                    } else {
                        PrepareOne(myBegin + prepOff, baseSlot, stage * TasksPerStep);
                        if (myCount - prepOff >= 2) {
                            PrepareOne(myBegin + prepOff + 1, baseSlot + 1, stage * TasksPerStep + 1);
                        }
                    }
                }
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FlagPrepDoneBase + stage);
            }
        }

        if (!zeroTailIssued && valid < d.tokens) {
            IssueZeroTail(ub, v, totalAiv, valid);
        }

        if (prepMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            prepMte3Mte2Pending = false;
        }
        if (prepMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            prepMte3VPending = false;
        }
        if (prepVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            prepVecMte2Pending = false;
        }
        if (finMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            finMte3Mte2Pending = false;
        }
        if (finMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            finMte3VPending = false;
        }
        if (finVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
            finVecMte2Pending = false;
        }
        if (prepVecProductPending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            prepVecProductPending = false;
        }
        if (zeroTailPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            zeroTailPending = false;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void IssueZeroTail(LocalTensor<float> ub, uint32_t v, uint32_t totalAiv, uint32_t valid)
    {
        constexpr uint32_t tile = 8192;
        auto zeros = ub[OFF_CONV_SUM * Width].template ReinterpretCast<uint16_t>();
        Duplicate(zeros, uint16_t(0), tile);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t totalTail = uint64_t(d.tokens - valid) * d.heads * Width;
        const uint64_t baseOff = uint64_t(valid) * d.heads * Width;
        for (uint64_t i = uint64_t(v) * tile; i < totalTail; i += uint64_t(totalAiv) * tile) {
            const uint32_t chunk = (i + tile <= totalTail) ? tile : uint32_t(totalTail - i);
            DataCopy(y[baseOff + i], zeros.template ReinterpretCast<bfloat16_t>(), chunk);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        zeroTailPending = true;
    }

    __aicore__ inline PairMeta InspectPair(uint32_t head0, uint32_t req0, uint32_t rem)
    {
        PairMeta m{};
        m.isPair = false;
        if (rem < 2 || req0 + 1 >= d.batch) return m;
        const uint32_t req1 = req0 + 1;
        const int32_t first0 = starts.GetValue(req0), len0 = starts.GetValue(req1) - first0,
                      page0 = pages.GetValue(req0);
        const int32_t first1 = starts.GetValue(req1), len1 = starts.GetValue(req1 + 1) - first1,
                      page1 = pages.GetValue(req1);
        if (allPad32 && first0 >= 0 && len0 == Window && uint32_t(first0 + Window) <= d.tokens && page0 > 0 &&
            uint32_t(page0) < d.slots && first1 >= 0 && len1 == Window && uint32_t(first1 + Window) <= d.tokens &&
            page1 > 0 && uint32_t(page1) < d.slots) {
            const int32_t acc0 = accepted.GetValue(req0), acc1 = accepted.GetValue(req1);
            m.isPair = true;
            m.head = head0;
            m.req0 = req0;
            m.req1 = req1;
            m.first0 = first0;
            m.first1 = first1;
            m.page0 = page0;
            m.page1 = page1;
            m.hs0 = acc0 <= 1 ? 0 : (acc0 >= 6 ? 5 : uint32_t(acc0 - 1));
            m.hs1 = acc1 <= 1 ? 0 : (acc1 >= 6 ? 5 : uint32_t(acc1 - 1));
        }
        return m;
    }

    __attribute__((noinline)) __aicore__ void LoadHistory3Pad(uint32_t ubBf16Off, uint64_t gmOffset)
    {
        auto dst = memory.Get<bfloat16_t>()[ubBf16Off];
        const uint64_t gapBytes = (d.historyRowStride - Width) * sizeof(bfloat16_t);
        const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(dst, cache[gmOffset],
                        DataCopyExtParams{3, uint32_t(Width * sizeof(bfloat16_t)), uint32_t(gapBytes), 0, 0}, pad);
        } else {
            const DataCopyExtParams one{1, uint32_t(Width * sizeof(bfloat16_t)), 0, 0, 0};
            for (uint32_t i = 0; i < 3; ++i)
                DataCopyPad(dst[i * Width], cache[gmOffset + uint64_t(i) * d.historyRowStride], one, pad);
        }
    }
    __attribute__((noinline)) __aicore__ void StoreHistoryPad(uint64_t gmOffset, uint32_t ubBf16Off, uint16_t rows)
    {
        auto src = memory.Get<bfloat16_t>()[ubBf16Off];
        const uint64_t gapBytes = (d.historyRowStride - Width) * sizeof(bfloat16_t);
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(cache[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, uint32_t(gapBytes), 0});
        } else {
            const DataCopyExtParams one{1, uint32_t(Width * sizeof(bfloat16_t)), 0, 0, 0};
            for (uint16_t i = 0; i < rows; ++i)
                DataCopyPad(cache[gmOffset + uint64_t(i) * d.historyRowStride], src[i * Width], one);
        }
    }
    __attribute__((noinline)) __aicore__ void StoreRecordBf16Pad(uint32_t which, uint64_t gmOffset, uint32_t ubBf16Off,
                                                                 uint16_t rows, uint64_t strideS)
    {
        auto& gm = (which == 0) ? kg : ((which == 1) ? cacheK : cacheD);
        auto src = memory.Get<bfloat16_t>()[ubBf16Off];
        const uint64_t gapBytes = (strideS - Width) * sizeof(bfloat16_t);
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(gm[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, uint32_t(gapBytes), 0});
        } else {
            const DataCopyExtParams one{1, uint32_t(Width * sizeof(bfloat16_t)), 0, 0, 0};
            for (uint16_t i = 0; i < rows; ++i) DataCopyPad(gm[gmOffset + uint64_t(i) * strideS], src[i * Width], one);
        }
    }
    __attribute__((noinline)) __aicore__ void StoreRecordFp32Pad(uint64_t gmOffset, uint32_t ubFloatOff, uint16_t rows)
    {
        auto src = memory.Get<float>()[ubFloatOff];
        const uint64_t gapBytes = (d.corrStrideS - Width) * sizeof(float);
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(corr[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(float)), 0, uint32_t(gapBytes), 0});
        } else {
            const DataCopyExtParams one{1, uint32_t(Width * sizeof(float)), 0, 0, 0};
            for (uint16_t i = 0; i < rows; ++i)
                DataCopyPad(corr[gmOffset + uint64_t(i) * d.corrStrideS], src[i * Width], one);
        }
    }
    __aicore__ inline void LoadHistory3Hot(LocalTensor<bfloat16_t> dst, uint64_t gmOffset)
    {
        if (histFast) {
            DataCopy(dst, cache[gmOffset], DataCopyParams{3, uint16_t(Width / 16), uint16_t(historySkip), 0});
        } else {
            DataCopyPad(dst, cache[gmOffset],
                        DataCopyExtParams{3, uint32_t(Width * sizeof(bfloat16_t)), histGapBytes, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
        }
    }
    __aicore__ inline void StoreHistoryHot(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint16_t rows)
    {
        if (histFast) {
            DataCopy(cache[gmOffset], src, DataCopyParams{rows, uint16_t(Width / 16), 0, uint16_t(historySkip)});
        } else {
            DataCopyPad(cache[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, histGapBytes, 0});
        }
    }
    __aicore__ inline void StoreKgHot(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint16_t rows)
    {
        if (kgFast) {
            DataCopy(kg[gmOffset], src, DataCopyParams{rows, uint16_t(Width / 16), 0, uint16_t(kgSkip)});
        } else {
            DataCopyPad(kg[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, kgGapBytes, 0});
        }
    }
    __aicore__ inline void StoreCacheKHot(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint16_t rows)
    {
        if (nkFast) {
            DataCopy(cacheK[gmOffset], src, uint32_t(rows) * Width);
        } else {
            DataCopyPad(cacheK[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, nkGapBytes, 0});
        }
    }
    __aicore__ inline void StoreCacheDHot(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint16_t rows)
    {
        if (dcFast) {
            DataCopy(cacheD[gmOffset], src, uint32_t(rows) * Width);
        } else {
            DataCopyPad(cacheD[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(bfloat16_t)), 0, dcGapBytes, 0});
        }
    }
    __aicore__ inline void StoreCorrHot(uint64_t gmOffset, LocalTensor<float> src, uint16_t rows)
    {
        if (corrFast) {
            DataCopy(corr[gmOffset], src, uint32_t(rows) * Width);
        } else {
            DataCopyPad(corr[gmOffset], src,
                        DataCopyExtParams{rows, uint32_t(Width * sizeof(float)), 0, corrGapBytes, 0});
        }
    }
    __aicore__ inline void LoadHistory3(LocalTensor<bfloat16_t> dst, uint32_t ubBf16Off, uint64_t gmOffset)
    {
        if (histFast) {
            DataCopy(dst, cache[gmOffset], DataCopyParams{3, uint16_t(Width / 16), uint16_t(historySkip), 0});
        } else {
            LoadHistory3Pad(ubBf16Off, gmOffset);
        }
    }
    __aicore__ inline void StoreHistory(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint32_t ubBf16Off,
                                        uint16_t rows)
    {
        if (histFast) {
            DataCopy(cache[gmOffset], src, DataCopyParams{rows, uint16_t(Width / 16), 0, uint16_t(historySkip)});
        } else {
            StoreHistoryPad(gmOffset, ubBf16Off, rows);
        }
    }
    __aicore__ inline void StoreKg(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint32_t ubBf16Off, uint16_t rows)
    {
        if (kgFast) {
            DataCopy(kg[gmOffset], src, DataCopyParams{rows, uint16_t(Width / 16), 0, uint16_t(kgSkip)});
        } else {
            StoreRecordBf16Pad(0, gmOffset, ubBf16Off, rows, d.kgStrideS);
        }
    }
    __aicore__ inline void StoreCacheK(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint32_t ubBf16Off,
                                       uint16_t rows)
    {
        if (nkFast) {
            DataCopy(cacheK[gmOffset], src, uint32_t(rows) * Width);
        } else {
            StoreRecordBf16Pad(1, gmOffset, ubBf16Off, rows, d.nkStrideS);
        }
    }
    __aicore__ inline void StoreCacheD(uint64_t gmOffset, LocalTensor<bfloat16_t> src, uint32_t ubBf16Off,
                                       uint16_t rows)
    {
        if (dcFast) {
            DataCopy(cacheD[gmOffset], src, uint32_t(rows) * Width);
        } else {
            StoreRecordBf16Pad(2, gmOffset, ubBf16Off, rows, d.decayStrideS);
        }
    }
    __aicore__ inline void StoreCorr(uint64_t gmOffset, LocalTensor<float> src, uint32_t ubFloatOff, uint16_t rows)
    {
        if (corrFast) {
            DataCopy(corr[gmOffset], src, uint32_t(rows) * Width);
        } else {
            StoreRecordFp32Pad(gmOffset, ubFloatOff, rows);
        }
    }
    __aicore__ inline void LoadRows(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint16_t len,
                                    uint64_t pitch)
    {
        const uint64_t skip = (pitch - Width) / 16;
        if (skip <= 65535) {
            DataCopy(dst, src, DataCopyParams{len, uint16_t(Width / 16), uint16_t(skip), 0});
        } else {
            for (uint16_t t = 0; t < len; ++t) DataCopy(dst[t * Width], src[t * pitch], Width);
        }
    }
    __aicore__ inline void StoreRows(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, uint16_t len,
                                     uint64_t pitch)
    {
        const uint64_t skip = (pitch - Width) / 16;
        if (skip <= 65535) {
            DataCopy(dst, src, DataCopyParams{len, uint16_t(Width / 16), 0, uint16_t(skip)});
        } else {
            for (uint16_t t = 0; t < len; ++t) DataCopy(dst[t * pitch], src[t * Width], Width);
        }
    }

    __aicore__ inline void EnsurePrepHead(LocalTensor<float> ub, uint32_t head)
    {
        if (head == cachedHeadPrep) return;
        auto tapsPacked = ub[OFF_TAPS_PACKED * Width].template ReinterpretCast<bfloat16_t>();
        auto alphaTmp = ub[OFF_ALPHA_TMP * Width];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        const DataCopyParams fromTaps{4, uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};
        DataCopy(ub[OFF_BIAS * Width], bias[head * Width], Width);
        DataCopy(tapsPacked, weights[head * Width], fromTaps);
        DataCopy(tapsPacked[4 * Width], weights[(64 + head) * Width], fromTaps);
        Duplicate(alphaTmp, a.GetValue(head), 8);
        PipeBarrier<PIPE_V>();
        Exp(alphaTmp, alphaTmp, 8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Cast(ub[OFF_TAPS_Q * Width], tapsPacked, RoundMode::CAST_NONE, 8 * Width);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        cachedAlpha = alphaTmp.GetValue(0);
        cachedHeadPrep = head;
    }

    __aicore__ inline void EnsureFinHead(LocalTensor<float> ub, uint32_t head)
    {
        if (head == cachedHeadFin) return;
        auto tapsPacked = ub[OFF_TAPS_PACKED * Width].template ReinterpretCast<bfloat16_t>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        const DataCopyParams fromTaps{4, uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};
        DataCopy(tapsPacked, weights[(128 + head) * Width], fromTaps);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Cast(ub[OFF_TAPS_V * Width], tapsPacked, RoundMode::CAST_NONE, 4 * Width);
        PipeBarrier<PIPE_V>();
        cachedHeadFin = head;
    }

    __aicore__ inline void PreparePairFull(LocalTensor<float> ub, const PairMeta& m, uint32_t baseSlot, uint32_t stage)
    {
        if (prepMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            prepMte3Mte2Pending = false;
        }
        if (prepVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            prepVecMte2Pending = false;
        }
        EnsurePrepHead(ub, m.head);

        constexpr uint32_t count1 = Window * Width;      // 768 = 12 * 64
        constexpr uint32_t count2 = 2 * Window * Width;  // 1536 = 24 * 64
        constexpr uint32_t count4 = 4 * Window * Width;  // 3072 = 48 * 64
        const uint32_t pitch = d.heads * Width;
        const uint64_t off0 = (uint64_t(m.first0) * d.heads + m.head) * Width;
        const uint64_t off1 = (uint64_t(m.first1) * d.heads + m.head) * Width;
        const uint64_t hpQ0 = uint64_t(m.page0) * d.historyPageStride + uint64_t(m.head) * Width;
        const uint64_t hpK0 = uint64_t(m.page0) * d.historyPageStride + uint64_t(64 + m.head) * Width;
        const uint64_t hpQ1 = uint64_t(m.page1) * d.historyPageStride + uint64_t(m.head) * Width;
        const uint64_t hpK1 = uint64_t(m.page1) * d.historyPageStride + uint64_t(64 + m.head) * Width;
        const uint64_t inQ0 = uint64_t(m.first0) * Channels + uint64_t(m.head) * Width;
        const uint64_t inK0 = uint64_t(m.first0) * Channels + uint64_t(64 + m.head) * Width;
        const uint64_t inQ1 = uint64_t(m.first1) * Channels + uint64_t(m.head) * Width;
        const uint64_t inK1 = uint64_t(m.first1) * Channels + uint64_t(64 + m.head) * Width;
        const DataCopyParams fromInput{Window, uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};

        auto rawQ = ub[OFF_RAW_Q * Width].template ReinterpretCast<bfloat16_t>();
        auto rawK = ub[OFF_RAW_K * Width].template ReinterpretCast<bfloat16_t>();
        auto pD = ub[OFF_P_D * Width].template ReinterpretCast<bfloat16_t>();
        auto outQ = ub[OFF_OUT_Q * Width].template ReinterpretCast<bfloat16_t>();
        auto outKg = ub[OFF_OUT_KG * Width].template ReinterpretCast<bfloat16_t>();
        auto outD = ub[OFF_OUT_D * Width].template ReinterpretCast<bfloat16_t>();
        auto outProbes = ub[OFF_OUT_PROBES * Width].template ReinterpretCast<bfloat16_t>();
        auto outLow = ub[OFF_OUT_LOW * Width].template ReinterpretCast<bfloat16_t>();

        // 1. MTE2 burst
        LoadHistory3Hot(rawQ, hpQ0 + uint64_t(m.hs0) * d.historyRowStride);
        DataCopy(rawQ[3 * Width], qkv[inQ0], fromInput);
        LoadHistory3Hot(rawQ[9 * Width], hpQ1 + uint64_t(m.hs1) * d.historyRowStride);
        DataCopy(rawQ[12 * Width], qkv[inQ1], fromInput);
        LoadHistory3Hot(rawK, hpK0 + uint64_t(m.hs0) * d.historyRowStride);
        DataCopy(rawK[3 * Width], qkv[inK0], fromInput);
        LoadHistory3Hot(rawK[9 * Width], hpK1 + uint64_t(m.hs1) * d.historyRowStride);
        DataCopy(rawK[12 * Width], qkv[inK1], fromInput);
        LoadRows(pD, raw[off0], Window, pitch);
        LoadRows(pD[count1], raw[off1], Window, pitch);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // 2. Overlap Q/K history writeback on MTE3
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        StoreHistoryHot(hpQ0, rawQ[Width], Window + 2);
        StoreHistoryHot(hpQ1, rawQ[10 * Width], Window + 2);
        StoreHistoryHot(hpK0, rawK[Width], Window + 2);
        StoreHistoryHot(hpK1, rawK[10 * Width], Window + 2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        prepMte3Mte2Pending = true;

        auto convRows = ub[OFF_CONV_ROWS * Width];
        auto convSum = ub[OFF_CONV_SUM * Width];
        auto convAct = ub[OFF_CONV_ACT * Width];
        auto tapsQ = ub[OFF_TAPS_Q * Width];
        auto tapsK = ub[OFF_TAPS_K * Width];
        auto allQ = ub[OFF_ALL_Q * Width];
        auto allK = ub[OFF_ALL_K * Width];
        auto allD = ub[OFF_ALL_D * Width];
        auto biasBuf = ub[OFF_BIAS * Width];
        auto history = ub[OFF_HISTORY * Width];
        auto tmp = ub[OFF_TMP * Width];
        auto scales = ub[OFF_SCALES * Width];
        auto normMask = ub[OFF_NORM_MASK * Width];
        auto allProduct = ub[OFF_ALL_PRODUCT * Width];

        const UnaryRepeatParams u1(1, 1, 8, 8);
        const UnaryRepeatParams uCastIn(1, 1, 8, 4);
        const UnaryRepeatParams uCastOut(1, 1, 4, 8);
        const BinaryRepeatParams b1(1, 1, 1, 8, 8, 8);
        const BinaryRepeatParams byTap(1, 1, 1, 16, 16, 0);

        // 3. Explicit-sync wide-vector compute (minimal BAR.V!)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetVectorMask<float>(64);

        // Q0 + Q1 conv: 4 independent ops per tap -> only 1 BAR.V per tap!
        Cast<float, bfloat16_t, false>(convRows, rawQ, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 36, uCastIn);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(convSum, convRows, tapsQ, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[count1], convRows[9 * Width], tapsQ, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[64], convRows[64], tapsQ[64], MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[count1 + 64], convRows[9 * Width + 64], tapsQ[64], MASK_PLACEHOLDER, Window, byTap);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < 4; ++i) {
            MulAddDst<float, float, false>(convSum, convRows[i * Width], tapsQ[i * Width], MASK_PLACEHOLDER, Window,
                                           byTap);
            MulAddDst<float, float, false>(convSum[count1], convRows[(9 + i) * Width], tapsQ[i * Width],
                                           MASK_PLACEHOLDER, Window, byTap);
            MulAddDst<float, float, false>(convSum[64], convRows[i * Width + 64], tapsQ[i * Width + 64],
                                           MASK_PLACEHOLDER, Window, byTap);
            MulAddDst<float, float, false>(convSum[count1 + 64], convRows[(9 + i) * Width + 64], tapsQ[i * Width + 64],
                                           MASK_PLACEHOLDER, Window, byTap);
            PipeBarrier<PIPE_V>();
        }

        // K0 + K1 conv
        Cast<float, bfloat16_t, false>(convRows, rawK, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 36, uCastIn);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(convSum[count2], convRows, tapsK, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[3 * count1], convRows[9 * Width], tapsK, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[count2 + 64], convRows[64], tapsK[64], MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[3 * count1 + 64], convRows[9 * Width + 64], tapsK[64], MASK_PLACEHOLDER, Window,
                          byTap);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < 4; ++i) {
            MulAddDst<float, float, false>(convSum[count2], convRows[i * Width], tapsK[i * Width], MASK_PLACEHOLDER,
                                           Window, byTap);
            MulAddDst<float, float, false>(convSum[3 * count1], convRows[(9 + i) * Width], tapsK[i * Width],
                                           MASK_PLACEHOLDER, Window, byTap);
            MulAddDst<float, float, false>(convSum[count2 + 64], convRows[i * Width + 64], tapsK[i * Width + 64],
                                           MASK_PLACEHOLDER, Window, byTap);
            MulAddDst<float, float, false>(convSum[3 * count1 + 64], convRows[(9 + i) * Width + 64],
                                           tapsK[i * Width + 64], MASK_PLACEHOLDER, Window, byTap);
            PipeBarrier<PIPE_V>();
        }

        // Fast SiLU (Recip+Mul on Q, Div on K for bit-exact key_gate) + overlap Cast(allD, pD)!
        Muls<float, false>(convAct, convSum, -1.f, MASK_PLACEHOLDER, 48, u1);
        Cast<float, bfloat16_t, false>(allD, pD, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 24, uCastIn);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        prepVecMte2Pending = true;
        PipeBarrier<PIPE_V>();
        Exp<float, false>(convAct, convAct, MASK_PLACEHOLDER, 48, u1);
        const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
        Add<float, false>(allD, allD, biasBuf, MASK_PLACEHOLDER, 12, broadcast);
        Add<float, false>(allD[64], allD[64], biasBuf[64], MASK_PLACEHOLDER, 12, broadcast);
        PipeBarrier<PIPE_V>();
        Adds<float, false>(convAct, convAct, 1.f, MASK_PLACEHOLDER, 48, u1);
        Muls<float, false>(allD, allD, -cachedAlpha, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        auto ones64 = ub[OFF_BF_ZERO * Width + 64];
        Div<float, false>(convAct, convSum, convAct, MASK_PLACEHOLDER, 48, b1);
        Exp<float, false>(allD, allD, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        Adds<float, false>(allD, allD, 1.f, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        if (prepMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            prepMte3VPending = false;
        }
        Cast<bfloat16_t, float, false>(outQ, convAct, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 48, uCastOut);
        Div<float, false>(allD, ones64, allD, MASK_PLACEHOLDER, 24, BinaryRepeatParams(1, 1, 1, 8, 0, 8));
        PipeBarrier<PIPE_V>();

        // Launch kg0/kg1 MTE3 immediately!
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t kgHeadOff = uint64_t(m.head) * d.kgStrideH;
        StoreKgHot(uint64_t(m.req0) * d.kgStrideR + kgHeadOff, outKg, Window);
        StoreKgHot(uint64_t(m.req1) * d.kgStrideR + kgHeadOff, outKg[count1], Window);

        // Overlap allQ/allK Cast+Norm with final Decay steps!
        Cast<float, bfloat16_t, false>(allQ, outQ, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 48, uCastIn);
        Muls<float, false>(allD, allD, d.lower, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(tmp, allQ, allQ, MASK_PLACEHOLDER, 48, b1);
        Exp<float, false>(allD, allD, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        Add<float, false>(tmp, tmp, tmp[64], MASK_PLACEHOLDER, 24, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        Cast<bfloat16_t, float, false>(outD, allD, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 24, uCastOut);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, tmp, 64, 24, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        auto mask = normMask.template ReinterpretCast<uint8_t>();
        Compares(mask, scales, 0.f, CMPMODE::GT, 64);
        PipeBarrier<PIPE_V>();
        Select(tmp, mask, scales, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, tmp, 24);
        PipeBarrier<PIPE_V>();
        Div(scales, ones64, scales, 24);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 0.08838834764831845f, 12);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, scales, 3, {1, 8});
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);
        const BinaryRepeatParams byRow(1, 1, 0, 16, 16, 1);
        Mul<float, false>(allQ, allQ, tmp, MASK_PLACEHOLDER, 24, byRow);
        Mul<float, false>(allQ[64], allQ[64], tmp, MASK_PLACEHOLDER, 24, byRow);
        PipeBarrier<PIPE_V>();

        // Cast cacheK + copy history + overlap t=0 Q dot product in parallel!
        auto coeff0 = ub[OFF_COEFF_RING * Width + (stage * TasksPerStep) * Window * CoeffWidth];
        auto coeff1 = ub[OFF_COEFF_RING * Width + (stage * TasksPerStep + 1) * Window * CoeffWidth];
        auto hist0 = history, hist1 = history[count1];
        auto allQ0 = allQ, allQ1 = allQ[count1];
        auto allK0 = allK, allK1 = allK[count1];
        auto allD0 = allD, allD1 = allD[count1];
        auto tmp0K = tmp;
        auto tmp1K = tmp[3 * Width];
        auto tmp0Q = tmp[6 * Width];
        auto tmp1Q = tmp[9 * Width];
        const BinaryRepeatParams cParams(1, 1, 1, 8, 16, 0);

        Cast<bfloat16_t, float, false>(outQ, allK, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 24, uCastOut);
        Adds<float, false>(history, allK, 0.f, MASK_PLACEHOLDER, 24, u1);
        Mul<float, false>(tmp0Q, allK0, allQ0, MASK_PLACEHOLDER, 1, cParams);
        Mul<float, false>(tmp1Q, allK1, allQ1, MASK_PLACEHOLDER, 1, cParams);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        const uint64_t nkHeadOff = uint64_t(m.head) * d.nkStrideH;
        const uint64_t dcHeadOff = uint64_t(m.head) * d.decayStrideH;
        StoreCacheKHot(uint64_t(m.req0) * d.nkStrideR + nkHeadOff, outQ, Window);
        StoreCacheKHot(uint64_t(m.req1) * d.nkStrideR + nkHeadOff, outQ[count1], Window);
        StoreCacheDHot(uint64_t(m.req0) * d.decayStrideR + dcHeadOff, outD, Window);
        StoreCacheDHot(uint64_t(m.req1) * d.decayStrideR + dcHeadOff, outD[count1], Window);

        // Finish t = 0 Q dot
        MulAddDst<float, float, false>(tmp0Q, hist0[64], allQ0[64], MASK_PLACEHOLDER, 1, cParams);
        MulAddDst<float, float, false>(tmp1Q, hist1[64], allQ1[64], MASK_PLACEHOLDER, 1, cParams);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(coeff0[8], tmp0Q, 64, 1, 1, 1, 8);
        WholeReduceSum(coeff1[8], tmp1Q, 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);

        // t = 1..4: 6-way decay + 4-way dot product -> ONLY 4 BAR.V per t!
        for (int32_t t = 1; t < int32_t(Window) - 1; ++t) {
            auto dRow0 = allD0[t * Width];
            auto dRow1 = allD1[t * Width];
            Mul<float, false>(hist0, hist0, dRow0, MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist1, hist1, dRow1, MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist0[64], hist0[64], dRow0[64], MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist1[64], hist1[64], dRow1[64], MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(dRow0, allD0[(t - 1) * Width], dRow0, MASK_PLACEHOLDER, 2, b1);
            Mul<float, false>(dRow1, allD1[(t - 1) * Width], dRow1, MASK_PLACEHOLDER, 2, b1);
            PipeBarrier<PIPE_V>();

            Mul<float, false>(tmp0K, hist0, allK0[t * Width], MASK_PLACEHOLDER, t, cParams);
            Mul<float, false>(tmp1K, hist1, allK1[t * Width], MASK_PLACEHOLDER, t, cParams);
            Mul<float, false>(tmp0Q, hist0, allQ0[t * Width], MASK_PLACEHOLDER, t + 1, cParams);
            Mul<float, false>(tmp1Q, hist1, allQ1[t * Width], MASK_PLACEHOLDER, t + 1, cParams);
            PipeBarrier<PIPE_V>();

            MulAddDst<float, float, false>(tmp0K, hist0[64], allK0[t * Width + 64], MASK_PLACEHOLDER, t, cParams);
            MulAddDst<float, float, false>(tmp1K, hist1[64], allK1[t * Width + 64], MASK_PLACEHOLDER, t, cParams);
            MulAddDst<float, float, false>(tmp0Q, hist0[64], allQ0[t * Width + 64], MASK_PLACEHOLDER, t + 1, cParams);
            MulAddDst<float, float, false>(tmp1Q, hist1[64], allQ1[t * Width + 64], MASK_PLACEHOLDER, t + 1, cParams);
            PipeBarrier<PIPE_V>();

            WholeReduceSum(coeff0[t * CoeffWidth], tmp0K, 64, t, 1, 1, 8);
            WholeReduceSum(coeff1[t * CoeffWidth], tmp1K, 64, t, 1, 1, 8);
            WholeReduceSum(coeff0[t * CoeffWidth + 8], tmp0Q, 64, t + 1, 1, 1, 8);
            WholeReduceSum(coeff1[t * CoeffWidth + 8], tmp1Q, 64, t + 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(64);
        }

        // t = 5 unrolled + OVERLAPPED with Probes & High/Low Split!
        {
            constexpr int32_t t = int32_t(Window) - 1;
            auto dRow0 = allD0[t * Width];
            auto dRow1 = allD1[t * Width];
            Mul<float, false>(hist0, hist0, dRow0, MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist1, hist1, dRow1, MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist0[64], hist0[64], dRow0[64], MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(hist1[64], hist1[64], dRow1[64], MASK_PLACEHOLDER, t, broadcast);
            Mul<float, false>(dRow0, allD0[(t - 1) * Width], dRow0, MASK_PLACEHOLDER, 2, b1);
            Mul<float, false>(dRow1, allD1[(t - 1) * Width], dRow1, MASK_PLACEHOLDER, 2, b1);
            PipeBarrier<PIPE_V>();

            // Slot 1: t=5 Mul + Probes Mul (all 12 rows of allD are now final!)
            const BinaryRepeatParams probeRows(1, 1, 1, 32, 16, 16);
            Mul<float, false>(tmp0K, hist0, allK0[t * Width], MASK_PLACEHOLDER, t, cParams);
            Mul<float, false>(tmp1K, hist1, allK1[t * Width], MASK_PLACEHOLDER, t, cParams);
            Mul<float, false>(tmp0Q, hist0, allQ0[t * Width], MASK_PLACEHOLDER, t + 1, cParams);
            Mul<float, false>(tmp1Q, hist1, allQ1[t * Width], MASK_PLACEHOLDER, t + 1, cParams);
            Mul<float, false>(allProduct, allK, allD, MASK_PLACEHOLDER, 12, probeRows);
            Mul<float, false>(allProduct[Width], allQ, allD, MASK_PLACEHOLDER, 12, probeRows);
            Mul<float, false>(allProduct[64], allK[64], allD[64], MASK_PLACEHOLDER, 12, probeRows);
            Mul<float, false>(allProduct[Width + 64], allQ[64], allD[64], MASK_PLACEHOLDER, 12, probeRows);
            PipeBarrier<PIPE_V>();

            // Slot 2: t=5 MulAddDst + Cast(outProbes, allProduct)
            MulAddDst<float, float, false>(tmp0K, hist0[64], allK0[t * Width + 64], MASK_PLACEHOLDER, t, cParams);
            MulAddDst<float, float, false>(tmp1K, hist1[64], allK1[t * Width + 64], MASK_PLACEHOLDER, t, cParams);
            MulAddDst<float, float, false>(tmp0Q, hist0[64], allQ0[t * Width + 64], MASK_PLACEHOLDER, t + 1, cParams);
            MulAddDst<float, float, false>(tmp1Q, hist1[64], allQ1[t * Width + 64], MASK_PLACEHOLDER, t + 1, cParams);
            Cast<bfloat16_t, float, false>(outProbes, allProduct, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 48, uCastOut);
            PipeBarrier<PIPE_V>();

            // Slot 3: Cast(residualRows, outProbes) BEFORE WholeReduceSum (mask==64), then t=5 WholeReduceSum
            auto residualRows = allProduct[count4];
            Cast<float, bfloat16_t, false>(residualRows, outProbes, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 48,
                                           uCastIn);
            WholeReduceSum(coeff0[t * CoeffWidth], tmp0K, 64, t, 1, 1, 8);
            WholeReduceSum(coeff1[t * CoeffWidth], tmp1K, 64, t, 1, 1, 8);
            WholeReduceSum(coeff0[t * CoeffWidth + 8], tmp0Q, 64, t + 1, 1, 1, 8);
            WholeReduceSum(coeff1[t * CoeffWidth + 8], tmp1Q, 64, t + 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(64);

            // Slot 4: residual Sub + outLow Cast
            Sub<float, false>(residualRows, allProduct, residualRows, MASK_PLACEHOLDER, 48, b1);
            PipeBarrier<PIPE_V>();
            Cast<bfloat16_t, float, false>(outLow, residualRows, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 48, uCastOut);
            PipeBarrier<PIPE_V>();
        }

        if (prepVecProductPending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        prepVecProductPending = true;

        GlobalTensor<bfloat16_t> basis0, basis1;
        basis0.SetGlobalBuffer((__gm__ bfloat16_t*)(ws + uint64_t(baseSlot) * d.windowStride));
        basis1.SetGlobalBuffer((__gm__ bfloat16_t*)(ws + uint64_t(baseSlot + 1) * d.windowStride));
        const DataCopyParams interleave{uint16_t(2 * Window), uint16_t(Width / 16), 0, uint16_t(Width / 16)};
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(basis0, outProbes, interleave);
        DataCopy(basis0[Width], outLow, interleave);
        DataCopy(basis1, outProbes[count2], interleave);
        DataCopy(basis1[Width], outLow[count2], interleave);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        prepMte3VPending = true;
    }

    __aicore__ inline void FinishPairFull(LocalTensor<float> ub, const PairMeta& m, uint32_t baseSlot, uint32_t stage)
    {
        if (finMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            finMte3Mte2Pending = false;
        }
        if (finVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
            finVecMte2Pending = false;
        }
        if (prepVecProductPending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            prepVecProductPending = false;
        }
        EnsureFinHead(ub, m.head);

        constexpr uint32_t count1 = Window * Width;      // 768 = 12 * 64
        constexpr uint32_t count2 = 2 * Window * Width;  // 1536 = 24 * 64
        const uint32_t pitch = d.heads * Width;
        const uint64_t off0 = (uint64_t(m.first0) * d.heads + m.head) * Width;
        const uint64_t off1 = (uint64_t(m.first1) * d.heads + m.head) * Width;
        const uint64_t betaStride = d.heads;
        const uint64_t betaStart0 = uint64_t(m.first0) * betaStride + m.head;
        const uint64_t betaStart1 = uint64_t(m.first1) * betaStride + m.head;
        const uint64_t hpV0 = uint64_t(m.page0) * d.historyPageStride + uint64_t(128 + m.head) * Width;
        const uint64_t hpV1 = uint64_t(m.page1) * d.historyPageStride + uint64_t(128 + m.head) * Width;
        const uint64_t inV0 = uint64_t(m.first0) * Channels + uint64_t(128 + m.head) * Width;
        const uint64_t inV1 = uint64_t(m.first1) * Channels + uint64_t(128 + m.head) * Width;
        const DataCopyParams fromInput{Window, uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};
        const DataCopyParams fromBeta{Window, 1, uint16_t(betaStride / 16 - 1), 0};

        GlobalTensor<float> prod0, prod1;
        prod0.SetGlobalBuffer((__gm__ float*)(ws + uint64_t(baseSlot) * d.windowStride + BasisBytes));
        prod1.SetGlobalBuffer((__gm__ float*)(ws + uint64_t(baseSlot + 1) * d.windowStride + BasisBytes));

        auto allProduct = ub[OFF_ALL_PRODUCT * Width];
        auto rawV = ub[OFF_RAW_V * Width].template ReinterpretCast<bfloat16_t>();
        auto pGate = ub[OFF_P_GATE * Width].template ReinterpretCast<bfloat16_t>();
        auto pBeta = ub[OFF_P_BETA * Width].template ReinterpretCast<bfloat16_t>();
        auto outY = ub[OFF_OUT_Y * Width].template ReinterpretCast<bfloat16_t>();

        // 1. MTE2 burst
        DataCopy(allProduct, prod0, 4 * count1);
        DataCopy(allProduct[4 * count1], prod1, 4 * count1);
        LoadHistory3Hot(rawV, hpV0 + uint64_t(m.hs0) * d.historyRowStride);
        DataCopy(rawV[3 * Width], qkv[inV0], fromInput);
        LoadHistory3Hot(rawV[9 * Width], hpV1 + uint64_t(m.hs1) * d.historyRowStride);
        DataCopy(rawV[12 * Width], qkv[inV1], fromInput);
        LoadRows(pGate, gate[off0], Window, pitch);
        LoadRows(pGate[count1], gate[off1], Window, pitch);
        DataCopy(pBeta, rawBeta[betaStart0 & ~uint64_t(15)], fromBeta);
        DataCopy(pBeta[Window * 16], rawBeta[betaStart1 & ~uint64_t(15)], fromBeta);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // 2. Overlap V history writeback on MTE3
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        StoreHistoryHot(hpV0, rawV[Width], Window + 2);
        StoreHistoryHot(hpV1, rawV[10 * Width], Window + 2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        finMte3Mte2Pending = true;

        auto convRows = ub[OFF_CONV_ROWS * Width];
        auto convSum = ub[OFF_CONV_SUM * Width];
        auto convAct = ub[OFF_CONV_ACT * Width];
        auto tapsV = ub[OFF_TAPS_V * Width];
        auto allQ = ub[OFF_ALL_Q * Width];
        auto allK = ub[OFF_ALL_K * Width];
        auto allD = ub[OFF_ALL_D * Width];
        auto expandedCoeff = ub[OFF_HISTORY * Width];
        auto expandedBeta = ub[OFF_TMP * Width];
        auto us = ub[OFF_US * Width];
        auto gammaBuf = ub[OFF_GAMMA * Width];
        auto scales = ub[OFF_SCALES * Width];
        auto tmp = ub[OFF_TMP * Width];

        const UnaryRepeatParams u1(1, 1, 8, 8);
        const UnaryRepeatParams uCastIn(1, 1, 8, 4);
        const UnaryRepeatParams uCastOut(1, 1, 4, 8);
        const BinaryRepeatParams b1(1, 1, 1, 8, 8, 8);
        const BinaryRepeatParams byTap(1, 1, 1, 16, 16, 0);

        // 3. Explicit-sync wide-vector compute (overlap V-conv/SiLU with Gate+Beta Sigmoid + Fold!)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        SetVectorMask<float>(64);

        Cast<float, bfloat16_t, false>(convRows, rawV, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 36, uCastIn);
        Cast<float, bfloat16_t, false>(allD, pGate, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 24, uCastIn);
        Cast<float, bfloat16_t, false>(allD[count2], pBeta, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 3, uCastIn);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        finVecMte2Pending = true;
        if (zeroTailPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            zeroTailPending = false;
        }
        PipeBarrier<PIPE_V>();

        // Tap 0 + Gate/Beta Muls(-1)
        Mul<float, false>(convSum, convRows, tapsV, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[count1], convRows[9 * Width], tapsV, MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[64], convRows[64], tapsV[64], MASK_PLACEHOLDER, Window, byTap);
        Mul<float, false>(convSum[count1 + 64], convRows[9 * Width + 64], tapsV[64], MASK_PLACEHOLDER, Window, byTap);
        Muls<float, false>(allD, allD, -1.f, MASK_PLACEHOLDER, 27, u1);
        PipeBarrier<PIPE_V>();

        // Tap 1 + Gate/Beta Exp
        MulAddDst<float, float, false>(convSum, convRows[Width], tapsV[Width], MASK_PLACEHOLDER, Window, byTap);
        MulAddDst<float, float, false>(convSum[count1], convRows[10 * Width], tapsV[Width], MASK_PLACEHOLDER, Window,
                                       byTap);
        MulAddDst<float, float, false>(convSum[64], convRows[Width + 64], tapsV[Width + 64], MASK_PLACEHOLDER, Window,
                                       byTap);
        MulAddDst<float, float, false>(convSum[count1 + 64], convRows[10 * Width + 64], tapsV[Width + 64],
                                       MASK_PLACEHOLDER, Window, byTap);
        Exp<float, false>(allD, allD, MASK_PLACEHOLDER, 27, u1);
        PipeBarrier<PIPE_V>();

        // Tap 2 + Gate/Beta Adds(1)
        MulAddDst<float, float, false>(convSum, convRows[2 * Width], tapsV[2 * Width], MASK_PLACEHOLDER, Window, byTap);
        MulAddDst<float, float, false>(convSum[count1], convRows[11 * Width], tapsV[2 * Width], MASK_PLACEHOLDER,
                                       Window, byTap);
        MulAddDst<float, float, false>(convSum[64], convRows[2 * Width + 64], tapsV[2 * Width + 64], MASK_PLACEHOLDER,
                                       Window, byTap);
        MulAddDst<float, float, false>(convSum[count1 + 64], convRows[11 * Width + 64], tapsV[2 * Width + 64],
                                       MASK_PLACEHOLDER, Window, byTap);
        Adds<float, false>(allD, allD, 1.f, MASK_PLACEHOLDER, 27, u1);
        PipeBarrier<PIPE_V>();

        // Tap 3 + Gate/Beta FP32 Div
        auto ones64 = ub[OFF_BF_ZERO * Width + 64];
        MulAddDst<float, float, false>(convSum, convRows[3 * Width], tapsV[3 * Width], MASK_PLACEHOLDER, Window, byTap);
        MulAddDst<float, float, false>(convSum[count1], convRows[12 * Width], tapsV[3 * Width], MASK_PLACEHOLDER,
                                       Window, byTap);
        MulAddDst<float, float, false>(convSum[64], convRows[3 * Width + 64], tapsV[3 * Width + 64], MASK_PLACEHOLDER,
                                       Window, byTap);
        MulAddDst<float, float, false>(convSum[count1 + 64], convRows[12 * Width + 64], tapsV[3 * Width + 64],
                                       MASK_PLACEHOLDER, Window, byTap);
        Div<float, false>(allD, ones64, allD, MASK_PLACEHOLDER, 27, BinaryRepeatParams(1, 1, 1, 8, 0, 8));
        PipeBarrier<PIPE_V>();

        // V SiLU overlapped with Fold + Brcb!
        const BinaryRepeatParams foldK(1, 1, 1, 64, 64, 64), foldQ(1, 1, 1, 16, 64, 64);
        Muls<float, false>(convAct, convSum, -1.f, MASK_PLACEHOLDER, 24, u1);
        Add<float, false>(allProduct, allProduct, allProduct[Width], MASK_PLACEHOLDER, 12, foldK);
        Add<float, false>(allProduct[64], allProduct[64], allProduct[Width + 64], MASK_PLACEHOLDER, 12, foldK);
        Add<float, false>(allQ, allProduct[2 * Width], allProduct[3 * Width], MASK_PLACEHOLDER, 12, foldQ);
        Add<float, false>(allQ[64], allProduct[2 * Width + 64], allProduct[3 * Width + 64], MASK_PLACEHOLDER, 12,
                          foldQ);
        PipeBarrier<PIPE_V>();

        // Overlap allD = sigmoid(gate) * gamma during idle V-SiLU Exp slot!
        const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
        Exp<float, false>(convAct, convAct, MASK_PLACEHOLDER, 24, u1);
        Mul<float, false>(allD, allD, gammaBuf, MASK_PLACEHOLDER, 12, broadcast);
        Mul<float, false>(allD[64], allD[64], gammaBuf[64], MASK_PLACEHOLDER, 12, broadcast);
        PipeBarrier<PIPE_V>();
        Adds<float, false>(convAct, convAct, 1.f, MASK_PLACEHOLDER, 24, u1);
        PipeBarrier<PIPE_V>();
        Div<float, false>(convAct, convSum, convAct, MASK_PLACEHOLDER, 24, b1);
        PipeBarrier<PIPE_V>();
        if (finMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            finMte3VPending = false;
        }
        Cast<bfloat16_t, float, false>(outY, convAct, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 24, uCastOut);
        auto coeff0 = ub[OFF_COEFF_RING * Width + (stage * TasksPerStep) * Window * CoeffWidth];
        auto coeff1 = ub[OFF_COEFF_RING * Width + (stage * TasksPerStep + 1) * Window * CoeffWidth];
        Brcb(expandedCoeff, coeff0, 2 * Window, {1, 8});
        Brcb(expandedCoeff[count1], coeff1, 2 * Window, {1, 8});
        Brcb(expandedBeta, allD[count2], 4 * Window, {1, 8});
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);
        Cast<float, bfloat16_t, false>(allK, outY, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 24, uCastIn);
        PipeBarrier<PIPE_V>();

        // 6-step Forward Substitution: 2-way Sub, 2-way Mul, 8-way MulAddDst -> ONLY 3 BAR.V per j!
        auto prodBuf0 = allProduct, prodBuf1 = allProduct[4 * count1];
        auto allQ0 = allQ, allQ1 = allQ[count1];
        auto allK0 = allK, allK1 = allK[count1];
        auto us0 = us, us1 = us[count1];
        auto expC0 = expandedCoeff, expC1 = expandedCoeff[count1];
        const BinaryRepeatParams factor(1, 1, 0, 8, 8, 0);
        const BinaryRepeatParams updateK(1, 1, 0, 64, 0, 16), updateQ(1, 1, 0, 16, 0, 16);
        const uint32_t bMask0 = uint32_t(betaStart0 & 15);
        const uint32_t bMask1 = uint32_t(betaStart1 & 15);
        for (int32_t j = 0; j < int32_t(Window); ++j) {
            auto u0 = us0[j * Width];
            auto u1 = us1[j * Width];
            Sub<float, false>(u0, allK0[j * Width], prodBuf0[4 * j * Width], MASK_PLACEHOLDER, 2, b1);
            Sub<float, false>(u1, allK1[j * Width], prodBuf1[4 * j * Width], MASK_PLACEHOLDER, 2, b1);
            PipeBarrier<PIPE_V>();
            Mul<float, false>(u0, u0, expandedBeta[8 * (16 * j + bMask0)], MASK_PLACEHOLDER, 2, factor);
            Mul<float, false>(u1, u1, expandedBeta[8 * (Window * 16 + 16 * j + bMask1)], MASK_PLACEHOLDER, 2, factor);
            PipeBarrier<PIPE_V>();
            MulAddDst<float, float, false>(allQ0[j * Width], u0, expC0[8 * (j * CoeffWidth + 8 + j)], MASK_PLACEHOLDER,
                                           Window - j, updateQ);
            MulAddDst<float, float, false>(allQ1[j * Width], u1, expC1[8 * (j * CoeffWidth + 8 + j)], MASK_PLACEHOLDER,
                                           Window - j, updateQ);
            MulAddDst<float, float, false>(allQ0[j * Width + 64], u0[64], expC0[8 * (j * CoeffWidth + 8 + j)],
                                           MASK_PLACEHOLDER, Window - j, updateQ);
            MulAddDst<float, float, false>(allQ1[j * Width + 64], u1[64], expC1[8 * (j * CoeffWidth + 8 + j)],
                                           MASK_PLACEHOLDER, Window - j, updateQ);
            if (j + 1 < int32_t(Window)) {
                MulAddDst<float, float, false>(prodBuf0[(j + 1) * 4 * Width], u0, expC0[8 * ((j + 1) * CoeffWidth + j)],
                                               MASK_PLACEHOLDER, Window - j - 1, updateK);
                MulAddDst<float, float, false>(prodBuf1[(j + 1) * 4 * Width], u1, expC1[8 * ((j + 1) * CoeffWidth + j)],
                                               MASK_PLACEHOLDER, Window - j - 1, updateK);
                MulAddDst<float, float, false>(prodBuf0[(j + 1) * 4 * Width + 64], u0[64],
                                               expC0[8 * ((j + 1) * CoeffWidth + j)], MASK_PLACEHOLDER, Window - j - 1,
                                               updateK);
                MulAddDst<float, float, false>(prodBuf1[(j + 1) * 4 * Width + 64], u1[64],
                                               expC1[8 * ((j + 1) * CoeffWidth + j)], MASK_PLACEHOLDER, Window - j - 1,
                                               updateK);
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        const uint64_t corrHeadOff = uint64_t(m.head) * d.corrStrideH;
        StoreCorrHot(uint64_t(m.req0) * d.corrStrideR + corrHeadOff, us0, Window);
        StoreCorrHot(uint64_t(m.req1) * d.corrStrideR + corrHeadOff, us1, Window);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        prepVecProductPending = true;

        // BF16 round + RMSNorm + fused (gamma * gate) + Cast
        Cast<bfloat16_t, float, false>(outY, allQ, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 24, uCastOut);
        PipeBarrier<PIPE_V>();
        Cast<float, bfloat16_t, false>(allQ, outY, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 24, uCastIn);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(tmp, allQ, allQ, MASK_PLACEHOLDER, 24, b1);
        PipeBarrier<PIPE_V>();
        Add<float, false>(tmp, tmp, tmp[64], MASK_PLACEHOLDER, 12, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, tmp, 64, 12, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.f / Width, 12);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, d.eps, 12);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, scales, 12);
        PipeBarrier<PIPE_V>();
        Div(scales, ones64, scales, 12);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, scales, 2, {1, 8});
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(64);
        const BinaryRepeatParams byRow(1, 1, 0, 16, 16, 1);
        Mul<float, false>(allQ, allQ, tmp, MASK_PLACEHOLDER, 12, byRow);
        Mul<float, false>(allQ[64], allQ[64], tmp, MASK_PLACEHOLDER, 12, byRow);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(allQ, allQ, allD, MASK_PLACEHOLDER, 24, b1);
        PipeBarrier<PIPE_V>();
        Cast<bfloat16_t, float, false>(outY, allQ, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 24, uCastOut);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        StoreRows(y[off0], outY, Window, pitch);
        StoreRows(y[off1], outY[count1], Window, pitch);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        finMte3VPending = true;
    }

    __aicore__ __attribute__((noinline)) void PrepareOne(uint32_t idx, uint32_t slot, uint32_t coeffIdx)
    {
        auto ub = memory.Get<float>();
        const uint32_t head = idx / d.batch, req = idx % d.batch;
        const int32_t first = starts.GetValue(req), len = starts.GetValue(req + 1) - first, page = pages.GetValue(req);
        if (first < 0 || len <= 0 || uint32_t(first + len) > d.tokens || len > Window || page <= 0 ||
            uint32_t(page) >= d.slots)
            return;

        if (prepMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            prepMte3Mte2Pending = false;
        }
        if (prepMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            prepMte3VPending = false;
        }
        if (prepVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            prepVecMte2Pending = false;
        }
        EnsurePrepHead(ub, head);

        const int32_t accCount = accepted.GetValue(req);
        const uint32_t histStart = accCount <= 1 ? 0 : (accCount >= 6 ? 5 : uint32_t(accCount - 1));
        const uint32_t count = uint32_t(len) * Width, pitch = d.heads * Width;
        const uint64_t offset = (uint64_t(first) * d.heads + head) * Width;
        const uint64_t kgBase = uint64_t(req) * d.kgStrideR + uint64_t(head) * d.kgStrideH;
        const uint64_t nkBase = uint64_t(req) * d.nkStrideR + uint64_t(head) * d.nkStrideH;
        const uint64_t dcBase = uint64_t(req) * d.decayStrideR + uint64_t(head) * d.decayStrideH;
        const uint64_t hpQ = uint64_t(page) * d.historyPageStride + uint64_t(head) * Width;
        const uint64_t hpK = uint64_t(page) * d.historyPageStride + uint64_t(64 + head) * Width;
        const uint64_t inQ = uint64_t(first) * Channels + uint64_t(head) * Width;
        const uint64_t inK = uint64_t(first) * Channels + uint64_t(64 + head) * Width;
        const DataCopyParams fromInput{uint16_t(len), uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};

        auto rawQ = ub[OFF_RAW_Q * Width].template ReinterpretCast<bfloat16_t>();
        auto rawK = ub[OFF_RAW_K * Width].template ReinterpretCast<bfloat16_t>();
        auto pD = ub[OFF_P_D * Width].template ReinterpretCast<bfloat16_t>();
        auto outQ = ub[OFF_OUT_Q * Width].template ReinterpretCast<bfloat16_t>();
        auto outKg = ub[OFF_OUT_KG * Width].template ReinterpretCast<bfloat16_t>();
        auto outD = ub[OFF_OUT_D * Width].template ReinterpretCast<bfloat16_t>();
        auto outProbes = ub[OFF_OUT_PROBES * Width].template ReinterpretCast<bfloat16_t>();
        auto outLow = ub[OFF_OUT_LOW * Width].template ReinterpretCast<bfloat16_t>();

        LoadHistory3(rawQ, (2 * OFF_RAW_Q) * Width, hpQ + uint64_t(histStart) * d.historyRowStride);
        DataCopy(rawQ[3 * Width], qkv[inQ], fromInput);
        LoadHistory3(rawK, (2 * OFF_RAW_K) * Width, hpK + uint64_t(histStart) * d.historyRowStride);
        DataCopy(rawK[3 * Width], qkv[inK], fromInput);
        LoadRows(pD, raw[offset], uint16_t(len), pitch);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        StoreHistory(hpQ, rawQ[Width], (2 * OFF_RAW_Q + 1) * Width, uint16_t(2 + len));
        StoreHistory(hpK, rawK[Width], (2 * OFF_RAW_K + 1) * Width, uint16_t(2 + len));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        prepMte3Mte2Pending = true;

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto convRows = ub[OFF_CONV_ROWS * Width];
        auto convSum = ub[OFF_CONV_SUM * Width];
        auto convAct = ub[OFF_CONV_ACT * Width];
        auto tapsQ = ub[OFF_TAPS_Q * Width];
        auto tapsK = ub[OFF_TAPS_K * Width];
        const BinaryRepeatParams byTap(1, 1, 1, 16, 16, 0);
        auto rowsQ = convRows, rowsK = convRows[9 * Width];
        Cast(rowsQ, rawQ, RoundMode::CAST_NONE, (3 + len) * Width);
        Cast(rowsK, rawK, RoundMode::CAST_NONE, (3 + len) * Width);
        PipeBarrier<PIPE_V>();
        auto sumQ = convSum, sumK = convSum[count];
        for (uint32_t half = 0; half < Width; half += 64) {
            Mul(sumQ[half], rowsQ[half], tapsQ[half], 64, len, byTap);
            Mul(sumK[half], rowsK[half], tapsK[half], 64, len, byTap);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < 4; ++i) {
            for (uint32_t half = 0; half < Width; half += 64) {
                MulAddDst(sumQ[half], rowsQ[i * Width + half], tapsQ[i * Width + half], 64, len, byTap);
                MulAddDst(sumK[half], rowsK[i * Width + half], tapsK[i * Width + half], 64, len, byTap);
            }
            PipeBarrier<PIPE_V>();
        }
        Muls(convAct, convSum, -1.f, 2 * count);
        PipeBarrier<PIPE_V>();
        Exp(convAct, convAct, 2 * count);
        PipeBarrier<PIPE_V>();
        Adds(convAct, convAct, 1.f, 2 * count);
        PipeBarrier<PIPE_V>();
        Div(convAct, convSum, convAct, 2 * count);
        PipeBarrier<PIPE_V>();
        Cast(outQ, convAct, RoundMode::CAST_RINT, count);
        Cast(outKg, convAct[count], RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreKg(kgBase, outKg, (2 * OFF_OUT_KG) * Width, uint16_t(len));

        auto allQ = ub[OFF_ALL_Q * Width];
        auto allK = ub[OFF_ALL_K * Width];
        auto allD = ub[OFF_ALL_D * Width];
        auto biasBuf = ub[OFF_BIAS * Width];
        auto history = ub[OFF_HISTORY * Width];
        auto allProduct = ub[OFF_ALL_PRODUCT * Width];

        Cast(allQ, outQ, RoundMode::CAST_NONE, count);
        Cast(allK, outKg, RoundMode::CAST_NONE, count);
        Cast(allD, pD, RoundMode::CAST_NONE, count);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        prepVecMte2Pending = true;
        PipeBarrier<PIPE_V>();
        NormalizeRowsSingle(ub, allQ, len, 0.08838834764831845f);
        NormalizeRowsSingle(ub, allK, len, 1.f);

        const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
        for (uint32_t part = 0; part < Width; part += 64)
            Add(allD[part], allD[part], biasBuf[part], 64, len, broadcast);
        PipeBarrier<PIPE_V>();
        Muls(allD, allD, -cachedAlpha, count);
        PipeBarrier<PIPE_V>();
        Exp(allD, allD, count);
        PipeBarrier<PIPE_V>();
        Adds(allD, allD, 1.f, count);
        PipeBarrier<PIPE_V>();
        auto ones64 = ub[OFF_BF_ZERO * Width + 64];
        Div(allD, ones64, allD, 64, uint8_t(2 * len), BinaryRepeatParams(1, 1, 1, 8, 0, 8));
        PipeBarrier<PIPE_V>();
        Muls(allD, allD, d.lower, count);
        PipeBarrier<PIPE_V>();
        Exp(allD, allD, count);
        PipeBarrier<PIPE_V>();

        Cast(outQ, allK, RoundMode::CAST_RINT, count);
        Cast(outD, allD, RoundMode::CAST_RINT, count);
        Adds(history, allK, 0.f, count);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        StoreCacheK(nkBase, outQ, (2 * OFF_OUT_Q) * Width, uint16_t(len));
        StoreCacheD(dcBase, outD, (2 * OFF_OUT_D) * Width, uint16_t(len));

        auto coeff = ub[OFF_COEFF_RING * Width + coeffIdx * Window * CoeffWidth];
        auto tmp = ub[OFF_TMP * Width];
        const BinaryRepeatParams cParams(1, 1, 1, 8, 16, 0);
        for (int32_t t = 0; t < len; ++t) {
            auto decayRow = allD[t * Width];
            if (t > 0) {
                Mul(history, history, decayRow, 64, t, broadcast);
                Mul(history[64], history[64], decayRow[64], 64, t, broadcast);
                Mul(decayRow, allD[(t - 1) * Width], decayRow, Width);
                PipeBarrier<PIPE_V>();
                Mul(tmp, history, allK[t * Width], 64, t, cParams);
                PipeBarrier<PIPE_V>();
                MulAddDst(tmp, history[64], allK[t * Width + 64], 64, t, cParams);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(coeff[t * CoeffWidth], tmp, 64, t, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            Mul(tmp, history, allQ[t * Width], 64, t + 1, cParams);
            PipeBarrier<PIPE_V>();
            MulAddDst(tmp, history[64], allQ[t * Width + 64], 64, t + 1, cParams);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(coeff[t * CoeffWidth + 8], tmp, 64, t + 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        const BinaryRepeatParams probeRows(1, 1, 1, 32, 16, 16);
        for (uint32_t half = 0; half < Width; half += 64) {
            Mul(allProduct[half], allK[half], allD[half], 64, len, probeRows);
            Mul(allProduct[Width + half], allQ[half], allD[half], 64, len, probeRows);
        }
        PipeBarrier<PIPE_V>();
        auto residualRows = allProduct[2 * Window * Width];
        Cast(outProbes, allProduct, RoundMode::CAST_RINT, 2 * count);
        PipeBarrier<PIPE_V>();
        Cast(residualRows, outProbes, RoundMode::CAST_NONE, 2 * count);
        PipeBarrier<PIPE_V>();
        Sub(residualRows, allProduct, residualRows, 2 * count);
        PipeBarrier<PIPE_V>();
        Cast(outLow, residualRows, RoundMode::CAST_RINT, 2 * count);
        PipeBarrier<PIPE_V>();

        if (prepVecProductPending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        prepVecProductPending = true;

        GlobalTensor<bfloat16_t> basis;
        basis.SetGlobalBuffer((__gm__ bfloat16_t*)(ws + uint64_t(slot) * d.windowStride));
        const DataCopyParams interleave{uint16_t(2 * len), uint16_t(Width / 16), 0, uint16_t(Width / 16)};
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(basis, outProbes, interleave);
        DataCopy(basis[Width], outLow, interleave);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        prepMte3VPending = true;
    }

    __aicore__ __attribute__((noinline)) void FinishOne(uint32_t idx, uint32_t slot, uint32_t coeffIdx)
    {
        auto ub = memory.Get<float>();
        const uint32_t head = idx / d.batch, req = idx % d.batch;
        const int32_t first = starts.GetValue(req), len = starts.GetValue(req + 1) - first, page = pages.GetValue(req);
        if (first < 0 || len <= 0 || uint32_t(first + len) > d.tokens || len > Window) return;
        if (page <= 0 || uint32_t(page) >= d.slots) {
            auto bfZero = ub[OFF_BF_ZERO * Width].template ReinterpretCast<bfloat16_t>();
            for (int32_t t = 0; t < len; ++t)
                DataCopy(y[(uint64_t(first + t) * d.heads + head) * Width], bfZero, Width);
            return;
        }

        if (finMte3Mte2Pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            finMte3Mte2Pending = false;
        }
        if (finMte3VPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            finMte3VPending = false;
        }
        if (finVecMte2Pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
            finVecMte2Pending = false;
        }
        if (prepVecProductPending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            prepVecProductPending = false;
        }
        if (zeroTailPending) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            zeroTailPending = false;
        }
        EnsureFinHead(ub, head);

        const int32_t accCount = accepted.GetValue(req);
        const uint32_t histStart = accCount <= 1 ? 0 : (accCount >= 6 ? 5 : uint32_t(accCount - 1));
        const uint32_t count = uint32_t(len) * Width, pitch = d.heads * Width;
        const uint64_t offset = (uint64_t(first) * d.heads + head) * Width;
        const uint64_t corrBase = uint64_t(req) * d.corrStrideR + uint64_t(head) * d.corrStrideH;
        const uint64_t betaStride = d.heads;
        const uint64_t betaStart = uint64_t(first) * betaStride + head;
        const uint64_t hpV = uint64_t(page) * d.historyPageStride + uint64_t(128 + head) * Width;
        const uint64_t inV = uint64_t(first) * Channels + uint64_t(128 + head) * Width;
        const DataCopyParams fromInput{uint16_t(len), uint16_t(Width / 16), uint16_t((Channels - Width) / 16), 0};

        GlobalTensor<float> product;
        product.SetGlobalBuffer((__gm__ float*)(ws + uint64_t(slot) * d.windowStride + BasisBytes));

        auto allProduct = ub[OFF_ALL_PRODUCT * Width];
        auto rawV = ub[OFF_RAW_V * Width].template ReinterpretCast<bfloat16_t>();
        auto pGate = ub[OFF_P_GATE * Width].template ReinterpretCast<bfloat16_t>();
        auto pBeta = ub[OFF_P_BETA * Width].template ReinterpretCast<bfloat16_t>();
        auto outY = ub[OFF_OUT_Y * Width].template ReinterpretCast<bfloat16_t>();

        DataCopy(allProduct, product, 4 * count);
        LoadHistory3(rawV, (2 * OFF_RAW_V) * Width, hpV + uint64_t(histStart) * d.historyRowStride);
        DataCopy(rawV[3 * Width], qkv[inV], fromInput);
        LoadRows(pGate, gate[offset], uint16_t(len), pitch);
        DataCopy(pBeta, rawBeta[betaStart & ~uint64_t(15)],
                 DataCopyParams{uint16_t(len), 1, uint16_t(betaStride / 16 - 1), 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        StoreHistory(hpV, rawV[Width], (2 * OFF_RAW_V + 1) * Width, uint16_t(2 + len));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        finMte3Mte2Pending = true;

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        auto convRows = ub[OFF_CONV_ROWS * Width];
        auto convSum = ub[OFF_CONV_SUM * Width];
        auto convAct = ub[OFF_CONV_ACT * Width];
        auto tapsV = ub[OFF_TAPS_V * Width];
        auto allQ = ub[OFF_ALL_Q * Width];
        auto allK = ub[OFF_ALL_K * Width];
        auto allD = ub[OFF_ALL_D * Width];
        auto expandedCoeff = ub[OFF_HISTORY * Width];
        auto expandedBeta = ub[OFF_TMP * Width];
        auto us = ub[OFF_US * Width];
        auto gammaBuf = ub[OFF_GAMMA * Width];
        const BinaryRepeatParams byTap(1, 1, 1, 16, 16, 0);

        Cast(convRows, rawV, RoundMode::CAST_NONE, (3 + len) * Width);
        PipeBarrier<PIPE_V>();
        for (uint32_t half = 0; half < Width; half += 64)
            Mul(convSum[half], convRows[half], tapsV[half], 64, len, byTap);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < 4; ++i) {
            for (uint32_t half = 0; half < Width; half += 64)
                MulAddDst(convSum[half], convRows[i * Width + half], tapsV[i * Width + half], 64, len, byTap);
            PipeBarrier<PIPE_V>();
        }
        Muls(convAct, convSum, -1.f, count);
        PipeBarrier<PIPE_V>();
        Exp(convAct, convAct, count);
        PipeBarrier<PIPE_V>();
        Adds(convAct, convAct, 1.f, count);
        PipeBarrier<PIPE_V>();
        Div(convAct, convSum, convAct, count);
        PipeBarrier<PIPE_V>();
        Cast(outY, convAct, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(allK, outY, RoundMode::CAST_NONE, count);
        Cast(allD, pGate, RoundMode::CAST_NONE, count);
        Cast(allD[count], pBeta, RoundMode::CAST_NONE, uint32_t(len) * 16);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        finVecMte2Pending = true;
        PipeBarrier<PIPE_V>();
        const uint32_t gateCount = count + uint32_t(len) * 16;
        Muls(allD, allD, -1.f, gateCount);
        PipeBarrier<PIPE_V>();
        Exp(allD, allD, gateCount);
        PipeBarrier<PIPE_V>();
        Adds(allD, allD, 1.f, gateCount);
        PipeBarrier<PIPE_V>();
        Duplicate(expandedBeta, 1.f, gateCount);
        PipeBarrier<PIPE_V>();
        Div(allD, expandedBeta, allD, gateCount);
        PipeBarrier<PIPE_V>();

        auto coeff = ub[OFF_COEFF_RING * Width + coeffIdx * Window * CoeffWidth];
        Brcb(expandedCoeff, coeff, 2 * len, {1, 8});
        Brcb(expandedBeta, allD[count], 2 * len, {1, 8});
        const BinaryRepeatParams factor(1, 1, 0, 8, 8, 0);
        const BinaryRepeatParams foldK(1, 1, 1, 64, 64, 64), foldQ(1, 1, 1, 16, 64, 64);
        const BinaryRepeatParams updateK(1, 1, 0, 64, 0, 16), updateQ(1, 1, 0, 16, 0, 16);
        for (uint32_t half = 0; half < Width; half += 64) {
            Add(allProduct[half], allProduct[half], allProduct[Width + half], 64, len, foldK);
            Add(allQ[half], allProduct[2 * Width + half], allProduct[3 * Width + half], 64, len, foldQ);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t bMask = uint32_t(betaStart & 15);
        for (int32_t j = 0; j < len; ++j) {
            auto uRow = us[j * Width];
            Sub(uRow, allK[j * Width], allProduct[4 * j * Width], Width);
            PipeBarrier<PIPE_V>();
            Mul(uRow, uRow, expandedBeta[8 * (16 * j + bMask)], 64, 2, factor);
            PipeBarrier<PIPE_V>();
            for (uint32_t half = 0; half < Width; half += 64) {
                MulAddDst(allQ[j * Width + half], uRow[half], expandedCoeff[8 * (j * CoeffWidth + 8 + j)], 64, len - j,
                          updateQ);
                if (j + 1 < len) {
                    MulAddDst(allProduct[(j + 1) * 4 * Width + half], uRow[half],
                              expandedCoeff[8 * ((j + 1) * CoeffWidth + j)], 64, len - j - 1, updateK);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        StoreCorr(corrBase, us, OFF_US * Width, uint16_t(len));
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        prepVecProductPending = true;

        Cast(outY, allQ, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(allQ, outY, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        RmsNormRowsSingle(ub, allQ, len, d.eps);
        const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
        for (uint32_t part = 0; part < Width; part += 64)
            Mul(allQ[part], allQ[part], gammaBuf[part], 64, len, broadcast);
        PipeBarrier<PIPE_V>();
        Mul(allQ, allQ, allD, count);
        PipeBarrier<PIPE_V>();
        Cast(outY, allQ, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        StoreRows(y[offset], outY, uint16_t(len), pitch);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        finMte3VPending = true;
    }

    __aicore__ inline void NormalizeRowsSingle(LocalTensor<float> ub, LocalTensor<float> rows, int32_t len, float scale)
    {
        auto tmp = ub[OFF_TMP * Width];
        auto scales = ub[OFF_SCALES * Width];
        auto mask = ub[OFF_NORM_MASK * Width].template ReinterpretCast<uint8_t>();
        Mul(tmp, rows, rows, len * Width);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[64], 64, len, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, tmp, 64, len, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Compares(mask, scales, 0.f, CMPMODE::GT, 64);
        PipeBarrier<PIPE_V>();
        Select(tmp, mask, scales, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, tmp, len);
        PipeBarrier<PIPE_V>();
        Div(scales, ub[OFF_BF_ZERO * Width + 64], scales, len);
        PipeBarrier<PIPE_V>();
        if (scale != 1.f) {
            Muls(scales, scales, scale, len);
            PipeBarrier<PIPE_V>();
        }
        Brcb(tmp, scales, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams byRow(1, 1, 0, 16, 16, 1);
        Mul(rows, rows, tmp, 64, len, byRow);
        Mul(rows[64], rows[64], tmp, 64, len, byRow);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RmsNormRowsSingle(LocalTensor<float> ub, LocalTensor<float> rows, int32_t len, float eps)
    {
        auto tmp = ub[OFF_TMP * Width];
        auto scales = ub[OFF_SCALES * Width];
        Mul(tmp, rows, rows, len * Width);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[64], 64, len, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, tmp, 64, len, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.f / Width, len);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, eps, len);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, scales, len);
        PipeBarrier<PIPE_V>();
        Div(scales, ub[OFF_BF_ZERO * Width + 64], scales, len);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, scales, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams byRow(1, 1, 0, 16, 16, 1);
        Mul(rows, rows, tmp, 64, len, byRow);
        Mul(rows[64], rows[64], tmp, 64, len, byRow);
        PipeBarrier<PIPE_V>();
    }

    FiGlmKdaPdVerifyTiling d;
    GM_ADDR ws;
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    GlobalTensor<bfloat16_t> qkv, raw, gate, rawBeta, weights, cache, kg, cacheD, cacheK, y;
    GlobalTensor<float> a, bias, gamma, corr;
    GlobalTensor<int32_t> starts, pages, accepted;
    uint32_t cachedHeadPrep, cachedHeadFin;
    float cachedAlpha;
    uint64_t historySkip, kgSkip;
    uint32_t histGapBytes, corrGapBytes, kgGapBytes, dcGapBytes, nkGapBytes;
    bool histFast, corrFast, kgFast, dcFast, nkFast, allPad32;
    bool prepMte3Mte2Pending, prepMte3VPending, prepVecMte2Pending;
    bool finMte3Mte2Pending, finMte3VPending, finVecMte2Pending;
    bool prepVecProductPending, zeroTailPending;
};
}  // namespace glm_pd
