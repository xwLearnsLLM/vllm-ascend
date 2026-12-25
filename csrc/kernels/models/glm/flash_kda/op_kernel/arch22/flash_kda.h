// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Complete Arch22 (DAV_2201) C32 pipeline 鈥?active routes only:
// H4Dense, H8Dense, H4DenseTail, H8DenseTail, H4Persistent, H8Persistent.
#pragma once
#define FLASH_KDA_C32_DEVICE 1
#include "flash_kda_common.h"
#include "flash_kda_matmul.h"
#include "flash_kda_vec.h"

namespace KdaForward::Arch22::Chunk32::CoreH4CubeCorr {
using TailLayout = FlashKdaC32Tail::Layout<4, 1, 13494784>;
using TailMemory = NativeTail::Memory<TailLayout>;
constexpr uint32_t PcSlots = NativeSlots16Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Free(aiv, slot, index));
}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Factor(aiv, slot, index));
}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Solve(aiv, slot, index));
}

constexpr uint32_t Bands = 2, Columns = 128 / Bands;
constexpr uint32_t Heads = 4, Tasks = 4, ConsumerCount = Heads * Bands;
constexpr uint32_t HeadBytes = PcSlots * (RecordBytes + PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h)
{
    return uint64_t(h) * HeadBytes;
}
__aicore__ inline uint64_t Flags(uint32_t h)
{
    return Scratch(h) + uint64_t(h) * Bands * RecordBytes;
}
__aicore__ inline uint64_t GammaFlags(uint32_t h)
{
    return Flags(h) + uint64_t(h) * Bands * NativeSlots16Layout::FlagsPerHeadBand;
}
__aicore__ inline uint64_t Identity(uint32_t h)
{
    return GammaFlags(h) + uint64_t(h) * PcSlots * 128;
}
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, reserved;
};
__aicore__ inline void Initialize(GM_ADDR workspace, uint32_t heads, uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

#if defined(__DAV_C220_VEC__)
    const uint32_t group = Repair::Group(), lane = AscendC::GetSubBlockIdx();
    if (group >= ProducerCount) {
        const uint32_t consumer = group - ProducerCount, head = NativeH4CubeSchedule::Head(consumer, Bands),
                       band = NativeH4CubeSchedule::Band(consumer, Bands);
        GM_ADDR flags = workspace + Flags(heads);
        for (uint32_t slot = 0; slot < PcSlots; ++slot) {
            AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * consumer + lane),
                                                  0);
            if (band == 0) {
                AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
            }
        }
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 16 * KiB);
        auto zero = ub.Get<bfloat16_t>();
        AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 64 * Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;
        state.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(heads) + consumer * RecordBytes + State));
        AscendC::DataCopy(state[lane * 64 * Columns], zero, 64 * Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if (group == 0) {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 16 * KiB);
        auto zero = ub.Get<bfloat16_t>();
        AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(heads)));
        AscendC::DataCopy(gm[lane * 8192], zero, 8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if (lane == 0) {
            AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 1024);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for (uint32_t i = 0; i < 32; ++i) zero.SetValue(i * 33, static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32 * KiB / 2], zero, 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                            AscendC::GlobalTensor<bfloat16_t> q, AscendC::GlobalTensor<bfloat16_t> k,
                                            AscendC::GlobalTensor<float> g, AscendC::GlobalTensor<float> beta,
                                            AscendC::GlobalTensor<float> alog, AscendC::GlobalTensor<float> dt,
                                            AscendC::GlobalTensor<bfloat16_t> p, AscendC::GlobalTensor<float> meta,
                                            GM_ADDR workspace, GM_ADDR flags, uint32_t heads, uint32_t head,
                                            uint32_t token, uint32_t bank, uint32_t task, uint32_t local,
                                            uint32_t validRows, float lower, float negEig, bool gatePrefetched = false)
{
    (void)alog;
    (void)dt;
    (void)meta;
    (void)workspace;
    PrepareGateAndFactors32Fast<false, false, false>(
        ub, q, k, g, beta, p, token, head, heads, bank, lower, negEig,
        PcFactorEpochPtr(flags, 2 * ConsumerCount, local % PcSlots, 2 * task + 1), int32_t(local / PcSlots + 1),
        validRows, gatePrefetched);
}

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                     AscendC::GlobalTensor<bfloat16_t> vg, AscendC::GlobalTensor<bfloat16_t> record,
                                     uint32_t token, uint32_t head, uint32_t bank)
{
    auto rawV = ub.GetWithOffset<bfloat16_t>(4096, WorkUb);
    auto work = ub.GetWithOffset<float>(4096, WorkUb + 8 * KiB + 256);
    auto rounded = ub.GetWithOffset<bfloat16_t>(4096, WorkUb + 24 * KiB + 512);
    auto rows = ub.GetWithOffset<float>(256, WorkUb + 32 * KiB + 768);
    auto gWork = ub.GetWithOffset<float>(2048, WorkUb + 40 * KiB + 256);
    auto rawGamma = ub.GetWithOffset<bfloat16_t>(2048, StateUb);
    auto beta = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto gamma = ub.GetWithOffset<float>(136, MetadataUb + bank * 2 * KiB + 128);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::DataCopyParams cp{32, 8, uint16_t((Heads - 1) * 8), 0};
    AscendC::DataCopy(rawV, vg[(uint64_t(token) * Heads + head) * 128], cp);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Brcb(rows, beta, 4, {1, 8});
    AscendC::Gather(gWork, gamma, indices, 0, 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rawGamma, gWork, AscendC::RoundMode::CAST_RINT, 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[State / 2], rawGamma, 2048);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, rawV, AscendC::RoundMode::CAST_NONE, 4096);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rows, 64, 32, {1, 1, 0, 16, 16, 1});
    AscendC::Mul(work[64], work[64], rows, 64, 32, {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded, work, AscendC::RoundMode::CAST_RINT, 4096);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[Ccorr / 2], rounded, 4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, AscendC::GlobalTensor<bfloat16_t> qg,
                                  AscendC::GlobalTensor<bfloat16_t> kg, AscendC::GlobalTensor<bfloat16_t> vg,
                                  AscendC::GlobalTensor<float> gg, AscendC::GlobalTensor<float> bg,
                                  AscendC::GlobalTensor<float> ag, AscendC::GlobalTensor<float> dg, GM_ADDR workspace,
                                  uint32_t firstCut, uint32_t shortChunks, uint32_t f, uint32_t bank, GM_ADDR config,
                                  bool hasTail, float lower, float negEig, bool gatePrefetched = false)
{
    const auto j = NativeH4CubeSchedule::Decode(f);
    const uint32_t head = j.head, chunk = j.chunk, task = j.task, local = j.local, slot = local % PcSlots,
                   epoch = local / PcSlots + 1;
    uint32_t token = chunk * 32U, validRows = Chunk;
    if (hasTail && TailMemory::Partial(config, 0, local)) {
        token = TailMemory::Token(config, 0, local);
        validRows = TailMemory::Rows(config, 0);
        TailMemory::Input(qg, workspace, config, 0, local, TailLayout::Q);
        TailMemory::Input(kg, workspace, config, 0, local, TailLayout::K);
        TailMemory::Input(vg, workspace, config, 0, local, TailLayout::V);
        TailMemory::Input(gg, workspace, config, 0, local, TailLayout::G);
        TailMemory::Input(bg, workspace, config, 0, local, TailLayout::Beta);
    }
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> meta, score;
    GM_ADDR flags = workspace + Flags(Heads);
    GM_ADDR base = workspace + uint64_t(task) * HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + slot * RecordBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + PcSlots * RecordBytes + slot * PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + slot * RecordBytes + Score));
    PrepareFactorsGlobal(ub, qg, kg, gg, bg, ag, dg, record, meta, workspace, flags, Heads, head, token, bank, task,
                         local, validRows, lower, negEig, gatePrefetched);
    ScaleCubeCorr(ub, vg, record, token, head, bank);
    AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace, uint32_t firstCut,
                                uint32_t shortChunks, uint32_t f, uint32_t bank, AscendC::GlobalTensor<float> gg,
                                AscendC::GlobalTensor<float> bg, bool prefetchNext, uint32_t nextToken,
                                uint32_t nextHead)
{
    const auto j = NativeH4CubeSchedule::Decode(f);
    const uint32_t task = j.task, local = j.local, slot = local % PcSlots, epoch = local / PcSlots + 1;
    GM_ADDR flags = workspace + Flags(Heads);
    GM_ADDR base = workspace + uint64_t(task) * HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + slot * RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + slot * RecordBytes + Score));
    PcWaitEpoch(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task + 1), epoch);
    constexpr uint32_t x = WorkUb;
    auto betas = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto scores = ub.GetWithOffset<float>(2048, x), inverse = ub.GetWithOffset<float>(1024, x + 8 * KiB),
         lower = ub.GetWithOffset<float>(1024, x + 12 * KiB);
    auto neg = ub.GetWithOffset<float>(32, x + 16 * KiB), row = ub.GetWithOffset<float>(32, x + 16 * KiB + 128);
    auto index = ub.GetWithOffset<int32_t>(32, x + 16 * KiB + 256),
         indices = ub.GetWithOffset<int32_t>(1024, x + 20 * KiB);
    auto gathered = ub.GetWithOffset<float>(1024, x + 24 * KiB), coeff = ub.GetWithOffset<float>(7936, x + 28 * KiB);
    auto mo = ub.GetWithOffset<bfloat16_t>(1024, x + 60 * KiB), ao = ub.GetWithOffset<bfloat16_t>(1024, x + 62 * KiB);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::DataCopy(scores, score, 2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    if (prefetchNext) PrefetchGateBeta32Fast<false>(ub, gg, bg, nextToken, nextHead, Heads);
    SolveScore32Fast<true>(ub, scores, betas, inverse, lower, coeff, row, indices.ReinterpretCast<float>(), gathered,
                           neg, mo, ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA / 2], mo, 1024);
    AscendC::DataCopy(record[MA / 2 + 1024], ao, 1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void ProduceVector(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                                     GM_ADDR workspace, uint32_t chunks, uint32_t firstCut, uint32_t shortChunks,
                                     uint32_t worker, GM_ADDR config, bool hasTail, float lower, uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const float negEig = InitHeadGateCache(ub, alog, dt, NativeH4CubeSchedule::Decode(worker).head, Heads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg, kg, vg, record;
    AscendC::GlobalTensor<float> gg, bg, ag, dg, meta, score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags = workspace + Flags(Heads);
    bool gatePrefetched = false;
    for (uint32_t f = worker, n = 0; f < Heads * chunks; f += SupplyCount, ++n) {
        const auto j = NativeH4CubeSchedule::Decode(f);
        const uint32_t bank = n & 1U;
        if (j.local >= PcSlots)
            for (uint32_t b = 0; b < Bands; ++b)
                PcWaitEpoch(PcFreeEpochPtr(flags, 2 * ConsumerCount, j.local % PcSlots, 2 * (j.head * Bands + b)),
                            j.local / PcSlots);
        PrepareOne(ub, qg, kg, vg, gg, bg, ag, dg, workspace, firstCut, shortChunks, f, bank, config, hasTail, lower,
                   negEig, gatePrefetched);
        const bool hasNext = (f + SupplyCount < Heads * chunks);
        bool nextPrefetch = false;
        uint32_t nextTok = 0, nextHead = 0;
        if (hasNext) {
            const auto nj = NativeH4CubeSchedule::Decode(f + SupplyCount);
            if (!(hasTail && TailMemory::Partial(config, 0, nj.local))) {
                nextPrefetch = true;
                nextTok = nj.chunk * 32U;
                nextHead = nj.head;
            }
        }
        SolveOne(ub, workspace, firstCut, shortChunks, f, bank, gg, bg, nextPrefetch, nextTok, nextHead);
        gatePrefetched = nextPrefetch;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void ExportVector(GM_ADDR workspace, GM_ADDR final, uint32_t head)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * KiB);
    auto fp = ub.Get<float>();
    auto bf = ub.GetWithOffset<bfloat16_t>(64 * Columns, 64 * KiB);
    AscendC::GlobalTensor<float> fg;
    fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for (uint32_t band = 0; band < Bands; ++band) {
        AscendC::GlobalTensor<bfloat16_t> state;
        state.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(Heads) + (head * Bands + band) * RecordBytes));
        for (uint32_t half = 0; half < 2; ++half) {
            AscendC::DataCopy(bf, state[half * 64 * Columns], 64 * Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp, bf, AscendC::RoundMode::CAST_NONE, 64 * Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64, uint16_t(Columns / 8), 0, uint16_t((128 - Columns) / 8)};
            AscendC::DataCopy(fg[head * 16384 + half * 8192 + band * Columns], fp, cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace, uint32_t chunks, uint32_t firstCut, uint32_t shortChunks,
                                        uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, L1Bytes);
    pipe.InitBuffer(l0a, 32 * KiB);
    pipe.InitBuffer(l0b, 32 * KiB);
    pipe.InitBuffer(l0c, L0CBytes);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    const uint32_t total = Heads * chunks;
    if (Repair::Group() >= total) return;
    ScorePipeFused64 sp;
    sp.Init(pipe, nz, aa, bb, cc);
    GM_ADDR flags = workspace + Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record, nextRec;
    AscendC::GlobalTensor<float> score;
    bool prefetched = false;
    for (uint32_t f = Repair::Group(), n = 0; f < total; f += ProducerCount, ++n) {
        const auto j = NativeH4CubeSchedule::Decode(f);
        const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1, b = n & 1U;
        GM_ADDR rec = workspace + uint64_t(j.task) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
        if (!prefetched) {
            PcWaitEpoch(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.task + 1), epoch);
            sp.LoadToBank(b, record);
        }
        prefetched = false;
        sp.IssueCompute(b, score);
        if (f + ProducerCount < total) {
            const auto nj = NativeH4CubeSchedule::Decode(f + ProducerCount);
            const uint32_t nslot = nj.local % PcSlots, nepoch = nj.local / PcSlots + 1;
            if (AscendC::ReadGmByPassDCache<int32_t>(
                    PcFactorEpochPtr(flags, 2 * ConsumerCount, nslot, 2 * nj.task + 1)) >= int32_t(nepoch)) {
                GM_ADDR nrec = workspace + uint64_t(nj.task) * HeadBytes + nslot * RecordBytes;
                nextRec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(nrec));
                sp.LoadToBank(b ^ 1U, nextRec);
                prefetched = true;
            }
        }
        sp.WaitStore(b);
        AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.task + 1),
                                              int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    sp.Finish(pipe);
}
__aicore__ inline void ConsumeCube(GM_ADDR v, GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final,
                                   GM_ADDR config, GM_ADDR cu, bool hasTail, uint32_t activeAic,
                                   GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads = Heads, ordinal = Repair::Group() - ProducerCount,
                   head = NativeH4CubeSchedule::Head(ordinal, Bands), band = NativeH4CubeSchedule::Band(ordinal, Bands),
                   chunks = uint32_t(cfg->chunks);
    const uint32_t tailRows = TailMemory::Rows(config, 0);
    const uint32_t ckptChunks =
        (ckptOffsets != nullptr) ? uint32_t(reinterpret_cast<const __gm__ int64_t*>(ckptOffsets)[0] >> 5) : 0U;
    const uint32_t firstCut = 0, shortChunks = 0, firstChunk = 0, pastChunk = chunks;
    uint32_t sequence = 0, endChunk = chunks;
    GM_ADDR scratch = workspace + Scratch(heads) + ordinal * RecordBytes;
    GM_ADDR flags = workspace + Flags(heads);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state, corr, dbf, record, out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch + D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    static_assert(Columns <= 64);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    if (cfg->hasInitial)
        FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80 * KiB / 2], initial, 0, heads, head, band);
    else
        LoadProjectState128<Columns>(nz[80 * KiB / 2], state);
    AscendC::GlobalTensor<bfloat16_t> zero;
    zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(heads)));
    LoadProjectState128(nz[48 * KiB / 2], zero);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Heads) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    for (uint32_t chunk = firstChunk; chunk < pastChunk; ++chunk) {
        const bool sequenceEnd = chunk + 1 == endChunk;
        const uint32_t step = chunk, task = head;
        const uint32_t local = chunk;
        const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1;
        GM_ADDR rec = workspace + uint64_t(task) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        PcWaitEpochBackoff(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
        const uint32_t oldH = (80 + 32 * (step & 1U)) * KiB / 2, newH = (112 - 32 * (step & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cp = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cp.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        PcWaitEpochBackoff(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        if (cfg->exportState && sequenceEnd) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + sequence * 32 * KiB));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        if (ckptCanonical != nullptr && ckptChunks > 0U && chunk + 1U == ckptChunks) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                ckptCanonical + (uint64_t(head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        const uint32_t outputRows = (hasTail && chunk + 1U == pastChunk) ? tailRows : 32U;
        auto o = AscendC::FixpipeParamsV220(Columns, outputRows, 32, heads * 128, false);
        o.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
            out[(uint64_t(chunk) * 32 * heads + head) * 128 + band * Columns], cc, o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                              int32_t(epoch));
        if ((step & 3U) == 3U || chunk + 1 == pastChunk) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    ev.Drain();
    ev.Release(pipe);
}
#endif
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                           GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final, GM_ADDR config,
                           GM_ADDR cu, float lower, uint32_t activeAic, GM_ADDR ckptOffsets = nullptr,
                           GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t chunks = uint32_t(cfg->chunks), group = Repair::Group();
    const bool hasTail = TailMemory::Rows(config, 0) != 0U;
    Initialize(workspace, Heads, activeAic);
#if defined(__DAV_C220_VEC__)
    if (hasTail) TailMemory::Pack(q, k, v, g, beta, workspace, config, 2 * group + AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if (group < ProducerCount)
        ProduceScoreCube(workspace, chunks, 0, 0, activeAic);
    else
        ConsumeCube(v, initial, workspace, output, final, config, cu, hasTail, activeAic, ckptOffsets, ckptCanonical);
#elif defined(__DAV_C220_VEC__)
    ProduceVector(q, k, v, g, beta, alog, dt, workspace, chunks, 0, 0, 2 * group + AscendC::GetSubBlockIdx(), config,
                  hasTail, lower, activeAic);
#endif
    if (cfg->exportState) {
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if (group >= ProducerCount && AscendC::GetSubBlockIdx() == 1) {
            const uint32_t consumer = group - ProducerCount;
            if (NativeH4CubeSchedule::Band(consumer, Bands) == 0)
                ExportVector(workspace, final, NativeH4CubeSchedule::Head(consumer, Bands));
        }
#endif
    }
}
}  // namespace KdaForward::Arch22::Chunk32::CoreH4CubeCorr

namespace KdaForward::Arch22::Chunk32::CoreH8CubeCorr {
using TailLayout = FlashKdaC32Tail::Layout<8, 1, 26954752>;
using TailMemory = NativeTail::Memory<TailLayout>;
constexpr uint32_t PcSlots = NativeSlots16Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Free(aiv, slot, index));
}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Factor(aiv, slot, index));
}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base, uint32_t aiv, uint32_t slot, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + NativeSlots16Layout::Solve(aiv, slot, index));
}

constexpr uint32_t Bands = 2, Columns = 128 / Bands;
constexpr uint32_t Heads = NativeH8CubeSchedule::Heads, Tasks = Heads, ConsumerCount = Heads * Bands;
static_assert(ConsumerCount == 16 && Columns == 64 && PcSlots == 16);
static_assert(RecordBytes == NativeH8CubeSchedule::RecordBytes &&
              PcMetadataBytes == NativeH8CubeSchedule::MetadataBytes);
constexpr uint32_t HeadBytes = PcSlots * (RecordBytes + PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h)
{
    return uint64_t(h) * HeadBytes;
}
__aicore__ inline uint64_t Flags(uint32_t h)
{
    return Scratch(h) + uint64_t(h) * Bands * RecordBytes;
}
__aicore__ inline uint64_t GammaFlags(uint32_t h)
{
    return Flags(h) + uint64_t(h) * Bands * NativeSlots16Layout::FlagsPerHeadBand;
}
__aicore__ inline uint64_t Identity(uint32_t h)
{
    return GammaFlags(h) + uint64_t(h) * PcSlots * 128;
}
static_assert(NativeH8CubeSchedule::WorkspaceBytes == 26954752);
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, reserved;
};
__aicore__ inline void Initialize(GM_ADDR workspace, uint32_t heads, uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

#if defined(__DAV_C220_VEC__)
    const uint32_t group = Repair::Group(), lane = AscendC::GetSubBlockIdx();
    if (group >= ProducerCount) {
        const uint32_t consumer = group - ProducerCount, head = NativeH8CubeSchedule::Head(consumer, Bands),
                       band = NativeH8CubeSchedule::Band(consumer, Bands);
        GM_ADDR flags = workspace + Flags(heads);
        for (uint32_t slot = 0; slot < PcSlots; ++slot) {
            AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * consumer + lane),
                                                  0);
            if (band == 0) {
                AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
            }
        }
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 16 * KiB);
        auto zero = ub.Get<bfloat16_t>();
        AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 64 * Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;
        state.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(heads) + consumer * RecordBytes + State));
        AscendC::DataCopy(state[lane * 64 * Columns], zero, 64 * Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if (group == 0) {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 16 * KiB);
        auto zero = ub.Get<bfloat16_t>();
        AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(heads)));
        AscendC::DataCopy(gm[lane * 8192], zero, 8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if (lane == 0) {
            AscendC::Duplicate(zero, static_cast<bfloat16_t>(0), 1024);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for (uint32_t i = 0; i < 32; ++i) zero.SetValue(i * 33, static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32 * KiB / 2], zero, 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                            AscendC::GlobalTensor<bfloat16_t> q, AscendC::GlobalTensor<bfloat16_t> k,
                                            AscendC::GlobalTensor<float> g, AscendC::GlobalTensor<float> beta,
                                            AscendC::GlobalTensor<float> alog, AscendC::GlobalTensor<float> dt,
                                            AscendC::GlobalTensor<bfloat16_t> p, AscendC::GlobalTensor<float> meta,
                                            GM_ADDR workspace, GM_ADDR flags, uint32_t heads, uint32_t head,
                                            uint32_t token, uint32_t bank, uint32_t task, uint32_t local,
                                            uint32_t validRows, float lower, float negEig, bool gatePrefetched = false,
                                            bool prevMte3Pending = false,
                                            AscendC::GlobalTensor<bfloat16_t> vg = AscendC::GlobalTensor<bfloat16_t>())
{
    (void)alog;
    (void)dt;
    (void)meta;
    (void)workspace;
    PrepareGateAndFactors32Fast<false, true, true>(
        ub, q, k, g, beta, p, token, head, heads, bank, lower, negEig,
        PcFactorEpochPtr(flags, 2 * ConsumerCount, local % PcSlots, 2 * task + 1), int32_t(local / PcSlots + 1),
        validRows, gatePrefetched, prevMte3Pending, vg);
}

__aicore__ inline bool ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                     AscendC::GlobalTensor<bfloat16_t> vg, AscendC::GlobalTensor<bfloat16_t> record,
                                     uint32_t chunk, uint32_t head, uint32_t bank, __gm__ int32_t* scoreEpochPtr,
                                     int32_t scoreEpoch, bool waitMte3 = true, __gm__ int32_t* defFP = nullptr,
                                     __gm__ int32_t* defGP = nullptr, int32_t defFE = 0,
                                     __gm__ int32_t* defSP = nullptr, int32_t defSE = 0,
                                     __gm__ int32_t* prevScoreDonePtr = nullptr, int32_t prevScoreEpoch = 0,
                                     GM_ADDR prevScoreGm = nullptr)
{
    (void)vg;
    (void)chunk;
    (void)head;
    auto rawV = ub.GetWithOffset<bfloat16_t>(4096, StateUb + 20 * KiB + 512);
    auto work = ub.GetWithOffset<float>(4096, WorkUb + 8 * KiB + 256);
    auto rounded = ub.GetWithOffset<bfloat16_t>(4096, WorkUb + 72 * KiB + 768);
    auto rows = ub.GetWithOffset<float>(256, WorkUb + 32 * KiB + 768);
    auto gWork = ub.GetWithOffset<float>(2048, WorkUb + 40 * KiB + 256);
    auto rawGamma = ub.GetWithOffset<bfloat16_t>(2048, StateUb);
    auto beta = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto gamma = ub.GetWithOffset<float>(136, MetadataUb + bank * 2 * KiB + 128);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    bool scorePrefetched = false;
    if (prevScoreDonePtr != nullptr && AscendC::ReadGmByPassDCache<int32_t>(prevScoreDonePtr) >= prevScoreEpoch) {
        AscendC::GlobalTensor<float> ps;
        ps.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prevScoreGm));
        AscendC::DataCopy(ub.GetWithOffset<float>(2048, WorkUb), ps, 2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        scorePrefetched = true;
    }
    AscendC::Brcb(rows, beta, 4, {1, 8});
    AscendC::Gather(gWork, gamma, indices, 0, 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rawGamma, gWork, AscendC::RoundMode::CAST_RINT, 2048);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
    AscendC::Cast(work, rawV, AscendC::RoundMode::CAST_NONE, 4096);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rows, 64, 32, {1, 1, 0, 16, 16, 1});
    AscendC::Mul(work[64], work[64], rows, 64, 32, {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded, work, AscendC::RoundMode::CAST_RINT, 4096);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmByPassDCache<int32_t>(scoreEpochPtr, scoreEpoch);
    if (defFP != nullptr) {
        AscendC::WriteGmByPassDCache<int32_t>(defFP, defFE);
        if (defGP != nullptr) AscendC::WriteGmByPassDCache<int32_t>(defGP, defFE);
    }
    if (defSP != nullptr) AscendC::WriteGmByPassDCache<int32_t>(defSP, defSE);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[State / 2], rawGamma, 2048);
    AscendC::DataCopy(record[Ccorr / 2], rounded, 4096);
    if (waitMte3) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    return scorePrefetched;
}
__aicore__ inline bool PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, AscendC::GlobalTensor<bfloat16_t> qg,
                                  AscendC::GlobalTensor<bfloat16_t> kg, AscendC::GlobalTensor<bfloat16_t> vg,
                                  AscendC::GlobalTensor<float> gg, AscendC::GlobalTensor<float> bg,
                                  AscendC::GlobalTensor<float> ag, AscendC::GlobalTensor<float> dg, GM_ADDR workspace,
                                  uint32_t firstCut, uint32_t shortChunks, uint32_t f, uint32_t bank, GM_ADDR config,
                                  bool hasTail, float lower, float negEig, bool gatePrefetched = false,
                                  bool publishNow = true, bool prevMte3Pending = false, __gm__ int32_t* defFP = nullptr,
                                  __gm__ int32_t* defGP = nullptr, int32_t defFE = 0, __gm__ int32_t* defSP = nullptr,
                                  int32_t defSE = 0, __gm__ int32_t* prevScoreDonePtr = nullptr,
                                  int32_t prevScoreEpoch = 0, GM_ADDR prevScoreGm = nullptr)
{
    const auto j = NativeH8CubeSchedule::Decode(f);
    const uint32_t head = j.head, chunk = j.chunk, task = j.task, local = j.local, slot = local % PcSlots,
                   epoch = local / PcSlots + 1;
    uint32_t token = chunk * 32U, validRows = Chunk;
    if (hasTail && TailMemory::Partial(config, 0, local)) {
        token = TailMemory::Token(config, 0, local);
        validRows = TailMemory::Rows(config, 0);
        TailMemory::Input(qg, workspace, config, 0, local, TailLayout::Q);
        TailMemory::Input(kg, workspace, config, 0, local, TailLayout::K);
        TailMemory::Input(vg, workspace, config, 0, local, TailLayout::V);
        TailMemory::Input(gg, workspace, config, 0, local, TailLayout::G);
        TailMemory::Input(bg, workspace, config, 0, local, TailLayout::Beta);
    }
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> meta, score;
    GM_ADDR flags = workspace + Flags(Heads);
    GM_ADDR base = workspace + uint64_t(task) * HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + slot * RecordBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + PcSlots * RecordBytes + slot * PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + slot * RecordBytes + Score));
    PrepareFactorsGlobal(ub, qg, kg, gg, bg, ag, dg, record, meta, workspace, flags, Heads, head, token, bank, task,
                         local, validRows, lower, negEig, gatePrefetched, prevMte3Pending, vg);
    const bool sp = ScaleCubeCorr(
        ub, vg, record, token, head, bank, PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task + 1),
        int32_t(epoch), publishNow, defFP, defGP, defFE, defSP, defSE, prevScoreDonePtr, prevScoreEpoch, prevScoreGm);
    if (publishNow) {
        AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task),
                                              int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    return sp;
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace, uint32_t firstCut,
                                uint32_t shortChunks, uint32_t f, uint32_t bank, AscendC::GlobalTensor<float> gg,
                                AscendC::GlobalTensor<float> bg, bool prefetchNext, uint32_t nextToken,
                                uint32_t nextHead, __gm__ int32_t* deferFactorPtr = nullptr,
                                __gm__ int32_t* deferGammaPtr = nullptr, int32_t deferFactorEpoch = 0,
                                bool deferMte3 = false, bool needVWait = false, bool scorePrefetched = false)
{
    const auto j = NativeH8CubeSchedule::Decode(f);
    const uint32_t task = j.task, local = j.local, slot = local % PcSlots, epoch = local / PcSlots + 1;
    GM_ADDR flags = workspace + Flags(Heads);
    GM_ADDR base = workspace + uint64_t(task) * HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + slot * RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + slot * RecordBytes + Score));
    constexpr uint32_t x = WorkUb;
    auto betas = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto scores = ub.GetWithOffset<float>(2048, x), inverse = ub.GetWithOffset<float>(1024, x + 8 * KiB),
         lower = ub.GetWithOffset<float>(1024, x + 12 * KiB);
    auto neg = ub.GetWithOffset<float>(32, x + 16 * KiB), row = ub.GetWithOffset<float>(32, x + 16 * KiB + 128);
    auto index = ub.GetWithOffset<int32_t>(32, x + 16 * KiB + 256),
         indices = ub.GetWithOffset<int32_t>(1024, x + 20 * KiB);
    auto gathered = ub.GetWithOffset<float>(1024, x + 24 * KiB), coeff = ub.GetWithOffset<float>(7936, x + 28 * KiB);
    auto mo = ub.GetWithOffset<bfloat16_t>(1024, x + 108 * KiB + 256),
         ao = ub.GetWithOffset<bfloat16_t>(1024, x + 110 * KiB + 512);
    if (!scorePrefetched) {
        PcWaitEpoch(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task + 1), epoch);
        if (needVWait) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        }
        AscendC::DataCopy(scores, score, 2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    }
    if (prefetchNext) PrefetchGateBeta32Fast<false>(ub, gg, bg, nextToken, nextHead, Heads);
    SolveScore32Fast<true>(ub, scores, betas, inverse, lower, coeff, row, indices.ReinterpretCast<float>(), gathered,
                           neg, mo, ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA / 2], mo, 1024);
    AscendC::DataCopy(record[MA / 2 + 1024], ao, 1024);
    if (deferMte3) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if (deferFactorPtr != nullptr) {
        AscendC::WriteGmByPassDCache<int32_t>(deferFactorPtr, deferFactorEpoch);
    }
    AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void ProduceVector(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                                     GM_ADDR workspace, uint32_t chunks, uint32_t firstCut, uint32_t shortChunks,
                                     uint32_t worker, GM_ADDR config, bool hasTail, float lower, uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const float negEig = InitHeadGateCache(ub, alog, dt, NativeH8CubeSchedule::Decode(worker).head, Heads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg, kg, vg, record;
    AscendC::GlobalTensor<float> gg, bg, ag, dg, meta, score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags = workspace + Flags(Heads);
    // Each worker owns one head and advances five chunks (+5 < 16 slots -> 1-barrier/chunk 1-deep Prepare/Solve is
    // deadlock-free).
    bool hasPrev = false, gatePrefetched = false, mte3Pending = false;
    uint32_t prevF = 0, prevBank = 0;
    __gm__ int32_t *defFP = nullptr, *defGP = nullptr, *defSP = nullptr;
    int32_t defFE = 0, defSE = 0;
    for (uint32_t f = worker, n = 0; f < Heads * chunks; f += SupplyCount, ++n) {
        const auto j = NativeH8CubeSchedule::Decode(f);
        const uint32_t bank = n & 1U;
        if (j.local >= PcSlots)
            for (uint32_t b = 0; b < Bands; ++b)
                PcWaitEpoch(PcFreeEpochPtr(flags, 2 * ConsumerCount, j.local % PcSlots, 2 * (j.head * Bands + b)),
                            j.local / PcSlots);
        __gm__ int32_t* pSD = nullptr;
        int32_t pSE = 0;
        GM_ADDR pSGm = nullptr;
        if (hasPrev) {
            const auto pj = NativeH8CubeSchedule::Decode(prevF);
            const uint32_t pSlot = pj.local % PcSlots;
            pSD = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.task + 1);
            pSE = int32_t(pj.local / PcSlots + 1);
            pSGm = workspace + uint64_t(pj.task) * HeadBytes + pSlot * RecordBytes + Score;
        }
        const bool scorePref = PrepareOne(ub, qg, kg, vg, gg, bg, ag, dg, workspace, firstCut, shortChunks, f, bank,
                                          config, hasTail, lower, negEig, gatePrefetched, !hasPrev, mte3Pending, defFP,
                                          defGP, defFE, defSP, defSE, pSD, pSE, pSGm);
        mte3Pending = false;
        defFP = nullptr;
        defGP = nullptr;
        defSP = nullptr;
        const bool hasNext = (f + SupplyCount < Heads * chunks);
        bool nextPrefetch = false;
        uint32_t nextTok = 0, nextHead = 0;
        if (hasNext) {
            const auto nj = NativeH8CubeSchedule::Decode(f + SupplyCount);
            if (!(hasTail && TailMemory::Partial(config, 0, nj.local))) {
                nextPrefetch = true;
                nextTok = nj.chunk * 32U;
                nextHead = nj.head;
            }
        }
        if (hasPrev) {
            const uint32_t curSlot = j.local % PcSlots, curEpoch = j.local / PcSlots + 1;
            __gm__ int32_t* curFP = PcFactorEpochPtr(flags, 2 * ConsumerCount, curSlot, 2 * j.task);
            __gm__ int32_t* curGP = nullptr;
            if (nextPrefetch) {
                const auto pj = NativeH8CubeSchedule::Decode(prevF);
                const uint32_t pSlot = pj.local % PcSlots, pEpoch = pj.local / PcSlots + 1;
                SolveOne(ub, workspace, firstCut, shortChunks, prevF, prevBank, gg, bg, true, nextTok, nextHead,
                         nullptr, nullptr, 0, true, false, scorePref);
                mte3Pending = true;
                defFP = curFP;
                defGP = curGP;
                defFE = int32_t(curEpoch);
                defSP = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.task);
                defSE = int32_t(pEpoch);
            } else {
                SolveOne(ub, workspace, firstCut, shortChunks, prevF, prevBank, gg, bg, false, 0, 0, curFP, curGP,
                         int32_t(curEpoch), false, false, scorePref);
            }
            gatePrefetched = nextPrefetch;
        } else {
            gatePrefetched = false;
        }
        prevF = f;
        prevBank = bank;
        hasPrev = true;
    }
    if (hasPrev)
        SolveOne(ub, workspace, firstCut, shortChunks, prevF, prevBank, gg, bg, false, 0, 0, nullptr, nullptr, 0, false,
                 true);
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void ExportVector(GM_ADDR workspace, GM_ADDR final, uint32_t head)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * KiB);
    auto fp = ub.Get<float>();
    auto bf = ub.GetWithOffset<bfloat16_t>(64 * Columns, 64 * KiB);
    AscendC::GlobalTensor<float> fg;
    fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for (uint32_t band = 0; band < Bands; ++band) {
        AscendC::GlobalTensor<bfloat16_t> state;
        state.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(Heads) + (head * Bands + band) * RecordBytes));
        for (uint32_t half = 0; half < 2; ++half) {
            AscendC::DataCopy(bf, state[half * 64 * Columns], 64 * Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp, bf, AscendC::RoundMode::CAST_NONE, 64 * Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64, uint16_t(Columns / 8), 0, uint16_t((128 - Columns) / 8)};
            AscendC::DataCopy(fg[head * 16384 + half * 8192 + band * Columns], fp, cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace, uint32_t chunks, uint32_t firstCut, uint32_t shortChunks,
                                        uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, L1Bytes);
    pipe.InitBuffer(l0a, 32 * KiB);
    pipe.InitBuffer(l0b, 32 * KiB);
    pipe.InitBuffer(l0c, L0CBytes);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    const uint32_t total = Heads * chunks;
    if (Repair::Group() >= total) return;
    ScorePipeFused64 sp;
    sp.Init(pipe, nz, aa, bb, cc);
    GM_ADDR flags = workspace + Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record, nextRec;
    AscendC::GlobalTensor<float> score;
    bool hasPending = false;
    uint32_t pSlot = 0, pTask = 0, pEpoch = 0, pBank = 0, unbarried = 0;
    for (uint32_t f = Repair::Group(), n = 0; f < total; f += ProducerCount, ++n) {
        const auto j = NativeH8CubeSchedule::Decode(f);
        const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1, b = n & 1U;
        GM_ADDR rec = workspace + uint64_t(j.task) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
        if (AscendC::ReadGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.task + 1)) <
            int32_t(epoch)) {
            if (hasPending) {
                sp.WaitStore(pBank);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pTask + 1),
                                                      int32_t(pEpoch));
                hasPending = false;
                ++unbarried;
            }
            if (unbarried) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                unbarried = 0;
            }
            PcWaitEpoch(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.task + 1), epoch);
        }
        sp.LoadToBank(b, record);
        sp.IssueCompute(b, score);
        if (hasPending) {
            sp.WaitStore(pBank);
            AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pTask + 1),
                                                  int32_t(pEpoch));
            ++unbarried;
            if (unbarried >= 4) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                unbarried = 0;
            }
        }
        pSlot = slot;
        pTask = j.task;
        pEpoch = epoch;
        pBank = b;
        hasPending = true;
    }
    if (hasPending) {
        sp.WaitStore(pBank);
        AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pTask + 1),
                                              int32_t(pEpoch));
        ++unbarried;
    }
    if (unbarried) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    sp.Finish(pipe);
}
__aicore__ inline void ConsumeCube(GM_ADDR v, GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final,
                                   GM_ADDR config, GM_ADDR cu, bool hasTail, uint32_t activeAic,
                                   GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads = Heads, ordinal = Repair::Group() - ProducerCount,
                   head = NativeH8CubeSchedule::Head(ordinal, Bands), band = NativeH8CubeSchedule::Band(ordinal, Bands),
                   chunks = uint32_t(cfg->chunks);
    const uint32_t tailRows = TailMemory::Rows(config, 0);
    const uint32_t ckptChunks =
        (ckptOffsets != nullptr) ? uint32_t(reinterpret_cast<const __gm__ int64_t*>(ckptOffsets)[0] >> 5) : 0U;
    const uint32_t firstCut = 0, shortChunks = 0, firstChunk = 0, pastChunk = chunks;
    uint32_t sequence = 0, endChunk = chunks;
    GM_ADDR scratch = workspace + Scratch(heads) + ordinal * RecordBytes;
    GM_ADDR flags = workspace + Flags(heads);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state, corr, dbf, record, out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch + D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    static_assert(Columns <= 64);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    if (cfg->hasInitial)
        FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80 * KiB / 2], initial, 0, heads, head, band);
    else
        LoadProjectState128<Columns>(nz[80 * KiB / 2], state);
    AscendC::GlobalTensor<bfloat16_t> zero;
    zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(heads)));
    LoadProjectState128(nz[48 * KiB / 2], zero);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Heads) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    for (uint32_t chunk = firstChunk; chunk < pastChunk; ++chunk) {
        const bool sequenceEnd = chunk + 1 == endChunk;
        const uint32_t step = chunk, task = head;
        const uint32_t local = chunk;
        const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1;
        GM_ADDR rec = workspace + uint64_t(task) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        PcWaitEpochBackoff(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
        const uint32_t oldH = (80 + 32 * (step & 1U)) * KiB / 2, newH = (112 - 32 * (step & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cp = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cp.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        PcWaitEpochBackoff(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        if (cfg->exportState && sequenceEnd) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + sequence * 32 * KiB));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        if (ckptCanonical != nullptr && ckptChunks > 0U && chunk + 1U == ckptChunks) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                ckptCanonical + (uint64_t(head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        const uint32_t outputRows = (hasTail && chunk + 1U == pastChunk) ? tailRows : 32U;
        auto o = AscendC::FixpipeParamsV220(Columns, outputRows, 32, heads * 128, false);
        o.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
            out[(uint64_t(chunk) * 32 * heads + head) * 128 + band * Columns], cc, o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                              int32_t(epoch));
        if ((step & 3U) == 3U || chunk + 1 == pastChunk) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    ev.Drain();
    ev.Release(pipe);
}
#endif
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                           GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final, GM_ADDR config,
                           GM_ADDR cu, float lower, uint32_t activeAic, GM_ADDR ckptOffsets = nullptr,
                           GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t chunks = uint32_t(cfg->chunks), group = Repair::Group();
    const bool hasTail = TailMemory::Rows(config, 0) != 0U;
    Initialize(workspace, Heads, activeAic);
#if defined(__DAV_C220_VEC__)
    if (hasTail) TailMemory::Pack(q, k, v, g, beta, workspace, config, 2 * group + AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if (group < ProducerCount)
        ProduceScoreCube(workspace, chunks, 0, 0, activeAic);
    else
        ConsumeCube(v, initial, workspace, output, final, config, cu, hasTail, activeAic, ckptOffsets, ckptCanonical);
#elif defined(__DAV_C220_VEC__)
    ProduceVector(q, k, v, g, beta, alog, dt, workspace, chunks, 0, 0, 2 * group + AscendC::GetSubBlockIdx(), config,
                  hasTail, lower, activeAic);
#endif
    if (cfg->exportState) {
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if (group >= ProducerCount && AscendC::GetSubBlockIdx() == 1) {
            const uint32_t consumer = group - ProducerCount;
            if (NativeH8CubeSchedule::Band(consumer, Bands) == 0)
                ExportVector(workspace, final, NativeH8CubeSchedule::Head(consumer, Bands));
        }
#endif
    }
}
}  // namespace KdaForward::Arch22::Chunk32::CoreH8CubeCorr

namespace KdaForward::Arch22::Chunk32 {
struct Persistent {
    using Counts = PersistentCommon::Counts;
    using Job = PersistentCommon::Job;
    using Cursor = PersistentCommon::Cursor;
    static constexpr uint32_t Owners = PersistentCommon::Owners, Slots = PersistentCommon::Slots,
                              Bands = PersistentCommon::Bands, Columns = PersistentCommon::Columns;
    static constexpr uint32_t MetadataBytes = PersistentCommon::MetadataBytes, HeadBytes = PersistentCommon::HeadBytes;
    static constexpr uint32_t RawQ = PersistentCommon::RawQ, RawK = PersistentCommon::RawK,
                              RawV = PersistentCommon::RawV, RawG = PersistentCommon::RawG,
                              RawBeta = PersistentCommon::RawBeta;
    static __aicore__ inline Counts ReadCounts(GM_ADDR w, GM_ADDR c)
    {
        return PersistentCommon::ReadCounts(w, c);
    }
    static __aicore__ inline Job Decode(uint32_t f, Counts c, uint32_t realHeads = 4U)
    {
        return PersistentCommon::Decode(f, c, realHeads);
    }
    static __aicore__ inline __gm__ uint32_t* StripeBitsPtr(GM_ADDR w, GM_ADDR c)
    {
        return PersistentCommon::StripeBitsPtr(w, c);
    }
    static __aicore__ inline void LoadStripeMask(GM_ADDR w, GM_ADDR c, uint32_t s, uint32_t (&m)[4],
                                                 uint32_t stripes = 2U)
    {
        PersistentCommon::LoadStripeMask(w, c, s, m, stripes);
    }
    static __aicore__ inline Job Locate(Job j, GM_ADDR cu, uint32_t s, Cursor& cur, uint32_t stripes = 2U)
    {
        return PersistentCommon::Locate(j, cu, s, cur, stripes);
    }
    static __aicore__ inline Job LocateStriped(Job j, GM_ADDR cu, uint32_t s, Cursor& cur, __gm__ uint32_t* b,
                                               const uint32_t (&m)[4])
    {
        return PersistentCommon::LocateStriped(j, cu, s, cur, b, m);
    }
    static __aicore__ inline GM_ADDR Record(GM_ADDR w, const Job& j)
    {
        return PersistentCommon::Record(w, j);
    }
#if defined(__DAV_C220_VEC__)
    static __aicore__ inline void CountSequences(GM_ADDR w, GM_ADDR c, GM_ADDR cu, uint32_t stripes)
    {
        PersistentCommon::CountSequences(w, c, cu, stripes);
    }
    static __aicore__ inline void PackRawTail(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR q, GM_ADDR k,
                                              GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR r, const Job& j,
                                              uint32_t realHeads)
    {
        PersistentCommon::PackRawTail(ub, q, k, v, g, b, r, j, realHeads);
    }
    static __aicore__ inline void ExportCanonical(GM_ADDR can, GM_ADDR fin, GM_ADDR cfg, uint32_t activeAic,
                                                  uint32_t realHeads = 4U)
    {
        PersistentCommon::ExportCanonical(can, fin, cfg, realHeads, activeAic);
    }
#endif
    static constexpr uint32_t Heads = Owners, Tasks = Owners, ConsumerCount = Owners * Bands, PcSlots = Slots;
    static __aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
    {
        return CoreH8CubeCorr::PcFreeEpochPtr(b, a, s, i);
    }
    static __aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
    {
        return CoreH8CubeCorr::PcFactorEpochPtr(b, a, s, i);
    }
    static __aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
    {
        return CoreH8CubeCorr::PcSolveEpochPtr(b, a, s, i);
    }
    static __aicore__ inline uint64_t Scratch(uint32_t h)
    {
        return CoreH8CubeCorr::Scratch(h);
    }
    static __aicore__ inline uint64_t Flags(uint32_t h)
    {
        return CoreH8CubeCorr::Flags(h);
    }
    static __aicore__ inline uint64_t Identity(uint32_t h)
    {
        return CoreH8CubeCorr::Identity(h);
    }
    using Config = FlashKdaC32Core::Packet;
#if defined(__DAV_C220_VEC__)
    template <uint32_t ScoreOrder>
    static __aicore__ inline void PrepareFactorsGlobal(
        AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, AscendC::GlobalTensor<bfloat16_t> q,
        AscendC::GlobalTensor<bfloat16_t> k, AscendC::GlobalTensor<float> g, AscendC::GlobalTensor<float> beta,
        AscendC::GlobalTensor<float> alog, AscendC::GlobalTensor<float> dt, AscendC::GlobalTensor<bfloat16_t> p,
        AscendC::GlobalTensor<float> meta, GM_ADDR workspace, GM_ADDR flags, uint32_t heads, uint32_t head,
        uint32_t token, uint32_t bank, uint32_t task, uint32_t local, uint32_t validRows, float lower, float negEig,
        bool gatePrefetched = false, bool prevMte3Pending = false,
        AscendC::GlobalTensor<bfloat16_t> vg = AscendC::GlobalTensor<bfloat16_t>())
    {
        (void)alog;
        (void)dt;
        (void)meta;
        (void)workspace;
        PrepareGateAndFactors32Fast<true, true, true>(
            ub, q, k, g, beta, p, token, head, heads, bank, lower, negEig,
            PcFactorEpochPtr(flags, 2 * ConsumerCount, local % PcSlots, 2 * task + 1), int32_t(local / PcSlots + 1),
            validRows, gatePrefetched, prevMte3Pending, vg);
    }
    static __aicore__ inline bool ScaleCubeCorr(
        AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, AscendC::GlobalTensor<bfloat16_t> vg,
        AscendC::GlobalTensor<bfloat16_t> record, uint32_t token, uint32_t head, uint32_t bank,
        __gm__ int32_t* scoreEpochPtr, int32_t scoreEpoch, bool waitMte3 = true, __gm__ int32_t* defFP = nullptr,
        __gm__ int32_t* defGP = nullptr, int32_t defFE = 0, __gm__ int32_t* defSP = nullptr, int32_t defSE = 0,
        __gm__ int32_t* prevScoreDonePtr = nullptr, int32_t prevScoreEpoch = 0, GM_ADDR prevScoreGm = nullptr)
    {
        (void)vg;
        (void)token;
        (void)head;
        auto rawV = ub.GetWithOffset<bfloat16_t>(4096, StateUb + 20 * KiB + 512);
        auto work = ub.GetWithOffset<float>(4096, WorkUb + 8 * KiB + 256);
        auto rounded = ub.GetWithOffset<bfloat16_t>(4096, WorkUb + 72 * KiB + 768);
        auto rows = ub.GetWithOffset<float>(256, WorkUb + 32 * KiB + 768);
        auto gWork = ub.GetWithOffset<float>(2048, WorkUb + 40 * KiB + 256);
        auto rawGamma = ub.GetWithOffset<bfloat16_t>(2048, StateUb);
        auto beta = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
        auto gamma = ub.GetWithOffset<float>(136, MetadataUb + bank * 2 * KiB + 128);
        auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        bool scorePrefetched = false;
        if (prevScoreDonePtr != nullptr && AscendC::ReadGmByPassDCache<int32_t>(prevScoreDonePtr) >= prevScoreEpoch) {
            AscendC::GlobalTensor<float> ps;
            ps.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prevScoreGm));
            AscendC::DataCopy(ub.GetWithOffset<float>(2048, WorkUb), ps, 2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            scorePrefetched = true;
        }
        AscendC::Brcb(rows, beta, 4, {1, 8});
        AscendC::Gather(gWork, gamma, indices, 0, 2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rawGamma, gWork, AscendC::RoundMode::CAST_RINT, 2048);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
        AscendC::Cast(work, rawV, AscendC::RoundMode::CAST_NONE, 4096);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work, work, rows, 64, 32, {1, 1, 0, 16, 16, 1});
        AscendC::Mul(work[64], work[64], rows, 64, 32, {1, 1, 0, 16, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded, work, AscendC::RoundMode::CAST_RINT, 4096);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WriteGmByPassDCache<int32_t>(scoreEpochPtr, scoreEpoch);
        if (defFP != nullptr) {
            AscendC::WriteGmByPassDCache<int32_t>(defFP, defFE);
            if (defGP != nullptr) AscendC::WriteGmByPassDCache<int32_t>(defGP, defFE);
        }
        if (defSP != nullptr) AscendC::WriteGmByPassDCache<int32_t>(defSP, defSE);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[State / 2], rawGamma, 2048);
        AscendC::DataCopy(record[Ccorr / 2], rounded, 4096);
        if (waitMte3) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        return scorePrefetched;
    }
    static __aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace,
                                           Counts counts, uint32_t f, uint32_t bank, AscendC::GlobalTensor<float> gg,
                                           AscendC::GlobalTensor<float> bg, bool prefetchNext, uint32_t nextToken,
                                           uint32_t nextHead, __gm__ int32_t* deferFactorPtr = nullptr,
                                           __gm__ int32_t* deferGammaPtr = nullptr, int32_t deferFactorEpoch = 0,
                                           bool deferMte3 = false, bool needVWait = false, bool scorePrefetched = false,
                                           uint32_t realHeads = 4U)
    {
        const auto j = Decode(f, counts, realHeads);
        const uint32_t task = j.owner, local = j.local, slot = local % PcSlots, epoch = local / PcSlots + 1;
        GM_ADDR flags = workspace + Flags(Heads);
        GM_ADDR base = workspace + uint64_t(task) * HeadBytes;
        AscendC::GlobalTensor<bfloat16_t> record;
        AscendC::GlobalTensor<float> score;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base + slot * RecordBytes));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + slot * RecordBytes + Score));
        constexpr uint32_t x = WorkUb;
        auto betas = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
        auto scores = ub.GetWithOffset<float>(2048, x), inverse = ub.GetWithOffset<float>(1024, x + 8 * KiB),
             lower = ub.GetWithOffset<float>(1024, x + 12 * KiB);
        auto neg = ub.GetWithOffset<float>(32, x + 16 * KiB), row = ub.GetWithOffset<float>(32, x + 16 * KiB + 128);
        auto index = ub.GetWithOffset<int32_t>(32, x + 16 * KiB + 256),
             indices = ub.GetWithOffset<int32_t>(1024, x + 20 * KiB);
        auto gathered = ub.GetWithOffset<float>(1024, x + 24 * KiB),
             coeff = ub.GetWithOffset<float>(7936, x + 28 * KiB);
        auto mo = ub.GetWithOffset<bfloat16_t>(1024, x + 108 * KiB + 256),
             ao = ub.GetWithOffset<bfloat16_t>(1024, x + 110 * KiB + 512);
        if (!scorePrefetched) {
            PcWaitEpoch(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task + 1), epoch);
            if (needVWait) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::DataCopy(scores, score, 2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        }
        if (prefetchNext) PrefetchGateBeta32Fast<true>(ub, gg, bg, nextToken, nextHead, realHeads);
        SolveScore32Fast<true>(ub, scores, betas, inverse, lower, coeff, row, indices.ReinterpretCast<float>(),
                               gathered, neg, mo, ao);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[MA / 2], mo, 1024);
        AscendC::DataCopy(record[MA / 2 + 1024], ao, 1024);
        if (deferMte3) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if (deferFactorPtr != nullptr) {
            AscendC::WriteGmByPassDCache<int32_t>(deferFactorPtr, deferFactorEpoch);
        }
        AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task),
                                              int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    template <bool Partial, uint32_t ScoreOrder>
    static __aicore__ inline bool PrepareJob(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR q, GM_ADDR k,
                                             GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                                             GM_ADDR workspace, const Job& job, uint32_t bank, float lower,
                                             float negEig, bool gatePrefetched = false, bool publishNow = true,
                                             bool prevMte3Pending = false, __gm__ int32_t* defFP = nullptr,
                                             __gm__ int32_t* defGP = nullptr, int32_t defFE = 0,
                                             __gm__ int32_t* defSP = nullptr, int32_t defSE = 0,
                                             __gm__ int32_t* prevScoreDonePtr = nullptr, int32_t prevScoreEpoch = 0,
                                             GM_ADDR prevScoreGm = nullptr, uint32_t realHeads = 4U)
    {
        GM_ADDR rec = Record(workspace, job);
        GM_ADDR flags = workspace + Flags(Owners);
        const uint32_t inputHeads = Partial ? 1U : realHeads;
        uint32_t token = job.token, head = job.head;
        if constexpr (Partial) {
            PackRawTail(ub, q, k, v, g, beta, rec, job, realHeads);
            q = rec + RawQ;
            k = rec + RawK;
            v = rec + RawV;
            g = rec + RawG;
            beta = rec + RawBeta;
            alog += uint64_t(head) * sizeof(float);
            dt += uint64_t(head) * 128 * sizeof(float);
            token = 0;
            head = 0;
        }
        AscendC::GlobalTensor<bfloat16_t> qg, kg, vg, record;
        AscendC::GlobalTensor<float> gg, bg, ag, dg, meta;
        qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
        kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
        vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
        gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));
        dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + uint64_t(job.owner) * HeadBytes +
                                                             Slots * RecordBytes +
                                                             uint64_t(job.local % Slots) * MetadataBytes));
        const uint32_t epoch = job.local / Slots + 1;
        PrepareFactorsGlobal<ScoreOrder>(ub, qg, kg, gg, bg, ag, dg, record, meta, workspace, flags, inputHeads, head,
                                         token, bank, job.owner, job.local, job.rows, lower, negEig,
                                         Partial ? false : gatePrefetched, Partial ? false : prevMte3Pending, vg);
        const bool sp = ScaleCubeCorr(ub, vg, record, token, head, bank,
                                      PcFactorEpochPtr(flags, 2 * ConsumerCount, job.local % Slots, 2 * job.owner + 1),
                                      int32_t(epoch), publishNow, defFP, defGP, defFE, defSP, defSE, prevScoreDonePtr,
                                      prevScoreEpoch, prevScoreGm);
        if (publishNow) {
            AscendC::WriteGmByPassDCache<int32_t>(
                PcFactorEpochPtr(flags, 2 * ConsumerCount, job.local % Slots, 2 * job.owner), int32_t(epoch));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        return sp;
    }
    static __aicore__ inline void ProduceVector(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                                GM_ADDR dt, GM_ADDR cu, GM_ADDR workspace, GM_ADDR config,
                                                Counts counts, float lower, uint32_t realHeads, uint32_t activeAic)
    {
        const uint32_t stripes = 8U / realHeads;
        const uint32_t SupplyCount = 2U * activeAic;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, UbBytes + 8 * KiB);
        auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
        AscendC::Duplicate(indices, uint32_t(512), 2048);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (uint32_t b = 0; b < 8; ++b)
            for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
        InitSolveTables(ub);
        const float negEig = InitHeadGateCache(ub, alog, dt, AscendC::GetBlockIdx() % realHeads, realHeads);
        ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
        ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
        const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
        GM_ADDR flags = workspace + Flags(Owners);
        Cursor cursors[2] = {{0, 0}, {stripes == 2U ? 0U : 1U, 0}};
        __gm__ uint32_t* stripeBits = nullptr;
        uint32_t stripeMask[4];
        if (stripes == 2U) {
            stripeBits = StripeBitsPtr(workspace, config);
            LoadStripeMask(workspace, config, uint32_t(packet->sequences), stripeMask, stripes);
        }
        AscendC::GlobalTensor<float> ggPref, bgPref;
        ggPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
        bgPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
        const uint32_t total = realHeads * (counts.first + counts.second);
        const uint32_t minCount = counts.first < counts.second ? counts.first : counts.second;
        const uint32_t balancedLimit = (stripes == 1U) ? total : (realHeads * 2U * minCount);
        uint32_t f = AscendC::GetBlockIdx();
        if (f < total) {
            Job j = Decode(f, counts, realHeads);
            if (stripes == 2U)
                j = LocateStriped(j, cu, uint32_t(packet->sequences), cursors[j.stripe], stripeBits, stripeMask);
            else
                j = Locate(j, cu, uint32_t(packet->sequences), cursors[j.stripe], stripes);
            bool hasPrev = false, gatePrefetched = false, mte3Pending = false;
            uint32_t prevF = 0, prevBank = 0;
            __gm__ int32_t *defFP = nullptr, *defGP = nullptr, *defSP = nullptr;
            int32_t defFE = 0, defSE = 0;
            for (uint32_t n = 0;; ++n) {
                const bool curDefer = (f < balancedLimit);
                if (j.local >= Slots)
                    for (uint32_t b = 0; b < Bands; ++b)
                        PcWaitEpoch(
                            PcFreeEpochPtr(flags, 2 * ConsumerCount, j.local % Slots, 2 * (j.owner * Bands + b)),
                            j.local / Slots);
                const uint32_t bank = n & 1U;
                const bool publishNow = !(curDefer && hasPrev);
                __gm__ int32_t* pSD = nullptr;
                int32_t pSE = 0;
                GM_ADDR pSGm = nullptr;
                if (curDefer && hasPrev) {
                    const auto pj = Decode(prevF, counts, realHeads);
                    const uint32_t pSlot = pj.local % Slots;
                    pSD = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.owner + 1);
                    pSE = int32_t(pj.local / Slots + 1);
                    pSGm = workspace + uint64_t(pj.owner) * HeadBytes + pSlot * RecordBytes + Score;
                }
                const bool scorePref =
                    (j.rows < 32) ? PrepareJob<true, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower,
                                                        negEig, false, publishNow, false, nullptr, nullptr, 0, nullptr,
                                                        0, pSD, pSE, pSGm, realHeads)
                                  : PrepareJob<false, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower,
                                                         negEig, gatePrefetched, publishNow, mte3Pending, defFP, defGP,
                                                         defFE, defSP, defSE, pSD, pSE, pSGm, realHeads);
                mte3Pending = false;
                defFP = nullptr;
                defGP = nullptr;
                defSP = nullptr;
                const uint32_t nf = f + SupplyCount;
                const bool hasNext = (nf < total);
                Job nj{};
                bool nextPrefetch = false;
                if (hasNext) {
                    nj = Decode(nf, counts, realHeads);
                    if (stripes == 2U)
                        nj = LocateStriped(nj, cu, uint32_t(packet->sequences), cursors[nj.stripe], stripeBits,
                                           stripeMask);
                    else
                        nj = Locate(nj, cu, uint32_t(packet->sequences), cursors[nj.stripe], stripes);
                    nextPrefetch = (nj.rows == 32);
                }
                if (curDefer) {
                    const bool nextInBalanced = (hasNext && nf < balancedLimit);
                    if (hasPrev) {
                        const uint32_t curSlot = j.local % Slots, curEpoch = j.local / Slots + 1;
                        __gm__ int32_t* curFP = PcFactorEpochPtr(flags, 2 * ConsumerCount, curSlot, 2 * j.owner);
                        __gm__ int32_t* curGP = nullptr;
                        if (nextInBalanced && nextPrefetch) {
                            const auto pj = Decode(prevF, counts, realHeads);
                            const uint32_t pSlot = pj.local % Slots, pEpoch = pj.local / Slots + 1;
                            SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, true, nj.token, nj.head,
                                     nullptr, nullptr, 0, true, false, scorePref, realHeads);
                            mte3Pending = true;
                            defFP = curFP;
                            defGP = curGP;
                            defFE = int32_t(curEpoch);
                            defSP = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.owner);
                            defSE = int32_t(pEpoch);
                        } else {
                            SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, false, 0, 0, curFP, curGP,
                                     int32_t(curEpoch), false, false, scorePref, realHeads);
                        }
                        gatePrefetched = (nextInBalanced && nextPrefetch);
                    } else {
                        gatePrefetched = false;
                    }
                    if (hasNext && !nextInBalanced) {
                        // Flush current balanced chunk before entering single-stripe tail (W_h=10, Slots=16).
                        SolveOne(ub, workspace, counts, f, bank, ggPref, bgPref, nextPrefetch, nj.token, nj.head,
                                 nullptr, nullptr, 0, false, true, false, realHeads);
                        gatePrefetched = nextPrefetch;
                        hasPrev = false;
                    } else {
                        prevF = f;
                        prevBank = bank;
                        hasPrev = true;
                    }
                } else {
                    SolveOne(ub, workspace, counts, f, bank, ggPref, bgPref, nextPrefetch, nj.token, nj.head, nullptr,
                             nullptr, 0, false, false, false, realHeads);
                    gatePrefetched = nextPrefetch;
                }
                if (!hasNext) break;
                f = nf;
                j = nj;
            }
            if (hasPrev)
                SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, false, 0, 0, nullptr, nullptr, 0,
                         false, true, false, realHeads);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
#if defined(__DAV_C220_CUBE__)
    static __aicore__ inline void ProduceScoreCube(GM_ADDR workspace, Counts counts, uint32_t activeAic,
                                                   uint32_t realHeads = 4U)
    {
        const uint32_t stripes = 8U / realHeads;
        const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::A1> l1;
        AscendC::TBuf<AscendC::TPosition::A2> l0a;
        AscendC::TBuf<AscendC::TPosition::B2> l0b;
        AscendC::TBuf<AscendC::TPosition::CO1> l0c;
        pipe.InitBuffer(l1, L1Bytes);
        pipe.InitBuffer(l0a, 32 * KiB);
        pipe.InitBuffer(l0b, 32 * KiB);
        pipe.InitBuffer(l0c, L0CBytes);
        auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
        auto cc = l0c.Get<float>();
        const uint32_t total = realHeads * (counts.first + counts.second);
        if (Repair::Group() >= total) return;
        const uint32_t minCount = counts.first < counts.second ? counts.first : counts.second;
        const uint32_t balancedLimit = (stripes == 1U) ? total : (realHeads * 2U * minCount);
        ScorePipeFused64 sp;
        sp.Init(pipe, nz, aa, bb, cc);
        GM_ADDR flags = workspace + Flags(Heads);
        AscendC::GlobalTensor<bfloat16_t> record, nextRec;
        AscendC::GlobalTensor<float> score;
        bool hasPending = false;
        uint32_t pSlot = 0, pOwner = 0, pEpoch = 0, pBank = 0, unbarried = 0;
        for (uint32_t f = Repair::Group(), n = 0; f < total; f += ProducerCount, ++n) {
            const uint32_t barrierBatch = (f < balancedLimit) ? 4U : 1U;
            const auto j = Decode(f, counts, realHeads);
            const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1, b = n & 1U;
            GM_ADDR rec = workspace + uint64_t(j.owner) * HeadBytes + slot * RecordBytes;
            record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
            if (AscendC::ReadGmByPassDCache<int32_t>(
                    PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1)) < int32_t(epoch)) {
                if (hasPending) {
                    sp.WaitStore(pBank);
                    AscendC::WriteGmByPassDCache<int32_t>(
                        PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1), int32_t(pEpoch));
                    hasPending = false;
                    ++unbarried;
                }
                if (unbarried) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    unbarried = 0;
                }
                PcWaitEpoch(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1), epoch);
            }
            sp.LoadToBank(b, record);
            sp.IssueCompute(b, score);
            if (hasPending) {
                sp.WaitStore(pBank);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1),
                                                      int32_t(pEpoch));
                ++unbarried;
                if (unbarried >= barrierBatch) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    unbarried = 0;
                }
            }
            pSlot = slot;
            pOwner = j.owner;
            pEpoch = epoch;
            pBank = b;
            hasPending = true;
        }
        if (hasPending) {
            sp.WaitStore(pBank);
            AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1),
                                                  int32_t(pEpoch));
            ++unbarried;
        }
        if (unbarried) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        sp.Finish(pipe);
    }
    static __aicore__ inline void ConsumeCube(GM_ADDR v, GM_ADDR initial, GM_ADDR workspace, GM_ADDR output,
                                              GM_ADDR final, GM_ADDR config, GM_ADDR cu, Counts counts,
                                              uint32_t realHeads, uint32_t activeAic, GM_ADDR ckptOffsets = nullptr,
                                              GM_ADDR ckptCanonical = nullptr)
    {
        const uint32_t stripes = 8U / realHeads;
        const uint32_t ProducerCount = activeAic - ConsumerCount, SupplyCount = 2U * activeAic;
        const auto* ckptOff = reinterpret_cast<const __gm__ int64_t*>(ckptOffsets);

        const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
        const uint32_t heads = Owners, ordinal = Repair::Group() - ProducerCount, owner = ordinal / Bands;
        const uint32_t head = owner % realHeads, band = ordinal % Bands;
        const uint32_t ownerChunks = owner / realHeads == 0 ? counts.first : counts.second;
        const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
        const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
        Cursor cursor{stripes == 2U ? 0U : owner / realHeads, 0};
        __gm__ uint32_t* stripeBits = nullptr;
        uint32_t stripeMask[4];
        if (stripes == 2U) {
            stripeBits = StripeBitsPtr(workspace, config);
            LoadStripeMask(workspace, config, uint32_t(packet->sequences), stripeMask, stripes);
        }
        GM_ADDR scratch = workspace + Scratch(heads) + ordinal * RecordBytes;
        GM_ADDR flags = workspace + Flags(heads);
        AscendC::TPipe pipe;
        AscendC::GlobalTensor<bfloat16_t> state, corr, dbf, record, out;
        AscendC::GlobalTensor<float> df;
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + State));
        corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Ccorr));
        dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + Score));
        df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch + D));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        AscendC::TBuf<AscendC::TPosition::A1> l1;
        AscendC::TBuf<AscendC::TPosition::A2> l0a;
        AscendC::TBuf<AscendC::TPosition::B2> l0b;
        AscendC::TBuf<AscendC::TPosition::CO1> l0c;
        pipe.InitBuffer(l1, 144 * KiB);
        pipe.InitBuffer(l0a, 64 * KiB);
        pipe.InitBuffer(l0b, 56 * KiB);
        pipe.InitBuffer(l0c, 128 * KiB);
        static_assert(Columns <= 64);
        auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
        auto cc = l0c.Get<float>();
        ConsumeCubePipeEvents ev;
        ev.Init(pipe);
        AscendC::GlobalTensor<bfloat16_t> zeroSeed;
        zeroSeed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Owners)));
        AscendC::GlobalTensor<bfloat16_t> zero;
        zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(heads)));
        LoadProjectState128(nz[48 * KiB / 2], zero);
        AscendC::GlobalTensor<bfloat16_t> identity;
        identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Heads) + 32 * KiB));
        LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        ev.Prime();
        for (uint32_t local = 0; local < ownerChunks; ++local) {
            Job job{head, owner / realHeads, owner, local, 0, 0, 0, 0};
            if (stripes == 2U)
                job = LocateStriped(job, cu, uint32_t(packet->sequences), cursor, stripeBits, stripeMask);
            else
                job = Locate(job, cu, uint32_t(packet->sequences), cursor, stripes);
            const bool reset = job.realLocal == 0;
            const bool sequenceEnd = job.token + job.rows == uint32_t(boundaries[job.sequence + 1]);
            const uint32_t step = local, task = owner;
            const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1;
            const uint32_t outputRows = job.rows, outputToken = job.token;
            auto currentOut = out;
            GM_ADDR rec = workspace + uint64_t(task) * HeadBytes + slot * RecordBytes;
            record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
            PcWaitEpochBackoff(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
            const uint32_t oldH = (80 + 32 * (step & 1U)) * KiB / 2, newH = (112 - 32 * (step & 1U)) * KiB / 2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
            LoadProjectFactor32(nz, record[KplusP / 2]);
            AscendC::Nd2NzParams bv{};
            bv.ndNum = 1;
            bv.nValue = 32;
            bv.dValue = Columns;
            bv.srcDValue = 128;
            bv.dstNzNStride = 1;
            bv.dstNzC0Stride = 32;
            AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
            if (reset) {
                if (step > 0) AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(ev.hResetFree));
                if (cfg->hasInitial)
                    FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH], initial, job.sequence, realHeads, head, band);
                else
                    LoadProjectState128<Columns>(nz[oldH], zeroSeed);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
            LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
            LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
            AscendC::DataCopyParams diag{8, 16, 0, 128};
            AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
            BulkLeft<32, 128>(aa, nz);
            BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
            BulkRight<128, Columns>(bb, nz[oldH]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
            AscendC::MmadParams mm{};
            mm.m = 32;
            mm.n = Columns;
            mm.k = 128;
            mm.cmatrixInitVal = true;
            AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
            mm.k = 32;
            mm.cmatrixInitVal = false;
            AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
            auto cp = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
            cp.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
            BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
            BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
            BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
            mm.m = 32;
            mm.k = 128;
            mm.cmatrixInitVal = true;
            AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
            mm.m = 128;
            AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
            PcWaitEpochBackoff(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * task), epoch);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
            AscendC::Nd2NzParams ma{};
            ma.ndNum = 1;
            ma.nValue = 32;
            ma.dValue = 32;
            ma.srcDValue = 32;
            ma.dstNzNStride = 1;
            ma.dstNzC0Stride = 32;
            AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
            AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
            BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
            BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
            BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
            mm.m = 32;
            mm.k = 32;
            mm.cmatrixInitVal = true;
            AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
            auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
            y.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
            BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
            mm.m = 128;
            mm.cmatrixInitVal = false;
            AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
            mm.m = 32;
            AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
            auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
            h.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
            if (step + 1 < ownerChunks && sequenceEnd)
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(ev.hResetFree));
            if (cfg->exportState && sequenceEnd) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    final +
                    ((uint64_t(job.sequence) * realHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
                auto hg = h;
                hg.dstStride = 128;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            }
            if (ckptCanonical != nullptr && ckptOff != nullptr) {
                const uint32_t ckptChunks = uint32_t(ckptOff[job.sequence] >> 5);
                if (ckptChunks > 0U && job.realLocal + 1U == ckptChunks) {
                    AscendC::GlobalTensor<bfloat16_t> aux;
                    aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                        ckptCanonical +
                        ((uint64_t(job.sequence) * realHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
                    auto hg = h;
                    hg.dstStride = 128;
                    AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
                }
            }
            auto o = AscendC::FixpipeParamsV220(Columns, outputRows, 32, realHeads * 128, false);
            o.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
                currentOut[(uint64_t(outputToken) * realHeads + head) * 128 + band * Columns], cc, o);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
            AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                                  int32_t(epoch));
            if ((step & 3U) == 3U || step + 1 == ownerChunks) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        ev.Drain();
        ev.Release(pipe);
    }
#endif
    static __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                      GM_ADDR dt, GM_ADDR initial, GM_ADDR cu, GM_ADDR workspace, GM_ADDR output,
                                      GM_ADDR final, GM_ADDR publicFinal, GM_ADDR config, float lower,
                                      uint32_t realHeads, uint32_t activeAic, GM_ADDR ckptOffsets = nullptr,
                                      GM_ADDR ckptCanonical = nullptr)
    {
        const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
        const uint32_t stripes = 8U / realHeads;
        CoreH8CubeCorr::Initialize(workspace, Owners, activeAic);
#if defined(__DAV_C220_VEC__)
        CountSequences(workspace, config, cu, stripes);
#endif
        AscendC::SyncAll<false>();
        const Counts counts = ReadCounts(workspace, config);
        const bool valid = (realHeads == 4U || realHeads == 8U) && packet->heads == realHeads &&
                           packet->sequences > 0 && cu != nullptr && counts.first + counts.second > 0;
        if (valid) {
#if defined(__DAV_C220_VEC__)
            ProduceVector(q, k, v, g, beta, alog, dt, cu, workspace, config, counts, lower, realHeads, activeAic);
#elif defined(__DAV_C220_CUBE__)
            if (Repair::Group() < (activeAic - ConsumerCount))
                ProduceScoreCube(workspace, counts, activeAic, realHeads);
            else
                ConsumeCube(v, initial, workspace, output, final, config, cu, counts, realHeads, activeAic, ckptOffsets,
                            ckptCanonical);
#endif
        }
        if (valid && packet->exportState) {
            AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
            ExportCanonical(final, publicFinal, config, activeAic, realHeads);
#endif
        }
    }
};
}  // namespace KdaForward::Arch22::Chunk32

namespace KdaForward::Arch22::Chunk32::CoreH4DenseCp {
constexpr uint32_t RealHeads = 4, Owners = 8, Bands = 2, Columns = 64, ConsumerCount = Owners * Bands,
                   PcSlots = NativeSlots16Layout::Slots;
constexpr uint32_t HeadBytes = CoreH8CubeCorr::HeadBytes;
constexpr uint32_t NumP2Ckpts = FlashKdaC32Cp::NumP2Ckpts;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
{
    return CoreH8CubeCorr::PcFreeEpochPtr(b, a, s, i);
}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
{
    return CoreH8CubeCorr::PcFactorEpochPtr(b, a, s, i);
}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR b, uint32_t a, uint32_t s, uint32_t i)
{
    return CoreH8CubeCorr::PcSolveEpochPtr(b, a, s, i);
}
__aicore__ inline uint64_t Scratch(uint32_t h)
{
    return CoreH8CubeCorr::Scratch(h);
}
__aicore__ inline uint64_t Flags(uint32_t h)
{
    return CoreH8CubeCorr::Flags(h);
}
__aicore__ inline uint64_t Identity(uint32_t h)
{
    return CoreH8CubeCorr::Identity(h);
}
using Config = CoreH8CubeCorr::Config;

__aicore__ inline uint32_t P2CkptRel(uint32_t c)
{
    constexpr uint32_t kRels[NumP2Ckpts] = {16U,  32U,  48U,  64U,  96U,  128U, 160U, 192U, 224U,
                                            256U, 288U, 320U, 352U, 384U, 448U, 512U, 768U, 1024U};
    return c < NumP2Ckpts ? kRels[c] : 2048U;
}
struct Split {
    uint32_t warm, mid, s1Start, c0, c1;
};
__aicore__ inline Split ComputeSplit(uint32_t chunks)
{
    const uint32_t rawWarm = (chunks / 8U) & ~15U;
    const uint32_t clampedWarm = rawWarm < 64U ? 64U : (rawWarm > 384U ? 384U : rawWarm);
    const uint32_t warm = (chunks >= 256U) ? clampedWarm : (chunks / 4U);
    const uint32_t mid = (chunks + warm) / 2U;
    const uint32_t s1Start = mid - warm;
    return {warm, mid, s1Start, mid, chunks - s1Start};
}
struct JobP1 {
    uint32_t head, stripe, owner, local, chunk;
};
__aicore__ inline JobP1 DecodeP1(uint32_t f, Split sp)
{
    const uint32_t ordinal = f / RealHeads, head = f % RealHeads;
    const uint32_t m = sp.c0 < sp.c1 ? sp.c0 : sp.c1;
    const uint32_t stripe = ordinal < 2U * m ? (ordinal & 1U) : uint32_t(sp.c1 > sp.c0);
    const uint32_t local = ordinal < 2U * m ? (ordinal >> 1) : (ordinal - m);
    const uint32_t owner = stripe * RealHeads + head;
    const uint32_t chunk = (stripe == 0U) ? local : (sp.s1Start + local);
    return {head, stripe, owner, local, chunk};
}
// Sync flags layout (each slot 128B-aligned inside SyncFlagsOffset + 8192B):
// [0..7]   MidReady,   [8..15]  Ckpt0Ready, [16..23] BandEq (0=pending,1=eq,-1=neq),
// [24..31] P2Ready,    [32..39] P2Finished, [40..47] WatcherAck, [48..51] HeadConv,
// [52]     ActiveMaskPlus1 (0=pending, activeMask+1 when Check 0 done)
__aicore__ inline __gm__ int32_t* SyncSlotPtr(GM_ADDR ws, uint32_t slot)
{
    return reinterpret_cast<__gm__ int32_t*>(ws + FlashKdaC32Cp::SyncFlagsOffset + uint64_t(slot) * 128ULL);
}
__aicore__ inline __gm__ int32_t* MidReadyPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, i);
}
__aicore__ inline __gm__ int32_t* Ckpt0ReadyPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, 8U + i);
}
__aicore__ inline __gm__ int32_t* BandEqPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, 16U + i);
}
__aicore__ inline __gm__ int32_t* P2ReadyPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, 24U + i);
}
__aicore__ inline __gm__ int32_t* P2FinishedPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, 32U + i);
}
__aicore__ inline __gm__ int32_t* WatcherAckPtr(GM_ADDR ws, uint32_t i)
{
    return SyncSlotPtr(ws, 40U + i);
}
__aicore__ inline __gm__ int32_t* HeadConvPtr(GM_ADDR ws, uint32_t h)
{
    return SyncSlotPtr(ws, 48U + h);
}
__aicore__ inline __gm__ int32_t* ActiveMaskPtr(GM_ADDR ws)
{
    return SyncSlotPtr(ws, 52U);
}

__aicore__ inline GM_ADDR HMidAddr(GM_ADDR ws, uint32_t idx)
{
    return ws + FlashKdaC32Cp::HMidOffset + uint64_t(idx) * 16ULL * KiB;
}
__aicore__ inline GM_ADDR HCurAddr(GM_ADDR ws, uint32_t slot, uint32_t idx)
{
    return ws + FlashKdaC32Cp::HCurOffset + uint64_t(slot) * FlashKdaC32Cp::StateBytes + uint64_t(idx) * 16ULL * KiB;
}
__aicore__ inline GM_ADDR HCkptAddr(GM_ADDR ws, uint32_t ckpt, uint32_t idx)
{
    return ws + FlashKdaC32Cp::HCkptOffset + uint64_t(ckpt) * FlashKdaC32Cp::StateBytes + uint64_t(idx) * 16ULL * KiB;
}
__aicore__ inline uint32_t WaitActiveMask(GM_ADDR ws)
{
    uint64_t delay = 128;
    int32_t v = 0;
    while ((v = AscendC::ReadGmByPassDCache<int32_t>(ActiveMaskPtr(ws))) <= 0) {
        const uint64_t retry = AscendC::GetSystemCycle() + delay;
        while (AscendC::GetSystemCycle() < retry) {
        }
        if (delay < 512) delay = delay * 2;
    }
    return uint32_t(v - 1);
}
__aicore__ inline bool AllHeadsConverged(GM_ADDR ws, uint32_t activeMask)
{
    for (uint32_t h = 0; h < RealHeads; ++h) {
        if ((activeMask & (1U << h)) != 0U && AscendC::ReadGmByPassDCache<int32_t>(HeadConvPtr(ws, h)) == 0)
            return false;
    }
    return true;
}
__aicore__ inline bool PcWaitEpochOrStop(__gm__ int32_t* epoch, uint32_t expected, __gm__ int32_t* stop)
{
    uint64_t delay = 64;
    while (AscendC::ReadGmByPassDCache<int32_t>(epoch) < int32_t(expected)) {
        if (AscendC::ReadGmByPassDCache<int32_t>(stop) != 0) return false;
        const uint64_t retry = AscendC::GetSystemCycle() + delay;
        while (AscendC::GetSystemCycle() < retry) {
        }
        if (delay < 256) delay = delay * 2;
    }
    return true;
}
__aicore__ inline bool PcWaitEpochBackoffOrStop(__gm__ int32_t* epoch, uint32_t expected, __gm__ int32_t* stop)
{
    uint64_t delay = 16;
    while (AscendC::ReadGmByPassDCache<int32_t>(epoch) < int32_t(expected)) {
        if (AscendC::ReadGmByPassDCache<int32_t>(stop) != 0) return false;
        const uint64_t retry = AscendC::GetSystemCycle() + delay;
        while (AscendC::GetSystemCycle() < retry) {
        }
        if (delay < 64) delay = delay * 2;
    }
    return true;
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void InitSyncFlags(GM_ADDR workspace, uint32_t wid)
{
    // Use idle AIVs [2..7] during Initialize (group==0 is [0..1], consumers are [8..39]).
    if (wid >= 2U && wid < 8U) {
        const uint32_t k = wid - 2U;
        for (uint32_t slot = k; slot < 53U; slot += 6U) {
            AscendC::WriteGmByPassDCache<int32_t>(SyncSlotPtr(workspace, slot), 0);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}
__aicore__ inline void ResetOwners03Flags(GM_ADDR workspace, uint32_t wid)
{
    if (wid >= 8U && wid < 24U) {
        const uint32_t k = wid - 8U, consumer = k / 2U, lane = k % 2U, head = consumer / Bands, band = consumer % Bands;
        GM_ADDR flags = workspace + Flags(Owners);
        for (uint32_t slot = 0; slot < PcSlots; ++slot) {
            AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * consumer + lane),
                                                  0);
            if (band == 0U) {
                AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + lane),
                                                      0);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}
__aicore__ inline bool CompareBandExact(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR lhsAddr,
                                        GM_ADDR rhsAddr)
{
    auto a = ub.GetWithOffset<int16_t>(8192, 0), b = ub.GetWithOffset<int16_t>(8192, 16 * KiB);
    AscendC::GlobalTensor<int16_t> ga, gb;
    ga.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(lhsAddr));
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(rhsAddr));
    AscendC::DataCopy(a, ga, 8192);
    AscendC::DataCopy(b, gb, 8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Sub(a, a, b, 8192);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[4096], 4096);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[2048], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[1024], 1024);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[512], 512);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[256], 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(a, a, a[128], 128);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    uint64_t diff = 0ULL;
    auto words = a.ReinterpretCast<uint64_t>();
    for (uint32_t i = 0; i < 32U; ++i) diff |= words.GetValue(i);
    return diff == 0ULL;
}
__aicore__ inline void FinishCheck0(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace, uint32_t worker)
{
    // Earliest-finishing AIVs [32..39] run Check 0; AIV 32 packs single-word ActiveMaskPtr.
    if (worker >= 32U && worker < 40U) {
        const uint32_t hb = worker - 32U;
        PcWaitEpoch(MidReadyPtr(workspace, hb), 1U);
        PcWaitEpoch(Ckpt0ReadyPtr(workspace, hb), 1U);
        const bool eq = CompareBandExact(ub, HMidAddr(workspace, hb), HCkptAddr(workspace, 0U, hb));
        AscendC::WriteGmByPassDCache<int32_t>(BandEqPtr(workspace, hb), eq ? 1 : -1);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if (hb == 0U) {
            uint32_t mask = eq ? 0U : 1U;
            for (uint32_t i = 1U; i < 8U; ++i) {
                int32_t v = 0;
                while ((v = AscendC::ReadGmByPassDCache<int32_t>(BandEqPtr(workspace, i))) == 0) {
                    const uint64_t retry = AscendC::GetSystemCycle() + 16;
                    while (AscendC::GetSystemCycle() < retry) {
                    }
                }
                if (v < 0) mask |= (1U << (i >> 1));
            }
            AscendC::WriteGmByPassDCache<int32_t>(ActiveMaskPtr(workspace), int32_t(mask + 1U));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
}
__aicore__ inline bool PrepareOneP1(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
                                    AscendC::GlobalTensor<bfloat16_t> qg, AscendC::GlobalTensor<bfloat16_t> kg,
                                    AscendC::GlobalTensor<bfloat16_t> vg, AscendC::GlobalTensor<float> gg,
                                    AscendC::GlobalTensor<float> bg, GM_ADDR workspace, const JobP1& j, uint32_t bank,
                                    float lower, float negEig, bool gatePrefetched, bool publishNow,
                                    bool prevMte3Pending, __gm__ int32_t* defFP, __gm__ int32_t* defGP, int32_t defFE,
                                    __gm__ int32_t* defSP, int32_t defSE, __gm__ int32_t* prevScoreDonePtr,
                                    int32_t prevScoreEpoch, GM_ADDR prevScoreGm)
{
    const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1U;
    GM_ADDR flags = workspace + Flags(Owners);
    GM_ADDR rec = workspace + uint64_t(j.owner) * HeadBytes + slot * RecordBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
    PrepareGateAndFactors32Fast<false, true, true>(ub, qg, kg, gg, bg, record, j.chunk * 32U, j.head, RealHeads, bank,
                                                   lower, negEig,
                                                   PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1),
                                                   int32_t(epoch), Chunk, gatePrefetched, prevMte3Pending, vg);
    const bool sp = CoreH8CubeCorr::ScaleCubeCorr(
        ub, vg, record, j.chunk, j.head, bank, PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1),
        int32_t(epoch), publishNow, defFP, defGP, defFE, defSP, defSE, prevScoreDonePtr, prevScoreEpoch, prevScoreGm);
    if (publishNow) {
        AscendC::WriteGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner),
                                              int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    return sp;
}
__aicore__ inline bool SolveOneP1(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace, const JobP1& j,
                                  uint32_t bank, AscendC::GlobalTensor<float> gg, AscendC::GlobalTensor<float> bg,
                                  bool prefetchNext, uint32_t nextToken, uint32_t nextHead,
                                  __gm__ int32_t* deferFactorPtr = nullptr, int32_t deferFactorEpoch = 0,
                                  bool deferMte3 = false, bool needVWait = false, bool scorePrefetched = false,
                                  __gm__ int32_t* stopPtr = nullptr)
{
    const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1U;
    GM_ADDR flags = workspace + Flags(Owners);
    GM_ADDR rec = workspace + uint64_t(j.owner) * HeadBytes + slot * RecordBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
    constexpr uint32_t x = WorkUb;
    auto betas = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto scores = ub.GetWithOffset<float>(2048, x), inverse = ub.GetWithOffset<float>(1024, x + 8 * KiB),
         lower = ub.GetWithOffset<float>(1024, x + 12 * KiB);
    auto neg = ub.GetWithOffset<float>(32, x + 16 * KiB), row = ub.GetWithOffset<float>(32, x + 16 * KiB + 128);
    auto indices = ub.GetWithOffset<int32_t>(1024, x + 20 * KiB);
    auto gathered = ub.GetWithOffset<float>(1024, x + 24 * KiB), coeff = ub.GetWithOffset<float>(7936, x + 28 * KiB);
    auto mo = ub.GetWithOffset<bfloat16_t>(1024, x + 108 * KiB + 256),
         ao = ub.GetWithOffset<bfloat16_t>(1024, x + 110 * KiB + 512);
    if (!scorePrefetched) {
        if (stopPtr != nullptr) {
            if (!PcWaitEpochOrStop(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1), epoch, stopPtr))
                return false;
        } else {
            PcWaitEpoch(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1), epoch);
        }
        if (needVWait) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        }
        AscendC::DataCopy(scores, score, 2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    }
    if (prefetchNext) PrefetchGateBeta32Fast<false>(ub, gg, bg, nextToken, nextHead, RealHeads);
    SolveScore32Fast<true>(ub, scores, betas, inverse, lower, coeff, row, indices.ReinterpretCast<float>(), gathered,
                           neg, mo, ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA / 2], mo, 1024);
    AscendC::DataCopy(record[MA / 2 + 1024], ao, 1024);
    if (deferMte3) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        return true;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if (deferFactorPtr != nullptr) AscendC::WriteGmByPassDCache<int32_t>(deferFactorPtr, deferFactorEpoch);
    AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner), int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    return true;
}
__aicore__ inline void ProduceVectorP1AndCheck0(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                                GM_ADDR dt, GM_ADDR workspace, Split sp, uint32_t worker, float lower,
                                                uint32_t activeAic)
{
    const uint32_t SupplyCount = 2U * activeAic;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const float negEig = InitHeadGateCache(ub, alog, dt, worker % RealHeads, RealHeads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg, kg, vg;
    AscendC::GlobalTensor<float> gg, bg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    GM_ADDR flags = workspace + Flags(Owners);
    const uint32_t total = RealHeads * (sp.c0 + sp.c1);
    const uint32_t minC = sp.c0 < sp.c1 ? sp.c0 : sp.c1;
    const uint32_t balancedLimit = RealHeads * 2U * minC;
    bool hasPrev = false, gatePrefetched = false, mte3Pending = false;
    JobP1 prevJ{};
    uint32_t prevBank = 0;
    __gm__ int32_t *defFP = nullptr, *defGP = nullptr, *defSP = nullptr;
    int32_t defFE = 0, defSE = 0;
    for (uint32_t f = worker, n = 0; f < total; f += SupplyCount, ++n) {
        const bool curDefer = (f < balancedLimit);
        const JobP1 j = DecodeP1(f, sp);
        const uint32_t bank = n & 1U;
        if (j.local >= PcSlots)
            for (uint32_t b = 0; b < Bands; ++b)
                PcWaitEpoch(PcFreeEpochPtr(flags, 2 * ConsumerCount, j.local % PcSlots, 2 * (j.owner * Bands + b)),
                            j.local / PcSlots);
        const bool publishNow = !(curDefer && hasPrev);
        __gm__ int32_t* pSD = nullptr;
        int32_t pSE = 0;
        GM_ADDR pSGm = nullptr;
        if (curDefer && hasPrev) {
            const uint32_t pSlot = prevJ.local % PcSlots;
            pSD = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * prevJ.owner + 1);
            pSE = int32_t(prevJ.local / PcSlots + 1U);
            pSGm = workspace + uint64_t(prevJ.owner) * HeadBytes + pSlot * RecordBytes + Score;
        }
        const bool scorePref = PrepareOneP1(ub, qg, kg, vg, gg, bg, workspace, j, bank, lower, negEig, gatePrefetched,
                                            publishNow, mte3Pending, defFP, defGP, defFE, defSP, defSE, pSD, pSE, pSGm);
        mte3Pending = false;
        defFP = nullptr;
        defGP = nullptr;
        defSP = nullptr;
        const uint32_t nf = f + SupplyCount;
        const bool hasNext = (nf < total);
        uint32_t nextTok = 0, nextHead = 0;
        if (hasNext) {
            const JobP1 nj = DecodeP1(nf, sp);
            nextTok = nj.chunk * 32U;
            nextHead = nj.head;
        }
        if (curDefer) {
            const bool nextInBalanced = (hasNext && nf < balancedLimit);
            if (hasPrev) {
                const uint32_t curSlot = j.local % PcSlots, curEpoch = j.local / PcSlots + 1U;
                __gm__ int32_t* curFP = PcFactorEpochPtr(flags, 2 * ConsumerCount, curSlot, 2 * j.owner);
                if (nextInBalanced) {
                    const uint32_t pSlot = prevJ.local % PcSlots, pEpoch = prevJ.local / PcSlots + 1U;
                    SolveOneP1(ub, workspace, prevJ, prevBank, gg, bg, true, nextTok, nextHead, nullptr, 0, true, false,
                               scorePref);
                    mte3Pending = true;
                    defFP = curFP;
                    defFE = int32_t(curEpoch);
                    defSP = PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * prevJ.owner);
                    defSE = int32_t(pEpoch);
                } else {
                    SolveOneP1(ub, workspace, prevJ, prevBank, gg, bg, false, 0, 0, curFP, int32_t(curEpoch), false,
                               false, scorePref);
                }
                gatePrefetched = nextInBalanced;
            } else {
                gatePrefetched = false;
            }
            if (hasNext && !nextInBalanced) {
                SolveOneP1(ub, workspace, j, bank, gg, bg, true, nextTok, nextHead, nullptr, 0, false, true, false);
                gatePrefetched = true;
                hasPrev = false;
            } else {
                prevJ = j;
                prevBank = bank;
                hasPrev = true;
            }
        } else {
            SolveOneP1(ub, workspace, j, bank, gg, bg, hasNext, nextTok, nextHead, nullptr, 0, false, true, false);
            gatePrefetched = hasNext;
        }
    }
    if (hasPrev) SolveOneP1(ub, workspace, prevJ, prevBank, gg, bg, false, 0, 0, nullptr, 0, false, true, false);
    FinishCheck0(ub, workspace, worker);
}
__aicore__ inline void WatcherP2(GM_ADDR workspace, uint32_t seg1Remain, uint32_t activeMask, uint32_t wid)
{
    const uint32_t head = wid / 2U;
    if ((activeMask & (1U << head)) == 0U) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * KiB);
    __gm__ int32_t* p2Ready = P2ReadyPtr(workspace, wid);
    __gm__ int32_t* p2Fin = P2FinishedPtr(workspace, wid);
    __gm__ int32_t* headConv = HeadConvPtr(workspace, head);
    bool myEq = (AscendC::ReadGmByPassDCache<int32_t>(BandEqPtr(workspace, wid)) > 0);
    for (uint32_t c = 0; c < NumP2Ckpts && P2CkptRel(c) < seg1Remain; ++c) {
        while (AscendC::ReadGmByPassDCache<int32_t>(p2Ready) < int32_t(c + 1U)) {
            if (AscendC::ReadGmByPassDCache<int32_t>(headConv) != 0 || AscendC::ReadGmByPassDCache<int32_t>(p2Fin) != 0)
                return;
            const uint64_t retry = AscendC::GetSystemCycle() + 512;
            while (AscendC::GetSystemCycle() < retry) {
            }
        }
        if (AscendC::ReadGmByPassDCache<int32_t>(headConv) != 0) return;
        if (!myEq) {
            if (CompareBandExact(ub, HCurAddr(workspace, c & 1U, wid), HCkptAddr(workspace, c + 1U, wid))) {
                myEq = true;
                AscendC::WriteGmByPassDCache<int32_t>(BandEqPtr(workspace, wid), 1);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            }
        }
        AscendC::WriteGmByPassDCache<int32_t>(WatcherAckPtr(workspace, wid), int32_t(c + 1U));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if (myEq && AscendC::ReadGmByPassDCache<int32_t>(BandEqPtr(workspace, wid ^ 1U)) > 0) {
            AscendC::WriteGmByPassDCache<int32_t>(headConv, 1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            return;
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void ProduceVectorP2(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                       GM_ADDR dt, GM_ADDR workspace, uint32_t chunkBase, uint32_t seg1Remain,
                                       const uint32_t (&activeHeads)[RealHeads], uint32_t activeCount,
                                       uint32_t activeMask, uint32_t wid, float lower, uint32_t activeAic)
{
    if (wid < 8U) {
        WatcherP2(workspace, seg1Remain, activeMask, wid);
        return;
    }
    const uint32_t maxWorkers = (2U * activeAic) - 8U;
    const uint32_t desired = 16U * activeCount;
    const uint32_t workers = desired < maxWorkers ? desired : maxWorkers;
    const uint32_t w = wid - 8U;
    const uint32_t stride = (workers / activeCount) * activeCount;
    if (w >= stride) return;
    const uint32_t total = activeCount * seg1Remain;
    if (w >= total) return;
    const uint32_t myHead = activeHeads[w % activeCount];
    __gm__ int32_t* stopPtr = HeadConvPtr(workspace, myHead);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const float negEig = InitHeadGateCache(ub, alog, dt, myHead, RealHeads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg, kg, vg;
    AscendC::GlobalTensor<float> gg, bg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    GM_ADDR flags = workspace + Flags(Owners);
    bool gatePrefetched = false;
    for (uint32_t f = w, n = 0; f < total; f += stride, ++n) {
        if (AscendC::ReadGmByPassDCache<int32_t>(stopPtr) != 0) break;
        const uint32_t local = f / activeCount, chunk = chunkBase + local, bank = n & 1U;
        const JobP1 j{myHead, 0U, myHead, local, chunk};
        bool ok = true;
        if (local >= PcSlots) {
            for (uint32_t b = 0; b < Bands; ++b) {
                if (!PcWaitEpochOrStop(
                        PcFreeEpochPtr(flags, 2 * ConsumerCount, local % PcSlots, 2 * (myHead * Bands + b)),
                        local / PcSlots, stopPtr)) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) break;
        PrepareOneP1(ub, qg, kg, vg, gg, bg, workspace, j, bank, lower, negEig, gatePrefetched, true, false, nullptr,
                     nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
        gatePrefetched = false;
        const bool hasNext = (f + stride < total);
        const uint32_t nextTok = hasNext ? (chunkBase + (f + stride) / activeCount) * 32U : 0U;
        if (!SolveOneP1(ub, workspace, j, bank, gg, bg, hasNext, nextTok, myHead, nullptr, 0, false, true, false,
                        stopPtr))
            break;
        gatePrefetched = hasNext;
    }
    if (gatePrefetched) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceScoreCubeP1(GM_ADDR workspace, Split sp, uint32_t activeAic)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, L1Bytes);
    pipe.InitBuffer(l0a, 32 * KiB);
    pipe.InitBuffer(l0b, 32 * KiB);
    pipe.InitBuffer(l0c, L0CBytes);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    const uint32_t total = RealHeads * (sp.c0 + sp.c1);
    if (Repair::Group() >= total) return;
    const uint32_t minC = sp.c0 < sp.c1 ? sp.c0 : sp.c1;
    const uint32_t balancedLimit = RealHeads * 2U * minC;
    ScorePipeFused64 spipe;
    spipe.Init(pipe, nz, aa, bb, cc);
    GM_ADDR flags = workspace + Flags(Owners);
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    bool hasPending = false;
    uint32_t pSlot = 0, pOwner = 0, pEpoch = 0, pBank = 0, unbarried = 0;
    for (uint32_t f = Repair::Group(), n = 0; f < total; f += ProducerCount, ++n) {
        const uint32_t barrierBatch = (f < balancedLimit) ? 4U : 1U;
        const JobP1 j = DecodeP1(f, sp);
        const uint32_t slot = j.local % PcSlots, epoch = j.local / PcSlots + 1U, b = n & 1U;
        GM_ADDR rec = workspace + uint64_t(j.owner) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
        if (AscendC::ReadGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1)) <
            int32_t(epoch)) {
            if (hasPending) {
                spipe.WaitStore(pBank);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1),
                                                      int32_t(pEpoch));
                hasPending = false;
                ++unbarried;
            }
            if (unbarried) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                unbarried = 0;
            }
            PcWaitEpoch(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * j.owner + 1), epoch);
        }
        spipe.LoadToBank(b, record);
        spipe.IssueCompute(b, score);
        if (hasPending) {
            spipe.WaitStore(pBank);
            AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1),
                                                  int32_t(pEpoch));
            ++unbarried;
            if (unbarried >= barrierBatch) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                unbarried = 0;
            }
        }
        pSlot = slot;
        pOwner = j.owner;
        pEpoch = epoch;
        pBank = b;
        hasPending = true;
    }
    if (hasPending) {
        spipe.WaitStore(pBank);
        AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pOwner + 1),
                                              int32_t(pEpoch));
        ++unbarried;
    }
    if (unbarried) AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    spipe.Finish(pipe);
}
__aicore__ inline void ProduceScoreCubeP2(GM_ADDR workspace, uint32_t seg1Remain,
                                          const uint32_t (&activeHeads)[RealHeads], uint32_t activeCount,
                                          uint32_t activeMask, uint32_t activeAic)
{
    const uint32_t desiredProd = 2U * activeCount;
    const uint32_t activeProducers =
        desiredProd < (activeAic - ConsumerCount) ? desiredProd : (activeAic - ConsumerCount);
    if (Repair::Group() >= activeProducers) return;
    const uint32_t total = activeCount * seg1Remain;
    if (Repair::Group() >= total) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, L1Bytes);
    pipe.InitBuffer(l0a, 32 * KiB);
    pipe.InitBuffer(l0b, 32 * KiB);
    pipe.InitBuffer(l0c, L0CBytes);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ScorePipeFused64 spipe;
    spipe.Init(pipe, nz, aa, bb, cc);
    GM_ADDR flags = workspace + Flags(Owners);
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    bool hasPending = false;
    uint32_t pSlot = 0, pHead = 0, pEpoch = 0, pBank = 0;
    uint32_t bankIdx = 0U;
    for (uint32_t f = Repair::Group(); f < total; f += activeProducers) {
        const uint32_t head = activeHeads[f % activeCount], local = f / activeCount, slot = local % PcSlots,
                       epoch = local / PcSlots + 1U;
        __gm__ int32_t* stopPtr = HeadConvPtr(workspace, head);
        if (AscendC::ReadGmByPassDCache<int32_t>(stopPtr) != 0) {
            if (AllHeadsConverged(workspace, activeMask)) break;
            continue;
        }
        GM_ADDR rec = workspace + uint64_t(head) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
        if (AscendC::ReadGmByPassDCache<int32_t>(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + 1)) <
            int32_t(epoch)) {
            if (hasPending) {
                spipe.WaitStore(pBank);
                AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pHead + 1),
                                                      int32_t(pEpoch));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                hasPending = false;
            }
            if (!PcWaitEpochOrStop(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head + 1), epoch, stopPtr)) {
                if (AllHeadsConverged(workspace, activeMask)) break;
                continue;
            }
        }
        const uint32_t b = (bankIdx++) & 1U;
        spipe.LoadToBank(b, record);
        spipe.IssueCompute(b, score);
        if (hasPending) {
            spipe.WaitStore(pBank);
            AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pHead + 1),
                                                  int32_t(pEpoch));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        pSlot = slot;
        pHead = head;
        pEpoch = epoch;
        pBank = b;
        hasPending = true;
    }
    if (hasPending) {
        spipe.WaitStore(pBank);
        AscendC::WriteGmByPassDCache<int32_t>(PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pHead + 1),
                                              int32_t(pEpoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    spipe.Finish(pipe);
}
__aicore__ inline void ConsumeCubeP1(GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR config, Split sp,
                                     uint32_t activeAic, GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t ckptChunks =
        (ckptOffsets != nullptr) ? uint32_t(reinterpret_cast<const __gm__ int64_t*>(ckptOffsets)[0] >> 5) : 0U;
    const uint32_t chunks = uint32_t(cfg->chunks);
    const uint32_t ordinal = Repair::Group() - ProducerCount, owner = ordinal / Bands, band = ordinal % Bands;
    const uint32_t stripe = owner / RealHeads, head = owner % RealHeads, hbIdx = head * Bands + band;
    const uint32_t ownerChunks = (stripe == 0U) ? sp.c0 : sp.c1;
    GM_ADDR scratch = workspace + Scratch(Owners) + ordinal * RecordBytes;
    GM_ADDR flags = workspace + Flags(Owners);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state, record, out;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch + State));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    AscendC::TEventID ckptFix = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    if (stripe == 0U && cfg->hasInitial)
        FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[80 * KiB / 2], initial, 0, RealHeads, head, band);
    else
        LoadProjectState128<Columns>(nz[80 * KiB / 2], state);
    AscendC::GlobalTensor<bfloat16_t> zero;
    zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Owners)));
    LoadProjectState128(nz[48 * KiB / 2], zero);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Owners) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    uint32_t nextCkptIdx = 0U;
    for (uint32_t local = 0; local < ownerChunks; ++local) {
        const uint32_t chunk = (stripe == 0U) ? local : (sp.s1Start + local);
        const bool isWarmup = (stripe == 1U && local < sp.warm);
        const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1U;
        GM_ADDR rec = workspace + uint64_t(owner) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        PcWaitEpochBackoff(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner), epoch);
        const uint32_t oldH = (80 + 32 * (local & 1U)) * KiB / 2, newH = (112 - 32 * (local & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cp = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cp.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        PcWaitEpochBackoff(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner), epoch);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        bool signalMid = false, signalCkpt0 = false;
        if (stripe == 0U && local + 1U == sp.c0) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(HMidAddr(workspace, hbIdx)));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            signalMid = true;
        } else if (stripe == 1U) {
            if (local + 1U == sp.warm) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(HCkptAddr(workspace, 0U, hbIdx)));
                auto hg = h;
                hg.dstStride = Columns;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
                signalCkpt0 = true;
            } else if (local >= sp.warm && chunk + 1U < chunks) {
                const uint32_t rel = chunk - sp.mid + 1U;
                if (nextCkptIdx < NumP2Ckpts && rel == P2CkptRel(nextCkptIdx)) {
                    AscendC::GlobalTensor<bfloat16_t> aux;
                    aux.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(HCkptAddr(workspace, nextCkptIdx + 1U, hbIdx)));
                    auto hg = h;
                    hg.dstStride = Columns;
                    AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
                    ++nextCkptIdx;
                }
            }
            if (cfg->exportState && chunk + 1U == chunks) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(Owners) + hbIdx * RecordBytes));
                auto hg = h;
                hg.dstStride = Columns;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            }
        }
        if (!isWarmup && ckptCanonical != nullptr && ckptChunks > 0U && chunk + 1U == ckptChunks) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                ckptCanonical + (uint64_t(head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        if (!isWarmup) {
            auto o = AscendC::FixpipeParamsV220(Columns, 32, 32, RealHeads * 128, false);
            o.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
                out[(uint64_t(chunk) * 32U * RealHeads + head) * 128 + band * Columns], cc, o);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        if (local + 1U < ownerChunks)
            AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                                  int32_t(epoch));
        if (signalMid) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(MidReadyPtr(workspace, hbIdx), 1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if (signalCkpt0) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(Ckpt0ReadyPtr(workspace, hbIdx), 1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if ((local & 3U) == 3U && local + 1U < ownerChunks) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
    ev.Drain();
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(ckptFix);
    ev.Release(pipe);
}
__aicore__ inline void ConsumeCubeP2(GM_ADDR workspace, GM_ADDR output, GM_ADDR config, uint32_t chunkBase,
                                     uint32_t seg1Remain, uint32_t activeMask, uint32_t activeAic,
                                     GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const uint32_t ordinal = Repair::Group() - ProducerCount;
    if (ordinal >= 8U) return;
    const uint32_t head = ordinal / Bands, band = ordinal % Bands;
    if ((activeMask & (1U << head)) == 0U) return;
    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t ckptChunks =
        (ckptOffsets != nullptr) ? uint32_t(reinterpret_cast<const __gm__ int64_t*>(ckptOffsets)[0] >> 5) : 0U;
    GM_ADDR flags = workspace + Flags(Owners);
    __gm__ int32_t* stopPtr = HeadConvPtr(workspace, head);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> prevState, record, out;
    prevState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(HMidAddr(workspace, ordinal)));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    AscendC::TEventID ckptFix = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    LoadProjectState128<Columns>(nz[80 * KiB / 2], prevState);
    AscendC::GlobalTensor<bfloat16_t> zero;
    zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Owners)));
    LoadProjectState128(nz[48 * KiB / 2], zero);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + Identity(Owners) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    uint32_t nextCkptIdx = 0U;
    for (uint32_t local = 0; local < seg1Remain; ++local) {
        if (local >= 16U && (local & 15U) == 0U && AscendC::ReadGmByPassDCache<int32_t>(stopPtr) != 0) break;
        const uint32_t chunk = chunkBase + local, slot = local % PcSlots, epoch = local / PcSlots + 1U;
        GM_ADDR rec = workspace + uint64_t(head) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if (!PcWaitEpochBackoffOrStop(PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head), epoch, stopPtr))
            break;
        const uint32_t oldH = (80 + 32 * (local & 1U)) * KiB / 2, newH = (112 - 32 * (local & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cp = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cp.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        if (!PcWaitEpochBackoffOrStop(PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head), epoch, stopPtr)) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
            break;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        bool signalP2Ckpt = false;
        if (local + 1U == seg1Remain) {
            if (cfg->exportState) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(workspace + Scratch(Owners) + ordinal * RecordBytes));
                auto hg = h;
                hg.dstStride = Columns;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            }
        } else if (nextCkptIdx < NumP2Ckpts && local + 1U == P2CkptRel(nextCkptIdx)) {
            if (nextCkptIdx >= 2U) PcWaitEpochOrStop(WatcherAckPtr(workspace, ordinal), nextCkptIdx - 1U, stopPtr);
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(HCurAddr(workspace, nextCkptIdx & 1U, ordinal)));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            signalP2Ckpt = true;
        }
        if (ckptCanonical != nullptr && ckptChunks > 0U && chunk + 1U == ckptChunks) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                ckptCanonical + (uint64_t(head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        auto o = AscendC::FixpipeParamsV220(Columns, 32, 32, RealHeads * 128, false);
        o.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
            out[(uint64_t(chunk) * 32U * RealHeads + head) * 128 + band * Columns], cc, o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WriteGmByPassDCache<int32_t>(PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                              int32_t(epoch));
        if (signalP2Ckpt) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(P2ReadyPtr(workspace, ordinal), int32_t(nextCkptIdx + 1U));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            ++nextCkptIdx;
        } else if ((local & 3U) == 3U || local + 1U == seg1Remain) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
    ev.Drain();
    AscendC::WriteGmByPassDCache<int32_t>(P2FinishedPtr(workspace, ordinal), 1);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(ckptFix);
    ev.Release(pipe);
}
#endif
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                           GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final, GM_ADDR config,
                           GM_ADDR cu, float lower, uint32_t activeAic, GM_ADDR ckptOffsets = nullptr,
                           GM_ADDR ckptCanonical = nullptr)
{
    (void)cu;
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t chunks = uint32_t(cfg->chunks), group = Repair::Group();
    const Split sp = ComputeSplit(chunks);
    CoreH8CubeCorr::Initialize(workspace, Owners, activeAic);
#if defined(__DAV_C220_VEC__)
    const uint32_t wid = 2U * group + AscendC::GetSubBlockIdx();
    InitSyncFlags(workspace, wid);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if (group < ProducerCount)
        ProduceScoreCubeP1(workspace, sp, activeAic);
    else
        ConsumeCubeP1(initial, workspace, output, config, sp, activeAic, ckptOffsets, ckptCanonical);
#elif defined(__DAV_C220_VEC__)
    ProduceVectorP1AndCheck0(q, k, v, g, beta, alog, dt, workspace, sp, wid, lower, activeAic);
#endif
    const uint32_t activeMask = WaitActiveMask(workspace);
    const uint32_t seg1Remain = chunks - sp.mid;
    if (activeMask != 0U && seg1Remain > 0U) {
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        ResetOwners03Flags(workspace, wid);
#endif
        AscendC::SyncAll<false>();
        uint32_t activeHeads[RealHeads] = {0, 0, 0, 0}, activeCount = 0U;
        for (uint32_t h = 0; h < RealHeads; ++h)
            if ((activeMask & (1U << h)) != 0U) activeHeads[activeCount++] = h;
#if defined(__DAV_C220_CUBE__)
        if (group < ProducerCount)
            ProduceScoreCubeP2(workspace, seg1Remain, activeHeads, activeCount, activeMask, activeAic);
        else
            ConsumeCubeP2(workspace, output, config, sp.mid, seg1Remain, activeMask, activeAic, ckptOffsets,
                          ckptCanonical);
#elif defined(__DAV_C220_VEC__)
        ProduceVectorP2(q, k, v, g, beta, alog, dt, workspace, sp.mid, seg1Remain, activeHeads, activeCount, activeMask,
                        wid, lower, activeAic);
#endif
        if (cfg->exportState) AscendC::SyncAll<false>();
    } else if (cfg->exportState) {
        AscendC::SyncAll<false>();
    }
    if (cfg->exportState) {
#if defined(__DAV_C220_VEC__)
        if (wid < RealHeads) CoreH8CubeCorr::ExportVector(workspace, final, wid);
#endif
    }
}
}  // namespace KdaForward::Arch22::Chunk32::CoreH4DenseCp

namespace KdaForward::Arch22::Chunk32::CoreH4PersistentCp {
constexpr uint32_t RealHeads = 4, Owners = 8, Bands = 2, Columns = 64, ConsumerCount = Owners * Bands,
                   PcSlots = NativeSlots16Layout::Slots;
constexpr uint32_t HeadBytes = PersistentCommon::HeadBytes, NumP2Ckpts = FlashKdaC32Cp::NumP2Ckpts;
using P4 = Persistent;
using Counts = PersistentCommon::Counts;
using Job = PersistentCommon::Job;
using Cursor = PersistentCommon::Cursor;
using Config = FlashKdaC32Core::Packet;

struct CpMeta {
    uint32_t sMax, lLeft, warm, lRight, s1Start, origC1;
};
__aicore__ inline CpMeta ReadCpMeta(GM_ADDR workspace, GM_ADDR config)
{
    const auto* packet = reinterpret_cast<const __gm__ Config*>(config);
    __gm__ int32_t* p = reinterpret_cast<__gm__ int32_t*>(workspace + packet->countsOffset + 256);
    CpMeta m{};
    m.sMax = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 0));
    m.lLeft = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 1));
    m.warm = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 2));
    m.lRight = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 3));
    m.s1Start = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 4));
    m.origC1 = uint32_t(AscendC::ReadGmByPassDCache<int32_t>(p + 5));
    return m;
}
__aicore__ inline Job LocateCp(Job job, GM_ADDR cu, uint32_t sequences, Cursor& cursor, __gm__ uint32_t* stripeBits,
                               const uint32_t (&stripeMask)[4], const CpMeta& cp)
{
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    if (job.stripe == 0U) {
        for (; cursor.sequence < sequences; ++cursor.sequence) {
            const uint32_t s = cursor.sequence;
            const uint32_t w =
                s < 128U ? stripeMask[s >> 5] : AscendC::ReadGmByPassDCache<uint32_t>(stripeBits + (s >> 5));
            if (((w >> (s & 31U)) & 1U) != 0U) continue;
            const uint32_t begin = uint32_t(boundaries[s]), end = uint32_t(boundaries[s + 1]);
            const uint32_t chunks = (s == cp.sMax) ? cp.lLeft : ((end - begin) / 32U + ((end - begin) % 32U != 0U));
            if (job.local < cursor.prefix + chunks) {
                job.sequence = s;
                job.realLocal = job.local - cursor.prefix;
                job.token = begin + 32U * job.realLocal;
                const uint32_t rem = end - job.token;
                job.rows = rem < 32U ? rem : 32U;
                return job;
            }
            cursor.prefix += chunks;
        }
        job.sequence = sequences;
        return job;
    }
    if (job.local < cp.origC1) {
        return PersistentCommon::LocateStriped(job, cu, sequences, cursor, stripeBits, stripeMask);
    }
    const uint32_t segLocal = job.local - cp.origC1;
    const uint32_t begin = uint32_t(boundaries[cp.sMax]), end = uint32_t(boundaries[cp.sMax + 1]);
    job.sequence = cp.sMax;
    job.realLocal = cp.s1Start + segLocal;
    job.token = begin + 32U * job.realLocal;
    const uint32_t rem = end - job.token;
    job.rows = rem < 32U ? rem : 32U;
    return job;
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void CountSequencesCp(GM_ADDR workspace, GM_ADDR config, GM_ADDR cu)
{
    if (AscendC::GetBlockIdx() != 0) return;
    const auto* packet = reinterpret_cast<const __gm__ Config*>(config);
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t sequences = uint32_t(packet->sequences);
    uint32_t seqChunks[128], counts[2] = {0U, 0U}, words[4] = {0U, 0U, 0U, 0U};
    uint8_t used[128];
    uint32_t sMax = 0U, lMax = 0U;
    for (uint32_t s = 0; s < sequences; ++s) {
        const uint32_t n = uint32_t(boundaries[s + 1] - boundaries[s]);
        const uint32_t c = n / 32U + (n % 32U != 0U);
        seqChunks[s] = c;
        used[s] = 0;
        if (c > lMax) {
            lMax = c;
            sMax = s;
        }
    }
    for (uint32_t step = 0; step < sequences; ++step) {
        uint32_t best = 0U, bestLen = 0U;
        for (uint32_t s = 0; s < sequences; ++s) {
            if (!used[s] && seqChunks[s] > bestLen) {
                bestLen = seqChunks[s];
                best = s;
            }
        }
        used[best] = 1;
        const uint32_t stripe = counts[0] <= counts[1] ? 0U : 1U;
        counts[stripe] += bestLen;
        if (stripe == 1U) words[best >> 5] |= (1U << (best & 31U));
    }
    __gm__ uint32_t* bits = P4::StripeBitsPtr(workspace, config);
    const uint32_t nwords = (sequences + 31U) / 32U;
    for (uint32_t w = 0; w < nwords; ++w) AscendC::WriteGmByPassDCache<uint32_t>(bits + w, words[w]);
    const uint32_t imb = counts[0] - counts[1];
    const uint32_t totalChunks = counts[0] + counts[1];
    const uint32_t capHalf = imb / 2U;
    const uint32_t target = (totalChunks / 8U) < capHalf ? (totalChunks / 8U) : capHalf;
    const uint32_t rawWarm = target & ~15U;
    const uint32_t warm = rawWarm < 64U ? 64U : (rawWarm > 384U ? 384U : rawWarm);
    const uint32_t lRight = (imb - warm) / 2U;
    const uint32_t lLeft = lMax - lRight;
    const uint32_t s1Start = lLeft - warm;
    const uint32_t origC1 = counts[1];
    const uint32_t newC0 = counts[0] - lRight;
    const uint32_t newC1 = origC1 + warm + lRight;
    GM_ADDR p = workspace + packet->countsOffset;
    AscendC::WriteGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p), int32_t(newC0));
    AscendC::WriteGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p + 128), int32_t(newC1));
    __gm__ int32_t* mp = reinterpret_cast<__gm__ int32_t*>(p + 256);
    AscendC::WriteGmByPassDCache<int32_t>(mp + 0, int32_t(sMax));
    AscendC::WriteGmByPassDCache<int32_t>(mp + 1, int32_t(lLeft));
    AscendC::WriteGmByPassDCache<int32_t>(mp + 2, int32_t(warm));
    AscendC::WriteGmByPassDCache<int32_t>(mp + 3, int32_t(lRight));
    AscendC::WriteGmByPassDCache<int32_t>(mp + 4, int32_t(s1Start));
    AscendC::WriteGmByPassDCache<int32_t>(mp + 5, int32_t(origC1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline bool SolveOneP2(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, GM_ADDR workspace, uint32_t owner,
                                  uint32_t local, uint32_t bank, AscendC::GlobalTensor<float> gg,
                                  AscendC::GlobalTensor<float> bg, bool prefetchNext, uint32_t nextToken,
                                  uint32_t nextHead, __gm__ int32_t* stopPtr)
{
    const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1U;
    GM_ADDR flags = workspace + P4::Flags(Owners);
    GM_ADDR rec = workspace + uint64_t(owner) * HeadBytes + slot * RecordBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec + Score));
    constexpr uint32_t x = WorkUb;
    auto betas = ub.GetWithOffset<float>(32, MetadataUb + bank * 2 * KiB);
    auto scores = ub.GetWithOffset<float>(2048, x), inverse = ub.GetWithOffset<float>(1024, x + 8 * KiB),
         lower = ub.GetWithOffset<float>(1024, x + 12 * KiB);
    auto neg = ub.GetWithOffset<float>(32, x + 16 * KiB), row = ub.GetWithOffset<float>(32, x + 16 * KiB + 128);
    auto indices = ub.GetWithOffset<int32_t>(1024, x + 20 * KiB);
    auto gathered = ub.GetWithOffset<float>(1024, x + 24 * KiB), coeff = ub.GetWithOffset<float>(7936, x + 28 * KiB);
    auto mo = ub.GetWithOffset<bfloat16_t>(1024, x + 108 * KiB + 256),
         ao = ub.GetWithOffset<bfloat16_t>(1024, x + 110 * KiB + 512);
    if (!CoreH4DenseCp::PcWaitEpochOrStop(P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner + 1), epoch,
                                          stopPtr))
        return false;
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::DataCopy(scores, score, 2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    if (prefetchNext) PrefetchGateBeta32Fast<true>(ub, gg, bg, nextToken, nextHead, RealHeads);
    SolveScore32Fast<true>(ub, scores, betas, inverse, lower, coeff, row, indices.ReinterpretCast<float>(), gathered,
                           neg, mo, ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA / 2], mo, 1024);
    AscendC::DataCopy(record[MA / 2 + 1024], ao, 1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmByPassDCache<int32_t>(P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner),
                                          int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    return true;
}
__aicore__ inline void ProduceVectorP1AndCheck0(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                                GM_ADDR dt, GM_ADDR cu, GM_ADDR workspace, GM_ADDR config,
                                                Counts counts, const CpMeta& cp, float lower, uint32_t activeAic)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const uint32_t wid = AscendC::GetBlockIdx();
    const float negEig = InitHeadGateCache(ub, alog, dt, wid % RealHeads, RealHeads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    const auto* packet = reinterpret_cast<const __gm__ Config*>(config);
    GM_ADDR flags = workspace + P4::Flags(Owners);
    Cursor cursors[2] = {{0, 0}, {0, 0}};
    __gm__ uint32_t* stripeBits = P4::StripeBitsPtr(workspace, config);
    uint32_t stripeMask[4];
    P4::LoadStripeMask(workspace, config, uint32_t(packet->sequences), stripeMask);
    AscendC::GlobalTensor<float> ggPref, bgPref;
    ggPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bgPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    const uint32_t total = RealHeads * (counts.first + counts.second);
    const uint32_t minCount = counts.first < counts.second ? counts.first : counts.second;
    const uint32_t balancedLimit = RealHeads * 2U * minCount;
    uint32_t f = wid;
    if (f < total) {
        const Job jd = P4::Decode(f, counts);
        Job j = LocateCp(jd, cu, uint32_t(packet->sequences), cursors[jd.stripe], stripeBits, stripeMask, cp);
        bool hasPrev = false, gatePrefetched = false, mte3Pending = false;
        uint32_t prevF = 0, prevBank = 0;
        __gm__ int32_t *defFP = nullptr, *defGP = nullptr, *defSP = nullptr;
        int32_t defFE = 0, defSE = 0;
        for (uint32_t n = 0;; ++n) {
            const bool curDefer = (f < balancedLimit);
            if (j.local >= PcSlots)
                for (uint32_t b = 0; b < Bands; ++b)
                    PcWaitEpoch(
                        P4::PcFreeEpochPtr(flags, 2 * ConsumerCount, j.local % PcSlots, 2 * (j.owner * Bands + b)),
                        j.local / PcSlots);
            const uint32_t bank = n & 1U;
            const bool publishNow = !(curDefer && hasPrev);
            __gm__ int32_t* pSD = nullptr;
            int32_t pSE = 0;
            GM_ADDR pSGm = nullptr;
            if (curDefer && hasPrev) {
                const auto pj = P4::Decode(prevF, counts);
                const uint32_t pSlot = pj.local % PcSlots;
                pSD = P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.owner + 1);
                pSE = int32_t(pj.local / PcSlots + 1U);
                pSGm = workspace + uint64_t(pj.owner) * HeadBytes + pSlot * RecordBytes + Score;
            }
            const bool scorePref =
                (j.rows < 32U)
                    ? P4::PrepareJob<true, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower, negEig, false,
                                              publishNow, false, nullptr, nullptr, 0, nullptr, 0, pSD, pSE, pSGm)
                    : P4::PrepareJob<false, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower, negEig,
                                               gatePrefetched, publishNow, mte3Pending, defFP, defGP, defFE, defSP,
                                               defSE, pSD, pSE, pSGm);
            mte3Pending = false;
            defFP = nullptr;
            defGP = nullptr;
            defSP = nullptr;
            const uint32_t nf = f + (2U * activeAic);
            const bool hasNext = (nf < total);
            Job nj{};
            bool nextPrefetch = false;
            if (hasNext) {
                const Job njd = P4::Decode(nf, counts);
                nj = LocateCp(njd, cu, uint32_t(packet->sequences), cursors[njd.stripe], stripeBits, stripeMask, cp);
                nextPrefetch = (nj.rows == 32U);
            }
            if (curDefer) {
                const bool nextInBalanced = (hasNext && nf < balancedLimit);
                if (hasPrev) {
                    const uint32_t curSlot = j.local % PcSlots, curEpoch = j.local / PcSlots + 1U;
                    __gm__ int32_t* curFP = P4::PcFactorEpochPtr(flags, 2 * ConsumerCount, curSlot, 2 * j.owner);
                    if (nextInBalanced && nextPrefetch) {
                        const auto pj = P4::Decode(prevF, counts);
                        const uint32_t pSlot = pj.local % PcSlots, pEpoch = pj.local / PcSlots + 1U;
                        P4::SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, true, nj.token, nj.head,
                                     nullptr, nullptr, 0, true, false, scorePref);
                        mte3Pending = true;
                        defFP = curFP;
                        defGP = nullptr;
                        defFE = int32_t(curEpoch);
                        defSP = P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, pSlot, 2 * pj.owner);
                        defSE = int32_t(pEpoch);
                    } else {
                        P4::SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, false, 0, 0, curFP,
                                     nullptr, int32_t(curEpoch), false, false, scorePref);
                    }
                    gatePrefetched = (nextInBalanced && nextPrefetch);
                } else {
                    gatePrefetched = false;
                }
                if (hasNext && !nextInBalanced) {
                    P4::SolveOne(ub, workspace, counts, f, bank, ggPref, bgPref, nextPrefetch, nj.token, nj.head,
                                 nullptr, nullptr, 0, false, true, false);
                    gatePrefetched = nextPrefetch;
                    hasPrev = false;
                } else {
                    prevF = f;
                    prevBank = bank;
                    hasPrev = true;
                }
            } else {
                P4::SolveOne(ub, workspace, counts, f, bank, ggPref, bgPref, nextPrefetch, nj.token, nj.head);
                gatePrefetched = nextPrefetch;
            }
            if (!hasNext) break;
            f = nf;
            j = nj;
        }
        if (hasPrev)
            P4::SolveOne(ub, workspace, counts, prevF, prevBank, ggPref, bgPref, false, 0, 0, nullptr, nullptr, 0,
                         false, true);
    }
    CoreH4DenseCp::FinishCheck0(ub, workspace, wid);
}
__aicore__ inline void ProduceVectorP2(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog,
                                       GM_ADDR dt, GM_ADDR cu, GM_ADDR workspace, const CpMeta& cp,
                                       const uint32_t (&activeHeads)[RealHeads], uint32_t activeCount,
                                       uint32_t activeMask, uint32_t wid, float lower, uint32_t activeAic)
{
    if (wid < 8U) {
        CoreH4DenseCp::WatcherP2(workspace, cp.lRight, activeMask, wid);
        return;
    }
    const uint32_t maxWorkers = (2U * activeAic) - 8U;
    const uint32_t desired = 16U * activeCount;
    const uint32_t workers = desired < maxWorkers ? desired : maxWorkers;
    const uint32_t w = wid - 8U;
    const uint32_t stride = (workers / activeCount) * activeCount;
    if (w >= stride) return;
    const uint32_t total = activeCount * cp.lRight;
    if (w >= total) return;
    const uint32_t myHead = activeHeads[w % activeCount];
    __gm__ int32_t* stopPtr = CoreH4DenseCp::HeadConvPtr(workspace, myHead);
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t seqBegin = uint32_t(boundaries[cp.sMax]), seqEnd = uint32_t(boundaries[cp.sMax + 1]);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, UbBytes + 8 * KiB);
    auto indices = ub.GetWithOffset<uint32_t>(2048, UbBytes);
    AscendC::Duplicate(indices, uint32_t(512), 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t r = 0; r < 16; ++r) indices.SetValue(b * 256 + r * 17, (b * 16 + r) * 4);
    InitSolveTables(ub);
    const float negEig = InitHeadGateCache(ub, alog, dt, myHead, RealHeads);
    ub.GetWithOffset<float>(136, MetadataUb + 128).SetValue(128, 0.0F);
    ub.GetWithOffset<float>(136, MetadataUb + 2 * KiB + 128).SetValue(128, 0.0F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<float> ggPref, bgPref;
    ggPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bgPref.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    GM_ADDR flags = workspace + P4::Flags(Owners);
    bool gatePrefetched = false;
    for (uint32_t f = w, n = 0; f < total; f += stride, ++n) {
        if (AscendC::ReadGmByPassDCache<int32_t>(stopPtr) != 0) break;
        const uint32_t local = f / activeCount, bank = n & 1U;
        const uint32_t realLocal = cp.lLeft + local;
        const uint32_t token = seqBegin + 32U * realLocal;
        const uint32_t rem = seqEnd - token;
        const uint32_t rows = rem < 32U ? rem : 32U;
        const Job j{myHead, 0U, myHead, local, cp.sMax, realLocal, token, rows};
        bool ok = true;
        if (local >= PcSlots) {
            for (uint32_t b = 0; b < Bands; ++b) {
                if (!CoreH4DenseCp::PcWaitEpochOrStop(
                        P4::PcFreeEpochPtr(flags, 2 * ConsumerCount, local % PcSlots, 2 * (myHead * Bands + b)),
                        local / PcSlots, stopPtr)) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) break;
        if (rows < 32U) {
            P4::PrepareJob<true, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower, negEig, false, true,
                                    false, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
        } else {
            P4::PrepareJob<false, 0>(ub, q, k, v, g, beta, alog, dt, workspace, j, bank, lower, negEig, gatePrefetched,
                                     true, false, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
        }
        gatePrefetched = false;
        const bool hasNext = (f + stride < total);
        uint32_t nextTok = 0U;
        bool nextPrefetch = false;
        if (hasNext) {
            const uint32_t nextLocal = (f + stride) / activeCount;
            nextTok = seqBegin + 32U * (cp.lLeft + nextLocal);
            nextPrefetch = (seqEnd - nextTok >= 32U);
        }
        if (!SolveOneP2(ub, workspace, myHead, local, bank, ggPref, bgPref, nextPrefetch, nextTok, myHead, stopPtr))
            break;
        gatePrefetched = nextPrefetch;
    }
    if (gatePrefetched) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ConsumeCubeP1(GM_ADDR initial, GM_ADDR workspace, GM_ADDR output, GM_ADDR final, GM_ADDR config,
                                     GM_ADDR cu, Counts counts, const CpMeta& cp, uint32_t activeAic,
                                     GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const auto* ckptOff = reinterpret_cast<const __gm__ int64_t*>(ckptOffsets);
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t ordinal = Repair::Group() - ProducerCount, owner = ordinal / Bands, band = ordinal % Bands;
    const uint32_t stripe = owner / RealHeads, head = owner % RealHeads, hbIdx = head * Bands + band;
    const uint32_t ownerChunks = (stripe == 0U) ? counts.first : counts.second;
    Cursor cursor{0U, 0U};
    __gm__ uint32_t* stripeBits = P4::StripeBitsPtr(workspace, config);
    uint32_t stripeMask[4];
    P4::LoadStripeMask(workspace, config, uint32_t(cfg->sequences), stripeMask);
    GM_ADDR flags = workspace + P4::Flags(Owners);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> record, out, zeroSeed;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    zeroSeed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + P4::Identity(Owners)));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    AscendC::TEventID ckptFix = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    LoadProjectState128(nz[48 * KiB / 2], zeroSeed);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + P4::Identity(Owners) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    uint32_t nextCkptIdx = 0U;
    for (uint32_t local = 0; local < ownerChunks; ++local) {
        Job job{head, stripe, owner, local, 0, 0, 0, 0};
        job = LocateCp(job, cu, uint32_t(cfg->sequences), cursor, stripeBits, stripeMask, cp);
        const bool isCpSeg = (stripe == 1U && local >= cp.origC1);
        const uint32_t segLocal = isCpSeg ? (local - cp.origC1) : 0U;
        const bool reset = isCpSeg ? (segLocal == 0U) : (job.realLocal == 0U);
        const bool isWarmup = isCpSeg && (segLocal < cp.warm);
        const bool isHMid = (stripe == 0U && job.sequence == cp.sMax && job.realLocal + 1U == cp.lLeft);
        const bool sequenceEnd = isHMid ? false : (job.token + job.rows == uint32_t(boundaries[job.sequence + 1]));
        const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1U;
        GM_ADDR rec = workspace + uint64_t(owner) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        PcWaitEpochBackoff(P4::PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner), epoch);
        const uint32_t oldH = (80 + 32 * (local & 1U)) * KiB / 2, newH = (112 - 32 * (local & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        if (reset) {
            if (local > 0U) AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(ev.hResetFree));
            if (cfg->hasInitial && !isCpSeg)
                FlashKdaC32StateIO::LoadSeedBand<Columns>(nz[oldH], initial, job.sequence, RealHeads, head, band);
            else
                LoadProjectState128<Columns>(nz[oldH], zeroSeed);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cpP = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cpP.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cpP);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        PcWaitEpochBackoff(P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * owner), epoch);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        if (local + 1U < ownerChunks && (sequenceEnd || isHMid))
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(ev.hResetFree));
        bool signalMid = false, signalCkpt0 = false;
        if (isHMid) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(CoreH4DenseCp::HMidAddr(workspace, hbIdx)));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            signalMid = true;
        } else if (isCpSeg) {
            if (segLocal + 1U == cp.warm) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(
                    reinterpret_cast<__gm__ bfloat16_t*>(CoreH4DenseCp::HCkptAddr(workspace, 0U, hbIdx)));
                auto hg = h;
                hg.dstStride = Columns;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
                signalCkpt0 = true;
            } else if (segLocal >= cp.warm && !sequenceEnd) {
                const uint32_t rel = segLocal - cp.warm + 1U;
                if (nextCkptIdx < NumP2Ckpts && rel == CoreH4DenseCp::P2CkptRel(nextCkptIdx)) {
                    AscendC::GlobalTensor<bfloat16_t> aux;
                    aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                        CoreH4DenseCp::HCkptAddr(workspace, nextCkptIdx + 1U, hbIdx)));
                    auto hg = h;
                    hg.dstStride = Columns;
                    AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
                    ++nextCkptIdx;
                }
            }
        }
        if (cfg->exportState && sequenceEnd) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                final + ((uint64_t(job.sequence) * RealHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        if (!isWarmup && ckptCanonical != nullptr && ckptOff != nullptr) {
            const uint32_t ckptChunks = uint32_t(ckptOff[job.sequence] >> 5);
            if (ckptChunks > 0U && job.realLocal + 1U == ckptChunks) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    ckptCanonical +
                    ((uint64_t(job.sequence) * RealHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
                auto hg = h;
                hg.dstStride = 128;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            }
        }
        if (!isWarmup) {
            auto o = AscendC::FixpipeParamsV220(Columns, job.rows, 32, RealHeads * 128, false);
            o.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
                out[(uint64_t(job.token) * RealHeads + head) * 128 + band * Columns], cc, o);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        if (local + 1U < ownerChunks)
            AscendC::WriteGmByPassDCache<int32_t>(P4::PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                                  int32_t(epoch));
        if (signalMid) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(CoreH4DenseCp::MidReadyPtr(workspace, hbIdx), 1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if (signalCkpt0) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(CoreH4DenseCp::Ckpt0ReadyPtr(workspace, hbIdx), 1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if ((local & 3U) == 3U && local + 1U < ownerChunks) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
    ev.Drain();
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(ckptFix);
    ev.Release(pipe);
}
__aicore__ inline void ConsumeCubeP2(GM_ADDR workspace, GM_ADDR output, GM_ADDR final, GM_ADDR config, GM_ADDR cu,
                                     const CpMeta& cp, uint32_t activeMask, uint32_t activeAic,
                                     GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const uint32_t ordinal = Repair::Group() - ProducerCount;
    if (ordinal >= 8U) return;
    const uint32_t head = ordinal / Bands, band = ordinal % Bands;
    if ((activeMask & (1U << head)) == 0U) return;
    const auto* cfg = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t ckptChunks =
        (ckptOffsets != nullptr) ? uint32_t(reinterpret_cast<const __gm__ int64_t*>(ckptOffsets)[cp.sMax] >> 5) : 0U;
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t seqBegin = uint32_t(boundaries[cp.sMax]), seqEnd = uint32_t(boundaries[cp.sMax + 1]);
    GM_ADDR flags = workspace + P4::Flags(Owners);
    __gm__ int32_t* stopPtr = CoreH4DenseCp::HeadConvPtr(workspace, head);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> prevState, record, out;
    prevState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(CoreH4DenseCp::HMidAddr(workspace, ordinal)));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 144 * KiB);
    pipe.InitBuffer(l0a, 64 * KiB);
    pipe.InitBuffer(l0b, 56 * KiB);
    pipe.InitBuffer(l0c, 128 * KiB);
    auto nz = l1.Get<bfloat16_t>(), aa = l0a.Get<bfloat16_t>(), bb = l0b.Get<bfloat16_t>();
    auto cc = l0c.Get<float>();
    ConsumeCubePipeEvents ev;
    ev.Init(pipe);
    AscendC::TEventID ckptFix = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    LoadProjectState128<Columns>(nz[80 * KiB / 2], prevState);
    AscendC::GlobalTensor<bfloat16_t> zero;
    zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + P4::Identity(Owners)));
    LoadProjectState128(nz[48 * KiB / 2], zero);
    AscendC::GlobalTensor<bfloat16_t> identity;
    identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + P4::Identity(Owners) + 32 * KiB));
    LoadProjectFactor32<32>(nz[28 * KiB / 2], identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
    BulkLeft<32, 32>(aa[28 * KiB / 2], nz[28 * KiB / 2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
    ev.Prime();
    uint32_t nextCkptIdx = 0U;
    for (uint32_t local = 0; local < cp.lRight; ++local) {
        if (local >= 16U && (local & 15U) == 0U && AscendC::ReadGmByPassDCache<int32_t>(stopPtr) != 0) break;
        const uint32_t token = seqBegin + 32U * (cp.lLeft + local);
        const uint32_t rem = seqEnd - token;
        const uint32_t outputRows = rem < 32U ? rem : 32U;
        const uint32_t slot = local % PcSlots, epoch = local / PcSlots + 1U;
        GM_ADDR rec = workspace + uint64_t(head) * HeadBytes + slot * RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if (!CoreH4DenseCp::PcWaitEpochBackoffOrStop(P4::PcFactorEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head),
                                                     epoch, stopPtr))
            break;
        const uint32_t oldH = (80 + 32 * (local & 1U)) * KiB / 2, newH = (112 - 32 * (local & 1U)) * KiB / 2;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        LoadProjectFactor32(nz, record[KplusP / 2]);
        AscendC::Nd2NzParams bv{};
        bv.ndNum = 1;
        bv.nValue = 32;
        bv.dValue = Columns;
        bv.srcDValue = 128;
        bv.dstNzNStride = 1;
        bv.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[36 * KiB / 2], record[Ccorr / 2 + band * Columns], bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        LoadProjectFactor32(nz[8 * KiB / 2], record[QplusP / 2]);
        LoadProjectFactor32(nz[16 * KiB / 2], record[KresP / 2]);
        AscendC::DataCopyParams diag{8, 16, 0, 128};
        AscendC::DataCopy(nz[48 * KiB / 2], record[State / 2], diag);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm1));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        BulkLeft<32, 128>(aa, nz);
        BulkRight<32, Columns>(bb[48 * KiB / 2], nz[36 * KiB / 2]);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        BulkRight<128, Columns>(bb, nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load1));
        AscendC::MmadParams mm{};
        mm.m = 32;
        mm.n = Columns;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[32 * KiB / 4], aa, bb, mm);
        mm.k = 32;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[32 * KiB / 4], aa[28 * KiB / 2], bb[48 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.dFix));
        auto cpP = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        cpP.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[32 * KiB / 2], cc[32 * KiB / 4], cpP);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gmQG));
        BulkLeft<32, 128>(aa[8 * KiB / 2], nz[8 * KiB / 2]);
        BulkDeltaLeft(aa[16 * KiB / 2], nz[16 * KiB / 2]);
        BulkLeft<128, 128>(aa[32 * KiB / 2], nz[48 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadQG));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        mm.m = 32;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc, aa[8 * KiB / 2], bb, mm);
        mm.m = 128;
        AscendC::Mmad(cc[64 * KiB / 4], aa[32 * KiB / 2], bb, mm);
        if (!CoreH4DenseCp::PcWaitEpochBackoffOrStop(P4::PcSolveEpochPtr(flags, 2 * ConsumerCount, slot, 2 * head),
                                                     epoch, stopPtr)) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
            break;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::Nd2NzParams ma{};
        ma.ndNum = 1;
        ma.nValue = 32;
        ma.dValue = 32;
        ma.srcDValue = 32;
        ma.dstNzNStride = 1;
        ma.dstNzC0Stride = 32;
        AscendC::DataCopy(nz[24 * KiB / 2], record[MA / 2], ma);
        AscendC::DataCopy(nz[26 * KiB / 2], record[MA / 2 + 1024], ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(ev.gm2));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.dReady));
        BulkLeft<32, 32>(aa[24 * KiB / 2], nz[24 * KiB / 2]);
        BulkLeft<32, 32>(aa[26 * KiB / 2], nz[26 * KiB / 2]);
        BulkRight<32, Columns>(bb[32 * KiB / 2], nz[32 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(ev.l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.load2));
        mm.m = 32;
        mm.k = 32;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(cc[48 * KiB / 4], aa[24 * KiB / 2], bb[32 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.yFix));
        auto y = AscendC::FixpipeParamsV220(Columns, 32, 32, 32, false);
        y.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, YNzOutput>(nz[40 * KiB / 2], cc[48 * KiB / 4], y);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.yReady));
        BulkRight<32, Columns>(bb[40 * KiB / 2], nz[40 * KiB / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(ev.loadY));
        mm.m = 128;
        mm.cmatrixInitVal = false;
        AscendC::Mmad(cc[64 * KiB / 4], aa[16 * KiB / 2], bb[40 * KiB / 2], mm);
        mm.m = 32;
        AscendC::Mmad(cc, aa[26 * KiB / 2], bb[40 * KiB / 2], mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(ev.l0Free));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(ev.hoFix));
        auto h = AscendC::FixpipeParamsV220(Columns, 128, 128, 128, false);
        h.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(nz[newH], cc[64 * KiB / 4], h);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(ev.hReady));
        bool signalP2Ckpt = false;
        if (local + 1U == cp.lRight) {
            if (cfg->exportState) {
                AscendC::GlobalTensor<bfloat16_t> aux;
                aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    final + ((uint64_t(cp.sMax) * RealHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
                auto hg = h;
                hg.dstStride = 128;
                AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            }
        } else if (nextCkptIdx < NumP2Ckpts && local + 1U == CoreH4DenseCp::P2CkptRel(nextCkptIdx)) {
            if (nextCkptIdx >= 2U)
                CoreH4DenseCp::PcWaitEpochOrStop(CoreH4DenseCp::WatcherAckPtr(workspace, ordinal), nextCkptIdx - 1U,
                                                 stopPtr);
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(CoreH4DenseCp::HCurAddr(workspace, nextCkptIdx & 1U, ordinal)));
            auto hg = h;
            hg.dstStride = Columns;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            signalP2Ckpt = true;
        }
        if (ckptCanonical != nullptr && ckptChunks > 0U && cp.lLeft + local + 1U == ckptChunks) {
            AscendC::GlobalTensor<bfloat16_t> aux;
            aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                ckptCanonical +
                ((uint64_t(cp.sMax) * RealHeads + head) * 16384 + band * Columns) * sizeof(bfloat16_t)));
            auto hg = h;
            hg.dstStride = 128;
            AscendC::Fixpipe<bfloat16_t, float, DeltaNdOutput>(aux, cc[64 * KiB / 4], hg);
        }
        auto o = AscendC::FixpipeParamsV220(Columns, outputRows, 32, RealHeads * 128, false);
        o.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, ProjectNdOutput>(
            out[(uint64_t(token) * RealHeads + head) * 128 + band * Columns], cc, o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(ev.cFree));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(ev.readsRetired));
        AscendC::WriteGmByPassDCache<int32_t>(P4::PcFreeEpochPtr(flags, 2 * ConsumerCount, slot, 2 * ordinal),
                                              int32_t(epoch));
        if (signalP2Ckpt) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(ckptFix));
            AscendC::WriteGmByPassDCache<int32_t>(CoreH4DenseCp::P2ReadyPtr(workspace, ordinal),
                                                  int32_t(nextCkptIdx + 1U));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            ++nextCkptIdx;
        } else if ((local & 3U) == 3U || local + 1U == cp.lRight) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
    ev.Drain();
    AscendC::WriteGmByPassDCache<int32_t>(CoreH4DenseCp::P2FinishedPtr(workspace, ordinal), 1);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(ckptFix);
    ev.Release(pipe);
}
#endif
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR alog, GM_ADDR dt,
                           GM_ADDR initial, GM_ADDR cu, GM_ADDR workspace, GM_ADDR output, GM_ADDR final,
                           GM_ADDR publicFinal, GM_ADDR config, float lower, uint32_t activeAic,
                           GM_ADDR ckptOffsets = nullptr, GM_ADDR ckptCanonical = nullptr)
{
    const uint32_t ProducerCount = activeAic - ConsumerCount;
    const auto* packet = reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group = Repair::Group();
    CoreH8CubeCorr::Initialize(workspace, Owners, activeAic);
#if defined(__DAV_C220_VEC__)
    const uint32_t wid = 2U * group + AscendC::GetSubBlockIdx();
    CoreH4DenseCp::InitSyncFlags(workspace, wid);
    CountSequencesCp(workspace, config, cu);
#endif
    AscendC::SyncAll<false>();
    const Counts counts = P4::ReadCounts(workspace, config);
    const CpMeta cp = ReadCpMeta(workspace, config);
    const bool valid =
        packet->heads == RealHeads && packet->sequences > 0 && cu != nullptr && counts.first + counts.second > 0;
    if (valid) {
#if defined(__DAV_C220_VEC__)
        ProduceVectorP1AndCheck0(q, k, v, g, beta, alog, dt, cu, workspace, config, counts, cp, lower, activeAic);
#elif defined(__DAV_C220_CUBE__)
        if (group < ProducerCount)
            P4::ProduceScoreCube(workspace, counts, activeAic);
        else
            ConsumeCubeP1(initial, workspace, output, final, config, cu, counts, cp, activeAic, ckptOffsets,
                          ckptCanonical);
#endif
    }
    if (valid) {
        const uint32_t activeMask = CoreH4DenseCp::WaitActiveMask(workspace);
        if (activeMask != 0U && cp.lRight > 0U) {
            AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
            CoreH4DenseCp::ResetOwners03Flags(workspace, wid);
#endif
            AscendC::SyncAll<false>();
            uint32_t activeHeads[RealHeads] = {0, 0, 0, 0}, activeCount = 0U;
            for (uint32_t h = 0; h < RealHeads; ++h)
                if ((activeMask & (1U << h)) != 0U) activeHeads[activeCount++] = h;
#if defined(__DAV_C220_CUBE__)
            if (group < ProducerCount)
                CoreH4DenseCp::ProduceScoreCubeP2(workspace, cp.lRight, activeHeads, activeCount, activeMask,
                                                  activeAic);
            else
                ConsumeCubeP2(workspace, output, final, config, cu, cp, activeMask, activeAic, ckptOffsets,
                              ckptCanonical);
#elif defined(__DAV_C220_VEC__)
            ProduceVectorP2(q, k, v, g, beta, alog, dt, cu, workspace, cp, activeHeads, activeCount, activeMask, wid,
                            lower, activeAic);
#endif
            if (packet->exportState) AscendC::SyncAll<false>();
        } else if (packet->exportState) {
            AscendC::SyncAll<false>();
        }
#if defined(__DAV_C220_VEC__)
        if (packet->exportState) P4::ExportCanonical(final, publicFinal, config, activeAic);
#endif
    }
}
}  // namespace KdaForward::Arch22::Chunk32::CoreH4PersistentCp

namespace FlashKdaC32 {
namespace H4Dense = KdaForward::Arch22::Chunk32::CoreH4CubeCorr;
namespace H8Dense = KdaForward::Arch22::Chunk32::CoreH8CubeCorr;
using Persistent = KdaForward::Arch22::Chunk32::Persistent;
namespace H4DenseCp = KdaForward::Arch22::Chunk32::CoreH4DenseCp;
namespace H4PersistentCp = KdaForward::Arch22::Chunk32::CoreH4PersistentCp;
}  // namespace FlashKdaC32
