// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Cube data movement, fused 2-deep Score pipe, and ConsumeCube event lifetimes.
#pragma once

#if defined(__DAV_C220_CUBE__)
namespace FlashKdaC32StateIO {
template <uint32_t Columns>
__aicore__ inline void LoadSeedBand(AscendC::LocalTensor<bfloat16_t> output, GM_ADDR seed, uint32_t sequence,
                                    uint32_t heads, uint32_t head, uint32_t band)
{
    AscendC::GlobalTensor<bfloat16_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(seed) + (uint64_t(sequence) * heads + head) * 16384 +
                           band * Columns);
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = 128;
    copy.dValue = Columns;
    copy.srcDValue = 128;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = 128;
    AscendC::DataCopy(output, source, copy);
}
}  // namespace FlashKdaC32StateIO
#endif

namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ScoreNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};
constexpr AscendC::FixpipeConfig ProjectNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};
constexpr AscendC::FixpipeConfig YNzOutput{AscendC::CO2Layout::NZ, false};
constexpr AscendC::FixpipeConfig DeltaNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

template <uint32_t Rows, uint32_t K>
__aicore__ inline void BulkLeft(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(Rows % 16 == 0 && K % 16 == 0 && K / 16 <= 255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes = K / 16;
    p.srcStride = Rows / 16;
    p.dstGap = 0;
    p.ifTranspose = false;
    for (uint32_t row = 0; row < Rows / 16; ++row) AscendC::LoadData(dst[row * K * 16], src[row * 256], p);
}

template <uint32_t K, uint32_t N>
__aicore__ inline void BulkRight(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    static_assert(K % 16 == 0 && N % 16 == 0 && N / 16 <= 255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes = N / 16;
    p.srcStride = K / 16;
    p.dstGap = 0;
    p.ifTranspose = true;
    for (uint32_t k = 0; k < K / 16; ++k) AscendC::LoadData(dst[k * N * 16], src[k * 256], p);
}

__aicore__ inline void BulkDeltaLeft(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src)
{
    AscendC::LoadData2DParams p{};
    p.repeatTimes = KeyDim * Chunk / 256;
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = true;
    AscendC::LoadData(dst, src, p);
}

__aicore__ inline void LoadScoreFactor32(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = KeyDim;
    copy.srcDValue = KeyDim;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

template <uint32_t Columns = KeyDim>
__aicore__ inline void LoadProjectFactor32(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

template <uint32_t Columns = ValueDim>
__aicore__ inline void LoadProjectState128(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = KeyDim;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = KeyDim;
    AscendC::DataCopy(dst, src, copy);
}

#if defined(__DAV_C220_CUBE__)
class ScorePipeFused64 {
    AscendC::LocalTensor<bfloat16_t> nz_, aa_, bb_;
    AscendC::LocalTensor<float> cc_;
    AscendC::TEventID gmReady_[2]{}, l1Free_[2]{}, l0Ready_[2]{}, l0Free_[2]{};
    AscendC::TEventID mmReady_[2]{}, cFree_[2]{}, fixDone_[2]{};

public:
    __aicore__ inline void Init(AscendC::TPipe& pipe, AscendC::LocalTensor<bfloat16_t> nz,
                                AscendC::LocalTensor<bfloat16_t> aa, AscendC::LocalTensor<bfloat16_t> bb,
                                AscendC::LocalTensor<float> cc)
    {
        nz_ = nz;
        aa_ = aa;
        bb_ = bb;
        cc_ = cc;
        for (uint32_t b = 0; b < 2; ++b) {
            gmReady_[b] = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
            l1Free_[b] = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
            l0Ready_[b] = pipe.AllocEventID<AscendC::HardEvent::MTE1_M>();
            l0Free_[b] = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
            mmReady_[b] = pipe.AllocEventID<AscendC::HardEvent::M_FIX>();
            cFree_[b] = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
            fixDone_[b] = pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free_[b]));
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free_[b]));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree_[b]));
        }
    }
    __aicore__ inline void LoadToBank(uint32_t b, AscendC::GlobalTensor<bfloat16_t> record)
    {
        const uint32_t bankOff = b * (24 * KiB / 2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free_[b]));
        AscendC::Nd2NzParams copy64{};
        copy64.ndNum = 1;
        copy64.nValue = 2 * Chunk;
        copy64.dValue = KeyDim;
        copy64.srcDValue = KeyDim;
        copy64.dstNzNStride = 1;
        copy64.dstNzC0Stride = 2 * Chunk;
        AscendC::DataCopy(nz_[bankOff], record[QscoreP / 2], copy64);
        LoadScoreFactor32(nz_[bankOff + 16 * KiB / 2], record[KscoreMinusP / 2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady_[b]));
    }
    __aicore__ inline void IssueCompute(uint32_t b, AscendC::GlobalTensor<float> score)
    {
        const uint32_t bankOff = b * (24 * KiB / 2);
        auto l1QK = nz_[bankOff];
        auto l1Km = nz_[bankOff + 16 * KiB / 2];
        auto l0a = aa_[b * (16 * KiB / 2)];
        auto l0b = bb_[b * (8 * KiB / 2)];
        auto l0c = cc_[(Short0L0C + b * 8 * KiB) / 4];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady_[b]));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free_[b]));
        AscendC::LoadData2DParams right{};
        right.repeatTimes = (KeyDim / 16) * (Chunk / 16);
        right.srcStride = 1;
        AscendC::LoadData(l0b, l1Km, right);
        AscendC::LoadData2DParams left{};
        left.repeatTimes = KeyDim / 16;
        left.srcStride = (2 * Chunk) / 16;
        AscendC::LoadData(l0a[0 * KeyDim * 16], l1QK[2 * 16 * 16], left);
        AscendC::LoadData(l0a[1 * KeyDim * 16], l1QK[3 * 16 * 16], left);
        AscendC::LoadData(l0a[2 * KeyDim * 16], l1QK[0 * 16 * 16], left);
        AscendC::LoadData(l0a[3 * KeyDim * 16], l1QK[1 * 16 * 16], left);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free_[b]));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(l0Ready_[b]));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(l0Ready_[b]));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree_[b]));
        AscendC::MmadParams mm{};
        mm.m = 2 * Chunk;
        mm.n = Chunk;
        mm.k = KeyDim;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(l0c, l0a, l0b, mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free_[b]));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(mmReady_[b]));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(mmReady_[b]));
        auto store = AscendC::FixpipeParamsV220(Chunk, 2 * Chunk, 2 * Chunk, Chunk, false);
        store.quantPre = QuantMode_t::NoQuant;
        AscendC::Fixpipe<float, float, ScoreNdOutput>(score, l0c, store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree_[b]));
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(fixDone_[b]));
    }
    __aicore__ inline void WaitStore(uint32_t b)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(fixDone_[b]));
    }
    __aicore__ inline void Finish(AscendC::TPipe& pipe)
    {
        for (uint32_t b = 0; b < 2; ++b) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free_[b]));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free_[b]));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree_[b]));
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gmReady_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1Free_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE1_M>(l0Ready_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Free_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::M_FIX>(mmReady_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(cFree_[b]);
            pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(fixDone_[b]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

struct ConsumeCubePipeEvents {
    AscendC::TEventID gm1, gmQG, gm2;
    AscendC::TEventID l1Free1, l1Free2;
    AscendC::TEventID load1, loadQG, load2, loadY;
    AscendC::TEventID l0Free;
    AscendC::TEventID dFix, yFix, hoFix;
    AscendC::TEventID cFree;
    AscendC::TEventID dReady, yReady, hReady;
    AscendC::TEventID hResetFree;
    AscendC::TEventID readsRetired;
    __aicore__ inline void Init(AscendC::TPipe& p)
    {
        gm1 = p.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        gmQG = p.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        gm2 = p.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        l1Free1 = p.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        l1Free2 = p.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        load1 = p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        loadQG = p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        load2 = p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        loadY = p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        l0Free = p.AllocEventID<AscendC::HardEvent::M_MTE1>();
        dFix = p.AllocEventID<AscendC::HardEvent::M_FIX>();
        yFix = p.AllocEventID<AscendC::HardEvent::M_FIX>();
        hoFix = p.AllocEventID<AscendC::HardEvent::M_FIX>();
        cFree = p.AllocEventID<AscendC::HardEvent::FIX_M>();
        dReady = p.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
        yReady = p.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
        hReady = p.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
        hResetFree = p.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
        readsRetired = p.AllocEventID<AscendC::HardEvent::MTE2_S>();
    }
    __aicore__ inline void Prime()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free1));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free2));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(hReady));
    }
    __aicore__ inline void Drain()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free1));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free2));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(l0Free));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(cFree));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(hReady));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Release(AscendC::TPipe& p)
    {
        p.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gm1);
        p.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gmQG);
        p.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gm2);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1Free1);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1Free2);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(load1);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(loadQG);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(load2);
        p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(loadY);
        p.ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Free);
        p.ReleaseEventID<AscendC::HardEvent::M_FIX>(dFix);
        p.ReleaseEventID<AscendC::HardEvent::M_FIX>(yFix);
        p.ReleaseEventID<AscendC::HardEvent::M_FIX>(hoFix);
        p.ReleaseEventID<AscendC::HardEvent::FIX_M>(cFree);
        p.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(dReady);
        p.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(yReady);
        p.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(hReady);
        p.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(hResetFree);
        p.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
    }
};
#endif
}  // namespace KdaForward::Arch22::Chunk32
