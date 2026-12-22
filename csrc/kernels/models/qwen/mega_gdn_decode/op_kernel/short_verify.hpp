#pragma once

namespace mega {

// Project the original BF16 or FP32 checkpoint onto all queries and keys in the
// request. Consecutive rows use the packed convolution stride. Both FP32
// results reuse the projection accumulator after BA dequantization.
// Requests with a successor block occupy at least 65 packed positions.
__aicore__ inline int64_t carrySlot(const MegaArgs& d, int row, int start)
{
    return d.N <= up(d.T, 64) ? row : start / 64;
}
__aicore__ inline bool ckptFusedDual(const MegaArgs& d)
{
    return int64_t(d.N) * d.V > 2 * int64_t(GetBlockNum());
}

struct CkptTask {
    uint64_t qkAddr;
    uint64_t stateAddr;
    uint64_t dstAddr;
    uint32_t m;
    uint32_t cols;
    bool bypassL2;
};

template <class E, int ResidentJobs, class Args>
__aicore__ inline bool nextCkptTask(const Args& d, uint64_t filtered, uint64_t products, int chunk, uint64_t working,
                                    int hk, int group, bool fusedDual, int64_t& job, int& hCursor, int& liveHeads,
                                    CkptTask& out)
{
    const int64_t blocks = int64_t(GetBlockNum());
    if (fusedDual) {
        const int64_t totalGroups = int64_t(d.N) * hk;
        while (job < totalGroups) {
            const int row = int(job / hk), qhead = int(job % hk);
            const int start = index(d.starts, row, d.offset64);
            const int end = index(d.starts, row + 1, d.offset64);
            const int64_t page = index(d.ids, row, d.page64);
            if (start >= end || page <= 0 || page >= d.M) {
                job += blocks;
                hCursor = 0;
                continue;
            }
            const int n = med(8, end - start);
            const int h = hCursor;
            const int headsNow = med(2, group - h);
            const int head = qhead * group + h;
            hCursor += 2;
            if (hCursor >= group) {
                job += blocks;
                hCursor = 0;
            }
            bool bypass = true;
            if constexpr (ResidentJobs > 0) {
                liveHeads += headsNow;
                bypass = true;
            }
            const int64_t qkOff = int64_t(start) * 2 * hk * 128 + qhead * 128;
            const int64_t stOff = checkpointHead(d, page, head);
            const int64_t dstOff = int64_t(start) * 2 * d.Z + int64_t(head) * 2 * n * 128;
            out.qkAddr = filtered + uint64_t(qkOff) * sizeof(E);
            out.stateAddr = d.cp + uint64_t(stOff) * sizeof(E);
            out.dstAddr = products + uint64_t(dstOff) * sizeof(float);
            out.m = uint32_t(2 * n);
            out.cols = uint32_t(headsNow * 128);
            out.bypassL2 = bypass;
            return true;
        }
        return false;
    }
    const int64_t totalJobs = int64_t(d.N) * d.V;
    while (job < totalJobs) {
        const int row = int(job / d.V), head = int(job % d.V);
        job += blocks;
        const int start = index(d.starts, row, d.offset64);
        const int64_t first = int64_t(start) + int64_t(chunk) * 64;
        const int64_t end = index(d.starts, row + 1, d.offset64);
        const int64_t page = index(d.ids, row, d.page64);
        if (first >= end || page <= 0 || page >= d.M) continue;
        const int n = med(8, int(end - first));
        const int64_t stateOffset =
            chunk ? (carrySlot(d, row, start) * d.V + head) * 128 * 128 : checkpointHead(d, page, head);
        const int64_t qkOff = int64_t(first) * 2 * hk * 128 + (head / group) * 128;
        const int64_t dstOff = int64_t(first) * 2 * d.Z + int64_t(head) * 2 * n * 128;
        bool bypass = false;
        if constexpr (ResidentJobs > 0) {
            if (++liveHeads > ResidentJobs) bypass = true;
        }
        out.qkAddr = filtered + uint64_t(qkOff) * sizeof(E);
        out.stateAddr = (chunk ? working : d.cp) + uint64_t(stateOffset) * sizeof(E);
        out.dstAddr = products + uint64_t(dstOff) * sizeof(float);
        out.m = uint32_t(2 * n);
        out.cols = 128u;
        out.bypassL2 = bypass;
        return true;
    }
    return false;
}

template <class E, int ResidentJobs = 0, int CkptTileM = 32, class Args>
__aicore__ inline void checkpointProducts(const Args& d, uint64_t filtered, uint64_t products, int chunk = 0,
                                          uint64_t working = 0)
{
    using namespace Catlass;
    using LA = layout::RowMajor;
    using LB = layout::ColumnMajor;
    using A = Gemm::GemmType<E, LA>;
    using B = Gemm::GemmType<E, LB>;
    using C = Gemm::GemmType<float, LA>;
    const int hk = (d.C - d.Z) / 256;
    const int group = d.V / hk;
    // Short-window batched path (CkptTileM==16): explicit 3-stage cross-job pipeline
    // (MTE2 next-job L1 prefetch || MTE1/MAC current-job L0/L0C || Fixpipe prev-job compact store).
    // Uses 2-stage L1A (<=16 KiB) + 2-stage L1B (<=256 KiB) << 512 KiB L1, and 2-stage L0C
    // (32 KiB << 128 KiB L0C) so Fixpipe never stalls the subsequent job's MAC, while writing
    // contiguous zero-stride [2*n, cols] blocks inside the original [2*T*Z] buffer.
    if constexpr (CkptTileM == 16) {
        using TileCopyType = Gemm::Tile::TileCopy<Arch::AtlasA2, A, B, C, void>;
        using CopyGmToL1A = typename TileCopyType::CopyGmToL1A;
        using CopyGmToL1B = typename TileCopyType::CopyGmToL1B;
        using CopyL1ToL0A = typename TileCopyType::CopyL1ToL0A;
        using CopyL1ToL0B = typename TileCopyType::CopyL1ToL0B;
        using CopyL0CToGm = typename TileCopyType::CopyL0CToGm;
        using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
        using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
        using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
        using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
        using TileMmadType = Gemm::Tile::TileMmad<Arch::AtlasA2, A, B, void>;

        constexpr uint32_t L1_STAGES = 3;
        constexpr uint32_t L0_STAGES = 2;
        constexpr uint32_t L1A_SIZE = 16u * 128u * sizeof(E);
        constexpr uint32_t L1B_SIZE = 128u * 256u * sizeof(E);
        constexpr uint32_t L0A_SLOT = Arch::AtlasA2::L0A_SIZE / L0_STAGES;
        constexpr uint32_t L0B_SLOT = Arch::AtlasA2::L0B_SIZE / L0_STAGES;
        constexpr uint32_t L0C_SLOT = 16u * 256u * sizeof(float);

        Arch::Resource<Arch::AtlasA2> resource;
        AscendC::LocalTensor<E> l1A[L1_STAGES], l1B[L1_STAGES], l0A[L0_STAGES], l0B[L0_STAGES];
        AscendC::LocalTensor<float> l0C[L0_STAGES];
        for (uint32_t i = 0; i < L1_STAGES; ++i) {
            l1A[i] = resource.l1Buf.template GetBufferByByte<E>(i * L1A_SIZE);
            l1B[i] = resource.l1Buf.template GetBufferByByte<E>(L1_STAGES * L1A_SIZE + i * L1B_SIZE);
        }
        for (uint32_t i = 0; i < L0_STAGES; ++i) {
            l0A[i] = resource.l0ABuf.template GetBufferByByte<E>(i * L0A_SLOT);
            l0B[i] = resource.l0BBuf.template GetBufferByByte<E>(i * L0B_SLOT);
            l0C[i] = resource.l0CBuf.template GetBufferByByte<float>(i * L0C_SLOT);
        }

        CopyGmToL1A copyGmToL1A;
        CopyGmToL1B copyGmToL1B;
        CopyL1ToL0A copyL1ToL0A;
        CopyL1ToL0B copyL1ToL0B;
        CopyL0CToGm copyL0CToGm;
        TileMmadType tileMmad;

        const bool fusedDual = (chunk == 0) && ckptFusedDual(d);
        int64_t job = int64_t(GetBlockIdx());
        int hCursor = 0;
        int liveHeads = 0;
        CkptTask q[L1_STAGES];
        uint32_t head = 0u, tail = 0u, inFlight = 0u;

        const auto layoutAInL1 = LayoutAInL1::template MakeLayout<E>(16u, 128u);
        const auto layoutBInL1 = LayoutBInL1::template MakeLayout<E>(128u, 256u);
        const uint32_t qkStride = uint32_t(hk * 128);

        for (uint32_t i = 0; i < L1_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_STAGES + i);
        }
        for (uint32_t i = 0; i < L0_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_STAGES + i);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
        }

        // Prime up to 2 tasks into L1 (2-ahead MTE2 memory-level parallelism).
        while (inFlight < 2u) {
            if (!nextCkptTask<E, ResidentJobs>(d, filtered, products, chunk, working, hk, group, fusedDual, job,
                                               hCursor, liveHeads, q[tail]))
                break;
            const CkptTask& t = q[tail];
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(tail);
            copyGmToL1A(l1A[tail], gm<E>(t.qkAddr), layoutAInL1, LA(t.m, 128u, qkStride));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tail);

            auto st = gm<E>(t.stateAddr);
            if (t.bypassL2) st.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_STAGES + tail);
            copyGmToL1B(l1B[tail], st, layoutBInL1, LB(128u, t.cols));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_STAGES + tail);

            tail = (tail + 1u == L1_STAGES) ? 0u : (tail + 1u);
            ++inFlight;
        }

        uint32_t l0aId = 0u, l0bId = 0u, l0cId = 0u;
        while (inFlight > 0u) {
            if (inFlight < L1_STAGES) {
                if (nextCkptTask<E, ResidentJobs>(d, filtered, products, chunk, working, hk, group, fusedDual, job,
                                                  hCursor, liveHeads, q[tail])) {
                    const CkptTask& t = q[tail];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(tail);
                    copyGmToL1A(l1A[tail], gm<E>(t.qkAddr), layoutAInL1, LA(t.m, 128u, qkStride));
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(tail);

                    auto st = gm<E>(t.stateAddr);
                    if (t.bypassL2) st.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_STAGES + tail);
                    copyGmToL1B(l1B[tail], st, layoutBInL1, LB(128u, t.cols));
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_STAGES + tail);

                    tail = (tail + 1u == L1_STAGES) ? 0u : (tail + 1u);
                    ++inFlight;
                }
            }

            const CkptTask& curTask = q[head];
            const uint32_t mRound = 16u;
            const uint32_t nRound = curTask.cols;
            const uint32_t l0k = (std::is_same_v<E, float> && nRound == 256u) ? 32u : 64u;
            const uint32_t kParts = 128u / l0k;
            const auto layoutAInL0 = LayoutAInL0::template MakeLayout<E>(mRound, l0k);
            const auto layoutBInL0 = LayoutBInL0::template MakeLayout<E>(l0k, nRound);
            const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(mRound, nRound));

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cId);
            for (uint32_t kp = 0; kp < kParts; ++kp) {
                const uint32_t kOff = kp * l0k;
                auto l1ATile = l1A[head][layoutAInL1.GetOffset(MatrixCoord{0u, kOff})];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0aId);
                if (kp == 0u) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(head);
                copyL1ToL0A(l0A[l0aId], l1ATile, layoutAInL0, layoutAInL1);
                if (kp == kParts - 1u) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(head);

                auto l1BTile = l1B[head][layoutBInL1.GetOffset(MatrixCoord{kOff, 0u})];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_STAGES + l0bId);
                if (kp == 0u) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_STAGES + head);
                copyL1ToL0B(l0B[l0bId], l1BTile, layoutBInL0, layoutBInL1);
                if (kp == kParts - 1u) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_STAGES + head);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                tileMmad(l0C[l0cId], l0A[l0aId], l0B[l0bId], mRound, nRound, l0k, kp == 0u, 0u);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0aId);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_STAGES + l0bId);
                l0aId ^= 1u;
                l0bId ^= 1u;
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cId);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cId);
            copyL0CToGm(gm<float>(curTask.dstAddr), l0C[l0cId], LA(curTask.m, curTask.cols, curTask.cols), layoutInL0C,
                        0u);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cId);

            head = (head + 1u == L1_STAGES) ? 0u : (head + 1u);
            --inFlight;
            l0cId ^= 1u;
        }

        for (uint32_t i = 0; i < L1_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_STAGES + i);
        }
        for (uint32_t i = 0; i < L0_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_STAGES + i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
        }
        sync();
        return;
    }
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<CkptTileM, 128, 128>,
                                        GemmShape<CkptTileM, 128, 64>, A, B, C>;
    Arch::Resource<typename Mmad::ArchTag> resource;
    Mmad multiply(resource);
    [[maybe_unused]] int liveJobs = 0;
    for (int job = GetBlockIdx(); job < d.N * d.V; job += GetBlockNum()) {
        int row = job / d.V, head = job % d.V;
        int start = index(d.starts, row, d.offset64);
        int64_t first = int64_t(start) + int64_t(chunk) * 64, end = index(d.starts, row + 1, d.offset64);
        int64_t page = index(d.ids, row, d.page64);
        if (first >= end || page <= 0 || page >= d.M) continue;
        int n = med(64, end - first);
        const int64_t stateOffset =
            chunk ? (carrySlot(d, row, start) * d.V + head) * 128 * 128 : checkpointHead(d, page, head);
        auto state = gm<E>(chunk ? working : d.cp)[stateOffset];
        int64_t offset = int64_t(first) * 2 * hk * 128 + (head / group) * 128;
        int64_t dest = int64_t(first) * 2 * d.Z + head * 128;
        LA input(2 * n, 128, hk * 128), output(2 * n, 128, d.Z);
        LB matrix(128, 128);
        if constexpr (ResidentJobs > 0) {
            // Empty slots and invalid pages do not consume the cache budget.
            if (++liveJobs > ResidentJobs) {
                state.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        constexpr int step = CkptTileM / 2;
        for (int j = 0; j < n; j += step) {
            int nr = med(step, n - j);
            GemmCoord shape(2 * nr, 128, 128);
            multiply(gm<E>(filtered)[offset + int64_t(j) * 2 * hk * 128], input, state, matrix,
                     gm<float>(products)[dest + int64_t(j) * 2 * d.Z], output, shape);
        }
    }
    sync();
}

// The input code buffer is free after projection. Save four FP32 planes
// per token there. Reuse the start of each QKVZ row for gamma*silu(Z)
// after the entire original Z row is resident in UB.
__aicore__ inline void prepareShortLoadToken(const MegaArgs& d, uint64_t filtered, uint64_t ba, uint64_t qkvz,
                                             LocalTensor<bf> qkStage, LocalTensor<bf> bStage, LocalTensor<bf> aStage,
                                             LocalTensor<bf> zStage, int hk, int t)
{
    constexpr int D = 128;
    load(qkStage, gm<bf>(filtered)[int64_t(t) * d.C], 2 * hk * D);
    load(bStage, gm<bf>(ba)[int64_t(t) * 2 * d.V], d.V);
    load(aStage, gm<bf>(ba)[int64_t(t) * 2 * d.V + d.V], d.V);
    load(zStage, gm<bf>(qkvz)[int64_t(t) * (d.C + d.Z) + d.C], d.Z);
    SetFlag<HardEvent::MTE2_V>(0);
}

template <int MaxValueHeads = 32>
__aicore__ inline void prepareShort(const MegaArgs& d, uint64_t filtered, uint64_t ba, uint64_t qkvz, uint64_t prepared,
                                    int id, int workers)
{
    if (id >= d.T) return;
    constexpr int D = 128, GateElements = D * MaxValueHeads;
    constexpr int GateBytes = GateElements * sizeof(float), Scratch = 2 * GateBytes;
    const int hk = (d.C - d.Z) / (2 * D), rh = up(hk, 8) * 8;
    // All buffers stay strictly within [0, 184 KiB) < 192 KiB even for MaxValueHeads=48:
    // data[0,24K), tmp[24K,48K), scale[48K], reduce[49K], b[51K], a[52K], al[53K], bias[54K],
    // gamma[55K], metaOut[56K,57K), qkStage[160K,168K), b/aStage[168K,169K), zStage[170K,182K).
    auto data = local<float>(0, GateElements), tmp = local<float>(GateBytes, GateElements);
    auto scale = local<float>(Scratch, 128), reduce = local<float>(Scratch + 1024, 256);
    auto b = local<float>(Scratch + 3 * 1024, MaxValueHeads), a = local<float>(Scratch + 4 * 1024, MaxValueHeads);
    auto al = local<float>(Scratch + 5 * 1024, MaxValueHeads), bias = local<float>(Scratch + 6 * 1024, MaxValueHeads);
    auto lnt = local<float>(Scratch + 6 * 1024 + 256, MaxValueHeads);
    auto gamma = local<float>(Scratch + 7 * 1024, D);
    auto metaOut = local<float>(Scratch + 8 * 1024, 4 * MaxValueHeads);
    auto qkStage = local<bf>(160 * 1024, 4096);
    auto bStage = local<bf>(168 * 1024, 64);
    auto aStage = local<bf>(168 * 1024 + 128, 64);
    auto zStage = local<bf>(170 * 1024, GateElements);
    auto gStage = local<bf>(182 * 1024, D);
    load(al, gm<float>(d.logs), d.V);
    load(bias, gm<float>(d.bias), d.V);
    load(gStage, gm<bf>(d.gamma), D);
    prepareShortLoadToken(d, filtered, ba, qkvz, qkStage, bStage, aStage, zStage, hk, id);
    WaitFlag<HardEvent::MTE2_V>(0);
    Exp(al, al, d.V);
    Duplicate(lnt, 1.015625f, d.V);
    Cast(gamma, gStage, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Ln(lnt, lnt, d.V);
    PipeBarrier<PIPE_V>();
    bool hasPrev = false;
    for (int t = id; t < d.T; t += workers) {
        if (hasPrev) {
            WaitFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
        }
        const int nextT = t + workers;
        // Stage Q/K and BA into FP32 before prefetching next token once zStage is also consumed.
        Cast(data, qkStage, RoundMode::CAST_NONE, 2 * hk * D);
        Cast(b, bStage, RoundMode::CAST_NONE, d.V);
        Cast(a, aStage, RoundMode::CAST_NONE, d.V);
        PipeBarrier<PIPE_V>();
        // Q and K L2 norms (bit-exact instruction sequence with Newton-Raphson Rsqrt).
        for (int j = 0; j < 2; j++) {
            auto qk = data[j * hk * D];
            if (hk < rh) {
                Adds(tmp, qk, 0.f, hk * D);
                Duplicate(tmp[hk * D], 0.f, (rh - hk) * D);
                PipeBarrier<PIPE_V>();
                Mul(tmp, tmp, tmp, rh * D);
            } else {
                Mul(tmp, qk, qk, rh * D);
            }
            PipeBarrier<PIPE_V>();
            Add(tmp, tmp, tmp[64], uint64_t(64), uint8_t(rh), BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            BlockReduceSum(reduce, tmp, uint8_t(rh), uint64_t(64), 1, 1, 16);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(scale, reduce, uint8_t(rh / 8), uint64_t(64), 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(scale, scale, 1.e-6f, rh);
            PipeBarrier<PIPE_V>();
            auto rsq = reduce;
            auto nr = reduce[64];
            Rsqrt(rsq, scale, rh);
            PipeBarrier<PIPE_V>();
            Mul(nr, scale, rsq, rh);
            PipeBarrier<PIPE_V>();
            Mul(nr, nr, rsq, rh);
            PipeBarrier<PIPE_V>();
            Muls(nr, nr, -0.5f, rh);
            PipeBarrier<PIPE_V>();
            Adds(nr, nr, 1.5f, rh);
            PipeBarrier<PIPE_V>();
            Mul(scale, rsq, nr, rh);
            PipeBarrier<PIPE_V>();
            if (j == 0) {
                Muls(scale, scale, 0.08838834764831844f, rh);
                PipeBarrier<PIPE_V>();
            }
            if (j == 0 && hasPrev) WaitFlag<HardEvent::MTE3_V>(0);
            Adds(metaOut[j * d.V], scale, 0.f, hk);
            PipeBarrier<PIPE_V>();
        }
        // Interleave a (branchless full-FP32 softplus+exp) and b (sigmoid) vector instructions.
        // Split u = exp(-|a|) at kSplit = 1/64: log1p(u) = taylor(min(u, t)) + (ln(1+max(u, t)) - ln(1+t)),
        // avoiding FP32 cancellation in ln(1+u) when a <= -16.7 while cancelling the high branch bit-exactly.
        constexpr float kSplit = 0.015625f;
        Add(a, a, bias, d.V);
        Muls(b, b, -1.f, d.V);
        PipeBarrier<PIPE_V>();
        Abs(tmp, a, d.V);
        Exp(b, b, d.V);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, -1.f, d.V);
        Adds(b, b, 1.f, d.V);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, d.V);
        Duplicate(tmp[128], 1.f, d.V);
        PipeBarrier<PIPE_V>();
        Mins(tmp[64], tmp, kSplit, d.V);
        Maxs(tmp[192], tmp, kSplit, d.V);
        Div(b, tmp[128], b, d.V);
        PipeBarrier<PIPE_V>();
        Muls(tmp[256], tmp[64], -0.25f, d.V);
        Adds(tmp[192], tmp[192], 1.f, d.V);
        PipeBarrier<PIPE_V>();
        Adds(tmp[256], tmp[256], 0.33333334f, d.V);
        Ln(tmp[192], tmp[192], d.V);
        PipeBarrier<PIPE_V>();
        Mul(tmp[256], tmp[256], tmp[64], d.V);
        Sub(tmp[192], tmp[192], lnt, d.V);
        PipeBarrier<PIPE_V>();
        Adds(tmp[256], tmp[256], -0.5f, d.V);
        Maxs(a, a, 0.f, d.V);
        PipeBarrier<PIPE_V>();
        Mul(tmp[256], tmp[256], tmp[64], d.V);
        PipeBarrier<PIPE_V>();
        Adds(tmp[256], tmp[256], 1.f, d.V);
        PipeBarrier<PIPE_V>();
        Mul(tmp[256], tmp[256], tmp[64], d.V);
        PipeBarrier<PIPE_V>();
        Add(tmp[256], tmp[256], tmp[192], d.V);
        PipeBarrier<PIPE_V>();
        Add(a, a, tmp[256], d.V);
        PipeBarrier<PIPE_V>();
        Mul(a, a, al, d.V);
        PipeBarrier<PIPE_V>();
        Muls(a, a, -1.f, d.V);
        PipeBarrier<PIPE_V>();
        Exp(a, a, d.V);
        PipeBarrier<PIPE_V>();
        Adds(metaOut[2 * d.V], a, 0.f, d.V);
        Adds(metaOut[3 * d.V], b, 0.f, d.V);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        store(gm<float>(prepared)[int64_t(t) * 4 * d.V], metaOut, 4 * d.V);
        SetFlag<HardEvent::MTE3_V>(0);

        // Compute gamma * silu(Z) and overlap next token's MTE2 prefetch right after Cast(data, zStage).
        Cast(data, zStage, RoundMode::CAST_NONE, d.Z);
        if (nextT < d.T) {
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            prepareShortLoadToken(d, filtered, ba, qkvz, qkStage, bStage, aStage, zStage, hk, nextT);
        }
        PipeBarrier<PIPE_V>();
        Muls(tmp, data, -1.f, d.Z);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, d.Z);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.f, d.Z);
        PipeBarrier<PIPE_V>();
        Div(data, data, tmp, d.Z);
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < D; j += 64) {
            Mul(data[j], data[j], gamma[j], uint64_t(64), uint8_t(d.V), BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        }
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        store(gm<float>(qkvz)[int64_t(t) * (d.C + d.Z) / 2], data, d.Z);
        SetFlag<HardEvent::MTE3_V>(1);
        hasPrev = true;
    }
    if (hasPrev) {
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
    }
    sync();
}

__aicore__ inline void readHeads(LocalTensor<float> dst, GlobalTensor<bf> src, int rows, int pitch)
{
    auto narrow = local<bf>(160 * 1024, 2048);
    readRows(narrow, src, rows, 128, pitch);
    Cast(dst, narrow, RoundMode::CAST_NONE, rows * 128);
    sync();
}

// Each task stages at most eight complete heads. All rowwise DMA and RMS
// reductions are batched; only the causal correction loop is token-serial.
#include "wide_short_verify.hpp"
#include "grouped_ba_verify.hpp"
}  // namespace mega
