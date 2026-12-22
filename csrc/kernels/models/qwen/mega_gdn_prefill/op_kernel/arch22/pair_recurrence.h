// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "chunk_matrices.h"
#include "finish_chunk.h"
#include "prepare_activations.h"

namespace mega_gdn {
namespace paired {
using Row = Catlass::layout::RowMajor;
using Column = Catlass::layout::ColumnMajor;
constexpr uint32_t b = kChunkRows, d = kHeadDim, e = b * d, kb = 1024;

// Each AIC has two AIV peers and can pipeline two independent head slices.
// One set of four mode-2 flags belongs to each in-flight slice.
struct Slice {
    uint32_t head, start, width, lane;
    uint32_t memoryHead = 0xffffffffU;
    __aicore__ inline uint32_t StateHead() const
    {
        return memoryHead == 0xffffffffU ? head : memoryHead;
    }
    __aicore__ inline uint32_t Flag(uint32_t phase) const
    {
        return lane * 4 + phase;
    }
};

__aicore__ inline Slice GetSlice(uint32_t task, uint32_t wholeHeads, uint32_t groups, uint32_t lane, uint32_t sub,
                                 bool vector)
{
    // Leading heads have one owner. Each subsequent head is split into equal Dv stripes.
    const bool whole = task < wholeHeads;
    const uint32_t stripe = whole ? 0 : task - wholeHeads;
    const uint32_t head = whole ? task : wholeHeads + stripe / groups;
    const uint32_t full = whole ? d : d / groups;
    const uint32_t width = vector ? full / 2 : full;
    return {head, (stripe % groups) * full + sub * width, width, lane};
}

__aicore__ inline void Predict(GM_ADDR qkv, GM_ADDR cubeState, GM_ADDR pred, uint32_t j, uint32_t n, uint32_t k,
                               uint32_t v, Slice slice, uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width, channels = (2 * k + v) * d;
    CrossCoreWaitFlag(slice.Flag(3));

    auto key = qkv + 2 * (j * b * channels + 2 * (head / (v / k)) * e);
    auto state = cubeState + 2 * (slice.StateHead() * d + start) * d;
    if (seedSlot != 0xffffffffU) {
        ChunkProduct<Row, Column, b> product;
        product.Run(key, state, pred + 4 * (seedSlot * e + start), n, width, d, d, d, d);
        CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(0));
        return;
    }
    auto prediction = pred + 4 * ((j * v + head) * 2 * e + start);
    if (n == b) {
        ChunkProduct<Row, Column, 2 * b> product;
        product.Run(key, state, prediction, 2 * b, width, d, d, d, d);
    } else {
        // Each library product drains its local flags before the successor starts.
        for (uint32_t panel = 0; panel < 2; ++panel) {
            ChunkProduct<Row, Column, 2 * b> product;
            product.Run(key + panel * 2 * e, state, prediction + panel * 4 * e, n, width, d, d, d, d);
        }
    }
    CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(0));
}
template <class LA, class LB>
struct ResidentProduct {
    using B = typename ChunkProduct<LA, LB, 128>::Block;
    using A1 = typename B::LayoutAInL1;
    using B1 = typename B::LayoutBInL1;
    using A0 = typename B::LayoutAInL0;
    using B0 = typename B::LayoutBInL0;
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> res;
    __aicore__ inline void LoadA(uint32_t addr, GM_ADDR src, uint32_t m, uint32_t k, uint32_t lda)
    {
        auto a = res.l1Buf.template GetBufferByByte<bfloat16_t>(addr);
        typename B::CopyGmToL1A{}(a, GlobalView<bfloat16_t>(src), A1::template MakeLayout<bfloat16_t>(m, k),
                                  LA{m, k, lda});
    }
    __aicore__ inline void LoadB(uint32_t addr, GM_ADDR src, uint32_t k, uint32_t n, uint32_t ldb)
    {
        auto b = res.l1Buf.template GetBufferByByte<bfloat16_t>(addr);
        typename B::CopyGmToL1B{}(b, GlobalView<bfloat16_t>(src), B1::template MakeLayout<bfloat16_t>(k, n),
                                  LB{k, n, ldb});
    }
    __aicore__ inline void FetchA(uint32_t bank, uint32_t src, uint32_t m, uint32_t k)
    {
        auto dst = res.l0ABuf.template GetBufferByByte<bfloat16_t>(bank);
        auto l1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(src);
        typename B::CopyL1ToL0A{}(dst, l1, A0::template MakeLayout<bfloat16_t>((m + 15) / 16 * 16, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
    }
    __aicore__ inline void FetchB(uint32_t bank, uint32_t src, uint32_t k, uint32_t n)
    {
        auto dst = res.l0BBuf.template GetBufferByByte<bfloat16_t>(bank);
        auto l1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(src);
        typename B::CopyL1ToL0B{}(dst, l1, B0::template MakeLayout<bfloat16_t>(k, (n + 15) / 16 * 16),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
    }
    __aicore__ inline void Multiply(uint32_t ai, uint32_t bi, uint32_t acc, uint32_t m, uint32_t n, uint32_t k)
    {
        auto lhs = res.l0ABuf.template GetBufferByByte<bfloat16_t>(ai);
        auto rhs = res.l0BBuf.template GetBufferByByte<bfloat16_t>(bi);
        auto dst = res.l0CBuf.template GetBufferByByte<float>(acc);
        typename B::TileMmad{}(dst, lhs, rhs, (m + 15) / 16 * 16, (n + 15) / 16 * 16, k, true);
    }
    __aicore__ inline void Publish(uint32_t acc, GM_ADDR dest, uint32_t m, uint32_t n, uint32_t ldc)
    {
        auto dst = GlobalView<float>(dest);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(acc);
        auto layout = Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord((m + 15) / 16 * 16, (n + 15) / 16 * 16));
        typename B::CopyL0CToGm{}(dst, c0, Row{m, n, ldc}, layout);
    }
    __aicore__ inline void Keep(uint32_t ai, uint32_t bi, uint32_t dest, uint32_t m, uint32_t n, uint32_t k,
                                uint32_t ldc)
    {
        auto a1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(ai),
             b1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(bi);
        auto a0 = res.l0ABuf.template GetBufferByByte<bfloat16_t>(0),
             b0 = res.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(0);
        uint32_t mr = (m + 15) / 16 * 16, nr = (n + 15) / 16 * 16;
        WaitPipe<HardEvent::MTE2_MTE1>();
        typename B::CopyL1ToL0A{}(a0, a1, A0::template MakeLayout<bfloat16_t>(mr, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
        typename B::CopyL1ToL0B{}(b0, b1, B0::template MakeLayout<bfloat16_t>(k, nr),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
        WaitPipe<HardEvent::MTE1_M>();
        typename B::TileMmad{}(c0, a0, b0, mr, nr, k, true);
        auto u = res.l1Buf.template GetBufferByByte<bfloat16_t>(dest);
        AscendC::FixpipeParamsV220 params(nr, mr, mr, mr, false);
        params.quantPre = QuantMode_t::F322BF16;
        WaitPipe<HardEvent::M_FIX>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(u, c0, params);
        WaitPipe<HardEvent::FIX_MTE1>();
        WaitPipe<HardEvent::M_MTE1>();
        WaitPipe<HardEvent::MTE1_MTE2>();
        WaitPipe<HardEvent::FIX_M>();
    }
    __aicore__ inline void Run(uint32_t ai, uint32_t bi, GM_ADDR out, uint32_t m, uint32_t n, uint32_t k, uint32_t ldc)
    {
        auto a1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(ai),
             b1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(bi);
        auto a0 = res.l0ABuf.template GetBufferByByte<bfloat16_t>(0),
             b0 = res.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(0);
        uint32_t mr = (m + 15) / 16 * 16, nr = (n + 15) / 16 * 16;
        WaitPipe<HardEvent::MTE2_MTE1>();
        typename B::CopyL1ToL0A{}(a0, a1, A0::template MakeLayout<bfloat16_t>(mr, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
        typename B::CopyL1ToL0B{}(b0, b1, B0::template MakeLayout<bfloat16_t>(k, nr),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
        WaitPipe<HardEvent::MTE1_M>();
        typename B::TileMmad{}(c0, a0, b0, mr, nr, k, true);
        auto lc = Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord(mr, nr));
        WaitPipe<HardEvent::M_FIX>();
        auto dest = GlobalView<float>(out);
        typename B::CopyL0CToGm{}(dest, c0, Row{m, n, ldc}, lc);
        WaitPipe<HardEvent::MTE1_MTE2>();
        WaitPipe<HardEvent::M_MTE1>();
        WaitPipe<HardEvent::FIX_M>();
    }
};
template <bool grouped = false>
__aicore__ inline void PredictSiblings(GM_ADDR qkv, GM_ADDR mirror, GM_ADDR pred, uint32_t j, uint32_t first,
                                       uint32_t k, uint32_t v, bool nz, uint32_t group = 0)
{
    ResidentProduct<Row, Column> mm;
    constexpr uint32_t m = 2 * b;
    const uint32_t channels = (2 * k + v) * d;
    GM_ADDR panel = qkv + 2UL * (j * b * channels + 2 * (first / (v / k)) * e);
    GM_ADDR state = mirror;
    GM_ADDR out = pred + 8UL * (j * v + first) * e;
    mm.LoadA(0, panel, m, d, d);
    WaitPipe<HardEvent::MTE2_MTE1>();
    mm.FetchA(0, 0, m, d);

    for (uint32_t lane = 0; lane < 2; ++lane) {
        const bool newKey = grouped && lane && first / (v / k) != (first + 1) / (v / k);
        if constexpr (grouped) {
            if (!lane) CrossCoreWaitFlag(4 * group + 3);
            if (newKey) {
                mm.LoadA(128 * kb, panel + 4 * e, m, d, d);
                WaitPipe<HardEvent::MTE2_MTE1>();
                mm.FetchA(16 * kb, 128 * kb, m, d);
            }
        } else
            CrossCoreWaitFlag(4 * lane + 3);
        const uint32_t buf = lane * 32 * kb;
        if (nz)
            DataCopy(mm.res.l1Buf.template GetBufferByByte<bfloat16_t>(32 * kb + buf),
                     GlobalView<bfloat16_t>(state + 2UL * lane * d * d), d * d);
        else
            mm.LoadB(32 * kb + buf, state + 2 * lane * d * d, d, d, d);
        WaitPipe<HardEvent::MTE2_MTE1>();
        mm.FetchB(buf, 32 * kb + buf, d, d);
        WaitPipe<HardEvent::MTE1_M>();
        mm.Multiply(newKey ? 16 * kb : 0, buf, buf, m, d, d);
        WaitPipe<HardEvent::M_FIX>();
        mm.Publish(buf, out + 8 * lane * e, m, d, d);
        if (!grouped || lane) CrossCoreSetFlag<2, PIPE_FIX>(4 * (grouped ? group : lane));
    }
    WaitPipe<HardEvent::MTE1_MTE2>();
    WaitPipe<HardEvent::M_MTE1>();
    WaitPipe<HardEvent::FIX_M>();
}
template <bool grouped = false>
__aicore__ inline void UpdateSiblings(GM_ADDR ws, const Workspace& w, uint32_t j, uint32_t h0, uint32_t v, bool nz,
                                      uint32_t group = 0)
{
    ResidentProduct<Row, Row> solve;
    ResidentProduct<Column, Row> state;
    constexpr uint32_t chunkBytes = 2 * e;
    constexpr uint32_t stride = 32 * kb;
    // Each lane uses 32 KiB in L1, L0A and L0B and 64 KiB in L0C.
    for (uint32_t l = 0; l < 2; ++l) {
        const uint32_t h = h0 + l, t = j * v + h, off = l * stride;
        const auto wj = ws + w.weighted + 2UL * j * v * b * (b + d);
        solve.LoadA(off, ws + w.coefficients + 2UL * t * b * b, b, b, b);
        solve.LoadA(off + 2 * kb, wj + 2UL * h * b * b, b, b, b);
        state.LoadB(off + 4 * kb, wj + 2UL * v * b * b + h * chunkBytes, b, d, d);
    }
    WaitPipe<HardEvent::MTE2_MTE1>();
    for (uint32_t l = 0; l < 2; ++l) {
        const uint32_t off = l * stride, acc = l * 64 * kb;
        solve.FetchA(off, off, b, b);
        solve.FetchA(off + 2 * kb, off + 2 * kb, b, b);
        state.FetchB(off + 8 * kb, off + 4 * kb, b, d);
        if (!grouped || !l) CrossCoreWaitFlag(4 * (grouped ? group : l) + 1);
        solve.LoadB(off + 12 * kb, ws + w.innovations + chunkBytes * (j * v + h0 + l), b, d, d);
        WaitPipe<HardEvent::MTE2_MTE1>();
        solve.FetchB(off, off + 12 * kb, b, d);
        WaitPipe<HardEvent::MTE1_M>();
        solve.Multiply(off, off, acc, b, d, b);
        WaitPipe<HardEvent::M_FIX>();
        auto dest = solve.res.l1Buf.template GetBufferByByte<bfloat16_t>(off + 20 * kb);
        auto src = solve.res.l0CBuf.template GetBufferByByte<float>(acc);
        AscendC::FixpipeParamsV220 params(d, b, b, b, false);
        params.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dest, src, params);
        WaitPipe<HardEvent::FIX_MTE1>();
        WaitPipe<HardEvent::FIX_M>();
        state.FetchA(off + 8 * kb, off + 20 * kb, d, b);
        solve.FetchB(off + 16 * kb, off + 20 * kb, b, d);
        WaitPipe<HardEvent::MTE1_M>();
        state.Multiply(off + 8 * kb, off + 8 * kb, acc, d, d, b);
        WaitPipe<HardEvent::M_FIX>();
        if (nz) {
            auto target = GlobalView<float>(ws + w.deltaState + 4UL * (h0 + l) * d * d);
            auto source = state.res.l0CBuf.template GetBufferByByte<float>(acc);
            AscendC::FixpipeParamsV220 params(d, d, d, 2 * d, false);
            params.isChannelSplit = false;
            AscendC::Fixpipe<float, float, AscendC::CFG_NZ>(target, source, params);
        } else
            state.Publish(acc, ws + w.deltaState + 4UL * (h0 + l) * d * d, d, d, d);
        if (!grouped || l) CrossCoreSetFlag<2, PIPE_FIX>(4 * (grouped ? group : l) + 2);
    }
    WaitPipe<HardEvent::FIX_M>();
    for (uint32_t l = 0; l < 2; ++l) {
        const uint32_t off = l * stride, acc = l * 64 * kb;
        solve.Multiply(off + 2 * kb, off + 16 * kb, acc, b, d, b);
        WaitPipe<HardEvent::M_FIX>();
        solve.Publish(acc, ws + w.localOutput + 4UL * (j * v + h0 + l) * e, b, d, d);
    }
    WaitPipe<HardEvent::MTE1_MTE2>();
    WaitPipe<HardEvent::M_MTE1>();
    WaitPipe<HardEvent::FIX_M>();
}
__aicore__ inline void UpdateProducts(GM_ADDR u, GM_ADDR coeff, GM_ADDR weighted, GM_ADDR local, GM_ADDR delta,
                                      uint32_t j, uint32_t n, uint32_t v, Slice slice, uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width;
    // The corrected innovation is consumed by two Cube products. Fixpipe writes
    // NZ once in L1. Its transpose is an nZ A operand for the state update.
    const uint32_t tile = j * v + head, srcTile = seedSlot == 0xffffffffU ? tile : seedSlot;
    constexpr uint32_t invBank = 0, rhsBank = 8192, uBank = 24576, wBank = 40960, aBank = 65536;
    auto wk = weighted + 2 * (j * v * b * (b + d) + v * b * b + head * e);
    ResidentProduct<Row, Row> solve;
    ResidentProduct<Column, Row> state;
    static_assert(std::is_same_v<typename decltype(state)::A1, Catlass::layout::nZ>, "state needs transposed NZ");
    static_assert(std::is_same_v<typename decltype(solve)::B1, Catlass::layout::zN>, "output needs NZ");
    solve.LoadA(invBank, coeff + 2 * tile * b * b, n, n, b);
    state.LoadB(wBank, wk, n, d, d);
    if (seedSlot == 0xffffffffU) solve.LoadA(aBank, weighted + 2 * (j * v * b * (b + d) + head * b * b), n, n, b);
    WaitPipe<HardEvent::MTE2_MTE1>();
    solve.FetchA(0, invBank, n, n);
    state.FetchB(16 * kb, wBank, n, d);
    if (seedSlot == 0xffffffffU) solve.FetchA(16 * kb, aBank, n, n);
    CrossCoreWaitFlag(slice.Flag(1));
    solve.LoadB(rhsBank, u + 2 * (srcTile * e + start), n, width, d);
    WaitPipe<HardEvent::MTE2_MTE1>();
    solve.FetchB(0, rhsBank, n, width);
    WaitPipe<HardEvent::MTE1_M>();
    solve.Multiply(0, 0, 0, n, width, n);
    uint32_t mr = (n + 15) / 16 * 16, nr = (width + 15) / 16 * 16;
    auto kept = solve.res.l1Buf.template GetBufferByByte<bfloat16_t>(uBank);
    auto c0 = solve.res.l0CBuf.template GetBufferByByte<float>(0);
    AscendC::FixpipeParamsV220 params(nr, mr, mr, mr, false);
    params.quantPre = QuantMode_t::F322BF16;
    WaitPipe<HardEvent::M_FIX>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(kept, c0, params);
    WaitPipe<HardEvent::FIX_MTE1>();
    state.FetchA(32 * kb, uBank, width, n);
    WaitPipe<HardEvent::MTE1_M>();
    state.Multiply(32 * kb, 16 * kb, 32 * kb, width, d, n);
    if (seedSlot == 0xffffffffU) solve.FetchB(32 * kb, uBank, n, width);
    WaitPipe<HardEvent::M_FIX>();
    state.Publish(32 * kb, delta + 4 * (slice.StateHead() * d + start) * d, width, d, d);
    CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(2));
    if (seedSlot == 0xffffffffU) {
        WaitPipe<HardEvent::MTE1_M>();
        solve.Multiply(16 * kb, 32 * kb, 0, n, width, n);
        WaitPipe<HardEvent::M_FIX>();
        solve.Publish(0, local + 4 * (tile * e + start), n, width, d);
    }
    WaitPipe<HardEvent::MTE1_MTE2>();
    WaitPipe<HardEvent::M_MTE1>();
    WaitPipe<HardEvent::FIX_M>();
}
template <bool four = false>
__aicore__ inline void Solve(GM_ADDR qkv, GM_ADDR ep, GM_ADDR beta, GM_ADDR pred, GM_ADDR u, uint32_t j, uint32_t n,
                             uint32_t k, uint32_t v, Slice slice, uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width, lane = slice.lane;
    auto decay = UbTensor<float>(4 * kb + lane * 128, b);
    auto scales = UbTensor<float>(10 * kb, b);
    auto broadcast = UbTensor<float>(12 * kb, b * 8);
    auto sol = UbTensor<float>(16 * kb, b * width), prior = UbTensor<float>(24 * kb, b * width);
    auto values = UbTensor<bfloat16_t>((four ? 48 : 116) * kb, b * width),
         packed = UbTensor<bfloat16_t>((four ? 52 : 120) * kb, b * width);
    uint32_t size = n * width, tile = j * v + head;
    const DataCopyParams load{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 8),
                              static_cast<uint16_t>((d - width) / 8), 0};
    const DataCopyParams bfLoad{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 16),
                                static_cast<uint16_t>((d - width) / 16), 0};
    const DataCopyParams bfStore{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 16), 0,
                                 static_cast<uint16_t>((d - width) / 16)};

    WaitPipe<HardEvent::V_MTE2>();
    DataCopy(decay, GlobalView<float>(ep)[2 * tile * b], b);
    DataCopy(scales, GlobalView<float>(beta)[tile * b], b);
    if constexpr (four) WaitPipe<HardEvent::MTE3_MTE2>();
    DataCopy(values, GlobalView<bfloat16_t>(qkv)[j * b * (2 * k + v) * d + (2 * k + head) * e + start], bfLoad);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(sol, values, RoundMode::CAST_NONE, size);

    Brcb(broadcast, decay, static_cast<uint8_t>((n + 7) / 8), {1, 8});
    if (!four || !((slice.lane) % 2)) CrossCoreWaitFlag(four ? 4 * (slice.lane / 2) + 0 : slice.Flag(0));
    DataCopy(prior, GlobalView<float>(pred)[(seedSlot == 0xffffffffU ? tile * 2 : seedSlot) * e + start], load);
    WaitPipe<HardEvent::MTE2_V>();
    const uint8_t stride = width / 8;
    Mul(prior, prior, broadcast, width, n, {1, 1, 0, stride, stride, 1});
    PipeBarrier<PIPE_V>();
    Sub(sol, sol, prior, size);
    Brcb(broadcast, scales, static_cast<uint8_t>((n + 7) / 8), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(sol, sol, broadcast, width, n, {1, 1, 0, stride, stride, 1});
    PipeBarrier<PIPE_V>();
    WaitPipe<HardEvent::MTE3_V>();
    Cast(packed, sol, RoundMode::CAST_RINT, size);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(u)[(seedSlot == 0xffffffffU ? tile : seedSlot) * e + start], packed, bfStore);
    if (!four || slice.lane % 2) CrossCoreSetFlag<2, PIPE_MTE3>(four ? 4 * (slice.lane / 2) + 1 : slice.Flag(1));
}
template <bool four = false>
__aicore__ inline void OpenState(GM_ADDR saved, GM_ADDR cubeState, GM_ADDR cache, uint64_t slot, uint64_t ssmSlotStride,
                                 bool firstWindow, bool warm, Slice slice, bool nz = false)
{
    const uint32_t offset = (slice.head * d + slice.start) * d, count = slice.width * d;
    auto live = UbTensor<float>(((four ? 64 : 128) + 32 * slice.lane) * kb, count);
    auto mirror = UbTensor<bfloat16_t>((four ? 48 : 64) * kb, count);
    WaitPipe<HardEvent::MTE3_V>();
    WaitPipe<HardEvent::MTE3_MTE2>();
    if (firstWindow && !warm) {
        Duplicate(live, 0.0f, count);
        PipeBarrier<PIPE_V>();
    } else {
        auto source = firstWindow ? cache + 4UL * slot * ssmSlotStride : saved;
        if (nz) {
            auto gm = GlobalView<float>(source)[slice.head * d * d + slice.start];
            for (uint32_t band = 0; band < slice.width / 16; ++band)
                DataCopy(live[band * d * 16], gm[band * 16], DataCopyParams{d, 2, (d - 16) / 8, 0});
        } else
            DataCopy(live, GlobalView<float>(source)[offset], count);
        WaitPipe<HardEvent::MTE2_V>();
    }
    Cast(mirror, live, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(cubeState)[offset], mirror, count);
    if (!four || slice.lane % 2) CrossCoreSetFlag<2, PIPE_MTE3>(four ? 4 * (slice.lane / 2) + 3 : slice.Flag(3));
}
template <bool four = false>
__aicore__ inline void Commit(GM_ADDR states, GM_ADDR cubeState, GM_ADDR cache, GM_ADDR delta, uint32_t j, uint32_t n,
                              uint32_t rows, uint64_t ssmSlotStride, uint64_t slot, bool endRequest, Slice slice,
                              bool nz = false)
{
    const auto head = slice.head, start = slice.start, width = slice.width, lane = slice.lane;
    const uint32_t count = width * d, stateOffset = (head * d + start) * d;
    auto live = UbTensor<float>(((four ? 64 : 128) + 32 * lane) * kb, count),
         change = UbTensor<float>((four ? 16 : 32) * kb, count);
    auto mirror = UbTensor<bfloat16_t>((four ? 48 : 64) * kb, count);
    auto decay = UbTensor<float>(4 * kb + lane * 128, b);

    WaitPipe<HardEvent::V_MTE2>();
    if constexpr (!four) WaitPipe<HardEvent::MTE2_S>();
    const float scale = decay.GetValue(n - 1);
    WaitPipe<HardEvent::S_MTE2>();
    Muls(live, live, scale, count);
    PipeBarrier<PIPE_V>();
    if (!four || !((slice.lane) % 2)) CrossCoreWaitFlag(four ? 4 * (slice.lane / 2) + 2 : slice.Flag(2));
    DataCopy(change, GlobalView<float>(delta)[stateOffset], count);
    WaitPipe<HardEvent::MTE2_V>();

    Add(live, live, change, count);
    PipeBarrier<PIPE_V>();
    if ((j + 1) * b < rows) {
        WaitPipe<HardEvent::MTE3_V>();
        Cast(mirror, live, RoundMode::CAST_RINT, count);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(cubeState)[stateOffset], mirror, count);
    } else {
        WaitPipe<HardEvent::V_MTE3>();
        if (nz) {
            auto dest = endRequest ? cache + 4UL * slot * ssmSlotStride : states;
            auto gm = GlobalView<float>(dest)[head * d * d + start];
            for (uint32_t band = 0; band < width / 16; ++band)
                DataCopy(gm[band * 16], live[band * d * 16], DataCopyParams{d, 2, 0, (d - 16) / 8});
        } else if (endRequest)
            DataCopy(GlobalView<float>(cache)[slot * ssmSlotStride + stateOffset], live, count);
        else
            DataCopy(GlobalView<float>(states)[stateOffset], live, count);
    }
    if (!four || slice.lane % 2) CrossCoreSetFlag<2, PIPE_MTE3>(four ? 4 * (slice.lane / 2) + 3 : slice.Flag(3));
}
}  // namespace paired

struct LookaheadQuant {
    GM_ADDR input = nullptr;
    GM_ADDR quant = nullptr;
    GM_ADDR scales = nullptr;
    uint32_t rows = 0;
};
__aicore__ inline void PairRecurrence(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const BlockTiling& t,
                                      uint32_t rows, uint64_t slot, bool firstWindow, bool warm, bool endRequest,
                                      uint32_t active = 0, LookaheadQuant ahead = {}, bool adjacentPairs = false,
                                      bool carryIn = false, bool carryOut = false)
{
    using namespace paired;
    uint32_t core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        sub = GetSubBlockIdx();
        core /= GetSubBlockNum();
    }
    const uint32_t v = t.valueHeads, k = t.keyHeads, cores = active ? active : t.cubeCores;
    // On the 20-core A2, 27B has four more heads than AICs. Give each of
    // those four heads four column stripes so sixteen cores can share the tail.
    const uint32_t wholeHeads = (cores >= 16 && cores < v && v == 24) ? cores : 0;
    const uint32_t groups = wholeHeads ? 4 : ((2 * v <= cores) ? 2 : 1);
    const uint32_t tasks = wholeHeads + (v - wholeHeads) * groups;
    const auto& w = t.workspace;
    if (((active == 6 && v == 24) || (active == 8 && v == 32 && adjacentPairs)) && rows % b == 0) {
        // Keep four state slices per Vector peer. Adjacent lanes share one flag for each phase.
        uint32_t head = 4 * core;
        if ASCEND_IS_AIV {
            if (!carryIn)
                for (uint32_t l = 0; l < 4; ++l)
                    OpenState<true>(ws + w.state, ws + w.cubeState, cache, slot, t.ssmSlotStride, firstWindow, warm,
                                    Slice{head + l, sub * (d / 2), d / 2, l}, true);
        }
        for (uint32_t j = 0; j * b < rows; ++j) {
            for (uint32_t group = 0; group < 2; ++group) {
                uint32_t h = head + 2 * group;
                if ASCEND_IS_AIC
                    PredictSiblings<true>(qkv, ws + w.cubeState + 2UL * h * d * d, ws + w.predictions, j, h, k, v, true,
                                          group);
                else
                    for (uint32_t l = 2 * group; l < 2 * group + 2; ++l)
                        Solve<true>(qkv, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, b, k, v,
                                    Slice{head + l, sub * (d / 2), d / 2, l});
            }
            if ASCEND_IS_AIV {
                // Quantize a later window while Cube consumes the four innovations.
                // The current four decays stay at 4 KiB and the four FP32 states start at 64 KiB.
                const uint32_t rowsPerWorker = v == 32 ? 2 : 3;
                const uint32_t first = (j * 2 * cores + GetBlockIdx()) * rowsPerWorker;
                for (uint32_t offset = 0; offset < rowsPerWorker && first + offset < ahead.rows; offset += 2) {
                    const uint32_t remaining = ahead.rows - first - offset;
                    const uint32_t owned = rowsPerWorker - offset;
                    uint32_t count = remaining < owned ? remaining : owned;
                    QuantizeLookaheadRows(ahead.input, ahead.quant, ahead.scales, first + offset, count < 2 ? count : 2,
                                          t.hidden);
                }
                // All four Solve calls have issued their decay loads on this AIV's MTE2.
                // One fence makes the four distinct UB slices visible to scalar GetValue in Commit.
                WaitPipe<HardEvent::MTE2_S>();
            }
            for (uint32_t group = 0; group < 2; ++group) {
                uint32_t h = head + 2 * group;
                if ASCEND_IS_AIC
                    UpdateSiblings<true>(ws, w, j, h, v, true, group);
                else
                    for (uint32_t l = 2 * group; l < 2 * group + 2; ++l)
                        Commit<true>(ws + w.state, ws + w.cubeState, cache, ws + w.deltaState, j, b,
                                     carryOut ? rows + b : rows, t.ssmSlotStride, slot, endRequest,
                                     Slice{head + l, sub * (d / 2), d / 2, l}, true);
            }
        }
        if ASCEND_IS_AIC {
            // PredictSiblings consumes these two final mirror-ready flags at entry
            // to the next window. Drain them here when that window will reload.
            if (!carryOut) {
                CrossCoreWaitFlag(3);
                CrossCoreWaitFlag(7);
            }
        }
        return;
    }
    for (uint32_t first = adjacentPairs ? 2 * core : core; first < tasks; first += 2 * cores) {
        const uint32_t lanes = (first + (adjacentPairs ? 1 : cores) < tasks) ? 2 : 1;
        // With 16 owners, the two adjacent value heads use the same Q/K panel.
        const bool siblings = (adjacentPairs || cores == 16) && v == 32 && k == 16;
        const uint32_t firstHead = siblings && !adjacentPairs ? 2 * first : first;
        const uint32_t headStep = siblings ? 1 : cores;
        const bool nz = siblings && lanes == 2 && rows % b == 0;
        if ASCEND_IS_AIV {
            for (uint32_t lane = 0; lane < lanes; ++lane)
                OpenState(ws + w.state, ws + w.cubeState, cache, slot, t.ssmSlotStride, firstWindow, warm,
                          GetSlice(firstHead + lane * headStep, wholeHeads, groups, lane, sub, true), nz);
        }
        for (uint32_t j = 0; j * b < rows; ++j) {
            const uint32_t n = rows - j * b < b ? rows - j * b : b;
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                uint32_t task = firstHead + lane * headStep;
                if ASCEND_IS_AIC {
                    if (siblings && lanes == 2 && n == b) {
                        if (lane == 0)
                            PredictSiblings(qkv, ws + w.cubeState + 2UL * firstHead * d * d, ws + w.predictions, j,
                                            firstHead, k, v, nz);
                    } else {
                        Predict(qkv, ws + w.cubeState, ws + w.predictions, j, n, k, v,
                                GetSlice(task, wholeHeads, groups, lane, 0, false));
                    }
                } else {
                    Solve(qkv, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, n, k, v,
                          GetSlice(task, wholeHeads, groups, lane, sub, true));
                }
            }
            if ASCEND_IS_AIV {
                // The two innovations are published. Quantize one independent token before
                // the Vector peers consume the Cube state increments.
                if (ahead.rows && (adjacentPairs || first == core)) {
                    const uint32_t headGroup = adjacentPairs ? first / (2 * cores) : 0;
                    const uint32_t row = (headGroup * ((rows + b - 1) / b) + j) * 2 * cores + GetBlockIdx();
                    if (row < ahead.rows) {
                        auto inputRow = UbTensor<bfloat16_t>(24 * kb, t.hidden);
                        WaitPipe<HardEvent::V_MTE2>();
                        DataCopy(inputRow, GlobalView<bfloat16_t>(ahead.input)[row * t.hidden], t.hidden);
                        WaitPipe<HardEvent::MTE2_V>();
                        QuantizeRow<true>(inputRow, GlobalView<int8_t>(ahead.quant), GlobalView<float>(ahead.scales),
                                          row, t.hidden);
                    }
                }
            }
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                uint32_t task = firstHead + lane * headStep;
                if ASCEND_IS_AIC {
                    if (siblings && lanes == 2 && n == b) {
                        if (!lane) UpdateSiblings(ws, w, j, firstHead, v, nz);
                    } else {
                        UpdateProducts(ws + w.innovations, ws + w.coefficients, ws + w.weighted, ws + w.localOutput,
                                       ws + w.deltaState, j, n, v, GetSlice(task, wholeHeads, groups, lane, 0, false));
                    }
                } else {
                    Commit(ws + w.state, ws + w.cubeState, cache, ws + w.deltaState, j, n, rows, t.ssmSlotStride, slot,
                           endRequest, GetSlice(task, wholeHeads, groups, lane, sub, true), nz);
                }
            }
        }
        if ASCEND_IS_AIC {
            for (uint32_t lane = 0; lane < lanes; ++lane) CrossCoreWaitFlag(4 * lane + 3);
        }
    }
}
}  // namespace mega_gdn
