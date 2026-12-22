// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "projection.h"
#include "quantize.h"
namespace mega_gdn {
// Pack the 48 BA channels into two zN strips. The source weight uses the
// public [hidden, 48] layout. The second strip has 16 zero-padded columns.
__aicore__ inline void PackBA(GM_ADDR in, GM_ADDR out, uint32_t k, uint32_t n, uint32_t worker, uint32_t workers)
{
    constexpr uint32_t band = 32, mRows = 128;
    auto tmp = UbTensor<int8_t>(0, mRows * band);
    uint32_t nBands = (n + band - 1) / band, tiles = k / mRows;
    for (uint32_t task = worker; task < nBands * tiles; task += workers) {
        uint32_t col = task / tiles * band, row = task % tiles * mRows, num = n - col < band ? n - col : band;
        DataCopyPad(tmp, GlobalView<int8_t>(in)[row * n + col], DataCopyExtParams{mRows, num, n - num, 0, 0},
                    DataCopyPadExtParams<int8_t>{true, 0, static_cast<uint8_t>(band - num), 0});
        WaitPipe<HardEvent::MTE2_MTE3>();
        DataCopy(GlobalView<int8_t>(out)[col * k + row * band], tmp, mRows * band);
        WaitPipe<HardEvent::MTE3_MTE2>();
    }
}
template <typename I, typename O, typename L>
__aicore__ inline void BAProduct(GM_ADDR x, GM_ADDR B, GM_ADDR y, uint32_t m, uint32_t k, uint32_t n, L layout,
                                 uint32_t worker = 0, uint32_t workers = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    constexpr uint32_t M = 32, N = 64, K = 1024 / sizeof(I), K0 = 256 / sizeof(I);
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<M, N, K>, GemmShape<M, N, K0>,
                                         Gemm::GemmType<I, R>, Gemm::GemmType<I, L>, Gemm::GemmType<O, R>>;
    if (workers) {
        Arch::Resource<Arch::AtlasA2> resource;
        Block block(resource);
        auto lhs = GlobalView<I>(x), rhs = GlobalView<I>(B);
        auto dst = GlobalView<O>(y);
        for (uint32_t row = worker * M; row < m; row += workers * M) {
            const uint32_t count = m - row < M ? m - row : M;
            block(lhs[row * k], R{m, k}, rhs, layout, dst[row * n], R{m, n}, GemmCoord{count, n, k});
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
    using Kernel = Gemm::Kernel::BasicMatmul<Block, void, Gemm::Block::GemmIdentityBlockSwizzle<1, 0>>;
    typename Kernel::Params pars{GemmCoord{m, n, k}, x, R{m, k}, B, layout, y, R{m, n}};
    Kernel{}(pars);
}
__aicore__ inline void TransposedBA(GM_ADDR input, GM_ADDR weights, GM_ADDR output, uint32_t rows,
                                    uint32_t rotation = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = layout::ColumnMajor;
    constexpr uint32_t M = 16, K = 4096, N = 32, K0 = 256;
    using B =
        Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<false>, GemmShape<M, N, 512>, GemmShape<M, N, K0>,
                               Gemm::GemmType<bfloat16_t, R>, Gemm::GemmType<bfloat16_t, C>, Gemm::GemmType<float, R>>;
    Arch::Resource<Arch::AtlasA2> res;
    B mm(res);
    auto left = GlobalView<bfloat16_t>(weights), x = GlobalView<bfloat16_t>(input);
    auto out = GlobalView<float>(output);
    bool first = true;
    const uint32_t core = (GetBlockIdx() + GetBlockNum() - rotation % GetBlockNum()) % GetBlockNum();
    for (uint32_t row = core * N; row < rows; row += GetBlockNum() * N) {
        mm(left, R{M, K}, x[row * K], C{K, rows}, out[row * M], R{M, N},
           GemmCoord{M, rows - row < N ? rows - row : N, K}, first);
        first = false;
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void PackTransposedBA(GM_ADDR in, GM_ADDR out, uint32_t k, uint32_t n, uint32_t worker,
                                        uint32_t workers)
{
    constexpr uint32_t kBlock = 64;
    auto src = UbTensor<int8_t>(0, kBlock * 16);
    auto dst = UbTensor<int8_t>(2048, kBlock * 16);
    const uint32_t tiles = k / kBlock;
    for (uint32_t tile = worker; tile < tiles; tile += workers) {
        const uint32_t k0 = tile * kBlock;
        DataCopy(src, GlobalView<int8_t>(in)[k0 * n], kBlock * n);
        WaitPipe<HardEvent::MTE2_S>();
        for (uint32_t c = 0; c < n; ++c) {
            for (uint32_t r = 0; r < kBlock; ++r) dst.SetValue(c * kBlock + r, src.GetValue(r * n + c));
        }
        WaitPipe<HardEvent::S_MTE3>();
        DataCopy(GlobalView<int8_t>(out)[k0], dst,
                 DataCopyParams{static_cast<uint16_t>(n), kBlock / 32, 0, static_cast<uint16_t>((k - kBlock) / 32)});
        WaitPipe<HardEvent::MTE3_MTE2>();
    }
}
__aicore__ inline void TransposedBAInt8(GM_ADDR input, GM_ADDR packedWeights, GM_ADDR output, uint32_t rows,
                                        uint32_t rotation = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = layout::ColumnMajor;
    constexpr uint32_t M = 16, K = 4096, N = 32, K0 = 128;
    using B = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<false>, GemmShape<32, N, 512>, GemmShape<32, N, K0>,
                                     Gemm::GemmType<int8_t, R>, Gemm::GemmType<int8_t, C>, Gemm::GemmType<int32_t, R>>;
    Arch::Resource<Arch::AtlasA2> res;
    B mm(res);
    auto left = GlobalView<int8_t>(packedWeights), x = GlobalView<int8_t>(input);
    auto out = GlobalView<int32_t>(output);
    bool first = true;
    const uint32_t core = (GetBlockIdx() + GetBlockNum() - rotation % GetBlockNum()) % GetBlockNum();
    for (uint32_t row = core * N; row < rows; row += GetBlockNum() * N) {
        mm(left, R{M, K}, x[row * K], C{K, rows}, out[row * M], R{M, N},
           GemmCoord{M, rows - row < N ? rows - row : N, K}, first);
        first = false;
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void NarrowBA(GM_ADDR x, GM_ADDR xq, GM_ADDR B, GM_ADDR packed, GM_ADDR y, uint32_t m, uint32_t k,
                                uint32_t n, bool quant)
{
    if (quant && n != 48 && n != 16) {
        ProjectRows<float>(x, xq, B, y, m, k, n, true);
        return;
    }
    if (quant)
        BAProduct<int8_t, int32_t>(xq, packed, y, m, k, n,
                                   Catlass::layout::zN::MakeLayout<int8_t>(k, (n + 31) / 32 * 32));
    else
        BAProduct<bfloat16_t, float>(x, B, y, m, k, n, Catlass::layout::ColumnMajor{k, n});
}
}  // namespace mega_gdn
