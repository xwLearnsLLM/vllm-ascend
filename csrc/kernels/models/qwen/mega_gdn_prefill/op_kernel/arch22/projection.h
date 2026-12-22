// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "quantize.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/layout/layout.hpp"

namespace mega_gdn {
// BF16 weights reside in [out,in], INT8 weights in [in,out]. LayoutB
// represents those two physical matrices directly without a transpose kernel.
template <typename Input, typename Output, typename LayoutB, uint32_t tileM = 128, uint32_t tileN = 256,
          typename LayoutA = Catlass::layout::RowMajor>
__aicore__ inline void Projection(GM_ADDR x, GM_ADDR weight, GM_ADDR y, uint32_t m, uint32_t n, uint32_t k)
{
    using namespace Catlass;
    using Row = layout::RowMajor;
    using Block =
        Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>,
                               GemmShape<tileM, tileN, (sizeof(Input) == 1 ? 512 : 256)>,
                               GemmShape<tileM, tileN, (sizeof(Input) == 1 ? 128 : 64)>, Gemm::GemmType<Input, LayoutA>,
                               Gemm::GemmType<Input, LayoutB>, Gemm::GemmType<Output, Row>>;
    using Kernel = Gemm::Kernel::BasicMatmul<Block, void, Gemm::Block::GemmIdentityBlockSwizzle<3, 1>>;
    typename Kernel::Params params{GemmCoord{m, n, k},
                                   x,
                                   LayoutA::template MakeLayout<Input>(m, k),
                                   weight,
                                   LayoutB::template MakeLayout<Input>(k, n),
                                   y,
                                   Row{m, n}};
    Kernel{}(params);
}

// The 35B INT8 projection consumes 2048 channels. A 128-row slice fits in
// half of L1 and supplies up to four consecutive 256-column weight tiles.
template <bool packed = false>
__aicore__ inline void ProjectResidentInput(GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t rows,
                                            uint32_t width, uint32_t panel, uint32_t core, uint32_t cores)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using WeightLayout = std::conditional_t<packed, layout::zN, R>;
    constexpr uint32_t h = 2048, m = 128, n = 256, group = 4;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FullLoadA<false>, GemmShape<m, n, 256>, GemmShape<m, n, 128>,
                                         Gemm::GemmType<int8_t, R>, Gemm::GemmType<int8_t, WeightLayout>,
                                         Gemm::GemmType<int32_t, R>>;
    Arch::Resource<Arch::AtlasA2> resource;
    Block mm(resource);
    auto lhs = GlobalView<int8_t>(input), rhs = GlobalView<int8_t>(weight);
    auto result = GlobalView<int32_t>(output);
    const R inputLayout{rows, h}, outputLayout{rows, panel ? panel : width};
    const auto weightLayout = WeightLayout::template MakeLayout<int8_t>(h, width);
    const uint32_t bands = width / n, columnGroups = (bands + group - 1) / group, rowTiles = (rows + m - 1) / m;
    uint32_t previous = 0xffffffff;
    // A packed 256-column tile is contiguous along K. Assign adjacent tiles to the same
    // core to reuse its 128-row input resident in L1 through the end of that row.
    const uint32_t tileCount = rowTiles * (packed ? bands : columnGroups);
    const uint32_t firstTile = packed ? tileCount * core / cores : core;
    const uint32_t endTile = packed ? tileCount * (core + 1) / cores : tileCount;
    for (uint32_t tile = firstTile; tile < endTile; tile += packed ? 1 : cores) {
        const uint32_t row = (packed ? tile / bands : tile / columnGroups) * m;
        const uint32_t first = packed ? tile % bands : tile % columnGroups * group;
        const uint32_t actual = rows - row < m ? rows - row : m;
        for (uint32_t band = first; band < bands && band < first + (packed ? 1 : group); ++band) {
            const uint32_t col = band * n;
            const uint64_t offset = uint64_t(row) * width + (panel ? col / panel * m * panel + col % panel : col);
            mm(lhs[row * h], inputLayout, rhs[weightLayout.GetOffset(MatrixCoord{0U, col})], weightLayout,
               result[offset], outputLayout, GemmCoord{actual, n, h}, row != previous);
            previous = row;
        }
    }
    PipeBarrier<PIPE_ALL>();
}
template <class LB, uint32_t M = 128, uint32_t N = 256>
__aicore__ inline void ProjectOnSubset(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t core, uint32_t cores, uint32_t panel = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using B = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<M, N, 512>, GemmShape<M, N, 128>,
                                     Gemm::GemmType<int8_t, R>, Gemm::GemmType<int8_t, LB>, Gemm::GemmType<int32_t, R>>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 1> schedule(GemmCoord{m, n, k}, MatrixCoord{M, N});
    Arch::Resource<Arch::AtlasA2> resource;
    B mm(resource);
    auto lhs = GlobalView<int8_t>(x), rhs = GlobalView<int8_t>(w);
    auto dst = GlobalView<int32_t>(y);
    R la{m, k}, lc{m, n};
    auto lb = LB::template MakeLayout<int8_t>(k, n);
    for (uint32_t i = core; i < schedule.GetCoreLoops(); i += cores) {
        auto tile = schedule.GetBlockCoord(i);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t row = tile.m() * M, col = tile.n() * N;
        const uint32_t offset = panel ? row * n + (col / panel) * M * panel + (col % panel) : row * n + col;
        mm(lhs[row * k], la, rhs[lb.GetOffset(MatrixCoord{0U, col})], lb, dst[offset], R{m, panel ? panel : n}, shape);
    }
    PipeBarrier<PIPE_ALL>();
}
template <typename BfOutput = float>
__aicore__ inline void ProjectRows(GM_ADDR normalized, GM_ADDR quantized, GM_ADDR weight, GM_ADDR result, uint32_t rows,
                                   uint32_t inputs, uint32_t outputs, bool int8)
{
    if (int8) {
        Projection<int8_t, int32_t, Catlass::layout::RowMajor>(quantized, weight, result, rows, outputs, inputs);
    } else {
        Projection<bfloat16_t, BfOutput, Catlass::layout::ColumnMajor>(normalized, weight, result, rows, outputs,
                                                                       inputs);
    }
}
// The stable ABI takes ND weights. Pack once per invocation and reuse them for every window.
template <typename T>
__aicore__ inline void PackStrips(GM_ADDR src, GM_ADDR dst, uint32_t rows, uint32_t cols, uint32_t worker,
                                  uint32_t workers)
{
    constexpr uint32_t strip = 32 / sizeof(T), rowsPerTile = 512;
    const uint32_t groups = cols / strip, rowTiles = (rows + rowsPerTile - 1) / rowsPerTile;
    auto buffer = UbTensor<T>(0, rowsPerTile * strip);
    for (uint32_t task = worker; task < rowTiles * groups; task += workers) {
        const uint32_t group = task % groups, first = task / groups * rowsPerTile;
        const uint16_t count = rows - first < rowsPerTile ? rows - first : rowsPerTile;
        DataCopy(buffer, GlobalView<T>(src)[first * cols + group * strip],
                 DataCopyParams{count, 1, static_cast<uint16_t>(groups - 1), 0});
        WaitPipe<HardEvent::MTE2_MTE3>();
        DataCopy(GlobalView<T>(dst)[(group * rows + first) * strip], buffer, DataCopyParams{count, 1, 0, 0});
        WaitPipe<HardEvent::MTE3_MTE2>();
    }
}

__aicore__ inline void PackWeight(GM_ADDR src, GM_ADDR dst, uint32_t k, uint32_t n, bool int8, uint32_t worker,
                                  uint32_t workers)
{
    if (int8)
        PackStrips<int8_t>(src, dst, k, n, worker, workers);
    else
        PackStrips<bfloat16_t>(src, dst, n, k, worker, workers);
}

__aicore__ inline void PackedProjection(GM_ADDR x, GM_ADDR xq, GM_ADDR weight, GM_ADDR y, uint32_t m, uint32_t k,
                                        uint32_t n, bool int8)
{
    if (int8)
        Projection<int8_t, int32_t, Catlass::layout::zN, 256, 128>(xq, weight, y, m, n, k);
    else
        Projection<bfloat16_t, bfloat16_t, Catlass::layout::nZ>(x, weight, y, m, n, k);
}
// The 397B QKV and Z column groups meet on 256-column Cube boundaries.
// Write Z tiles directly to the next gate buffer while projecting QKV.
template <class WeightLayout = Catlass::layout::ColumnMajor, bool preload = false, uint32_t M = 128, uint32_t N = 256>
__aicore__ inline void BfQkvZ(GM_ADDR input, GM_ADDR weights, GM_ADDR projection, GM_ADDR gate, uint32_t m, uint32_t k,
                              uint32_t n, uint32_t z, uint32_t groups, uint32_t firstCol = 0, uint32_t columns = 0,
                              uint32_t firstCore = 0, uint32_t coreCount = 0)
{
    const uint32_t core = coreCount ? firstCore : GetBlockIdx(), cores = coreCount ? coreCount : GetBlockNum();
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = WeightLayout;
    using Dispatch = std::conditional_t<preload, Gemm::MmadAtlasA2Preload<true>, Gemm::MmadAtlasA2Pingpong<false>>;
    using B = Gemm::Block::BlockMmad<Dispatch, GemmShape<M, N, 256>, GemmShape<M, N, 64>, Gemm::GemmType<bfloat16_t, R>,
                                     Gemm::GemmType<bfloat16_t, C>, Gemm::GemmType<bfloat16_t, R>>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 1> schedule(GemmCoord{m, columns ? columns : n, k}, MatrixCoord{M, N});
    Arch::Resource<Arch::AtlasA2> resource;
    B mm(resource);
    auto lhs = GlobalView<bfloat16_t>(input), rhs = GlobalView<bfloat16_t>(weights);
    auto raw = GlobalView<bfloat16_t>(projection), zg = GlobalView<bfloat16_t>(gate);
    R la{m, k};
    C lb = C::template MakeLayout<bfloat16_t>(k, n);
    uint32_t groupWidth = n / groups, zWidth = z / groups, skip = groupWidth - zWidth;
    for (uint32_t i = core; i < schedule.GetCoreLoops(); i += cores) {
        auto tile = schedule.GetBlockCoord(i);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t row = tile.m() * M, col = firstCol + tile.n() * N, lane = col % groupWidth;
        auto dest = lane < skip ? raw[row * n + col] : zg[row * z + (col / groupWidth) * zWidth + lane - skip];
        if (z == 0 && projection == gate) dest.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        R outLayout{m, lane < skip ? n : z};
        auto weightTile = rhs[lb.GetOffset(MatrixCoord{0U, col})];
        if constexpr (preload) {
            const uint32_t next = i + cores;
            const bool hasNext = next < schedule.GetCoreLoops();
            const auto nextTile = hasNext ? schedule.GetBlockCoord(next) : tile;
            mm(lhs[row * k], la, weightTile, lb, dest, outLayout, lhs[nextTile.m() * M * k],
               rhs[lb.GetOffset(MatrixCoord{0U, firstCol + nextTile.n() * N})], shape,
               schedule.GetActualBlockShape(nextTile), i == core, hasNext);
        } else {
            mm(lhs[row * k], la, weightTile, lb, dest, outLayout, shape);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
template <class WeightLayout = Catlass::layout::RowMajor, bool preload = false, uint32_t M = 128, uint32_t N = 256>
__aicore__ inline void Int8QkvZ(GM_ADDR input, GM_ADDR weights, GM_ADDR projection, uint32_t m, uint32_t k, uint32_t n,
                                uint32_t firstCol = 0, uint32_t columns = 0, uint32_t firstCore = 0,
                                uint32_t coreCount = 0)
{
    const uint32_t core = coreCount ? firstCore : GetBlockIdx(), cores = coreCount ? coreCount : GetBlockNum();
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = WeightLayout;
    using Dispatch = std::conditional_t<preload, Gemm::MmadAtlasA2Preload<true>, Gemm::MmadAtlasA2Pingpong<false>>;
    using B = Gemm::Block::BlockMmad<Dispatch, GemmShape<M, N, 512>, GemmShape<M, N, 128>, Gemm::GemmType<int8_t, R>,
                                     Gemm::GemmType<int8_t, C>, Gemm::GemmType<int32_t, R>>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 1> schedule(GemmCoord{m, columns ? columns : n, k}, MatrixCoord{M, N});
    Arch::Resource<Arch::AtlasA2> resource;
    B mm(resource);
    auto lhs = GlobalView<int8_t>(input), rhs = GlobalView<int8_t>(weights);
    auto raw = GlobalView<int32_t>(projection);
    R la{m, k}, outLayout{m, n};
    C lb = C::template MakeLayout<int8_t>(k, n);
    for (uint32_t i = core; i < schedule.GetCoreLoops(); i += cores) {
        auto tile = schedule.GetBlockCoord(i);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t row = tile.m() * M, col = firstCol + tile.n() * N;
        auto weightTile = rhs[lb.GetOffset(MatrixCoord{0U, col})];
        if constexpr (preload) {
            const uint32_t next = i + cores;
            const bool hasNext = next < schedule.GetCoreLoops();
            const auto nextTile = hasNext ? schedule.GetBlockCoord(next) : tile;
            mm(lhs[row * k], la, weightTile, lb, raw[row * n + col], outLayout, lhs[nextTile.m() * M * k],
               rhs[lb.GetOffset(MatrixCoord{0U, firstCol + nextTile.n() * N})], shape,
               schedule.GetActualBlockShape(nextTile), i == core, hasNext);
        } else {
            mm(lhs[row * k], la, weightTile, lb, raw[row * n + col], outLayout, shape);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void StreamProjection(GM_ADDR x, GM_ADDR xq, GM_ADDR w, GM_ADDR nz, GM_ADDR out, uint32_t rows,
                                        uint32_t k, uint32_t n, bool quant, bool packed, uint32_t panel = 0,
                                        bool retainInput = false)
{
    if (retainInput) {
        ProjectResidentInput(xq, w, out, rows, n, panel, GetBlockIdx(), GetBlockNum());
        return;
    }
    if (panel) {
        ProjectOnSubset<Catlass::layout::RowMajor>(xq, w, out, rows, n, k, GetBlockIdx(), GetBlockNum(), panel);
        return;
    }
    if (packed)
        PackedProjection(x, xq, nz, out, rows, k, n, quant);
    else
        ProjectRows<bfloat16_t>(x, xq, w, out, rows, k, n, quant);
}
}  // namespace mega_gdn
