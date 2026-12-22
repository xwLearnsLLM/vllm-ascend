#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "verify.hpp"
#include "short_verify.hpp"
#include "singleton.hpp"
#include "window_gram.hpp"
#include "triangular.hpp"
#include "block_carry.hpp"
#include "finish_verify.hpp"
namespace mega {
using namespace Catlass;

// Compile-time dtype specialization using CANN-injected -DDTYPE_* macros.
// Falls back to fully dynamic dispatch when compiled standalone without DTYPE_* macros.
#ifdef DTYPE_QKVZ_WEIGHT
constexpr bool kQkvzCanBeInt8 = std::is_same_v<DTYPE_QKVZ_WEIGHT, int8_t>;
constexpr bool kQkvzCanBeBf16 = std::is_same_v<DTYPE_QKVZ_WEIGHT, bf>;
#else
constexpr bool kQkvzCanBeInt8 = true;
constexpr bool kQkvzCanBeBf16 = true;
#endif
#ifdef DTYPE_BA_WEIGHT
constexpr bool kBaCanBeInt8 = std::is_same_v<DTYPE_BA_WEIGHT, int8_t>;
constexpr bool kBaCanBeBf16 = std::is_same_v<DTYPE_BA_WEIGHT, bf>;
#else
constexpr bool kBaCanBeInt8 = true;
constexpr bool kBaCanBeBf16 = true;
#endif
#ifdef DTYPE_O_WEIGHT
constexpr bool kOCanBeInt8 = std::is_same_v<DTYPE_O_WEIGHT, int8_t>;
constexpr bool kOCanBeBf16 = std::is_same_v<DTYPE_O_WEIGHT, bf>;
#else
constexpr bool kOCanBeInt8 = true;
constexpr bool kOCanBeBf16 = true;
#endif
#ifdef DTYPE_CHECKPOINT_STATE
constexpr bool kCpCanBeFp32 = std::is_same_v<DTYPE_CHECKPOINT_STATE, float>;
constexpr bool kCpCanBeBf16 = std::is_same_v<DTYPE_CHECKPOINT_STATE, bf>;
#else
constexpr bool kCpCanBeFp32 = true;
constexpr bool kCpCanBeBf16 = true;
#endif
constexpr bool kCanUseBaOverlap = kQkvzCanBeBf16 && kBaCanBeInt8;
constexpr bool kInputNeedsQuant = kQkvzCanBeInt8 || kBaCanBeInt8;

// The input weights return to normal caching by 256 rows. O weights
// taper over a later interval to retain streaming for short outputs.
template <bool Out>
__aicore__ inline int streamingColumns(int rows, int columns)
{
    constexpr int Begin = Out ? 256 : 32;
    constexpr int End = Out ? 384 : 256;
    if constexpr (Out) {
        if (rows == 1) return columns / 4;
    }
    if (rows <= Begin) return columns;
    if (rows >= End) return 0;
    return columns * (End - rows) / (End - Begin);
}

// Unified tiled GEMM kernel shared across QKVZ, O, BA, and singleton projections.
// Parameterizing cache-bypass cutoff at runtime eliminates boolean template
// Cartesian products, while keeping a single BlockMmad::operator() call site
// halves codegen work per instantiation with zero noinline call overhead.
template <int TileM, class T, class LB, class O, int TileK = 512, int InnerK = 128, int TileN = 128>
__aicore__ inline void runTiledGemm(uint64_t a, uint64_t b, uint64_t c, int m, int n, int k, int cutoff,
                                    bool normalBeforeCutoff, bool allowDirectShort)
{
    using LA = layout::RowMajor;
    using LC = layout::RowMajor;
    using A = Gemm::GemmType<T, LA>;
    using B = Gemm::GemmType<T, LB>;
    using C = Gemm::GemmType<O, LC>;
    using M = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileM, TileN, TileK>,
                                     GemmShape<TileM, TileN, InnerK>, A, B, C>;
    const auto la = LA::MakeLayout<T>(m, k);
    const auto lb = LB::template MakeLayout<T>(k, n);
    const auto lc = LC::MakeLayout<O>(m, n);
    Arch::Resource<Arch::AtlasA2> resource;
    M multiply(resource);
    auto aMatrix = gm<T>(a), bMatrix = gm<T>(b);
    auto cMatrix = gm<O>(c);
    auto streaming = bMatrix;
    streaming.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const bool directShort = allowDirectShort && m <= TileM && n % TileN == 0;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(
        directShort ? GemmCoord(TileM, TileN, TileK) : GemmCoord(m, n, k), MakeCoord(uint32_t(TileM), uint32_t(TileN)));
    const uint32_t loops = directShort ? uint32_t(n / TileN) : schedule.GetCoreLoops();
    for (uint32_t job = GetBlockIdx(); job < loops; job += GetBlockNum()) {
        MatrixCoord offA{0u, 0u}, offB{0u, 0u}, offC{0u, 0u};
        GemmCoord actual(m, TileN, k);
        int col = 0;
        if (directShort) {
            col = int(job * TileN);
            offB = MatrixCoord{0u, uint32_t(col)};
            offC = MatrixCoord{0u, uint32_t(col)};
        } else {
            const auto coord = schedule.GetBlockCoord(job);
            col = int(coord.n() * TileN);
            offA = MatrixCoord{coord.m() * TileM, coord.k() * TileK};
            offB = MatrixCoord{coord.k() * TileK, uint32_t(col)};
            offC = MatrixCoord{coord.m() * TileM, uint32_t(col)};
            actual = schedule.GetActualBlockShape(coord);
        }
        const bool useNormal = normalBeforeCutoff ? (col < cutoff) : (col >= cutoff);
        auto weight = (useNormal ? bMatrix : streaming)[lb.GetOffset(offB)];
        multiply(aMatrix[la.GetOffset(offA)], la, weight, lb, cMatrix[lc.GetOffset(offC)], lc, actual);
    }
    sync();
}
// The last two row tiles share the remaining rows. For 257 tokens this
// gives 144 and 113 rows without changing the number of weight panels.
template <class T, class LB, class O, int TileK, int InnerK>
__aicore__ inline void balancedProduct(uint64_t a, uint64_t b, uint64_t c, int m, int n, int k, int cutoff)
{
    using L = layout::RowMajor;
    using A = Gemm::GemmType<T, L>;
    using B = Gemm::GemmType<T, LB>;
    using C = Gemm::GemmType<O, L>;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<256, 128, TileK>,
                                         GemmShape<256, 128, InnerK>, A, B, C>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord(m, n, k), MatrixCoord(256u, 128u));
    Arch::Resource<typename Block::ArchTag> resource;
    Block multiply(resource);
    auto la = L::MakeLayout<T>(m, k), lc = L::MakeLayout<O>(m, n);
    auto lb = LB::template MakeLayout<T>(k, n);
    auto weight = gm<T>(b), streaming = weight;
    streaming.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const int leftTile = (m - 1) / 256 - 1;
    const int split = leftTile * 256 + up(m - leftTile * 256, 32) * 16;
    for (uint32_t task = GetBlockIdx(); task < schedule.GetCoreLoops(); task += GetBlockNum()) {
        auto coord = schedule.GetBlockCoord(task);
        int group = coord.m(), col = coord.n() * 128;
        int first = group <= leftTile ? group * 256 : split;
        int end = group < leftTile ? first + 256 : (group == leftTile ? split : m);
        multiply(gm<T>(a)[la.GetOffset(MatrixCoord(uint32_t(first), 0u))], la,
                 (col < cutoff ? streaming : weight)[lb.GetOffset(MatrixCoord(0u, uint32_t(col)))], lb,
                 gm<O>(c)[lc.GetOffset(MatrixCoord(uint32_t(first), uint32_t(col)))], lc,
                 GemmCoord(end - first, med(n - col, 128), k));
    }
    sync();
}
template <class T, class LB, class O>
__aicore__ inline void productQkvz(uint64_t a, uint64_t b, uint64_t c, int m, int n, int k)
{
    const int cutoff = streamingColumns<false>(m, n);
    if (m <= 32) {
        runTiledGemm<32, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, cutoff, false, false);
        return;
    }
    if (m <= 64) {
        runTiledGemm<64, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, cutoff, false, false);
        return;
    }
    if (m <= 128) {
        if constexpr (std::is_same_v<T, bf>) {
            runTiledGemm<128, T, LB, O, 384, 128, 128>(a, b, c, m, n, k, cutoff, false, false);
        } else {
            runTiledGemm<128, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, cutoff, false, false);
        }
        return;
    }
    if (m > 256 && m <= 384) {
        if constexpr (std::is_same_v<T, int8_t>)
            balancedProduct<T, LB, O, 512, 128>(a, b, c, m, n, k, cutoff);
        else
            balancedProduct<T, LB, O, 256, 64>(a, b, c, m, n, k, cutoff);
        return;
    }
    if constexpr (std::is_same_v<T, int8_t>)
        runTiledGemm<256, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, cutoff, false, false);
    else
        runTiledGemm<256, T, LB, O, 256, 64, 128>(a, b, c, m, n, k, cutoff, false, false);
}

// Prefetching full O weights during P4 verify contends with AIV verify/replay traffic
// on HBM and L2 (hurting P4 by 12-16 us for only 5 us gain in P5). Keep lightweight
// warming only for tiny batches (<=2 MiB for BF16 T<=4, <=4 MiB for INT8 T<=8) where
// prefetch finishes well inside AIV's P4 window without L2/HBM contention.
__aicore__ inline int outputPrefetchColumns(const MegaArgs& d, int64_t extraScale = 0)
{
    if (!d.so && d.T > 4) return 0;
    if (d.so && d.T > 8) return 0;
    const int64_t bytesPerCol = int64_t(d.Z) * (d.so ? 1 : 2);
    int64_t budgetBytes = int64_t(d.T) * d.V * (20000 + extraScale);
    const int64_t maxWarmBytes = d.so ? (4 * 1024 * 1024) : (2 * 1024 * 1024);
    if (budgetBytes > maxWarmBytes) budgetBytes = maxWarmBytes;
    int cols = static_cast<int>(budgetBytes / bytesPerCol);
    cols = (cols / 128) * 128;
    if (cols > d.H) cols = d.H;
    return cols;
}

__aicore__ inline void warmOutputWeightCols(const MegaArgs& d, int prefetchedCols)
{
    if (prefetchedCols <= 0) return;
    constexpr int panel = 64 * 1024;
    constexpr int warmSlots = 4;
    // Both BF16 ColumnMajor [Z,H] and INT8 NZ [H/32,Z/16,16,32] store the first
    // prefetchedCols (multiple of 128) output columns contiguously from offset 0.
    const int64_t bytes = int64_t(prefetchedCols) * d.Z * (d.so ? 1 : 2);
    const int64_t firstOffset = int64_t(GetBlockIdx()) * panel;
    int slot = 0;
    for (int64_t offset = firstOffset; offset < bytes; offset += int64_t(GetBlockNum()) * panel) {
        if (slot == 0 && offset != firstOffset) PipeBarrier<PIPE_MTE2>();
        auto staging = LocalTensor<uint8_t>(TPosition::A1, static_cast<uint32_t>(slot * panel), panel);
        const int count = med(int64_t(panel), bytes - offset);
        DataCopy(staging, gm<uint8_t>(d.wo)[offset], count);
        slot = (slot + 1 == warmSlots) ? 0 : (slot + 1);
    }
    sync();
}

// Unified 1:2 CrossCore-pipelined W8A8 GEMM + tile-scoped dequantization.
// AIC writes each [TileM x 128] INT32 block to w.acc and signals its two paired AIVs via
// FFTS+ mode=2 CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>; AIVs immediately dequantize from
// hot L2 into dst (w.qkvz or d.out), hiding dequantization latency and removing a global SyncAll.
template <int TileM>
__aicore__ inline void tiledW8A8Aic(uint64_t a, uint64_t b, uint64_t acc, int m, int n, int k, int warmCols,
                                    bool outMode, Arch::FlagID flagId, Arch::FlagID revFlagId)
{
    using LA = layout::RowMajor;
    using LB = layout::zN;
    using LC = layout::RowMajor;
    using A = Gemm::GemmType<int8_t, LA>;
    using B = Gemm::GemmType<int8_t, LB>;
    using C = Gemm::GemmType<int32_t, LC>;
    using M = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileM, 128, 512>,
                                     GemmShape<TileM, 128, 128>, A, B, C>;
    Arch::CrossCoreFlagWithReverse<> flag{flagId, revFlagId};
    const bool directShort = (m <= TileM && n % 128 == 0);
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(directShort ? GemmCoord(TileM, 128, 512) : GemmCoord(m, n, k),
                                                         MakeCoord(uint32_t(TileM), 128u));
    const uint32_t loops = directShort ? uint32_t(n / 128) : schedule.GetCoreLoops();
    const auto la = LA::MakeLayout<int8_t>(m, k);
    const auto lb = LB::template MakeLayout<int8_t>(k, n);
    const auto lc = LC::MakeLayout<int32_t>(m, n);
    Arch::Resource<Arch::AtlasA2> resource;
    M multiply(resource);
    auto aMatrix = gm<int8_t>(a), bMatrix = gm<int8_t>(b);
    auto cMatrix = gm<int32_t>(acc);
    auto streaming = bMatrix;
    streaming.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const int cutoff = outMode ? warmCols : streamingColumns<false>(m, n);
    for (uint32_t job = GetBlockIdx(); job < loops; job += GetBlockNum()) {
        MatrixCoord offA{0u, 0u};
        MatrixCoord offB{0u, 0u};
        MatrixCoord offC{0u, 0u};
        GemmCoord actual(m, 128, k);
        bool useNormal = false;
        if (directShort) {
            const uint32_t col = job * 128u;
            offB = MatrixCoord{0u, col};
            offC = MatrixCoord{0u, col};
            useNormal = outMode ? (int(col) < cutoff || m > 64) : (int(col) >= cutoff);
        } else {
            const auto coord = schedule.GetBlockCoord(job);
            offA = MatrixCoord{coord.m() * TileM, coord.k() * 512u};
            offB = MatrixCoord{coord.k() * 512u, coord.n() * 128u};
            offC = MatrixCoord{coord.m() * TileM, coord.n() * 128u};
            actual = schedule.GetActualBlockShape(coord);
            useNormal = outMode ? (int(coord.n() * 128u) < cutoff || m >= 256) : (int(coord.n() * 128u) >= cutoff);
        }
        auto weight = (useNormal ? bMatrix : streaming)[lb.GetOffset(offB)];
        multiply(aMatrix[la.GetOffset(offA)], la, weight, lb, cMatrix[lc.GetOffset(offC)], lc, actual);
        Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>(flag);
    }
    sync();
}

template <int TileM>
__aicore__ inline void tiledW8A8Pipelined(uint64_t a, uint64_t b, uint64_t acc, uint64_t step, uint64_t scale,
                                          uint64_t dst, int m, int n, int k, int warmCols, bool outMode,
                                          Arch::FlagID flagId, Arch::FlagID revFlagId)
{
    if constexpr (g_coreType == AIC) {
        tiledW8A8Aic<TileM>(a, b, acc, m, n, k, warmCols, outMode, flagId, revFlagId);
    } else {
        Arch::CrossCoreFlagWithReverse<> flag{flagId, revFlagId};
        const bool directShort = (m <= TileM && n % 128 == 0);
        Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(
            directShort ? GemmCoord(TileM, 128, 512) : GemmCoord(m, n, k), MakeCoord(uint32_t(TileM), 128u));
        const uint32_t loops = directShort ? uint32_t(n / 128) : schedule.GetCoreLoops();
        const uint32_t aicIdx = GetBlockIdx() / GetSubBlockNum();
        const uint32_t aicNum = GetBlockNum();
        const int subIdx = GetSubBlockIdx();
        for (uint32_t job = aicIdx; job < loops; job += aicNum) {
            int rowStart = 0, colStart = 0, actualM = m, actualN = 128;
            if (directShort) {
                colStart = int(job * 128u);
            } else {
                const auto coord = schedule.GetBlockCoord(job);
                const auto actual = schedule.GetActualBlockShape(coord);
                rowStart = int(coord.m() * TileM);
                colStart = int(coord.n() * 128u);
                actualM = int(actual.m());
                actualN = int(actual.n());
            }
            Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE2>(flag);
            dequantizeTile(acc, step, scale, dst, n, rowStart, colStart, actualM, actualN, subIdx);
        }
        sync();
    }
}

__aicore__ inline void balancedW8A8Aic(uint64_t a, uint64_t b, uint64_t acc, int m, int n, int k, bool outMode,
                                       Arch::FlagID flagId, Arch::FlagID revFlagId)
{
    using L = layout::RowMajor;
    using LB = layout::zN;
    using A = Gemm::GemmType<int8_t, L>;
    using B = Gemm::GemmType<int8_t, LB>;
    using C = Gemm::GemmType<int32_t, L>;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<256, 128, 512>,
                                         GemmShape<256, 128, 128>, A, B, C>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord(m, n, k), MatrixCoord(256u, 128u));
    const uint32_t coreLoops = schedule.GetCoreLoops();
    const int leftTile = (m - 1) / 256 - 1;
    const int split = leftTile * 256 + up(m - leftTile * 256, 32) * 16;
    Arch::CrossCoreFlagWithReverse<> flag{flagId, revFlagId};
    Arch::Resource<typename Block::ArchTag> resource;
    Block multiply(resource);
    auto la = L::MakeLayout<int8_t>(m, k), lc = L::MakeLayout<int32_t>(m, n);
    auto lb = LB::template MakeLayout<int8_t>(k, n);
    auto weight = gm<int8_t>(b), streaming = weight;
    const int cutoff = outMode ? 0 : streamingColumns<false>(m, n);
    streaming.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    for (uint32_t task = GetBlockIdx(); task < coreLoops; task += GetBlockNum()) {
        const auto coord = schedule.GetBlockCoord(task);
        const int group = int(coord.m()), col = int(coord.n() * 128u);
        const int first = group <= leftTile ? group * 256 : split;
        const int end = group < leftTile ? first + 256 : (group == leftTile ? split : m);
        multiply(gm<int8_t>(a)[la.GetOffset(MatrixCoord(uint32_t(first), 0u))], la,
                 (col < cutoff ? streaming : weight)[lb.GetOffset(MatrixCoord(0u, uint32_t(col)))], lb,
                 gm<int32_t>(acc)[lc.GetOffset(MatrixCoord(uint32_t(first), uint32_t(col)))], lc,
                 GemmCoord(end - first, med(n - col, 128), k));
        Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>(flag);
    }
    sync();
}

__aicore__ inline void balancedW8A8Pipelined(uint64_t a, uint64_t b, uint64_t acc, uint64_t step, uint64_t scale,
                                             uint64_t dst, int m, int n, int k, bool outMode, Arch::FlagID flagId,
                                             Arch::FlagID revFlagId)
{
    if constexpr (g_coreType == AIC) {
        balancedW8A8Aic(a, b, acc, m, n, k, outMode, flagId, revFlagId);
    } else {
        Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord(m, n, k), MatrixCoord(256u, 128u));
        const uint32_t coreLoops = schedule.GetCoreLoops();
        const int leftTile = (m - 1) / 256 - 1;
        const int split = leftTile * 256 + up(m - leftTile * 256, 32) * 16;
        Arch::CrossCoreFlagWithReverse<> flag{flagId, revFlagId};
        const uint32_t aicIdx = GetBlockIdx() / GetSubBlockNum();
        const uint32_t aicNum = GetBlockNum();
        const int subIdx = GetSubBlockIdx();
        for (uint32_t task = aicIdx; task < coreLoops; task += aicNum) {
            const auto coord = schedule.GetBlockCoord(task);
            const int group = int(coord.m()), col = int(coord.n() * 128u);
            const int first = group <= leftTile ? group * 256 : split;
            const int end = group < leftTile ? first + 256 : (group == leftTile ? split : m);
            Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE2>(flag);
            dequantizeTile(acc, step, scale, dst, n, first, col, end - first, med(n - col, 128), subIdx);
        }
        sync();
    }
}

__aicore__ inline void fusedW8A8MatmulDequant(uint64_t a, uint64_t b, uint64_t acc, uint64_t step, uint64_t scale,
                                              uint64_t dst, int m, int n, int k, int warmCols, bool outMode,
                                              Arch::FlagID flagId, Arch::FlagID revFlagId)
{
    if (m <= 32) {
        tiledW8A8Pipelined<32>(a, b, acc, step, scale, dst, m, n, k, warmCols, outMode, flagId, revFlagId);
        return;
    }
    if (m <= 64) {
        tiledW8A8Pipelined<64>(a, b, acc, step, scale, dst, m, n, k, warmCols, outMode, flagId, revFlagId);
        return;
    }
    if (m <= 128 || (outMode && m > 384 && n == 2048)) {
        tiledW8A8Pipelined<128>(a, b, acc, step, scale, dst, m, n, k, warmCols, outMode, flagId, revFlagId);
        return;
    }
    if (m > 256 && m <= 384) {
        balancedW8A8Pipelined(a, b, acc, step, scale, dst, m, n, k, outMode, flagId, revFlagId);
        return;
    }
    tiledW8A8Pipelined<256>(a, b, acc, step, scale, dst, m, n, k, warmCols, outMode, flagId, revFlagId);
}

template <class T, class LB, class O>
__aicore__ inline void productOutput(uint64_t a, uint64_t b, uint64_t c, int m, int n, int k, int warmCols)
{
    if (m <= 32) {
        runTiledGemm<32, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, warmCols, true, true);
        return;
    }
    if (m <= 64) {
        runTiledGemm<64, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, warmCols, true, true);
        return;
    }
    if (m <= 128 || (m > 384 && n == 2048)) {
        const int c128 = (m > 384 || n % 128 == 0) ? n : warmCols;
        if constexpr (std::is_same_v<T, int8_t>)
            runTiledGemm<128, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, c128, true, true);
        else
            runTiledGemm<128, T, LB, O, 384, 128, 128>(a, b, c, m, n, k, c128, true, true);
        return;
    }
    if (m > 256 && m <= 384) {
        if constexpr (std::is_same_v<T, int8_t>)
            balancedProduct<T, LB, O, 512, 128>(a, b, c, m, n, k, 0);
        else
            balancedProduct<T, LB, O, 256, 64>(a, b, c, m, n, k, 0);
        return;
    }
    if constexpr (std::is_same_v<T, int8_t>)
        runTiledGemm<256, T, LB, O, 512, 128, 128>(a, b, c, m, n, k, n, true, false);
    else
        runTiledGemm<256, T, LB, O, 256, 64, 128>(a, b, c, m, n, k, n, true, false);
}
// BA needs one or two 64-col output tiles per group of 32 tokens. Start at
// the highest cube IDs so QKVZ tail-wave idle cores (both 20 AIC and 24 AIC)
// absorb BA completely in parallel with lower-ID cores' final QKVZ tile.
template <class T, class LB, class O>
__aicore__ inline void earlyBA(uint64_t x, uint64_t weight, uint64_t y, int m, int n, int k)
{
    using LA = layout::RowMajor;
    using A = Gemm::GemmType<T, LA>;
    using B = Gemm::GemmType<T, LB>;
    using C = Gemm::GemmType<O, LA>;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<32, 64, 512>,
                                         GemmShape<32, 64, 128>, A, B, C>;
    const int colStep = (std::is_same_v<T, bf> && m <= 64 && n <= 64 && n % 16 == 0)
                            ? 16
                            : ((std::is_same_v<T, bf> && m <= 64 && n % 32 == 0) ? 32 : 64);
    const int nTiles = up(n, colStep);
    const int mTiles = up(m, 32);
    const int totalTasks = mTiles * nTiles;
    const int revId = int(GetBlockNum()) - 1 - int(GetBlockIdx());
    if (revId >= totalTasks) return;
    Arch::Resource<typename Block::ArchTag> res;
    Block multiply(res);
    auto la = LA::MakeLayout<T>(m, k), lc = LA::MakeLayout<O>(m, n);
    auto lb = LB::template MakeLayout<T>(k, n);
    auto wMat = gm<T>(weight);
    if constexpr (std::is_same_v<T, bf>) {
        if (m <= 64) wMat.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    for (int task = revId; task < totalTasks; task += int(GetBlockNum())) {
        const int first = (task / nTiles) * 32;
        const int col = (task % nTiles) * colStep;
        multiply(gm<T>(x)[int64_t(first) * k], la, wMat[lb.GetOffset(MatrixCoord(0u, uint32_t(col)))], lb,
                 gm<O>(y)[int64_t(first) * n + col], lc, GemmCoord(med(32, m - first), med(colStep, n - col), k));
    }
    sync();
}
__aicore__ inline void rendezvous()
{
    sync();
    SyncAll<false>();
}

__aicore__ inline void stamp(const MegaArgs& d, int slot)
{
    if constexpr (g_coreType == AIV) {
        if (d.trace && GetBlockIdx() == 0) gm<int64_t>(d.trace).SetValue(slot, GetSystemCycle());
    }
}
__aicore__ inline void projectOutputStage(const MegaArgs& d, const Workspace& w, int warmCols, int id, int workers)
{
    if constexpr (kOCanBeInt8) {
        if (d.so) {
            fusedW8A8MatmulDequant(w.codes, d.wo, w.acc, w.step, d.so, d.out, d.T, d.H, d.Z, warmCols, true, 2, 3);
            if (d.trace) rendezvous();
            return;
        }
    }
    if constexpr (kOCanBeBf16) {
        if constexpr (g_coreType == AIC) {
            productOutput<bf, layout::ColumnMajor, bf>(w.gated, d.wo, d.out, d.T, d.H, d.Z, warmCols);
        }
        if (d.trace) rendezvous();
    }
}

// Must remain inlined (never noinline): opc links _mix_aic and _mix_aiv into one ELF,
// so any noinline function called by both core types would collide via WEAK linkage.
template <bool WideHeads = false, class Args>
__aicore__ inline void execute(const Args& d)
{
    Workspace w(d);
    int id = GetBlockIdx(), workers = GetBlockNum() * GetSubBlockNum();
    const int baWidth = 2 * d.V;
    const int baStride = d.sba ? up(baWidth, 32) * 32 : baWidth;
    const bool overlapBf16Ba = d.sqkvz && !d.sba;
    const bool batchedConv = d.S >= 2 && d.S <= 5 && d.T >= 4;
    const bool deferBf16BaToConv = overlapBf16Ba && batchedConv && (d.N >= 2);
    const bool mergeQuantSync = (d.so != 0) && (!d.trace);
    const int64_t extraWarm = (mergeQuantSync && d.T <= 16) ? 6000 : 0;
    const int warmCols = (d.S <= 16 || d.T <= 16) ? outputPrefetchColumns(d, extraWarm) : 0;

    stamp(d, 0);
    if constexpr (kInputNeedsQuant) {
        if (d.sqkvz || d.sba) {
            if constexpr (g_coreType == AIV) {
                quantize(d.x, w.codes, w.step, d.T, d.H, id, workers);
            } else if constexpr (kQkvzCanBeInt8 && kBaCanBeBf16) {
                if (overlapBf16Ba && !deferBf16BaToConv) {
                    earlyBA<bf, layout::ColumnMajor, bf>(d.x, d.wb, w.ba, d.T, baWidth, d.H);
                }
            }
            rendezvous();
        }
    }
    stamp(d, 1);
    if constexpr (g_coreType == AIV) {
        if (d.S > 64 && d.T > 64 && (d.N != 1 || d.V != 8)) {
            int longest = 0;
            for (int row = id; row < d.N; row += workers) {
                int size = index(d.starts, row + 1, d.offset64) - index(d.starts, row, d.offset64);
                if (size > longest) longest = size;
            }
            auto word = local<int32_t>(0, 8);
            word.SetValue(0, longest);
            sync();
            store(gm<int32_t>(w.lengths)[id * 8], word, 1);
            sync();
        }
    }
    if constexpr (kQkvzCanBeInt8) {
        if (d.sqkvz) {
            // Pipelined 1:2 CrossCore W8A8 QKVZ GEMM + immediate L2-hot dequantization.
            // Overlap INT8 BA right after AIC finishes QKVZ tiles while AIV drains the last tile;
            // defer BF16 BA (overlapBf16Ba) to P2 so it runs concurrently with AIV's Conv stage
            // without blocking P0's quantize(x) or introducing cross-stage memory races.
            fusedW8A8MatmulDequant(w.codes, d.wqkvz, w.acc, w.step, d.sqkvz, w.qkvz, d.T, d.C + d.Z, d.H, 0, false, 0,
                                   1);
            if constexpr (g_coreType == AIC) {
                if constexpr (kBaCanBeInt8) {
                    if (d.sba) earlyBA<int8_t, layout::zN, int32_t>(w.codes, d.wb, w.baAcc, d.T, baStride, d.H);
                }
            }
            rendezvous();
            stamp(d, 2);
        }
    }
    if constexpr (kQkvzCanBeBf16) {
        if (!d.sqkvz) {
            if constexpr (g_coreType == AIC) {
                if (!overlapBf16Ba) {
                    if constexpr (kBaCanBeInt8) {
                        if (d.sba) earlyBA<int8_t, layout::zN, int32_t>(w.codes, d.wb, w.baAcc, d.T, baStride, d.H);
                    }
                    if constexpr (kBaCanBeBf16) {
                        if (!d.sba) earlyBA<bf, layout::ColumnMajor, bf>(d.x, d.wb, w.ba, d.T, baWidth, d.H);
                    }
                }
                if (d.T <= 16) {
                    runTiledGemm<16, bf, layout::ColumnMajor, bf, 512, 128, 128>(
                        d.x, d.wqkvz, w.qkvz, d.T, d.C + d.Z, d.H, streamingColumns<false>(d.T, d.C + d.Z), false,
                        false);
                } else {
                    productQkvz<bf, layout::ColumnMajor, bf>(d.x, d.wqkvz, w.qkvz, d.T, d.C + d.Z, d.H);
                }
            }
            rendezvous();
            stamp(d, 2);
        }
    }
    stamp(d, 3);
    if constexpr (g_coreType == AIV) {
        if constexpr (kBaCanBeInt8) {
            if (d.sba) dequantize(w.baAcc, w.step, d.sba, w.ba, d.T, baWidth, id, workers, baStride);
        }
        const uint64_t packed = w.acc + sizeof(float) * int64_t(d.T) * 2 * d.Z;
        if (batchedConv) {
            if constexpr (kCpCanBeFp32) {
                if (d.cp32) convBatchedShort<true>(d, w.qkvz, w.filtered, packed, id, workers);
            }
            if constexpr (kCpCanBeBf16) {
                if (!d.cp32) convBatchedShort(d, w.qkvz, w.filtered, packed, id, workers);
            }
        } else {
            conv(d, w.qkvz, w.filtered, packed, w.firstBF, id, workers);
        }
    } else if constexpr (kQkvzCanBeInt8 && kBaCanBeBf16) {
        if (deferBf16BaToConv) {
            earlyBA<bf, layout::ColumnMajor, bf>(d.x, d.wb, w.ba, d.T, baWidth, d.H);
        }
    }
    rendezvous();
    stamp(d, 4);
    if (d.S <= 16 || d.T <= 16) {
        if constexpr (g_coreType == AIC) {
            const uint64_t packed = w.acc + sizeof(float) * int64_t(d.T) * 2 * d.Z;
            if constexpr (kCpCanBeFp32) {
                if (d.cp32) {
                    SetHF32Mode(false);
                    if (batchedConv)
                        checkpointProducts<float, 48, 16>(d, packed, w.acc);
                    else
                        checkpointProducts<float, 0, 32>(d, packed, w.acc);
                }
            }
            if constexpr (kCpCanBeBf16) {
                if (!d.cp32) {
                    if (batchedConv)
                        checkpointProducts<bf, 96, 16>(d, packed, w.acc);
                    else
                        checkpointProducts<bf, 0, 32>(d, packed, w.acc);
                }
            }
        }
        if constexpr (g_coreType == AIV)
            prepareShort<WideHeads ? 48 : 32>(d, w.filtered, w.ba, w.qkvz, w.codes, id, workers);
        rendezvous();
        stamp(d, 5);
        if constexpr (g_coreType == AIV) {
            const int hk = (d.C - d.Z) / 256;
            if (batchedConv && d.T >= 8 && int64_t(d.N) * hk >= 16) {
                groupedBaVerify<WideHeads>(d, w.filtered, w.codes, w.acc, w.qkvz, w.gated, id, workers);
            } else {
                shortVerify<true, WideHeads>(d, w.filtered, w.codes, w.acc, w.qkvz, w.gated, id, workers, batchedConv);
            }
        } else {
            warmOutputWeightCols(d, warmCols);
        }
    } else {
        const int limit = med(d.S, d.T);
        int longest = limit, pitch = limit <= 32 ? 32 : 64;
        if (limit > 64) {
            // KERNEL_TYPE_MIX_AIC_1_2 always launches 2 AIV sub-blocks per AIC block;
            // use a constant ratio so AIC and AIV read the exact same worker count.
            constexpr int kMixAivRatio = 2;
            const int aivTotal = int(GetBlockNum()) * kMixAivRatio;
            longest = 0;
            for (int i = 0; i < aivTotal; i++) {
                int m = gm<int32_t>(w.lengths).GetValue(i * 8);
                if (m > longest) longest = m;
            }
        }
        const int count = up(longest, 64);
        const uint64_t packed = w.acc + sizeof(float) * int64_t(d.T) * 2 * d.Z;
        for (int chunk = 0; chunk < count; chunk++) {
            if constexpr (g_coreType == AIC) {
                if (d.cp32 || chunk) {
                    SetHF32Mode(false);
                    checkpointProducts<float>(d, packed, w.acc, chunk, w.working);
                    gramProducts<float>(d, packed, w.gram, pitch, chunk);
                } else if constexpr (kCpCanBeBf16) {
                    uint64_t narrow = w.firstBF ? w.firstBF : packed;
                    checkpointProducts<bf>(d, narrow, w.acc);
                    gramProducts<bf>(d, narrow, w.gram, pitch);
                }
            }
            if constexpr (g_coreType == AIV) {
                if (!chunk) prepareShort<WideHeads ? 48 : 32>(d, w.filtered, w.ba, w.qkvz, w.codes, id, workers);
            }
            rendezvous();
            if constexpr (g_coreType == AIV)
                triangularRows<WideHeads>(d, w.filtered, w.codes, w.acc, w.gram, w.coeff, pitch, id, workers, chunk,
                                          w.keys);
            rendezvous();
            if constexpr (g_coreType == AIC) applyTriangular(d, w.coeff, w.acc, w.corrections, pitch, chunk);
            if (chunk + 1 < count) {
                rendezvous();
                if constexpr (g_coreType == AIC) carryProduct(d, w.corrections, w.keys, w.delta, chunk);
                rendezvous();
                if constexpr (g_coreType == AIV) advanceCarry(d, w.keys, w.delta, w.working, chunk, id, workers);
                rendezvous();
            }
        }
        rendezvous();
        stamp(d, 5);
        if constexpr (g_coreType == AIV)
            finishVerify<WideHeads>(d, w.filtered, w.codes, w.qkvz, w.corrections, w.acc, w.gated, id, workers);
    }
    if constexpr (kOCanBeInt8) {
        if (mergeQuantSync) {
            if constexpr (g_coreType == AIV) {
                // All AIVs finish reading w.codes (prepared) and writing w.gated before
                // quantize(w.gated -> w.codes). Pure AIV hardware barrier eliminates a global SyncAll
                // and lets AIC warm O weights continuously across verify + quantize.
                sync();
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                quantize<WideHeads ? 6144 : 5120>(w.gated, w.codes, w.step, d.T, d.Z, id, workers);
            }
            rendezvous();
        } else {
            rendezvous();
            stamp(d, 6);
            if (d.so) {
                if constexpr (g_coreType == AIV)
                    quantize<WideHeads ? 6144 : 5120>(w.gated, w.codes, w.step, d.T, d.Z, id, workers);
                rendezvous();
            }
        }
    } else {
        rendezvous();
        stamp(d, 6);
    }
    stamp(d, 7);
    projectOutputStage(d, w, warmCols, id, workers);
    stamp(d, 8);
}

// Must remain inlined (never noinline) to avoid AIC/AIV WEAK symbol collision during opc link.
template <bool WideHeads = false, class Args>
__aicore__ inline void executeBaOverlap(const Args& d)
{
    Workspace w(d);
    const bool batchedConv = d.S >= 2 && d.S <= 5 && d.T >= 4;
    const bool mergeQuantSync = (d.so != 0) && (!d.trace);
    const int64_t extraWarm = (mergeQuantSync && d.T <= 16) ? 6000 : 0;
    const int warmCols = outputPrefetchColumns(d, extraWarm);
    int id = GetBlockIdx(), workers = GetBlockNum() * GetSubBlockNum();
    // QKVZ uses BF16 and BA uses dynamic W8A8. Both producers read X without mutation.
    stamp(d, 0);
    const int width = 2 * d.V, stride = up(width, 32) * 32;
    if constexpr (g_coreType == AIC) {
        const int columns = d.C + d.Z;
        if (d.T <= 16) {
            runTiledGemm<16, bf, layout::ColumnMajor, bf, 768, 128, 128>(d.x, d.wqkvz, w.qkvz, d.T, columns, d.H,
                                                                         columns, false, true);
        } else {
            productQkvz<bf, layout::ColumnMajor, bf>(d.x, d.wqkvz, w.qkvz, d.T, columns, d.H);
        }
    } else
        quantize(d.x, w.codes, w.step, d.T, d.H, id, workers);
    rendezvous();
    stamp(d, 1);
    stamp(d, 2);
    if constexpr (g_coreType == AIC) {
        if (d.V == 48)
            runTiledGemm<32, int8_t, layout::zN, int32_t, 512, 128, 64>(w.codes, d.wb, w.baAcc, d.T, stride, d.H,
                                                                        stride, true, false);
        else
            earlyBA<int8_t, layout::zN, int32_t>(w.codes, d.wb, w.baAcc, d.T, stride, d.H);
    } else {
        const uint64_t packed = w.acc + sizeof(float) * int64_t(d.T) * 2 * d.Z;
        if (batchedConv) {
            if constexpr (kCpCanBeFp32) {
                if (d.cp32) convBatchedShort<true>(d, w.qkvz, w.filtered, packed, id, workers);
            }
            if constexpr (kCpCanBeBf16) {
                if (!d.cp32) convBatchedShort(d, w.qkvz, w.filtered, packed, id, workers);
            }
        } else {
            conv(d, w.qkvz, w.filtered, packed, w.firstBF, id, workers);
        }
    }
    rendezvous();
    stamp(d, 3);
    stamp(d, 4);
    if constexpr (g_coreType == AIC) {
        const uint64_t packed = w.acc + sizeof(float) * int64_t(d.T) * 2 * d.Z;
        if constexpr (kCpCanBeFp32) {
            if (d.cp32) {
                SetHF32Mode(false);
                if (batchedConv)
                    checkpointProducts<float, 48, 16>(d, packed, w.acc);
                else
                    checkpointProducts<float, 0, 32>(d, packed, w.acc);
            }
        }
        if constexpr (kCpCanBeBf16) {
            if (!d.cp32) {
                if (batchedConv)
                    checkpointProducts<bf, 96, 16>(d, packed, w.acc);
                else
                    checkpointProducts<bf, 0, 32>(d, packed, w.acc);
            }
        }
    } else {
        dequantize(w.baAcc, w.step, d.sba, w.ba, d.T, width, id, workers, stride);
        prepareShort<WideHeads ? 48 : 32>(d, w.filtered, w.ba, w.qkvz, w.codes, id, workers);
    }
    rendezvous();
    stamp(d, 5);
    if constexpr (g_coreType == AIV) {
        const int hk = (d.C - d.Z) / 256;
        if (batchedConv && d.T >= 8 && int64_t(d.N) * hk >= 16) {
            groupedBaVerify<WideHeads>(d, w.filtered, w.codes, w.acc, w.qkvz, w.gated, id, workers);
        } else {
            shortVerify<true, WideHeads>(d, w.filtered, w.codes, w.acc, w.qkvz, w.gated, id, workers, batchedConv);
        }
    } else {
        warmOutputWeightCols(d, warmCols);
    }
    if constexpr (kOCanBeInt8) {
        if (mergeQuantSync) {
            if constexpr (g_coreType == AIV) {
                sync();
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                quantize<WideHeads ? 6144 : 5120>(w.gated, w.codes, w.step, d.T, d.Z, id, workers);
            }
            rendezvous();
        } else {
            rendezvous();
            stamp(d, 6);
            if (d.so) {
                if constexpr (g_coreType == AIV)
                    quantize<WideHeads ? 6144 : 5120>(w.gated, w.codes, w.step, d.T, d.Z, id, workers);
                rendezvous();
            }
        }
    } else {
        rendezvous();
        stamp(d, 6);
    }
    stamp(d, 7);
    projectOutputStage(d, w, warmCols, id, workers);
    stamp(d, 8);
}

template <class Args>
__aicore__ inline void executeOne(const Args& d)
{
    Workspace w(d);
    int id = GetBlockIdx(), workers = GetBlockNum() * GetSubBlockNum();
    int64_t page = 0;
    if constexpr (g_coreType == AIV) page = singlePage(d);
    stamp(d, 0);
    if constexpr (kInputNeedsQuant) {
        if (d.sqkvz || d.sba) {
            if constexpr (g_coreType == AIV) quantize(d.x, w.codes, w.step, 1, d.H, id, workers);
            rendezvous();
        }
    }
    stamp(d, 1);
    const int baWidth = 2 * d.V, baStride = up(baWidth, 32) * 32;
    if constexpr (g_coreType == AIC) {
        if constexpr (kBaCanBeInt8) {
            if (d.sba) earlyBA<int8_t, layout::zN, int32_t>(w.codes, d.wb, w.baAcc, 1, baStride, d.H);
        }
    } else
        singlePrefetch(d, id, page);
    if constexpr (g_coreType == AIC) {
        if constexpr (kQkvzCanBeInt8) {
            if (d.sqkvz)
                runTiledGemm<32, int8_t, layout::zN, int32_t, 512, 128, 128>(w.codes, d.wqkvz, w.acc, 1, d.C + d.Z, d.H,
                                                                             d.C + d.Z, false, false);
        }
        if constexpr (kQkvzCanBeBf16) {
            if (!d.sqkvz)
                runTiledGemm<32, bf, layout::ColumnMajor, bf, 512, 128, 128>(d.x, d.wqkvz, w.qkvz, 1, d.C + d.Z, d.H,
                                                                             d.C + d.Z, true, false);
        }
    }
    rendezvous();
    stamp(d, 2);
    stamp(d, 3);
    stamp(d, 4);
    if constexpr (g_coreType == AIV)
        singleVerify<true>(d, w.qkvz, w.ba, w.gated, id, workers, page, w.acc, w.baAcc, w.step);
    rendezvous();
    stamp(d, 5);
    stamp(d, 6);
    if constexpr (kOCanBeInt8) {
        if (d.so) {
            if constexpr (g_coreType == AIV) quantize(w.gated, w.codes, w.step, 1, d.Z, id, workers);
            rendezvous();
        }
    }
    stamp(d, 7);
    if constexpr (g_coreType == AIV) singleHistory(d, w.qkvz, id, workers, page);
    if constexpr (g_coreType == AIC) {
        if constexpr (kOCanBeInt8) {
            if (d.so) {
                const int oCutoff = d.sqkvz ? (d.H / 4) : d.H;
                runTiledGemm<32, int8_t, layout::zN, int32_t, 512, 128, 128>(w.codes, d.wo, w.acc, 1, d.H, d.Z, oCutoff,
                                                                             !d.sqkvz, false);
            }
        }
        if constexpr (kOCanBeBf16) {
            if (!d.so) {
                runTiledGemm<32, bf, layout::ColumnMajor, bf, 512, 128, 128>(w.gated, d.wo, d.out, 1, d.H, d.Z, d.H,
                                                                             true, false);
            }
        }
    }
    if (d.so || d.trace) rendezvous();
    if constexpr (kOCanBeInt8) {
        if (d.so) {
            if constexpr (g_coreType == AIV) dequantize(w.acc, w.step, d.so, d.out, 1, d.H, id, workers);
            if (d.trace) rendezvous();
        }
    }
    stamp(d, 8);
}
}  // namespace mega

extern "C" __global__ __aicore__ void mega_gdn_decode(
    GM_ADDR x, GM_ADDR qkvz_weight, GM_ADDR ba_weight, GM_ADDR o_weight, GM_ADDR conv_weight, GM_ADDR a_log,
    GM_ADDR dt_bias, GM_ADDR gated_norm_weight, GM_ADDR conv_cache, GM_ADDR checkpoint_state, GM_ADDR replay_cache,
    GM_ADDR query_start_loc, GM_ADDR state_indices, GM_ADDR qkvz_scale, GM_ADDR ba_scale, GM_ADDR o_scale,
    GM_ADDR o_local, GM_ADDR conv_cache_out, GM_ADDR replay_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MegaGdnTilingData);
    const auto* data = reinterpret_cast<__gm__ const MegaGdnTilingData*>(tiling);
    const auto& sizes = data->args;
    MegaArgs d{};
    d.T = sizes.T;
    if (d.T == 0) return;
    d.H = sizes.H;
    d.C = sizes.C;
    d.Z = sizes.Z;
    d.V = sizes.V;
    d.DK = sizes.DK;
    d.DV = sizes.DV;
    d.W = sizes.W;
    d.S = sizes.S;
    d.L = sizes.L;
    d.N = sizes.N;
    d.M = sizes.M;
    d.cp32 = sizes.cp32;
    d.offset64 = sizes.offset64;
    d.page64 = sizes.page64;
    d.eps = sizes.eps;
    d.historyStride = sizes.historyStride;
    d.checkpointStride = sizes.checkpointStride;
    d.replayStride = sizes.replayStride;
    AscendC::SetSysWorkspace(workspace);
    AscendC::SetSyncBaseAddr(data->hardwareSyncAddr);
    d.x = reinterpret_cast<uint64_t>(x);
    d.wqkvz = reinterpret_cast<uint64_t>(qkvz_weight);
    d.wb = reinterpret_cast<uint64_t>(ba_weight);
    d.wo = reinterpret_cast<uint64_t>(o_weight);
    d.conv = reinterpret_cast<uint64_t>(conv_weight);
    d.logs = reinterpret_cast<uint64_t>(a_log);
    d.bias = reinterpret_cast<uint64_t>(dt_bias);
    d.gamma = reinterpret_cast<uint64_t>(gated_norm_weight);
    // The native binding checks that each state output aliases its input.
    d.history = reinterpret_cast<uint64_t>(conv_cache_out);
    d.cp = reinterpret_cast<uint64_t>(checkpoint_state);
    d.replay = reinterpret_cast<uint64_t>(replay_cache_out);
    d.starts = reinterpret_cast<uint64_t>(query_start_loc);
    d.ids = reinterpret_cast<uint64_t>(state_indices);
    d.sqkvz = (data->quantizedWeights & 1U) ? reinterpret_cast<uint64_t>(qkvz_scale) : 0;
    d.sba = (data->quantizedWeights & 2U) ? reinterpret_cast<uint64_t>(ba_scale) : 0;
    d.so = (data->quantizedWeights & 4U) ? reinterpret_cast<uint64_t>(o_scale) : 0;
    d.out = reinterpret_cast<uint64_t>(o_local);
    d.workspace = reinterpret_cast<uint64_t>(AscendC::GetUserWorkspace(workspace));
    // Consolidated 3-key layout supporting all 6 geometries (including V=48) and both
    // contiguous and strided paged caches uniformly:
    //   0: execute<true>          (general path for all geometries, T>=2 or V=48)
    //   1: executeOne             (non-wide T==1 singleton)
    //   2: executeBaOverlap<true> (BF16 QKVZ + INT8 BA short-window S=2..5 overlap)
    if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        if constexpr (g_coreType == AscendC::AIV) {
            AscendC::TPipe vectorPipe;
            mega::executeOne(d);
        } else {
            mega::executeOne(d);
        }
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        if constexpr (mega::kCanUseBaOverlap) {
            if constexpr (g_coreType == AscendC::AIV) {
                AscendC::TPipe vectorPipe;
                mega::executeBaOverlap<true>(d);
            } else {
                mega::executeBaOverlap<true>(d);
            }
        }
    } else if (TILING_KEY_IS(0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        if constexpr (g_coreType == AscendC::AIV) {
            AscendC::TPipe vectorPipe;
            mega::execute<true>(d);
        } else {
            mega::execute<true>(d);
        }
    }
}
