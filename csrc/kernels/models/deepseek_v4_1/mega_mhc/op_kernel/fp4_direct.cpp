// Separate AOT image. The legacy seven-output entry and its tiling keys stay unchanged.
#define DG_MHC_DIRECT 1
#define DG_MHC_FP4 1
// Only consume the second slot when fi_mhc_launch always supplies it. The
// dynamic two- and seven-lane images cover at most 96 and 224 tokens respectively.
#if FI_MHC_CORES == 28 && FI_MHC_H == 5120 && \
    ((defined(FI_MHC_T) && FI_MHC_T <= 384) || FI_MHC_LANES != 4 || defined(FI_MHC_NO_FP8))
#define DG_MHC_REPLICATED_ARGS 1
#endif
// These three FP8+FP4 plans have only full M blocks and fit in one chunk.
#if FI_MHC_CORES == 28 && FI_MHC_H == 5120 && defined(FI_MHC_T) && !defined(FI_MHC_NO_FP8) && \
    (FI_MHC_T == 64 || FI_MHC_T == 224 || FI_MHC_T == 512)
#define DG_MHC_FP4_BLOCK 1
#endif
#if FI_MHC_CORES == 32 && (defined(FI_MHC_T) || FI_MHC_H == 5120 || (FI_MHC_LANES != 2 && FI_MHC_H == 4608))
#define DG_MHC_FUSED_FP4 1
#if (FI_MHC_H == 5120 && ((defined(FI_MHC_T) && FI_MHC_T <= 384) || FI_MHC_LANES == 2)) || \
    (FI_MHC_H == 4608 && FI_MHC_LANES == 8) || (FI_MHC_H == 7168 && defined(FI_MHC_T))
#define DG_MHC_REPLICATED_ARGS 1
#endif
// Only full single-chunk plans may preload the first block before draining.
#if defined(FI_MHC_T) && \
    ((FI_MHC_LANES == 2 && FI_MHC_T > 1) || (FI_MHC_LANES == 8 && FI_MHC_T < 2048) || FI_MHC_T == 512)
#define DG_MHC_FP4_FULL_WAVE 1
#endif
// Keep exact lengths separate from the shared T256 and T2048 plans.
#if defined(FI_MHC_T) && \
    (FI_MHC_H == 7168 || (FI_MHC_H == 5120 && (FI_MHC_T <= 32 || FI_MHC_T == 96 || FI_MHC_T == 192)))
#define DG_MHC_FIXED_TOKENS FI_MHC_T
#endif
#if defined(FI_MHC_T) && (FI_MHC_H == 7168 || (FI_MHC_H == 4608 && FI_MHC_T >= 1536))
#define DG_MHC_FP4_STREAM 1
#endif
#endif
#ifdef FI_MHC_OPT36
#define DG_MHC_FUSED_FP4 1
#ifdef FI_MHC_T
#define DG_MHC_FIXED_TOKENS FI_MHC_T
#if FI_MHC_T <= 384
#define DG_MHC_REPLICATED_ARGS 1
#endif
#endif
#endif
#include <deep_gemm/mega_mhc.hpp>

namespace geo = deep_gemm::layout::mega_mhc;

extern "C" __global__ __mix__(1, 2) void FI_MHC_ENTRY(geo::KernelArgs args)
{
    constexpr geo::CoreGeometry geometry{FI_MHC_CORES, FI_MHC_LANES};
    static_assert(geometry.supported());
#ifdef FI_MHC_NO_FP8
    static_assert(FI_MHC_CORES == 28 && FI_MHC_H == 5120);
    constexpr bool quantize_fp8 = false;
#else
    constexpr bool quantize_fp8 = true;
#endif
#ifdef FI_MHC_OPT36
    static_assert(FI_MHC_CORES == 36 && FI_MHC_LANES == 9 && geometry.num_k_splits() == 4);
    static_assert(FI_MHC_H == 5120 || FI_MHC_H == 4608);
    static_assert(geometry.tokens_per_chunk() == 2304);
#ifdef FI_MHC_T
    constexpr uint32_t tokens = FI_MHC_T;
    constexpr uint32_t block = tokens <= 96 ? 16 : 32;
    constexpr uint32_t epilogue = block / 2;
    constexpr uint32_t wave = block * FI_MHC_LANES;
    constexpr uint32_t stages = (tokens + wave - 1) / wave;
    constexpr uint32_t tiles = (tokens + epilogue - 1) / epilogue;
    // H5120 uses five tiles while the Mix task fits alongside them on 72 AIVs.
    // H4608 uses three H1536 tiles instead of nine H512 tiles.
    constexpr uint32_t norm = FI_MHC_H == 4608 ? 1536 : (tiles * 6 <= geometry.num_aivs() ? 1024 : 1280);
    constexpr bool tail_mix = tiles * (1 + FI_MHC_H / norm) <= geometry.num_aivs();
    static_assert(tokens == 1 || tokens % block == 0);
    static_assert(tokens <= 1152 && stages <= 4);
    static_assert(tokens * FI_MHC_H <= 3072 * 5120);
    deep_gemm::mega_mhc::mega_mhc_kernel<FI_MHC_CORES, FI_MHC_LANES, geo::kNumRoutes * FI_MHC_H, norm, stages, true,
                                         true, true, epilogue, tail_mix, block, false, tokens % block == 0, 64,
                                         tokens * FI_MHC_H <= 1024 * 5120 ? 0 : 4, tokens <= 384 ? 0 : 4, false, false,
                                         true, FI_MHC_ROW>(args);
#else
    // Arbitrary tails and multiple chunks retain the general M32 schedule.
    constexpr uint32_t norm = FI_MHC_H == 4608 ? 1536 : 1280;
    constexpr uint32_t stages = geometry.tokens_per_chunk() / (32 * FI_MHC_LANES);
    deep_gemm::mega_mhc::mega_mhc_kernel<FI_MHC_CORES, FI_MHC_LANES, geo::kNumRoutes * FI_MHC_H, norm, stages, true,
                                         true, true, 16, false, 32, false, false, 2, 4, 4, false, true, true,
                                         FI_MHC_ROW>(args);
#endif
#elif defined(FI_MHC_T) && FI_MHC_CORES == 32
    constexpr uint32_t tokens = FI_MHC_T;
    constexpr uint32_t epilogue = FI_MHC_LANES == 2 ? 8 : 16;
    // Three M16 waves at T=192 balance the four lanes better than two M32 waves.
    constexpr uint32_t block = FI_MHC_LANES == 2 || tokens == 192 ? 16 : 32;
    constexpr uint32_t wave = block * FI_MHC_LANES;
    constexpr bool stream = tokens > geometry.tokens_per_chunk();
    constexpr uint32_t resident = stream ? geometry.tokens_per_chunk() : tokens;
    constexpr uint32_t stages = (resident + wave - 1) / wave;
    // H4608 uses three H1536 tiles instead of nine H512 tiles per task.
    constexpr uint32_t norm = FI_MHC_H == 4608                                 ? 1536
                              : tokens == 16                                   ? 512
                              : FI_MHC_H == 7168                               ? 1792
                              : tokens <= 64 || tokens == 128 || tokens == 384 ? 1024
                                                                               : 1280;
    constexpr uint32_t tasks = (tokens + epilogue - 1) / epilogue;
    constexpr bool tail_mix = tasks * (1 + FI_MHC_H / norm) <= geometry.num_aivs();
    static_assert(!stream || (FI_MHC_H == 5120 && stages == 8 && tokens == 2048));
    static_assert(tokens == 1 || tokens % block == 0);
    deep_gemm::mega_mhc::mega_mhc_kernel<FI_MHC_CORES, FI_MHC_LANES, geo::kNumRoutes * FI_MHC_H, norm, stages, true,
                                         true, true, epilogue, tail_mix, block, false, tokens % block == 0,
                                         stream ? 2 : 64, tokens * FI_MHC_H <= 1024 * 5120 ? 0 : 4,
                                         tokens <= 384 ? 0 : 4, false, false, true, FI_MHC_ROW>(args);
#elif defined(FI_MHC_T)
    constexpr uint32_t tokens = FI_MHC_T;
    // Hot H5120 plans fit one chunk. With five H1024 tiles per task, use the
    // narrower norm only when Mix also fits in that wave. Other plans use four tiles.
    static_assert(FI_MHC_CORES == 28 && FI_MHC_H == 5120 && tokens <= 512);
    static_assert(FI_MHC_LANES == (tokens <= 96 ? 2 : (tokens > 128 && tokens <= 224 ? 7 : 4)));
    constexpr uint32_t block = FI_MHC_LANES == 2 ? 16 : 32;
    constexpr uint32_t epilogue = block / 2;
    constexpr uint32_t tasks = (tokens + epilogue - 1) / epilogue;
    constexpr uint32_t norm = tasks * 6 <= geometry.num_aivs() ? 1024 : 1280;
    constexpr bool tail_mix = tasks * (1 + FI_MHC_H / norm) <= geometry.num_aivs();
    static_assert(tokens <= geometry.tokens_per_chunk());
    constexpr uint32_t wave = block * FI_MHC_LANES;
    constexpr uint32_t stages = (tokens + wave - 1) / wave;
    deep_gemm::mega_mhc::mega_mhc_kernel<FI_MHC_CORES, FI_MHC_LANES, geo::kNumRoutes * FI_MHC_H, norm, stages, true,
                                         true, quantize_fp8, epilogue, tail_mix, block, false, tokens % block == 0, 64,
                                         0, tokens <= 384 ? 0 : 4, false, false, true, FI_MHC_ROW>(args);
#else
    // Share an image across token counts with the same K partition. Reserve enough
    // coefficient stages for a full chunk. The kernel uses the actual count at run time.
    constexpr uint32_t block = FI_MHC_LANES == 2 ? 16 : 32;
    constexpr uint32_t epilogue = FI_MHC_LANES == 2 ? 8 : 16;
    constexpr uint32_t stages = FI_MHC_LANES == 2 ? 3 : geometry.tokens_per_chunk() / (block * FI_MHC_LANES);
    constexpr uint32_t norm = FI_MHC_CORES == 32 && FI_MHC_LANES != 2 && FI_MHC_H == 4608
                                  ? 1536
                                  : (FI_MHC_H % 1024 == 0 ? FI_MHC_H / 4 : 512);
    deep_gemm::mega_mhc::mega_mhc_kernel<FI_MHC_CORES, FI_MHC_LANES, geo::kNumRoutes * FI_MHC_H, norm, stages, true,
                                         true, quantize_fp8, epilogue, false, block, false, false, 2, 4, 4, false,
                                         /*dynamic M*/ true, /*FP4*/ true, FI_MHC_ROW>(args);
#endif
}
