#pragma once
#include <cstdint>

constexpr int32_t kTop = 32;
constexpr int32_t kMaxCores = 20;
constexpr int32_t kReady = 8;
constexpr int32_t kRelease = 10;
constexpr uint32_t kBias = 1;
constexpr uint32_t kMask = 2;
constexpr uint32_t kMap = 4;
constexpr uint32_t kCount64 = 8;

struct MegaGatePlan {
    AscendC::tiling::TCubeTiling matmul;
    AscendC::tiling::TopkTiling select;
    uint32_t selectBytes, cacheBytes;
    uint64_t systemBytes;
    int64_t mapWidth;
    int64_t rank;
    int32_t m;
    int32_t k;
    int32_t n;
    int32_t rankWidth;
    int32_t cores, rows, columns, stripes, wave, planes;
    uint32_t options;
    int32_t t, shared;
    float scale;
    int64_t stride;
    uint32_t blockM, blockN, blockK, madM, madN, madK, l1Stages, l0Stages;
    uint32_t bypassA, bypassB, splits, cached, pipeline;
};

using Plan = MegaGatePlan;
#ifdef __CCE_AICORE__
#define FI_GATE_INLINE __aicore__ inline
#else
#define FI_GATE_INLINE inline
#endif
FI_GATE_INLINE bool Direct128(int m, int n, int k)
{
    return n == 128 && (m == 512 || m == 1024) && k >= 512 && k <= 8192 && k % 512 == 0;
}
FI_GATE_INLINE bool FullDomain(const Plan& p)
{
    if (Direct128(p.m, p.n, p.k)) return p.cores == 16;
    return p.m >= 4096 && p.m % 128 == 0 && p.n >= 128 && (p.n % 128 == 0 || p.n == 264) && p.n <= 512 && p.k >= 128 &&
           p.k % 128 == 0 && p.k <= 16384 && p.cores == 20;
}

FI_GATE_INLINE int RowsFor(int n, int k, int m)
{
    if (Direct128(m, n, k)) return m / 16;
    if (n == 128 && m >= 16384 && k % 512 == 0) return 256;
    return n == 384 ? 80 : (n == 264 ? 112 : (n == 512 && k <= 4096 && k % 256 != 0 ? 64 : 128));
}
#undef FI_GATE_INLINE
