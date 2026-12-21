#pragma once
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/sort/topk_tiling.h"
#include "gate_plan.h"
#include <cstring>

static int PrepareSplit(platform_ascendc::PlatformAscendC* platform, void* planBuffer, size_t planBytes,
                        uint64_t* workspaceBytes, int32_t m, int32_t k, int32_t n, int32_t topk, uint32_t options,
                        int64_t mapWidth, int64_t rank, int shared, float scale, int64_t stride)
{
    const int32_t kRows = m <= 128 ? 64 : 128;
    if (planBuffer == nullptr || planBytes < sizeof(Plan) || workspaceBytes == nullptr || m < 0 ||
        m > INT32_MAX - kRows || k < 16 || k % 16 != 0 || n < 4 || n > 512 || n % 4 != 0 || topk > kTop ||
        (options & ~31u) != 0 || ((options & kCount64) != 0 && (options & kMap) == 0)) {
        return -1;
    }
    if ((options & kMap) != 0 && (mapWidth <= 0 || mapWidth > INT64_MAX / n)) {
        return -1;
    }

    Plan plan{};
    plan.m = m;
    plan.t = topk;
    plan.shared = shared;
    plan.scale = scale;
    plan.stride = stride;
    plan.k = k;
    plan.n = n;
    plan.rank = rank;
    plan.mapWidth = mapWidth;
    plan.options = options;
    *workspaceBytes = 0;
    if (m != 0) {
        if (platform == nullptr || platform->GetCoreNumAic() == 0 || platform->GetCoreNumAiv() < 2) {
            return -2;
        }
        const int32_t physicalCores = static_cast<int32_t>(platform->GetCoreNumAic());
        const int32_t pairedCores = static_cast<int32_t>(platform->GetCoreNumAiv()) / 2;
        const int32_t jobs = (m + kRows - 1) / kRows;
        const int32_t available = physicalCores < pairedCores ? physicalCores : pairedCores;
        plan.cores = available < kMaxCores ? available : kMaxCores;
        plan.rows = kRows;
        plan.columns = m <= 16                               ? 32
                       : m <= 128                            ? (n == 384 ? 48 : 64)
                       : m <= 512 && n == 128                ? 32
                       : m <= 512 && n == 384                ? 96
                       : m >= 1024 && (n == 384 || n == 512) ? n / 2
                                                             : 128;
        plan.planes = 1;
        if (n % 16 || plan.columns > n) plan.columns = n;
        plan.stripes = (n + plan.columns - 1) / plan.columns;
        if (plan.stripes > plan.cores) return -4;
        const int groups = plan.cores / (plan.stripes * plan.planes);
        if (!groups) return -4;
        plan.cores = (jobs < groups ? jobs : groups) * plan.stripes * plan.planes;
        plan.wave = plan.cores / (plan.stripes * plan.planes) * plan.rows;
        const int32_t tileM = m < kRows ? m : kRows;
        matmul_tiling::MultiCoreMatmulTiling api(*platform);
        api.SetDim(1);
        api.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        api.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                     true);
        api.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        api.SetOrgShape(tileM, n, k);
        api.SetShape(tileM, plan.columns, k / plan.planes);
        api.SetSingleShape(tileM, plan.columns, k / plan.planes);
        api.EnableBias(false);
        api.SetBufferSpace(-1, -1, -1);
        if (api.GetTiling(plan.matmul) == -1) {
            return -3;
        }

        const int32_t pitch = (n + 63) / 64 * 64;
        const int32_t lanes = m <= 16 ? 2 : m < 512 && !(m == 128 && (n == 256 || n == 384)) ? 4 : 8;
        const int32_t pairs = (lanes * pitch + 63) / 64 * 64;
        const int32_t outPad = (topk + 7) / 8 * 8;
        const uint32_t residentBytes =
            8 * pairs * sizeof(float) + 8192 + 1024 + pitch * sizeof(float) + 2 * lanes * outPad * sizeof(float);
        uint32_t minimum = 0;
        uint32_t maximum = 0;
        constexpr auto mode = AscendC::TopKMode::TOPK_NORMAL;
        if (n >= 128 && n % 8 == 0 && topk == 6 && shared == 0 &&
            AscendC::TopKTilingFunc(*platform, pitch, lanes, topk, sizeof(float), false, mode, true, plan.select) &&
            AscendC::GetTopKMaxMinTmpSize(*platform, pitch, lanes, false, false, mode, true, sizeof(float), maximum,
                                          minimum)) {
            const uint32_t aligned = (minimum + 31) / 32 * 32;
            if (aligned != 0 && residentBytes + aligned <= 196352) {
                plan.selectBytes = aligned;
                // 计数和整张映射表都能放下才搬入，超过预算继续按需访问。
                if ((options & 16u) && mapWidth >= 2 && !(options & kCount64) && mapWidth <= 45 &&
                    (m >= 512 || (m == 128 && (n == 256 || n == 384))) && pitch == n) {
                    const uint32_t bytes = (11 * n + 448) * 4;
                    if (residentBytes + aligned + bytes <= 196352) plan.cacheBytes = bytes;
                }
            }
        }
        plan.systemBytes = (static_cast<uint64_t>(platform->GetLibApiWorkSpaceSize()) + 511) / 512 * 512;
        *workspaceBytes = plan.systemBytes + static_cast<uint64_t>(2 * plan.planes * plan.wave * n) * sizeof(float);
    }

    std::memcpy(planBuffer, &plan, sizeof(plan));
    return 0;
}

static int Prepare(platform_ascendc::PlatformAscendC* platform, void* planBuffer, size_t planBytes,
                   uint64_t* workspaceBytes, int32_t m, int32_t k, int32_t n, int32_t topk, uint32_t options,
                   int64_t mapWidth, int64_t rank, int shared, float scale, int64_t stride)
{
    const bool whole =
        m >= 4096 && m % 128 == 0 && (n == 384 || (m >= 8192 && n == 512)) && k > 0 && k <= 16384 && k % 512 == 0;
    if (m > 0 && m <= 8192 && n % 16 == 0 && !whole && (n >= 384 || (n == 256 && (m <= 4096 || m % 128 != 0)))) {
        int rc = PrepareSplit(platform, planBuffer, planBytes, workspaceBytes, m, k, n, topk, options, mapWidth, rank,
                              shared, scale, stride);
        if (rc != -4) return rc;
    }
    int32_t kRows = Direct128(m, n, k) ? m / 16
                    : m >= 4096 && n >= 128 && m % 128 == 0 && (n % 128 == 0 || n == 264) && k <= 16384 && k % 128 == 0
                        ? RowsFor(n, k, m)
                        : (m >= 4096 && n >= 256 ? 128 : 64);
    if (planBuffer == nullptr || planBytes < sizeof(Plan) || workspaceBytes == nullptr || m < 0 ||
        m > INT32_MAX - kRows || k < 16 || k % 16 != 0 || n < 4 || n > 512 || n % 4 != 0 || topk > kTop ||
        (options & ~31u) != 0 || ((options & kCount64) != 0 && (options & kMap) == 0)) {
        return -1;
    }
    if ((options & kMap) != 0 && (mapWidth <= 0 || mapWidth > INT64_MAX / n)) {
        return -1;
    }

    Plan plan{};
    plan.m = m;
    plan.t = topk;
    plan.shared = shared;
    plan.scale = scale;
    plan.stride = stride;
    plan.k = k;
    plan.n = n;
    plan.rank = rank;
    plan.mapWidth = mapWidth;
    plan.options = options;
    *workspaceBytes = 0;
    if (m != 0) {
        if (platform == nullptr || platform->GetCoreNumAic() == 0 || platform->GetCoreNumAiv() < 2) {
            return -2;
        }
        const int32_t physicalCores = static_cast<int32_t>(platform->GetCoreNumAic());
        const int32_t pairedCores = static_cast<int32_t>(platform->GetCoreNumAiv()) / 2;
        if (Direct128(m, n, k) && physicalCores >= 16 && pairedCores >= 16) {
            kRows = m / 16;
        } else if (physicalCores < 20 || pairedCores < 20) {
            kRows = m >= 4096 && n >= 256 ? 128 : 64;
        }
        const int32_t jobs = (m + kRows - 1) / kRows;
        const int32_t available = physicalCores < pairedCores ? physicalCores : pairedCores;
        plan.cores = available < kMaxCores ? available : kMaxCores;
        if (plan.cores > jobs) {
            plan.cores = jobs;
        }
        const int32_t tileM = kRows == 256 ? 128 : (m < kRows ? m : kRows);
        matmul_tiling::MultiCoreMatmulTiling api(*platform);
        api.SetDim(1);
        api.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        api.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16,
                     true);
        api.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        api.SetOrgShape(tileM, n, k);
        api.SetShape(tileM, n, k);
        api.SetSingleShape(tileM, n, k);
        api.EnableBias(false);
        api.SetBufferSpace(-1, -1, -1);
        if (api.GetTiling(plan.matmul) == -1) {
            return -3;
        }

        const int32_t pitch = n == 264 ? 384 : (n + 63) / 64 * 64;
        const int32_t lanes = 8;
        const int32_t pairs = (lanes * pitch + 63) / 64 * 64;
        const int32_t outPad = (topk + 7) / 8 * 8;
        const uint32_t residentBytes =
            8 * pairs * sizeof(float) + 8192 + 1024 + pitch * sizeof(float) + 2 * lanes * outPad * sizeof(float);
        uint32_t minimum = 0;
        uint32_t maximum = 0;
        constexpr auto mode = AscendC::TopKMode::TOPK_NORMAL;
        if (n >= 128 && n % 8 == 0 && topk == 6 && shared == 0 &&
            AscendC::TopKTilingFunc(*platform, pitch, lanes, topk, sizeof(float), false, mode, true, plan.select) &&
            AscendC::GetTopKMaxMinTmpSize(*platform, pitch, lanes, false, false, mode, true, sizeof(float), maximum,
                                          minimum)) {
            const uint32_t aligned = (minimum + 31) / 32 * 32;
            if (aligned != 0 && residentBytes + aligned <= 196352) {
                plan.selectBytes = aligned;
                // 计数和整张映射表都能放下才搬入，超过预算继续按需访问。
                if ((options & 16u) && mapWidth >= 2 && !(options & kCount64) && mapWidth <= 45 && m >= 512 &&
                    (pitch == n || n == 264)) {
                    const uint32_t bytes = (11 * pitch + 448) * 4;
                    if (residentBytes + aligned + bytes <= 196352) plan.cacheBytes = bytes;
                }
            }
        }
        plan.systemBytes = (static_cast<uint64_t>(platform->GetLibApiWorkSpaceSize()) + 511) / 512 * 512;
        *workspaceBytes = plan.systemBytes + (FullDomain(plan) ? 2ULL * ((plan.n + 127) / 128 * 128) * plan.k : 0ULL) +
                          static_cast<uint64_t>(2 * plan.cores * kRows * n) * sizeof(float);
    }

    std::memcpy(planBuffer, &plan, sizeof(plan));
    return 0;
}
