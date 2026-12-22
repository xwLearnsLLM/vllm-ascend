// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "block_tiling.h"

namespace mega_gdn {
namespace spatial_batch {
constexpr uint32_t kRows = 448, kOwners = 6, kSingleRows = 384, kSingleOwners = 8;
constexpr uint32_t kHidden = 5120, kKeys = 8, kValues = 24;
#if defined(__NPU_ARCH__)
#define MEGA_GDN_SPATIAL_CONSTEXPR __aicore__ constexpr
#else
#define MEGA_GDN_SPATIAL_CONSTEXPR inline
#endif
MEGA_GDN_SPATIAL_CONSTEXPR bool PackResidentWeight(uint32_t tokens)
{
    return tokens >= 8192;
}
MEGA_GDN_SPATIAL_CONSTEXPR uint64_t Reserve(uint64_t& end, uint64_t bytes, uint32_t copies, uint32_t window)
{
    const uint64_t stride = (bytes + 511) / 512 * 512;
    const uint64_t offset = end + (window % copies) * stride;
    end += copies * stride;
    return offset;
}
// Each ring lasts from the producing stage through the last consuming stage, inclusive.
// State has a single owner per head and is carried across consecutive windows of one request.
template <bool single = false>
MEGA_GDN_SPATIAL_CONSTEXPR Workspace Layout(uint32_t window, bool packResidentWeight = true,
                                            uint32_t rows = single ? kSingleRows : kRows,
                                            uint32_t quantMask = single ? 1U : 7U)
{
    const uint64_t r = rows;
    constexpr uint64_t h = single ? 2048 : kHidden, v = single ? 32 : kValues, k = single ? 16 : kKeys, b = kChunkRows,
                       d = kHeadDim, z = v * d, c = (2 * k + v) * d;
    const bool qQ = (quantMask & 1U) != 0, qBA = (quantMask & 2U) != 0, qO = (quantMask & 4U) != 0;
    Workspace w{};
    uint64_t end = 0;
    w.rows = r;
    w.chunkRows = r;
    if (qQ || qBA) {
        w.xq = Reserve(end, r * h, 2, window);
        w.xs = Reserve(end, 4 * r, 3, window);
    }
    w.projections = Reserve(end, 4 * r * (c + z + 2 * v), 2, window);
    // QKV activations are live ages 2..5 (4 windows); gateZ is live ages 2..6 (qQ) or 1..6 (!qQ).
    w.activations = Reserve(end, 2 * r * c, 4, window);
    w.sideConv = Reserve(end, 2 * r * z, qQ ? 5 : 6, window);
    w.gates = Reserve(end, 8 * r * v, 4, window);
    w.gram = Reserve(end, 8 * r * k * b, 2, window);
    w.coefficients = Reserve(end, 2 * r * v * b, 2, window);
    w.decays = Reserve(end, 8 * r * v, 3, window);
    w.weighted = Reserve(end, 2 * r * v * (b + d), 2, window);
    w.predictions = Reserve(end, 8 * r * z, 2, window);
    w.localOutput = Reserve(end, 4 * r * z, 2, window);
    w.innovations = Reserve(end, 2 * r * z, 1, window);
    w.state = Reserve(end, 4 * z * d, 1, window);
    w.cubeState = Reserve(end, 2 * z * d, 1, window);
    w.deltaState = Reserve(end, 4 * z * d, 1, window);
    w.halo = Reserve(end, 24 * c, 1, window);
    if (qO) {
        w.oq = Reserve(end, r * z, 2, window);
        w.os = Reserve(end, 4 * r, 3, window);
        w.outAccumulator = Reserve(end, 4 * r * h, 2, window);
        w.packedO = Reserve(end, h * z, 1, window);
    } else {
        // Gated BF16 is written at age 6 and read by O projection at age 7.
        w.gated = Reserve(end, 2 * r * z, 2, window);
        w.packedO = Reserve(end, 2 * h * z, 1, window);
    }
    if (qBA) w.baPacked = Reserve(end, 64 * h, 1, window);
    if (!single || packResidentWeight) w.packQW = Reserve(end, (qQ ? 1UL : 2UL) * h * (c + z), 1, window);
    w.bytes = end;
    return w;
}
#undef MEGA_GDN_SPATIAL_CONSTEXPR
}  // namespace spatial_batch
}  // namespace mega_gdn
