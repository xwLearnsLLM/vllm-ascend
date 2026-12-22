#pragma once
#include <cstdint>
#include "catlass/detail/macros.hpp"

struct MegaArgs {
    uint64_t x, wqkvz, wb, wo, sqkvz, sba, so, conv, logs, bias, gamma, history, cp, replay, starts, ids, out,
        workspace;
    int32_t T, H, C, Z, V, DK, DV, W, S, L, N, M, cp32, offset64, page64;
    float eps;
    uint64_t trace;
    int64_t historyStride, checkpointStride, replayStride;
};

namespace mega {
struct Workspace {
    uint64_t codes, step, acc, baAcc, qkvz, ba, filtered, gated, gram, corrections, coeff, keys, delta, working,
        lengths, firstBF, bytes;
    CATLASS_HOST_DEVICE static uint64_t take(uint64_t& next, uint64_t n)
    {
        uint64_t start = next;
        next += (n + 511) / 512 * 512;
        return start;
    }
    CATLASS_HOST_DEVICE explicit Workspace(const MegaArgs& d)
    {
        uint64_t pos = d.workspace, t = d.T, h = d.H, c = d.C, zwidth = d.Z;
        uint64_t maxWidth = h > c + zwidth ? h : c + zwidth;
        if (2ul * d.V > maxWidth) maxWidth = 2ul * d.V;
        codes = take(pos, t * (h > zwidth ? h : zwidth));
        step = take(pos, 4 * t);
        acc = take(pos, 4 * t * maxWidth);
        baAcc = take(pos, d.sba ? 4 * t * ((2 * d.V + 31) / 32) * 32 : 0);
        qkvz = take(pos, 2 * t * (c + zwidth));
        ba = take(pos, 4 * t * d.V);
        filtered = take(pos, 2 * t * c);
        gated = take(pos, 2 * t * zwidth);
        const uint64_t limit = t < uint64_t(d.S) ? t : uint64_t(d.S);
        const bool gramPath = limit > 16;
        gram = take(pos, gramPath ? 4 * t * ((c - zwidth) / 128) * (limit <= 32 ? 32 : 64) : 0);
        corrections = take(pos, gramPath ? 8 * t * zwidth : 0);
        coeff = take(pos, gramPath ? 8 * t * d.V * (limit <= 32 ? 32 : 64) : 0);
        uint64_t slots = (t + 63) / 64;
        if (slots > uint64_t(d.N)) slots = d.N;
        uint64_t headSlots = limit > 64 ? slots * d.V : 0;
        keys = take(pos, 4 * headSlots * (64 * 128 + 8));
        delta = take(pos, 4 * headSlots * 128 * 128);
        working = take(pos, 4 * headSlots * 128 * 128);
        lengths = take(pos, limit > 64 ? 8192 : 0);
        firstBF = limit > 64 && !d.cp32 ? take(pos, 2 * t * (c - zwidth)) : 0;
        bytes = pos - d.workspace;
    }
};
}  // namespace mega

struct MegaGdnTilingData {
    MegaArgs args;
    uint64_t hardwareSyncAddr;
    uint32_t quantizedWeights;
};
