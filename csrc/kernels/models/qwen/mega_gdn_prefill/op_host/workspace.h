// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "../op_kernel/block_tiling.h"

namespace mega_gdn {
inline Workspace MakeWorkspace(uint32_t hidden, uint32_t keyHeads, uint32_t valueHeads, uint32_t tokens = kWindowRows,
                               uint32_t pairRows = 0, uint32_t tailPadding = 0, bool packOutputWeight = false,
                               bool prequantize = false, bool packBfWeight = false, bool shortBfSplit = false)
{
    constexpr uint64_t d = kHeadDim;
    constexpr uint64_t b = kChunkRows;
    const uint64_t limit = keyHeads == 8 ? kBatchWindowRows : (keyHeads == 2 ? 4096 : 2304);
    // Projections use packed rows; chunk tensors also need room for request-local tails.
    const uint64_t r =
        pairRows ? (uint64_t(pairRows) + b - 1) / b * b : (tokens < limit ? ((tokens + b - 1) / b) * b : limit);
    const uint64_t realRows = tokens < r ? tokens : r;
    const uint64_t padded = (realRows + tailPadding) / b * b;
    const uint64_t chunkRows = padded > r ? padded : r;
    const uint64_t j = chunkRows / b;
    const uint64_t z = valueHeads * d;
    const uint64_t c = 2 * keyHeads * d + z;

    uint64_t end = 0;
    auto reserve = [&end](uint64_t bytes) {
        const auto offset = end;
        end += (bytes + 511) / 512 * 512;
        return offset;
    };
    Workspace w{};
    w.xq = reserve(r * hidden);
    w.xs = reserve(8 * r);
    w.halo = reserve(24 * c);
    w.state = reserve(4 * z * d);
    w.cubeState = reserve(2 * z * d);
    w.projections = reserve(4 * r * (c + z + 2 * valueHeads));
    w.activations = reserve(2 * (chunkRows * c + r * z));
    w.gates = reserve(8 * chunkRows * valueHeads);
    w.gram = reserve(8 * j * keyHeads * b * b);
    w.coefficients = reserve(2 * j * valueHeads * b * b);
    w.decays = reserve(8 * chunkRows * valueHeads);
    w.predictions = reserve(8 * chunkRows * z);
    w.innovations = reserve(2 * chunkRows * z);
    w.weighted = reserve(2 * j * valueHeads * b * (b + d));
    w.localOutput = reserve(4 * chunkRows * z);
    w.deltaState = reserve(4 * z * d);
    w.gated = reserve(2 * r * z);
    w.oq = reserve(r * z);
    w.os = reserve(4 * r);
    w.outAccumulator = w.innovations;
    // Keep gated activations, quantized inputs and scales live through O.
    // The innovations, weighted and localOutput regions together hold every model's INT32 [r, hidden] accumulator.
    if (w.outAccumulator + 4 * r * hidden > w.deltaState) w.outAccumulator = reserve(4 * r * hidden);
    const bool splitBf = valueHeads == 8 && (r >= 512 || (shortBfSplit && r >= 8 * b));
    if (splitBf) {
        constexpr uint64_t parts = 8;
        w.splitSeed = reserve(parts * 4 * z * d);
        w.splitRight = reserve(parts * 4 * z * d);
        w.splitMirror = reserve(parts * 2 * z * d);
        w.splitDelta = reserve(parts * 4 * z * d);
        w.splitFlags = reserve(512 * parts * valueHeads);
    }
    if (valueHeads == 24 || valueHeads == 8) {
        w.baPacked = reserve(64UL * hidden);
    }
    if (valueHeads == 24) {
        if (r >= 512) {
            constexpr uint64_t slots = 64;
            w.splitSeed = reserve(slots * 4 * d * d);
            w.splitRight = reserve(slots * 4 * d * d);
            w.splitMirror = reserve(slots * 2 * d * d);
            w.splitDelta = reserve(slots * 4 * d * d);
            w.splitFlags = reserve(slots * 512);
            w.linearFinal = reserve(4 * z * d);
            w.linearRepair = reserve(4 * z * d);
        }
    }
    if (splitBf || (r >= 512 && valueHeads == 24)) {
        const uint64_t slots = valueHeads == 8 ? 8 * valueHeads : 64;
        w.seedPrediction = reserve(slots * 4 * b * d);
        w.seedInnovation = reserve(slots * 2 * b * d);
    }
    if (valueHeads == 24 && tokens >= 1024) w.packQW = reserve(uint64_t(hidden) * (c + z));
    if (valueHeads == 8 && (tokens >= 2048 || packBfWeight)) w.packQW = reserve(2UL * hidden * (c + z));
    if (valueHeads == 32 && tokens >= 1536) w.sideConv = reserve(2 * r * (c + z));
    if (packOutputWeight) w.packedO = reserve(2UL * hidden * z);
    if (prequantize) w.futureX = reserve(r * hidden);
    w.bytes = end;
    w.rows = r;
    w.chunkRows = chunkRows;
    return w;
}
}  // namespace mega_gdn
