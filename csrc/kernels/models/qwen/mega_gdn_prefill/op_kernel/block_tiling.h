// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include <cstdint>

namespace mega_gdn {
constexpr uint32_t kHeadDim = 128;
constexpr uint64_t kTilingGeneric = 0;
constexpr uint64_t kTilingRequestBatch = 1;
constexpr uint64_t kTiling397BfO = 10;
constexpr uint64_t kTiling397Int8O = 11;
constexpr uint64_t kTiling35SpatialBfQ = 20;
constexpr uint64_t kTiling35SpatialInt8Q = 21;
constexpr uint64_t kTiling27SpatialBfQ = 30;
constexpr uint64_t kTiling27SpatialInt8Q = 31;
constexpr uint32_t kChunkRows = 32;
constexpr uint32_t kBatchWindowRows = 3072;
constexpr uint32_t kMaxBatchRequests = 16;
constexpr uint32_t kWindowRows = 4096;

struct Workspace {
    uint64_t futureX, packedO, sideConv, packQW, seedPrediction, seedInnovation, baPacked, linearFinal, linearRepair;
    uint64_t xq, xs, halo, state, cubeState;
    uint64_t projections, activations, gates, gram, coefficients, decays;
    uint64_t predictions, innovations, weighted, localOutput, deltaState;
    uint64_t splitSeed, splitRight, splitMirror, splitDelta, splitFlags;
    uint64_t gated, oq, os, outAccumulator, bytes, rows, chunkRows;
};

// The largest model dimensions fit in uint32_t. GM addressing and all byte
// products are 64-bit, including offsets into cache tensors with large slot IDs.
struct BlockTiling {
    Workspace workspace;
    uint64_t slots, convLength, convSlotStride, ssmSlotStride;
    uint32_t tokens, requests, hidden, keyHeads, valueHeads, cubeCores;
    uint32_t interleaved, quantMask;
    float eps;
    uint32_t spatialBatch;
};
}  // namespace mega_gdn
