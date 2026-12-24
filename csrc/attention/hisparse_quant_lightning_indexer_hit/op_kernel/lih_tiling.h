// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct LihTilingData {
    uint32_t usedCoreNum, batchSize, totalQueryRows, sourceCapacity;
    uint32_t indexHeads, maxBlockNumPerBatch, queryTileSize;
    uint32_t keyStride, scaleStride, weightStride;
    uint32_t slotPitch, depth;
    uint32_t inputHeads, scaleBytes;
    uint64_t packBytes;
};
