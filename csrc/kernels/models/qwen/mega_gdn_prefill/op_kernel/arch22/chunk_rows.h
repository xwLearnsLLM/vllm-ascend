// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "../block_tiling.h"

namespace mega_gdn {
// Workers visit increasing chunk indices. In a batch, each request ends at its
// own valid row in the tiled buffers while the three projections stay dense.
struct ChunkRows {
    const uint32_t* ends = nullptr;
    const uint32_t* tiled = nullptr;
    const uint32_t* packed = nullptr;
    uint32_t request = 0;

    __aicore__ inline uint32_t Valid(uint32_t row, uint32_t total)
    {
        if (ends) {
            while (row >= ends[request]) ++request;
            total = ends[request];
        }
        return total - row < kChunkRows ? total - row : kChunkRows;
    }
    __aicore__ inline uint32_t Padding() const
    {
        return ends ? tiled[request] - packed[request] : 0;
    }
};
}  // namespace mega_gdn
