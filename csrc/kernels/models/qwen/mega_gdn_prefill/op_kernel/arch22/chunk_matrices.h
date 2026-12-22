// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "projection.h"
#include "chunk_rows.h"

namespace mega_gdn {
// One CATLASS tile per (chunk,head[,value slice]). The leading dimensions
// describe the physical ND workspace, including the paired K/Q panels.
template <typename LayoutA, typename LayoutB, uint32_t tileM = 32, typename Out = float>
struct ChunkProduct {
    using Row = Catlass::layout::RowMajor;
    using Dispatch = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
    using Block = Catlass::Gemm::Block::BlockMmad<
        Dispatch, Catlass::GemmShape<tileM, 128, 128>, Catlass::GemmShape<tileM, 128, 64>,
        Catlass::Gemm::GemmType<bfloat16_t, LayoutA>, Catlass::Gemm::GemmType<bfloat16_t, LayoutB>,
        Catlass::Gemm::GemmType<Out, Row>>;
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;
    Block block;
    __aicore__ inline ChunkProduct() : block(resource) {}
    __aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR out, uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                               uint32_t ldb, uint32_t ldc)
    {
        AscendC::GlobalTensor<bfloat16_t> lhs, rhs;
        AscendC::GlobalTensor<Out> dst;
        lhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(out));
        block(lhs, LayoutA{m, k, lda}, rhs, LayoutB{k, n, ldb}, dst, Row{m, n, ldc}, Catlass::GemmCoord{m, n, k});
    }
};

__aicore__ inline void ChunkGrams(GM_ADDR qkv, GM_ADDR gram, uint32_t rows, uint32_t k, uint32_t v, uint32_t worker,
                                  uint32_t workers, ChunkRows map = {})
{
    constexpr uint32_t d = kHeadDim, b = kChunkRows;
    uint32_t channels = (2 * k + v) * d;
    ChunkProduct<Catlass::layout::RowMajor, Catlass::layout::ColumnMajor, 2 * b> mm;
    for (uint32_t task = worker; task < ((rows + b - 1) / b) * k; task += workers) {
        uint32_t chunk = task / k, head = task % k;
        uint32_t valid = map.Valid(chunk * b, rows);
        GM_ADDR key = qkv + 2 * (chunk * b * channels + 2 * head * b * d);
        GM_ADDR kk = gram + task * 2 * b * b * 4;
        // Full chunks consume adjacent K and Q panels in one Cube operation.
        if (valid == b) {
            mm.Run(key, key, kk, 2 * b, b, d, d, d, b);
        } else {
            mm.Run(key, key, kk, valid, valid, d, d, d, b);
            mm.Run(key + 2 * b * d, key, kk + 4 * b * b, valid, valid, d, d, d, b);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace mega_gdn
