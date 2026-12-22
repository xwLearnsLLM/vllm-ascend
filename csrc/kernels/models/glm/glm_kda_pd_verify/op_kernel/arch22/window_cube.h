// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#pragma once
#include "window_layout.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "../glm_kda_pd_verify_tiling_data.h"

namespace glm_pd {
class WindowCube {
    using Arch = Catlass::Arch::AtlasA2;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using Policy = Catlass::Gemm::MmadPingpong<Arch, true, false, 1, false, 2, 2, 2, 2>;
    using TileL1 = tla::Shape<tla::_32, tla::_128, tla::_128>;
    using TileL0 = tla::Shape<tla::_32, tla::_128, tla::_128>;
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, Row, bfloat16_t, Col, float, Row>;
    using Block = Catlass::Gemm::Block::BlockMmadTla<Policy, TileL1, TileL0, bfloat16_t, bfloat16_t, float, void, Copy>;

public:
    CATLASS_DEVICE void Init(GM_ADDR statePtr, GM_ADDR startsPtr, GM_ADDR pagesPtr, GM_ADDR workspace,
                             FiGlmKdaPdVerifyTiling config)
    {
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(statePtr));
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(startsPtr));
        pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pagesPtr));
        ws = workspace;
        d = config;
    }
    CATLASS_DEVICE void Process()
    {
        const uint32_t tasks = d.batch * d.heads;
        const uint32_t blocks = AscendC::GetBlockNum();
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t totalAiv = 2 * blocks;
        const uint32_t basePerAiv = tasks / totalAiv;
        const uint32_t extra = tasks % totalAiv;
        const uint32_t v0 = 2 * coreIdx;
        const uint32_t v1 = v0 + 1;
        const uint32_t begin0 = v0 * basePerAiv + (v0 < extra ? v0 : extra);
        const uint32_t count0 = basePerAiv + (v0 < extra ? 1 : 0);
        const uint32_t begin1 = v1 * basePerAiv + (v1 < extra ? v1 : extra);
        const uint32_t count1 = basePerAiv + (v1 < extra ? 1 : 0);
        const uint32_t numSteps = (count0 + TasksPerStep - 1) / TasksPerStep;

        Block mm(resource);
        for (uint32_t p = 0; p < numSteps; ++p) {
            const uint32_t stage = p % WindowPipelineDepth;
            const uint32_t baseSlot0 = (v0 * WindowPipelineDepth + stage) * TasksPerStep;
            const uint32_t baseSlot1 = (v1 * WindowPipelineDepth + stage) * TasksPerStep;
            const uint32_t off = p * TasksPerStep;
            AscendC::CrossCoreWaitFlag(FlagPrepDoneBase + stage);
            if (off < count0) ProjectOne(mm, begin0 + off, baseSlot0);
            if (off + 1 < count0) ProjectOne(mm, begin0 + off + 1, baseSlot0 + 1);
            if (off < count1) ProjectOne(mm, begin1 + off, baseSlot1);
            if (off + 1 < count1) ProjectOne(mm, begin1 + off + 1, baseSlot1 + 1);
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FlagCubeDoneBase + stage);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE void ProjectOne(Block& mm, uint32_t idx, uint32_t slot)
    {
        const uint32_t head = idx / d.batch, req = idx % d.batch;
        const int32_t len = starts.GetValue(req + 1) - starts.GetValue(req);
        const int32_t page = pages.GetValue(req);
        if (len <= 0 || len > Window || page <= 0 || uint32_t(page) >= d.slots) return;
        const uint32_t rows = 4 * len;
        auto base = ws + uint64_t(slot) * d.windowStride;
        AscendC::GlobalTensor<bfloat16_t> a;
        AscendC::GlobalTensor<float> c;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base));
        c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + BasisBytes));
        auto layoutA = tla::MakeLayout(tla::MakeShape(rows, Width), tla::MakeStride(int64_t(Width), tla::Int<1>{}));
        auto layoutB =
            tla::MakeLayout(tla::MakeShape(Width, Width), tla::MakeStride(tla::Int<1>{}, int64_t(d.stateVStride)));
        auto ta = tla::MakeTensor(a, layoutA, Catlass::Arch::PositionGM{});
        auto tb = tla::MakeTensor(state[uint64_t(page) * d.statePageStride + uint64_t(head) * d.stateHeadStride],
                                  layoutB, Catlass::Arch::PositionGM{});
        auto tc = tla::MakeTensor(c, layoutA, Catlass::Arch::PositionGM{});
        mm(ta, tb, tc, Catlass::GemmCoord(rows, Width, Width));
    }

private:
    Catlass::Arch::Resource<Arch> resource;
    AscendC::GlobalTensor<bfloat16_t> state;
    AscendC::GlobalTensor<int32_t> starts, pages;
    GM_ADDR ws;
    FiGlmKdaPdVerifyTiling d;
};
}  // namespace glm_pd
