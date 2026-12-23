#pragma once

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace add_rms_norm_moe {

struct ProjectionInputs {
    GM_ADDR normalized;
    GM_ADDR routerWeight;
    GM_ADDR sharedGateUpWeight;
    GM_ADDR logits;
    GM_ADDR sharedGateUp;
    uint32_t rows;
    uint32_t hidden;
    uint32_t experts;
    uint32_t intermediate;
};

inline constexpr uint32_t kProjectionRows = 256;
inline constexpr uint32_t kProjectionColumns = 128;
inline constexpr uint32_t kProjectionReduction = 128;

using ProjectionArch = Catlass::Arch::AtlasA2;
using ProjectionTileShape = tla::Shape<tla::_256, tla::_128, tla::_256>;
using ProjectionL0TileShape = tla::Shape<tla::_256, tla::_128, tla::_64>;
using ProjectionDispatch = Catlass::Gemm::MmadPingpong<ProjectionArch, true, false>;
using ProjectionTileCopy =
    Catlass::Gemm::Tile::PackedTileCopyTla<ProjectionArch, bfloat16_t, Catlass::layout::RowMajor, bfloat16_t,
                                           Catlass::layout::ColumnMajor, bfloat16_t, Catlass::layout::RowMajor>;
using ProjectionMmad =
    Catlass::Gemm::Block::BlockMmadTla<ProjectionDispatch, ProjectionTileShape, ProjectionL0TileShape, bfloat16_t,
                                       bfloat16_t, bfloat16_t, void, ProjectionTileCopy>;
static_assert(std::is_same_v<ProjectionMmad::ElementAccumulator, float>);

template <class Output>
__aicore__ inline void ProjectSingleBranch(GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t rows,
                                           uint32_t hidden, uint32_t columns, uint32_t coreIndex, uint32_t coreCount)
{
    using TileCopy =
        Catlass::Gemm::Tile::PackedTileCopyTla<ProjectionArch, bfloat16_t, Catlass::layout::RowMajor, bfloat16_t,
                                               Catlass::layout::ColumnMajor, Output, Catlass::layout::RowMajor>;
    using Matmul = Catlass::Gemm::Block::BlockMmadTla<ProjectionDispatch, ProjectionTileShape, ProjectionL0TileShape,
                                                      bfloat16_t, bfloat16_t, Output, void, TileCopy>;
    const uint32_t columnTiles = columns / kProjectionColumns;
    const uint32_t tasks = ((rows + kProjectionRows - 1) / kProjectionRows) * columnTiles;
    AscendC::GlobalTensor<bfloat16_t> activations, weights;
    AscendC::GlobalTensor<Output> result;
    activations.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(output));
    const auto a = tla::MakeTensor(activations, tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(rows, hidden),
                                   Catlass::Arch::PositionGM{});
    const auto b = tla::MakeTensor(weights, tla::MakeLayout<bfloat16_t, Catlass::layout::ColumnMajor>(hidden, columns),
                                   Catlass::Arch::PositionGM{});
    const auto c = tla::MakeTensor(result, tla::MakeLayout<Output, Catlass::layout::RowMajor>(rows, columns),
                                   Catlass::Arch::PositionGM{});
    Catlass::Arch::Resource<ProjectionArch> resource;
    Matmul matmul(resource);
    for (uint32_t task = coreIndex; task < tasks; task += coreCount) {
        const uint32_t row = task / columnTiles * kProjectionRows;
        const uint32_t column = task % columnTiles * kProjectionColumns;
        const uint32_t left = rows - row;
        const uint32_t tileRows = left < kProjectionRows ? left : kProjectionRows;
        auto tileA = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(tileRows, hidden));
        auto tileB = tla::GetTile(b, tla::MakeCoord(0U, column), tla::MakeShape(hidden, kProjectionColumns));
        auto tileC = tla::GetTile(c, tla::MakeCoord(row, column), tla::MakeShape(tileRows, kProjectionColumns));
        matmul(tileA, tileB, tileC, Catlass::GemmCoord{tileRows, kProjectionColumns, hidden});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ProcessProjections(const ProjectionInputs& inputs, uint32_t coreIndex, uint32_t coreCount)
{
    ProjectSingleBranch<float>(inputs.normalized, inputs.routerWeight, inputs.logits, inputs.rows, inputs.hidden,
                               inputs.experts, coreIndex, coreCount);
    const uint32_t rowsOfTiles = (inputs.rows + kProjectionRows - 1) / kProjectionRows;
    const uint32_t routerTasks = rowsOfTiles * (inputs.experts / kProjectionColumns);
    // Continue the round-robin assignment after the last router tile.
    const uint32_t sharedRank = (coreIndex + coreCount - routerTasks % coreCount) % coreCount;
    ProjectSingleBranch<bfloat16_t>(inputs.normalized, inputs.sharedGateUpWeight, inputs.sharedGateUp, inputs.rows,
                                    inputs.hidden, 2 * inputs.intermediate, sharedRank, coreCount);
}

struct SharedDownInputs {
    GM_ADDR sharedActivated;
    GM_ADDR sharedDownWeight;
    GM_ADDR sharedOut;
    uint32_t rows;
    uint32_t hidden;
    uint32_t intermediate;
};

__aicore__ inline void ProcessSharedDown(const SharedDownInputs& inputs, uint32_t coreIndex, uint32_t coreCount)
{
    const uint32_t columns = inputs.hidden / kProjectionColumns;
    const uint32_t rowTiles = (inputs.rows + kProjectionRows - 1) / kProjectionRows;
    const uint32_t tasks = rowTiles * columns;

    AscendC::GlobalTensor<bfloat16_t> activated;
    activated.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedActivated));
    AscendC::GlobalTensor<bfloat16_t> weight;
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedDownWeight));
    AscendC::GlobalTensor<bfloat16_t> sharedOut;
    sharedOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs.sharedOut));

    const auto layoutA = tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(inputs.rows, inputs.intermediate);
    // Interpret physical row-major [H,I] as the logical [I,H] operand.
    const auto layoutB = tla::MakeLayout<bfloat16_t, Catlass::layout::ColumnMajor>(inputs.intermediate, inputs.hidden);
    const auto layoutC = tla::MakeLayout<bfloat16_t, Catlass::layout::RowMajor>(inputs.rows, inputs.hidden);
    const auto a = tla::MakeTensor(activated, layoutA, Catlass::Arch::PositionGM{});
    const auto b = tla::MakeTensor(weight, layoutB, Catlass::Arch::PositionGM{});
    const auto c = tla::MakeTensor(sharedOut, layoutC, Catlass::Arch::PositionGM{});

    Catlass::Arch::Resource<ProjectionArch> resource;
    ProjectionMmad mmad(resource);
    for (uint32_t task = coreIndex; task < tasks; task += coreCount) {
        const uint32_t row = (task / columns) * kProjectionRows;
        const uint32_t col = (task % columns) * kProjectionColumns;
        const uint32_t remaining = inputs.rows - row;
        const uint32_t rows = remaining < kProjectionRows ? remaining : kProjectionRows;
        auto tileA = tla::GetTile(a, tla::MakeCoord(row, uint32_t{0}), tla::MakeShape(rows, inputs.intermediate));
        auto tileB =
            tla::GetTile(b, tla::MakeCoord(uint32_t{0}, col), tla::MakeShape(inputs.intermediate, kProjectionColumns));
        auto tileC = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(rows, kProjectionColumns));
        mmad(tileA, tileB, tileC, Catlass::GemmCoord{rows, kProjectionColumns, inputs.intermediate});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    // The expert stripe aliases sharedActivated. Finish all shared-down reads
    // before any cube can publish GMM2 panels to its vector lanes.
    Catlass::Arch::CrossCoreBarrier<0x0, PIPE_FIX>();
}

}  // namespace add_rms_norm_moe
