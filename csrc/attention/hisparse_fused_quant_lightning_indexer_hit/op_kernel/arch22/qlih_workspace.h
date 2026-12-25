#ifndef VLLM_QLIH_ARCH22_WORKSPACE_H
#define VLLM_QLIH_ARCH22_WORKSPACE_H

#include <cstdint>
#include "../qlih_contract.h"

// 本头同时被 host 侧 (tiling.cpp) 包含以共享 S2_BASE_SIZE 等布局常量——
// s2 chunk 粒度必须 kernel/host 单一来源, 双份定义曾靠注释同步(易漂移)。
// host 编译单元无 __aicore__ 宏, 置空使下方函数可解析; 设备侧已由
// kernel_operator.h 先行定义, 不受影响。
#ifndef __aicore__
#define __aicore__
#endif

namespace MtpC8Workspace {
// Shared by host tiling and the A3 score pipeline.
constexpr uint64_t S2_BASE_SIZE = 2048U;
constexpr uint64_t S1_BASE_SIZE = 4U;
constexpr uint64_t DOUBLE_BUFFER = 2U;
// Larger Score ring, independently of the two folded-weight workspaces.
constexpr uint32_t SMALL_SCORE_BUFFER_COUNT = 4U;
__aicore__ inline uint32_t ScoreBufferCount(uint32_t scoreRoutes)
{
    return scoreRoutes <= qlih::SMALL_ROUTES ? SMALL_SCORE_BUFFER_COUNT : DOUBLE_BUFFER;
}
constexpr uint64_t LD_HEAD_TAIL = 2U;
constexpr uint64_t VALUE_AND_INDEX = 2U;
constexpr uint64_t TOPK = 2048U;
constexpr uint64_t LD_PARAM_NUM = 16U;

__aicore__ inline uint64_t WeightBufferElements(uint64_t headNum)
{
    constexpr uint64_t CUBE_BLOCK_ELEMENTS = 16U;
    return S1_BASE_SIZE * headNum * CUBE_BLOCK_ELEMENTS;
}

__aicore__ inline uint64_t WeightBufferOffset(uint32_t firstTile, uint64_t headNum)
{
    // The first tile's score-buffer parity also selects its group's weight buffer.
    return (firstTile % DOUBLE_BUFFER) * WeightBufferElements(headNum);
}

__aicore__ inline uint64_t LiWorkspaceBytes(uint64_t blockNum, uint64_t headNum, uint32_t scoreRoutes)
{
    uint64_t bytes = blockNum * ScoreBufferCount(scoreRoutes) * S1_BASE_SIZE * S2_BASE_SIZE * sizeof(float);
    bytes += blockNum * DOUBLE_BUFFER * WeightBufferElements(headNum) * sizeof(uint16_t);
    bytes += blockNum * S1_BASE_SIZE * LD_HEAD_TAIL * VALUE_AND_INDEX * TOPK * sizeof(float);
    bytes += blockNum * S1_BASE_SIZE * LD_HEAD_TAIL * LD_PARAM_NUM * sizeof(int64_t);
    return bytes;
}

} // namespace MtpC8Workspace

#endif
