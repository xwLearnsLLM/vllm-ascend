// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#pragma once
#include <cstdint>

struct FiGlmKdaPdVerifyTiling {
    uint32_t tokens;
    uint32_t batch;
    uint32_t heads;
    uint32_t slots;
    float lower;
    float eps;
    uint32_t groupTasks;
    uint32_t windowSlots;
    uint32_t localCoeffSlots;
    uint32_t windowStride;
    uint64_t historyPageStride;
    uint64_t historyRowStride;
    uint64_t statePageStride;
    uint64_t stateHeadStride;
    uint64_t stateVStride;
    uint64_t corrStrideR;
    uint64_t corrStrideH;
    uint64_t corrStrideS;
    uint64_t kgStrideR;
    uint64_t kgStrideH;
    uint64_t kgStrideS;
    uint64_t decayStrideR;
    uint64_t decayStrideH;
    uint64_t decayStrideS;
    uint64_t nkStrideR;
    uint64_t nkStrideH;
    uint64_t nkStrideS;
};
