// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#pragma once
#include <stdint.h>
namespace glm_pd {
constexpr uint32_t Window = 6;
constexpr uint32_t Width = 128;
constexpr uint32_t BasisRows = 4 * Window;
constexpr uint32_t CoeffWidth = 16;
constexpr uint32_t BasisBytes = BasisRows * Width * sizeof(uint16_t);
constexpr uint32_t ProductBytes = BasisRows * Width * sizeof(float);
constexpr uint32_t WindowBytes = BasisBytes + ProductBytes + Window * CoeffWidth * sizeof(float);
constexpr uint32_t MaxLocalCoeffSlots = 128;
constexpr uint32_t WavesPerGroup = 8;
constexpr uint32_t TasksPerStep = 2;
constexpr uint32_t WindowPipelineDepth = 2;
constexpr uint16_t FlagPrepDoneBase = 0;
constexpr uint16_t FlagCubeDoneBase = 2;
}  // namespace glm_pd
