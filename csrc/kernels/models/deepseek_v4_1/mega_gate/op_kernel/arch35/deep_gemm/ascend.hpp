/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 *
 * Portions of this file are derived from DeepGEMM-Ascend
 * (https://github.com/deepseek-ai/DeepGEMM-Ascend),
 * Copyright (c) 2026 DeepSeek, licensed under the MIT License.
 * The MIT License text is reproduced in THIRD_PARTY_NOTICES.md.
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// DeepGEMM-Ascend fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7: deep_gemm/include/deep_gemm/ascend.hpp
#pragma once

#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include <deep_gemm/common.hpp>

// Device primitives, split by abstraction layer:
//   tile_ptr — operand_ptr / result_ptr (shape-carrying device pointers) + l*_ptr aliases
//   copy     — GM/L1/L0/UB data movement, scale-factor load, mad, quant-mode inference
//   sync     — intra-block / flag / ffts synchronization
#include <deep_gemm/ascend/tile_ptr.hpp>
#include <deep_gemm/ascend/copy.hpp>
#include <deep_gemm/ascend/sync.hpp>
