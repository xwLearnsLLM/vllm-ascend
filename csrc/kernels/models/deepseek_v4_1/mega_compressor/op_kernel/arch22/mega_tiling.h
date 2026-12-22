/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "mega_pool_tiling.h"

namespace optiling {
struct MegaTiling {
    MegaPoolTilingData cmp;
    alignas(8) uint32_t qw[112];
    alignas(8) uint32_t key[80];
    uint64_t activation;
    uint64_t scales;
    uint64_t projection;
    uint64_t wProjection;
    uint64_t pool;
    uint64_t latent;
};
}  // namespace optiling
