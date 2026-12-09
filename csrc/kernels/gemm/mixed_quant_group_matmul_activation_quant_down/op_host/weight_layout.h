/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <limits>

namespace mixed_quant {
struct WeightLayout {
    int64_t tableBytes;
    int64_t scaleRows;
};

// Packed W2 weights use one byte per four values; W4 uses twice as many.
// This determines buffer lengths on the host without reading device route bits.
inline bool GetWeightLayout(int64_t experts, int64_t inner, int64_t channels, int64_t weightBytes, WeightLayout& layout)
{
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    if (experts <= 0 || inner <= 0 || inner % 32 != 0 || channels <= 0 || weightBytes <= 0 ||
        inner / 4 > limit / channels) {
        return false;
    }
    const int64_t base = (inner / 4) * channels;
    const int64_t units = weightBytes / base;
    if (weightBytes % base != 0 || units < experts || units - experts > experts) {
        return false;
    }
    const int64_t w4 = units - experts;
    const int64_t w2 = experts - w4;
    const int64_t rowsPerW4 = inner / 32;
    const int64_t maxRows = limit / channels;
    if (w4 > maxRows / rowsPerW4 || w2 > (maxRows - w4 * rowsPerW4) / 8) {
        return false;
    }
    layout.scaleRows = w2 * 8 + w4 * rowsPerW4;
    layout.tableBytes = w2 * (base / 8);
    return true;
}
}  // namespace mixed_quant
