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
#include "../op_kernel/arch22/flash_kda_common.h"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace FiGlmFlashKdaContract {
constexpr float Scale = 0.08838834764831845F;
constexpr float LowerMin = -5.0F;
constexpr float Epsilon = 1e-6F;
using Variant = FlashKdaC32Plan::Variant;

enum class Error { None, Tokens, Heads, Cu };

inline const char* Reason(Error e)
{
    switch (e) {
        case Error::None:
            return "valid";
        case Error::Tokens:
            return "T must be in [1, 131072]";
        case Error::Heads:
            return "H must be 4 or 8";
        case Error::Cu:
            return "cu_seqlens must be strictly increasing INT64 [0, ..., T] with 1..T positive spans";
    }
    return "unknown contract error";
}

inline Error Metadata(int64_t tokens, int64_t heads, const int64_t* cu, size_t count, Variant& selected)
{
    selected = Variant::None;
    if (tokens < 1 || tokens > 131072) {
        return Error::Tokens;
    }
    if (heads != 4 && heads != 8) {
        return Error::Heads;
    }
    selected = FlashKdaC32Plan::Select(uint64_t(tokens), uint64_t(heads), cu, count);
    if (selected == Variant::None) {
        return Error::Cu;
    }
    return Error::None;
}

inline FlashKdaC32Core::Family Family(Variant v)
{
    using F = FlashKdaC32Core::Family;
    switch (v) {
        case Variant::H4Dense:
        case Variant::H4DenseTail:
            return F::H4Dense;
        default:
            return F::H8Dense;
    }
}

template <class Shape>
inline bool QueryShape(const Shape& s)
{
    return s.GetDimNum() == 4 && s.GetDim(0) == 1 && s.GetDim(1) >= 1 && s.GetDim(1) <= 131072 &&
           (s.GetDim(2) == 4 || s.GetDim(2) == 8) && s.GetDim(3) == 128;
}

template <class Shape>
inline bool DataShape(const Shape& s, size_t index, int64_t tokens, int64_t heads)
{
    if (index < 4 || index == 7) {
        return s.GetDimNum() == 4 && s.GetDim(0) == 1 && s.GetDim(1) == tokens && s.GetDim(2) == heads &&
               s.GetDim(3) == 128;
    }
    if (index == 4) {
        return s.GetDimNum() == 3 && s.GetDim(0) == 1 && s.GetDim(1) == tokens && s.GetDim(2) == heads;
    }
    return s.GetDimNum() == 1 && s.GetDim(0) == (index == 5 ? heads : heads * 128);
}

inline bool PackedScalars(float scale, float lower, float epsilon)
{
    return std::isfinite(scale) && std::isfinite(lower) && std::isfinite(epsilon) && scale == Scale &&
           lower >= LowerMin && lower < 0.0F && epsilon == Epsilon;
}
}  // namespace FiGlmFlashKdaContract
