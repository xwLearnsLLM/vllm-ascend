// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Portions adapted from DeepGEMM-Ascend csrc/utils/math.hpp.

#pragma once

namespace flashinfer::deepseek {

constexpr auto ceil_div(auto a, auto b)
{
    return (a + b - 1) / b;
}

constexpr auto align(auto a, auto b)
{
    return ceil_div(a, b) * b;
}

}  // namespace flashinfer::deepseek
