// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Portions adapted from DeepGEMM-Ascend csrc/utils/math.hpp.

#pragma once

namespace flashinfer::deepseek {

template <typename A, typename B>
constexpr auto ceil_div(A a, B b)
{
    return (a + b - 1) / b;
}

template <typename A, typename B>
constexpr auto align(A a, B b)
{
    return ceil_div(a, b) * b;
}

}  // namespace flashinfer::deepseek
