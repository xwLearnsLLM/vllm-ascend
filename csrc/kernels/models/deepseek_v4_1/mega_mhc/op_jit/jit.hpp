/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host side of the JIT tool chain for the mHC kernel: the runtime of DeepJIT for Ascend and the way the
// DeepGEMM launcher hands the arguments to the kernel.

#pragma once

#include <array>
#include <cstring>
#include <type_traits>

#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_gemm/common.hpp>

namespace deep_gemm {

using AscendJIT = deep_jit::Runtime<deep_jit::Ascend>;

// The DeepGEMM launcher replicates the compact kernel arguments over kNumArgCopies slices, and the
// kernel reads the slice of its own core (get_replicated_args in the kernel headers): the cores then do
// not all load the same cache lines at the start of the kernel.
template <typename KernelPtr, typename Args>
inline void launch_replicated(AscendJIT& jit, const KernelPtr& kernel, const deep_jit::ascend::LaunchOptions& options,
                              const Args& args)
{
    static_assert(std::is_trivially_copyable_v<Args> && sizeof(Args) <= kArgCopyStrideBytes &&
                  alignof(Args) <= kArgCopyStrideBytes);
    struct alignas(kArgCopyStrideBytes) Slot {
        uint8_t bytes[kArgCopyStrideBytes];
    };
    Slot slot{};
    std::memcpy(slot.bytes, &args, sizeof(args));
    std::array<Slot, kNumArgCopies> replicated;
    replicated.fill(slot);
    jit.launch(kernel, options, replicated);
}

}  // namespace deep_gemm
