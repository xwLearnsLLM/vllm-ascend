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

// DeepGEMM-Ascend fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7: deep_gemm/include/deep_gemm/scheduler/mega_gate.hpp
#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_gate::sched {

// Multiwave launches interleave K splits so complete token rows can be consumed early.
struct Scheduler {
    uint32_t num_tokens, SHAPE_N, BLOCK_M, BLOCK_N, kNumKSplits;
    bool kPipeline;
    const uint32_t kNumNBlocks = aligned(SHAPE_N, BLOCK_N) / BLOCK_N;
    const uint32_t kGroupM = kPipeline ? 1 : 4;
    const uint32_t kNumTasksPerGroup = kGroupM * kNumNBlocks * kNumKSplits;

    const uint32_t num_m_blocks = aligned(num_tokens, BLOCK_M) / BLOCK_M;
    const uint32_t num_tasks = num_m_blocks * kNumNBlocks * kNumKSplits;

    __aicore__ void get_task(uint32_t task_idx, uint32_t& m_block_idx, uint32_t& n_block_idx,
                             uint32_t& k_split_idx) const
    {
        const uint32_t num_blocks = num_m_blocks * kNumNBlocks;
        k_split_idx = kPipeline ? task_idx % kNumKSplits : task_idx / num_blocks;
        const uint32_t block_idx = kPipeline ? task_idx / kNumKSplits : task_idx % num_blocks;

        const uint32_t tail_m_start = num_m_blocks / kGroupM * kGroupM;
        const uint32_t tail_start = tail_m_start * kNumNBlocks;
        if (block_idx >= tail_start) {
            m_block_idx = tail_m_start + (block_idx - tail_start) / kNumNBlocks;
            n_block_idx = (block_idx - tail_start) % kNumNBlocks;
            return;
        }

        // At most one N group fits: N <= 512, BLOCK_N >= 16, and a single wave has <= 32 tasks.
        const uint32_t group_idx = block_idx / (kGroupM * kNumNBlocks);
        const uint32_t local_idx = block_idx % (kGroupM * kNumNBlocks);
        const uint32_t m_idx_in_group = local_idx % kGroupM;
        m_block_idx = group_idx * kGroupM + m_idx_in_group;
        n_block_idx = local_idx / kGroupM;
        if (kNumNBlocks == 32 / kGroupM) n_block_idx ^= m_idx_in_group;
    }

    __aicore__ uint32_t get_num_published_tokens(uint32_t num_completed_tasks) const
    {
        const uint32_t num_published_tokens = num_completed_tasks / kNumTasksPerGroup * kGroupM * BLOCK_M;
        return num_published_tokens < num_tokens ? num_published_tokens : num_tokens;
    }
};

}  // namespace deep_gemm::mega_gate::sched
