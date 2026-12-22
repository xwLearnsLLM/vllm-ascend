// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef INDEXER_REGION_SCORE_BLOCK_TOPK_HPP
#define INDEXER_REGION_SCORE_BLOCK_TOPK_HPP

#include <cstdint>
#include "kernel_operator.h"
#include "sync/subblock_barrier.hpp"
#include "../detail/topk_selection.hpp"

namespace IndexerRegionScore::Block {

// Bit fields shared by the IRS TopK tiling and device dispatch.
inline constexpr uint32_t kSelectionKeepMask = 0xffffU;

template <class Tiling>
struct TopKArguments {
    GM_ADDR output;
    GM_ADDR actualKvLengths;
    GM_ADDR cuSeqLens;
    GM_ADDR counts;
    const Tiling& tiling;
    AscendC::TPipe* pipe;
    GM_ADDR gbsaIdx;
    GM_ADDR requestPlan = nullptr;

    __aicore__ inline uint32_t TopK() const
    {
        return tiling.selectionConfig & kSelectionKeepMask;
    }
};

template <class SelectionPolicy>
struct BlockTopK {
    template <class Tiling>
    __aicore__ __attribute__((noinline)) static void RunCubeScoreBarrier(const Tiling& tiling)
    {
        using Sync = SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy;
        Sync::GlobalBarrier();
    }

    template <class Tiling>
    __aicore__ __attribute__((noinline)) static void RunVectorSelection(GM_ADDR output, GM_ADDR actualKvLengths,
                                                                        GM_ADDR cuSeqLens, GM_ADDR ids, GM_ADDR gbsaIdx,
                                                                        const Tiling& tiling, AscendC::TPipe* pipe,
                                                                        GM_ADDR requestPlan = nullptr)
    {
        Run(output, actualKvLengths, cuSeqLens, ids, gbsaIdx, tiling, pipe, requestPlan);
    }

    template <class Tiling>
    __aicore__ static inline void Run(GM_ADDR output, GM_ADDR actualKvLengths, GM_ADDR cuSeqLens,
                                      GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, const Tiling& tiling,
                                      AscendC::TPipe* pipe, GM_ADDR requestPlan = nullptr)
    {
        SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy::GlobalBarrier();
        if ASCEND_IS_AIV {
            pipe->Reset();
            SelectionPolicy::Select(TopKArguments<Tiling>{output, actualKvLengths, cuSeqLens, selectedRegionIds, tiling,
                                                          pipe, gbsaIdx, requestPlan});
        }
    }
};

}  // namespace IndexerRegionScore::Block

namespace IndexerRegionScorePaged {
struct FusedTopKPolicy {
    template <class Arguments>
    __aicore__ static inline void Select(const Arguments& arguments)
    {
        IndexerRegionScore::FusedSelect::Run(arguments);
    }
};

using FusedTopKStrategy = IndexerRegionScore::Block::BlockTopK<FusedTopKPolicy>;

}  // namespace IndexerRegionScorePaged

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && \
    defined(DT_BF16) && ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
namespace IndexerRegionScorePaged {
struct IdCompactBatchTopKPolicy {
    template <class Arguments>
    __aicore__ static inline void Select(const Arguments& arguments)
    {
        IndexerRegionScore::FusedSelect::RunIdCompactBatch(arguments);
    }
};

using IdCompactBatchTopKStrategy = IndexerRegionScore::Block::BlockTopK<IdCompactBatchTopKPolicy>;
using Native512TopKStrategy = IdCompactBatchTopKStrategy;

}  // namespace IndexerRegionScorePaged

#endif

#endif
