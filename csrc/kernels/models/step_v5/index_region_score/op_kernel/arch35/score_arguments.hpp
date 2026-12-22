// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#ifndef FLASHINFER_IRS_SCORE_ARGUMENTS_HPP
#define FLASHINFER_IRS_SCORE_ARGUMENTS_HPP

namespace IndexerRegionScorePaged {

// Scalar arguments are unpacked at the original isolated device call boundaries.
struct ScoreArguments {
    using Address = GM_ADDR;
    Address query, weights, keySummary, actualKvLengths;
    Address blockTable, cuSeqLens, output, selectedRegionIds;
    Address gbsaIdx, workspace, tiling;
    AscendC::TPipe* pipe;
};

}  // namespace IndexerRegionScorePaged

#endif
