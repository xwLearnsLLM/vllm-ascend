// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Expand the shared Cube stage with the direct or adaptive policy.
#define IRS_PAGE_DMA_STAGES 0
#include "resident_cube_stages.inc"
#undef IRS_PAGE_DMA_STAGES

#define IRS_PAGE_DMA_STAGES 0
#include "resident_vector_stages.inc"
#undef IRS_PAGE_DMA_STAGES
