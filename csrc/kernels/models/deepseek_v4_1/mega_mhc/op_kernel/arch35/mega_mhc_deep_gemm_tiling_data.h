/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_deep_gemm_tiling_data.h
 * \brief TilingData of mHC (DeepGEMM) for arch35
 *
 * The values the kernel takes at run time. What depends on the token count only (block sizes,
 * core geometry) is compiled into the kernel of the selected tiling key.
 *
 * One plain definition is shared by the host tiling, which fills it, and the kernel entry, which
 * reads it. The structure is not registered through the tiling data macros of CANN, so that the
 * build does not generate a second definition of it.
 */

#ifndef _MEGA_MHC_DEEP_GEMM_TILING_DATA_H_
#define _MEGA_MHC_DEEP_GEMM_TILING_DATA_H_

#include <cstdint>

namespace optiling {

struct MegaMhcDeepGemmTilingData {
    uint32_t tokens;         // rows of x
    uint32_t hidden;         // columns of x
    float rmsnormEps;        // epsilon of the RMSNorm that produces y
    float hcNormEps;         // epsilon of the RMS statistic of the projection input
    float hcPreEps;          // value added to the pre gate
    float hcPostScale;       // factor of the post gate
    float sinkhornEps;       // epsilon of the Sinkhorn normalizations
    uint32_t sinkhornIters;  // Sinkhorn iterations of the combination gate
    float rmsnormScale;      // factor of the RMSNorm weight in y
    uint32_t sfRowMajor;     // the scale factors of y are row-major (1) or column-major (0)
};

}  // namespace optiling

#endif  // _MEGA_MHC_DEEP_GEMM_TILING_DATA_H_
