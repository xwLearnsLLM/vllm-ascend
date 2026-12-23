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
 * \file mega_mhc_deep_gemm_tiling.cpp
 * \brief Host tiling of mHC (DeepGEMM) for arch35 (Ascend950 with 28, 32 or 36 Cube cores)
 *
 * Steps: platform -> shapes and data types -> the constants of the layer -> the compiled variant
 * for the Cube core count, the token count and the hidden size (tiling key) -> workspace -> tiling
 * data.
 *
 * The block sizes of the kernel depend on the Cube core count, the token count and the hidden size.
 * The plan of DeepGEMM chooses them; for this operator they are compiled in advance for the Cube
 * core counts kAicCoresList, for every token count up to kMaxTokens and for the hidden sizes
 * kHiddenSizes, and the table mega_mhc_deep_gemm_variants.h says
 * which compiled variant serves a token count at a hidden size on a device. The
 * table is generated from that plan (tools/gen_mega_mhc_deep_gemm_variants.cpp), so a call runs
 * the kernel configuration that the DeepGEMM launcher would choose. Only static shapes are
 * accepted: the extents of a call have to be known here.
 */

#include <cstdint>
#include <cstring>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "mega_mhc_deep_gemm_variants.h"
#include "../../op_kernel/arch35/mega_mhc_deep_gemm_tiling_data.h"
#include "../../op_kernel/arch35/mega_mhc_deep_gemm_tiling_key.h"

namespace optiling {

namespace {

namespace Mhc = ::mega_mhc_deep_gemm;

constexpr uint32_t ROUTES = 4U;     // residual streams
constexpr uint32_t MIX_ROWS = 24U;  // rows of the projection: 4 pre, 4 post, 16 comb

// Indexes of the attributes, in the order in which the operator definition declares them
constexpr size_t ATTR_SINKHORN_ITERS = 0U;
constexpr size_t ATTR_RMSNORM_EPS = 1U;
constexpr size_t ATTR_HC_NORM_EPS = 2U;
constexpr size_t ATTR_HC_PRE_EPS = 3U;
constexpr size_t ATTR_HC_POST_SCALE = 4U;
constexpr size_t ATTR_SINKHORN_EPS = 5U;
constexpr size_t ATTR_RMSNORM_SCALE = 6U;
constexpr size_t ATTR_Y_SF_LAYOUT = 7U;
constexpr size_t ATTR_Y_BF16 = 8U;
constexpr size_t ATTR_Y_FP8 = 9U;

// Input indexes, in the order of the operator definition
constexpr size_t IDX_X = 0U;
constexpr size_t IDX_RESIDUAL = 1U;
constexpr size_t IDX_PREVIOUS_MIX = 2U;
constexpr size_t IDX_POST_MIX = 3U;
constexpr size_t IDX_COMB_RES_MIX = 4U;
constexpr size_t IDX_FN = 5U;
constexpr size_t IDX_MIX_SCALES = 6U;
constexpr size_t IDX_MIX_BASES = 7U;
constexpr size_t IDX_RMSNORM_WEIGHT = 8U;

ge::graphStatus ReadShape(gert::TilingContext* context, size_t index, size_t rank, const char* name, int64_t* dims)
{
    auto shapePtr = context->GetInputShape(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
    const gert::Shape& shape = shapePtr->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != rank,
                OP_LOGE(context, "%s must have rank %zu, got %zu", name, rank, shape.GetDimNum()),
                return ge::GRAPH_FAILED);
    for (size_t i = 0U; i < rank; ++i) {
        dims[i] = shape.GetDim(i);
        OP_CHECK_IF(dims[i] < 0,
                    OP_LOGE(context, "%s dim[%zu] is %ld; only static shapes are supported", name, i, dims[i]),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtype(gert::TilingContext* context, size_t index, ge::DataType expect, const char* name)
{
    auto desc = context->GetInputDesc(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_IF(desc->GetDataType() != expect,
                OP_LOGE(context, "%s must have data type %d, got %d", name, static_cast<int>(expect),
                        static_cast<int>(desc->GetDataType())),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// The kernel addresses every tensor as dense row-major memory, so a non-contiguous tensor would be read
// or written at the wrong addresses. A null stride, or one without dimensions, describes a tensor that
// carries no non-contiguous information and is taken as contiguous.
ge::graphStatus CheckContiguous(gert::TilingContext* context, bool isInput, size_t index, const char* name)
{
    const gert::StorageShape* shape = isInput ? context->GetInputShape(index) : context->GetOutputShape(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const gert::Stride* strides = isInput ? context->GetInputStride(index) : context->GetOutputStride(index);
    const gert::Shape& dims = shape->GetStorageShape();
    const size_t rank = dims.GetDimNum();
    const size_t strideNum = strides == nullptr ? 0U : strides->GetDimNum();
    bool contiguous = strideNum == 0U || strideNum == rank;
    int64_t expected = 1;
    for (size_t i = rank; strideNum == rank && contiguous && i-- > 0;) {
        // A dimension of extent one may carry any stride
        const int64_t dim = dims.GetDim(i);
        contiguous = dim == 1 || strides->GetStride(i) == expected;
        expected *= dim;
    }
    OP_CHECK_IF(!contiguous,
                OP_LOGE(context, "%s must be contiguous: the kernel reads and writes dense row-major memory", name),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingMegaMhcDeepGemm(gert::TilingContext* context)
{
    // ---------------- 1. Platform ----------------
    // The kernel variants are compiled for one core count; the kernel needs one block per Cube core
    // and both Vector sub-blocks of each block
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(!Mhc::IsCompiledCores(aicNum) || aivNum != 2U * aicNum,
                OP_LOGE(context,
                        "not supported on this device: the kernel variants are compiled for 28, 32 or 36 Cube "
                        "cores with twice as many Vector cores, the device reports %u and %u",
                        aicNum, aivNum),
                return ge::GRAPH_FAILED);

    // ---------------- 2. Shapes and data types ----------------
    int64_t xDims[2] = {0, 0};
    int64_t residualDims[3] = {0, 0, 0};
    int64_t previousMixDims[2] = {0, 0};
    int64_t postMixDims[3] = {0, 0, 0};
    int64_t combDims[3] = {0, 0, 0};
    int64_t fnDims[2] = {0, 0};
    int64_t scaleDims[1] = {0};
    int64_t baseDims[1] = {0};
    int64_t weightDims[1] = {0};
    OP_CHECK_IF(ReadShape(context, IDX_X, 2U, "x", xDims) != ge::GRAPH_SUCCESS, OP_LOGE(context, "x shape"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_RESIDUAL, 3U, "residual", residualDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "residual shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_PREVIOUS_MIX, 2U, "previous_mix", previousMixDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "previous_mix shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_POST_MIX, 3U, "post_mix", postMixDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "post_mix shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_COMB_RES_MIX, 3U, "comb_res_mix", combDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "comb_res_mix shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_FN, 2U, "fn", fnDims) != ge::GRAPH_SUCCESS, OP_LOGE(context, "fn shape"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_MIX_SCALES, 1U, "mix_scales", scaleDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "mix_scales shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_MIX_BASES, 1U, "mix_bases", baseDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "mix_bases shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShape(context, IDX_RMSNORM_WEIGHT, 1U, "rmsnorm_weight", weightDims) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "rmsnorm_weight shape"), return ge::GRAPH_FAILED);

    const int64_t tokens = xDims[0];
    const int64_t hidden = xDims[1];
    OP_CHECK_IF(hidden < 1 || hidden > 0x7FFFFFFFL || !Mhc::IsCompiledHidden(static_cast<uint32_t>(hidden)),
                OP_LOGE(context,
                        "hidden must be a multiple of %u from %u to %u, got %ld: the kernel variants are compiled "
                        "for these hidden sizes",
                        Mhc::kHiddenSizes[1] - Mhc::kHiddenSizes[0], Mhc::kHiddenSizes[0],
                        Mhc::kHiddenSizes[Mhc::kNumHiddenSizes - 1], hidden),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tokens < 1, OP_LOGE(context, "tokens must be at least 1, got %ld", tokens), return ge::GRAPH_FAILED);
    OP_CHECK_IF(tokens > Mhc::kMaxTokens,
                OP_LOGE(context, "tokens must be at most %u, got %ld", Mhc::kMaxTokens, tokens),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(residualDims[0] != tokens || residualDims[1] != ROUTES || residualDims[2] != hidden,
                OP_LOGE(context, "residual must have shape [tokens, %u, hidden] = [%ld, %u, %ld]", ROUTES, tokens,
                        ROUTES, hidden),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(previousMixDims[0] != tokens || previousMixDims[1] != ROUTES,
                OP_LOGE(context, "previous_mix must have shape [tokens, %u]", ROUTES), return ge::GRAPH_FAILED);
    OP_CHECK_IF(postMixDims[0] != tokens || postMixDims[1] != ROUTES || postMixDims[2] != 1,
                OP_LOGE(context, "post_mix must have shape [tokens, %u, 1]", ROUTES), return ge::GRAPH_FAILED);
    OP_CHECK_IF(combDims[0] != tokens || combDims[1] != ROUTES || combDims[2] != ROUTES,
                OP_LOGE(context, "comb_res_mix must have shape [tokens, %u, %u]", ROUTES, ROUTES),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(fnDims[0] != MIX_ROWS || fnDims[1] != ROUTES * hidden,
                OP_LOGE(context, "fn must have shape [%u, %ld]", MIX_ROWS, ROUTES * hidden), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleDims[0] != 3, OP_LOGE(context, "mix_scales must have shape [3]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(baseDims[0] != MIX_ROWS, OP_LOGE(context, "mix_bases must have shape [%u]", MIX_ROWS),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightDims[0] != hidden, OP_LOGE(context, "rmsnorm_weight must have shape [hidden]"),
                return ge::GRAPH_FAILED);

    struct InputDtype {
        size_t index;
        ge::DataType dtype;
        const char* name;
    };
    const InputDtype inputDtypes[] = {
        {IDX_X, ge::DT_BF16, "x"},
        {IDX_RESIDUAL, ge::DT_BF16, "residual"},
        {IDX_PREVIOUS_MIX, ge::DT_FLOAT, "previous_mix"},
        {IDX_POST_MIX, ge::DT_FLOAT, "post_mix"},
        {IDX_COMB_RES_MIX, ge::DT_FLOAT, "comb_res_mix"},
        {IDX_FN, ge::DT_FLOAT, "fn"},
        {IDX_MIX_SCALES, ge::DT_FLOAT, "mix_scales"},
        {IDX_MIX_BASES, ge::DT_FLOAT, "mix_bases"},
        {IDX_RMSNORM_WEIGHT, ge::DT_BF16, "rmsnorm_weight"},
    };
    for (size_t i = 0U; i < sizeof(inputDtypes) / sizeof(inputDtypes[0]); ++i) {
        OP_CHECK_IF(
            CheckDtype(context, inputDtypes[i].index, inputDtypes[i].dtype, inputDtypes[i].name) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "input data type of %s", inputDtypes[i].name), return ge::GRAPH_FAILED);
    }

    // Every tensor is read or written as dense row-major memory; the framework reports a non-contiguous
    // tensor only when the kernel is launched, so it is rejected here with the name of the tensor
    const char* tensorNames[] = {
        "x",         "residual",       "previous_mix", "post_mix",     "comb_res_mix",     "fn", "mix_scales",
        "mix_bases", "rmsnorm_weight", "new_residual", "new_post_mix", "new_comb_res_mix", "y",  "new_previous_mix"};
    for (size_t i = 0U; i < 9U; ++i) {
        OP_CHECK_IF(CheckContiguous(context, true, i, tensorNames[i]) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "input %s is not contiguous", tensorNames[i]), return ge::GRAPH_FAILED);
    }
    for (size_t i = 0U; i < 5U; ++i) {
        OP_CHECK_IF(CheckContiguous(context, false, i, tensorNames[9U + i]) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "output %s is not contiguous", tensorNames[9U + i]), return ge::GRAPH_FAILED);
    }

    // ---------------- 3. The constants of the layer ----------------
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* sinkhornIters = attrs->GetAttrPointer<int64_t>(ATTR_SINKHORN_ITERS);
    const float* rmsnormEps = attrs->GetAttrPointer<float>(ATTR_RMSNORM_EPS);
    const float* hcNormEps = attrs->GetAttrPointer<float>(ATTR_HC_NORM_EPS);
    const float* hcPreEps = attrs->GetAttrPointer<float>(ATTR_HC_PRE_EPS);
    const float* hcPostScale = attrs->GetAttrPointer<float>(ATTR_HC_POST_SCALE);
    const float* sinkhornEps = attrs->GetAttrPointer<float>(ATTR_SINKHORN_EPS);
    const float* rmsnormScale = attrs->GetAttrPointer<float>(ATTR_RMSNORM_SCALE);
    const char* ySfLayout = attrs->GetAttrPointer<char>(ATTR_Y_SF_LAYOUT);
    const bool* yBf16 = attrs->GetAttrPointer<bool>(ATTR_Y_BF16);
    const bool* yFp8 = attrs->GetAttrPointer<bool>(ATTR_Y_FP8);
    OP_CHECK_IF(sinkhornIters == NULL || rmsnormEps == NULL || hcNormEps == NULL || hcPreEps == NULL ||
                    hcPostScale == NULL || sinkhornEps == NULL || rmsnormScale == NULL || ySfLayout == NULL ||
                    yBf16 == NULL || yFp8 == NULL,
                OP_LOGE(context, "an attribute pointer is null"), return ge::GRAPH_FAILED);
    // The operator package stores the scale factors of the FP8 output row-major, the layout of
    // y_routed_sf in DeepGEMM; the column-major layout is compiled at run time by the operator entry
    OP_CHECK_IF(std::strcmp(ySfLayout, "row") != 0,
                OP_LOGE(context,
                        "the operator package stores the scale factors with ySfLayout 'row' only, got '%s'; "
                        "the column-major layout needs the kernel compiled at run time",
                        ySfLayout),
                return ge::GRAPH_FAILED);
    // The operator package always stores y as BF16; skipping its final store is compiled at run time
    OP_CHECK_IF(*yBf16 == false,
                OP_LOGE(context,
                        "the operator package always stores y as BF16: yBf16 must be true; "
                        "skipping the final store of y needs the kernel compiled at run time"),
                return ge::GRAPH_FAILED);
    // The operator package always stores the FP8 output with its scale factors; skipping them is
    // compiled at run time
    OP_CHECK_IF(*yFp8 == false,
                OP_LOGE(context,
                        "the operator package always stores the FP8 output and its scale factors: yFp8 must be "
                        "true; skipping them needs the kernel compiled at run time"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*sinkhornIters < 1, OP_LOGE(context, "sinkhorn_iters must be at least 1, got %ld", *sinkhornIters),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!(*rmsnormEps > 0.0f) || !(*hcNormEps > 0.0f) || !(*hcPreEps > 0.0f) || !(*sinkhornEps > 0.0f),
                OP_LOGE(context, "rmsnorm_eps, hc_norm_eps, hc_pre_eps and sinkhorn_eps must be greater than 0"),
                return ge::GRAPH_FAILED);

    // ---------------- 4. The compiled variant for the Cube core count, the token count and the
    // hidden size ----------------
    const uint32_t numTokens = static_cast<uint32_t>(tokens);
    const uint32_t numHidden = static_cast<uint32_t>(hidden);
    const uint32_t variant = Mhc::VariantForTokens(numTokens, numHidden, aicNum);
    OP_CHECK_IF(variant >= Mhc::kNumKernelVariants,
                OP_LOGE(context, "no compiled kernel variant for %u tokens at the hidden size %u on %u Cube cores",
                        numTokens, numHidden, aicNum),
                return ge::GRAPH_FAILED);
    const Mhc::KernelVariant& kernel = Mhc::kKernelVariants[variant];

    // ---------------- 5. Workspace: the partial sums of the Cube cores, in FP32 ----------------
    // The layout is the one of the kernel (MegaHCWorkspaceLayout of DeepGEMM with 24 columns):
    // per block of 64 tokens and K split, 24 values per row for the Prenorm partials and one
    // value per row for each of the two square sums.
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    const uint32_t numKSplits = kernel.aic_cores / kernel.lanes_per_split;
    const uint64_t rows = ((static_cast<uint64_t>(numTokens) + 63U) / 64U) * numKSplits * 64U;
    const uint64_t kernelWorkspaceBytes = (rows * MIX_ROWS + 2U * rows) * sizeof(float);
    // The system workspace comes first; the kernel receives the pointer of its own part
    workspaces[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) + kernelWorkspaceBytes;

    // ---------------- 6. Tiling data and launch ----------------
    MegaMhcDeepGemmTilingData data = {};
    data.tokens = numTokens;
    data.hidden = static_cast<uint32_t>(hidden);
    data.rmsnormEps = *rmsnormEps;
    data.hcNormEps = *hcNormEps;
    data.hcPreEps = *hcPreEps;
    data.hcPostScale = *hcPostScale;
    data.sinkhornEps = *sinkhornEps;
    data.sinkhornIters = static_cast<uint32_t>(*sinkhornIters);
    data.rmsnormScale = *rmsnormScale;
    data.sfRowMajor = 1U;

    // The blocks synchronize with each other through the flags of the Cube/Vector cores, so every
    // block has to be running at the same time (batch scheduling), also when another stream
    // occupies cores
    // y_sf holds the scale factors of every token: one row per token
    auto ySfShape = context->GetOutputShape(6U);
    OP_CHECK_NULL_WITH_CONTEXT(context, ySfShape);
    OP_CHECK_IF(ySfShape->GetStorageShape().GetDimNum() != 2U || ySfShape->GetStorageShape().GetDim(0) != tokens ||
                    ySfShape->GetStorageShape().GetDim(1) != hidden / 64,
                OP_LOGE(context, "y_sf must have shape [%ld, %ld]", tokens, hidden / 64), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetScheduleMode(1) failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetBlockDim(aicNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetBlockDim(%u) failed", aicNum),
                return ge::GRAPH_FAILED);
    ASCENDC_TPL_SEL_PARAM(context, variant);

    auto tiling = context->GetTilingData<MegaMhcDeepGemmTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = data;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

struct MegaMhcDeepGemmCompileInfo {};  // has to be defined: graph mode depends on it

static ge::graphStatus TilingParseForMegaMhcDeepGemm(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

FI_IMPL_TILING(FI_PACKAGE_OP_TYPE)
    .Tiling(TilingMegaMhcDeepGemm)
    .TilingParse<MegaMhcDeepGemmCompileInfo>(TilingParseForMegaMhcDeepGemm);

}  // namespace optiling
