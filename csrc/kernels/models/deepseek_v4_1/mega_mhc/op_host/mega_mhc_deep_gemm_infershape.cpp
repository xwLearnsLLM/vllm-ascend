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
 * \file mega_mhc_deep_gemm_infershape.cpp
 * \brief Shape and data type inference of FiMegaMhcDeepGemm
 *
 * Every output has the shape of one input: new_residual of residual, new_post_mix of post_mix,
 * new_comb_res_mix of comb_res_mix, y of x and new_previous_mix of previous_mix. Known dimensions
 * are checked against each other; unknown dimensions are rejected, because the kernel variants
 * are compiled for fixed hidden sizes and the shapes have to be known at tiling time.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "fi_host_checks.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t IDX_X = 0U;
constexpr size_t IDX_RESIDUAL = 1U;
constexpr size_t IDX_PREVIOUS_MIX = 2U;
constexpr size_t IDX_POST_MIX = 3U;
constexpr size_t IDX_COMB_RES_MIX = 4U;
constexpr size_t IDX_FN = 5U;
constexpr size_t IDX_MIX_SCALES = 6U;
constexpr size_t IDX_MIX_BASES = 7U;
constexpr size_t IDX_RMSNORM_WEIGHT = 8U;

constexpr size_t OUT_NEW_RESIDUAL = 0U;
constexpr size_t OUT_NEW_POST_MIX = 1U;
constexpr size_t OUT_NEW_COMB_RES_MIX = 2U;
constexpr size_t OUT_Y = 3U;
constexpr size_t OUT_NEW_PREVIOUS_MIX = 4U;
constexpr size_t OUT_Y_FP8 = 5U;
constexpr size_t OUT_Y_SF = 6U;

constexpr int64_t ROUTES = 4;
constexpr int64_t MIX_ROWS = 24;

ge::graphStatus CopyInputShape(gert::InferShapeContext* context, size_t inputIndex, size_t outputIndex)
{
    const gert::Shape* inputShape = context->GetInputShape(inputIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    gert::Shape* outputShape = context->GetOutputShape(outputIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus InferShape4MegaMhcDeepGemm(gert::InferShapeContext* context)
{
    const gert::Shape* shapes[] = {context->GetInputShape(IDX_X),
                                   context->GetInputShape(IDX_RESIDUAL),
                                   context->GetInputShape(IDX_PREVIOUS_MIX),
                                   context->GetInputShape(IDX_POST_MIX),
                                   context->GetInputShape(IDX_COMB_RES_MIX),
                                   context->GetInputShape(IDX_FN),
                                   context->GetInputShape(IDX_MIX_SCALES),
                                   context->GetInputShape(IDX_MIX_BASES),
                                   context->GetInputShape(IDX_RMSNORM_WEIGHT)};
    for (const gert::Shape* shape : shapes) {
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    }

    const gert::Shape* xShape = shapes[IDX_X];
    const gert::Shape* residualShape = shapes[IDX_RESIDUAL];
    const gert::Shape* previousMixShape = shapes[IDX_PREVIOUS_MIX];
    const gert::Shape* postMixShape = shapes[IDX_POST_MIX];
    const gert::Shape* combShape = shapes[IDX_COMB_RES_MIX];
    const gert::Shape* fnShape = shapes[IDX_FN];
    const gert::Shape* scaleShape = shapes[IDX_MIX_SCALES];
    const gert::Shape* baseShape = shapes[IDX_MIX_BASES];
    const gert::Shape* weightShape = shapes[IDX_RMSNORM_WEIGHT];

    // Ranks are checked when they are known; the tiling repeats every check
    if (xShape->GetDimNum() != 0U) {
        OP_CHECK_IF(xShape->GetDimNum() != 2U,
                    OP_LOGE(context, "x must have rank 2 [tokens, hidden], got %zu", xShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (residualShape->GetDimNum() != 0U) {
        OP_CHECK_IF(
            residualShape->GetDimNum() != 3U,
            OP_LOGE(context, "residual must have rank 3 [tokens, 4, hidden], got %zu", residualShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (previousMixShape->GetDimNum() != 0U) {
        OP_CHECK_IF(
            previousMixShape->GetDimNum() != 2U,
            OP_LOGE(context, "previous_mix must have rank 2 [tokens, 4], got %zu", previousMixShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (postMixShape->GetDimNum() != 0U) {
        OP_CHECK_IF(postMixShape->GetDimNum() != 3U,
                    OP_LOGE(context, "post_mix must have rank 3 [tokens, 4, 1], got %zu", postMixShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (combShape->GetDimNum() != 0U) {
        OP_CHECK_IF(combShape->GetDimNum() != 3U,
                    OP_LOGE(context, "comb_res_mix must have rank 3 [tokens, 4, 4], got %zu", combShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (fnShape->GetDimNum() != 0U) {
        OP_CHECK_IF(fnShape->GetDimNum() != 2U,
                    OP_LOGE(context, "fn must have rank 2 [24, 4*hidden], got %zu", fnShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (scaleShape->GetDimNum() != 0U) {
        OP_CHECK_IF(scaleShape->GetDimNum() != 1U,
                    OP_LOGE(context, "mix_scales must have rank 1, got %zu", scaleShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (baseShape->GetDimNum() != 0U) {
        OP_CHECK_IF(baseShape->GetDimNum() != 1U,
                    OP_LOGE(context, "mix_bases must have rank 1, got %zu", baseShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (weightShape->GetDimNum() != 0U) {
        OP_CHECK_IF(weightShape->GetDimNum() != 1U,
                    OP_LOGE(context, "rmsnorm_weight must have rank 1, got %zu", weightShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }

    // Known dimensions must agree; the kernel variants are compiled for static shapes
    if (xShape->GetDimNum() == 2U) {
        const int64_t tokens = xShape->GetDim(0);
        const int64_t hidden = xShape->GetDim(1);
        OP_CHECK_IF(tokens < 0 || hidden < 0,
                    OP_LOGE(context, "x must have known dimensions [tokens, hidden], got [%ld, %ld]", tokens, hidden),
                    return ge::GRAPH_FAILED);
        if (residualShape->GetDimNum() == 3U) {
            OP_CHECK_IF(residualShape->GetDim(0) != tokens || residualShape->GetDim(1) != ROUTES ||
                            residualShape->GetDim(2) != hidden,
                        OP_LOGE(context, "residual must have shape [%ld, %ld, %ld]", tokens, ROUTES, hidden),
                        return ge::GRAPH_FAILED);
        }
        if (previousMixShape->GetDimNum() == 2U) {
            OP_CHECK_IF(previousMixShape->GetDim(0) != tokens || previousMixShape->GetDim(1) != ROUTES,
                        OP_LOGE(context, "previous_mix must have shape [%ld, %ld]", tokens, ROUTES),
                        return ge::GRAPH_FAILED);
        }
        if (postMixShape->GetDimNum() == 3U) {
            OP_CHECK_IF(
                postMixShape->GetDim(0) != tokens || postMixShape->GetDim(1) != ROUTES || postMixShape->GetDim(2) != 1,
                OP_LOGE(context, "post_mix must have shape [%ld, %ld, 1]", tokens, ROUTES), return ge::GRAPH_FAILED);
        }
        if (combShape->GetDimNum() == 3U) {
            OP_CHECK_IF(
                combShape->GetDim(0) != tokens || combShape->GetDim(1) != ROUTES || combShape->GetDim(2) != ROUTES,
                OP_LOGE(context, "comb_res_mix must have shape [%ld, %ld, %ld]", tokens, ROUTES, ROUTES),
                return ge::GRAPH_FAILED);
        }
        if (fnShape->GetDimNum() == 2U) {
            OP_CHECK_IF(fnShape->GetDim(0) != MIX_ROWS || fnShape->GetDim(1) != ROUTES * hidden,
                        OP_LOGE(context, "fn must have shape [%ld, %ld]", MIX_ROWS, ROUTES * hidden),
                        return ge::GRAPH_FAILED);
        }
        if (weightShape->GetDimNum() == 1U) {
            OP_CHECK_IF(weightShape->GetDim(0) != hidden,
                        OP_LOGE(context, "rmsnorm_weight must have shape [%ld]", hidden), return ge::GRAPH_FAILED);
        }
    }
    if (scaleShape->GetDimNum() == 1U && scaleShape->GetDim(0) >= 0) {
        OP_CHECK_IF(scaleShape->GetDim(0) != 3, OP_LOGE(context, "mix_scales must have shape [3]"),
                    return ge::GRAPH_FAILED);
    }
    if (baseShape->GetDimNum() == 1U && baseShape->GetDim(0) >= 0) {
        OP_CHECK_IF(baseShape->GetDim(0) != MIX_ROWS, OP_LOGE(context, "mix_bases must have shape [24]"),
                    return ge::GRAPH_FAILED);
    }

    const size_t outputsOf[] = {IDX_RESIDUAL, IDX_POST_MIX, IDX_COMB_RES_MIX, IDX_X, IDX_PREVIOUS_MIX};
    for (size_t i = 0U; i < sizeof(outputsOf) / sizeof(outputsOf[0]); ++i) {
        OP_CHECK_IF(CopyInputShape(context, outputsOf[i], i) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "output %zu shape", i), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(CopyInputShape(context, IDX_X, OUT_Y_FP8) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "output %zu shape", OUT_Y_FP8), return ge::GRAPH_FAILED);
    // y_sf holds one int16 per 64 hidden elements of a token, one row per token
    gert::Shape* ySfShape = context->GetOutputShape(OUT_Y_SF);
    OP_CHECK_NULL_WITH_CONTEXT(context, ySfShape);
    if (xShape->GetDimNum() == 2U) {
        ySfShape->SetDimNum(2U);
        ySfShape->SetDim(0, xShape->GetDim(0));
        ySfShape->SetDim(1, xShape->GetDim(1) / 64);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MegaMhcDeepGemm(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUT_NEW_RESIDUAL, ge::DT_BF16);
    context->SetOutputDataType(OUT_NEW_POST_MIX, ge::DT_FLOAT);
    context->SetOutputDataType(OUT_NEW_COMB_RES_MIX, ge::DT_FLOAT);
    context->SetOutputDataType(OUT_Y, ge::DT_BF16);
    context->SetOutputDataType(OUT_NEW_PREVIOUS_MIX, ge::DT_FLOAT);
    context->SetOutputDataType(OUT_Y_FP8, ge::DT_FLOAT8_E4M3FN);
    context->SetOutputDataType(OUT_Y_SF, ge::DT_INT16);
    return ge::GRAPH_SUCCESS;
}

FI_IMPL_SHAPE(FI_PACKAGE_OP_TYPE).InferShape(InferShape4MegaMhcDeepGemm).InferDataType(InferDataType4MegaMhcDeepGemm);

}  // namespace ops
