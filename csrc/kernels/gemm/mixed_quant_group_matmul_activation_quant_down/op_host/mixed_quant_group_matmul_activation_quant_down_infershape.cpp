/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_group_matmul_activation_quant_down_infershape.cpp
 * \brief Infer the final [M, D] output and validate the packed input shapes.
 */

#include "weight_layout.h"
#include "graph/utils/type_utils.h"
#ifdef FI_COMPUTE_UNIT
#include "../../grouped_matmul_k_dim/op_host/fi_host_checks.h"
#else
#include "log/log.h"
#endif
#include "register/op_impl_registry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace ops {
namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t GATE_UP_WEIGHT_INDEX = 1;
constexpr size_t GATE_UP_WEIGHT_TABLE_INDEX = 2;
constexpr size_t GATE_UP_WEIGHT_SCALE_INDEX = 3;
constexpr size_t DOWN_WEIGHT_INDEX = 4;
constexpr size_t DOWN_WEIGHT_TABLE_INDEX = 5;
constexpr size_t DOWN_WEIGHT_SCALE_INDEX = 6;
constexpr size_t X_SCALE_INDEX = 7;
constexpr size_t GROUP_LIST_INDEX = 8;
constexpr size_t IS_GATE_UP_WEIGHT_W4_INDEX = 9;
constexpr size_t IS_DOWN_WEIGHT_W4_INDEX = 10;
constexpr size_t INPUT_COUNT = 11;
constexpr size_t OUTPUT_INDEX = 0;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t K_ALIGNMENT = 64;
constexpr int64_t N_ALIGNMENT = 128;
constexpr int64_t D_ALIGNMENT = 32;
constexpr int64_t MX_GROUP_SIZE = 32;
constexpr int64_t BITMAP_WORD_BITS = 32;

struct InputSpec {
    const char* name;
    size_t rank;
    ge::DataType dtype;
};

// The order matches the eleven REQUIRED inputs in the operator definition.
constexpr std::array<InputSpec, INPUT_COUNT> INPUT_SPECS{{
    {"x", 2, ge::DT_FLOAT8_E4M3FN},
    {"gate_up_weight", 1, ge::DT_UINT8},
    {"gate_up_weight_table", 1, ge::DT_UINT8},
    {"gate_up_weight_scale", 2, ge::DT_UINT8},
    {"down_weight", 1, ge::DT_UINT8},
    {"down_weight_table", 1, ge::DT_UINT8},
    {"down_weight_scale", 2, ge::DT_UINT8},
    {"x_scale", 3, ge::DT_FLOAT8_E8M0},
    {"group_list", 1, ge::DT_INT64},
    {"is_gate_up_weight_w4", 1, ge::DT_UINT32},
    {"is_down_weight_w4", 1, ge::DT_UINT32},
}};

ge::graphStatus GetInputShapes(gert::InferShapeContext* context, std::array<const gert::Shape*, INPUT_COUNT>& shapes)
{
    for (size_t inputIndex = 0; inputIndex < INPUT_COUNT; ++inputIndex) {
        const auto& spec = INPUT_SPECS[inputIndex];
        const bool isTable = inputIndex == GATE_UP_WEIGHT_TABLE_INDEX || inputIndex == DOWN_WEIGHT_TABLE_INDEX;
        shapes[inputIndex] =
            isTable ? context->GetOptionalInputShape(inputIndex) : context->GetRequiredInputShape(inputIndex);
        if (isTable && shapes[inputIndex] == nullptr) {
            continue;
        }
        OP_CHECK_NULL_WITH_CONTEXT(context, shapes[inputIndex]);
        OP_CHECK_IF(shapes[inputIndex]->GetDimNum() != spec.rank,
                    OP_LOGE(context->GetNodeName(), "%s must have rank %zu, but got %zu.", spec.name, spec.rank,
                            shapes[inputIndex]->GetDimNum()),
                    return ge::GRAPH_FAILED);
        for (size_t axis = 0; axis < spec.rank; ++axis) {
            const int64_t dim = shapes[inputIndex]->GetDim(axis);
            OP_CHECK_IF(dim != UNKNOWN_DIM && (dim < 0 || (dim == 0 && !isTable)),
                        OP_LOGE(context->GetNodeName(), "%s dimension %zu must be positive or -1, but got %ld.",
                                spec.name, axis, dim),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool MergeDim(gert::InferShapeContext* context, int64_t value, const char* name, int64_t& merged)
{
    OP_CHECK_IF(merged != UNKNOWN_DIM && value != UNKNOWN_DIM && merged != value,
                OP_LOGE(context->GetNodeName(), "Inconsistent %s dimensions, got %ld and %ld.", name, merged, value),
                return false);
    if (value != UNKNOWN_DIM) {
        merged = value;
    }
    return true;
}

bool CheckAlignedDim(gert::InferShapeContext* context, int64_t value, int64_t alignment, const char* name)
{
    OP_CHECK_IF(value != UNKNOWN_DIM && value % alignment != 0,
                OP_LOGE(context->GetNodeName(), "%s must be a multiple of %ld, but got %ld.", name, alignment, value),
                return false);
    return true;
}

bool CheckedShapeProduct(gert::InferShapeContext* context, std::initializer_list<int64_t> factors, const char* name,
                         int64_t& product)
{
    product = 1;
    for (int64_t factor : factors) {
        if (factor == UNKNOWN_DIM) {
            product = UNKNOWN_DIM;
            return true;
        }
        OP_CHECK_IF(product > std::numeric_limits<int64_t>::max() / factor,
                    OP_LOGE(context->GetNodeName(), "%s size calculation exceeds INT64_MAX.", name), return false);
        product *= factor;
    }
    return true;
}

bool CheckWeightShapes(gert::InferShapeContext* context, const std::array<const gert::Shape*, INPUT_COUNT>& shapes,
                       int64_t experts, int64_t k, int64_t n, int64_t d)
{
    auto valid = [&](size_t weight, size_t table, size_t scale, int64_t inner, int64_t channels) {
        const int64_t weightBytes = shapes[weight]->GetDim(0);
        if (experts == UNKNOWN_DIM || inner == UNKNOWN_DIM || channels == UNKNOWN_DIM || weightBytes == UNKNOWN_DIM) {
            return true;
        }
        mixed_quant::WeightLayout layout{};
        if (!mixed_quant::GetWeightLayout(experts, inner, channels, weightBytes, layout)) {
            return false;
        }
        const int64_t bytes = shapes[table] == nullptr ? 0 : shapes[table]->GetDim(0);
        const int64_t rows = shapes[scale]->GetDim(0);
        return (bytes == UNKNOWN_DIM || bytes == layout.tableBytes) &&
               (rows == UNKNOWN_DIM || rows == layout.scaleRows);
    };
    OP_CHECK_IF(!valid(GATE_UP_WEIGHT_INDEX, GATE_UP_WEIGHT_TABLE_INDEX, GATE_UP_WEIGHT_SCALE_INDEX, k, n) ||
                    !valid(DOWN_WEIGHT_INDEX, DOWN_WEIGHT_TABLE_INDEX, DOWN_WEIGHT_SCALE_INDEX,
                           n == UNKNOWN_DIM ? UNKNOWN_DIM : n / 2, d),
                OP_LOGE(context->GetNodeName(), "Inconsistent packed weight, W2 table or weight scale shape"),
                return false);
    return true;
}

ge::graphStatus InferShape4MixedQuantGroupMatmulActivationQuantDown(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    std::array<const gert::Shape*, INPUT_COUNT> shapes{};
    if (GetInputShapes(context, shapes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // x [M,K], Gate/Up scale [Rg,N], Down scale [Rd,D], group_list [E].
    // H=N/2 is the internal SwiGLU width; the final output width is D.
    int64_t m = shapes[X_INDEX]->GetDim(0);
    int64_t k = shapes[X_INDEX]->GetDim(1);
    int64_t experts = shapes[GROUP_LIST_INDEX]->GetDim(0);
    const int64_t n = shapes[GATE_UP_WEIGHT_SCALE_INDEX]->GetDim(1);
    const int64_t d = shapes[DOWN_WEIGHT_SCALE_INDEX]->GetDim(1);
    int64_t kFromScale = UNKNOWN_DIM;
    if (!MergeDim(context, shapes[X_SCALE_INDEX]->GetDim(0), "M", m) ||

        !CheckedShapeProduct(context, {shapes[X_SCALE_INDEX]->GetDim(1), K_ALIGNMENT}, "x_scale K", kFromScale) ||
        !MergeDim(context, kFromScale, "K", k) || !CheckAlignedDim(context, k, K_ALIGNMENT, "K") ||
        !CheckAlignedDim(context, n, N_ALIGNMENT, "N") || !CheckAlignedDim(context, d, D_ALIGNMENT, "D")) {
        return ge::GRAPH_FAILED;
    }

    int64_t scalePairs = 2;
    if (!MergeDim(context, shapes[X_SCALE_INDEX]->GetDim(2), "x_scale last axis", scalePairs)) {
        return ge::GRAPH_FAILED;
    }
    // x_scale [M,K/64,2]; each bitmap has ceil(E/32) UINT32 elements.
    int64_t bitmapWords = experts == UNKNOWN_DIM
                              ? UNKNOWN_DIM
                              : experts / BITMAP_WORD_BITS + static_cast<int64_t>(experts % BITMAP_WORD_BITS != 0);
    if (!MergeDim(context, shapes[IS_GATE_UP_WEIGHT_W4_INDEX]->GetDim(0), "W4 bitmap length", bitmapWords) ||
        !MergeDim(context, shapes[IS_DOWN_WEIGHT_W4_INDEX]->GetDim(0), "W4 bitmap length", bitmapWords) ||
        !CheckWeightShapes(context, shapes, experts, k, n, d)) {
        return ge::GRAPH_FAILED;
    }

    // Unknown dimensions remain -1 until an associated input resolves them.
    // E=8, x=[8,4096], Down norm=[8,4096] gives output=[8,4096].
    outputShape->SetDimNum(2);
    outputShape->SetDim(0, m);
    outputShape->SetDim(1, d);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4MixedQuantGroupMatmulActivationQuantDown(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    for (size_t inputIndex = 0; inputIndex < INPUT_COUNT; ++inputIndex) {
        const auto& spec = INPUT_SPECS[inputIndex];
        const bool isTable = inputIndex == GATE_UP_WEIGHT_TABLE_INDEX || inputIndex == DOWN_WEIGHT_TABLE_INDEX;
        if (isTable && context->GetOptionalInputDesc(inputIndex) == nullptr) {
            continue;
        }
        const ge::DataType dtype =
            isTable ? context->GetOptionalInputDataType(inputIndex) : context->GetRequiredInputDataType(inputIndex);
        OP_CHECK_IF(dtype != spec.dtype,
                    OP_LOGE(context->GetNodeName(), "%s dtype must be %s, but got %s.", spec.name,
                            ge::TypeUtils::DataTypeToSerialString(spec.dtype).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(dtype).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return context->SetOutputDataType(OUTPUT_INDEX, ge::DT_BF16);
}
}  // namespace

IMPL_OP_INFERSHAPE(MixedQuantGroupMatmulActivationQuantDown)
    .InferShape(InferShape4MixedQuantGroupMatmulActivationQuantDown)
    .InferDataType(InferDataType4MixedQuantGroupMatmulActivationQuantDown);
}  // namespace ops
