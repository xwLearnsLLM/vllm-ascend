/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_kda_contract.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include <cstdio>

namespace ops {
ge::graphStatus InferShapeFiGlmFlashKda(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* scale = attrs->GetAttrPointer<float>(0);
    const auto* lower = attrs->GetAttrPointer<float>(1);
    const auto* eps = attrs->GetAttrPointer<float>(2);
    const auto* outputFinal = attrs->GetAttrPointer<bool>(4);
    const auto* outputCkpt = attrs->GetAttrPointer<bool>(6);
    if (scale == nullptr || lower == nullptr || eps == nullptr || outputFinal == nullptr || outputCkpt == nullptr ||
        !FiGlmFlashKdaContract::PackedScalars(*scale, *lower, *eps)) {
        std::fprintf(stderr, "FiGlmFlashKda: unsupported scalar attributes\n");
        return ge::GRAPH_FAILED;
    }
    const auto* q = context->GetInputShape(0);
    auto* attnOut = context->GetOutputShape(0);
    auto* finalState = context->GetOutputShape(1);
    auto* ckptOutput = context->GetOutputShape(2);
    if (q == nullptr || attnOut == nullptr || finalState == nullptr || ckptOutput == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!FiGlmFlashKdaContract::QueryShape(*q)) {
        std::fprintf(stderr, "FiGlmFlashKda: unsupported q shape\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens = q->GetDim(1);
    const int64_t heads = q->GetDim(2);
    for (size_t i = 1; i < 7; ++i) {
        const auto* shape = context->GetInputShape(i);
        if (shape == nullptr || !FiGlmFlashKdaContract::DataShape(*shape, i, tokens, heads)) {
            std::fprintf(stderr, "FiGlmFlashKda: input %zu shape mismatch\n", i);
            return ge::GRAPH_FAILED;
        }
    }
    int64_t sequences = 1;
    if (const auto* cu = context->GetOptionalInputShape(8)) {
        if (cu->GetDimNum() != 1 || cu->GetDim(0) < 2 || cu->GetDim(0) > tokens + 1) {
            std::fprintf(stderr, "FiGlmFlashKda: invalid cu_seqlens shape\n");
            return ge::GRAPH_FAILED;
        }
        sequences = cu->GetDim(0) - 1;
    }
    if (const auto* initState = context->GetOptionalInputShape(7)) {
        if (initState->GetDimNum() != 4 || initState->GetDim(0) != sequences || initState->GetDim(1) != heads ||
            initState->GetDim(2) != 128 || initState->GetDim(3) != 128) {
            std::fprintf(stderr, "FiGlmFlashKda: initial_state shape mismatch\n");
            return ge::GRAPH_FAILED;
        }
    }
    if (const auto* ckptOffsets = context->GetOptionalInputShape(9)) {
        if (!*outputCkpt || ckptOffsets->GetDimNum() != 1 || ckptOffsets->GetDim(0) != sequences) {
            std::fprintf(stderr, "FiGlmFlashKda: checkpoint_offsets shape mismatch\n");
            return ge::GRAPH_FAILED;
        }
    } else if (*outputCkpt) {
        std::fprintf(stderr, "FiGlmFlashKda: output_checkpoint_state requires checkpoint_offsets\n");
        return ge::GRAPH_FAILED;
    }
    *attnOut = *q;
    if (*outputFinal) {
        finalState->SetDimNum(4);
        finalState->SetDim(0, sequences);
        finalState->SetDim(1, heads);
        finalState->SetDim(2, 128);
        finalState->SetDim(3, 128);
    } else {
        finalState->SetDimNum(1);
        finalState->SetDim(0, 1);
    }
    if (*outputCkpt) {
        ckptOutput->SetDimNum(4);
        ckptOutput->SetDim(0, sequences);
        ckptOutput->SetDim(1, heads);
        ckptOutput->SetDim(2, 128);
        ckptOutput->SetDim(3, 128);
    } else {
        ckptOutput->SetDimNum(1);
        ckptOutput->SetDim(0, 1);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFiGlmFlashKda(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 7; ++i) {
        if (context->GetInputDataType(i) != (i < 3 ? ge::DT_BF16 : ge::DT_FLOAT)) {
            return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ops
