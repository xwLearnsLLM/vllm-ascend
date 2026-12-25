/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

namespace ops {
ge::graphStatus InferShapeFiMixedQuantSparseFlashMla(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* query = ctx->GetInputShape(0U);
    auto* attnOut = ctx->GetOutputShape(0U);
    auto* lseOut = ctx->GetOutputShape(1U);
    const auto* attrs = ctx->GetAttrs();
    if (query == nullptr || attnOut == nullptr || lseOut == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (query->GetDimNum() != 3U || query->GetDim(2) != 576) {
        return ge::GRAPH_FAILED;
    }

    *attnOut = *query;
    attnOut->SetDim(2U, 512);

    const bool* lseFlag = attrs->GetAttrPointer<bool>(0U);
    const bool emitLse = (lseFlag != nullptr) && (*lseFlag);
    if (emitLse) {
        lseOut->SetDimNum(3U);
        lseOut->SetDim(0U, 1);
        lseOut->SetDim(1U, query->GetDim(0));
        lseOut->SetDim(2U, query->GetDim(1));
    } else {
        lseOut->SetDimNum(1U);
        lseOut->SetDim(0U, 1);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFiMixedQuantSparseFlashMla(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ctx->SetOutputDataType(0U, ctx->GetInputDataType(0U));
    ctx->SetOutputDataType(1U, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ops
