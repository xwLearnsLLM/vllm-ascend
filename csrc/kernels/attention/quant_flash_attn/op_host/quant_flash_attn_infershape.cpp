/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>

#include "register/op_def_registry.h"
#include "quant_flash_attn_host_contract.h"

namespace quant_flash_attn_host {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* q = context->GetInputShape(Q);
    auto* output = context->GetOutputShape(0);
    auto* lse = context->GetOutputShape(1);
    const auto* attrs = context->GetAttrs();
    if (q == nullptr || output == nullptr || lse == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* returnLse = attrs->GetAttrPointer<bool>(RETURN_SOFTMAX_LSE);
    if (returnLse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto qRank = q->GetDimNum();
#if defined(FLASHINFER_QFA_ARCH22)
    if (qRank != 3) {
        return ge::GRAPH_FAILED;
    }
#else
    // C4A4 supports 3D TND and 4D BSND/BNSD for Q/output, and 3D/4D/5D for V.
    if (qRank != 3 && qRank != 4) {
        return ge::GRAPH_FAILED;
    }
    const auto* v = context->GetInputShape(V);
    if (v == nullptr || (v->GetDimNum() != 3 && v->GetDimNum() != 4 && v->GetDimNum() != 5)) {
        return ge::GRAPH_FAILED;
    }
#endif

    output->SetDimNum(qRank);
    for (size_t axis = 0; axis < qRank; ++axis) {
        output->SetDim(axis, q->GetDim(axis));  // Dv == D and layout_out == layout_q.
    }
    if (!*returnLse) {
        lse->SetDimNum(1);
        lse->SetDim(0, 0);
        return ge::GRAPH_SUCCESS;
    }
    if (qRank == 3) {
        lse->SetDimNum(2);
        lse->SetDim(0, q->GetDim(1));
        lse->SetDim(1, q->GetDim(0));
    } else {
        const auto* qLayout = attrs->GetAttrPointer<char>(LAYOUT_Q);
        if (qLayout == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const bool isBnsd = std::strcmp(qLayout, "BNSD") == 0;
        const bool isBsnd = std::strcmp(qLayout, "BSND") == 0;
        if (!isBnsd && !isBsnd) {
            return ge::GRAPH_FAILED;
        }
        lse->SetDimNum(3);
        lse->SetDim(0, q->GetDim(0));
        lse->SetDim(1, isBnsd ? q->GetDim(1) : q->GetDim(2));
        lse->SetDim(2, isBnsd ? q->GetDim(2) : q->GetDim(1));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace quant_flash_attn_host
