#include "register/op_def_registry.h"
#include "mixed_quant_flash_attn_host_contract.h"

namespace mixed_quant_flash_attn_host {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* q = context->GetInputShape(Q);
    const auto* attrs = context->GetAttrs();
    auto* output = context->GetOutputShape(0);
    auto* lse = context->GetOutputShape(1);
    if (q == nullptr || q->GetDimNum() != 3 || attrs == nullptr || output == nullptr || lse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* enabled = attrs->GetAttrPointer<bool>(ReturnLse);
    if (enabled == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output = *q;
    lse->SetDimNum(*enabled ? 2 : 1);
    lse->SetDim(0, *enabled ? q->GetDim(1) : 0);
    if (*enabled) {
        lse->SetDim(1, q->GetDim(0));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace mixed_quant_flash_attn_host
