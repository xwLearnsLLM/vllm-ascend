#include "register/op_impl_registry.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    auto* residual = context->GetOutputShape(1);
    if (input == nullptr || y == nullptr || residual == nullptr || input->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *y = *input;
    *residual = *input;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(AddRmsNormMoe).InferShape(InferShape).InferDataType(InferDataType);
