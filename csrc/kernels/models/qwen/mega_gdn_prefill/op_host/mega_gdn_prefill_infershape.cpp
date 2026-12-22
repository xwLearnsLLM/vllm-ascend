// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferMegaGdnShape(gert::InferShapeContext* ctx)
{
    auto x = ctx->GetInputShape(0);
    auto out = ctx->GetOutputShape(0);
    if (!x || !out) return ge::GRAPH_FAILED;
    *out = *x;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferMegaGdnDtype(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MegaGdnPrefill).InferShape(InferMegaGdnShape).InferDataType(InferMegaGdnDtype);
}  // namespace ops
