// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#include "register/op_impl_registry.h"
namespace {
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    if (!ctx->GetOutputShape(0) || !ctx->GetInputShape(3)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(3);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Types(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace
