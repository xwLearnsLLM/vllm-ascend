/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "arch22/compressor_tiling.cpp"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)

namespace optiling {
namespace {
ge::graphStatus InferShapeCompressor(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetRequiredInputShape(TOKEN_X_INPUT_INDEX);
    const auto* wkv = context->GetRequiredInputShape(WEIGHT_KV_INPUT_INDEX);
    const auto* cache = context->GetRequiredInputShape(STATE_CACHE_INPUT_INDEX);
    const auto* attrs = context->GetAttrs();
    auto* cmpKv = context->GetOutputShape(CMP_KV_OUTPUT_INDEX);
    auto* cacheOut = context->GetOutputShape(STATE_CACHE_OUTPUT_INDEX);
    auto* scores = context->GetOutputShape(SOFTMAX_SCORE_OUTPUT_INDEX);
    auto* kv = context->GetOutputShape(KV_OUTPUT_INDEX);
    if (!x || !wkv || !cache || !attrs || !cmpKv || !cacheOut || !scores || !kv || wkv->GetDimNum() != 2 ||
        cache->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }

    const auto* ratio = attrs->GetInt(CMP_RATIO_ATTR_INDEX);
    const auto* coffAttr = attrs->GetInt(COFF_ATTR_INDEX);
    const int64_t coff = coffAttr ? *coffAttr : 1;
    if (!ratio || std::find(CMP_RATIO.begin(), CMP_RATIO.end(), *ratio) == CMP_RATIO.end() ||
        (coff != 1 && coff != 2) || wkv->GetDim(0) <= 0 || wkv->GetDim(0) % coff != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t headDim = wkv->GetDim(0) / coff;
    const int64_t groupSize = coff * *ratio;
    const auto* prefix = context->GetOptionalInputShape(CU_SEQ_LEN_INPUT_INDEX);
    if (x->GetDimNum() == 3) {
        const int64_t batch = x->GetDim(0);
        const int64_t length = x->GetDim(1);
        if (prefix || batch < 0 || length < 0) {
            return ge::GRAPH_FAILED;
        }
        const int64_t groups = length == 0 ? 0 : (length - 1) / *ratio + 1;
        *cmpKv = gert::Shape({batch, groups, headDim});
        *scores = gert::Shape({batch, groups, groupSize, headDim});
    } else if (x->GetDimNum() == 2) {
        const int64_t tokens = x->GetDim(0);
        if (!prefix || prefix->GetDimNum() != 1 || prefix->GetDim(0) < 1 || tokens < 0) {
            return ge::GRAPH_FAILED;
        }
        const int64_t batch = prefix->GetDim(0) - 1;
        const int64_t fullGroups = tokens / *ratio;
        const int64_t groups = fullGroups + std::min(batch, tokens - fullGroups);
        const auto* mode = attrs->GetInt(CACHE_MODE_ATTR_INDEX);
        const auto* grad = attrs->GetBool(GRAD_ENABLED_ATTR_INDEX);
        // Only cmp_kv uses token-aligned rows for TH ring inference.
        const bool tokenAligned = *ratio == 2 && coff == 1 && mode && *mode == 2 && !(grad && *grad);
        *cmpKv = gert::Shape({tokenAligned ? tokens : groups, headDim});
        *scores = gert::Shape({groups, groupSize, headDim});
    } else {
        return ge::GRAPH_FAILED;
    }
    *cacheOut = *cache;
    *kv = *scores;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeCompressor(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetRequiredInputDataType(TOKEN_X_INPUT_INDEX);
    if ((dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16) ||
        context->GetRequiredInputDataType(STATE_CACHE_INPUT_INDEX) != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(CMP_KV_OUTPUT_INDEX, dtype) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(STATE_CACHE_OUTPUT_INDEX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(SOFTMAX_SCORE_OUTPUT_INDEX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(KV_OUTPUT_INDEX, ge::DT_FLOAT);
}
}  // namespace
}  // namespace optiling

namespace ops {
class Compressor : public OpDef {
public:
    static constexpr uint32_t CMP_RATIO_VALUE = 4;
    static constexpr uint32_t COFF_VALUE = 1;
    static constexpr uint32_t CACHE_MODE_VALUE = 1;
    static constexpr uint32_t STATE_CACHE_STRIDE_DIM0 = 0;

    explicit Compressor(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("wkv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("wgate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("state_cache")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .IgnoreContiguous();  // state_cache需要支持非连续，不使能aclnn自动转连续的功能
        this->Input("norm_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("ape")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("state_block_table")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("cu_seqlens")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("seqused")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("start_pos")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("cmp_kv").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT16}).FormatList({ge::FORMAT_ND});
        this->Output("state_cache_out").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Output("softmax_score").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Output("kv").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Attr("cmp_ratio").AttrType(REQUIRED).Int(CMP_RATIO_VALUE);
        this->Attr("coff").AttrType(OPTIONAL).Int(COFF_VALUE);
        this->Attr("cache_mode").AttrType(OPTIONAL).Int(CACHE_MODE_VALUE);
        this->Attr("state_cache_stride_dim0").AttrType(OPTIONAL).Int(STATE_CACHE_STRIDE_DIM0);
        this->Attr("grad_enabled").AttrType(OPTIONAL).Bool(false);
        SetInferShape(optiling::InferShapeCompressor).SetInferDataType(optiling::InferDataTypeCompressor);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");  // set value of aclnn support
        this->AICore().SetTiling(optiling::TilingCompressor).AddConfig(FI_STRING(FI_COMPUTE_UNIT), aicore_config);
    }
};
OP_ADD(Compressor);
}  // namespace ops
