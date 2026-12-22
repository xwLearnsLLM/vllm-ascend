/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "host_checks.h"
#include "selection_outputs.h"
#include <limits>

namespace ops {
namespace {
static ge::graphStatus InferSelectionOutputs(gert::InferShapeContext* context, const gert::Shape& query, int64_t topK)
{
    auto* index = context->GetOutputShape(1);
    auto* counts = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, index);
    OP_CHECK_NULL_WITH_CONTEXT(context, counts);
    *index = gert::Shape({query.GetDim(1), query.GetDim(0), IndexerRegionScoreHost::GbsaIndexWidth(topK)});
    *counts = gert::Shape({query.GetDim(1), query.GetDim(0)});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ResolvePagedOutputExtent(gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs,
                                                const gert::Shape* query, int64_t& maxRegions)
{
    const gert::Shape* pagedKeySummary = context->GetInputShape(2);
    const gert::Shape* blockTable = context->GetOptionalInputShape(4);
    const gert::Shape* cuSeqLens = context->GetOptionalInputShape(5);
    const int64_t* maxRegionLen = attrs->GetAttrPointer<int64_t>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuSeqLens);
    OP_CHECK_NULL_WITH_CONTEXT(context, pagedKeySummary);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockTable);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxRegionLen);
    const int64_t summariesPerPage = pagedKeySummary->GetDim(1);
    OP_CHECK_IF(query->GetDimNum() != 4 || pagedKeySummary->GetDimNum() != 4 || blockTable->GetDimNum() != 2 ||
                    summariesPerPage <= 0 || *maxRegionLen < 0,
                OP_LOGE(context,
                        "paged layout expects Q[T,G,H,D], key_summary[NB,BS,1,D], "
                        "block_table[N,pageCols], block_size > 0 and nonnegative region capacity"),
                return ge::GRAPH_FAILED);
    const int64_t pageCols = blockTable->GetDim(1);
    OP_CHECK_IF(query->GetDim(0) > std::numeric_limits<int32_t>::max() || pageCols <= 0 ||
                    pageCols > INT64_MAX / summariesPerPage || *maxRegionLen > std::numeric_limits<int32_t>::max() ||
                    *maxRegionLen > pageCols * summariesPerPage,
                OP_LOGE(context, "invalid paged logical region extent"), return ge::GRAPH_FAILED);
    maxRegions = *maxRegionLen;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeIndexerRegionScore(gert::InferShapeContext* context)
{
    const gert::Shape* query = context->GetInputShape(0);
    gert::Shape* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, query);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* cacheMode = attrs->GetAttrPointer<int64_t>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheMode);
    OP_CHECK_IF(*cacheMode != 1, OP_LOGE(context, "cache_mode must be 1 (paged)"), return ge::GRAPH_FAILED);
    const auto* maskMode = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskMode);
    OP_CHECK_IF(*maskMode != 3, OP_LOGE(context, "IRS requires paged causal mode"), return ge::GRAPH_FAILED);
    const int64_t* regionSize = attrs->GetAttrPointer<int64_t>(4);
    const int64_t* topK = attrs->GetAttrPointer<int64_t>(5);
    const int64_t* sortMode = attrs->GetAttrPointer<int64_t>(6);
    const bool topkOnly = output == nullptr;
    OP_CHECK_NULL_WITH_CONTEXT(context, regionSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, topK);
    OP_CHECK_NULL_WITH_CONTEXT(context, sortMode);
    OP_CHECK_IF(*regionSize <= 0, OP_LOGE(context, "region_size must be positive"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*topK <= 0 || *topK > 4096 || *sortMode != 0,
                OP_LOGE(context, "top_k must be in [1,4096] and sort_mode must be 0 (ascending region ID)"),
                return ge::GRAPH_FAILED);
    int64_t maxRegions = 0;
    if (ResolvePagedOutputExtent(context, attrs, query, maxRegions) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (!topkOnly) {
        *output = gert::Shape({query->GetDim(1), query->GetDim(0), maxRegions});
    }
    return InferSelectionOutputs(context, *query, *topK);
}

static ge::graphStatus InferDataTypeIndexerRegionScore(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT32);

    return ge::GRAPH_SUCCESS;
}

}  // namespace
}  // namespace ops

namespace optiling {
ge::graphStatus FiIndexerRegionScoreTiling(gert::TilingContext* context);
}

namespace ops {
class FiIndexerRegionScore : public OpDef {
public:
    explicit FiIndexerRegionScore(const char* name) : OpDef(name)
    {
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_BF16, ge::DT_BF16,
                       ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT,
                       ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        // Key summaries are mapped by the block table.
        this->Input("key_summary")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_BF16, ge::DT_BF16,
                       ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND})
            .IgnoreContiguous();
        this->Input("actual_kv_lengths")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("block_table")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("cu_seq_lens")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("score").ParamType(OPTIONAL).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Output("idx").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("counts").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});

        this->Attr("mask_mode").AttrType(OPTIONAL).Int(3);
        this->Attr("head_scale").AttrType(OPTIONAL).Float(1.0F);
        // Retain attribute positions for the shared ACLNN ABI.
        this->Attr("cache_mode").AttrType(OPTIONAL).Int(1);
        // Logical region capacity in [0, pageCols * block_size].
        this->Attr("max_region_len").AttrType(OPTIONAL).Int(-1);
        // Number of uncompressed KV tokens represented by one region.
        this->Attr("region_size").AttrType(OPTIONAL).Int(8);
        // Required selection count [1,4096]; retain the unified attribute order.
        // sort_mode: 0, ascending logical region ID.
        this->Attr("top_k").AttrType(OPTIONAL).Int(512);
        this->Attr("sort_mode").AttrType(OPTIONAL).Int(0);

        SetInferShape(InferShapeIndexerRegionScore).SetInferDataType(InferDataTypeIndexerRegionScore);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opInterface.value", "fi_indexer_region_score")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        this->AICore().SetTiling(optiling::FiIndexerRegionScoreTiling).AddConfig("ascend950", config);
    }
};
OP_ADD(FiIndexerRegionScore);
}  // namespace ops
