#include "register/op_def_registry.h"
#include "qfa_tiling_info.h"

// CANN 9.2 extracts the OpDef in a C++11 probe. Its separately built tiling
// library uses C++17 and links the same dynamic host tiler as the source op.
#if __cplusplus >= 201703L
#include "arch22/quant_flash_attn_tiling_a8c8.cpp"

#include <cmath>
#include <string_view>
#endif

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)

namespace optiling::quant_flash_attn {
namespace {
#if __cplusplus >= 201703L
bool SameShape(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t axis = 0;
    for (auto size : dims) {
        if (shape.GetDim(axis++) != size) {
            return false;
        }
    }
    return true;
}
#endif

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* q = context->GetInputShape(Q);
    const auto* attrs = context->GetAttrs();
    auto* out = context->GetOutputShape(0);
    auto* lse = context->GetOutputShape(1);
    if (q == nullptr || q->GetDimNum() != 3 || attrs == nullptr || out == nullptr || lse == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* enabled = attrs->GetAttrPointer<bool>(LSE);
    if (enabled == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *out = *q;
    *lse = *enabled ? gert::Shape{q->GetDim(1), q->GetDim(0)} : gert::Shape{0};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

#if __cplusplus >= 201703L
ge::graphStatus FiQuantFlashAttnInt8Tiling(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* kvLayout = attrs->GetAttrPointer<char>(LAYOUT_KV);
    const auto* scale = attrs->GetAttrPointer<float>(SOFTMAX_SCALE);
    const auto* mask = attrs->GetAttrPointer<int64_t>(MASK);
    const auto* maxQ = attrs->GetAttrPointer<int64_t>(MAX_Q);
    const auto* maxKv = attrs->GetAttrPointer<int64_t>(MAX_KV);
    const auto* lse = attrs->GetAttrPointer<bool>(LSE);
    if (kvLayout == nullptr || scale == nullptr || mask == nullptr || maxQ == nullptr || maxKv == nullptr ||
        lse == nullptr || !std::isfinite(*scale) || *scale <= 0 || *maxQ == 0) {
        return ge::GRAPH_FAILED;
    }
    std::array<TensorInfo, INPUT_COUNT> inputs{};
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i == USED_Q) {
            inputs[i] = {context->GetOptionalInputDesc(i), context->GetOptionalInputShape(i)};
        } else {
            inputs[i] = {context->GetInputDesc(i), context->GetInputShape(i)};
            if (inputs[i].desc == nullptr || inputs[i].shape == nullptr) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    auto shape = [&](Input i) -> const gert::Shape& { return inputs[i].shape->GetOriginShape(); };
    const std::string_view layout(kvLayout);
    const bool nz = layout == "PA_NZ";
    const bool bbnd = layout == "PA_BBND";
    if ((!nz && !bbnd && layout != "PA_BNBD") || shape(Q).GetDimNum() != 3 || shape(K).GetDimNum() != (nz ? 5 : 4) ||
        shape(BLOCK_TABLE).GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto tokens = shape(Q).GetDim(0);
    const auto heads = shape(Q).GetDim(1);
    const auto dim = shape(Q).GetDim(2);
    const auto pages = shape(K).GetDim(0);
    const auto page = shape(K).GetDim(nz ? 3 : bbnd ? 1 : 2);
    const auto kvHeads = shape(K).GetDim(bbnd ? 2 : 1);
    const auto batch = shape(BLOCK_TABLE).GetDim(0);
    const auto pageSlots = shape(BLOCK_TABLE).GetDim(1);
    if (tokens <= 0 || heads <= 0 || dim <= 0 || dim > 256 || pages <= 0 || kvHeads <= 0 || heads % kvHeads != 0 ||
        page < 16 || page > 1024 || batch <= 0 || batch > QFA_PLAN_MAX_BATCH || pageSlots <= 0 ||
        pageSlots > INT32_MAX / page || (*maxQ > 0 && *maxQ > tokens)) {
        return ge::GRAPH_FAILED;
    }
    auto validKv = [&](Input i) {
        if (nz) {
            return SameShape(shape(i), {pages, kvHeads, (dim + 31) / 32, page, 32});
        }
        return bbnd ? SameShape(shape(i), {pages, page, kvHeads, dim})
                    : SameShape(shape(i), {pages, kvHeads, page, dim});
    };
    if (!validKv(K) || !validKv(V) || !SameShape(shape(Q_DESCALE), {heads, tokens}) ||
        !SameShape(shape(K_DESCALE), {pages, kvHeads, page}) || !SameShape(shape(V_DESCALE), {kvHeads}) ||
        !SameShape(shape(CU_Q), {batch + 1}) ||
        (inputs[USED_Q].shape != nullptr && !SameShape(shape(USED_Q), {batch}))) {
        return ge::GRAPH_FAILED;
    }

    QfaTilingInfo info{};
    info.bSize = batch;
    info.qTSize = tokens;
    info.n1Size = heads;
    info.n2Size = kvHeads;
    info.gSize = heads / kvHeads;
    info.qkHeadDim = dim;
    info.blockSize = page;
    info.maxBlockNumPerBatch = pageSlots;
    info.s2Size = page * pageSlots;
    info.maxSeqQ = *maxQ;
    info.maxSeqKv = *maxKv;
    info.maskMode = *mask;
    info.softmaxScale = *scale;
    info.pageAttentionFlag = true;
    info.softmaxLseFlag = *lse;
    info.kvLayout = nz ? QfaLayout::PA_NZ : bbnd ? QfaLayout::PA_BBND : QfaLayout::PA_BNBD;
    info.inputQType = inputs[Q].desc->GetDataType();
    info.inputKvType = inputs[K].desc->GetDataType();
    info.outputType = context->GetOutputDesc(0)->GetDataType();
    info.qDescaleType = inputs[Q_DESCALE].desc->GetDataType();
    info.kDescaleType = inputs[K_DESCALE].desc->GetDataType();
    info.vDescaleType = inputs[V_DESCALE].desc->GetDataType();
    if (context->InputIsView(K)) {
        info.keyStrides = context->GetInputStride(K);
    }
    if (context->InputIsView(V)) {
        info.valueStrides = context->GetInputStride(V);
    }
    if (context->InputIsView(K_DESCALE)) {
        info.kDescaleStrides = context->GetInputStride(K_DESCALE);
    }
    if (context->InputIsView(V_DESCALE)) {
        info.vDescaleStrides = context->GetInputStride(V_DESCALE);
    }
    info.opParamInfo = {inputs[V],
                        inputs[METADATA_INDEX],
                        inputs[SEQUSED_KV_INDEX],
                        inputs[P_SCALE],
                        {context->GetOutputDesc(1), context->GetOutputShape(1)}};
    return TilingQuantFlashAttnA8C8(context, info);
}
#endif
}  // namespace optiling::quant_flash_attn

#if __cplusplus >= 201703L
IMPL_OP_OPTILING(FiQuantFlashAttnInt8).Tiling(optiling::quant_flash_attn::FiQuantFlashAttnInt8Tiling);
#endif

namespace ops {
class FiQuantFlashAttnInt8 : public OpDef {
public:
    explicit FiQuantFlashAttnInt8(const char* name) : OpDef(name)
    {
        Input("q").ParamType(REQUIRED).DataType({ge::DT_INT8}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("k").ParamType(REQUIRED).DataType({ge::DT_INT8}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        Input("v").ParamType(REQUIRED).DataType({ge::DT_INT8}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        Input("q_descale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("k_descale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        Input("v_descale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        Input("block_table").ParamType(REQUIRED).DataType({ge::DT_INT32}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("p_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("cu_seqlens_q").ParamType(REQUIRED).DataType({ge::DT_INT32}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("seqused_q").ParamType(OPTIONAL).DataType({ge::DT_INT32}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("seqused_kv").ParamType(REQUIRED).DataType({ge::DT_INT32}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Input("metadata").ParamType(REQUIRED).DataType({ge::DT_INT32}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Output("attn_out").ParamType(REQUIRED).DataType({ge::DT_BF16}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Output("softmax_lse").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).AutoContiguous();
        Attr("layout_kv").AttrType(OPTIONAL).String("PA_NZ");
        Attr("softmax_scale").AttrType(OPTIONAL).Float(1.0F);
        Attr("mask_mode").AttrType(OPTIONAL).Int(0);
        Attr("max_seqlen_q").AttrType(OPTIONAL).Int(-1);
        Attr("max_seqlen_kv").AttrType(OPTIONAL).Int(-1);
        Attr("return_softmax_lse").AttrType(OPTIONAL).Bool(false);
        SetInferShape(optiling::quant_flash_attn::InferShape)
            .SetInferDataType(optiling::quant_flash_attn::InferDataType);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "quant_flash_attn_int8")
            .ExtendCfgInfo("opInterface.value", "fi_quant_flash_attn_int8");
        AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(FiQuantFlashAttnInt8);
}  // namespace ops
