#include "register/op_def_registry.h"
#include "qfa_tiling_info.h"

// CANN 9.2 extracts the OpDef in a C++11 probe. Its separately built tiling
// library uses C++17 and links the same dynamic host tiler as the source op.
#if __cplusplus >= 201703L
#include "quant_flash_attn_tiling_a8c8.cpp"

#include <cmath>
#include <string_view>
#endif

namespace optiling::quant_flash_attn {
#if __cplusplus >= 201703L
namespace {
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
}  // namespace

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
    const auto* quantMode = attrs->GetAttrPointer<int64_t>(QUANT_MODE);
    const auto* winLeft = attrs->GetAttrPointer<int64_t>(WIN_LEFT);
    const auto* winRight = attrs->GetAttrPointer<int64_t>(WIN_RIGHT);
    const auto* layoutQ = attrs->GetAttrPointer<char>(LAYOUT_Q);
    const auto* layoutQDescale = attrs->GetAttrPointer<char>(LAYOUT_Q_DESCALE);
    const auto* layoutOut = attrs->GetAttrPointer<char>(LAYOUT_OUT);
    const auto* quantSchema = attrs->GetAttrPointer<int64_t>(QUANT_SCHEMA);
    if (quantMode == nullptr || *quantMode != QFA_INT8_QUANT_MODE || winLeft == nullptr || *winLeft != -1 ||
        winRight == nullptr || *winRight != -1 || layoutQ == nullptr || std::string_view(layoutQ) != "TND" ||
        layoutQDescale == nullptr || std::string_view(layoutQDescale) != "NT" || layoutOut == nullptr ||
        std::string_view(layoutOut) != "TND" || quantSchema == nullptr || *quantSchema != 2) {
        return ge::GRAPH_FAILED;
    }
    for (const auto input : {CU_KV, SINKS, ATTN_MASK}) {
        if (context->GetOptionalInputTensor(input) != nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    std::array<TensorInfo, INPUT_COUNT> inputs{};
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i == CU_KV || i == SINKS || i == ATTN_MASK) {
            continue;
        }
        if (i == USED_Q || i == P_SCALE) {
            inputs[i] = {context->GetOptionalInputDesc(i), context->GetOptionalInputShape(i)};
        } else {
            inputs[i] = {context->GetInputDesc(i), context->GetInputShape(i)};
            if (inputs[i].desc == nullptr || inputs[i].shape == nullptr) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (inputs[P_SCALE].desc == nullptr || inputs[P_SCALE].shape == nullptr ||
        inputs[P_SCALE].desc->GetDataType() != ge::DT_FLOAT ||
        !SameShape(inputs[P_SCALE].shape->GetOriginShape(), {1})) {
        return ge::GRAPH_FAILED;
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
IMPL_OP_OPTILING(FiQuantFlashAttn).Tiling(optiling::quant_flash_attn::FiQuantFlashAttnInt8Tiling);
#endif
