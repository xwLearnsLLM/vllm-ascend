#pragma once

#include <register/op_impl_registry.h>

namespace optiling::quant_flash_attn {
enum Input {
    Q,
    K,
    V,
    Q_DESCALE,
    K_DESCALE,
    V_DESCALE,
    BLOCK_TABLE,
    P_SCALE,
    CU_Q,
    CU_KV,
    USED_Q,
    SEQUSED_KV_INDEX,
    SINKS,
    ATTN_MASK,
    METADATA_INDEX,
    INPUT_COUNT
};
enum Attribute {
    QUANT_MODE,
    SOFTMAX_SCALE,
    MASK,
    WIN_LEFT,
    WIN_RIGHT,
    MAX_Q,
    MAX_KV,
    LAYOUT_Q,
    LAYOUT_Q_DESCALE,
    LAYOUT_KV,
    LAYOUT_OUT,
    LSE,
    QUANT_SCHEMA
};
enum class QfaLayout { TND, NT, PA_BBND, PA_BNBD, PA_NZ };
enum class QfaQuantMode { A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR };

struct TensorInfo {
    const gert::CompileTimeTensorDesc* desc{};
    const gert::StorageShape* shape{};
};

struct QfaTilingInfo {
    struct {
        TensorInfo value, metadata, sequsedKv, pScale, lseOut;
    } opParamInfo;

    int64_t bSize{}, qTSize{}, n1Size{}, n2Size{}, gSize{}, qkHeadDim{};
    int64_t blockSize{}, maxBlockNumPerBatch{}, s2Size{}, maxSeqQ{}, maxSeqKv{}, maskMode{};
    float softmaxScale{};
    bool pageAttentionFlag{}, softmaxLseFlag{};
    QfaLayout qLayout{QfaLayout::TND}, layoutQDescale{QfaLayout::NT}, outLayout{QfaLayout::TND}, kvLayout{};
    QfaQuantMode quantMode{};
    ge::DataType inputQType{}, inputKvType{}, outputType{}, qDescaleType{}, kDescaleType{}, vDescaleType{};
    using Strides = decltype(static_cast<const gert::TilingContext*>(nullptr)->GetInputStride(0));
    Strides keyStrides{}, valueStrides{}, kDescaleStrides{}, vDescaleStrides{};
};
}  // namespace optiling::quant_flash_attn
