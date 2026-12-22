/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../quant_flash_attn_host_contract.h"
#include "../../op_kernel/arch35/quant_flash_attn_template_tiling_key.h"

#undef true
#undef false

namespace quant_flash_attn_host {
namespace {
constexpr int64_t kCausal = 3;
constexpr uint32_t kScheduleBatchMode = 1;
constexpr int64_t kCausalTemplateSize = 2048;
constexpr uint64_t kMixedQueryTile = 128;
constexpr uint64_t kLseAlign = 8;
constexpr int64_t kMaxBatchSize = 65535;
constexpr int64_t kMaxHeadCount = 256;
constexpr int64_t kMaxGqaGroupSize = 64;
constexpr int64_t kStandardDecodeMaxSeqlenQ = 16;

// Matches InOutLayoutType_* indices in quant_flash_attn_common_def.h.
enum class QueryLayout : uint8_t { BSND = 0, BNSD = 1, TND = 2 };

// Matches KvLayoutType_* indices in quant_flash_attn_common_def.h.
enum class KvLayout : uint8_t { NON_PA = 0, PA_BBND = 1, PA_BNBD = 2, PA_NZ = 3 };

struct TilingAttributes {
    float softmaxScale;
    int64_t maskMode;
    int64_t maxSeqQ;
    int64_t maxSeqKv;
    bool returnLse;
    uint8_t quantSchema;
    QueryLayout qLayout;
    bool qDescalePacked;
    KvLayout kvLayout;
    bool staticVScale;
};

struct QkvShapes {
    const gert::Shape* key;
    const gert::Shape* value;
    const gert::Shape* kDescale;
    const gert::Shape* vDescale;
    int64_t batchFromQ;
    int64_t seqQ;
    int64_t seqKv;
    int64_t tokens;
    int64_t kvTokens;
    int64_t headDim;
    int64_t pageSize;
    int64_t kvHeads;
    int64_t groups;
};

struct ScheduleInputs {
    int64_t batch;
    int64_t pagesPerBatch;
    bool hasCuSeqlensQ;
    bool hasCuSeqlensKv;
    bool hasSequsedQ;
    bool hasSequsedKv;
    bool hasExplicitMask;
};

bool ValidDimension(int64_t value)
{
    return value > 0 && value <= std::numeric_limits<int32_t>::max();
}

bool ValidHeadDim(int64_t value)
{
    return value == 128 || value == 256;
}

bool ValidPageSize(int64_t size)
{
    return size >= 64 && size <= 1024 && (size & (size - 1)) == 0;
}

bool IsPagedKv(KvLayout layout)
{
    return layout != KvLayout::NON_PA;
}

bool UseDecodeMode(const TilingAttributes& attrs, int64_t groups)
{
    if (attrs.qLayout == QueryLayout::BNSD) {
        return false;
    }
    if (attrs.qDescalePacked) {
        return true;
    }
    return groups > 1 && attrs.maxSeqQ > 0 && attrs.maxSeqQ <= kStandardDecodeMaxSeqlenQ;
}

bool ShapeIs(const gert::Shape* shape, std::initializer_list<int64_t> dimensions)
{
    if (shape == nullptr || shape->GetDimNum() != dimensions.size()) {
        return false;
    }
    size_t axis = 0;
    for (const int64_t dimension : dimensions) {
        if (shape->GetDim(axis++) != dimension) {
            return false;
        }
    }
    return true;
}

const gert::Shape* InputShape(gert::TilingContext* context, uint32_t index)
{
    const auto* shape = context->GetInputShape(index);
    return shape == nullptr ? nullptr : &shape->GetStorageShape();
}

const gert::Shape* OptionalShape(gert::TilingContext* context, uint32_t index)
{
    const auto* tensor = context->GetOptionalInputTensor(index);
    return tensor == nullptr ? nullptr : &tensor->GetStorageShape();
}

bool CheckContiguousView(gert::TilingContext* context, Input index, const gert::Shape& shape)
{
    if (!context->InputIsView(index)) {
        return true;
    }
    const auto* strides = context->GetInputStride(index);
    const auto rank = shape.GetDimNum();
    if (strides == nullptr || strides->GetDimNum() != rank) {
        return false;
    }
    int64_t inner = 1;
    for (size_t axis = rank; axis-- > 0;) {
        const auto stride = strides->GetStride(axis);
        if (stride <= 0 || (shape.GetDim(axis) != 1 && stride != inner)) {
            return false;
        }
        inner *= shape.GetDim(axis);
    }
    return true;
}

bool ReadPageStrides(gert::TilingContext* context, Input index, const gert::Shape& shape, bool headMajor,
                     StridesParams& result)
{
    if (!context->InputIsView(index)) {
        return true;
    }
    const auto* strides = context->GetInputStride(index);
    const auto rank = shape.GetDimNum();
    if (strides == nullptr || strides->GetDimNum() != rank) {
        return false;
    }
    // NB/NZ views can have independent page and KV-head strides. BBND heads remain interleaved.
    const size_t firstContiguousAxis = headMajor ? 2 : 1;
    int64_t innerElements = 1;
    for (size_t axis = rank; axis-- > firstContiguousAxis;) {
        const auto stride = strides->GetStride(axis);
        if (stride <= 0 || (shape.GetDim(axis) != 1 && stride != innerElements)) {
            return false;
        }
        innerElements *= shape.GetDim(axis);
    }
    const auto pageStride = strides->GetStride(0);
    const auto headStride = strides->GetStride(1);
    // C4 reads payload bytes and E8M0 pairs by dividing the logical outer strides by two.
    if (pageStride < innerElements || pageStride % 2 != 0 ||
        (headMajor &&
         (headStride <= 0 || headStride % 2 != 0 || (shape.GetDim(1) > 1 && headStride < innerElements)))) {
        return false;
    }
    result.bnStride = static_cast<uint64_t>(pageStride);
    result.n2Stride = static_cast<uint64_t>(headStride);
    return true;
}

ge::graphStatus TilingError(const char* reason)
{
    std::fprintf(stderr, "FiQuantFlashAttn tiling: %s\n", reason);
    return ge::GRAPH_FAILED;
}

ge::graphStatus ParseAttributes(gert::TilingContext* context, TilingAttributes& result)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return TilingError("missing attributes");
    }
    const auto* quantMode = attrs->GetAttrPointer<int64_t>(QUANT_MODE);
    const auto* scale = attrs->GetAttrPointer<float>(SOFTMAX_SCALE);
    const auto* maskMode = attrs->GetAttrPointer<int64_t>(MASK_MODE);
    const auto* winLeft = attrs->GetAttrPointer<int64_t>(WIN_LEFT);
    const auto* winRight = attrs->GetAttrPointer<int64_t>(WIN_RIGHT);
    const auto* maxQ = attrs->GetAttrPointer<int64_t>(MAX_SEQLEN_Q);
    const auto* maxKv = attrs->GetAttrPointer<int64_t>(MAX_SEQLEN_KV);
    const auto* qLayoutStr = attrs->GetAttrPointer<char>(LAYOUT_Q);
    const auto* qScaleLayoutStr = attrs->GetAttrPointer<char>(LAYOUT_Q_DESCALE);
    const auto* kvLayoutStr = attrs->GetAttrPointer<char>(LAYOUT_KV);
    const auto* outLayoutStr = attrs->GetAttrPointer<char>(LAYOUT_OUT);
    const auto* returnLse = attrs->GetAttrPointer<bool>(RETURN_SOFTMAX_LSE);
    const auto* quantSchema = attrs->GetAttrPointer<int64_t>(QUANT_SCHEMA);

    if (quantMode == nullptr || (*quantMode != kC4A4 && *quantMode != kC4A4StaticVScale) || scale == nullptr ||
        !std::isfinite(*scale) || *scale <= 0 || maskMode == nullptr ||
        (*maskMode != kNoMask && *maskMode != kCausal) || winLeft == nullptr || *winLeft != -1 || winRight == nullptr ||
        *winRight != -1 || maxQ == nullptr || (*maxQ != -1 && !ValidDimension(*maxQ)) || maxKv == nullptr ||
        (*maxKv != -1 && !ValidDimension(*maxKv)) || returnLse == nullptr || quantSchema == nullptr ||
        *quantSchema < 0 || *quantSchema > 2) {
        return TilingError("expected C4A4 mode 5 or 14, schema 0..2, positive scale and mask mode 0 or 3");
    }
    if (qLayoutStr == nullptr || outLayoutStr == nullptr || kvLayoutStr == nullptr || qScaleLayoutStr == nullptr) {
        return TilingError("missing layout attributes");
    }
    QueryLayout qLayout;
    if (std::strcmp(qLayoutStr, "TND") == 0) {
        qLayout = QueryLayout::TND;
    } else if (std::strcmp(qLayoutStr, "BSND") == 0) {
        qLayout = QueryLayout::BSND;
    } else if (std::strcmp(qLayoutStr, "BNSD") == 0) {
        qLayout = QueryLayout::BNSD;
    } else {
        return TilingError("expected TND, BSND or BNSD query layout");
    }
    if (std::strcmp(outLayoutStr, qLayoutStr) != 0) {
        return TilingError("layout_out must match layout_q");
    }
    const bool staticVScale = *quantMode == kC4A4StaticVScale;

    bool qDescalePacked = false;
    if (qLayout == QueryLayout::TND) {
        qDescalePacked = std::strcmp(qScaleLayoutStr, "N2TGD") == 0;
        if (!qDescalePacked && std::strcmp(qScaleLayoutStr, "TND") != 0) {
            return TilingError("TND query expects TND or N2TGD q_descale");
        }
    } else if (qLayout == QueryLayout::BSND) {
        qDescalePacked = std::strcmp(qScaleLayoutStr, "BN2SGD") == 0;
        if (!qDescalePacked && std::strcmp(qScaleLayoutStr, "BSND") != 0) {
            return TilingError("BSND query expects BSND or BN2SGD q_descale");
        }
    } else {
        if (std::strcmp(qScaleLayoutStr, "BNSD") != 0) {
            return TilingError("BNSD query expects BNSD q_descale");
        }
    }

    KvLayout kvLayout;
    if (std::strcmp(kvLayoutStr, "PA_NZ") == 0) {
        kvLayout = KvLayout::PA_NZ;
    } else if (std::strcmp(kvLayoutStr, "PA_BNBD") == 0) {
        kvLayout = KvLayout::PA_BNBD;
    } else if (std::strcmp(kvLayoutStr, "PA_BBND") == 0) {
        kvLayout = KvLayout::PA_BBND;
    } else if (std::strcmp(kvLayoutStr, qLayoutStr) == 0) {
        kvLayout = KvLayout::NON_PA;
    } else {
        return TilingError("expected PA_BBND/PA_BNBD/PA_NZ or non-paged KV matching layout_q");
    }

    result = {*scale,  *maskMode,      *maxQ,    *maxKv,      *returnLse, static_cast<uint8_t>(*quantSchema),
              qLayout, qDescalePacked, kvLayout, staticVScale};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseQkvShapes(gert::TilingContext* context, const TilingAttributes& attrs, QkvShapes& result)
{
    const auto* q = InputShape(context, Q);
    const auto* k = InputShape(context, K);
    const auto* v = InputShape(context, V);
    const auto* qScale = InputShape(context, Q_DESCALE);
    const auto* kScale = InputShape(context, K_DESCALE);
    const auto* vScale = InputShape(context, V_DESCALE);
    if (q == nullptr || k == nullptr || v == nullptr || qScale == nullptr || kScale == nullptr || vScale == nullptr) {
        return TilingError("missing Q/K/V or descale tensor");
    }

    int64_t batchFromQ = -1;
    int64_t seqQ = -1;
    int64_t tokens = 0;
    int64_t qHeads = 0;
    int64_t d = 0;
    if (attrs.qLayout == QueryLayout::TND) {
        if (q->GetDimNum() != 3) {
            return TilingError("TND Q must be 3D");
        }
        tokens = q->GetDim(0);
        qHeads = q->GetDim(1);
        d = q->GetDim(2);
    } else if (attrs.qLayout == QueryLayout::BSND) {
        if (q->GetDimNum() != 4) {
            return TilingError("BSND Q must be 4D");
        }
        batchFromQ = q->GetDim(0);
        seqQ = q->GetDim(1);
        qHeads = q->GetDim(2);
        d = q->GetDim(3);
        if (!ValidDimension(batchFromQ) || !ValidDimension(seqQ) || batchFromQ > kMaxBatchSize ||
            !ValidDimension(batchFromQ * seqQ)) {
            return TilingError("invalid BSND Q batch or sequence length");
        }
        tokens = batchFromQ * seqQ;
    } else {
        if (q->GetDimNum() != 4) {
            return TilingError("BNSD Q must be 4D");
        }
        batchFromQ = q->GetDim(0);
        qHeads = q->GetDim(1);
        seqQ = q->GetDim(2);
        d = q->GetDim(3);
        if (!ValidDimension(batchFromQ) || !ValidDimension(seqQ) || batchFromQ > kMaxBatchSize ||
            !ValidDimension(batchFromQ * seqQ)) {
            return TilingError("invalid BNSD Q batch or sequence length");
        }
        tokens = batchFromQ * seqQ;
    }

    if (!ValidDimension(tokens) || !ValidDimension(qHeads) || !ValidHeadDim(d)) {
        return TilingError("invalid Q dimensions");
    }

    int64_t pageSize = 0;
    int64_t kvHeads = 0;
    int64_t seqKv = -1;
    int64_t kvTokens = 0;
    bool validKv = false;
    bool validKScale = false;
    bool validVScale = false;

    if (IsPagedKv(attrs.kvLayout)) {
        const bool nz = attrs.kvLayout == KvLayout::PA_NZ;
        const bool bnbd = attrs.kvLayout == KvLayout::PA_BNBD;
        const bool headMajor = nz || bnbd;
        if (k->GetDimNum() != (nz ? 5 : 4)) {
            return TilingError("invalid paged K rank");
        }
        const auto pages = k->GetDim(0);
        pageSize = k->GetDim(nz ? 3 : bnbd ? 2 : 1);
        kvHeads = k->GetDim(headMajor ? 1 : 2);
        if (!ValidDimension(pages) || !ValidPageSize(pageSize) || !ValidDimension(kvHeads)) {
            return TilingError("invalid paged KV page size or head count");
        }
        validKv = nz ? ShapeIs(k, {pages, kvHeads, d / 64, pageSize, 64}) &&
                           ShapeIs(v, {pages, kvHeads, d / 64, pageSize, 64})
                  : bnbd ? ShapeIs(k, {pages, kvHeads, pageSize, d}) && ShapeIs(v, {pages, kvHeads, pageSize, d})
                         : ShapeIs(k, {pages, pageSize, kvHeads, d}) && ShapeIs(v, {pages, pageSize, kvHeads, d});
        validKScale = nz     ? ShapeIs(kScale, {pages, kvHeads, pageSize / 16, d / 64, 16, 2})
                      : bnbd ? ShapeIs(kScale, {pages, kvHeads, pageSize, d / 64, 2})
                             : ShapeIs(kScale, {pages, pageSize, kvHeads, d / 64, 2});
        validVScale = attrs.staticVScale ? ShapeIs(vScale, {kvHeads, d, 2})
                      : nz               ? ShapeIs(vScale, {pages, kvHeads, d / 16, pageSize / 64, 16, 2})
                      : bnbd             ? ShapeIs(vScale, {pages, kvHeads, pageSize / 64, d, 2})
                                         : ShapeIs(vScale, {pages, pageSize / 64, kvHeads, d, 2});
    } else if (attrs.qLayout == QueryLayout::TND) {
        if (k->GetDimNum() != 3) {
            return TilingError("dense TND K must be 3D");
        }
        kvTokens = k->GetDim(0);
        kvHeads = k->GetDim(1);
        if (!ValidDimension(kvTokens) || !ValidDimension(kvHeads)) {
            return TilingError("invalid dense TND KV dimensions");
        }
        validKv = ShapeIs(k, {kvTokens, kvHeads, d}) && ShapeIs(v, {kvTokens, kvHeads, d});
        validKScale = ShapeIs(kScale, {kvTokens, kvHeads, d / 64, 2});
        if (attrs.staticVScale) {
            validVScale = ShapeIs(vScale, {kvHeads, d, 2});
        } else {
            validVScale = vScale->GetDimNum() == 4 && ValidDimension(vScale->GetDim(0)) &&
                          vScale->GetDim(1) == kvHeads && vScale->GetDim(2) == d && vScale->GetDim(3) == 2;
        }
    } else if (attrs.qLayout == QueryLayout::BSND) {
        if (k->GetDimNum() != 4) {
            return TilingError("dense BSND K must be 4D");
        }
        seqKv = k->GetDim(1);
        kvHeads = k->GetDim(2);
        if (!ValidDimension(seqKv) || !ValidDimension(kvHeads) || !ValidDimension(batchFromQ * seqKv)) {
            return TilingError("invalid dense BSND KV dimensions");
        }
        kvTokens = batchFromQ * seqKv;
        const int64_t vScaleBlocks = (seqKv + 63) / 64;
        validKv = ShapeIs(k, {batchFromQ, seqKv, kvHeads, d}) && ShapeIs(v, {batchFromQ, seqKv, kvHeads, d});
        validKScale = ShapeIs(kScale, {batchFromQ, seqKv, kvHeads, d / 64, 2});
        validVScale = attrs.staticVScale ? ShapeIs(vScale, {kvHeads, d, 2})
                                         : ShapeIs(vScale, {batchFromQ, vScaleBlocks, kvHeads, d, 2});
    } else {
        if (k->GetDimNum() != 4) {
            return TilingError("dense BNSD K must be 4D");
        }
        kvHeads = k->GetDim(1);
        seqKv = k->GetDim(2);
        if (!ValidDimension(seqKv) || !ValidDimension(kvHeads) || !ValidDimension(batchFromQ * seqKv)) {
            return TilingError("invalid dense BNSD KV dimensions");
        }
        kvTokens = batchFromQ * seqKv;
        const int64_t vScaleBlocks = (seqKv + 63) / 64;
        validKv = ShapeIs(k, {batchFromQ, kvHeads, seqKv, d}) && ShapeIs(v, {batchFromQ, kvHeads, seqKv, d});
        validKScale = ShapeIs(kScale, {batchFromQ, kvHeads, seqKv, d / 64, 2});
        validVScale = attrs.staticVScale ? ShapeIs(vScale, {kvHeads, d, 2})
                                         : ShapeIs(vScale, {batchFromQ, kvHeads, vScaleBlocks, d, 2});
    }

    if (qHeads % kvHeads != 0) {
        return TilingError("num_heads_q must be divisible by num_heads_kv");
    }
    const auto groups = qHeads / kvHeads;
    if (qHeads > kMaxHeadCount || kvHeads > kMaxHeadCount || groups > kMaxGqaGroupSize) {
        return TilingError("expected at most 256 Q and KV heads and 64 Q heads per KV head");
    }

    bool validQScale = false;
    if (attrs.qLayout == QueryLayout::TND) {
        validQScale = attrs.qDescalePacked ? ShapeIs(qScale, {kvHeads, tokens, groups, d / 64, 2})
                                           : ShapeIs(qScale, {tokens, qHeads, d / 64, 2});
    } else if (attrs.qLayout == QueryLayout::BSND) {
        validQScale = attrs.qDescalePacked ? ShapeIs(qScale, {batchFromQ, kvHeads, seqQ, groups, d / 64, 2})
                                           : ShapeIs(qScale, {batchFromQ, seqQ, qHeads, d / 64, 2});
    } else {
        validQScale = ShapeIs(qScale, {batchFromQ, qHeads, seqQ, d / 64, 2});
    }

    if (!validVScale) {
        return TilingError("v_descale shape does not match quant_mode and layout_kv");
    }
    if (!validKv || !validQScale || !validKScale) {
        return TilingError("invalid FP4 payload or E8M0 descale shape for the layout");
    }
    result = {k, v, kScale, vScale, batchFromQ, seqQ, seqKv, tokens, kvTokens, d, pageSize, kvHeads, groups};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseScheduleInputs(gert::TilingContext* context, const TilingAttributes& attrs, const QkvShapes& qkv,
                                    ScheduleInputs& result)
{
    const auto* table = OptionalShape(context, BLOCK_TABLE);
    const auto* cuQ = OptionalShape(context, CU_SEQLENS_Q);
    const auto* cuKv = OptionalShape(context, CU_SEQLENS_KV);
    const auto* usedQ = OptionalShape(context, SEQUSED_Q);
    const auto* usedKv = OptionalShape(context, SEQUSED_KV);
    const auto* mask = OptionalShape(context, ATTN_MASK);
    const auto* metadata = InputShape(context, METADATA);
    if (metadata == nullptr || metadata->GetDimNum() != 2 || metadata->GetDim(0) != 1 ||
        metadata->GetDim(1) < METADATA_STRIDE) {
        return TilingError("metadata must be [1, C] with room for the FA/FD header");
    }

    int64_t batch = 0;
    if (attrs.qLayout == QueryLayout::TND) {
        if (cuQ == nullptr || cuQ->GetDimNum() != 1 || cuQ->GetDim(0) < 2) {
            return TilingError("TND query requires cu_seqlens_q[B+1]");
        }
        batch = cuQ->GetDim(0) - 1;
    } else {
        if (cuQ != nullptr) {
            return TilingError("BSND/BNSD query does not accept cu_seqlens_q");
        }
        batch = qkv.batchFromQ;
    }
    if (!ValidDimension(batch) || batch > kMaxBatchSize) {
        return TilingError("batch size must be in [1, 65535]");
    }
    if (usedQ != nullptr && !ShapeIs(usedQ, {batch})) {
        return TilingError("seqused_q must have shape [B]");
    }

    int64_t pagesPerBatch = 0;
    if (IsPagedKv(attrs.kvLayout)) {
        if (table == nullptr || table->GetDimNum() != 2 || table->GetDim(0) != batch ||
            !ValidDimension(table->GetDim(1)) || !ValidDimension(qkv.pageSize * table->GetDim(1))) {
            return TilingError("paged KV requires block_table[B, Pmax]");
        }
        if (cuKv != nullptr) {
            return TilingError("paged KV does not accept cu_seqlens_kv");
        }
        if (!ShapeIs(usedKv, {batch})) {
            return TilingError("paged KV requires seqused_kv[B]");
        }
        pagesPerBatch = table->GetDim(1);
    } else {
        if (table != nullptr) {
            return TilingError("non-paged KV does not accept block_table");
        }
        if (attrs.qLayout == QueryLayout::TND) {
            if (!ShapeIs(cuKv, {batch + 1})) {
                return TilingError("dense TND KV requires cu_seqlens_kv[B+1]");
            }
        } else {
            if (cuKv != nullptr) {
                return TilingError("dense BSND/BNSD KV does not accept cu_seqlens_kv");
            }
        }
        if (usedKv != nullptr && !ShapeIs(usedKv, {batch})) {
            return TilingError("seqused_kv must have shape [B]");
        }
    }

    bool hasExplicitMask = false;
    if (attrs.maskMode == kNoMask) {
        if (mask != nullptr) {
            return TilingError("mask_mode=0 does not accept attn_mask");
        }
    } else {
        // mask_mode=3: attn_mask==nullptr runs implicit right-down causal;
        // non-null INT8 [2048, 2048] runs explicit mask in crossing windows.
        if (mask != nullptr) {
            if (!ShapeIs(mask, {kCausalTemplateSize, kCausalTemplateSize})) {
                return TilingError("causal explicit attn_mask must have shape [2048, 2048]");
            }
            hasExplicitMask = true;
        }
    }

    for (const auto input : {P_SCALE, SINKS}) {
        if (OptionalShape(context, input) != nullptr) {
            return TilingError("unsupported optional input for C4A4");
        }
    }
    result = {batch,          pagesPerBatch, cuQ != nullptr, cuKv != nullptr, usedQ != nullptr, usedKv != nullptr,
              hasExplicitMask};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcNumBlocks(platform_ascendc::PlatformAscendC& platform, uint32_t& aiv, uint32_t& blockDim)
{
    const auto aic = platform.GetCoreNumAic();
    aiv = platform.GetCoreNumAiv();
    if (aic == 0 || aiv / aic != 2 || aiv % aic != 0) {
        return TilingError("expected one AIC per two AIVs");
    }
    blockDim = platform.CalcTschBlockDim(aiv, aic, aiv);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcWorkspaceSize(uint32_t aiv, uint32_t blockDim, int64_t headDim,
                                  QuantFlashAttnWorkspaceParams& params, uint64_t& scratchBytes)
{
    // Match the source host tiler: compile and provision the FD-capable variant,
    // then let the metadata header enable or bypass its FD reduction at run time.
    const uint64_t accumOut = uint64_t{blockDim} * 2 * kMixedQueryTile * headDim;
    const uint64_t logSumExp = uint64_t{blockDim} * 2 * kMixedQueryTile * kLseAlign;
    if (blockDim == 0 || accumOut > UINT32_MAX || logSumExp > UINT32_MAX) {
        return TilingError("invalid block dimension or FP32 partial workspace");
    }
    params = {static_cast<uint32_t>(accumOut), static_cast<uint32_t>(logSumExp)};
    // Two paged matmul descriptors, double-buffered per AIV, plus 2 KiB per AIC for
    // standard-layout ND q_descale staging when G is not a multiple of 16.
    scratchBytes = uint64_t{aiv} * 2 * 2 * 64 + (accumOut + 2 * logSumExp) * sizeof(float) + uint64_t{blockDim} * 2048U;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FillTilingData(gert::TilingContext* context, const TilingAttributes& attrs, const QkvShapes& qkv,
                               const ScheduleInputs& inputs, uint32_t blockDim, QuantFlashAttnTilingData& data)
{
    auto& base = data.baseTiling.quantFlashAttnBaseParams;
    if (attrs.staticVScale && context->InputIsView(V_DESCALE)) {
        const auto* strides = context->GetInputStride(V_DESCALE);
        if (strides == nullptr || strides->GetDimNum() != 3 || strides->GetStride(2) != 1 ||
            strides->GetStride(1) != 2 || (qkv.kvHeads > 1 && strides->GetStride(0) != 2 * qkv.headDim)) {
            return TilingError("static v_descale must be contiguous [Hkv, D, 2]");
        }
    }
    if (IsPagedKv(attrs.kvLayout)) {
        const bool headMajor = attrs.kvLayout != KvLayout::PA_BBND;
        if (!ReadPageStrides(context, K, *qkv.key, headMajor, base.keyStrides) ||
            !ReadPageStrides(context, V, *qkv.value, headMajor, base.valueStrides) ||
            !ReadPageStrides(context, K_DESCALE, *qkv.kDescale, headMajor, base.kDescaleStrides) ||
            (!attrs.staticVScale &&
             !ReadPageStrides(context, V_DESCALE, *qkv.vDescale, headMajor, base.vDescaleStrides))) {
            return TilingError("expected contiguous page interiors, with paired strides on the page and head axes");
        }
    } else {
        if (!CheckContiguousView(context, K, *qkv.key) || !CheckContiguousView(context, V, *qkv.value) ||
            !CheckContiguousView(context, K_DESCALE, *qkv.kDescale) ||
            (!attrs.staticVScale && !CheckContiguousView(context, V_DESCALE, *qkv.vDescale))) {
            return TilingError("non-paged KV and descale tensors must be contiguous");
        }
    }

    base.bSize = static_cast<uint32_t>(inputs.batch);
    base.t1Size = static_cast<uint32_t>(qkv.tokens);
    base.t2Size = static_cast<uint32_t>(qkv.kvTokens);
    base.n2Size = static_cast<uint32_t>(qkv.kvHeads);
    base.gSize = static_cast<uint32_t>(qkv.groups);
    base.s1Size =
        attrs.qLayout == QueryLayout::TND ? static_cast<uint32_t>(attrs.maxSeqQ) : static_cast<uint32_t>(qkv.seqQ);
    base.s2Size = IsPagedKv(attrs.kvLayout)           ? static_cast<uint32_t>(qkv.pageSize * inputs.pagesPerBatch)
                  : attrs.qLayout == QueryLayout::TND ? static_cast<uint32_t>(attrs.maxSeqKv)
                                                      : static_cast<uint32_t>(qkv.seqKv);
    base.dSize = base.dSizeV = static_cast<uint32_t>(qkv.headDim);
    base.cuSeqLensQSize = inputs.hasCuSeqlensQ ? base.bSize : 0U;
    base.cuSeqLensKVSize = inputs.hasCuSeqlensKv ? base.bSize : 0U;
    base.seqUsedQSize = inputs.hasSequsedQ ? base.bSize : 0U;
    base.seqUsedKvSize = inputs.hasSequsedKv ? base.bSize : 0U;
    base.scaleValue = attrs.softmaxScale;
    base.iscuSeqLengthsNull = inputs.hasCuSeqlensQ ? 0U : 1U;
    base.iscuSeqLengthsKVNull = inputs.hasCuSeqlensKv ? 0U : 1U;
    base.isSoftMaxLseEnable = attrs.returnLse;
    base.quantSchema = attrs.quantSchema;
    base.coreNum = blockDim;
    base.outputLayout = static_cast<uint32_t>(attrs.qLayout);
    base.isQDescalePacked = attrs.qDescalePacked ? 1U : 0U;
    base.hasExplicitMask = inputs.hasExplicitMask ? 1U : 0U;

    auto& maskParams = data.baseTiling.quantFlashAttnAttenMaskParams;
    maskParams.sparseMode = static_cast<uint8_t>(attrs.maskMode);
    maskParams.winLefts = maskParams.winRights = INT32_MAX;
    if (attrs.maskMode == kCausal && inputs.hasExplicitMask) {
        maskParams.attenMaskS1Size = maskParams.attenMaskS2Size = kCausalTemplateSize;
    }
    auto& page = data.baseTiling.quantFlashAttnPageAttentionParams;
    if (IsPagedKv(attrs.kvLayout)) {
        page.paLayoutType = attrs.kvLayout == KvLayout::PA_NZ ? 2U : attrs.kvLayout == KvLayout::PA_BBND ? 1U : 0U;
        page.blockSize = static_cast<uint32_t>(qkv.pageSize);
        page.maxBlockNumPerBatch = static_cast<uint32_t>(inputs.pagesPerBatch);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t GenTilingKey(const TilingAttributes& attrs, int64_t headDim, int64_t groups)
{
    const uint64_t inOutLayout = attrs.qLayout == QueryLayout::BSND   ? InOutLayoutType_BSND_BSND
                                 : attrs.qLayout == QueryLayout::BNSD ? InOutLayoutType_BNSD_BNSD
                                                                      : InOutLayoutType_TND_TND;
    const uint64_t config = headDim == 256 ? Config_S1Aligned128_S2Aligned128_DAligned256_DVAligned256
                                           : Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128;
    const uint64_t mode = UseDecodeMode(attrs, groups) ? QFA_MXFP4_FP32_DECODE : QFA_MXFP4_FP32_PREFILL;
    const uint64_t kvLayout = static_cast<uint64_t>(attrs.kvLayout);
    return GET_TPL_TILING_KEY(inOutLayout, config, mode, attrs.maskMode == kCausal, kvLayout, true, attrs.staticVScale);
}
}  // namespace

ge::graphStatus FiQuantFlashAttnTiling(gert::TilingContext* context)
{
    TilingAttributes attrs{};
    QkvShapes qkv{};
    ScheduleInputs inputs{};
    if (ParseAttributes(context, attrs) != ge::GRAPH_SUCCESS ||
        ParseQkvShapes(context, attrs, qkv) != ge::GRAPH_SUCCESS ||
        ParseScheduleInputs(context, attrs, qkv, inputs) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<QuantFlashAttnTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (platformInfo == nullptr || tiling == nullptr || workspace == nullptr) {
        return TilingError("missing platform, tiling buffer or workspace slot");
    }

    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint32_t aiv = 0;
    uint32_t blockDim = 0;
    uint64_t scratchBytes = 0;
    QuantFlashAttnTilingData data{};
    if (CalcNumBlocks(platform, aiv, blockDim) != ge::GRAPH_SUCCESS ||
        CalcWorkspaceSize(aiv, blockDim, qkv.headDim, data.baseTiling.quantFlashAttnWorkspaceParams, scratchBytes) !=
            ge::GRAPH_SUCCESS ||
        FillTilingData(context, attrs, qkv, inputs, blockDim, data) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetScheduleMode(kScheduleBatchMode) != ge::GRAPH_SUCCESS) {
        return TilingError("failed to select batch scheduling");
    }
    *tiling = data;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(GenTilingKey(attrs, qkv.headDim, qkv.groups));
    workspace[0] = platform.GetLibApiWorkSpaceSize() + scratchBytes;
    return ge::GRAPH_SUCCESS;
}
}  // namespace quant_flash_attn_host

IMPL_OP_OPTILING(FiQuantFlashAttn).Tiling(quant_flash_attn_host::FiQuantFlashAttnTiling);
