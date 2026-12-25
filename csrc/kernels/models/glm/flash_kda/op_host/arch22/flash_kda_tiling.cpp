/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../flash_kda_contract.h"
#include "../../op_kernel/flash_kda_tiling_key.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdio>
#include <cstring>

namespace optiling {
BEGIN_TILING_DATA_DEF(FiGlmFlashKdaTilingData)
TILING_DATA_FIELD_DEF(uint64_t, heads);
TILING_DATA_FIELD_DEF(uint64_t, chunks);
TILING_DATA_FIELD_DEF(uint64_t, dual);
TILING_DATA_FIELD_DEF(uint64_t, hasInitial);
TILING_DATA_FIELD_DEF(uint64_t, exportState);
TILING_DATA_FIELD_DEF(uint64_t, sequences);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, cu);
TILING_DATA_FIELD_DEF(uint64_t, version);
TILING_DATA_FIELD_DEF(uint64_t, family);
TILING_DATA_FIELD_DEF(uint64_t, activeAic);
TILING_DATA_FIELD_DEF(uint64_t, scoreAic);
TILING_DATA_FIELD_DEF(uint64_t, consumerAic);
TILING_DATA_FIELD_DEF(uint64_t, prepareAiv);
TILING_DATA_FIELD_DEF(uint64_t, consumerAiv);
TILING_DATA_FIELD_DEF(uint64_t, valueBands);
TILING_DATA_FIELD_DEF(uint64_t, slots);
TILING_DATA_FIELD_DEF(uint64_t, logicalTasks);
TILING_DATA_FIELD_DEF(uint64_t, layoutId);
TILING_DATA_FIELD_DEF(uint64_t, stateVersion);
TILING_DATA_FIELD_DEF(uint64_t, stateVFirst);
TILING_DATA_FIELD_DEF(uint64_t, stateSeedOffset);
TILING_DATA_FIELD_DEF(uint64_t, stateFinalOffset);
TILING_DATA_FIELD_DEF(uint64_t, lowerBits);
TILING_DATA_FIELD_DEF(uint64_t, roundsOffset);
TILING_DATA_FIELD_DEF(uint64_t, metadataVersion);
TILING_DATA_FIELD_DEF(uint64_t, tokenBegin);
TILING_DATA_FIELD_DEF(uint64_t, countsOffset);
TILING_DATA_FIELD_DEF(uint64_t, ckptEnabled);
TILING_DATA_FIELD_DEF(uint64_t, ckptOffset);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FiGlmFlashKda, FiGlmFlashKdaTilingData)

struct FiGlmFlashKdaCompileInfo {};

ge::graphStatus TilingFiGlmFlashKda(gert::TilingContext* context)
{
    using namespace FiGlmFlashKdaSdk;
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* scalePtr = attrs->GetAttrPointer<float>(0);
    const auto* lowerPtr = attrs->GetAttrPointer<float>(1);
    const auto* epsPtr = attrs->GetAttrPointer<float>(2);
    const auto* stateVFirstPtr = attrs->GetAttrPointer<bool>(3);
    const auto* exportStatePtr = attrs->GetAttrPointer<bool>(4);
    const auto* cuHostAttr = attrs->GetListInt(5);
    const auto* outputCkptPtr = attrs->GetAttrPointer<bool>(6);
    if (scalePtr == nullptr || lowerPtr == nullptr || epsPtr == nullptr || stateVFirstPtr == nullptr ||
        exportStatePtr == nullptr || outputCkptPtr == nullptr ||
        !FiGlmFlashKdaContract::PackedScalars(*scalePtr, *lowerPtr, *epsPtr)) {
        std::fprintf(stderr, "FiGlmFlashKda: invalid attributes\n");
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < 8; ++i) {
        const auto* desc = i == 7 ? context->GetOutputDesc(0) : context->GetInputDesc(i);
        const auto* shape = i == 7 ? context->GetOutputShape(0) : context->GetInputShape(i);
        if (desc == nullptr || shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto expected = (i < 3 || i == 7) ? ge::DT_BF16 : ge::DT_FLOAT;
        if (desc->GetDataType() != expected || desc->GetStorageFormat() != ge::FORMAT_ND ||
            desc->GetOriginFormat() != ge::FORMAT_ND) {
            std::fprintf(stderr, "FiGlmFlashKda: tensor %zu dtype/format mismatch\n", i);
            return ge::GRAPH_FAILED;
        }
    }
    const auto& q = context->GetInputShape(0)->GetOriginShape();
    if (!FiGlmFlashKdaContract::QueryShape(q)) {
        std::fprintf(stderr, "FiGlmFlashKda: unsupported q shape\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens = q.GetDim(1);
    const int64_t heads = q.GetDim(2);
    for (size_t i = 0; i < 8; ++i) {
        const auto* shape = i == 7 ? context->GetOutputShape(0) : context->GetInputShape(i);
        if (!FiGlmFlashKdaContract::DataShape(shape->GetOriginShape(), i, tokens, heads)) {
            std::fprintf(stderr, "FiGlmFlashKda: tensor %zu shape mismatch\n", i);
            return ge::GRAPH_FAILED;
        }
    }

    const auto* cuDesc = context->GetOptionalInputDesc(8);
    const auto* cuShape = context->GetOptionalInputShape(8);
    const int64_t* cuValues = nullptr;
    size_t cuCount = 0;
    if (cuDesc != nullptr) {
        if (cuShape == nullptr || cuDesc->GetDataType() != ge::DT_INT64 ||
            cuDesc->GetStorageFormat() != ge::FORMAT_ND || cuShape->GetStorageShape().GetDimNum() != 1) {
            std::fprintf(stderr, "FiGlmFlashKda: invalid cu_seqlens descriptor\n");
            return ge::GRAPH_FAILED;
        }
        cuCount = size_t(cuShape->GetStorageShape().GetDim(0));
        if (cuCount < 2 || cuCount > size_t(tokens) + 1 || cuHostAttr == nullptr || cuHostAttr->GetSize() != cuCount) {
            std::fprintf(stderr, "FiGlmFlashKda: cu_seqlens_host mismatch\n");
            return ge::GRAPH_FAILED;
        }
        cuValues = cuHostAttr->GetData();
        if (cuValues == nullptr) {
            return ge::GRAPH_FAILED;
        }
    } else if (cuHostAttr != nullptr && cuHostAttr->GetSize() != 0 &&
               !(cuHostAttr->GetSize() == 1 && cuHostAttr->GetData() != nullptr && cuHostAttr->GetData()[0] == 0)) {
        std::fprintf(stderr,
                     "FiGlmFlashKda: cu_seqlens_host must be empty or sentinel [0] when cu_seqlens is omitted\n");
        return ge::GRAPH_FAILED;
    }

    FiGlmFlashKdaContract::Variant variant;
    const auto err = FiGlmFlashKdaContract::Metadata(tokens, heads, cuValues, cuCount, variant);
    if (err != FiGlmFlashKdaContract::Error::None) {
        std::fprintf(stderr, "FiGlmFlashKda: %s\n", FiGlmFlashKdaContract::Reason(err));
        return ge::GRAPH_FAILED;
    }

    const float lower = *lowerPtr;
    if (variant == FlashKdaC32Plan::Variant::H4Dense && FlashKdaC32Cp::ShouldUseCp(uint64_t(tokens), lower)) {
        variant = FlashKdaC32Plan::Variant::H4DenseCp;
    } else if (variant == FlashKdaC32Plan::Variant::H4Persistent &&
               FlashKdaC32Cp::PlanVarlenCp(cuValues, cuCount, lower).useCp) {
        variant = FlashKdaC32Plan::Variant::H4PersistentCp;
    }

    if (context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    FlashKdaC32Core::Capabilities caps{};
    caps.arch = platform.GetCurNpuArch() == NpuArch::DAV_2201 ? 2201 : 0;
    caps.aic = platform.GetCoreNumAic();
    caps.aiv = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, caps.ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, caps.l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, caps.l0a);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, caps.l0b);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, caps.l0c);

    FlashKdaC32Core::Packet packet{};
    FlashKdaC32Plan::Config config{};
    if (!FlashKdaC32Plan::MakeConfig(variant, tokens, heads, cuValues, cuCount, config) ||
        !FlashKdaC32Core::Select(caps, FiGlmFlashKdaContract::Family(variant), 0, packet.plan)) {
        std::fprintf(stderr, "FiGlmFlashKda: unsupported platform/CorePlan\n");
        return ge::GRAPH_FAILED;
    }

    config.hasInitial = (context->GetOptionalInputDesc(7) != nullptr);
    config.exportState = *exportStatePtr;
    const uint64_t sequences = config.sequences;
    for (size_t stateIndex = 0; stateIndex < 2; ++stateIndex) {
        const auto* desc = stateIndex == 0 ? context->GetOptionalInputDesc(7) : context->GetOutputDesc(1);
        const auto* shape = stateIndex == 0 ? context->GetOptionalInputShape(7) : context->GetOutputShape(1);
        if ((stateIndex == 0 && !config.hasInitial) || (stateIndex == 1 && !config.exportState)) {
            continue;
        }
        if (desc == nullptr || shape == nullptr || desc->GetDataType() != ge::DT_FLOAT ||
            desc->GetStorageFormat() != ge::FORMAT_ND) {
            std::fprintf(stderr, "FiGlmFlashKda: invalid state descriptor\n");
            return ge::GRAPH_FAILED;
        }
        const auto& st = shape->GetOriginShape();
        if (st.GetDimNum() != 4 || st.GetDim(0) != int64_t(sequences) || st.GetDim(1) != heads || st.GetDim(2) != 128 ||
            st.GetDim(3) != 128) {
            std::fprintf(stderr, "FiGlmFlashKda: state shape mismatch\n");
            return ge::GRAPH_FAILED;
        }
    }

    const bool ckptEnabled = *outputCkptPtr;
    const auto* ckptOffsetsDesc = context->GetOptionalInputDesc(9);
    const auto* ckptOffsetsShape = context->GetOptionalInputShape(9);
    if (ckptEnabled) {
        if (ckptOffsetsDesc == nullptr || ckptOffsetsShape == nullptr ||
            ckptOffsetsDesc->GetDataType() != ge::DT_INT64 || ckptOffsetsDesc->GetStorageFormat() != ge::FORMAT_ND ||
            ckptOffsetsShape->GetOriginShape().GetDimNum() != 1 ||
            ckptOffsetsShape->GetOriginShape().GetDim(0) != int64_t(sequences)) {
            std::fprintf(stderr, "FiGlmFlashKda: invalid checkpoint_offsets descriptor/shape\n");
            return ge::GRAPH_FAILED;
        }
        const auto* ckptOutDesc = context->GetOutputDesc(2);
        const auto* ckptOutShape = context->GetOutputShape(2);
        if (ckptOutDesc == nullptr || ckptOutShape == nullptr || ckptOutDesc->GetDataType() != ge::DT_FLOAT ||
            ckptOutDesc->GetStorageFormat() != ge::FORMAT_ND) {
            std::fprintf(stderr, "FiGlmFlashKda: invalid checkpoint_output descriptor\n");
            return ge::GRAPH_FAILED;
        }
        const auto& cs = ckptOutShape->GetOriginShape();
        if (cs.GetDimNum() != 4 || cs.GetDim(0) != int64_t(sequences) || cs.GetDim(1) != heads || cs.GetDim(2) != 128 ||
            cs.GetDim(3) != 128) {
            std::fprintf(stderr, "FiGlmFlashKda: checkpoint_output shape mismatch\n");
            return ge::GRAPH_FAILED;
        }
    } else if (ckptOffsetsDesc != nullptr) {
        std::fprintf(stderr, "FiGlmFlashKda: checkpoint_offsets requires output_checkpoint_state=true\n");
        return ge::GRAPH_FAILED;
    }

    std::memcpy(&packet, &config, sizeof(config));
    uint64_t userBytes = FlashKdaC32Plan::WorkspaceBytes(variant);
    packet.state = {FlashKdaC32Core::StateIOVersion, uint64_t(*stateVFirstPtr), 0, 0};
    std::memcpy(&packet.lowerBits, &lower, sizeof(lower));
    packet.metadataVersion = 1;
    packet.ckptEnabled = uint64_t(ckptEnabled);
    packet.ckptOffset = 0;
    const bool persistent =
        (variant == FlashKdaC32Plan::Variant::H4Persistent || variant == FlashKdaC32Plan::Variant::H8Persistent ||
         variant == FlashKdaC32Plan::Variant::H4PersistentCp);
    if (persistent) {
        packet.metadataVersion = 2;
        packet.countsOffset = FlashKdaC32Plan::WorkspaceBytes(variant) - 512;
        if (variant == FlashKdaC32Plan::Variant::H4Persistent || variant == FlashKdaC32Plan::Variant::H4PersistentCp) {
            const uint64_t maskBytes = FlashKdaC32Tail::Align512((sequences + 7) / 8);
            userBytes = packet.countsOffset + 512 + maskBytes;
        }
    }
    if (config.hasInitial) {
        packet.state.seedOffset = userBytes;
        userBytes += sequences * uint64_t(heads) * 32768;
    }
    if (config.exportState && persistent) {
        packet.state.finalOffset = config.hasInitial ? packet.state.seedOffset : userBytes;
        if (!config.hasInitial) {
            userBytes += sequences * uint64_t(heads) * 32768;
        }
    } else if (config.exportState && *stateVFirstPtr) {
        packet.state.finalOffset = userBytes;
        userBytes += sequences * uint64_t(heads) * 65536;
    }
    if (ckptEnabled) {
        packet.ckptOffset = userBytes;
        userBytes += sequences * uint64_t(heads) * 32768;
    }

    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < sizeof(packet) || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t tilingVariant = 0;
    switch (variant) {
        case FlashKdaC32Plan::Variant::H4Dense:
        case FlashKdaC32Plan::Variant::H4DenseTail:
            tilingVariant = 1;
            break;
        case FlashKdaC32Plan::Variant::H8Dense:
        case FlashKdaC32Plan::Variant::H8DenseTail:
            tilingVariant = 2;
            break;
        case FlashKdaC32Plan::Variant::H4Persistent:
        case FlashKdaC32Plan::Variant::H8Persistent:
            tilingVariant = 3;
            break;
        case FlashKdaC32Plan::Variant::H4DenseCp:
            tilingVariant = 4;
            break;
        case FlashKdaC32Plan::Variant::H4PersistentCp:
            tilingVariant = 5;
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    const uint64_t key = GET_TPL_TILING_KEY(tilingVariant);
    context->SetTilingKey(key);
    context->SetBlockDim(packet.plan.activeAic);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + userBytes;
    std::memcpy(raw->GetData(), &packet, sizeof(packet));
    raw->SetDataSize(sizeof(packet));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForFiGlmFlashKda(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FiGlmFlashKda)
    .Tiling(TilingFiGlmFlashKda)
    .TilingParse<FiGlmFlashKdaCompileInfo>(TilingPrepareForFiGlmFlashKda);
}  // namespace optiling
