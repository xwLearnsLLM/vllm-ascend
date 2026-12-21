#include "../op_kernel/add_rms_norm_moe_config.h"
#include "add_rms_norm_moe_tiling_data.h"
#include "tiling.hpp"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
using add_rms_norm_moe::DType;
using add_rms_norm_moe::Format;
using add_rms_norm_moe::TensorDesc;

DType ConvertDtype(ge::DataType type)
{
    switch (type) {
        case ge::DT_BF16:
            return DType::BF16;
        case ge::DT_INT32:
            return DType::Int32;
        case ge::DT_UINT64:
            return DType::UInt64;
        case ge::DT_FLOAT:
            return DType::FP32;
        default:
            throw std::invalid_argument("Unsupported dtype");
    }
}

Format ConvertFormat(ge::Format format)
{
    switch (format) {
        case ge::FORMAT_ND:
            return Format::ND;
        case ge::FORMAT_FRACTAL_NZ:
            return Format::FractalNZ;
        default:
            throw std::invalid_argument("Unsupported storage format");
    }
}

TensorDesc ReadDesc(const gert::StorageShape* shape, const gert::CompileTimeTensorDesc* desc, bool packedWeight = false)
{
    if (shape == nullptr || desc == nullptr) {
        throw std::invalid_argument("Missing tensor metadata");
    }
    const auto storageFormat = desc->GetStorageFormat();
    const bool packedCarrier = packedWeight && (storageFormat == ge::FORMAT_ND || storageFormat == ge::FORMAT_NCDHW);
    TensorDesc result{
        ConvertDtype(desc->GetDataType()), packedCarrier ? Format::FractalNZ : ConvertFormat(storageFormat), {}};
    // Torch describes the already-packed bytes as a rank-5 base-format view.
    const auto& storage = packedCarrier ? shape->GetOriginShape() : shape->GetStorageShape();
    for (size_t axis = 0; axis < storage.GetDimNum(); ++axis) {
        const auto size = storage.GetDim(axis);
        if (size < 0) {
            throw std::invalid_argument("Expected concrete storage shape");
        }
        result.shape.push_back(static_cast<uint64_t>(size));
    }
    return result;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    try {
        const auto* attrs = context->GetAttrs();
        auto* tiling = context->GetRawTilingData();
        auto* workspace = context->GetWorkspaceSizes(1);
        auto* platformInfo = context->GetPlatformInfo();
        if (attrs == nullptr || tiling == nullptr || tiling->GetData() == nullptr || workspace == nullptr ||
            platformInfo == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto* k = attrs->GetAttrPointer<int64_t>(0);
        const auto* epsilon = attrs->GetAttrPointer<float>(1);
        if (k == nullptr || *k < 0 || epsilon == nullptr) {
            return ge::GRAPH_FAILED;
        }
        auto input = [&](size_t index) {
            return ReadDesc(context->GetInputShape(index), context->GetInputDesc(index), index == 4 || index == 7);
        };
        auto output = [&](size_t index) {
            return ReadDesc(context->GetOutputShape(index), context->GetOutputDesc(index));
        };
        const add_rms_norm_moe::TensorDescs tensors{
            input(0), input(1), input(2),  input(3),  input(4),  input(5),  input(6),  input(7),
            input(8), input(9), input(10), input(11), input(12), output(0), output(1),
        };
        const add_rms_norm_moe::Shape shape{
            tensors.attentionOut.shape.at(0), tensors.attentionOut.shape.at(1), tensors.sharedDownWeight.shape.at(1),
            tensors.routerWeight.shape.at(0), static_cast<uint64_t>(*k),        *epsilon,
        };
        add_rms_norm_moe::ValidateTensorDescs(shape, tensors);
        platform_ascendc::PlatformAscendC platform(platformInfo);
        const uint32_t availableVectorCores = platform.GetCoreNumAiv();
        const uint32_t cores = std::min(platform.GetCoreNumAic(), availableVectorCores / 2);
        const uint32_t vectorCores = 2 * cores;
        const auto layout = add_rms_norm_moe::MakeWorkspaceLayout(shape, cores, vectorCores);
        optiling::AddRmsNormMoeTilingData data;
        data.set_normOrShared(layout.normOrShared.offset);
        data.set_qTokens(layout.qTokens.offset);
        data.set_qTokenScale(layout.qTokenScale.offset);
        data.set_routerLogits(layout.routerLogits.offset);
        data.set_sharedGateUp(layout.sharedGateUp.offset);
        data.set_sharedActivated(layout.sharedActivated.offset);
        data.set_sharedGate(layout.sharedGate.offset);
        data.set_probabilities(layout.probabilities.offset);
        data.set_pOfSlot(layout.pOfSlot.offset);
        data.set_slotOfP(layout.slotOfP.offset);
        data.set_shardCounts(layout.shardCounts.offset);
        data.set_expertOffsets(layout.expertOffsets.offset);
        data.set_expertTileOffsets(layout.expertTileOffsets.offset);
        data.set_expertSlots(layout.expertSlots.offset);
        data.set_hidden(layout.hidden.offset);
        data.set_hiddenScale(layout.hiddenScale.offset);
        data.set_expertStripe(layout.expertStripe.offset);
        data.set_expertSlotBytes(layout.expertSlotBytes);
        data.set_expertAccumulatorOffset(layout.expertAccumulatorOffset);
        data.set_expertRawOffset(layout.expertRawOffset);
        data.set_scaleCache(0);
        data.set_control(layout.control.offset);
        data.set_routedTokenScale(layout.routedTokenScale.offset);
        data.set_rows(static_cast<uint32_t>(shape.t));
        data.set_hiddenSize(static_cast<uint32_t>(shape.h));
        data.set_intermediate(static_cast<uint32_t>(shape.i));
        data.set_experts(static_cast<uint32_t>(shape.e));
        data.set_topK(static_cast<uint32_t>(shape.k));
        data.set_roundBeforeRms(shape.t <= vectorCores ? 1U : 0U);
        data.set_epsilon(*epsilon);
        if (data.GetDataSize() > tiling->GetCapacity()) {
            return ge::GRAPH_FAILED;
        }
        data.SaveToBuffer(tiling->GetData(), tiling->GetCapacity());
        tiling->SetDataSize(data.GetDataSize());
        // The generated MIX wrapper initializes system workspace before the T=0 guard.
        workspace[0] = add_rms_norm_moe::CheckedAdd(layout.bytes, platform.GetLibApiWorkSpaceSize());
        context->SetBlockDim(shape.t == 0 ? 1 : cores);
        context->SetTilingKey(0);
        return ge::GRAPH_SUCCESS;
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
}

struct CompileInfo {};

ge::graphStatus Parse(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(AddRmsNormMoe).Tiling(Tile).TilingParse<CompileInfo>(Parse);
