#include <climits>
#include <cmath>
#include <vector>
#include "acl/acl_rt.h"
#include "params.hpp"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)
#define FI_REGISTER(x) OP_ADD(x)

namespace {
constexpr uint64_t kMaxScratchBytes = UINT64_C(8) << 30;

const gert::Shape* InputShape(const gert::TilingContext* context, size_t index, size_t rank)
{
    const auto* shape = context->GetInputShape(index);
    if (!shape || shape->GetOriginShape().GetDimNum() != rank) return nullptr;
    return &shape->GetOriginShape();
}

bool WeightAndScaleShape(const gert::TilingContext* context, size_t weightIndex, size_t scaleIndex, int64_t rows,
                         int64_t inner, bool quantized)
{
    const auto* scaleShape = context->GetOptionalInputShape(scaleIndex);
    const auto* scaleDesc = context->GetOptionalInputDesc(scaleIndex);
    if (!quantized) {
        const auto* weight = InputShape(context, weightIndex, 2);
        return weight && weight->GetDim(0) == rows && weight->GetDim(1) == inner && scaleShape == nullptr &&
               scaleDesc == nullptr;
    }
    const auto* weight = InputShape(context, weightIndex, 4);
    if (!weight || weight->GetDim(0) != (rows + 31) / 32 || weight->GetDim(1) != (inner + 15) / 16 ||
        weight->GetDim(2) != 16 || weight->GetDim(3) != 32) {
        return false;
    }
    if (!scaleShape || !scaleDesc || scaleDesc->GetDataType() != ge::DT_BF16) return false;
    const auto& origin = scaleShape->GetOriginShape();
    return origin.GetDimNum() == 1 && origin.GetDim(0) == rows;
}

template <size_t Rank>
bool CacheShape(const gert::TilingContext* context, size_t index, const int64_t (&dims)[Rank], int64_t pitch,
                int64_t itemSize)
{
    const auto* shape = InputShape(context, index, pitch == 0 ? Rank : 1);
    if (!shape) return false;
    if (pitch == 0) {
        for (size_t i = 0; i < Rank; ++i) {
            if (shape->GetDim(i) != dims[i]) return false;
        }
        return true;
    }
    int64_t page = 1;
    for (size_t i = 1; i < Rank; ++i) page *= dims[i];
    const int64_t slots = dims[0];
    const int64_t alignment = 32 / itemSize;
    return slots > 1 && pitch >= page && pitch % alignment == 0 &&
           pitch <= (INT64_MAX / itemSize - page) / (slots - 1) && shape->GetDim(0) == (slots - 1) * pitch + page;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* history = context->GetInputShape(8);
    const auto* replay = context->GetInputShape(10);
    auto* output = context->GetOutputShape(0);
    auto* historyOut = context->GetOutputShape(1);
    auto* replayOut = context->GetOutputShape(2);
    if (!input || !history || !replay || !output || !historyOut || !replayOut) return ge::GRAPH_FAILED;
    *output = *input;
    *historyOut = *history;
    *replayOut = *replay;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MegaGdnDecodeTiling(gert::TilingContext* context)
{
    const auto* input = InputShape(context, 0, 2);
    const auto* conv = InputShape(context, 4, 2);
    const auto* logs = InputShape(context, 5, 1);
    const auto* dtBias = InputShape(context, 6, 1);
    const auto* gatedNorm = InputShape(context, 7, 1);
    const auto* starts = InputShape(context, 11, 1);
    const auto* ids = InputShape(context, 12, 1);
    const auto* attrs = context->GetAttrs();
    auto* data = context->GetTilingData<MegaGdnTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!input || !conv || !logs || !dtBias || !gatedNorm || !starts || !ids || !attrs || !data || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto* eps = attrs->GetFloat(0);
    const auto* slots = attrs->GetInt(1);
    const auto* window = attrs->GetInt(2);
    const auto* historyStride = attrs->GetInt(3);
    const auto* checkpointStride = attrs->GetInt(4);
    const auto* replayStride = attrs->GetInt(5);
    if (!eps || !std::isfinite(*eps) || *eps <= 0 || !slots || !window || !historyStride || !checkpointStride ||
        !replayStride || *historyStride < 0 || *checkpointStride < 0 || *replayStride < 0)
        return ge::GRAPH_FAILED;
    const bool paged = *historyStride || *checkpointStride || *replayStride;
    const auto* checkpoint = InputShape(context, 9, paged && *checkpointStride ? 1 : 4);
    const auto* replay = InputShape(context, 10, paged && *replayStride ? 1 : 4);
    if (!checkpoint || !replay || (!paged && (*slots || *window))) return ge::GRAPH_FAILED;

    const int64_t t = input->GetDim(0), h = input->GetDim(1);
    const int64_t w = conv->GetDim(0), c = conv->GetDim(1);
    const int64_t m = paged ? *slots : checkpoint->GetDim(0), v = logs->GetDim(0);
    const int64_t s = paged ? *window : replay->GetDim(2), n = ids->GetDim(0);
    const bool geometry = (h == 5120 && c == 5120 && v == 24) || (h == 2048 && c == 8192 && v == 32) ||
                          (h == 4096 && c == 3072 && v == 16) || (h == 2560 && c == 5120 && v == 24) ||
                          (h == 2560 && c == 10240 && v == 48) || (h == 2048 && c == 4096 && v == 16);
    if (!geometry || w != 4 || dtBias->GetDim(0) != v || gatedNorm->GetDim(0) != 128 || t <= 0 || t > INT_MAX ||
        n < 1 || n > m || m > INT_MAX || n >= INT_MAX || s < 1 || s > INT_MAX - 2 || t > n * s ||
        starts->GetDim(0) != n + 1)
        return ge::GRAPH_FAILED;
    const auto* cpDesc = context->GetInputDesc(9);
    const auto* startsDesc = context->GetInputDesc(11);
    const auto* idsDesc = context->GetInputDesc(12);
    if (!cpDesc || !startsDesc || !idsDesc) return ge::GRAPH_FAILED;
    const bool cp32 = cpDesc->GetDataType() == ge::DT_FLOAT;
    if (!CacheShape(context, 8, {m, s + 2, c}, *historyStride, 2) ||
        !CacheShape(context, 9, {m, v, 128, 128}, *checkpointStride, cp32 ? 4 : 2) ||
        !CacheShape(context, 10, {m, v, s, 257}, *replayStride, 4))
        return ge::GRAPH_FAILED;

    *data = {};
    auto& args = data->args;
    args.T = t;
    args.H = h;
    args.C = c;
    args.Z = 128 * v;
    args.V = v;
    args.DK = 128;
    args.DV = 128;
    args.W = w;
    args.S = s;
    args.L = s + 2;
    args.N = n;
    args.M = m;
    args.eps = *eps;
    args.cp32 = cp32;
    args.historyStride = *historyStride ? *historyStride : (s + 2) * c;
    args.checkpointStride = *checkpointStride ? *checkpointStride : v * 128 * 128;
    args.replayStride = *replayStride ? *replayStride : v * s * 257;
    args.offset64 = startsDesc->GetDataType() == ge::DT_INT64;
    args.page64 = idsDesc->GetDataType() == ge::DT_INT64;
    for (unsigned i = 0; i < 3; ++i) {
        const auto* desc = context->GetInputDesc(1 + i);
        if (!desc) return ge::GRAPH_FAILED;
        const auto dtype = desc->GetDataType();
        if (dtype == ge::DT_INT8) {
            data->quantizedWeights |= 1U << i;
        } else if (dtype != ge::DT_BF16) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!WeightAndScaleShape(context, 1, 13, c + args.Z, h, (data->quantizedWeights & 1U) != 0) ||
        !WeightAndScaleShape(context, 2, 14, 2 * v, h, (data->quantizedWeights & 2U) != 0) ||
        !WeightAndScaleShape(context, 3, 15, h, args.Z, (data->quantizedWeights & 4U) != 0)) {
        return ge::GRAPH_FAILED;
    }
    args.sba = (data->quantizedWeights & 2U) != 0;
    const uint64_t scratchBytes = mega::Workspace(args).bytes;
    args.sba = 0;
    void* syncAddress = nullptr;
    if (scratchBytes > kMaxScratchBytes || aclrtGetHardwareSyncAddr(&syncAddress) != ACL_SUCCESS ||
        syncAddress == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data->hardwareSyncAddr = reinterpret_cast<uint64_t>(syncAddress);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t blocks = platform.GetCoreNumAic();
    if (!blocks || blocks > 128) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + scratchBytes;
    const unsigned weights = data->quantizedWeights;
    const bool mixedBa = (s >= 2 && s <= 5) && (weights & 3U) == 2U;
    uint64_t key = 0;
    if (mixedBa && (v == 48 || t >= 2 || (h == 5120 && !cp32))) {
        key = 2;
    } else if (t == 1 && v != 48) {
        key = 1;
    } else {
        key = 0;
    }
    context->SetTilingKey(key);
    context->SetBlockDim(blocks);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char* name) : OpDef(name)
    {
        constexpr size_t count = 64;
        const std::vector<ge::Format> formats(count, ge::FORMAT_ND);
        const std::vector<ge::DataType> bf16(count, ge::DT_BF16);
        const std::vector<ge::DataType> fp32(count, ge::DT_FLOAT);
        auto qkvz = bf16, ba = bf16, outputWeight = bf16, checkpoint = bf16;
        std::vector<ge::DataType> starts(count, ge::DT_INT32), ids(count, ge::DT_INT32);
        for (unsigned i = 0; i < count; ++i) {
            if (i & 1U) qkvz[i] = ge::DT_INT8;
            if (i & 2U) ba[i] = ge::DT_INT8;
            if (i & 4U) outputWeight[i] = ge::DT_INT8;
            if (i & 8U) checkpoint[i] = ge::DT_FLOAT;
            if (i & 16U) starts[i] = ge::DT_INT64;
            if (i & 32U) ids[i] = ge::DT_INT64;
        }
        const auto input = [&](const char* field, const std::vector<ge::DataType>& types) {
            Input(field).ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
        };
        input("x", bf16);
        input("qkvz_weight", qkvz);
        input("ba_weight", ba);
        input("o_weight", outputWeight);
        input("conv_weight", bf16);
        input("a_log", fp32);
        input("dt_bias", fp32);
        input("gated_norm_weight", bf16);
        input("conv_cache", bf16);
        input("checkpoint_state", checkpoint);
        input("replay_cache", fp32);
        input("query_start_loc", starts);
        input("state_indices", ids);
        for (const char* field : {"qkvz_scale", "ba_scale", "o_scale"}) {
            Input(field).ParamType(OPTIONAL).DataType(bf16).Format(formats).UnknownShapeFormat(formats);
        }
        Output("o_local").ParamType(REQUIRED).DataType(bf16).Format(formats).UnknownShapeFormat(formats);
        Output("conv_cache_out").ParamType(REQUIRED).DataType(bf16).Format(formats).UnknownShapeFormat(formats);
        Output("replay_cache_out").ParamType(REQUIRED).DataType(fp32).Format(formats).UnknownShapeFormat(formats);
        Attr("gated_eps").AttrType(OPTIONAL).Float(1.0e-6f);
        for (const auto* field :
             {"cache_slots", "cache_window", "conv_page_stride", "checkpoint_page_stride", "replay_page_stride"}) {
            Attr(field).AttrType(OPTIONAL).Int(0);
        }
        SetInferShape(InferShape).SetInferDataType(InferType);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        AICore().SetTiling(MegaGdnDecodeTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
FI_REGISTER(FI_PACKAGE_OP_TYPE);
}  // namespace ops
