#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#if __cplusplus >= 201703L
#include "tiling/platform/platform_ascendc.h"
#include "tiling.hpp"
#endif

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)
#define FI_REGISTER(x) OP_ADD(x)

namespace {

bool matrix(const gert::Shape* shape, int64_t rows, int64_t cols)
{
    return shape && shape->GetDimNum() == 2 && shape->GetDim(0) == rows && shape->GetDim(1) == cols;
}

bool model_width(int64_t n)
{
    return n == 1792;
}

ge::graphStatus infer_shape(gert::InferShapeContext* context)
{
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    auto* out = context->GetOutputShape(0);
    if (!a || !b || !out || a->GetDimNum() != 2 || b->GetDimNum() != 2) return ge::GRAPH_FAILED;
    const auto m = a->GetDim(0);
    const auto n = b->GetDim(0);
    const auto width = a->GetDim(1);
    if ((width != 5120 && width != 2560) || b->GetDim(1) != width || !model_width(n)) return ge::GRAPH_FAILED;
    *out = gert::Shape({m, n});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus infer_type(gert::InferDataTypeContext* context)
{
    return context->SetOutputDataType(0, ge::DT_BF16);
}

#if __cplusplus >= 201703L
const gert::Shape* origin(const gert::StorageShape* shape)
{
    return shape ? &shape->GetOriginShape() : nullptr;
}

ge::graphStatus FiDeepSeekFp8GemmTiling(gert::TilingContext* context)
{
    const auto* a = origin(context->GetInputShape(0));
    const auto* b = origin(context->GetInputShape(1));
    if (!a || a->GetDimNum() != 2 || !b || b->GetDimNum() != 2) return ge::GRAPH_FAILED;
    const auto m = a->GetDim(0);
    const auto n = b->GetDim(0);
    const auto* a_desc = context->GetInputDesc(0);
    const auto* b_desc = context->GetInputDesc(1);
    if (!a_desc || !b_desc || a_desc->GetDataType() != b_desc->GetDataType()) return ge::GRAPH_FAILED;
    const bool packed_fp4 = a_desc->GetDataType() == ge::DT_INT8;
    if (!packed_fp4 && a_desc->GetDataType() != ge::DT_FLOAT8_E4M3FN) return ge::GRAPH_FAILED;
    const int64_t width = packed_fp4 ? 2560 : 5120;
    if (m <= 0 || m > std::numeric_limits<int32_t>::max() || !model_width(n) || !matrix(a, m, width) ||
        !matrix(b, n, width) || !matrix(origin(context->GetOutputShape(0)), m, n) ||
        !matrix(origin(context->GetInputShape(2)), m, 80) || !matrix(origin(context->GetInputShape(3)), n, 80))
        return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto cube = platform.GetCoreNumAic();
    const auto vector = platform.GetCoreNumAiv();
    if (vector != 2 * cube) return ge::GRAPH_FAILED;

    auto* tiling = context->GetTilingData<flashinfer::deepseek::Fp8TilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!tiling || !workspace) return ge::GRAPH_FAILED;
    *tiling = {};
    // The CANN entry is mixed. A placeholder output address prevents the selector
    // from choosing Cube-only store, which the package runner launches separately.
    tiling->d = 1;
    try {
        const auto input = packed_fp4 ? flashinfer::deepseek::DType::PackedFP4 : flashinfer::deepseek::DType::FP8;
        flashinfer::deepseek::prepare_model_fp8(*tiling, m, cube, input);
    } catch (const std::exception&) {
        return ge::GRAPH_FAILED;
    }
    const auto blocks = platform.CalcTschBlockDim(vector, cube, vector);
    if (context->SetBlockDim(blocks) != ge::GRAPH_SUCCESS || context->SetScheduleMode(1) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    workspace[0] = 0;
    return context->SetTilingKey(0);
}
#else
ge::graphStatus FiDeepSeekFp8GemmTiling(gert::TilingContext*)
{
    return ge::GRAPH_FAILED;
}
#endif

}  // namespace

namespace ops {

class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> data{ge::DT_FLOAT8_E4M3FN, ge::DT_INT8};
        const std::initializer_list<ge::DataType> result{ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::Format> nd{ge::FORMAT_ND, ge::FORMAT_ND};
        const std::initializer_list<ge::DataType> scale{ge::DT_INT16, ge::DT_INT16};
        Input("a").ParamType(REQUIRED).DataType(data).FormatList(nd).IgnoreContiguous();
        Input("b").ParamType(REQUIRED).DataType(data).FormatList(nd).IgnoreContiguous();
        Input("sfa").ParamType(REQUIRED).DataType(scale).FormatList(nd).IgnoreContiguous();
        Input("sfb").ParamType(REQUIRED).DataType(scale).FormatList(nd).IgnoreContiguous();
        Output("d").ParamType(REQUIRED).DataType(result).FormatList(nd).IgnoreContiguous();
        SetInferShape(infer_shape).SetInferDataType(infer_type);
        OpAICoreConfig config;
        config.ExtendCfgInfo("opInterface.value", "fi_deepseek_fp8_gemm").DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiDeepSeekFp8GemmTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
FI_REGISTER(FI_PACKAGE_OP_TYPE);

}  // namespace ops
