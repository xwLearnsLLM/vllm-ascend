#include "register/op_def_registry.h"
#include "prepare.h"
#include "prepare35.h"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)
#define FI_REGISTER(x) OP_ADD(x)

namespace {
ge::graphStatus Infer(gert::InferShapeContext* c)
{
    auto x = c->GetInputShape(0);
    auto attrs = c->GetAttrs();
    if (!x || x->GetDimNum() != 2 || !attrs || !attrs->GetInt(0) || !attrs->GetInt(1)) return ge::GRAPH_FAILED;
    for (int i = 0; i < 2; ++i) {
        auto out = c->GetOutputShape(i);
        if (!out) return ge::GRAPH_FAILED;
        out->SetDimNum(2);
        out->SetDim(0, x->GetDim(0));
        out->SetDim(1, *attrs->GetInt(0) + *attrs->GetInt(1));
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferType(gert::InferDataTypeContext* c)
{
    c->SetOutputDataType(0, ge::DT_INT64);
    c->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext* c)
{
    auto a = c->GetInputShape(0), b = c->GetInputShape(1);
    auto attrs = c->GetAttrs();
    if (!a || !b || !attrs || !attrs->GetInt(0) || !attrs->GetInt(1) || !attrs->GetFloat(2) || !attrs->GetInt(3) ||
        !attrs->GetBool(4))
        return ge::GRAPH_FAILED;
    auto& x = a->GetStorageShape();
    auto& w = b->GetStorageShape();
    if (x.GetDimNum() != 2 || w.GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto m = x.GetDim(0), k = x.GetDim(1), n = w.GetDim(0);
    auto t = *attrs->GetInt(0), s = *attrs->GetInt(1), rank = *attrs->GetInt(3);
    float scale = *attrs->GetFloat(2);
    if (m < 0 || m > 1048576 || k <= 0 || k > INT32_MAX || k % 128 || w.GetDim(1) != k || n < 4 || n > 512 || n % 4 ||
        t < 1 || t > n || s < 0 || s > 2 || t + s > 32 || (s && (t % s || n % (t / s))) || rank < 0 ||
        !std::isfinite(scale))
        return ge::GRAPH_FAILED;
    auto opt = [&](int i) { return c->GetOptionalInputShape(i); };
    auto map = opt(7);
    if (bool(map) != bool(opt(8)) || bool(opt(4)) != bool(opt(5)) || (opt(6) && !opt(9))) return ge::GRAPH_FAILED;
    const int64_t lengths[] = {m, n, n, m, m, n + s, n + s, m, m};
    for (int i = 2; i <= 10; i++) {
        if (!opt(i)) continue;
        auto& shape = opt(i)->GetStorageShape();
        if (shape.GetDimNum() != ((i == 7 || i == 9) ? 2 : 1) || shape.GetDim(0) != lengths[i - 2] ||
            (i == 7 && shape.GetDim(1) <= 0) || (i == 9 && shape.GetDim(1) != t))
            return ge::GRAPH_FAILED;
    }
    auto p = c->GetTilingData<MegaGatePlan>();
    uint64_t bytes = 0;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) return ge::GRAPH_FAILED;
    if (std::strcmp(FI_STRING(FI_COMPUTE_UNIT), "ascend950") == 0) {
        if (!p || !Prepare35(platform, *p, bytes, m, n, k, t, s, scale, rank,
                             map ? map->GetStorageShape().GetDim(1) : 0, *attrs->GetBool(4), opt))
            return ge::GRAPH_FAILED;
    } else {
        if (!p || Prepare(&platform, p, sizeof(Plan), &bytes, m, k, n, t, *attrs->GetBool(4) ? 0 : 16,
                          map ? map->GetStorageShape().GetDim(1) : 0, rank, s, scale, t))
            return ge::GRAPH_FAILED;
        p->rankWidth =
            m && (opt(3) || opt(4))
                ? OriginalRank::width(m, n, k, t, s, !(opt(2) || opt(4) || opt(6) || opt(10)), *attrs->GetBool(4))
                : 0;
        if (p->rankWidth < 0) return ge::GRAPH_FAILED;
    }
    c->SetBlockDim(m ? p->cores : 1);
    c->SetTilingKey(0);
    c->GetWorkspaceSizes(1)[0] = bytes;
    return ge::GRAPH_SUCCESS;
}
}  // namespace
namespace ops {
class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char* name) : OpDef(name)
    {
        Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("image_bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("image_token_mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("fix_routing_mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("to_physical_map")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("logical_count")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("unmapped_topk_idx")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("force_random")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Output("topk_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Output("topk_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        Attr("num_topk").AttrType(REQUIRED).Int();
        Attr("shared").AttrType(REQUIRED).Int();
        Attr("scale").AttrType(REQUIRED).Float();
        Attr("ep_rank").AttrType(REQUIRED).Int();
        Attr("deterministic").AttrType(REQUIRED).Bool();
        SetInferShape(Infer).SetInferDataType(InferType);
        AICore().SetTiling(Tiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT));
    }
};
FI_REGISTER(FI_PACKAGE_OP_TYPE);
}  // namespace ops
