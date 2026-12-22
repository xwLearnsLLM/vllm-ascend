// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ported from flashserve/flash-linear-attention-npu PR #1513,
// commit 118e9197cdcb535c128e1ddf6c615eb28d394e36.
#include "register/op_def_registry.h"
#include "glm_kda_pd_verify_infershape.cpp"
#include "glm_kda_pd_verify_tiling.cpp"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)

namespace ops {
class FiGlmKdaPdVerify : public OpDef {
public:
    explicit FiGlmKdaPdVerify(const char* name) : OpDef(name)
    {
        for (const char* field : {"qkv", "raw_g", "raw_beta", "output_gate", "conv_weights"}) {
            Input(field).ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        }
        Input("history").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).IgnoreContiguous();
        for (const char* field : {"a_log", "dt_bias", "gamma"}) {
            Input(field).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        }
        Input("checkpoint").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).IgnoreContiguous();
        for (const char* field : {"starts", "pages", "accepted"}) {
            Input(field).ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        }
        Input("correction").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).IgnoreContiguous();
        for (const char* field : {"key_gate", "decay_cache", "normalized_key"}) {
            Input(field).ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).IgnoreContiguous();
        }
        Attr("lower_bound").AttrType(REQUIRED).Float();
        Attr("norm_eps").AttrType(REQUIRED).Float();
        Output("gated").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(Types);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        AICore().SetTiling(TilingFiGlmKdaPdVerify).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(FiGlmKdaPdVerify);
}  // namespace ops
