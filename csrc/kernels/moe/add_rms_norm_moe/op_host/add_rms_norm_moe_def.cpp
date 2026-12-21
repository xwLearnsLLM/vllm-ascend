#include "register/op_def_registry.h"

#define FI_STRING_IMPL(x) #x
#define FI_STRING(x) FI_STRING_IMPL(x)

namespace ops {
class AddRmsNormMoe final : public OpDef {
public:
    explicit AddRmsNormMoe(const char* name) : OpDef(name)
    {
        auto define = [](OpParamDef& param, ge::DataType dtype, bool packedWeight = false) {
            const auto first = packedWeight ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND;
            param.ParamType(REQUIRED)
                .DataType({dtype, dtype})
                .Format({first, ge::FORMAT_ND})
                .UnknownShapeFormat({first, ge::FORMAT_ND});
        };
        define(this->Input("attention_out"), ge::DT_BF16);
        define(this->Input("residual_in"), ge::DT_BF16);
        define(this->Input("norm_gamma"), ge::DT_BF16);
        define(this->Input("router_weight"), ge::DT_BF16);
        define(this->Input("expert_gate_up_weight"), ge::DT_INT32, true);
        define(this->Input("expert_gate_up_scale"), ge::DT_UINT64);
        define(this->Input("expert_gate_up_assist"), ge::DT_FLOAT);
        define(this->Input("expert_down_weight"), ge::DT_INT32, true);
        define(this->Input("expert_down_scale"), ge::DT_UINT64);
        define(this->Input("expert_down_assist"), ge::DT_FLOAT);
        define(this->Input("shared_gate_up_weight"), ge::DT_BF16);
        define(this->Input("shared_down_weight"), ge::DT_BF16);
        define(this->Input("shared_gate_weight"), ge::DT_BF16);
        define(this->Output("y"), ge::DT_BF16);
        define(this->Output("residual_out"), ge::DT_BF16);
        this->Attr("top_k").AttrType(REQUIRED).Int();
        this->Attr("epsilon").AttrType(REQUIRED).Float();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opInterface.value", "fi_add_rms_norm_moe");
        this->AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(AddRmsNormMoe);
}  // namespace ops
