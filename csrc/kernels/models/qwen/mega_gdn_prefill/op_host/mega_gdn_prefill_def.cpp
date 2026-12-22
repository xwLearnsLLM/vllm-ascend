// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include "register/op_def_registry.h"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)

namespace ops {
class MegaGdnPrefill : public OpDef {
public:
    explicit MegaGdnPrefill(const char* name) : OpDef(name)
    {
        auto bf = [this](const char* param, bool optional = false) {
            Input(param)
                .ParamType(optional ? OPTIONAL : REQUIRED)
                .DataTypeList({ge::DT_BF16})
                .FormatList({ge::FORMAT_ND});
        };
        auto projection = [this, &bf](const char* weight, const char* scale) {
            Input(weight).ParamType(REQUIRED).DataTypeList({ge::DT_BF16, ge::DT_INT8}).FormatList({ge::FORMAT_ND});
            bf(scale, true);
        };

        bf("x");
        projection("qkvz_weight", "qkvz_scale");
        projection("ba_weight", "ba_scale");
        bf("conv_weight");
        for (const auto* param : {"a_log", "dt_bias"}) {
            Input(param).ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        }
        bf("gated_norm_weight");
        projection("out_proj_weight", "out_proj_scale");
        Input("conv_cache")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .IgnoreContiguous();
        Input("ssm_cache")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .IgnoreContiguous();
        Input("state_indices").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        Input("has_initial_state").ParamType(REQUIRED).DataTypeList({ge::DT_BOOL}).FormatList({ge::FORMAT_ND});
        Input("query_start_loc").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        Output("attention_out").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        for (const auto* param : {"num_k_heads", "num_v_heads"}) {
            Attr(param).AttrType(REQUIRED).Int();
        }
        Attr("qkvz_layout").AttrType(REQUIRED).String();
        Attr("eps").AttrType(REQUIRED).Float();
        Attr("conv_slot_stride").AttrType(REQUIRED).Int();
        Attr("ssm_slot_stride").AttrType(REQUIRED).Int();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true).PrecisionReduceFlag(false);
        AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(MegaGdnPrefill);
}  // namespace ops
