/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include "register/op_def_registry.h"

// Keep a single host translation unit for CANN codegen, as with QFA.
#include "arch35/mixed_quant_flash_attn_tiling.cpp"
#include "mixed_quant_flash_attn_infershape.cpp"

namespace ops {
namespace {
using mixed_quant_flash_attn_host::kE2M1;
using mixed_quant_flash_attn_host::kE8M0;

void ConfigureAscend950Core(OpAICoreConfig& cfg)
{
    struct ExtCfgEntry {
        const char* key;
        const char* value;
    };
    static const ExtCfgEntry kExtEntries[] = {
        {"opInterface.value", "fi_mixed_quant_flash_attn"},
        {"opFile.value", "mixed_quant_flash_attn"},
        {"coreType.value", "AiCore"},
        {"prebuildPattern.value", "Opaque"},
    };
    for (const auto& entry : kExtEntries) {
        cfg.ExtendCfgInfo(entry.key, entry.value);
    }
    cfg.PrecisionReduceFlag(true);
    cfg.NeedCheckSupportFlag(false);
    cfg.DynamicShapeSupportFlag(true);
    cfg.DynamicRankSupportFlag(true);
    cfg.DynamicFormatFlag(true);
    cfg.DynamicCompileStaticFlag(true);
}
}  // namespace

class FiMixedQuantFlashAttn : public OpDef {
public:
    explicit FiMixedQuantFlashAttn(const char* name) : OpDef(name)
    {
        const std::vector<ge::Format> nd{ge::FORMAT_ND, ge::FORMAT_ND};
        Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("k").ParamType(REQUIRED).DataType({kE2M1, kE2M1}).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        Input("v").ParamType(REQUIRED).DataType({kE2M1, kE2M1}).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        Input("k_descale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, kE8M0})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        Input("v_descale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, kE8M0})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        Input("block_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("cu_seqlens_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("seqused_kv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("seqused_q")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("attn_mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Input("metadata")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        Output("attn_out").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16}).Format(nd).UnknownShapeFormat(nd);
        Output("softmax_lse")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format(nd)
            .UnknownShapeFormat(nd);
        Attr("softmax_scale").AttrType(OPTIONAL).Float(1.f);
        Attr("mask_mode").AttrType(OPTIONAL).Int(0);
        Attr("max_seqlen_q").AttrType(OPTIONAL).Int(-1);
        Attr("max_seqlen_kv").AttrType(OPTIONAL).Int(-1);
        Attr("layout_kv").AttrType(OPTIONAL).String("PA_BNBD");
        Attr("return_softmax_lse").AttrType(OPTIONAL).Bool(false);
        SetInferShape(mixed_quant_flash_attn_host::InferShape)
            .SetInferDataType(mixed_quant_flash_attn_host::InferDtype);
        OpAICoreConfig ascend950Cfg;
        ConfigureAscend950Core(ascend950Cfg);
        AICore().AddConfig("ascend950", ascend950Cfg);
    }
};
OP_ADD(FiMixedQuantFlashAttn);
}  // namespace ops
