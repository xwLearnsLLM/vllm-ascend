/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fi_mega_mhc_deep_gemm.cpp
 * \brief OpDef, tiling and shape inference of FiMegaMhcDeepGemm in one host translation unit.
 *
 * 9 inputs, 7 outputs and 10 attributes. Six attributes are the constants of the layer in the
 * model; the others select outputs: rmsnormScale scales y, ySfLayout is the layout of the scale
 * factors of the FP8 output, yBf16 tells whether y is stored as BF16 and yFp8 whether it is stored
 * as FP8 with its scale factors. The defaults of the constants are the values of the test of
 * DeepGEMM-Ascend for this kernel, except for rmsnormScale, which defaults to 1.
 * Input order and dtypes here are the ACLNN ABI that NativeBinding declares; the generated
 * adapter rejects any drift between the two.
 * x/residual/rmsnorm_weight and new_residual/y are BF16, y_fp8 is FP8 E4M3, y_sf is INT16, the
 * other tensors are FP32.
 * The compute unit is injected by the FlashInfer build through FI_COMPUTE_UNIT.
 */

#include "fi_host_checks.h"
#include "arch35/mega_mhc_deep_gemm_tiling.cpp"
#include "mega_mhc_deep_gemm_infershape.cpp"
#include "register/op_def_registry.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)
#define FI_REGISTER_OP(op) OP_ADD(op)

namespace ops {
class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char* name) : OpDef(name)
    {
        // x: [tokens, hidden]; residual: [tokens, 4, hidden]; the three mix tensors hold the
        // coefficients of the tokens; fn, mix_scales and mix_bases are the weights of the layer;
        // rmsnorm_weight: [hidden]. The outputs have the shapes of residual, post_mix,
        // comb_res_mix, x and previous_mix.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("previous_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("post_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("comb_res_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("fn")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mix_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mix_bases")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rmsnorm_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_post_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_comb_res_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("new_previous_mix")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y_fp8")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y_sf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // The constants of the layer, in the order in which the tiling reads them
        this->Attr("sinkhornIters").AttrType(OPTIONAL).Int(20);
        this->Attr("rmsnormEps").AttrType(OPTIONAL).Float(7e-6f);
        this->Attr("hcNormEps").AttrType(OPTIONAL).Float(2e-5f);
        this->Attr("hcPreEps").AttrType(OPTIONAL).Float(3e-4f);
        this->Attr("hcPostScale").AttrType(OPTIONAL).Float(1.25f);
        this->Attr("sinkhornEps").AttrType(OPTIONAL).Float(2e-6f);
        this->Attr("rmsnormScale").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("ySfLayout").AttrType(OPTIONAL).String("row");
        this->Attr("yBf16").AttrType(OPTIONAL).Bool(true);
        this->Attr("yFp8").AttrType(OPTIONAL).Bool(true);

        SetInferShape(InferShape4MegaMhcDeepGemm).SetInferDataType(InferDataType4MegaMhcDeepGemm);

        OpAICoreConfig aicoreConfig;
        // The kernel variants are compiled for fixed hidden sizes, so only static shapes are
        // accepted; the shape inference rejects unknown dimensions and the tiling checks the rest.
        aicoreConfig.DynamicCompileStaticFlag(false)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "aclnn_only")
            .ExtendCfgInfo("jitCompile.flag", "false");
        AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), aicoreConfig);
    }
};
FI_REGISTER_OP(FI_PACKAGE_OP_TYPE);
}  // namespace ops
