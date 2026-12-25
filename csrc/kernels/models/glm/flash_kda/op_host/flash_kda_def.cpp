/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch22/flash_kda_tiling.cpp"
#include "flash_kda_infershape.cpp"
#include "register/op_def_registry.h"

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)

namespace ops {
namespace {
struct TensorSpec {
    const char* name;
    ge::DataType dtype;
    Option paramType;
};

// Order must match the native binding and the indices used by shape inference and tiling.
constexpr TensorSpec kInputs[] = {
    {"q", ge::DT_BF16, REQUIRED},
    {"k", ge::DT_BF16, REQUIRED},
    {"v", ge::DT_BF16, REQUIRED},
    {"g", ge::DT_FLOAT, REQUIRED},
    {"beta", ge::DT_FLOAT, REQUIRED},
    {"a_log", ge::DT_FLOAT, REQUIRED},
    {"dt_bias", ge::DT_FLOAT, REQUIRED},

    {"initial_state", ge::DT_FLOAT, OPTIONAL},
    {"cu_seqlens", ge::DT_INT64, OPTIONAL},
    {"checkpoint_offsets", ge::DT_INT64, OPTIONAL},
};

constexpr TensorSpec kOutputs[] = {
    {"attn_out", ge::DT_BF16, REQUIRED},
    {"final_state", ge::DT_FLOAT, REQUIRED},
    {"checkpoint_output", ge::DT_FLOAT, REQUIRED},
};

static_assert(sizeof(kInputs) / sizeof(kInputs[0]) == 10, "FlashKda ABI requires 10 inputs");
static_assert(sizeof(kOutputs) / sizeof(kOutputs[0]) == 3, "FlashKda ABI requires 3 outputs");

void ConfigureTensor(OpParamDef& param, const TensorSpec& spec)
{
    param.ParamType(spec.paramType).DataType({spec.dtype}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
}
}  // namespace

class FiGlmFlashKda : public OpDef {
public:
    explicit FiGlmFlashKda(const char* name) : OpDef(name)
    {
        for (const auto& spec : kInputs) {
            ConfigureTensor(Input(spec.name), spec);
        }
        for (const auto& spec : kOutputs) {
            ConfigureTensor(Output(spec.name), spec);
        }

        this->Attr("scale").AttrType(OPTIONAL).Float(0.08838834764831845F);
        this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0F);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6F);
        this->Attr("state_v_first").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_final_state").AttrType(OPTIONAL).Bool(false);
        this->Attr("cu_seqlens_host").AttrType(REQUIRED).ListInt();
        this->Attr("output_checkpoint_state").AttrType(OPTIONAL).Bool(false);

        SetInferShape(InferShapeFiGlmFlashKda).SetInferDataType(InferDataTypeFiGlmFlashKda);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        this->AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT), aicore_config);
    }
};
OP_ADD(FiGlmFlashKda);
}  // namespace ops
