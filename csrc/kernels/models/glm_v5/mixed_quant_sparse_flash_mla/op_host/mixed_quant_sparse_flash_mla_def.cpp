/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fi_host_checks.h"
#include "arch22/mixed_quant_sparse_flash_mla_tiling.cpp"
#include "mixed_quant_sparse_flash_mla_infershape.cpp"
#include "register/op_def_registry.h"

#define FI_QSMLA_STR_IMPL(x) #x
#define FI_QSMLA_STR(x) FI_QSMLA_STR_IMPL(x)

namespace ops {
namespace {
struct QsmlaPort {
    const char* key;
    ge::DataType dtype;
};
}  // namespace

class FiMixedQuantSparseFlashMla : public OpDef {
public:
    explicit FiMixedQuantSparseFlashMla(const char* name) : OpDef(name)
    {
        static const QsmlaPort kInputs[] = {
            {"query", ge::DT_BF16},
            {"ori_kv", ge::DT_INT8},
            {"cmp_kv", ge::DT_INT8},
            {"ori_block_table", ge::DT_INT32},
            {"cmp_block_table", ge::DT_INT32},
            {"cmp_sparse_indices", ge::DT_INT32},
            {"ori_lengths", ge::DT_INT32},
            {"cmp_lengths", ge::DT_INT32},
            {"cu_seqlens_q", ge::DT_INT32},
        };
        for (const auto& port : kInputs) {
            Input(port.key).ParamType(REQUIRED).DataType({port.dtype}).Format({ge::FORMAT_ND}).AutoContiguous();
        }

        static const QsmlaPort kOutputs[] = {
            {"attention_out", ge::DT_BF16},
            {"softmax_lse", ge::DT_FLOAT},
        };
        for (const auto& port : kOutputs) {
            Output(port.key).ParamType(REQUIRED).DataType({port.dtype}).Format({ge::FORMAT_ND});
        }

        Attr("return_softmax_lse").AttrType(OPTIONAL).Bool(false);
        Attr("softmax_scale").AttrType(OPTIONAL).Float(0.0416666679F);
        SetInferShape(InferShapeFiMixedQuantSparseFlashMla);
        SetInferDataType(InferDataTypeFiMixedQuantSparseFlashMla);

        OpAICoreConfig cfg;
        cfg.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true);
        cfg.DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(true);
        cfg.ExtendCfgInfo("prebuildPattern.value", "Opaque").ExtendCfgInfo("coreType.value", "AiCore");
        cfg.ExtendCfgInfo("opFile.value", "mixed_quant_sparse_flash_mla")
            .ExtendCfgInfo("opInterface.value", "fi_mixed_quant_sparse_flash_mla");
        AICore().SetTiling(optiling::TilingFiMixedQuantSparseFlashMla).AddConfig(FI_QSMLA_STR(FI_COMPUTE_UNIT), cfg);
    }
};
OP_ADD(FiMixedQuantSparseFlashMla);
}  // namespace ops
