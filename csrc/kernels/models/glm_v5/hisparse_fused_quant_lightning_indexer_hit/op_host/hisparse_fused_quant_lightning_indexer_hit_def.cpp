/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "qlih_arch.h"
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class HisparseFusedQuantLightningIndexerHit : public OpDef {
public:
    explicit HisparseFusedQuantLightningIndexerHit(const char* name) : OpDef(name)
    {
        const std::vector<ge::Format> denseFormat = {ge::FORMAT_ND};
        const std::vector<ge::DataType> ints = {ge::DT_INT32};
        // The score kernel addresses the original weight rows using weight_stride.
        this->Input("index_weights").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format(denseFormat).IgnoreContiguous();
#if QLIH_ARCH22
        this->Input("query_dequant_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format(denseFormat);
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format(denseFormat);
        this->Input("index_key_dequant_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format(denseFormat)
            .IgnoreContiguous();
        this->Input("index_key_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format(denseFormat)
            .IgnoreContiguous();
#else
        this->Input("query_dequant_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format(denseFormat);
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT8_E4M3FN}).Format(denseFormat);
        this->Input("index_key_dequant_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format(denseFormat)
            .IgnoreContiguous();
        this->Input("index_key_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN})
            .Format(denseFormat)
            .IgnoreContiguous();
#endif
        this->Input("index_block_table").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("query_ends").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("seq_lens").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("num_valid_rows").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("cache_slot").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format(denseFormat);
        this->Input("empty_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("slot_meta").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        // FlashInfer binds each output to a caller-owned input buffer.
        this->Input("score_keys_buf").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format(denseFormat);
        this->Input("topk_src_ids_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("topk_dst_slots_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("topk_miss_counts_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("miss_src_ids_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("miss_dst_slots_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("miss_counts_buf").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Attr("key_stride").AttrType(REQUIRED).Int();
        this->Attr("scale_stride").AttrType(REQUIRED).Int();
        this->Attr("weight_stride").AttrType(REQUIRED).Int();
        this->Attr("max_query_rows").AttrType(REQUIRED).Int();
        this->Output("score_keys").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format(denseFormat);
        this->Output("topk_src_ids").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("topk_dst_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("topk_miss_counts").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_src_ids").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_dst_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_counts").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
#if QLIH_ARCH22
        this->AICore().AddConfig("ascend910_93");
#else
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(HisparseFusedQuantLightningIndexerHit);
}  // namespace ops
