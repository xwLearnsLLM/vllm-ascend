#include "register/op_def_registry.h"
#include "pool_key_indexer_metadata_tiling.h"
#include "../../common/pool_key_indexer_plan.h"
namespace wire = pki_plan;
#define STR1(x) #x
#define STR2(x) STR1(x)

ge::graphStatus FiPkiMetadataTiling(gert::TilingContext* ctx)
{
    auto& s = ctx->GetInputShape(2)->GetStorageShape();
    auto* data = ctx->GetTilingData<PkiMetaData>();
    if (!data || s.GetDimNum() != 1 || s.GetDim(0) < 1 || s.GetDim(0) > wire::MaxBatch ||
        ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() != wire::PlanWords)
        return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    if (!attrs) return ge::GRAPH_FAILED;
    auto rows = attrs->GetAttrPointer<int64_t>(0);
    auto cap = attrs->GetAttrPointer<int64_t>(1);
    auto mask = attrs->GetAttrPointer<int64_t>(2);
    if (!rows || !cap || !mask || *mask < 0 || *mask >= (1 << 30) || *rows < 1 || *rows > wire::MaxRows || *cap < 0 ||
        *cap > wire::MaxPools)
        return ge::GRAPH_FAILED;
    const bool prefill = s.GetDim(0) == 1 && !(*mask & wire::Paged);
    if (*mask & wire::General) {
        auto p = (*mask >> wire::PoolShift) & wire::PoolMask, slots = (*mask >> wire::SlotShift) & wire::SlotMask;
        if (!p || p > 128 || (slots != 512 / p && slots != 1024 / p && slots != 2048 / p)) return ge::GRAPH_FAILED;
    } else if ((*mask & wire::FlagMask & ~(wire::HasQ | wire::HasK | wire::Paged)) ||
               (!prefill && (!(*mask & wire::HasK) || *rows < wire::DecodeRows ||
                             (*rows != wire::DecodeRows && !(*mask & wire::HasQ)))))
        return ge::GRAPH_FAILED;
    uint32_t wide = 0;
    for (unsigned i = 0; i < 3; ++i) {
        auto& shape = ctx->GetInputShape(i)->GetStorageShape();
        bool cu = (*mask & wire::Packed) && (i == 0 || (i == 1 && !(*mask & wire::Paged)));
        if (shape.GetDimNum() != 1 || shape.GetDim(0) != s.GetDim(0) + cu) return ge::GRAPH_FAILED;
        auto dtype = ctx->GetInputDesc(i)->GetDataType();
        if (dtype == ge::DT_INT64)
            wide |= 1U << i;
        else if (dtype != ge::DT_INT32)
            return ge::GRAPH_FAILED;
    }
    const uint32_t cores = s.GetDim(0) == wire::DecodeBatch ? wire::DecodeCores : wire::CoreGroups;
    *data = {static_cast<uint32_t>(s.GetDim(0)), cores, static_cast<uint32_t>(*rows), static_cast<uint32_t>(*cap),
             static_cast<uint32_t>(*mask),       wide};
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(0);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    *ctx->GetOutputShape(0) = gert::Shape({wire::PlanWords});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Type(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
class FiPoolKeyIndexerMetadata : public OpDef {
public:
    explicit FiPoolKeyIndexerMetadata(const char* name) : OpDef(name)
    {
        const std::vector<ge::Format> formats(8, ge::FORMAT_ND);
        const char* names[] = {"seqused_q", "seqused_k", "pool_tail_k"};
        for (unsigned i = 0; i < 3; ++i) {
            std::vector<ge::DataType> types;
            for (unsigned j = 0; j < 8; ++j) types.push_back((j & (4U >> i)) ? ge::DT_INT32 : ge::DT_INT64);
            Input(names[i]).ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
        }
        Output("plan")
            .ParamType(REQUIRED)
            .DataType(std::vector<ge::DataType>(8, ge::DT_INT32))
            .Format(formats)
            .UnknownShapeFormat(formats);
        Attr("max_seqlen_q").AttrType(OPTIONAL).Int(4096);
        Attr("max_seqlen_k").AttrType(OPTIONAL).Int(2048);
        Attr("length_mask").AttrType(OPTIONAL).Int(0);
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(FiPkiMetadataTiling).AddConfig(STR2(FI_COMPUTE_UNIT));
    }
};
OP_ADD(FiPoolKeyIndexerMetadata);
}  // namespace ops
