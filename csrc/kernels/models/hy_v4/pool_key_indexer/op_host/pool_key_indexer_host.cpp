#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "pool_key_indexer_tiling.h"
#include "../../common/pool_key_indexer_plan.h"
namespace wire = pki_plan;
#define STR1(x) #x
#define STR2(x) STR1(x)

ge::graphStatus FiPkiTiling(gert::TilingContext* ctx)
{
    auto shape = [ctx](size_t n) { return ctx->GetInputShape(n)->GetStorageShape(); };
    auto q = shape(0), k = shape(1), table = shape(5);
    auto* data = ctx->GetTilingData<PkiTiling>();
    if (!data || q.GetDimNum() != 4 || k.GetDimNum() != 4 || table.GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto b = q.GetDim(0), s = q.GetDim(1), n = k.GetDim(0), p = k.GetDim(1), c = table.GetDim(1);
    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetAttrPointer<int64_t>(0) || !attrs->GetAttrPointer<int64_t>(1)) return ge::GRAPH_FAILED;
    auto mode = *attrs->GetAttrPointer<int64_t>(0), top = *attrs->GetAttrPointer<int64_t>(1);
    if (mode < 1 || mode >= 2 * wire::EmptyKey) return ge::GRAPH_FAILED;
    const bool emptyKey = mode & wire::EmptyKey;
    mode &= wire::EmptyKey - 1;
    auto h = q.GetDim(2), batch = table.GetDim(0);
    bool pa = mode & wire::ModePaged, packed = mode & wire::ModePacked;
    const auto poolTokens = mode & wire::PoolMask;
    if (!poolTokens || poolTokens > 128 || (top != 512 && top != 1024 && top != 2048) || batch < 1 ||
        batch > wire::MaxBatch || b != (packed ? 1 : batch) || s < 1 || s > wire::MaxRows * (packed ? batch : 1) ||
        n < 1 || n > (1 << 24) || p < 1 || c < 1 || c > wire::MaxTableWidth ||
        (pa ? (p % 16 || p > 1024) : (n != b || p > wire::MaxPools * (packed ? batch : 1))) || h < 4 || h > 64 ||
        (h & (h - 1)) || q.GetDim(3) != 128 || k.GetDim(2) != 1 || k.GetDim(3) != 128 ||
        shape(2).GetShapeSize() != b * s * h || shape(3).GetShapeSize() != b * s * h ||
        shape(4).GetShapeSize() != n * p || shape(6).GetDimNum() != 1 || shape(6).GetDim(0) != wire::PlanWords ||
        ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize() != b * s * top)
        return ge::GRAPH_FAILED;
    const bool prefill = mode == wire::PoolTokens && b == 1;
    // BSND storage may include padding; the device plan checks the active rows.
    const bool decode = mode == wire::DecodeMode && s >= wire::DecodeRows;
    const bool fast = h == wire::FastHeads && top == wire::FastTokens && (prefill || decode);
    *data = {uint32_t(batch), uint32_t(s),    uint32_t(n),   uint32_t(c),     uint32_t(pa ? c * p : p), uint32_t(h),
             uint32_t(p),     uint32_t(mode), uint32_t(top), uint32_t(!fast), uint32_t(emptyKey)};
    ctx->SetBlockDim(wire::CoreGroups);
    ctx->SetTilingKey(fast ? 0 : 1);
    // B6/B7 fit all four lists in the output row and need only system workspace for SyncAll.
    const bool inRowOnly = b >= wire::MinShardBatch && b < wire::DecodeBatch;
    if (!fast || (decode && !inRowOnly && b != wire::DecodeBatch && b != wire::LargeBatch)) {
        ctx->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    auto platformInfo = ctx->GetPlatformInfo();
    if (!platformInfo) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto rawKeyBytes = inRowOnly ? 0 : b * wire::DecodeRows * wire::RawPoolsPerRow * sizeof(uint16_t);
    ctx->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() + (pa ? rawKeyBytes : wire::WaveScratchBytes);
    return ge::GRAPH_SUCCESS;
}
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    auto q = ctx->GetInputShape(0);
    *ctx->GetOutputShape(0) = gert::Shape({q->GetDim(0), q->GetDim(1), *ctx->GetAttrs()->GetAttrPointer<int64_t>(1)});
    *ctx->GetOutputShape(1) = gert::Shape({32, 16});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Type(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_INT32);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
class FiPoolKeyIndexer : public OpDef {
public:
    explicit FiPoolKeyIndexer(const char* name) : OpDef(name)
    {
#define PORT(x, d) x.ParamType(REQUIRED).DataType({ge::d}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND})
        PORT(Input("query"), DT_FLOAT8_E4M3FN);
        PORT(Input("pool_key"), DT_FLOAT8_E4M3FN);
        PORT(Input("weights"), DT_FLOAT);
        PORT(Input("q_descale"), DT_FLOAT);
        PORT(Input("k_descale"), DT_FLOAT);
        PORT(Input("block_table"), DT_INT32);
        PORT(Input("metadata"), DT_INT32);
        PORT(Output("indices"), DT_INT32);
        PORT(Output("status"), DT_INT32);
#undef PORT
        Attr("mode").AttrType(OPTIONAL).Int(4);
        Attr("topk").AttrType(OPTIONAL).Int(2048);
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(FiPkiTiling).AddConfig(STR2(FI_COMPUTE_UNIT));
    }
};
OP_ADD(FiPoolKeyIndexer);
}  // namespace ops
