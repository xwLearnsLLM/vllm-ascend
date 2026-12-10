#include <cmath>
#include <cstdio>
#include <initializer_list>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../mixed_quant_flash_attn_host_contract.h"
#include "../../op_kernel/arch35/mixed_quant_flash_attn_template_tiling_key.h"

namespace optiling {
using namespace mixed_quant_flash_attn_host;

namespace {
ge::graphStatus TilingError(const char* reason)
{
    std::fprintf(stderr, "FiMixedQuantFlashAttn tiling: %s\n", reason);
    return ge::GRAPH_FAILED;
}

const gert::Shape* Shape(gert::TilingContext* ctx, uint32_t index)
{
    const auto* shape = ctx->GetInputShape(index);
    return shape == nullptr ? nullptr : &shape->GetStorageShape();
}

bool Vector(const gert::Shape* shape, int64_t size)
{
    return shape != nullptr && shape->GetDimNum() == 1 && shape->GetDim(0) == size;
}

bool ReadCache(gert::TilingContext* ctx, uint32_t index, std::initializer_list<int64_t> dims, uint32_t headAxis,
               int64_t packedElements, mixed_quant_flash_attn::CacheStrides& result)
{
    const auto* shape = Shape(ctx, index);
    const auto* stride = ctx->InputIsView(index) ? ctx->GetInputStride(index) : nullptr;
    if (shape == nullptr || shape->GetDimNum() != dims.size() ||
        (ctx->InputIsView(index) && (stride == nullptr || stride->GetDimNum() != dims.size()))) {
        return false;
    }
    const auto* expected = dims.begin();
    int64_t dense = 1, pageStride = 0, headStride = 0;
    for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
        if (shape->GetDim(i) != expected[i]) {
            return false;
        }
        const int64_t actual = stride == nullptr ? dense : stride->GetStride(i);
        if (i == 0) {
            pageStride = actual;
            const int64_t inner = headAxis == 1 ? dense / expected[1] : dense;
            if (pageStride < inner) {
                return false;
            }
            if (headAxis == 1) {
                // Match Python's page-major or head-major check without multiplying strides.
                const bool pageMajor = expected[1] - 1 <= (pageStride - inner) / headStride;
                const bool headMajor = expected[0] - 1 <= (headStride - inner) / pageStride;
                if (!pageMajor && !headMajor) {
                    return false;
                }
            }
            break;
        }
        if (i == static_cast<int>(headAxis)) {
            headStride = actual;
            if (headStride < dense) {
                return false;
            }
        }
        if (!(i == 1 && headAxis == 1) && actual != dense) {
            return false;
        }
        dense *= expected[i];
    }
    if (pageStride % packedElements || headStride % packedElements) {
        return false;
    }
    result = {pageStride / packedElements, headStride / packedElements};
    return true;
}
}  // namespace

ge::graphStatus FiMixedQuantFlashAttnTiling(gert::TilingContext* ctx)
{
    const auto* q = Shape(ctx, Q);
    const auto* k = Shape(ctx, K);
    const auto* table = Shape(ctx, PageTable);
    const auto* meta = Shape(ctx, Metadata);
    const auto* attrs = ctx->GetAttrs();
    if (!q || !k || !table || !meta || !attrs || !ctx->GetPlatformInfo() || q->GetDimNum() != 3 ||
        table->GetDimNum() != 2 || meta->GetDimNum() != 2) {
        return TilingError("missing tensor shapes, attributes, or platform");
    }
    const int64_t tokens = q->GetDim(0), heads = q->GetDim(1), dim = q->GetDim(2);
    const int64_t batch = table->GetDim(0), pageSlots = table->GetDim(1);
    const auto* scale = attrs->GetAttrPointer<float>(SoftmaxScale);
    const auto* mask = attrs->GetAttrPointer<int64_t>(MaskMode);
    const auto* maxQ = attrs->GetAttrPointer<int64_t>(MaxQ);
    const auto* maxKv = attrs->GetAttrPointer<int64_t>(MaxKv);
    using mixed_quant_flash_attn::KvLayout;
    const auto layout = mixed_quant_flash_attn::ParseKvLayout(attrs->GetAttrPointer<char>(Layout));
    const bool nz = layout == KvLayout::NZ;
    const bool bbnd = layout == KvLayout::BBND;
    if (layout == KvLayout::Invalid || k->GetDimNum() != (nz ? 5 : 4)) {
        return TilingError("invalid cache layout or rank");
    }
    const uint32_t headAxis = bbnd ? 2 : 1;
    const int64_t pages = k->GetDim(0), kvHeads = k->GetDim(headAxis);
    const int64_t page = k->GetDim(nz ? 3 : (bbnd ? 1 : 2));
    const auto* lse = attrs->GetAttrPointer<bool>(ReturnLse);
    const auto* usedQ = ctx->GetOptionalInputTensor(UsedQ);
    if (!scale || !mask || !maxQ || !maxKv || !lse || !std::isfinite(*scale) || *scale <= 0 ||
        (*mask != 0 && *mask != 3) || tokens < 1 || tokens > INT32_MAX || pages < 1 || pages > INT32_MAX ||
        !mixed_quant_flash_attn::SupportedHeadDim(dim) || kvHeads < 1 || heads < kvHeads || heads > 256 ||
        heads % kvHeads || heads / kvHeads > 64 || (page != 64 && page != 128 && page != 256 && page != 512) ||
        batch < 1 || batch > 65535 || pageSlots < 1 || pageSlots > INT32_MAX / page ||
        (*maxQ != -1 && (*maxQ < 1 || *maxQ > INT32_MAX)) || (*maxKv != -1 && (*maxKv < 1 || *maxKv > INT32_MAX)) ||
        !Vector(Shape(ctx, CuQ), batch + 1) || !Vector(Shape(ctx, UsedKv), batch) ||
        (usedQ && !Vector(&usedQ->GetStorageShape(), batch)) || meta->GetDim(0) != 1 ||
        meta->GetDim(1) != mixed_quant_flash_attn::ScheduleCapacity(batch, heads)) {
        return TilingError("invalid attributes or sequence shapes");
    }
    const auto* kScaleDesc = ctx->GetInputDesc(KScale);
    const auto* vScaleDesc = ctx->GetInputDesc(VScale);
    if (!kScaleDesc || !vScaleDesc || kScaleDesc->GetDataType() != vScaleDesc->GetDataType() ||
        (kScaleDesc->GetDataType() != ge::DT_BF16 && kScaleDesc->GetDataType() != kE8M0)) {
        return TilingError("K and V scales require the same BF16 or E8M0 dtype");
    }
    auto* tiling = ctx->GetTilingData<mixed_quant_flash_attn::MixedQuantFlashAttnTiling>();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    const std::initializer_list<int64_t> kvNdShape{pages, k->GetDim(1), k->GetDim(2), dim};
    const std::initializer_list<int64_t> kvNzShape{pages, kvHeads, dim / 16, page, 16};
    const auto& kvShape = nz ? kvNzShape : kvNdShape;
    const std::initializer_list<int64_t> scaleShape{pages, k->GetDim(1), nz ? dim / 32 : k->GetDim(2),
                                                    nz ? page : dim / 32};
    if (!tiling || !workspace || !ReadCache(ctx, K, kvShape, headAxis, 2, tiling->k) ||
        !ReadCache(ctx, V, kvShape, headAxis, 2, tiling->v) ||
        !ReadCache(ctx, KScale, scaleShape, headAxis, 1, tiling->kScale) ||
        !ReadCache(ctx, VScale, scaleShape, headAxis, 1, tiling->vScale)) {
        return TilingError("invalid cache or scale shapes or strides");
    }
    const bool hasMask = *mask == 3 && *maxQ != 1;
    tiling->kvLayout = layout;
    tiling->scaleIsE8M0 = kScaleDesc->GetDataType() == kE8M0;
    tiling->tokens = tokens;
    tiling->queryHeads = heads;
    tiling->kvHeads = kvHeads;
    tiling->pages = pages;
    tiling->pageTokens = page;
    tiling->pageSlots = pageSlots;
    tiling->batch = batch;
    tiling->maskMode = hasMask ? *mask : 0;
    tiling->hasUsedQuery = usedQ != nullptr;
    tiling->returnLse = *lse;
    tiling->maxQueryLength = *maxQ;
    tiling->maxKvLength = *maxKv;
    tiling->softmaxScale = *scale;
    tiling->headDim = dim;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cube = platform.GetCoreNumAic();
    const uint32_t vector = platform.GetCoreNumAiv();
    if (!mixed_quant_flash_attn::HasMixedCoreRatio(cube, vector)) {
        return TilingError("KERNEL_TYPE_MIX_AIC_1_2 requires one cube core per two vector cores");
    }
    tiling->cubeCores = cube;
    tiling->metadataWords = meta->GetDim(1);
    ctx->SetBlockDim(platform.CalcTschBlockDim(vector, cube, vector));
    if (ctx->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return TilingError("failed to select mixed-core batch scheduling");
    }
    const auto config = mixed_quant_flash_attn::SelectKernelConfig(dim, *maxQ);
    const auto kvTile = mixed_quant_flash_attn::ConfigValue[config].s2;
    const bool isFd = mixed_quant_flash_attn::EnableFlashDecode(*maxKv, kvTile);
    if (isFd && cube > mixed_quant_flash_attn::MaxFdSplits(dim, kvTile)) {
        return TilingError("Flash Decode reduction does not fit its UB scratch slot");
    }
    ctx->SetTilingKey(GET_TPL_TILING_KEY(config, hasMask, static_cast<uint8_t>(layout), isFd));
    const int32_t partialWords = dim == mixed_quant_flash_attn::kHeadDim256
                                     ? mixed_quant_flash_attn::kPartialWords<mixed_quant_flash_attn::kHeadDim256>
                                     : mixed_quant_flash_attn::kPartialWords<mixed_quant_flash_attn::kHeadDim128>;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + static_cast<uint64_t>(2) * cube * partialWords * sizeof(float);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

IMPL_OP_OPTILING(FiMixedQuantFlashAttn).Tiling(optiling::FiMixedQuantFlashAttnTiling);
