#ifdef FI_OP_PACKAGE
#include "aclnn_fi_mega_compressor.h"
#else
#include "aclnn_mega_compressor.h"
#endif

#include <cmath>
#include <initializer_list>
#include <limits>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"

namespace {
OP_TYPE_REGISTER(FiMegaCompressor);

#ifdef FI_OP_PACKAGE
// The generated ABI passes each mutable cache as an input and an aliased output.
using CacheTensor = const aclTensor;

bool SameCacheView(const aclTensor* input, const aclTensor* output)
{
    return output != nullptr && input->GetStorageAddr() == output->GetStorageAddr() &&
           input->GetViewOffset() == output->GetViewOffset() && input->GetViewShape() == output->GetViewShape() &&
           input->GetViewStrides() == output->GetViewStrides() && input->GetDataType() == output->GetDataType() &&
           input->GetStorageShape() == output->GetStorageShape() &&
           input->GetStorageFormat() == output->GetStorageFormat();
}
#else
using CacheTensor = aclTensor;
#endif

bool IsBaseFormat(const aclTensor* tensor)
{
    const auto format = tensor->GetStorageFormat();
#ifdef FI_OP_PACKAGE
    // The Torch adapter labels base-format tensors by rank.
    const auto rank = tensor->GetViewShape().GetDimNum();
    if ((rank == 3 && format == op::Format::FORMAT_NCL) || (rank == 4 && format == op::Format::FORMAT_NCHW)) {
        return true;
    }
#endif
    return format == op::Format::FORMAT_ND;
}

bool HasDenseStrides(const aclTensor* tensor, size_t firstAxis = 0)
{
    if (tensor == nullptr) {
        return true;
    }
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    if (!IsBaseFormat(tensor) || shape.GetDimNum() != strides.size() || firstAxis > shape.GetDimNum()) {
        return false;
    }
    int64_t expected = 1;
    for (size_t axis = shape.GetDimNum(); axis > firstAxis;) {
        --axis;
        const auto dim = shape.GetDim(axis);
        if (dim < 0 || (dim != 1 && strides[axis] != expected) ||
            (dim != 0 && expected > std::numeric_limits<int64_t>::max() / dim)) {
            return false;
        }
        expected *= dim;
    }
    return firstAxis == 0 || strides[0] >= expected;
}

bool IsNzWeight(const aclTensor* tensor, int64_t rows, int64_t cols)
{
    if (tensor->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ || tensor->GetDataType() != op::DataType::DT_INT8 ||
        tensor->GetViewOffset() != 0 || rows <= 0 || cols <= 0) {
        return false;
    }
    const auto& storage = tensor->GetStorageShape();
    return storage.GetDimNum() == 4 && storage.GetDim(0) == (cols - 1) / 32 + 1 &&
           storage.GetDim(1) == (rows - 1) / 16 + 1 && storage.GetDim(2) == 16 && storage.GetDim(3) == 32;
}

bool HasShape(const aclTensor* tensor, std::initializer_list<int64_t> dims)
{
    const auto& shape = tensor->GetViewShape();
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t axis = 0;
    for (auto dim : dims) {
        if (shape.GetDim(axis++) != dim) {
            return false;
        }
    }
    return true;
}
}  // namespace

extern "C" aclnnStatus aclnnFiMegaCompressorGetWorkspaceSize(
    const aclTensor* x, const aclTensor* qr, const aclTensor* wqBNz, const aclTensor* wqBScale, const aclTensor* wW,
    const aclTensor* sin, const aclTensor* cos, const aclTensor* wkv, const aclTensor* wgate, CacheTensor* state,
    const aclTensor* gamma, const aclTensor* wK, const aclTensor* gammaK, const aclTensor* cacheIndex, CacheTensor* key,
    CacheTensor* scale, CacheTensor* longKv, const aclTensor* blockTable, const aclTensor* cuSeqlens,
    const aclTensor* seqused, const aclTensor* startPos, const aclTensor* ape, int64_t cmpRatio, int64_t coff,
    int64_t cacheMode, bool gradEnabled, double softmaxScale, double normEps, const aclTensor* q,
    const aclTensor* qDescale, const aclTensor* weights,
#ifdef FI_OP_PACKAGE
    const aclTensor* stateOut, const aclTensor* keyOut, const aclTensor* scaleOut, const aclTensor* longOut,
#endif
    uint64_t* workspaceSize, aclOpExecutor** outExecutor)
{
    if (workspaceSize == nullptr || outExecutor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    *workspaceSize = 0;
    *outExecutor = nullptr;
    // Initialize opdev device state before the first tiling parse, even when
    // this is the first ACLNN call in the process. Keep executor caching off.
    InitL2Phase1Context("aclnnFiMegaCompressor", outExecutor);
    for (const auto* tensor : {x,
                               qr,
                               wqBNz,
                               wqBScale,
                               wW,
                               sin,
                               cos,
                               wkv,
                               wgate,
                               static_cast<const aclTensor*>(state),
                               gamma,
                               wK,
                               gammaK,
                               cacheIndex,
                               static_cast<const aclTensor*>(key),
                               static_cast<const aclTensor*>(scale),
                               static_cast<const aclTensor*>(longKv),
                               blockTable,
                               q,
                               qDescale,
                               weights}) {
        if (tensor == nullptr) {
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
#ifdef FI_OP_PACKAGE
    if (!SameCacheView(state, stateOut) || !SameCacheView(key, keyOut) || !SameCacheView(scale, scaleOut) ||
        !SameCacheView(longKv, longOut)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
#endif
    const auto& xShape = x->GetViewShape();
    if (xShape.GetDimNum() != 2 || x->GetDataType() != op::DataType::DT_BF16) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto t = xShape.GetDim(0);
    const auto h = xShape.GetDim(1);
    const auto& qrShape = qr->GetViewShape();
    const auto& wqShape = wqBNz->GetViewShape();
    const auto& wShape = wW->GetViewShape();
    const auto& wkShape = wK->GetViewShape();
    if (t < 0 || t > 1048576 || qrShape.GetDimNum() != 2 || wqShape.GetDimNum() != 2 || wShape.GetDimNum() != 2 ||
        wkShape.GetDimNum() != 2) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto r = qrShape.GetDim(1);
    const auto width = wqShape.GetDim(1);
    const auto heads = wShape.GetDim(0);
    const auto d = wkShape.GetDim(1);
    if (heads <= 0 || width <= 0 || width % heads != 0 || d <= 0 || !HasShape(qr, {t, r}) ||
        !HasShape(wqBNz, {r, width}) || !HasShape(wqBScale, {width}) || !HasShape(wW, {heads, h}) ||
        !HasShape(q, {t, heads, width / heads}) || !HasShape(qDescale, {t, heads}) || !HasShape(weights, {t, heads}) ||
        q->GetDataType() != op::DataType::DT_INT8 || qDescale->GetDataType() != op::DataType::DT_FLOAT16 ||
        weights->GetDataType() != op::DataType::DT_FLOAT) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (t == 0) {
        auto owner = CREATE_EXECUTOR();
        if (owner.get() == nullptr) {
            return ACLNN_ERR_INNER_CREATE_EXECUTOR;
        }
        owner->AbandonCache(true);
        owner.ReleaseTo(outExecutor);
        return ACLNN_SUCCESS;
    }
    // Only the token-aligned TH Compressor path can reuse this [T,D] latent directly.
    if (h != 5120 || r != 1280 || width != 4096 || heads != 32 || d != 512 || cmpRatio != 2 || coff != 1 ||
        cacheMode != 2 || gradEnabled || cuSeqlens == nullptr || cuSeqlens->GetViewShape().GetDimNum() != 1 ||
        state->GetViewShape().GetDimNum() != 3 || !HasShape(wkv, {d, h}) || !HasShape(wgate, {d, h}) ||
        !HasShape(gamma, {d}) || !HasShape(cacheIndex, {t, 2}) || !IsNzWeight(wqBNz, r, width) ||
        !HasDenseStrides(state, 1)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (const auto* tensor :
         {x,      qr,         wqBScale,   wW,        sin,     cos,      wkv, wgate, gamma,    wK,
          gammaK, cacheIndex, blockTable, cuSeqlens, seqused, startPos, ape, q,     qDescale, weights}) {
        if (!HasDenseStrides(tensor)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    for (const auto* tensor : {key, scale, longKv}) {
        if (!IsBaseFormat(tensor)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto stateStride = state->GetViewStrides()[0];
    if (stateStride > std::numeric_limits<int32_t>::max()) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto batches = cuSeqlens->GetViewShape().GetDim(0) - 1;
    if (batches <= 0 || batches > 4096 || !HasShape(blockTable, {batches})) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const float wScale = static_cast<float>(softmaxScale);
    const float eps = static_cast<float>(normEps);
    if (!std::isfinite(wScale) || !std::isfinite(eps) || eps <= 0.F) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto owner = CREATE_EXECUTOR();
    auto* executor = owner.get();
    if (executor == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    executor->AbandonCache(true);
    // The QW tiler needs logical dimensions, while the device still reads the
    // original NZ data. Apply that metadata only to an executor-owned view.
    auto* logicalWeight = executor->CreateView(wqBNz, wqBNz->GetViewShape(), wqBNz->GetViewShape(),
                                               wqBNz->GetViewStrides(), wqBNz->GetViewOffset());
    if (logicalWeight == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    logicalWeight->SetOriginalShape(wqBNz->GetViewShape());
    logicalWeight->SetStorageShape(wqBNz->GetViewShape());
    logicalWeight->SetStorageFormat(wqBNz->GetStorageFormat());
    // Dense operands use their logical dimensions for tiling. Strided caches
    // require the full storage extent and the same view on both sides of the launch.
    const auto ndView = [executor](const aclTensor* tensor, const op::Shape& storage) -> aclTensor* {
        auto* view = executor->CreateView(tensor, tensor->GetViewShape(), storage, tensor->GetViewStrides(),
                                          tensor->GetViewOffset());
        if (view != nullptr) {
            view->SetOriginalFormat(op::Format::FORMAT_ND);
            view->SetStorageFormat(op::Format::FORMAT_ND);
            view->SetOriginalShape(tensor->GetViewShape());
            view->SetStorageShape(storage);
            view->SetViewStrides(tensor->GetViewStrides());
        }
        return view;
    };
#ifdef FI_OP_PACKAGE
    // Torch supplies flat storage shapes even for dense tensors. Only rebind
    // the local parameters, leaving the caller's descriptors intact.
    for (auto** operand :
         {&x,      &qr,         &wqBScale,   &wW,        &sin,     &cos,      &wkv, &wgate, &gamma,    &wK,
          &gammaK, &cacheIndex, &blockTable, &cuSeqlens, &seqused, &startPos, &ape, &q,     &qDescale, &weights}) {
        if (*operand == nullptr) continue;
        *operand = ndView(*operand, (*operand)->GetViewShape());
        if (*operand == nullptr) return ACLNN_ERR_INNER_NULLPTR;
    }
#endif
    auto* stateView = ndView(state, state->GetStorageShape());
    auto* keyView = ndView(key, key->GetStorageShape());
    auto* scaleView = ndView(scale, scale->GetStorageShape());
    auto* longView = ndView(longKv, longKv->GetStorageShape());
    if (!stateView || keyView == nullptr || scaleView == nullptr || longView == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto status = ADD_TO_LAUNCHER_LIST_AICORE(
        FiMegaCompressor,
        OP_INPUT(x, qr, logicalWeight, wqBScale, wW, sin, cos, wkv, wgate, stateView, gamma, wK, gammaK, cacheIndex,
                 keyView, scaleView, longView, blockTable, cuSeqlens, seqused, startPos, ape),
        OP_OUTPUT(q, qDescale, weights, stateView, keyView, scaleView, longView),
        OP_ATTR(cmpRatio, coff, cacheMode, gradEnabled, wScale, eps));
    if (status != ACLNN_SUCCESS) return status;
    *workspaceSize = executor->GetWorkspaceSize();
    owner.ReleaseTo(outExecutor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnFiMegaCompressor(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                             aclrtStream stream)
{
    InitL2Phase2Context("aclnnFiMegaCompressor", executor);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
