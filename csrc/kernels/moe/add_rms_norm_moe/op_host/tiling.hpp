#ifndef ADD_RMS_NORM_MOE_OP_HOST_TILING_HPP
#define ADD_RMS_NORM_MOE_OP_HOST_TILING_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace add_rms_norm_moe {

struct Shape {
    uint64_t t;
    uint64_t h;
    uint64_t i;
    uint64_t e;
    uint64_t k;
    double epsilon;
};

struct Region {
    constexpr Region(uint64_t offset = 0, uint64_t bytes = 0) : offset(offset), bytes(bytes) {}
    uint64_t offset;
    uint64_t bytes;
};

struct WorkspaceLayout {
    Region normOrShared;
    Region projectionsOrStripe;
    Region routerLogits;
    Region sharedGateUp;
    Region sharedActivated;
    Region expertStripe;
    Region qTokens;
    Region qTokenScale;
    Region slotOfP;
    Region pOfSlot;
    Region probabilities;
    Region expertOffsets;
    Region expertTileOffsets;
    Region shardCounts;
    Region sharedGate;
    Region expertSlots;
    Region hidden;
    Region hiddenScale;
    Region routedTokenScale;
    Region control;
    uint64_t bytes{};
    uint64_t expertSlotBytes{};
    uint64_t expertAccumulatorOffset{};
    uint64_t expertRawOffset{};
};

inline constexpr uint64_t kWorkspaceAlignment = 512;
inline constexpr uint64_t kExpertRows = 64;
inline constexpr uint64_t kOutputStripe = 2048;
inline constexpr uint64_t kExpertPanelWidth = 256;
inline constexpr uint64_t kExpertRawBytes = 2 * kExpertRows * kExpertPanelWidth * sizeof(int32_t);

inline uint64_t CheckedAdd(uint64_t left, uint64_t right)
{
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        throw std::overflow_error("AddRmsNormMoe workspace offset overflow");
    }
    return left + right;
}

inline uint64_t CheckedMultiply(uint64_t left, uint64_t right)
{
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        throw std::overflow_error("AddRmsNormMoe shape or workspace size overflow");
    }
    return left * right;
}

inline uint64_t AlignWorkspace(uint64_t bytes)
{
    return CheckedAdd(bytes, kWorkspaceAlignment - 1) & ~(kWorkspaceAlignment - 1);
}

inline uint64_t ValidateShape(const Shape& shape)
{
    if ((shape.h != 2048 && shape.h != 4096) || (shape.i != 512 && shape.i != 1024) ||
        (shape.e != 256 && shape.e != 512) || (shape.k != 8 && shape.k != 10)) {
        throw std::invalid_argument("Unsupported AddRmsNormMoe H, I, E, or topK");
    }
    if (!std::isfinite(shape.epsilon) || shape.epsilon <= 0.0) {
        throw std::invalid_argument("AddRmsNormMoe epsilon must be finite and positive");
    }
    const uint64_t routes = CheckedMultiply(shape.t, shape.k);
    // All route positions and expert prefixes (including the end sentinel) use signed INT32.
    if (routes > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("AddRmsNormMoe route indices exceed INT32");
    }
    return routes;
}

inline WorkspaceLayout MakeWorkspaceLayout(const Shape& shape, uint64_t cores, uint64_t vectorCores)
{
    WorkspaceLayout layout{};
    const uint64_t routes = ValidateShape(shape);
    if (shape.t == 0) {
        return layout;
    }
    if (cores == 0 || cores > vectorCores / 2) {
        throw std::invalid_argument("AddRmsNormMoe needs two active AIVs for each AIC");
    }
    const auto [t, h, i, e, k, epsilon] = shape;
    const uint64_t tokenHidden = CheckedMultiply(t, h);
    const uint64_t tokenIntermediate = CheckedMultiply(t, i);
    uint64_t cursor = 0;
    auto reserve = [](uint64_t& offset, uint64_t bytes) {
        Region region{offset, AlignWorkspace(bytes)};
        offset = CheckedAdd(offset, region.bytes);
        return region;
    };
    layout.normOrShared = reserve(cursor, CheckedMultiply(tokenHidden, 2));
    uint64_t projectionEnd = cursor;
    constexpr uint64_t routerElementBytes = sizeof(float);
    layout.routerLogits = reserve(projectionEnd, CheckedMultiply(CheckedMultiply(t, e), routerElementBytes));
    layout.sharedGateUp = reserve(projectionEnd, CheckedMultiply(tokenIntermediate, 4));
    layout.sharedActivated = reserve(projectionEnd, CheckedMultiply(tokenIntermediate, 2));
    layout.expertStripe = {cursor, AlignWorkspace(CheckedMultiply(routes, 2 * kOutputStripe))};
    layout.projectionsOrStripe = reserve(cursor, std::max(projectionEnd - cursor, layout.expertStripe.bytes));
    layout.qTokens = reserve(cursor, tokenHidden);
    layout.qTokenScale = reserve(cursor, CheckedMultiply(t, 4));
    if (t >= 4096 && t <= 32768 && k == 8) {
        layout.routedTokenScale = reserve(cursor, CheckedMultiply(routes, sizeof(float)));
    }
    layout.slotOfP = reserve(cursor, CheckedMultiply(routes, 4));
    layout.pOfSlot = reserve(cursor, CheckedMultiply(routes, 4));
    layout.probabilities = reserve(cursor, CheckedMultiply(routes, routerElementBytes));
    layout.expertOffsets = reserve(cursor, (e + 1) * 4);
    layout.expertTileOffsets = reserve(cursor, (e + 1) * 4);
    layout.shardCounts = reserve(cursor, CheckedMultiply(vectorCores, 4 * e));
    layout.sharedGate = reserve(cursor, CheckedMultiply(t, 2));
    layout.expertAccumulatorOffset = kExpertRows * h;
    layout.expertRawOffset = layout.expertAccumulatorOffset + 4 * kExpertRows * i;
    // Once GMM1 drains, GMM2 reuses the start of each slot for its raw INT32 tile.
    constexpr uint64_t rawPanels = ADD_RMS_NORM_MOE_PANELS_PER_HANDOFF;
    layout.expertSlotBytes = AlignWorkspace(layout.expertRawOffset + rawPanels * kExpertRawBytes);
    constexpr uint32_t rawSlots = 2;
    layout.expertSlots = reserve(cursor, CheckedMultiply(CheckedMultiply(cores, rawSlots), layout.expertSlotBytes));
    uint64_t hiddenRows = routes;
    if (h == 2048) {
        hiddenRows = std::min(routes, CheckedMultiply(cores, ADD_RMS_NORM_MOE_INTERLEAVE_EXPERT_TASKS * kExpertRows));
    }
    layout.hidden = reserve(cursor, CheckedMultiply(hiddenRows, i));
    layout.hiddenScale = reserve(cursor, CheckedMultiply(hiddenRows, sizeof(float)));
    layout.control = reserve(cursor, std::max<uint64_t>(4096, CheckedMultiply(vectorCores, 64)));
    layout.bytes = cursor;
    return layout;
}

enum class DType { BF16, Int32, UInt64, FP32 };
enum class Format { ND, FractalNZ };

struct TensorDesc {
    DType dtype;
    Format format;
    std::vector<uint64_t> shape;
};

struct TensorDescs {
    TensorDesc attentionOut;
    TensorDesc residualIn;
    TensorDesc normGamma;
    TensorDesc routerWeight;
    TensorDesc expertGateUpWeight;
    TensorDesc expertGateUpScale;
    TensorDesc expertGateUpAssist;
    TensorDesc expertDownWeight;
    TensorDesc expertDownScale;
    TensorDesc expertDownAssist;
    TensorDesc sharedGateUpWeight;
    TensorDesc sharedDownWeight;
    TensorDesc sharedGateWeight;
    TensorDesc y;
    TensorDesc residualOut;
};

inline void ValidateTensorDescs(const Shape& shape, const TensorDescs& tensors)
{
    ValidateShape(shape);
    const auto [t, h, i, e, k, epsilon] = shape;
    auto check = [](const TensorDesc& tensor, DType dtype, Format format, std::initializer_list<uint64_t> dims,
                    const char* name) {
        if (tensor.dtype != dtype || tensor.format != format || tensor.shape.size() != dims.size() ||
            !std::equal(tensor.shape.begin(), tensor.shape.end(), dims.begin())) {
            throw std::invalid_argument(std::string("Invalid AddRmsNormMoe tensor descriptor for ") + name);
        }
    };
    constexpr auto nd = Format::ND;
    constexpr auto nz = Format::FractalNZ;
    constexpr auto bf16 = DType::BF16;
    check(tensors.attentionOut, bf16, nd, {t, h}, "attentionOut");
    check(tensors.residualIn, bf16, nd, {t, h}, "residualIn");
    check(tensors.normGamma, bf16, nd, {h}, "normGamma");
    check(tensors.routerWeight, bf16, nd, {e, h}, "routerWeight");
    check(tensors.expertGateUpWeight, DType::Int32, nz, {e, 2 * i / 64, h / 16, 16, 8}, "expertGateUpWeight");
    check(tensors.expertGateUpScale, DType::UInt64, nd, {e, 2 * i}, "expertGateUpScale");
    check(tensors.expertGateUpAssist, DType::FP32, nd, {e, 2 * i}, "expertGateUpAssist");
    check(tensors.expertDownWeight, DType::Int32, nz, {e, h / 64, i / 16, 16, 8}, "expertDownWeight");
    check(tensors.expertDownScale, DType::UInt64, nd, {e, h}, "expertDownScale");
    check(tensors.expertDownAssist, DType::FP32, nd, {e, h}, "expertDownAssist");
    check(tensors.sharedGateUpWeight, bf16, nd, {2 * i, h}, "sharedGateUpWeight");
    check(tensors.sharedDownWeight, bf16, nd, {h, i}, "sharedDownWeight");
    check(tensors.sharedGateWeight, bf16, nd, {1, h}, "sharedGateWeight");
    check(tensors.y, bf16, nd, {t, h}, "y");
    check(tensors.residualOut, bf16, nd, {t, h}, "residualOut");
}

}  // namespace add_rms_norm_moe

#endif
