#include <algorithm>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_tensor.h"
#include "../../mixed_quant_flash_attn/op_kernel/arch35/mixed_quant_flash_attn_tiling_data.h"
#include "../../common/op_kernel/load_balance/section_stream_k/section_stream_k.h"

namespace aicpu {
namespace {
// The L2 budget limits the KV footprint per SectionStreamK section on Ascend950.
constexpr uint32_t kSectionL2BudgetBytes = 96U * 1024U * 1024U;
// FD is considered above the minimum FA cost, and must save the tolerance in full-block costs.
constexpr int32_t kFdMinFaBlocks = 3;
constexpr int32_t kFdMinSavedBlocks = 10;

bool ReadAttr(CpuKernelContext& ctx, const char* name, int32_t& value)
{
    const auto* attr = ctx.GetAttr(name);
    if (attr == nullptr || attr->GetInt() < INT32_MIN || attr->GetInt() > INT32_MAX) {
        return false;
    }
    value = static_cast<int32_t>(attr->GetInt());
    return true;
}

const int32_t* AsInt32(Tensor* tensor)
{
    return tensor == nullptr ? nullptr : static_cast<const int32_t*>(tensor->GetData());
}

bool ValidFdSection(const load_balance::SectionStreamKFdResult& fd, uint32_t cube, uint32_t vector, uint32_t tileRows,
                    const load_balance::BaseInfo& base, bool mergeHeads)
{
    if (fd.usedVecNum > vector) {
        return false;
    }
    const uint32_t heads = mergeHeads ? base.GetKvHeadNum() : base.GetQueryHeadNum();
    const uint32_t group = mergeHeads ? base.GetGroupSize() : 1;
    const uint32_t slots = mixed_quant_flash_attn::kVectorCoresPerCube * cube;
    for (uint32_t core = 0; core < fd.usedVecNum; ++core) {
        const uint32_t task = fd.taskIdx[core];
        const uint32_t rows = fd.mLen[core];
        if (rows == 0) {
            continue;
        }
        if (task >= cube || fd.bNIdx[task] / heads >= base.GetBatchSize()) {
            return false;
        }
        const uint32_t splits = fd.s2SplitNum[task];
        const uint32_t firstRow = fd.mStart[core];
        const uint64_t row = static_cast<uint64_t>(fd.mIdx[task]) * tileRows + firstRow;
        const uint32_t queryRows = base.GetQuerySeqSize(fd.bNIdx[task] / heads) * group;
        if (splits < 2 || splits > cube || fd.workspaceIdx[task] > slots - splits || firstRow >= tileRows ||
            rows > tileRows - firstRow || row + rows > queryRows) {
            return false;
        }
    }
    return true;
}
}  // namespace

class FiMixedQuantFlashAttnMetadataKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext& ctx) override
    {
        auto* output = ctx.Output(0);
        auto* schedule = output == nullptr ? nullptr : static_cast<int32_t*>(output->GetData());
        if (schedule == nullptr) {
            return 1;
        }
        using load_balance::KernelSplitMode;
        int32_t batch, heads, kvHeads, mask, maxQ, maxKv, capacity, hasUsedQ, cube, vector, bnSplitMode, dim, kvLayout;
        if (!ReadAttr(ctx, "batch_size", batch) || !ReadAttr(ctx, "num_heads_q", heads) ||
            !ReadAttr(ctx, "num_heads_kv", kvHeads) || !ReadAttr(ctx, "mask_mode", mask) ||
            !ReadAttr(ctx, "max_seqlen_q", maxQ) || !ReadAttr(ctx, "max_seqlen_kv", maxKv) ||
            !ReadAttr(ctx, "capacity", capacity) || !ReadAttr(ctx, "has_used_q", hasUsedQ) ||
            !ReadAttr(ctx, "cube_cores", cube) || !ReadAttr(ctx, "vector_cores", vector) ||
            !ReadAttr(ctx, "bn_split_mode", bnSplitMode) || !ReadAttr(ctx, "head_dim", dim) ||
            !mixed_quant_flash_attn::SupportedHeadDim(dim) || !ReadAttr(ctx, "kv_layout", kvLayout) || kvLayout < 0 ||
            kvLayout >= static_cast<int32_t>(mixed_quant_flash_attn::KvLayout::Invalid) ||
            (bnSplitMode != static_cast<int32_t>(KernelSplitMode::BN2_S1G_S2) &&
             bnSplitMode != static_cast<int32_t>(KernelSplitMode::BN1_S1_S2)) ||
            !mixed_quant_flash_attn::HasMixedCoreRatio(cube, vector) || batch < 1 || batch > 65535 || kvHeads < 1 ||
            heads < 1 || heads > 256 || heads % kvHeads != 0 || heads / kvHeads > 64 ||
            capacity != mixed_quant_flash_attn::ScheduleCapacity(batch, heads)) {
            return 1;
        }
        // ACLNN validates the output shape and passes its capacity as an attribute.
        const auto outputBytes = output->GetDataSize();
        if (outputBytes != 0 && outputBytes < static_cast<uint64_t>(capacity) * sizeof(*schedule)) {
            return 1;
        }
        const auto splitMode = static_cast<KernelSplitMode>(bnSplitMode);
        const bool mergeHeads = splitMode == KernelSplitMode::BN2_S1G_S2;
        const auto* cuQ = AsInt32(ctx.Input(0));
        const auto* usedKv = AsInt32(ctx.Input(1));
        const auto* usedQ = hasUsedQ ? AsInt32(ctx.Input(2)) : nullptr;
        if (cuQ == nullptr || usedKv == nullptr || (hasUsedQ && usedQ == nullptr) || cuQ[0] != 0 || cuQ[batch] < 1) {
            return 1;
        }

        load_balance::BaseInfo base;
        base.batchSize = batch;
        base.queryHeadNum = heads;
        base.kvHeadNum = kvHeads;
        base.headDimQk = dim;
        base.headDimV = dim;
        base.attenMaskFlag = mask != 0;
        base.sparseMode = mask;
        base.layoutQuery = load_balance::Layout::TND;
        constexpr load_balance::Layout kvLayouts[] = {load_balance::Layout::PA_BNBD, load_balance::Layout::PA_BBND,
                                                      load_balance::Layout::PA_NZ};
        base.layoutKv = kvLayouts[kvLayout];
        base.queryType = load_balance::DataType::BF16;
        base.kvType = load_balance::DataType::FP4_E2M1;
        base.actualQuerySeqSize.reserve(batch);
        base.actualKvSeqSize.reserve(batch);
        bool needInit = false;
        for (int32_t b = 0; b < batch; ++b) {
            if (cuQ[b + 1] < cuQ[b]) {
                return 1;
            }
            const int32_t span = cuQ[b + 1] - cuQ[b];
            const int32_t q = usedQ == nullptr ? span : usedQ[b];
            const int32_t kv = usedKv[b];
            if (q < 0 || q > span || kv < 0 || (maxQ != -1 && q > maxQ) || (maxKv != -1 && kv > maxKv) ||
                (mergeHeads && q > INT32_MAX / (heads / kvHeads))) {
                return 1;
            }
            base.actualQuerySeqSize.push_back(q);
            base.actualKvSeqSize.push_back(kv);
            base.querySeqSize = std::max(base.querySeqSize, static_cast<uint32_t>(q));
            base.kvSeqSize = std::max(base.kvSeqSize, static_cast<uint32_t>(kv));
            needInit |= q == 0 || q < span || kv == 0 || (mask == 3 && q > kv);
        }

        load_balance::DeviceInfo device;
        device.aicCoreMaxNum = cube;
        device.aivCoreMaxNum = vector;
        device.aicCoreMinNum = cube;
        device.aivCoreMinNum = vector;
        load_balance::SectionStreamKParam param;
        const auto configIndex = mixed_quant_flash_attn::SelectKernelConfig(dim, maxQ);
        const auto& config = mixed_quant_flash_attn::ConfigValue[configIndex];
        param.mBaseSize = config.s1;
        param.s2BaseSize = config.s2;
        param.fdOn = mixed_quant_flash_attn::EnableFlashDecode(maxKv, config.s2);
        param.kernelSplitMode = splitMode;
        param.l2Byte = kSectionL2BudgetBytes;
        param.fdTolerance = kFdMinSavedBlocks;
        param.fdLeastBlock = kFdMinFaBlocks;
        load_balance::SectionStreamKResult result;
        if ((param.fdOn && cube > mixed_quant_flash_attn::MaxFdSplits(dim, config.s2)) ||
            load_balance::SectionStreamK::Compute(device, base, param, result) != SECTION_STREAM_K_SUCCESS) {
            return 1;
        }
        const int64_t sectionWords = (static_cast<int64_t>(cube) + vector) * mixed_quant_flash_attn::kRecordWords;
        if (result.sectionNum == 0 ||
            result.sectionNum > (capacity - mixed_quant_flash_attn::kRecordWords) / sectionWords) {
            return 1;
        }
        for (uint32_t i = 0; i < result.sectionNum; ++i) {
            if (result.sectionFaResult[i].usedCoreNum > static_cast<uint32_t>(cube) ||
                !ValidFdSection(result.sectionFdResult[i], cube, vector, config.s1, base, mergeHeads)) {
                return 1;
            }
        }
        // Publish only after the complete plan has passed validation.
        const int64_t faWords = static_cast<int64_t>(result.sectionNum) * cube * mixed_quant_flash_attn::kRecordWords;
        const int64_t usedWords = mixed_quant_flash_attn::kRecordWords + result.sectionNum * sectionWords;
        std::fill_n(schedule, usedWords, 0);
        auto* faTable = schedule + mixed_quant_flash_attn::kRecordWords;
        auto* fdTable = faTable + faWords;
        int32_t bn = 0, m = 0, s2 = 0;
        bool hasFd = false;
        for (uint32_t i = 0; i < result.sectionNum; ++i) {
            const auto& fa = result.sectionFaResult[i];
            const auto& fd = result.sectionFdResult[i];
            auto* record = faTable + static_cast<int64_t>(i) * cube * mixed_quant_flash_attn::kRecordWords;
            for (uint32_t core = 0; core < fa.usedCoreNum; ++core, record += mixed_quant_flash_attn::kRecordWords) {
                record[mixed_quant_flash_attn::BnBegin] = bn;
                record[mixed_quant_flash_attn::MBegin] = m;
                record[mixed_quant_flash_attn::S2Begin] = s2;
                record[mixed_quant_flash_attn::BnEnd] = bn = fa.bNEnd[core];
                record[mixed_quant_flash_attn::MEnd] = m = fa.mEnd[core];
                record[mixed_quant_flash_attn::S2End] = s2 = fa.s2End[core];
                record[mixed_quant_flash_attn::FirstPartial] = fa.firstFdDataWorkspaceIdx[core];
            }
            record = fdTable + static_cast<int64_t>(i) * vector * mixed_quant_flash_attn::kRecordWords;
            for (uint32_t core = 0; core < fd.usedVecNum; ++core, record += mixed_quant_flash_attn::kRecordWords) {
                if (fd.mLen[core] == 0) {
                    continue;
                }
                const uint32_t task = fd.taskIdx[core];
                record[mixed_quant_flash_attn::FdBn] = fd.bNIdx[task];
                record[mixed_quant_flash_attn::FdM] = fd.mIdx[task];
                record[mixed_quant_flash_attn::FdPartial] = fd.workspaceIdx[task];
                record[mixed_quant_flash_attn::FdSplits] = fd.s2SplitNum[task];
                record[mixed_quant_flash_attn::FdRow] = fd.mStart[core];
                record[mixed_quant_flash_attn::FdRows] = fd.mLen[core];
            }
            hasFd |= fd.usedVecNum != 0;
        }
        schedule[mixed_quant_flash_attn::HasFd] = hasFd;
        schedule[mixed_quant_flash_attn::QueryTileRows] = param.mBaseSize;
        schedule[mixed_quant_flash_attn::KvTile] = param.s2BaseSize;
        schedule[mixed_quant_flash_attn::CubeCores] = cube;
        schedule[mixed_quant_flash_attn::VectorCores] = vector;
        schedule[mixed_quant_flash_attn::IsS1G] = mergeHeads;
        schedule[mixed_quant_flash_attn::NeedInitOutput] = needInit;
        schedule[mixed_quant_flash_attn::Sections] = result.sectionNum;
        return 0;
    }
};

namespace {
constexpr char kKernelType[] = "FiMixedQuantFlashAttnMetadata";
REGISTER_CPU_KERNEL(kKernelType, FiMixedQuantFlashAttnMetadataKernel);
}  // namespace
}  // namespace aicpu
