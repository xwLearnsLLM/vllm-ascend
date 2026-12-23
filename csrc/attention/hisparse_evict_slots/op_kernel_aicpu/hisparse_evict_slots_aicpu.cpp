#include "hisparse_evict_slots.h"

#include <atomic>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace {
class HisparseEvictSlotsCpuKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext &ctx) override
    {
        const auto attr = ctx.GetAttr("reserve");
        const auto group = ctx.GetAttr("group_size");
        if (!attr || !group || group->GetInt() < 1 || group->GetInt() > INT32_MAX) return KERNEL_STATUS_PARAM_INVALID;
        const auto target = attr->GetInt();
        Tensor *t[9];
        for (int i = 0; i < 9; ++i) {
            t[i] = i < 8 ? ctx.Input(i) : ctx.Output(1);
            if (!t[i] || !t[i]->GetData() || !t[i]->GetTensorShape() ||
                t[i]->GetDataType() != (i == 1 ? DT_UINT16 : DT_INT32)) return KERNEL_STATUS_PARAM_INVALID;
        }
        const int64_t rows = t[4]->NumElements(), pool = t[7]->GetTensorShape()->GetDimSize(0);
        if (target < 0 || target > 32640 || rows <= 0 || rows > pool || pool > INT32_MAX ||
            !ctx.Output(0) || ctx.Output(0)->GetData() != t[7]->GetData()) return KERNEL_STATUS_PARAM_INVALID;
        const int64_t pitch = t[1]->NumElements() / (rows * 4);
        const int64_t depth = t[7]->NumElements() / pool;
        const int64_t pages = t[6]->NumElements() / rows, width = t[5]->NumElements() / rows;
        if (depth <= 0 || depth > 32768 || pitch <= 0 || pitch > (1 << 21) || pages <= 0 ||
            pages > INT32_MAX / 128 || width <= 0 || width > INT32_MAX) return KERNEL_STATUS_PARAM_INVALID;
        const int64_t sizes[] = {rows * 6, rows * 4 * pitch, rows * 32768, rows * 32768,
            rows, rows * width, rows * pages, pool * depth, rows * depth};
        for (int i = 0; i < 9; ++i) {
            if (t[i]->NumElements() != sizes[i]) return KERNEL_STATUS_PARAM_INVALID;
        }
        auto ints = [&](int i) { return static_cast<int32_t *>(t[i]->GetData()); };
        const hisparse::demand::Batch batch{int(rows), int(pool), int(pitch), 4, int(depth), int(pages),
            int(width), int(target), ints(0), static_cast<uint16_t *>(t[1]->GetData()), ints(2), ints(3),
            ints(4), ints(5), ints(6), ints(7), static_cast<uint32_t *>(t[8]->GetData()), int(group->GetInt())};
        std::atomic<bool> ok{true};
        auto shard = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                if (!hisparse::demand::Commit(batch, i)) ok.store(false, std::memory_order_relaxed);
            }
        };
        if (rows == 1) shard(0, 1);
        else if (CpuKernelUtils::ParallelFor(ctx, rows, 1, shard) != KERNEL_STATUS_OK) return KERNEL_STATUS_PARAM_INVALID;
        return ok.load() ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
    }

};

static const char *kernelType = "HisparseEvictSlots";
REGISTER_CPU_KERNEL(kernelType, HisparseEvictSlotsCpuKernel);
}  // namespace
}  // namespace aicpu
