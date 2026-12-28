#include "hisparse_post_qlih.h"

#include <atomic>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace fe_contract = qlih::demand;
namespace {
class HisparsePostQLIHCpuKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext& ctx) override
    {
        const auto attr = ctx.GetAttr("reserve");
        const auto group = ctx.GetAttr("group_size");
        if (!attr || !group || group->GetInt() < 1 || group->GetInt() > INT32_MAX) return KERNEL_STATUS_PARAM_INVALID;
        const auto blockAttr = ctx.GetAttr("kv_block_size");
        if (!blockAttr) return KERNEL_STATUS_PARAM_INVALID;
        const auto block = blockAttr->GetInt();
        if (block < 1 || block > fe_contract::MAX_KV_BLOCK_SIZE || (block & (block - 1)))
            return KERNEL_STATUS_PARAM_INVALID;
        const auto target = attr->GetInt();
        Tensor* t[9];
        for (int i = 0; i < 9; ++i) {
            t[i] = i < 8 ? ctx.Input(i) : ctx.Output(1);
            if (!t[i] || !t[i]->GetData() || !t[i]->GetTensorShape() ||
                t[i]->GetDataType() != (i == 1 ? DT_UINT16 : DT_INT32))
                return KERNEL_STATUS_PARAM_INVALID;
        }
        const int64_t rows = t[4]->NumElements(), pool = t[7]->GetTensorShape()->GetDimSize(0);
        if (target < 0 || target > fe_contract::MAX_HOT_SLOTS || rows <= 0 || rows > pool || pool > INT32_MAX ||
            !ctx.Output(0) || ctx.Output(0)->GetData() != t[7]->GetData())
            return KERNEL_STATUS_PARAM_INVALID;
        const int64_t pitch = t[1]->NumElements() / rows;
        const int64_t depth = t[7]->NumElements() / pool;
        const int64_t pages = t[6]->NumElements() / rows, width = t[5]->NumElements() / rows;
        if (depth <= 0 || depth > fe_contract::MAX_HOT_SLOTS || pitch <= 0 || pitch > fe_contract::MAX_SOURCE_TOKENS ||
            pages <= 0 || pages > (int64_t(INT32_MAX) + 1) / block || width <= 0 || width > INT32_MAX)
            return KERNEL_STATUS_PARAM_INVALID;
        const int64_t sizes[] = {rows * fe_contract::META_WIDTH,
                                 rows * pitch,
                                 rows * qlih::PLAN_CAPACITY,
                                 rows * qlih::PLAN_CAPACITY,
                                 rows,
                                 rows * width,
                                 rows * pages,
                                 pool * depth,
                                 rows * depth};
        for (int i = 0; i < 9; ++i) {
            if (t[i]->NumElements() != sizes[i]) return KERNEL_STATUS_PARAM_INVALID;
        }
        auto ints = [&](int i) { return static_cast<int32_t*>(t[i]->GetData()); };
        const hisparse::demand::Batch batch{int(rows),
                                            int(pool),
                                            int(pitch),
                                            int(depth),
                                            int(pages),
                                            int(width),
                                            int(target),
                                            ints(0),
                                            static_cast<uint16_t*>(t[1]->GetData()),
                                            ints(2),
                                            ints(3),
                                            ints(4),
                                            ints(5),
                                            ints(6),
                                            ints(7),
                                            static_cast<uint32_t*>(t[8]->GetData()),
                                            int(group->GetInt()),
                                            int(block)};
        auto parallel = [&](int jobs, auto task) {
            if (jobs == 1) return task(0);
            std::atomic<bool> ok{true};
            auto shard = [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i)
                    if (!task(int(i))) ok.store(false, std::memory_order_relaxed);
            };
            return CpuKernelUtils::ParallelFor(ctx, jobs, 1, shard) == KERNEL_STATUS_OK && ok.load();
        };
        return hisparse::demand::Run(batch, parallel) ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
    }
};

static const char* kernelType = "HisparsePostQLIH";
REGISTER_CPU_KERNEL(kernelType, HisparsePostQLIHCpuKernel);
}  // namespace
}  // namespace aicpu
