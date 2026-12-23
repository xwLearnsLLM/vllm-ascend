#include "hisparse_demand.h"
#include "hisparse_find_evict.h"

#include <atomic>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace {
namespace fe = hisparse::fe;

// Tensor ranks and contiguity are checked by the Torch binding. Check the
// storage sizes again here before indexing a request or persistent row.
bool LoadBatch(CpuKernelContext &ctx, fe::Batch &batch)
{
    Tensor *inputs[11];
    for (uint32_t i = 0; i < 11; ++i) {
        inputs[i] = ctx.Input(i);
        const auto expected = i == 1 ? DT_UINT16 : DT_INT32;
        if (!inputs[i] || !inputs[i]->GetData() || !inputs[i]->GetTensorShape() ||
            inputs[i]->GetDataType() != expected) {
            return false;
        }
    }
    for (uint32_t i = 0; i < 5; ++i) {
        const auto *out = ctx.Output(i);
        if (!out || out->GetData() != inputs[i + 6]->GetData() ||
            out->GetDataType() != DT_INT32 || out->NumElements() != inputs[i + 6]->NumElements()) {
            return false;
        }
    }

    const int64_t rows = inputs[0]->GetTensorShape()->GetDimSize(0);
    const int64_t poolRows = inputs[6]->GetTensorShape()->GetDimSize(0);
    if (rows <= 0 || rows > INT32_MAX || poolRows <= 0 || poolRows > INT32_MAX) {
        return false;
    }
    const int64_t pitch = inputs[6]->NumElements() / poolRows;
    const int64_t depth = inputs[7]->NumElements() / poolRows;
    if (pitch <= 0 || pitch > (1 << 21) || depth <= 0 || depth > fe::kPlan || depth % 32 != 0) {
        return false;
    }
    const int64_t scoreRoutes = inputs[1]->NumElements() / (rows * pitch);
    if (scoreRoutes < fe::kSmallRoutes || scoreRoutes > fe::kRoutes) return false;
    const int64_t sizes[] = {
        rows * fe::kSnapshotWidth, rows * scoreRoutes * pitch, poolRows * (depth / 32),
        rows * fe::kPlan, rows * fe::kPlan, rows, poolRows * pitch, poolRows * depth,
        poolRows * fe::kStateWidth, poolRows * fe::kCandidates, poolRows};
    for (uint32_t i = 0; i < 11; ++i) {
        if (inputs[i]->NumElements() != sizes[i]) {
            return false;
        }
    }

    auto ints = [&](int i) { return static_cast<int32_t *>(inputs[i]->GetData()); };
    batch = {static_cast<int>(rows), static_cast<int>(poolRows), static_cast<int>(pitch),
             static_cast<int>(depth), ints(0),
             static_cast<const uint16_t *>(inputs[1]->GetData()), ints(2), ints(3), ints(4),
             ints(5), ints(6), ints(7), ints(8), ints(9), ints(10), static_cast<int>(scoreRoutes)};
    return true;
}

class HisparseFindEvictCpuKernel final : public CpuKernel {
public:
    static uint32_t Demand(CpuKernelContext &ctx, int64_t target)
    {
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
        if (depth <= 0 || depth > fe::kPlan || pitch <= 0 || pitch > (1 << 21) || pages <= 0 ||
            pages > INT32_MAX / 128 || width <= 0 || width > INT32_MAX) return KERNEL_STATUS_PARAM_INVALID;
        const int64_t sizes[] = {rows * 8, rows * 4 * pitch, rows * fe::kPlan, rows * fe::kPlan,
            rows, rows * width, rows * pages, pool * depth, rows * depth};
        for (int i = 0; i < 9; ++i) {
            if (t[i]->NumElements() != sizes[i]) return KERNEL_STATUS_PARAM_INVALID;
        }
        auto ints = [&](int i) { return static_cast<int32_t *>(t[i]->GetData()); };
        const hisparse::demand::Batch batch{int(rows), int(pool), int(pitch), 4, int(depth), int(pages),
            int(width), int(target), ints(0), static_cast<uint16_t *>(t[1]->GetData()), ints(2), ints(3),
            ints(4), ints(5), ints(6), ints(7), static_cast<uint32_t *>(t[8]->GetData())};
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

    uint32_t Compute(CpuKernelContext &ctx) override
    {
        if (auto reserve = ctx.GetAttr("reserve")) return Demand(ctx, reserve->GetInt());
        fe::Batch batch;
        if (!LoadBatch(ctx, batch)) {
            return KERNEL_STATUS_PARAM_INVALID;
        }
        // Report invalid QLIH plans and FE commit failures via the device
        // task. No synchronous per-group device-to-host status read is needed.
        for (int i = 0; i < batch.rows; ++i) {
            const auto *s = batch.snapshot + static_cast<size_t>(i) * fe::kSnapshotWidth;
            if (s[0] < 0 || (s[0] > 0 && (s[1] < 0 || s[1] >= batch.poolRows))) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        if (batch.rows == 1) {
            fe::ProcessRow(batch, 0);
        } else {
            auto shard = [&](int64_t begin, int64_t end) {
                for (int64_t b = begin; b < end; ++b) {
                    fe::ProcessRow(batch, b);
                }
            };
            const auto status = CpuKernelUtils::ParallelFor(ctx, batch.rows, 1, shard);
            if (status != KERNEL_STATUS_OK) return status;
        }
        for (int i = 0; i < batch.rows; ++i) {
            const auto *s = batch.snapshot + static_cast<size_t>(i) * fe::kSnapshotWidth;
            if (s[0] > 0 && batch.state[static_cast<size_t>(s[1]) * fe::kStateWidth + 1] != 1) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        return KERNEL_STATUS_OK;
    }
};

static const char *kernelType = "HisparseFindEvict";
REGISTER_CPU_KERNEL(kernelType, HisparseFindEvictCpuKernel);
}  // namespace
}  // namespace aicpu
