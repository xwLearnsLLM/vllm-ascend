// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include "hisparse_prepare_plan.h"
#include <atomic>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace {
constexpr uint32_t kInputs = 10;
constexpr uint32_t kOutputs = 6;
constexpr uint32_t kHistories = 3;

class HisparsePreparePlanCpuKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext &ctx) override
    {
        Tensor *in[kInputs];
        Tensor *out[kOutputs];
        for (uint32_t i = 0; i < kInputs; ++i) {
            in[i] = ctx.Input(i);
            if (!Valid(in[i])) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        for (uint32_t i = 0; i < kOutputs; ++i) {
            out[i] = ctx.Output(i);
            if (!Valid(out[i])) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        const int64_t rows = in[2]->NumElements();
        const int64_t capacity = in[3]->NumElements();
        const int64_t tokens = in[1]->NumElements();
        if (rows <= 0 || rows > capacity || capacity > INT32_MAX || tokens <= 0 ||
            in[0]->NumElements() != rows + 1 || out[4]->NumElements() != 1) {
            return KERNEL_STATUS_PARAM_INVALID;
        }
        for (uint32_t i = 5; i < kOutputs; ++i) {
            if (out[i]->NumElements() != rows) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }

        auto attr = [&ctx](const char *key) -> int64_t {
            const auto value = ctx.GetAttr(key);
            return value ? value->GetInt() : 0;
        };
        auto data = [](Tensor *tensor) { return static_cast<int32_t *>(tensor->GetData()); };
        const auto stride = attr("page_stride");
        const auto block = attr("kv_block_size"), nullPage = attr("resident_hot_block_null_value");
        if (block < 1 || block > 4096 || (block & (block - 1)) || nullPage < INT32_MIN || nullPage > INT32_MAX)
            return KERNEL_STATUS_PARAM_INVALID;
        const hisparse_slots::Table source{data(in[4]), attr("source_width"), attr("source_stride")};
        const hisparse_slots::Table resident{data(in[5]), attr("resident_width"), attr("resident_stride")};
        const hisparse_slots::Table hot{data(in[6]), attr("hot_width"), attr("hot_stride")};
        const int64_t width = std::max({source.width, resident.width, hot.width});
        if (stride < 1 || stride > INT32_MAX || !Fits(in[4], source, rows) || !Fits(in[5], resident, capacity) ||
            !Fits(in[6], hot, rows) || width > INT64_MAX / (3 * capacity) ||
            out[3]->NumElements() != 3 * capacity * width) {
            return KERNEL_STATUS_PARAM_INVALID;
        }
        int64_t historyWidth = hot.width;
#ifdef VLLM_HISPARSE_PREPARE_A3
        const bool cached = in[7]->NumElements() != (capacity + 1) * hot.width;
        if (cached) {
            const int64_t depth = ctx.Output(6) ? ctx.Output(6)->NumElements() / capacity : 0;
            if (depth < 1 || depth > hisparse_slots::kMaxSlots) return KERNEL_STATUS_PARAM_INVALID;
            historyWidth += 1 + depth;
        }
#endif
        for (uint32_t i = 0; i < kHistories; ++i) {
            const int64_t count = (capacity + 1) * (i == 0 ? historyWidth : 1);
            if (out[i]->GetData() != in[7 + i]->GetData() || out[i]->NumElements() != count ||
                in[7 + i]->NumElements() != count) {
                return KERNEL_STATUS_PARAM_INVALID;
            }
        }
        const hisparse_slots::Batch batch{
            rows, capacity, tokens, width, static_cast<int32_t>(stride),
            data(in[0]), data(in[1]), data(in[2]), data(in[3]), source, resident, hot,
            data(out[0]), data(out[1]), data(out[2]), data(out[3]), data(out[4]),
            data(out[5]), int(block), int(nullPage)};
        auto *tags = ctx.Output(6), *inverse = ctx.Output(7), *slots = ctx.Output(8);
        auto *empty = ctx.Output(9), *meta = ctx.Output(10);
        if (!Valid(tags) || !Valid(inverse) || !Valid(empty) || !Valid(meta) || !slots ||
            !slots->GetData() || !slots->GetTensorShape() || slots->GetDataType() != DT_INT16 ||
            !Valid(ctx.Input(10)) || ctx.Input(10)->GetData() != tags->GetData()) return KERNEL_STATUS_PARAM_INVALID;
        const int64_t depth = tags->NumElements() / capacity;
        const int64_t pitch = slots->NumElements() / rows;
        const int64_t pages = inverse->NumElements() / rows;
        if (depth < 1 || depth > 32768 || pitch < 128 || pitch > (1 << 21) || pitch % 128 ||
            pages <= 0 || pages > INT32_MAX / block || tags->NumElements() != capacity * depth ||
            inverse->NumElements() != rows * pages || slots->NumElements() != rows * pitch ||
            empty->NumElements() != rows * ((depth + 127) / 128 * 128) || meta->NumElements() != rows * 6) return KERNEL_STATUS_PARAM_INVALID;
        hisparse_slots::Demand d{int(depth), int(pitch), int(pages), data(tags), data(inverse),
            static_cast<int16_t *>(slots->GetData()), data(empty), data(meta)};
#ifdef VLLM_HISPARSE_PREPARE_A3
        d.cached = cached;
#endif
        if (!hisparse_slots::Prepare(batch, d)) return KERNEL_STATUS_PARAM_INVALID;
        std::atomic<bool> ok{true};
        auto shard = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                if (!hisparse_slots::PrepareRow(batch, d, i)) ok.store(false, std::memory_order_relaxed);
            }
        };
        if (rows == 1) shard(0, 1);
        else if (CpuKernelUtils::ParallelFor(ctx, rows, 1, shard) != KERNEL_STATUS_OK) return KERNEL_STATUS_PARAM_INVALID;
        return ok.load() ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
    }

private:
    static bool Valid(Tensor *tensor)
    {
        return tensor && tensor->GetData() && tensor->GetTensorShape() && tensor->GetDataType() == DT_INT32;
    }

    static bool Fits(Tensor *tensor, const hisparse_slots::Table &table, int64_t rows)
    {
        const int64_t size = tensor->NumElements();
        return table.width > 0 && table.width <= INT32_MAX && table.stride >= table.width &&
               size >= table.width && (size - table.width) / table.stride >= rows - 1;
    }
};

static const char *kernelType = "HisparsePreparePlan";
REGISTER_CPU_KERNEL(kernelType, HisparsePreparePlanCpuKernel);
}  // namespace
}  // namespace aicpu
