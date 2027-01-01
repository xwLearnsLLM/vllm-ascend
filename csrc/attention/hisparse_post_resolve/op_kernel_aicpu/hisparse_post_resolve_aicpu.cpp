// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "status.h"

namespace aicpu {
namespace {
constexpr int kWidth = 32768;
constexpr int kPage = 128;

struct Plan {
    const int32_t *mask, *src, *dst, *counts, *source;
    int32_t *tags;
    int16_t *lru;
    int64_t pool, pages, hot;

    // Same stable order as the AIV resolver: remaining non-hits, victims, hits.
    // The mask includes every matching slot even if two tags refer to the same Host row.
    bool Commit(int64_t b, int16_t *scratch) const
    {
        const int32_t *header = mask + b * (8 + hot / 32);
        if (!header[0]) return true;
        const int64_t state = int64_t(header[0]) - 1;
        const int n = counts[b];
        if (state < 0 || state >= pool || n < 0 || n > hot) return false;

        const auto *bits = reinterpret_cast<const uint32_t *>(header + 8);
        auto *order = lru + state * hot;
        auto *row = tags + state * hot;
        const auto *slots = dst + b * kWidth;
        const auto *ids = src + b * kWidth;
        const auto *table = source + b * pages;
        int free = 0, hit = 0;
        for (int i = 0; i < hot; ++i) {
            const unsigned slot = static_cast<unsigned>(order[i]);
            if (slot >= hot) return false;
            if ((bits[slot >> 5] >> (slot & 31)) & 1U) {
                scratch[hot - 1 - hit++] = static_cast<int16_t>(slot);
            } else {
                scratch[free++] = static_cast<int16_t>(slot);
            }
        }
        if (free < n) return false;
        for (int i = 0; i < n; ++i) {
            if (slots[i] != scratch[i] || ids[i] < 0 || ids[i] / kPage >= pages) return false;
            const int page = table[ids[i] / kPage];
            if (page <= 0 || page > INT32_MAX / kPage) return false;
        }
        for (int i = 0; i < n; ++i)
            row[slots[i]] = table[ids[i] / kPage] * kPage + ids[i] % kPage;
        std::copy(scratch + n, scratch + free, order);
        std::copy_n(scratch, n, order + free - n);
        std::reverse_copy(scratch + free, scratch + hot, order + free);
        return true;
    }
};

class HisparsePostResolveCpuKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext &ctx) override
    {
        Tensor *t[7];
        for (int i = 0; i < 7; ++i) {
            t[i] = ctx.Input(i);
            if (!t[i] || !t[i]->GetData() || !t[i]->GetTensorShape() ||
                t[i]->GetDataType() != (i == 6 ? DT_INT16 : DT_INT32)) return KERNEL_STATUS_PARAM_INVALID;
        }
        const int64_t batch = t[3]->NumElements(), pool = t[5]->GetTensorShape()->GetDimSize(0);
        if (batch <= 0 || pool <= 0 || batch > INT32_MAX || pool > INT32_MAX || !ctx.Output(0) || !ctx.Output(1) ||
            ctx.Output(0)->GetData() != t[5]->GetData() || ctx.Output(1)->GetData() != t[6]->GetData())
            return KERNEL_STATUS_PARAM_INVALID;
        const int64_t hot = t[5]->NumElements() / pool, pages = t[4]->NumElements() / batch;
        if (hot <= 0 || hot >= kWidth || hot % 512 || pages <= 0 || pages > INT32_MAX / kPage ||
            t[0]->NumElements() != batch * (8 + hot / 32) || t[1]->NumElements() != batch * kWidth ||
            t[2]->NumElements() != batch * kWidth || t[4]->NumElements() != batch * pages ||
            t[5]->NumElements() != pool * hot || t[6]->NumElements() != pool * hot) return KERNEL_STATUS_PARAM_INVALID;

        auto ints = [&](int i) { return static_cast<int32_t *>(t[i]->GetData()); };
        const Plan plan{ints(0), ints(1), ints(2), ints(3), ints(4), ints(5),
                        static_cast<int16_t *>(t[6]->GetData()), pool, pages, hot};
        std::atomic<bool> ok{true};
        auto shard = [&](int64_t begin, int64_t end) {
            std::vector<int16_t> scratch(hot);
            for (int64_t b = begin; b < end; ++b)
                if (!plan.Commit(b, scratch.data())) ok.store(false, std::memory_order_relaxed);
        };
        if (batch == 1) shard(0, 1);
        else if (CpuKernelUtils::ParallelFor(ctx, batch, 1, shard) != KERNEL_STATUS_OK) return KERNEL_STATUS_INNER_ERROR;
        return ok.load() ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
    }
};
}  // namespace

static const char *kernelType = "HisparsePostResolve";
REGISTER_CPU_KERNEL(kernelType, HisparsePostResolveCpuKernel);
}  // namespace aicpu
