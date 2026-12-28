// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_rows.h"
#include "qlih_sort.h"

namespace qlih::demand {
// Hot slots are nonnegative. -1 means resident/padding, -2 means miss.
// No slot packing or hit bitmap is needed on the steady path.
__simt_vf__ __launch_bounds__(LANES) inline void Partition(__ubuf__ int* work, __ubuf__ const int* ids,
                                                           __gm__ const int16_t* slots, __gm__ int* missCount)
{
    const int tid = threadIdx.x;
    if (!slots) {
        for (int i = tid; i < TOPK; i += LANES) {
            work[ROW_SRC + i] = ids[i];
            work[ROW_DST + i] = -1;
        }
        if (!tid) {
            work[ROW_TOTAL] = 0;
            L2Store(missCount, 0);
        }
        asc_threadfence();
        return;
    }
    auto masks = reinterpret_cast<__ubuf__ uint32_t*>(work + TOPK);
    auto offsets = work + TOPK + TOPK / WARP;
    auto keys = reinterpret_cast<__ubuf__ float*>(work + KEY_START);
    // Issue all four independent lookups before consuming any slot.
    // Keep lane-local IDs and slots live across the warp prefix scan.
    constexpr int items = TOPK / LANES;
    static_assert(items == 4 && TOPK % LANES == 0);
    int id[items], slot[items];
#pragma unroll 4
    for (int j = 0; j < items; ++j) {
        id[j] = ids[tid + j * LANES];
        slot[j] = id[j] < 0 ? RESIDENT_SLOT : L2Load(slots + id[j]);
    }
    const int lane = tid & (WARP - 1);
    int localRank[items];
#pragma unroll 4
    for (int j = 0; j < items; ++j) {
        const uint32_t mask = asc_ballot(int(slot[j] == MISS_SLOT));
        if (!lane) masks[(tid + j * LANES) / WARP] = mask;
        localRank[j] = __popc(mask & ((1U << lane) - 1U));
    }
    asc_syncthreads();
    int n = ScanMasks(masks, offsets, TOPK / WARP, offsets + TOPK / WARP);
    if (!tid) {
        work[ROW_TOTAL] = n;
        L2Store(missCount, n);
    }
    const int bucket = n <= 1     ? 0
                       : n <= 128 ? ((n + WARP - 1) & -WARP)
                       : n <= 512 ? ((n + 127) & ~127)
                                  : (n <= 1024 ? 1024 : TOPK);
    auto payload = work + KEY_START + bucket;
    auto src = work + ROW_SRC;
    auto dst = work + ROW_DST;
#pragma unroll 4
    for (int j = 0; j < items; ++j) {
        const int i = tid + j * LANES;
        const int rank = offsets[i / WARP] + localRank[j];
        if (slot[j] == MISS_SLOT) {
            if (n == 1) {
                src[0] = id[j];
            } else {
                keys[rank] = -static_cast<float>(id[j] + 1);
                payload[rank] = id[j];
            }
            dst[rank] = RESIDENT_SLOT;
        } else {
            const int out = n + i - rank;
            src[out] = id[j];
            dst[out] = slot[j];
        }
    }
    // Sort32 carries the source ID as payload. Padding can never win.
    for (int i = n + tid; i < bucket; i += LANES) {
        keys[i] = -1.0e30F;
        payload[i] = 0;
    }
    asc_threadfence();
}

struct SlotSink {
    __gm__ const int16_t* slots;
    __gm__ int *src, *dst, *counts;

    __aicore__ inline void Publish(const AscendC::LocalTensor<uint8_t>& arena, const AscendC::LocalTensor<int32_t>& ids,
                                   uint32_t row)
    {
        auto out = src + row * TOPK;
        // During publish, only the selected ids and the next QK tile are live.
        // This region fits between the streaming ids and the LD merge output.
        constexpr uint32_t begin = 136 * 1024;
        static_assert(begin + (KEY_START + 4 * TOPK) * sizeof(float) <= 196 * 1024);
        auto work = arena[begin].ReinterpretCast<int32_t>();
        auto target = dst + row * TOPK;
        VectorPipeBarrier();
        asc_vf_call<Partition>(dim3(LANES), (__ubuf__ int*)work.GetPhyAddr(), (__ubuf__ const int*)ids.GetPhyAddr(),
                               slots, counts + row);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        int n = work.GetValue(ROW_TOTAL);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        if (n > 1) {
            auto keys = work[KEY_START].ReinterpretCast<float>();
            const uint32_t bucket = n <= 128 ? ((n + WARP - 1) & -WARP) : qlih_sort::SortLength(n);
            auto scratch = keys[2 * TOPK];
            const bool inScratch = qlih_sort::SortPairs(keys, scratch, bucket);
            auto sorted = inScratch ? scratch : keys;
            VectorPipeBarrier();
            asc_vf_call<EmitMisses>((__ubuf__ uint32_t*)sorted.GetPhyAddr(),
                                    (__ubuf__ uint32_t*)work[ROW_SRC].GetPhyAddr(), n);
        }
        VectorPipeBarrier();
        AscendC::GlobalTensor<int32_t> sourceOut, targetOut;
        sourceOut.SetGlobalBuffer(out);
        targetOut.SetGlobalBuffer(target);
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopy(sourceOut, work[ROW_SRC], TOPK);
        AscendC::DataCopy(targetOut, work[ROW_DST], TOPK);
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }
};
}  // namespace qlih::demand
