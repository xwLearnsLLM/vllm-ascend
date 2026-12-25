// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/arch35/qlih_rows.h"
#include "../../hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/arch35/qlih_sort.h"

namespace qlih::demand {
// Hot slots are nonnegative. -1 means resident/padding, -2 means miss.
// No slot packing or hit bitmap is needed on the steady path.
__simt_vf__ __launch_bounds__(LANES) inline void Partition(
    __ubuf__ int *work, __ubuf__ const int *ids, __gm__ const int16_t *slots, __gm__ int *missCount)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + TOPK);
    auto offsets = work + TOPK + TOPK / WARP;
    auto keys = reinterpret_cast<__ubuf__ float *>(work + KEY_START);
    for (int i = tid; i < TOPK; i += LANES) {
        int slot = ids[i] < 0 ? -1 : L2Load(slots + ids[i]);
        work[i] = slot;
        const uint32_t mask = asc_ballot(int(slot == -2));
        if (!(tid & 31)) masks[i / WARP] = mask;
    }
    asc_syncthreads();
    int n = ScanMasks(masks, offsets, TOPK / WARP, offsets + TOPK / WARP);
    if (!tid) {
        work[ROW_TOTAL] = n;
        L2Store(missCount, n);
    }
    int bucket = n <= 512 ? ((n + 127) & ~127) : (n <= 1024 ? 1024 : TOPK);
    auto payload = work + KEY_START + bucket;
    auto src = work + ROW_SRC;
    auto dst = work + ROW_DST;
    for (int i = tid; i < TOPK; i += LANES) {
        int rank = MaskRank(masks, offsets, i);
        if (work[i] == -2) {
            // Negative keys sort in ascending source order. All ids fit
            // exactly in float, no score or route bits share this word.
            keys[rank] = -static_cast<float>(ids[i] + 1);
            payload[rank] = ids[i];
            dst[rank] = -1;
        } else {
            int out = n + i - rank;
            src[out] = ids[i];
            dst[out] = work[i];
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
    __gm__ const int16_t *slots;
    __gm__ int *src, *dst, *counts;

    __aicore__ inline void Publish(const AscendC::LocalTensor<uint8_t> &arena,
                                   const AscendC::LocalTensor<int32_t> &ids, uint32_t row)
    {
        auto out = src + row * TOPK;
        // During publish, only the selected ids and the next QK tile are live.
        // This region fits between the streaming ids and the LD merge output.
        constexpr uint32_t begin = 136 * 1024;
        static_assert(begin + (KEY_START + 4 * TOPK) * sizeof(float) <= 196 * 1024);
        auto work = arena[begin].ReinterpretCast<int32_t>();
        auto target = dst + row * TOPK;
        VectorPipeBarrier();
        asc_vf_call<Partition>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            (__ubuf__ const int *)ids.GetPhyAddr(), slots, counts + row);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        int n = work.GetValue(ROW_TOTAL);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        if (n) {
            auto keys = work[KEY_START].ReinterpretCast<float>();
            qlih_sort::SortAll(keys, keys[2 * TOPK], qlih_sort::SortLength(n));
            VectorPipeBarrier();
            asc_vf_call<EmitMisses>((__ubuf__ uint32_t *)keys.GetPhyAddr(),
                                    (__ubuf__ uint32_t *)work[ROW_SRC].GetPhyAddr(), n);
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
} // namespace qlih::demand
