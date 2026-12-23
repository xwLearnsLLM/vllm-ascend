#pragma once
#include "qlih_rows.h"
#include "qlih_sort.h"

namespace qlih {
struct HitSink {
    __gm__ const int *resident;
    __gm__ const int *pool;
    __gm__ int *src;
    __gm__ int *dst;
    __gm__ int *counts;
    __gm__ int *protection;
    int start, words;
    int pages;
    int kvBlock;
    int nullBlock;
    int first;
    bool wide = false;
    __gm__ const int *cachedResident = nullptr;
    int cachedPages = 0;
    int cachedPrefix = -1;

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
        auto flags = protection + (row - start) * ((words + 8) & ~7);
        // The first lookup is a compact resident-page table. Keep it in UB
        // to remove one dependent GM lookup per selected source.
        static_assert(begin + (ROW_DST + TOPK) * sizeof(int32_t) <= 196 * 1024);
        int prefixLimit = -1;
        bool cached = wide && cachedResident == resident && cachedPages == pages;
        if (words && pages <= PAGE_LIMIT && (!cached || cachedPrefix < 0)) {
            AscendC::GlobalTensor<int32_t> blocks;
            blocks.SetGlobalBuffer(const_cast<__gm__ int *>(resident));
            AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(pages * sizeof(int32_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
            AscendC::DataCopyPad(work[PAGE_TABLE], blocks, copy, pad);
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        }
        bool residentOnly = false;
        if (words && pages <= PAGE_LIMIT) {
            if (wide) {
                if (!cached) {
                    asc_vf_call<CheckWideLayout>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(), pages, nullBlock);
                    SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
                    int boundary = work.GetValue(ROW_TOTAL);
                    cachedResident = resident;
                    cachedPages = pages;
                    cachedPrefix = boundary < 0 ? -1 : boundary * kvBlock;
                }
                prefixLimit = cachedPrefix;
                residentOnly = prefixLimit == 0;
                if (residentOnly) asc_vf_call<PublishResidentStatus>(dim3(LANES), counts + row, flags + words);
            } else {
                asc_vf_call<CheckResident>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
                    counts + row, flags + words, pages, nullBlock);
                SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
                residentOnly = !work.GetValue(ROW_TOTAL);
            }
            if (residentOnly) {
                AscendC::GlobalTensor<int32_t> sourceOut, targetOut;
                sourceOut.SetGlobalBuffer(out);
                targetOut.SetGlobalBuffer(target);
                AscendC::Duplicate(work[ROW_DST], -1, TOPK);
                SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
                AscendC::DataCopy(sourceOut, ids, TOPK);
                AscendC::DataCopy(targetOut, work[ROW_DST], TOPK);
                SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
                return;
            }
        }
        VectorPipeBarrier();
        asc_vf_call<Classify>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            (__ubuf__ const int *)ids.GetPhyAddr(), resident, pool, counts + row,
            kvBlock, nullBlock, first, pages, words, prefixLimit);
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
        AscendC::GlobalTensor<int32_t> sourceOut, targetOut, protectionOut;
        sourceOut.SetGlobalBuffer(out);
        targetOut.SetGlobalBuffer(target);
        protectionOut.SetGlobalBuffer(flags);
        SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
        AscendC::DataCopy(sourceOut, work[ROW_SRC], TOPK);
        AscendC::DataCopy(targetOut, work[ROW_DST], TOPK);
        AscendC::DataCopyExtParams protectionCopy{
            1U, static_cast<uint32_t>((words + 1) * sizeof(int32_t)), 0U, 0U, 0U};
        if (words) AscendC::DataCopyPad(protectionOut, work, protectionCopy);
        // The next row's page table and sorting scratch reuse this arena.
        SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
    }
};
} // namespace qlih
