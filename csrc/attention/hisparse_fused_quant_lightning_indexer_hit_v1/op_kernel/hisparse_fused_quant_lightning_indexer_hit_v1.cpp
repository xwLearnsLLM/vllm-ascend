// On A5, AIC and its two AIVs use the same page schedule. All AIVs,
// including those with no score tile, participate in the phase barriers.
#include "kernel_operator.h"
#if (__CCE_AICORE__ == 310)
#include "arch35/qlih_kernel.h"

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_hit_v1(
    GM_ADDR indexWeights, GM_ADDR queryDequantScale, GM_ADDR query,
    GM_ADDR indexKeyDequantScale, GM_ADDR indexKeyCache, GM_ADDR indexBlockTable,
    GM_ADDR residentBlockTable, GM_ADDR hotBlockTable, GM_ADDR actualSeqLengthsQuery,
    GM_ADDR actualSeqLengthsKey, GM_ADDR numValidRows, GM_ADDR isFirstFill,
    GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool, GM_ADDR reqEpochs, GM_ADDR rowState,
    GM_ADDR evictSlots, GM_ADDR evictCounts, GM_ADDR usedSlotBitmap, GM_ADDR slotSrcPool,
    GM_ADDR usedSlotBitmapOut, GM_ADDR scoreKeys, GM_ADDR snapshot, GM_ADDR topkSrcIds,
    GM_ADDR topkDstSlots, GM_ADDR topkMissCounts, GM_ADDR missSrcIds, GM_ADDR missDstSlots,
    GM_ADDR missCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(QlihTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    // The ACLNN binding requires aliasing for the in-place bitmap.
    (void)usedSlotBitmapOut;
    qlih_v1::Kernel kernel;
    kernel.t = data;
    kernel.x = qlih_v1::Inputs{
        (__gm__ int *)residentBlockTable, (__gm__ int *)hotBlockTable,
        (__gm__ int *)actualSeqLengthsQuery, (__gm__ int *)actualSeqLengthsKey,
        (__gm__ int *)isFirstFill, (__gm__ int *)reqPoolEntries, (__gm__ int *)cacheSlotsPool,
        (__gm__ int *)reqEpochs, (__gm__ int *)rowState, (__gm__ int *)evictSlots,
        (__gm__ int *)evictCounts, (__gm__ int *)usedSlotBitmap, (__gm__ int *)snapshot,
        (__gm__ int *)topkSrcIds, (__gm__ int *)topkDstSlots, (__gm__ int *)topkMissCounts,
        (__gm__ int *)missSrcIds, (__gm__ int *)missDstSlots, (__gm__ int *)missCounts, (__gm__ const int *)slotSrcPool};
    kernel.Run(&pipe, *(__gm__ int *)numValidRows, indexWeights, queryDequantScale,
        query, indexKeyDequantScale, indexKeyCache, indexBlockTable, scoreKeys, GetUserWorkspace(workspace));
}
#elif (__CCE_AICORE__ == 220) || defined(VLLM_HISPARSE_QLIH_ARCH22)
#include "arch22/qlih_metadata.h"
#include "qlih_arch22_kernel.h"
#include "qlih_arch22_hot_keys.h"

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_hit_v1(
    GM_ADDR indexWeights, GM_ADDR queryDequantScale, GM_ADDR query,
    GM_ADDR indexKeyDequantScale, GM_ADDR indexKeyCache, GM_ADDR indexBlockTable,
    GM_ADDR residentBlockTable, GM_ADDR hotBlockTable, GM_ADDR actualSeqLengthsQuery,
    GM_ADDR actualSeqLengthsKey, GM_ADDR numValidRows, GM_ADDR isFirstFill,
    GM_ADDR reqPoolEntries, GM_ADDR cacheSlotsPool, GM_ADDR reqEpochs, GM_ADDR rowState,
    GM_ADDR evictSlots, GM_ADDR evictCounts, GM_ADDR usedSlotBitmap, GM_ADDR slotSrcPool,
    GM_ADDR usedSlotBitmapOut, GM_ADDR scoreKeys, GM_ADDR snapshot, GM_ADDR topkSrcIds,
    GM_ADDR topkDstSlots, GM_ADDR topkMissCounts, GM_ADDR missSrcIds, GM_ADDR missDstSlots,
    GM_ADDR missCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(QlihTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    (void)usedSlotBitmapOut;
    auto user = GetUserWorkspace(workspace);
    int active = *reinterpret_cast<__gm__ int32_t *>(numValidRows);
    const auto ends = qlih22::Ints(actualSeqLengthsQuery);
    bool valid = active >= 0 && uint32_t(active) <= data.batchSize;
    bool hasPackedHits = false;
    int last = 0;
    for (int b = 0; valid && b < active; ++b) {
        const int end = ends.GetValue(b);
        valid = end >= last && uint32_t(end - last) <= data.scoreRoutes && uint32_t(end) <= data.totalQueryRows;
        if (valid && end - last >= qlih22::kRoutes) hasPackedHits = true;
        last = end;
    }
    if (!valid) active = 0;

    // Match Arch22WorkspaceBytes in the host tiling code.
    auto hitMaps = user + MtpC8Workspace::HitMapOffset(GetBlockNum(), data.indexHeads, data.scoreRoutes);
    auto routeCounts = user + MtpC8Workspace::RouteCountOffset(GetBlockNum(), data.indexHeads,
                                                              data.batchSize, data.scoreRoutes);
    auto lengths = routeCounts + MtpC8Workspace::RouteCountBytes(data.totalQueryRows);
    const uint64_t stride = MtpC8Workspace::MetadataStride(data.batchSize) * sizeof(int32_t);
    auto capacity = lengths + stride;
    auto flags = capacity + stride;
    auto starts = flags + stride;
    auto pages = starts + stride;
    if (active) {
        if ASCEND_IS_AIV {
            PrepareMetadata(residentBlockTable, hotBlockTable, actualSeqLengthsQuery, actualSeqLengthsKey,
                            isFirstFill, reqPoolEntries, lengths, capacity, flags, starts, pages,
                            &data, active, pipe);
            SyncAll();
            CrossCoreSetFlag<LIMtpC8Common::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(METADATA_READY);
        } else {
            CrossCoreWaitFlag(METADATA_READY);
        }
        LIMtpC8Preload<LIType<int8_t, int8_t, bfloat16_t, int32_t, true, LI_LAYOUT::TND, LI_LAYOUT::PA_BSND>> op;
        op.Init(query, indexKeyCache, indexWeights, queryDequantScale, indexKeyDequantScale,
                reqPoolEntries, cacheSlotsPool, actualSeqLengthsQuery, actualSeqLengthsKey,
                lengths, starts, pages, flags, indexBlockTable, capacity, topkSrcIds, topkDstSlots,
                scoreKeys, routeCounts, user, &data, active, last, &pipe);
        op.Process();
    }
    if ASCEND_IS_AIV {
        SyncAll();
        pipe.Reset();
        using qlih22::Ints;
        GlobalTensor<uint32_t> bitmap;
        bitmap.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(pages));
        qlih22::Planner planner;
        planner.io = qlih22::IO{ends, Ints(actualSeqLengthsKey), Ints(isFirstFill), Ints(reqPoolEntries),
            Ints(cacheSlotsPool), Ints(reqEpochs), Ints(rowState), Ints(evictSlots), Ints(evictCounts),
            Ints(usedSlotBitmap), Ints(snapshot), Ints(topkSrcIds), Ints(topkDstSlots), Ints(topkMissCounts),
            Ints(missSrcIds), Ints(missDstSlots), Ints(missCounts), Ints(lengths), Ints(capacity),
            Ints(flags), Ints(routeCounts), bitmap, Ints(hitMaps)};
        planner.t = data;
        // The metadata producer has finished. Determine uniformly across
        // the AIVs whether the batch can actually need either collective.
        bool packedOffload = false;
        bool hotScoring = false;
        const bool mayHotScore = data.hasReverse &&
            data.bitmapWords <= qlih22::kHotKeyLimit / 32U;
        if (hasPackedHits || mayHotScore) {
            for (int b = 0; b < active; ++b) {
                const int off = planner.io.offloaded.GetValue(b);
                if (off <= 0 || !planner.io.flags.GetValue(b)) continue;
                const int q = ends.GetValue(b) - (b ? ends.GetValue(b - 1) : 0);
                packedOffload |= q >= qlih22::kRoutes;
                if (mayHotScore && q <= qlih22::kRoutes && !planner.io.first.GetValue(b)) {
                    const int c = planner.io.capacity.GetValue(b);
                    hotScoring |= c > 0 && off >= c;
                }
                if ((!hasPackedHits || packedOffload) && (!mayHotScore || hotScoring)) break;
            }
        }
        planner.Run(pipe, active, valid, packedOffload);
        if (hotScoring) {
            pipe.Reset();
            qlih22::PublishHotKeys(pipe, data, planner.io, slotSrcPool, scoreKeys, active);
        }
    }
}
#endif
