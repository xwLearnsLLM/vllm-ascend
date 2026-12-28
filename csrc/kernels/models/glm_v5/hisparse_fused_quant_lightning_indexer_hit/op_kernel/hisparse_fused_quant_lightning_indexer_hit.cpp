// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "qlih_tiling.h"
#if (__CCE_AICORE__ == 220) || defined(VLLM_HISPARSE_QLIH_ARCH22)
#include "arch22/qlih_kernel.h"
namespace backend = demand22;
#else
#include "arch35/qlih_kernel.h"
namespace backend = demand35;
#endif

namespace {
using namespace AscendC;

// Copy bit patterns, including FP8 queries and BF16 weights. Pad the final
// DMA block explicitly; the rest of the destination row is already zero.
__aicore__ inline void ReadHeads(LocalTensor<uint16_t> dst, GM_ADDR src, uint32_t bytes)
{
    GlobalTensor<uint16_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(src));
    DataCopyExtParams extent{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<uint16_t> pad{true, 0, static_cast<uint8_t>((-bytes & 31U) / 2U), 0};
    DataCopyPad(dst, input, extent, pad);
}

__aicore__ inline void WriteHeads(GM_ADDR dst, LocalTensor<uint16_t> row, uint32_t bytes)
{
    GlobalTensor<uint16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(dst));
    DataCopy(output, row, bytes / 2U);
}

__aicore__ inline void PackHeads(TPipe& pipe, const LihTilingData& t, GM_ADDR query, GM_ADDR weights, GM_ADDR scales,
                                 GM_ADDR packedQuery, GM_ADDR packedWeights, GM_ADDR packedScales)
{
    const uint32_t h = t.inputHeads, width = t.indexHeads;
    const uint32_t rowBytes = width * (128U + 2U + t.scaleBytes);
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, rowBytes);
    auto row = buf.Get<uint16_t>();
    auto w = row[width * 64U];
    auto s = row[width * 65U];
    Duplicate(row.ReinterpretCast<int16_t>(), int16_t(0), rowBytes / 2U);
    for (uint64_t i = GetBlockIdx(); i < t.totalQueryRows; i += 2U * t.usedCoreNum) {
        PipeBarrier<PIPE_ALL>();
        ReadHeads(row, query + i * h * 128U, h * 128U);
        ReadHeads(w, weights + i * t.weightStride * 2U, h * 2U);
        ReadHeads(s, scales + i * h * t.scaleBytes, h * t.scaleBytes);
        PipeBarrier<PIPE_ALL>();
        WriteHeads(packedQuery + i * width * 128U, row, width * 128U);
        WriteHeads(packedWeights + i * width * 2U, w, width * 2U);
        WriteHeads(packedScales + i * width * t.scaleBytes, s, width * t.scaleBytes);
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_hit(
    GM_ADDR weights, GM_ADDR qScale, GM_ADDR query, GM_ADDR kScale, GM_ADDR key, GM_ADDR table, GM_ADDR ends,
    GM_ADDR lengths, GM_ADDR valid, GM_ADDR slots, GM_ADDR empty, GM_ADDR meta,
    // Storage owners for the seven aliased ACLNN outputs.
    GM_ADDR score_keysBuf, GM_ADDR topk_src_idsBuf, GM_ADDR topk_dst_slotsBuf, GM_ADDR topk_miss_countsBuf,
    GM_ADDR miss_src_idsBuf, GM_ADDR miss_dst_slotsBuf, GM_ADDR miss_countsBuf, GM_ADDR scores, GM_ADDR topSrc,
    GM_ADDR topDst, GM_ADDR topCounts, GM_ADDR copySrc, GM_ADDR copyDst, GM_ADDR copyCounts, GM_ADDR workspace,
    GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(LihTilingData);
    GET_TILING_DATA(raw, tiling);
    auto data = raw;
    TPipe pipe;
    GM_ADDR ws = GetUserWorkspace(workspace);
    if (data.packBytes) {
        const uint64_t heads = uint64_t(data.totalQueryRows) * data.indexHeads;
        GM_ADDR packedWeights = ws + heads * 128U;
        GM_ADDR packedScales = packedWeights + heads * 2U;
        if ASCEND_IS_AIV {
            PackHeads(pipe, data, query, weights, qScale, ws, packedWeights, packedScales);
        }
        SyncAll<false>();
        pipe.Reset();
        query = ws;
        weights = packedWeights;
        qScale = packedScales;
        data.weightStride = data.indexHeads;
        ws += data.packBytes;
    }
    backend::Run(pipe, data, weights, qScale, query, kScale, key, table, ends, lengths, valid, slots, empty, meta,
                 scores, topSrc, topDst, topCounts, copySrc, copyDst, copyCounts, ws);
}
