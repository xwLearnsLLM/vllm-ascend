# SPDX-License-Identifier: Apache-2.0
"""Materialize A5-only QLIH experiments in a private copy of op_kernel."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATTN = ROOT / "csrc/attention"
SOURCE = ATTN / "hisparse_fused_quant_lightning_indexer_hit/op_kernel"
ORDERED = ATTN / "quant_lightning_indexer_v2/op_kernel/arch35/vf/vf_topk_16_gather_quant_v2.h"


def splice(text, start, end, replacement):
    if text.count(start) != 1:
        raise ValueError(f"Missing or ambiguous kernel anchor {start!r}")
    i = text.index(start)
    return text[:i] + replacement + text[text.index(end, i + len(start)) :]


def vector_only(text):
    # The stores contain every GT, then every EQ. Only the first 2048 are consumed.
    # Keep the vector dependency but do not read the AR byte count on the scalar pipe.
    return splice(
        text,
        "    SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);\n    uint32_t selected",
        "    if (writeValues)",
        "    VectorPipeBarrier();\n",
    )


def ordered_indices(text):
    # Compile the exact PR 27000 functions (including the CANN notice) from this checkout.
    # QLIH keeps a 32-bit payload, so the OrderedResolve tag would corrupt a slot bit.
    upstream = ORDERED.read_text()
    start = upstream.index("template <bool ORDERED>\n__simd_vf__ void FindKthVFImpl")
    end = upstream.index("// At most 32768 candidates", start)
    helpers = (
        upstream[: upstream.index("/*!")]
        + "namespace Reg = AscendC::MicroAPI;\nusing AscendC::CMPMODE;\n"
        + upstream[start:end]
    )
    text = splice(
        text, "__simd_vf__ inline void FindKth2048(", "__simd_vf__ inline void GatherSelectedScores2048(", helpers
    )
    return splice(
        text,
        "    FindKth2048(rank",
        "    if (writeValues)",
        """    FindKthVFImpl<true>(rank, hist, highBuf, lowBuf);
    SelectOrderedIndicesVFImpl<false>(tmp, input, rank, highBuf + VECTOR_U32_LANES, inputLoops);
    VectorPipeBarrier();
""",
    )


def ordered_publish(kernel):
    # Shards and their LD concatenation are in source order. Classify's ballot
    # prefix preserves it, including across carry iterations. No second sort.
    rows = kernel / "qlih_rows.h"
    text = splice(
        rows.read_text(),
        "            // Negative keys",
        "        } else {",
        """            L2Store(src + rank, id);
            L2Store(dst + rank, -1);
""",
    )
    text = splice(text, "    // Pad only the next sort bucket", "    asc_threadfence();", "")
    rows.write_text(
        splice(text, "__simt_vf__ __launch_bounds__(LANES) inline void EmitMisses", "} // namespace qlih", "")
    )
    sink = kernel / "qlih_classify.h"
    text = splice(
        sink.read_text(),
        "        SyncLocalPipe<AscendC::HardEvent::V_S>",
        "\n    }\n};",
        "        VectorPipeBarrier();",
    )
    sink.write_text(
        text.replace('#include "qlih_sort.h"\n', "")
        .replace("        auto out = src + row * TOPK;\n", "")
        .replace("        auto target = dst + row * TOPK;\n", "")
    )


def strided_merge(kernel):
    # partial[part, query, 2048]. MTE2 source strides are gaps in bytes.
    path = kernel / "qli_v2_ld.h"
    path.write_text(
        splice(
            path.read_text(),
            "            for (uint32_t part = 0U;",
            "            SyncLocalPipe<AscendC::HardEvent::MTE2_V>",
            """            const uint64_t source =
                (static_cast<uint64_t>(partialBase + partStart) * queryTile + row) * TOPK;
            const uint32_t gap = (queryTile - 1U) * TOPK;
            const uint16_t repeats = static_cast<uint16_t>(count);
            AscendC::DataCopyExtParams scoreCopy{repeats, TOPK * sizeof(uint16_t),
                static_cast<uint32_t>(gap * sizeof(uint16_t)), 0U, 0U};
            AscendC::DataCopyExtParams payloadCopy{repeats, TOPK * sizeof(uint32_t),
                static_cast<uint32_t>(gap * sizeof(uint32_t)), 0U, 0U};
            AscendC::DataCopyPadExtParams<uint16_t> scorePad{false, 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<uint32_t> payloadPad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(scores_[carry], partialScores[source], scoreCopy, scorePad);
            AscendC::DataCopyPad(payload_[carry], partialPayload[source], payloadCopy, payloadPad);
""",
        )
    )


def direct_gather(text):
    return splice(
        text,
        "__simd_vf__ inline void GatherSelectedPayload2048(",
        "__aicore__ inline void SelectTopK2048(",
        """__simd_vf__ inline void GatherSelectedPayload2048(
    __ubuf__ uint32_t *output, __ubuf__ uint32_t *payload, __ubuf__ uint16_t *indices)
{
    auto all = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    for (uint16_t loop = 0; loop < TOPK / VECTOR_U32_LANES; ++loop) {
        AscendC::MicroAPI::RegTensor<uint16_t> selected;
        AscendC::MicroAPI::LoadAlign<uint16_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            selected, indices + loop * VECTOR_U32_LANES);
        AscendC::MicroAPI::RegTensor<uint32_t> values;
        AscendC::MicroAPI::Gather(values, payload,
            reinterpret_cast<AscendC::MicroAPI::RegTensor<uint32_t> &>(selected), all);
        AscendC::MicroAPI::StoreAlign<uint32_t>(output + loop * VECTOR_U32_LANES, values, all);
    }
}

""",
    )


def fused_weights(kernel, overlap):
    # As in Ordered QLI, copy the complete strided tile, widen BF16 and
    # pre-scale in a single VF. QLIH consumes pre-scaled W even with one row.
    path = kernel / "qli_v2_score_vector.h"
    text = path.read_text()
    start = "        for (uint32_t row = 0; row < ownedRows_; ++row) {"
    begin = text.index(start, text.index("inline void LoadWeights()"))
    end = text.index("    __aicore__ inline void LoadKeyScale(", begin)
    if overlap:
        text = text.replace(
            "            // Preload only a scale block",
            """            if (s2 == beginS2) PrepareWeights();
            // Preload only a scale block""",
        )
        begin = text.index(start, text.index("inline void LoadWeights()"))
        end = text.index("    __aicore__ inline void LoadKeyScale(", begin)
    fence = (
        ""
        if overlap
        else """        SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        PrepareWeights();
"""
    )
    text = (
        text[:begin]
        + """        const uint64_t row = queryBegin_ + group_ * queryTile_ + firstRow_;
        const uint16_t n = static_cast<uint16_t>(ownedRows_);
        const uint32_t wb = heads_ * sizeof(bfloat16_t);
        const uint32_t sb = heads_ * sizeof(float);
        const uint32_t wgap = (weightStride_ - heads_) * sizeof(bfloat16_t);
        AscendC::DataCopyExtParams w{n, wb, wgap, (512U - wb) / 32U, 0U};
        AscendC::DataCopyPadExtParams<bfloat16_t> wpad{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(weightSource_, weightsGm_[row * weightStride_], w, wpad);
        AscendC::DataCopyExtParams s{n, sb, 0U, (512U - sb) / 32U, 0U};
        AscendC::DataCopyPadExtParams<float> spad{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(queryScale_, queryScaleGm_[row * heads_], s, spad);
"""
        + fence
        + """    }

    __aicore__ inline void PrepareWeights()
    {
        PrepareScaled((__ubuf__ float *)weight_.GetPhyAddr(),
                      (__ubuf__ bfloat16_t *)weightSource_.GetPhyAddr(),
                      (__ubuf__ float *)queryScale_.GetPhyAddr(), static_cast<uint16_t>(ownedRows_));
        VectorPipeBarrier();
    }

"""
        + text[end:]
    )
    path.write_text(text)
    path = kernel / "qli_v2_score_vf.h"
    func = """__simd_vf__ inline void PrepareScaled(
    __ubuf__ float *out, __ubuf__ bfloat16_t *raw, __ubuf__ float *scales, uint16_t rows)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait widen = {RegLayout::ZERO, SatMode::UNKNOWN,
        MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    auto all16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto all32 = CreateMask<float, MaskPattern::ALL>();
    // The A5 contract allows 32 or 64 heads per row.
    for (uint16_t i = 0; i < rows; ++i) {
        RegTensor<bfloat16_t> halves;
        RegTensor<float> weights, scale;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(halves, raw + i * VECTOR_BYTES);
        LoadAlign<float>(scale, scales + i * VECTOR_U16_LANES);
        Cast<float, bfloat16_t, widen>(weights, halves, all16);
        Mul(weights, weights, scale, all32);
        StoreAlign<float>(out + i * VECTOR_U16_LANES, weights, all32);
    }
}

"""
    path.write_text(path.read_text().replace("// Each AIV owns", func + "// Each AIV owns"))


def fixpipe_relu(kernel):
    # The QLI BF16 Fixpipe branch issues separate UB writes because ReLU
    # and dual destination are incompatible. Keep FP32 outputs for QLIH.
    path = kernel / "qli_v2_score_cube.h"
    text = path.read_text().replace("params.mSize = paddedRows_;", "params.mSize = paddedRows_ / 2U;")
    text = text.replace(
        "params.dualDstCtl = 1U;",
        """params.dualDstCtl = 0U;
        params.subBlockId = 0U;
        params.reluEn = true;""",
    )
    anchor = "            l0c_[l0Slot * mBase_ * BLOCK_SIZE], params);"
    text = text.replace(
        anchor,
        anchor
        + """
        params.subBlockId = 1U;
        AscendC::Fixpipe<float, float, ROW_MAJOR_UB>(
            result[resultSlot * VECTOR_U32_LANES],
            l0c_[l0Slot * mBase_ * BLOCK_SIZE + (paddedRows_ / 2U) * 16U], params);""",
    )
    path.write_text(text)
    path = kernel / "qli_v2_score_vf.h"
    lines = path.read_text().splitlines(keepends=True)
    assert sum("Relu(" in line for line in lines) == 6
    path.write_text("".join(line for line in lines if "Relu(" not in line))


def early_scales(kernel):
    # Ordered FP8 loads both key scale vectors before the head loop.
    path = kernel / "qli_v2_score_vf.h"
    text = path.read_text()
    prefix = "    AscendC::MicroAPI::RegTensor<float> leftScale, rightScale;"
    begin = text.index(prefix)
    end = text.index("    QliV2Bf16SortConstants constants;", begin)
    before = text.index("    for (uint16_t head = 0;")
    path.write_text(text[:before] + text[begin:end] + text[before:begin] + text[end:])


def align_scale_windows(text):
    # A group starts relative to the first page of this shard, as in the
    # QLIv2 FP8 service. The absolute block-table page is still used for GM.
    overlap = "if (s2 == beginS2) PrepareWeights();" in text
    text = splice(
        text,
        "        if (s2 == beginS2) {",
        "        const uint32_t group = (relative",
        """        const uint32_t relative = s2 - beginS2;
        const uint32_t scaleSlot = (relative / CUBE_TILE_ROWS) & 1U;
        if (relative % CUBE_TILE_ROWS == 0U) {
            const uint32_t shardEnd = endS2 * BLOCK_SIZE;
            const uint32_t limit = scanLength < shardEnd ? scanLength : shardEnd;
            if (relative == 0U) {
                LoadWeights();
                LoadKeyScale(s2, limit, 0U);
                if (topk_.sink.packed) topk_.PrefetchPool(beginS2, endS2);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);
"""
        + ("            if (relative == 0U) PrepareWeights();\n" if overlap else "")
        + """            const uint32_t next = s2 + CUBE_TILE_ROWS;
            if (next < endS2) LoadKeyScale(next, limit, scaleSlot ^ 1U);
        }
        const uint32_t scaleOffset = scaleSlot * TOPK + relative % CUBE_TILE_ROWS * BLOCK_SIZE;
""",
    )
    text = splice(
        text,
        "    __aicore__ inline void LoadKeyScale(",
        "        uint32_t length = scanLength",
        """    __aicore__ inline void LoadKeyScale(uint32_t scaleGroup, uint32_t scanLength, uint32_t slot)
    {
""",
    )
    return text


def shard_scales(kernel, mode):
    path = kernel / "qli_v2_score_vector.h"
    text = path.read_text()
    if mode != "pages":
        text = align_scale_windows(text)
    if mode in ("bulk", "pages"):
        text = splice(
            text,
            "        const uint32_t pages = (length + BLOCK_SIZE",
            "        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(scaleReady_);",
            """        const uint32_t full = length / BLOCK_SIZE;
        const uint32_t base = batch_ * blockTableWidth_ + scaleGroup;
        AscendC::DataCopyExtParams copy{1U, BLOCK_SIZE * sizeof(float), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        for (uint32_t page = 0; page < full; ++page) {
            const int32_t physical = blockTableGm_.GetValue(base + page);
            AscendC::DataCopyPad(destination[page * BLOCK_SIZE],
                keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, pad);
        }
        if (tail) {
            const int32_t physical = blockTableGm_.GetValue(base + full);
            copy.blockLen = tail * sizeof(float);
            AscendC::DataCopyPadExtParams<float> endPad{
                true, 0U, static_cast<uint8_t>((8U - tail % 8U) % 8U), 0.0F};
            AscendC::DataCopyPad(destination[full * BLOCK_SIZE],
                keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, endPad);
        }
""",
        )
    path.write_text(text)


def scale_issue(kernel, mode):
    """Schedule independent block-table lookups only within complete pages."""
    path = kernel / "qli_v2_score_vector.h"
    text = path.read_text()
    begin = "        for (uint32_t page = 0; page < full; ++page) {"
    if text.count(begin) != 1:
        raise ValueError("Needs the fixed-size page loop")
    body = text[text.index(begin) : text.index("        if (tail) {", text.index(begin))]
    if mode == "unroll":
        code = "#pragma unroll 4\n" + body
    elif mode == "tile":
        code = (
            """        if (full == CUBE_TILE_ROWS) {
#pragma unroll 4
            for (uint32_t page = 0; page < CUBE_TILE_ROWS; ++page) {
                const int32_t physical = blockTableGm_.GetValue(base + page);
                AscendC::DataCopyPad(destination[page * BLOCK_SIZE],
                    keyScaleGm_[static_cast<uint64_t>(physical) * scaleStride_], copy, pad);
            }
        } else {
"""
            + "".join("    " + line for line in body.splitlines(keepends=True))
            + "        }\n"
        )
    else:
        count = 2 if mode == "pair" else 4
        code = f"""        uint32_t page = 0;
        for (; page + {count}U <= full; page += {count}U) {{
"""
        for i in range(count):
            code += f"            const int32_t p{i} = blockTableGm_.GetValue(base + page + {i}U);\n"
        for i in range(count):
            code += f"""            AscendC::DataCopyPad(destination[(page + {i}U) * BLOCK_SIZE],
                keyScaleGm_[static_cast<uint64_t>(p{i}) * scaleStride_], copy, pad);
"""
        code += "        }\n" + body.replace("uint32_t page = 0;", ";")
    path.write_text(text.replace(body, code))


def local_packed(kernel):
    # Keep the GM write for FE. Reuse both live score rows as the ordered
    # selector's input when the slot map fits above two rows and scratch.
    path = kernel / "qli_v2_ub.h"
    text = path.read_text()
    layout = """// Packed H32/Q4 shards only. The 64 KiB QK ring remains live throughout.
// Histogram storage reuses the key scales once the last score has drained.
struct PackedLocal {
    static constexpr uint32_t TOKENS = 13U * 1024U;
    static constexpr uint32_t MAP = UB_BYTES - TOKENS * sizeof(uint32_t);
    static constexpr uint32_t TMP = MAP - TOKENS * sizeof(uint16_t);
    static constexpr uint32_t HIST = SINGLE_PASS_UB_START;
    static constexpr uint32_t HIGH = HIST + LD_HISTOGRAM_BYTES;
    static constexpr uint32_t LOW = HIGH + LD_HISTOGRAM_BYTES;
    static constexpr uint32_t KTH = LOW + LD_HISTOGRAM_BYTES;
    static constexpr uint32_t VALUES = KTH + LD_KTH_BYTES;
    static constexpr uint32_t END = VALUES + TOPK * sizeof(uint16_t);
    static constexpr uint32_t ROWS = 83U * 1024U;
};
static_assert(PackedLocal::TOKENS % VECTOR_BYTES == 0);
static_assert(PackedLocal::END <= PackedLocal::ROWS);
static_assert(PackedLocal::ROWS + 2 * PackedLocal::TOKENS * sizeof(uint16_t) <= PackedLocal::TMP);

"""
    path.write_text(text.replace("static_assert(LD_STAGE_BYTES", layout + "static_assert(LD_STAGE_BYTES"))
    path = kernel / "qli_v2_topk.h"
    text = path.read_text()
    text = text.replace(
        "PrefetchPool(uint32_t begin, uint32_t end)", "PrefetchPool(uint32_t begin, uint32_t end, bool keep)"
    )
    text = text.replace("auto map = arena_[SLOT_MAP]", "auto map = arena_[keep ? PackedLocal::MAP : SLOT_MAP]")
    local = """    __aicore__ inline void ProcessPackedLocalRow(
        const AscendC::LocalTensor<uint16_t> &scores, uint32_t tokenStart, uint32_t length,
        AscendC::GlobalTensor<uint32_t> &partialPayload,
        AscendC::GlobalTensor<uint16_t> &partialScores, uint64_t partialOffset)
    {
        using Layout = PackedLocal;
        auto tmp = arena_[Layout::TMP].template ReinterpretCast<uint16_t>();
        auto histogram = arena_[Layout::HIST].template ReinterpretCast<uint32_t>();
        auto high = arena_[Layout::HIGH].template ReinterpretCast<uint32_t>();
        auto low = arena_[Layout::LOW].template ReinterpretCast<uint32_t>();
        auto rank = arena_[Layout::KTH].template ReinterpretCast<uint32_t>();
        auto values = arena_[Layout::VALUES].template ReinterpretCast<uint16_t>();
        const uint32_t aligned = Align256(length);
        if (length != aligned) {
            ClearScoreTail((__ubuf__ uint16_t *)scores[aligned - VECTOR_BYTES].GetPhyAddr(),
                length % VECTOR_BYTES);
            VectorPipeBarrier();
        }
        SelectTopK2048(tmp, values, scores, histogram, high, low, rank, aligned);
        VectorPipeBarrier();
        // Recycle this row only after gathering its winning scores.
        auto ids = scores.template ReinterpretCast<int32_t>();
        ResolveFirstSlots2048((__ubuf__ uint32_t *)ids.GetPhyAddr(),
            (__ubuf__ uint16_t *)tmp.GetPhyAddr(), tokenStart,
            (__ubuf__ uint32_t *)arena_[Layout::MAP].GetPhyAddr());
        VectorPipeBarrier();
        Publish(ids, values, true, partialPayload, partialScores, partialOffset, 0U);
    }

"""
    anchor = "    __aicore__ inline void ProcessLocalRow("
    path.write_text(text.replace(anchor, local + anchor))
    path = kernel / "qli_v2_score_vector.h"
    text = path.read_text()
    text = text.replace(
        "        localPitch_ = (layout",
        """        packedRoom_ = layout.output == PackedLocal::ROWS;
        localPitch_ = (layout""",
    )
    text = splice(
        text,
        "        // The local second row",
        "        const uint32_t firstCount",
        """        const bool keep = topk_.sink.packed && packedRoom_ && splitPages > 0 &&
                          splitPages <= PackedLocal::TOKENS / BLOCK_SIZE;
        local_ = keep || (!topk_.sink.packed && splitPages != 0 &&
                          splitPages <= TOPK_MERGE_SCORE_ELEMENTS / BLOCK_SIZE);
        ubPitch_ = keep ? PackedLocal::TOKENS : (local_ ? localPitch_ : SCORE_STORE_ROW_ELEMENTS);
""",
    )
    text = text.replace("topk_.PrefetchPool(beginS2, endS2);", "topk_.PrefetchPool(beginS2, endS2, local_);")
    text = text.replace(
        "        const uint32_t tokenStart = beginS2 * BLOCK_SIZE;",
        """        if (local_ && topk_.sink.packed) {
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        }
        const uint32_t tokenStart = beginS2 * BLOCK_SIZE;""",
    )
    text = text.replace(
        "            if (local_ && length >= TOPK) {",
        """            if (local_ && topk_.sink.packed && length >= TOPK) {
                topk_.ProcessPackedLocalRow(output_[row * ubPitch_], tokenStart, length,
                    partialPayload, partialScores, partial);
                continue;
            }
            if (local_ && length >= TOPK) {""",
    )
    text = text.replace("    bool local_ = false;", "    bool local_ = false;\n    bool packedRoom_ = false;")
    assert text.count("packedRoom_") == 3 and text.count("local_ && topk_.sink.packed") == 2
    path.write_text(text)


def diagnostic(kernel):
    # Test binary only. High bits of the device row count select the cut,
    # so all AIC/AIV lanes take the same path without a second GM input.
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    text = path.read_text()
    text = text.replace("    Inputs x;", "    int phase = 0;\n    Inputs x;")
    text = text.replace(
        "        bool validBatch =",
        """        phase = static_cast<uint32_t>(valid) >> 16;
        valid &= 0xffff;
        bool validBatch =""",
    )
    text = text.replace(
        "prefetch = t.hasReverse", "prefetch = (phase == 0 || phase == 4 || phase == 5 || phase == 7) && t.hasReverse"
    )
    text = text.replace(
        "            AivPhaseBarrier();\n            if (jobs",
        """            AivPhaseBarrier();
            if (phase == 11) return;
            if (jobs""",
    )
    text = text.replace(
        "                if (groups == 1 &&",
        "                if (phase != 1 && phase != 2 && phase != 3 && phase != 12 && groups == 1 &&",
    )
    text = text.replace(
        "        // One AIV per active request",
        """        if ((phase >= 1 && phase <= 4) || phase == 10 || phase == 12) return;
        // One AIV per active request""",
    )
    text = text.replace(
        "        // Capture can pad",
        """        if (phase == 5) {
            GlobalWritePipeBarrier();
            return;
        }
        // Capture can pad""",
    )
    text = text.replace(
        "        sink.packed = CanPackSlots(r, parts);",
        """        sink.phase = phase;
        sink.packed = phase != 1 && phase != 7 && phase != 11 && CanPackSlots(r, parts);""",
    )
    text = text.replace("            vec.SelectRows(", "            if (phase != 11) vec.SelectRows(")
    text = text.replace(
        "        cfg.SetValue(11, early ? 1 : 0);",
        """        cfg.SetValue(11, early ? 1 : 0);
        cfg.SetValue(12, phase);""",
    )
    assert text.count("phase == 11") == 1 and text.count("sink.phase") == 1
    path.write_text(text)
    path = kernel / "qlih_classify.h"
    text = path.read_text().replace("    bool packed;", "    bool packed;\n    int phase;")
    text = text.replace(
        "        auto out = src + row * TOPK;",
        """        auto out = src + row * TOPK;
        if (phase == 1 || phase == 2) {
            AscendC::GlobalTensor<int32_t> output;
            output.SetGlobalBuffer(out);
            SyncLocalPipe<AscendC::HardEvent::V_MTE3>(AscendC::HardEvent::V_MTE3);
            AscendC::DataCopy(output, ids, TOPK);
            SyncLocalPipe<AscendC::HardEvent::MTE3_V>(AscendC::HardEvent::MTE3_V);
            return;
        }""",
    )
    text = text.replace(
        "        SyncLocalPipe<AscendC::HardEvent::V_S>",
        """        if (phase == 12) {
            VectorPipeBarrier();
            return;
        }
        SyncLocalPipe<AscendC::HardEvent::V_S>""",
    )
    path.write_text(text)
    path = kernel / "qlih_plan.h"
    text = path.read_text().replace(
        "        const int wordsNeeded =", "        if (cfg[12] == 8) return;\n        const int wordsNeeded ="
    )
    text = text.replace(
        "        if (work[ERROR_FLAG] || n > c)",
        "        if (cfg[12] == 9) return;\n        if (work[ERROR_FLAG] || n > c)",
    )
    assert text.count("cfg[12]") == 2
    path.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--select", choices=("base", "vec", "ordered", "presort"), default="base")
    parser.add_argument("--dma", action="store_true")
    parser.add_argument("--unpack", action="store_true")
    parser.add_argument("--weights", choices=("base", "fused", "overlap"), default="base")
    parser.add_argument("--fix-relu", action="store_true")
    parser.add_argument("--early-scales", action="store_true")
    parser.add_argument("--scales", choices=("base", "shard", "pages", "bulk"), default="base")
    parser.add_argument("--local-packed", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--issue", choices=("tile", "pair", "quad", "unroll"))
    args = parser.parse_args()
    if args.kernel.resolve() == SOURCE.resolve():
        parser.error("Pass a staged op_kernel directory")
    path = args.kernel / "qli_v2_topk_vf.h"
    text = path.read_text()
    if args.weights != "base":
        fused_weights(args.kernel, args.weights == "overlap")
    if args.fix_relu:
        fixpipe_relu(args.kernel)
    if args.early_scales:
        early_scales(args.kernel)
    if args.scales != "base":
        shard_scales(args.kernel, args.scales)
    if args.issue:
        scale_issue(args.kernel, args.issue)
    if args.local_packed:
        local_packed(args.kernel)
    if args.diagnostic:
        if args.select != "base":
            parser.error("The diagnostic needs the original classifier")
        diagnostic(args.kernel)
    if args.select == "vec":
        text = vector_only(text)
    if args.select in ("ordered", "presort"):
        text = ordered_indices(text)
    if args.select == "ordered":
        ordered_publish(args.kernel)
    if args.dma:
        strided_merge(args.kernel)
    if args.unpack:
        text = direct_gather(text)
    path.write_text(text)


if __name__ == "__main__":
    main()
