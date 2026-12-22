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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--select", choices=("base", "vec", "ordered", "presort"), default="base")
    parser.add_argument("--dma", action="store_true")
    parser.add_argument("--unpack", action="store_true")
    args = parser.parse_args()
    if args.kernel.resolve() == SOURCE.resolve():
        parser.error("Pass a staged op_kernel directory")
    path = args.kernel / "qli_v2_topk_vf.h"
    text = path.read_text()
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
