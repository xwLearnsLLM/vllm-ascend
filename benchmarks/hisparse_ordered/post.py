# SPDX-License-Identifier: Apache-2.0
"""A5 scheduling and post-TopK load experiments for a private variant tree."""


def late(kernel):
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    text = path.read_text()
    old = "                if (!prepared) Configure(req, false);"
    assert text.count(old) == 1
    path.write_text(
        text.replace(
            old,
            """                if (!prepared) {
                    // With no spare merge lane, still share the candidate and
                    // union scans when both fit in dedicated scratch.
                    const bool stage = !req.first && req.q == MAX_ROUTES &&
                        req.a <= 32 * UNION_WORDS && t.bitmapWords <= 2 * CAP / WARP;
                    Configure(req, stage);
                }""",
        )
    )


def warp(kernel):
    path = kernel / "qlih_plan.h"
    text = path.read_text()
    i = text.index("    if (a % kv && L2Load")
    j = text.index("    offloaded *= kv;", i)
    end = text.index("\n}", j)
    tail = text[j:end]
    assert tail.count("if (!tid)") == 2
    tail = tail.replace("if (!tid) {", "{")
    path.write_text(
        text[:i]
        + """    // Both callers join all lanes after SetupPlan. Only one warp
    // reduces the 16 partial counts and one lane publishes the result.
    static_assert(WARPS == 16);
    if (tid >= WARP) return;
    offloaded = lane < WARPS ? sums[lane] : 0;
    const int part = lane < WARPS ? sums[WARPS + lane] : 0;
    invalid = asc_ballot(int(part < 0)) != 0;
    int c = part < 0 ? 0 : part;
    for (int d = 1; d < WARPS; d <<= 1) {
        int x = asc_shfl_up(offloaded, d, WARP);
        int y = asc_shfl_up(c, d, WARP);
        if (lane >= d) {
            offloaded += x;
            c += y;
        }
    }
    if (lane != WARPS - 1) return;
    if (a % kv && L2Load(resident + a / kv) == nullBlock) return;
"""
        + tail
        + text[end:]
    )


def fuse(kernel):
    path = kernel / "qlih_plan.h"
    text = path.read_text()
    # Dedicated preparation only. The low 16K scratch slots are free
    # until PreparePlan clears the four per-route union bitmaps.
    i = text.index("    int pages = 0, offloaded = 0;")
    text = (
        text[:i]
        + """    auto firstBySlot = reinterpret_cast<__ubuf__ uint32_t *>(work);
    if (cfg[11]) {
        for (int j = tid; j < words * WARP; j += LANES) firstBySlot[j] = 1024;
    }
"""
        + text[i:]
    )
    at = text.index("    asc_syncthreads();", i) + len("    asc_syncthreads();")
    text = (
        text[:at]
        + """
    // Reuse the block-count reduction barrier for duplicate removal.
    // The caller synchronizes before testing the first occurrence.
    if (cfg[11] && meta[4] > 0 && meta[4] <= 1024) {
        for (int j = tid; j < meta[4]; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot >= 0 && slot < words * WARP) asc_atomic_min(firstBySlot + slot, uint32_t(j));
        }
    }"""
        + text[at:]
    )
    i = text.index("        for (int j = i; j < c; j += LANES) first[j] = 1024;")
    j = text.index("        for (int j = i; j < n; j += LANES)", i)
    j = text.index("        for (int j = i; j < n; j += LANES)", j + 1)
    path.write_text(text[:i] + text[j:])


def slots(kernel, mode):
    path = kernel / "qlih_rows.h"
    text = path.read_text()
    anchor = "    auto seen = reinterpret_cast<__ubuf__ uint8_t *>(keys);"
    assert text.count(anchor) == 1
    if mode != "unroll":
        load = "L2Load(pool + (id < 0 ? 0 : id))" if mode == "issue" else "pool[id < 0 ? 0 : id]"
        text = text.replace(
            anchor,
            anchor
            + """
    // Read four independent logical IDs before clearing hit flags.
    // Discard the speculative slot on a resident or padding token.
    int lookup[4];
    if constexpr (!Packed) {
        if (!first) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int id = ids[tid + j * LANES];
                lookup[j] = """
            + load
            + """;
            }
        }
    }""",
        )
        text = text.replace("slot = first ? EMPTY : L2Load(pool + id);", "slot = first ? EMPTY : lookup[j];")
    text = text.replace(
        "    for (int i = tid; i < TOPK; i += LANES) {",
        """    static_assert(TOPK == LANES * 4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * LANES;""",
        1,
    )
    path.write_text(text)


def two_piece(kernel):
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    text = path.read_text().replace(
        "if (!balanced) return pages <= limit * parts;",
        """if (!balanced) {
            // A two-way split with one query group gives each core one
            // job. No next QK tile can overwrite the start of vector UB.
            return pages <= limit * parts ||
                (groups == 1 && parts == 2 && r.a <= 65536U);
        }""",
    )
    path.write_text(text)
    path = kernel / "qli_v2_topk.h"
    text = path.read_text().replace(
        "        auto map = arena_[SLOT_MAP]",
        """        constexpr uint32_t tailPages = PACKED_TILE_TOKENS / BLOCK_SIZE;
        if (end - begin > tailPages) begin = end - tailPages;
        auto map = arena_[SLOT_MAP]""",
    )
    text = text.replace(
        "        if (sink.packed) {",
        """        if (sink.packed && shardTokens > PACKED_TILE_TOKENS) {
            ProcessSinglePass<true, true>(scores, scoreRowOffset, tokenStart, length,
                split, partialPayload, partialScores, partialOffset, outputOffset, shardTokens);
        } else if (sink.packed) {""",
    )
    i = text.index("    template<bool Packed>")
    j = text.index("    __aicore__ inline void ProcessDoubleBuffer", i)
    block = text[i:j].replace("template<bool Packed>", "template<bool Packed, bool Wide = false>")
    block = block.replace("uint64_t outputOffset)", "uint64_t outputOffset, uint32_t shardTokens = 0)")
    block = block.replace(
        "using Layout = SinglePassLayout<Packed>;",
        """using Layout = SinglePassLayout<Packed && !Wide>;
        constexpr uint64_t shift = Wide ? SINGLE_PASS_UB_START : 0U;
        // Selected scores reuse the dead tail of the temporary index
        // array. Only the first 2048 indices are read by the score gather.
        static_assert(SinglePassLayout<false>::TMP - SINGLE_PASS_UB_START +
            2U * TOPK <= 72U * 1024U);
        static_assert(76U * 1024U + SINGLE_PASS_TOKENS * 4U <= UB_BYTES);""",
    )
    block = block.replace("arena_[Layout::VALUES]", "arena_[Wide ? 72U * 1024U : Layout::VALUES]")
    block = block.replace("].template ReinterpretCast", " - shift].template ReinterpretCast")
    block = block.replace("Layout::VALUES - shift", "Layout::VALUES")
    block = block.replace(
        "            ResolveFirstSlots2048(",
        """            uint32_t offset = SLOT_MAP;
            if constexpr (Wide) {
                // Load the head over retired histogram and index scratch.
                const uint32_t count = shardTokens - PACKED_TILE_TOKENS;
                offset -= count * sizeof(int32_t);
                AscendC::GlobalTensor<int32_t> pool;
                pool.SetGlobalBuffer(const_cast<__gm__ int *>(sink.pool));
                SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
                AscendC::DataCopy(arena_[offset].template ReinterpretCast<int32_t>(), pool[tokenStart], count);
                SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            }
            ResolveFirstSlots2048(""",
    )
    block = block.replace("arena_[SLOT_MAP]", "arena_[offset]")
    assert "ProcessSinglePass<true, true>" in text and "uint32_t shardTokens = 0" in block
    path.write_text(text[:i] + block + text[j:])


def stream(kernel):
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    text = path.read_text().replace(
        "        sink.packed = CanPackSlots(r, parts);",
        """        sink.packed = CanPackSlots(r, parts);
        sink.stream = !sink.packed && !r.first && r.q == MAX_ROUTES && t.indexHeads == 32 &&
            t.bitmapWords <= PACKED_SLOTS / WARP && r.a > 33024 && r.a <= SOURCE_MASK + 1U &&
            sink.pages * t.kvBlockSize <= t.sourceCapacity;""",
    )
    path.write_text(text)
    path = kernel / "qlih_classify.h"
    text = path.read_text().replace("    bool packed;", "    bool packed, stream;")
    text = text.replace(
        "struct HitSink {",
        """__simd_vf__ inline void TagTile(__ubuf__ uint32_t *ids, __ubuf__ uint32_t *pool,
                                    uint32_t base, uint32_t count)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> origin, miss, invalid, zero;
    Duplicate(origin, base);
    Duplicate(miss, SLOT_MISS);
    Duplicate(invalid, SLOT_INVALID);
    Duplicate(zero, 0U);
    for (uint16_t i = 0; i < TOPK / VECTOR_U32_LANES; ++i) {
        RegTensor<uint32_t> id, index, slot, tag;
        MaskReg valid, found, missing;
        LoadAlign<uint32_t>(id, ids + i * VECTOR_U32_LANES);
        Sub(index, id, origin, all);
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, index, count, all);
        Select(index, index, zero, valid);
        Gather(slot, pool, index, valid);
        Compares<uint32_t, AscendC::CMPMODE::LT>(found, slot, PACKED_SLOTS, valid);
        Compares<uint32_t, AscendC::CMPMODE::EQ>(missing, slot, static_cast<uint32_t>(EMPTY), valid);
        Select(tag, miss, invalid, missing);
        Select(tag, slot, tag, found);
        ShiftLefts(tag, tag, static_cast<int16_t>(SLOT_SHIFT), all);
        Add(id, id, tag, all);
        StoreAlign<uint32_t>(ids + i * VECTOR_U32_LANES, id, valid);
    }
}

struct HitSink {""",
    )
    text = text.replace(
        "        auto out = src + row * TOPK;",
        """        auto out = src + row * TOPK;
        auto tagged = arena[UB_BYTES - TOPK * sizeof(int32_t)].ReinterpretCast<int32_t>();
        if (stream) {
            // The final TopK ends below 208 KiB. Keep the 72 KiB QK
            // prefix unchanged across the contiguous map transfers.
            AscendC::DataCopy(tagged, ids, TOPK);
            AscendC::GlobalTensor<int32_t> map;
            map.SetGlobalBuffer(const_cast<__gm__ int *>(pool));
            auto tile = arena[72U * 1024U].ReinterpretCast<int32_t>();
            const uint32_t total = pages * kvBlock;
            for (uint32_t firstId = 0; firstId < total; firstId += 32768U) {
                const uint32_t n = total - firstId < 32768U ? total - firstId : 32768U;
                SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
                AscendC::DataCopy(tile, map[firstId], n);
                SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
                TagTile((__ubuf__ uint32_t *)tagged.GetPhyAddr(), (__ubuf__ uint32_t *)tile.GetPhyAddr(), firstId, n);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }""",
    )
    text = text.replace(
        "        if (packed) LaunchClassify",
        """        if (stream) LaunchClassify<true>(work, tagged, row);
        else if (packed) LaunchClassify""",
    )
    path.write_text(text)


def direct(kernel):
    path = kernel / "qlih_rows.h"
    text = path.read_text()
    text = text.replace(
        "    for (int i = tid; i < words * 8; i += LANES)",
        """    const int clearWords = Packed ? words * 8 : words;
    for (int i = tid; i < clearWords; i += LANES)""",
    )
    text = text.replace(
        "            if (slot >= 0 && slot < words * 32) seen[slot] = 1;",
        """            if (slot >= 0 && slot < words * 32) {
                if constexpr (Packed) seen[slot] = 1;
                else asc_atomic_or(work + KEY_START + (slot >> 5), static_cast<int>(1U << (slot & 31)));
            }""",
    )
    text = text.replace(
        "        for (int j = 0; j < 8; ++j) {",
        """        if constexpr (!Packed) {
            mask = work[KEY_START + i];
        } else for (int j = 0; j < 8; ++j) {""",
    )
    assert "asc_atomic_or(work + KEY_START" in text
    path.write_text(text)


def inline_plan(kernel):
    path = kernel / "qlih_plan.h"
    text = path.read_text()
    idx = text.index("__simt_vf__ __launch_bounds__(LANES) inline void PreparePlan(")
    start = text.index("{", idx)
    end = text.index("\n}", start)
    header = text[idx:start]
    text = (
        text[:idx]
        + header.replace(
            "__simt_vf__ __launch_bounds__(LANES) inline void PreparePlan", "__simt_callee__ inline void StagePlan"
        )
        + text[start : end + 2]
        + "\n\n"
        + header
        + "{\n    StagePlan(work, resident, hot, state, candidateCount, bitmap, snap, copyCount);"
        + text[end:]
    )
    old = "    if (!cfg[11]) SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);"
    assert text.count(old) == 1
    text = text.replace(
        old,
        """    if (!cfg[11]) {
        // The raw rows and masks are already staged. Neither aliases
        // the candidate table or scratch touched by StagePlan.
        if (!first && q == MAX_ROUTES && a <= WARP * UNION_WORDS && words <= 2 * CAP / WARP) {
            StagePlan(work, resident, hot, state, candidateCount, bitmap, snap, copyCount);
            if (!tid) cfg[11] = 1;
        } else {
            SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
        }
    }""",
    )
    path.write_text(text)


def overlap(kernel):
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    text = path.read_text()
    i = text.index("        AscendC::DataCopy(work[TEMP]")
    j = text.index("        SyncLocalPipe<", i)
    dma = text[i:j]
    text = text[:i] + "        if (!staged) StageRows(r);\n" + text[j:]
    text = text.replace(
        "    __aicore__ inline void Allocate(const Request &r)",
        """
    __aicore__ inline void StageRows(const Request &r)
    {
        auto work = arena.ReinterpretCast<int32_t>();
        uint64_t b = r.b, start = uint64_t(r.begin) * TOPK;
"""
        + dma
        + """    }

    __aicore__ inline void Allocate(const Request &r, bool staged)""",
    )
    text = text.replace(
        "void Configure(const Request &r, bool early)",
        "void Configure(const Request &r, bool early, bool staged = false)",
    )
    text = text.replace(
        "            asc_vf_call<PreparePlan>",
        "            if (staged) StageRows(r);\n            asc_vf_call<PreparePlan>",
    )
    old = "                if (!prepared) Configure(req, false);\n                Allocate(req);"
    assert text.count(old) == 1
    text = text.replace(
        old,
        """                const bool stage = !prepared && !req.first && req.q == MAX_ROUTES &&
                    req.a <= 32 * UNION_WORDS && t.bitmapWords <= 2 * CAP / WARP;
                if (!prepared) Configure(req, stage, stage);
                Allocate(req, stage);""",
    )
    path.write_text(text)
