# SPDX-License-Identifier: Apache-2.0
"""A5-only variants of the handoff between Classify and Plan."""


def once(s, a, b):
    if s.count(a) != 1:
        raise ValueError(a)
    return s.replace(a, b)


def rows(kernel, prefix):
    path = kernel / "qlih_rows.h"
    s = once(path.read_text(), "    if (!tid) L2Store(protection + words, work[ROW_TOTAL + 1]);\n", "")
    s = once(
        s,
        "        L2Store(missCount, n);",
        """        // Piggyback the count on the mask trailer already read by Plan.
        L2Store(protection + words, (n << 1) | work[ROW_TOTAL + 1]);
        L2Store(missCount, n);""",
    )
    path.write_text(s)
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    s = path.read_text()
    if prefix < 2048:
        dma = ""
        if prefix:
            dma = f"""        constexpr uint16_t prefix = {prefix};
        constexpr uint16_t gap = (TOPK - prefix) / 8;
        AscendC::DataCopyParams shape{{static_cast<uint16_t>(r.q), prefix / 8, gap, gap}};
        AscendC::DataCopy(work[TEMP], GM<int32_t>((GM_ADDR)x.topSrc)[start], shape);"""
        else:
            s = once(
                s,
                "        uint64_t b = r.b, start = uint64_t(r.begin) * TOPK;\n        AscendC::DataCopy(work[TEMP]",
                "        uint64_t b = r.b;\n        AscendC::DataCopy(work[TEMP]",
            )
        s = once(s, "        AscendC::DataCopy(work[TEMP], GM<int32_t>((GM_ADDR)x.topSrc)[start], r.q * TOPK);", dma)
    path.write_text(s)
    path = kernel / "qlih_plan.h"
    s = once(
        path.read_text(),
        "// MTE2 has staged all Q rows at TEMP (ids) and STAGED_DST (hit masks).",
        "// Each staged hit mask ends with the row's miss count and its low error bit.",
    )
    s = once(
        s,
        "    if (tid < q) work[ROUTE_LENGTHS + tid] = L2Load(topCounts + tid);",
        """    const int pitch = (words + 8) & ~7;
    if (tid < q) work[ROUTE_LENGTHS + tid] = work[STAGED_DST + tid * pitch + words] >> 1;"""
        if prefix == 2048
        else f"""    const int pitch = (words + 8) & ~7;
    // The hit suffix stays in GM for Copy-SFA. Only sorted miss IDs
    // participate in the union. Reuse the existing setup barrier.
    constexpr int lanesPerRow = LANES / MAX_ROUTES;
    const int row = tid / lanesPerRow, column = tid % lanesPerRow;
    if (row < q) {{
        const int n = work[STAGED_DST + row * pitch + words] >> 1;
        if (!column) work[ROUTE_LENGTHS + row] = n;
        for (int i = column{f" + {prefix}" if prefix else ""}; i < n; i += lanesPerRow) {{
            int j = row * TOPK + i;
            work[TEMP + j] = L2Load(topSrc + j);
        }}
    }}""",
    )
    s = once(s, "        int pitch = (words + 8) & ~7;\n", "")
    s = once(
        s,
        "            if (i == words || filled <= i * 32) {",
        """            if (i == words) hits &= 1U;
            if (i == words || filled <= i * 32) {""",
    )
    path.write_text(s)


def allocate(kernel, method):
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    if "a" in method:
        # Accumulate all routes in a single word array.
        start = s.index("    auto other = reinterpret_cast<__ubuf__ uint32_t *>(ids);")
        end = s.index("    // The hit masks are final", start)
        s = (
            s[:start]
            + """    // The whole block contributes to a single source bitmap.
    if (!work[CONFIG + 11]) {
        for (int i = tid; i < words; i += LANES) masks[i] = 0;
        asc_syncthreads();
    }
    for (int j = first; j < limit; j += stride) Mark(bits, raw[j]);
    asc_syncthreads();
"""
            + s[end:]
        )
        s = once(
            s,
            """        uint32_t word = masks[i] | masks[i + UNION_WORDS];
        if (q > 2) word |= other[i] | other[i + UNION_WORDS];
        masks[i] = word;
        size += __popc(word);""",
            """        size += __popc(masks[i]);""",
        )
        s = once(
            s,
            """        work[TEMP + CAP + j] = work[TEMP + CAP + UNION_WORDS + j] = 0;
        work[CAP / 2 + j] = work[CAP / 2 + UNION_WORDS + j] = 0;""",
            "        work[TEMP + CAP + j] = 0;",
        )
        s = s.replace("Clear the four route bitsets", "Clear the shared union bitmap")
        s = s.replace(
            """    // Each route gets its own UB bitset. The ID and destination arrays
    // are dead until Prefix synchronizes the per-word OR reduction.
    static_assert(2 * UNION_WORDS <= CAP);
""",
            "",
        )
    if "s" in method:
        s = once(
            s, "if (got < unique) asc_syncthreads();", "if (got < unique && work[METADATA + 3]) asc_syncthreads();"
        )
        s = once(
            s,
            "int j = got + Prefix(__popc(word), work + SUMS, ok);",
            """// The scatter barrier below protects SUMS until the next scan.
            int j = got + PlanPrefix(work, __popc(word), ok, false);""",
        )
        s = once(
            s,
            "            if (claimed) asc_atomic_or(bits + ix, static_cast<int>(claimed));",
            """            if (claimed) {
                if (offset && ix == first) asc_atomic_or(bits + ix, static_cast<int>(claimed));
                else bits[ix] |= static_cast<int>(claimed);
            }""",
        )
    if "f" in method:
        s = once(
            s,
            "static_assert(CHOSEN + 8 * LANES <= STAGED_DST);",
            """constexpr int FE_BITMAP = CHOSEN + 8 * LANES;
static_assert(FE_BITMAP + LANES <= STAGED_DST);""",
        )
        s = once(
            s,
            """            if (slot < 0 || slot >= c || first[slot] != uint32_t(j)) work[CANDIDATES + j] = -1;
        }""",
            """            if (slot < 0 || slot >= c || first[slot] != uint32_t(j)) work[CANDIDATES + j] = -1;
        }
        // Exclude the entire valid candidate set from the first supplement.
        // It is used only when all usable FE entries must be taken.
        auto fe = reinterpret_cast<__ubuf__ uint32_t *>(work + FE_BITMAP);
        for (int base = 0; base < c; base += LANES) {
            int j = base + i;
            BallotTo(fe, j, j < c && first[j] < 1024U);
        }""",
        )
        s = once(
            s,
            "    int pos = PlanPrefix(work, size, unique, fuse);",
            """    // Scan the first supplement in the upper bits, in circular order.
    // If it is too short, leave the original two-phase search intact.
    int ix = 0;
    uint32_t freeSlots = 0;
    if (fuse) {
        const int c = work[METADATA + 6], cursor = work[METADATA + 3];
        const int n = (c + 31) >> 5, offset = cursor & 31;
        const int span = n + (offset != 0);
        if (span <= LANES && tid < span) {
            ix = (cursor >> 5) + tid;
            if (ix >= n) ix -= n;
            freeSlots = ~uint32_t(work[FE_BITMAP + ix] | work[PROTECTED + ix] | work[PREVIOUS + ix]);
            if (ix == n - 1 && (c & 31)) freeSlots &= (1U << (c & 31)) - 1U;
            if (!tid) freeSlots &= ~0U << offset;
            if (tid == n) freeSlots &= (1U << offset) - 1U;
        }
    }
    constexpr int split = 14, mask = (1 << split) - 1;
    static_assert(CAP <= mask && (LANES * WARP) < (1 << (31 - split)));
    int total = 0;
    int pos = PlanPrefix(work, size + (__popc(freeSlots) << split), total, fuse);
    const int before = pos >> split;
    pos &= mask;
    unique = total & mask;""",
        )
        s = once(
            s,
            "        AssignPrepared(work, ids + CAP, unique, lo, hi);",
            """        AssignPrepared(work, ids + CAP, unique, lo, hi);
        if (got < unique && (total >> split) >= unique - got) {
            auto chosen = reinterpret_cast<__ubuf__ uint8_t *>(work + CHOSEN);
            int j = got + before;
            while (freeSlots && j < unique) {
                uint32_t bit = freeSlots & (0U - freeSlots);
                int slot = ix * 32 + __popc(bit - 1U);
                ids[CAP + j++] = slot;
                chosen[slot] = 1;
                freeSlots &= freeSlots - 1U;
            }
            got = unique;
        }""",
        )
    path.write_text(s)


def direct(kernel):
    # Only the indexed union consumes IDs directly. Retain row DMA for Merge.
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    s = once(
        path.read_text(),
        "        uint64_t b = r.b;\n\n        // The mask pitch",
        """        uint64_t b = r.b;
        if (r.q == 1 || r.a > 32 * UNION_WORDS) {
            uint64_t start = uint64_t(r.begin) * TOPK;
            AscendC::DataCopy(work[TEMP], GM<int32_t>((GM_ADDR)x.topSrc)[start], r.q * TOPK);
        }
        // The mask pitch""",
    )
    path.write_text(s)
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    a = s.index("    // The hit suffix stays")
    b = s.index("    const int mode = meta[5];", a)
    s = (
        s[:a]
        + """    if (tid < q) work[ROUTE_LENGTHS + tid] = work[STAGED_DST + tid * pitch + words] >> 1;
    if (!cfg[11]) SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
    // Prepared multi-route requests consume the staged counts directly.
    // Their first union barrier also publishes ROUTE_LENGTHS for remapping.
    if (!cfg[11] || q == 1) asc_syncthreads();
"""
        + s[b:]
    )
    s = once(s, "int q, int words, int &got)", "int q, int words, int &got,\n    __gm__ const int *src)")
    s = once(
        s,
        "    auto sizes = work + ROUTE_LENGTHS;",
        "    const int nwords = work[CONFIG + 8], pitch = (nwords + 8) & ~7;",
    )
    s = once(s, "(route < q ? sizes[route] : 0)", "(route < q ? work[STAGED_DST + route * pitch + nwords] >> 1 : 0)")
    s = once(
        s,
        "    for (int j = first; j < limit; j += stride) Mark(bits, raw[j]);",
        """    // Fetch each sorted miss just once. Retain its ID for rank remapping.
    for (int j = first; j < limit; j += stride) {
        int id = L2Load(src + j);
        raw[j] = id;
        Mark(bits, id);
    }""",
    )
    s = once(s, "IndexMisses(work, q, wordsNeeded, got)", "IndexMisses(work, q, wordsNeeded, got, topSrc)")
    path.write_text(s)


def mark(kernel):
    # Claim destination slots directly while scattering the union.
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    a = s.index("    // Each valid slot occurs once.")
    b = s.index("    if (lo >= 0) {", a)
    s = (
        s[:a]
        + """    // Different candidates can share a protection word. Mark each
    // destination in place while scattering logical-to-hot assignments.
    auto bits = work + PROTECTED;
"""
        + s[b:]
    )
    s = once(s, "chosen[lo] = 1;", "Mark(bits, lo);")
    s = once(s, "chosen[hi] = 1;", "Mark(bits, hi);")
    s = s.replace("            auto chosen = reinterpret_cast<__ubuf__ uint8_t *>(work + CHOSEN);\n", "")
    s = s.replace("chosen[slot] = 1;", "Mark(work + PROTECTED, slot);")
    a = s.index("__simt_callee__ inline void ProtectPrepared")
    b = s.index("// Warp 0", a)
    s = s[:a] + s[b:]
    a = s.index("    if (fuse) {\n        ProtectPrepared(work);")
    b = s.index("    if (work[CONFIG + 11] &&", a)
    s = s[:a] + s[b:]
    s = once(s, "    ProtectPrepared(work);\n    asc_syncthreads();\n", "")
    s = once(s, "    for (int j = i; j < work[CONFIG + 8] * 8; j += LANES) work[CHOSEN + j] = 0;\n", "")
    s = s.replace(
        "// whole 32-slot word in PREVIOUS and the matching 32 bytes in CHOSEN.", "// whole 32-slot word in PREVIOUS."
    )
    s = s.replace("constexpr int FE_BITMAP = CHOSEN + 8 * LANES;", "constexpr int FE_BITMAP = PREVIOUS + LANES;")
    s = s.replace("constexpr int CHOSEN = PREVIOUS + LANES;\n", "")
    s = s.replace("static_assert(CHOSEN + 8 * LANES <= STAGED_DST);\n", "")
    s = once(s, "static_assert(PREVIOUS + 2 * CAP / WARP <= CHOSEN);", "static_assert(PREVIOUS + LANES <= STAGED_DST);")
    assert "CHOSEN" not in s
    path.write_text(s)


def premark(kernel):
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    a = s.index("constexpr int FE_BITMAP")
    b = s.index("// Only short unions", a)
    s = s[:a] + ("static_assert(CHOSEN + 8 * LANES <= STAGED_DST);\n" if "CHOSEN" in s else "") + s[b:]
    a = s.index("        }\n        // Exclude the entire valid candidate set")
    b = s.index("\n    }\n    asc_syncthreads();", a)
    s = (
        s[:a]
        + """            // Supplement runs only after every usable candidate has been
            // claimed. All other valid entries are hits. Either way these
            // slots are protected, so reuse the private history bitmap.
            else Mark(work + PREVIOUS, slot);
        }"""
        + s[b:]
    )
    s = once(s, "work[FE_BITMAP + ix] | work[PROTECTED + ix]", "work[PROTECTED + ix]")
    path.write_text(s)


def pitched(kernel, prefix):
    path = kernel / "hisparse_fused_quant_lightning_indexer_hit.cpp"
    s = path.read_text()
    if prefix < 2048:
        s = once(
            s,
            "        }\n        // The mask pitch",
            f"""        }} else {{
            constexpr uint16_t prefix = {prefix};
            constexpr uint16_t gap = (TOPK - prefix) / 8;
            AscendC::DataCopyParams shape{{static_cast<uint16_t>(r.q), prefix / 8, gap, gap}};
            auto ids = GM<int32_t>((GM_ADDR)x.topSrc);
            AscendC::DataCopy(work[TEMP], ids[uint64_t(r.begin) * TOPK], shape);
        }}
        // The mask pitch""",
        )
    else:
        a = s.index("        if (r.q == 1 || r.a > 32 * UNION_WORDS) {")
        b = s.index("        // The mask pitch", a)
        s = (
            s[:a]
            + """        uint64_t start = uint64_t(r.begin) * TOPK;
        AscendC::DataCopy(work[TEMP], GM<int32_t>((GM_ADDR)x.topSrc)[start], r.q * TOPK);
"""
            + s[b:]
        )
    path.write_text(s)
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    a = s.index("    // Fetch each sorted miss")
    b = s.index("    asc_syncthreads();", a)
    if prefix == 2048:
        s = (
            s[:a]
            + """    for (int j = first; j < limit; j += stride) Mark(bits, raw[j]);
"""
            + s[b:]
        )
        s = once(s, ",\n    __gm__ const int *src)\n{", ")\n{")
        s = once(s, "IndexMisses(work, q, wordsNeeded, got, topSrc)", "IndexMisses(work, q, wordsNeeded, got)")
    else:
        s = (
            s[:a]
            + f"""    const int stop = route * TOPK + {prefix};
    for (int j = first; j < limit && j < stop; j += stride) Mark(bits, raw[j]);
    for (int j = first + {prefix}; j < limit; j += stride) {{
        int id = L2Load(src + j);
        raw[j] = id;
        Mark(bits, id);
    }}
"""
            + s[b:]
        )
    path.write_text(s)


def flags(kernel):
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    a = s.index("    if (tid < work[CONFIG + 8]) {")
    b = s.index("        bits[tid] |= static_cast<int>(mask);", a)
    packed = s[s.index("        uint32_t mask = 0;", a) : b]
    s = (
        s[:a]
        + """    if (tid < work[CONFIG + 8]) {
        uint32_t mask = CandidateMask(work, tid);
"""
        + s[b:]
    )
    a = s.index("__simt_callee__ inline void ProtectPrepared")
    s = (
        s[:a]
        + """__simt_callee__ inline uint32_t CandidateMask(__ubuf__ int *work, int tid)
{
"""
        + "\n".join(line[4:] for line in packed.splitlines())
        + """
    return mask;
}

"""
        + s[a:]
    )
    for key in ("lo", "hi"):
        s = once(
            s,
            f"""        if (j < need) {{
            dst[j] = {key};
            chosen[{key}] = 1;
        }}""",
            f"""        if (j < need) dst[j] = {key};
        else chosen[{key}] = 0;""",
        )
    s = once(
        s,
        "            else Mark(work + PREVIOUS, slot);",
        """            else reinterpret_cast<__ubuf__ uint8_t *>(work + CHOSEN)[slot] = 1;""",
    )
    s = once(
        s,
        "freeSlots = ~uint32_t(work[PROTECTED + ix] | work[PREVIOUS + ix]);",
        """freeSlots = ~(uint32_t(work[PROTECTED + ix] | work[PREVIOUS + ix]) | CandidateMask(work, ix));""",
    )
    path.write_text(s)


def wide(kernel):
    path = kernel / "qlih_plan.h"
    s = path.read_text()
    s = once(
        s,
        "__simt_callee__ inline int IndexMisses(",
        """// Above four source words per lane, reduce the UB traffic of the
// four-route union. Keep the grouped, non-atomic scan for shorter rows.
__simt_callee__ inline bool SharedUnion(int q, int words)
{
    return q == MAX_ROUTES && words > 4 * LANES;
}

__simt_callee__ inline int IndexMisses(""",
    )
    a = s.index("    for (int j = first; j < limit; j += stride) {")
    b = s.index("    asc_syncthreads();", a)
    s = (
        s[:a]
        + """    const bool shared = work[CONFIG + 11] && SharedUnion(q, words);
    if (shared) {
        for (int j = first; j < limit; j += stride) Mark(bits, raw[j]);
    } else {
"""
        + "".join("    " + line for line in s[a:b].splitlines(keepends=True))
        + """    }
"""
        + s[b:]
    )
    a = s.index("    for (int i = begin; i < end; ++i) {")
    b = s.index("    int pos = PlanPrefix(work, size", a)
    s = (
        s[:a]
        + """    if (shared) {
        for (int i = begin; i < end; ++i) size += __popc(masks[i]);
    } else {
"""
        + "".join("    " + line for line in s[a:b].splitlines(keepends=True))
        + """    }
"""
        + s[b:]
    )
    s = once(
        s,
        "    // Clear the four route bitsets while other AIVs still merge TopK.",
        "    // Clear the live union bitsets while other AIVs still merge TopK.",
    )
    s = once(
        s,
        """    for (int j = i; j < words; j += LANES) {
        work[TEMP + CAP + j] = work[TEMP + CAP + UNION_WORDS + j] = 0;
        work[CAP / 2 + j] = work[CAP / 2 + UNION_WORDS + j] = 0;
    }""",
        """    if (SharedUnion(work[CONFIG + 2], words)) {
        for (int j = i; j < words; j += LANES) work[TEMP + CAP + j] = 0;
    } else {
        for (int j = i; j < words; j += LANES) {
            work[TEMP + CAP + j] = work[TEMP + CAP + UNION_WORDS + j] = 0;
            work[CAP / 2 + j] = work[CAP / 2 + UNION_WORDS + j] = 0;
        }
    }""",
    )
    path.write_text(s)
