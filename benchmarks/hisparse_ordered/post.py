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
