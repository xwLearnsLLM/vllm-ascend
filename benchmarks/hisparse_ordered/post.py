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


def slots(kernel, mode):
    path = kernel / "qlih_rows.h"
    text = path.read_text()
    anchor = "    auto seen = reinterpret_cast<__ubuf__ uint8_t *>(keys);"
    assert text.count(anchor) == 1
    if mode == "unroll":
        text = text.replace(
            "    for (int i = tid; i < TOPK; i += LANES) {",
            "    #pragma unroll\n    for (int i = tid; i < TOPK; i += LANES) {",
            1,
        )
    else:
        load = "L2Load(pool + (id < 0 ? 0 : id))" if mode == "issue" else "pool[id < 0 ? 0 : id]"
        text = text.replace(
            anchor,
            anchor
            + """
    // Every lane owns four independent logical IDs. Issue the reads
    // before clearing hit flags. Ignore speculative values for resident
    // pages and padding, and never read the map on initial fill.
    static_assert(TOPK == LANES * 4);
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
        text = text.replace(
            "    for (int i = tid; i < TOPK; i += LANES) {",
            "    #pragma unroll\n    for (int i = tid; i < TOPK; i += LANES) {",
            1,
        )
        text = text.replace("slot = first ? EMPTY : L2Load(pool + id);", "slot = first ? EMPTY : lookup[i / LANES];")
    path.write_text(text)
