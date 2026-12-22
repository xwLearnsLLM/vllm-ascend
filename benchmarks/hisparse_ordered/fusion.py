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
