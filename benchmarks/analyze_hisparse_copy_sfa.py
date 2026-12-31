# SPDX-License-Identifier: Apache-2.0
"""Summarize a DP0 TP0 kernel_details.csv from a GLM-5.2 decode window.

Example: python benchmarks/analyze_hisparse_copy_sfa.py kernel_details.csv --mtp 3

Use only steady, full batch decode. This GLM layout has two independent
layers, 19 four-layer groups and a reused draft layer. Measure intervals on
the device timeline. In particular, never add the time on the gather stream
to the entire elapsed time of attention.
"""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

ROLES = {
    "expandidxmappingkernel": "step",
    "hisparseresolveresidency": "resolve",
    "hisparsefusedscattercopy": "copy",
    "fusedsparseattentionoverlapc8": "overlap",
    "kvquantsparseflashattention": "sfa",
    "gatherrowskernel": "gather",
    "lightningindexerv2metadata": "metadata",
    "lightningindexer": "qli",
    "mlaprolog": "mla",
    "moedistributedispatch": "dispatch",
    "moedistributecombine": "combine",
    "groupedmatmul": "gmm",
    "quantbatchmatmulv3": "qmm",
    "allreduceaicpukernel": "allreduce",
    "allgatheraicpukernel": "allgather",
    "concatd": "concat",
}


def events(path):
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = (row["Type"] + " " + row["Name"]).lower().replace("_", "")
            kind = next((role for key, role in ROLES.items() if key in name), None)
            if kind:
                start = int(Decimal(row["Start Time(us)"].strip()) * 1000)
                yield start, start + round(float(row["Duration(us)"]) * 1000), kind


def combined(intervals):
    """Union of half-open intervals in nanoseconds."""
    elapsed = last = 0
    for start, end in sorted(intervals):
        elapsed += max(0, end - max(start, last))
        last = max(last, end)
    return elapsed


def step_stats(items, end, mtp):
    by_role = defaultdict(list)
    for start, stop, kind in items:
        by_role[kind].append((start, stop))
    counts = {key: len(val) for key, val in by_role.items()}
    if counts.get("resolve") != 21 + mtp or counts.get("qli") != 22:
        raise ValueError(f"Expected pure speculative decode, got {counts}")
    (attn,) = [role for role in ("copy", "sfa", "overlap") if counts.get(role)]
    if counts[attn] != 78 + mtp or counts.get("gather", 0) != {"sfa": 78 + mtp, "overlap": 57, "copy": 0}[attn]:
        raise ValueError(f"Unexpected GLM-5.2 execution path {counts}")
    times = {key: sum(t - s for s, t in val) for key, val in by_role.items()}
    times["step"] = end - items[0][0]
    attention = by_role[attn]
    leaders = [0, 1, *range(2, 78, 4)]
    for name, indices in (
        ("single", range(2)),
        ("leader", leaders[2:]),
        ("follower", [i for i in range(78) if i not in leaders]),
        ("draft", range(78, 78 + mtp)),
    ):
        times[name] = sum(attention[i][1] - attention[i][0] for i in indices)
        counts[name] = len(indices)
    resolve = by_role["resolve"]
    gather = by_role["gather"]
    times["gather_during_attn"] = combined(attention) + combined(gather) - combined(attention + gather)
    times["union"] = combined(resolve + attention + gather)
    times["group_span"] = median(attention[i + 3][1] - resolve[j][0] for j, i in enumerate(leaders) if j >= 2)
    return counts, times


def analyze(path, mtp):
    rows = sorted(events(path))
    boundaries = [i for i, item in enumerate(rows) if item[2] == "step"]
    if len(boundaries) < 2:
        raise ValueError("No full decode step between consecutive mapping kernels")
    samples = [step_stats(rows[i:j], rows[j][0], mtp) for i, j in zip(boundaries, boundaries[1:])]
    return {
        "steps": len(samples),
        "calls": {key: median(row.get(key, 0) for row, _ in samples) for key in samples[0][0] if key != "step"},
        "ms": {key: round(median(row.get(key, 0) for _, row in samples) / 1e6, 6) for key in samples[0][1]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--mtp", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(analyze(args.path, args.mtp), separators=(",", ":")))
