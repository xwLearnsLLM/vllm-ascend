# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed set of A3 decode shapes against one installed OPP per process."""

import argparse
from pathlib import Path

import numpy as np
import torch_npu
from bench_a3 import bootstrap_custom_op_env, check_ascend_device_type, enable_custom_op, indexer_case, measure
from bench_prepare_delta import run


def prepare(rounds):
    run(15, 14, 96000, 0, 334, 1, check_layout=True)
    for _ in range(rounds):
        for q, k in [(4, 16), (4, 334), (4, 768), (4, 1275), (4, 1520), (1, 1275)]:
            run(15, 14, 96000, q, k, 81)
    for bs in (1, 6, 16, 32):
        run(bs, bs, 64000, 4, 334, 41)


def eviction(snapshot, rounds):
    with np.load(snapshot) as data:
        observed = data["miss_counts"][-1]
    for layers in (1, 4):
        for k in (0, 1, 512, 1536, 1800):
            measure(list(range(1, 15)), layers, k, "pool", 11, length=96000, shuffled=True)
    print("PASS FE mixed Q1..14 and overflow", flush=True)
    for r in range(rounds):
        for g in (0, 1, 2, 8, 12, 17, 20, 21):
            size = 1 if g in (0, 1, 21) else 4
            counts = observed[g]
            us = measure([4] * 15, size, counts, "pool", 101 + r, length=96000, shuffled=True)
            print("FE", g, size, int(counts.max()), round(us, 2), flush=True)


def scale(reference, record, rounds):
    mode = "record" if record else "compare"
    reference.mkdir(parents=True, exist_ok=True)
    for heads in (1, 7, 16, 32, 33, 64):
        queries = list(range(1, 15))
        lengths = [8192 + d for d in (-1, 0, 1, 2, 3, 4, 16, 127, 128, 129, 250, 255, 513, 2047)]
        indexer_case(queries, lengths, heads, mode, reference / f"h{heads}.npz", 7, shuffled=True)
    print("PASS mixed heads, Q1..14 and partial pages", flush=True)
    for r in range(rounds):
        for batch, q, heads, length, shuffled in (
            (15, 4, 32, 96000, True),
            (15, 4, 32, 96511, True),
            (15, 4, 32, 96000, False),
            (15, 1, 32, 96000, True),
            (6, 4, 32, 64000, True),
            (15, 4, 64, 96000, True),
        ):
            key = f"{batch}_{q}_{heads}_{length}_{int(shuffled)}"
            path = reference / f"{key}_{r}.npz"
            us = indexer_case([q] * batch, [length] * batch, heads, mode, path, 101 + r, True, shuffled)
            print("SCALE", key, round(us, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ops", choices=("plan", "fe", "both", "scale"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch_npu.npu.set_device(0)
    check_ascend_device_type()
    if not enable_custom_op():
        raise RuntimeError("Custom operators missing")
    if args.ops in ("plan", "both"):
        prepare(args.rounds)
    if args.ops in ("fe", "both"):
        eviction(args.path, args.rounds)
    if args.ops == "scale":
        scale(args.path, args.record, args.rounds)
    print("PASS finished", flush=True)


if __name__ == "__main__":
    main()
