# SPDX-License-Identifier: Apache-2.0
"""Paired A5 QLIH phase cutoffs. Only use with a private --diagnostic OPP."""

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
from bench import BUILD, Case, Inputs, K, check_members, cpu, device, profile

# Every launch restores the same bitmap. Incomplete outputs are never inputs to a later stage.
CUTS = {
    "scores": 11,
    "ids": 1,
    "packed": 2,
    "classified": 12,
    "published": 3,
    "prepared": 10,
    "preunion": 8,
    "postunion": 9,
    "nohot": 6,
    "ready": 4,
    "keys": 5,
    "nopack": 7,
    "full": 0,
}


def launch(hit, op):
    hit.bits.copy_(hit.old)
    op()


def instrument(case):
    hit, x = case.hit, case.x
    phases = {}
    for name, mode in CUTS.items():
        args = list(hit.op.args)
        args[12] = device([x.b | (mode << 16)])
        op = partial(hit.op.func, *args)
        phases["qlih_" + name] = partial(launch, hit, op)

    def verify():
        phases["qlih_ids"]()
        ids = cpu(hit.src).reshape(x.t, K)
        check_members(case.logical, ids, "IDs before classification")
        phases["qlih_packed"]()
        raw = cpu(hit.src).reshape(x.t, K).view(np.uint32)
        if x.length <= 131072:
            np.testing.assert_array_equal(raw & 0x1FFFF, ids)
        else:
            np.testing.assert_array_equal(raw, ids)
        tags = raw >> 17
        packed = (tags != 0).any(axis=1)
        case.desc["packed_rows"] = int(packed.sum())
        if packed.any():
            for i in np.flatnonzero(packed):
                slots = hit.forward[i // x.q, ids[i]]
                np.testing.assert_array_equal(tags[i], np.where(slots < 0, 0x7FFE, slots))
        phases["qlih_published"]()
        check_members(case.logical, cpu(hit.src).reshape(x.t, K), "published")
        for name in ("nopack", "nohot", "full"):
            phases["qlih_" + name]()
            hit.check(x, case.logical, case.misses)

    verify()
    case.check = verify
    case.calls = {"cann": case.calls["cann"], "ordered": case.calls["ordered"], **phases}
    print("PHASE", case.desc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bs", type=int, nargs="+", default=[1, 4, 6, 8, 16, 32])
    parser.add_argument("--lengths", type=int, nargs="+", default=[64068, 131071])
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--miss", type=int, default=400)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--rotations", type=int, default=2)
    args = parser.parse_args()
    options = (BUILD / "variants" / os.environ["QLIH_VARIANT"] / "options").read_text()
    if not __debug__ or "--diagnostic" not in options.splitlines():
        parser.error("Requires a diagnostic binary with assertions enabled")
    if min(args.bs) < 1 or max(args.bs) > 32 or min(args.lengths) < 32000 or max(args.lengths) > 131072:
        parser.error("BS 1..32, visible lengths 32,000..131,072")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.ops.load_library(str(BUILD / "ordered_bench.so"))
    cases = []
    for length in args.lengths:
        for b in args.bs:
            x = Inputs(b, 4, length, 10240, args.seed)
            x.table = device(np.random.default_rng(args.seed).permutation(x.blocks * b).reshape(b, x.blocks))
            case = Case(x, args.miss)
            instrument(case)
            cases.append(case)
    print("VALIDATED", len(cases))
    profile(cases, args)


if __name__ == "__main__":
    main()
