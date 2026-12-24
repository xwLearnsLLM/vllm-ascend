# SPDX-License-Identifier: Apache-2.0
"""Run the nightly demand cases against a locally built three-operator package."""

import argparse
import runpy
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/demand"
TESTS = ROOT / "tests/e2e/nightly/single_node/ops/singlecard_ops"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs="+", help="Zero-based case IDs, default all")
    args = parser.parse_args()
    tests = runpy.run_path(str(TESTS / "test_hisparse_fused_quant_lightning_indexer_hit.py"))
    cases = tests["DEMAND_CASES"]
    torch.ops.load_library(str(BUILD / "demand_bench.so"))
    device = torch.device("npu", torch.npu.current_device())
    arch = (BUILD / "arch").read_text().strip()
    name = torch.npu.get_device_name()
    if arch not in ("22", "35") or ("950" if arch == "35" else "910") not in name:
        raise RuntimeError(f"Check build target arch{arch} for {name}")
    print(f"Device {name}, arch{arch}")
    npu = device, arch == "35", torch_npu
    selected = args.case or range(len(cases))
    for i in selected:
        heads, routes, length, reserve, group = cases[i]
        print(f"Case {i} H{heads} BS{len(routes)} T{sum(routes)} L{length} reserve={reserve} group={group}")
        tests["test_demand_query_rows"](npu, *cases[i])
        torch.npu.synchronize()
        print(f"PASS {i}")
    print(f"Passed {len(selected)} cases")


if __name__ == "__main__":
    main()
