# SPDX-License-Identifier: Apache-2.0
"""Measure 16 concurrent A3 readers, then validate a balanced Host pool assignment.

Run on an idle 16-die host with all dies exposed in their physical order.
The mapping is specific to the tested machine. Do not assume PCI numbering
or the adjacent die on a card implies a NUMA node.
"""

import argparse
import json
import multiprocessing as mp
import os
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from statistics import median

DIES, NODES, WIDTH, ROWS = 16, 8, 656, 65536


def balanced(cost):
    """Minimize total latency subject to two pools per memory node."""

    @lru_cache(None)
    def solve(left):
        i = DIES - sum(left)
        if i == DIES:
            return 0, ()
        choices = []
        for n, capacity in enumerate(left):
            if capacity:
                remaining = left[:n] + (capacity - 1,) + left[n + 1 :]
                total, suffix = solve(remaining)
                choices.append((total + cost[i][n], (n, *suffix)))
        return min(choices)

    return solve((DIES // NODES,) * NODES)[1]


def cpus(node):
    mask = set()
    for group in Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(","):
        bounds = group.split("-")
        mask.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return mask & os.sched_getaffinity(0)


def worker(rank, barrier, assignment, output):
    # Delay torch initialization until each spawned process sees its own die.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
    import torch
    import torch_npu

    from vllm_ascend.device.device_config import check_ascend_device_type, get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    check_ascend_device_type()
    assert get_ascend_device_type() == AscendDeviceType.A3
    torch.set_num_threads(1)
    torch_npu.npu.set_device(0)
    original = os.sched_getaffinity(0)
    rng = torch.Generator().manual_seed(25943 + rank)
    order = torch.randperm(ROWS, generator=rng)
    src = order.int().reshape(-1, 2048).npu()
    dst = torch.arange(ROWS, dtype=torch.int32).reshape_as(src).npu()
    counts = torch.full((len(src),), 2048, dtype=torch.int32, device="npu")
    hot = torch.empty((ROWS // 128, 128, WIDTH), dtype=torch.int8, device="npu")
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(31)]
    graphs = {}
    with ExitStack() as stack:
        # Keep all pools alive. Otherwise the pinned cache can hand back a page
        # allocated on a previous node, invalidating subsequent measurements.
        for n in [-1] + [(i + rank) % NODES for i in range(NODES)]:
            try:
                if n >= 0:
                    os.sched_setaffinity(0, cpus(n))
                host = allocate_mapped_host((ROWS, WIDTH), torch.int8)
                host.random_(-128, 128, generator=rng)
            finally:
                os.sched_setaffinity(0, original)
            assert original == os.sched_getaffinity(0)
            stack.callback(host._hisparse_registration.close)
            ops = HiSparseNPUOps(host._hisparse_registration)
            ops.hisparse_gather_compact(host, hot, src, dst, counts)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                ops.hisparse_gather_compact(host, hot, src, dst, counts)
            graphs[n] = graph, host
            hot.zero_()
            graph.replay()
            assert torch.equal(hot.cpu().view_as(host), host.index_select(0, order))

        def sample(n, *, concurrent=True):
            graph = graphs[n][0]
            torch.npu.synchronize()
            if concurrent:
                barrier.wait()
            for _ in range(5):
                graph.replay()
            for start, end in events:
                start.record()
                graph.replay()
                end.record()
            torch.npu.synchronize()
            times = [round(s.elapsed_time(e) * 1000, 3) for s, e in events]
            assert min(times) > 0
            return times

        # Contention can obscure locality. Measure each link in isolation
        # before applying the balanced assignment under full concurrency.
        matrix = [[] for _ in range(NODES)]
        for die in range(DIES):
            barrier.wait()
            if rank == die:
                for turn in range(3):
                    for offset in range(NODES):
                        n = (rank + offset * 3 + turn * 5) % NODES
                        matrix[n].append(median(sample(n, concurrent=False)))
        (output / f"matrix{rank}.json").write_text(json.dumps(matrix))
        barrier.wait()
        if rank == 0:
            rows = [json.loads((output / f"matrix{i}.json").read_text()) for i in range(DIES)]
            cost = [list(map(median, row)) for row in rows]
            assignment[:] = balanced(cost)
            print("cost_us", cost, "assignment", list(assignment), flush=True)
        barrier.wait()
        chosen = assignment[rank]
        nodes = {"default": -1, "local": chosen, "far": (chosen + NODES // 2) % NODES}
        results = {k: [] for k in nodes}
        for turn in range(6):
            for offset in range(3):
                name = list(nodes)[(offset + turn) % 3]
                results[name].append(sample(nodes[name]))
        (output / f"validation{rank}.json").write_text(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(DIES, timeout=240)
    assignment = ctx.Array("i", DIES)
    workers = [ctx.Process(target=worker, args=(i, barrier, assignment, args.out)) for i in range(DIES)]
    for process in workers:
        process.start()
    for process in workers:
        process.join()
        if process.exitcode:
            barrier.abort()
    if any(process.exitcode for process in workers):
        raise RuntimeError("Failed concurrent access check")
    summary = {"nodes": list(assignment)}
    results = [json.loads((args.out / f"validation{i}.json").read_text()) for i in range(DIES)]
    for mode in results[0]:
        per_die = [median(map(median, r[mode])) for r in results]
        slow = [max(median(r[mode][t]) for r in results) for t in range(6)]
        summary[mode] = dict(us=median(per_die), slowest_us=median(slow), die_us=per_die, max_us=slow)
    (args.out / "summary.json").write_text(json.dumps(summary))
    print(summary)


if __name__ == "__main__":
    main()
