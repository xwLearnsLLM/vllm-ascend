# SPDX-License-Identifier: Apache-2.0
"""Compare A3 PreparePlan paths with identical changing Host tags, without loading a model."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu

DEPTH = 10240
RESERVE = 1536
BLOCK = 128


def device(x):
    return torch.as_tensor(x, dtype=torch.int32, device="npu")


class Plan:
    def __init__(self, batch, width, host, cached):
        def buf(*dims, dtype=torch.int32):
            return torch.full(dims, -1, device="npu", dtype=dtype)

        pool = batch + 1
        hw = DEPTH // BLOCK
        self.history = [
            buf(pool + 1, hw + (DEPTH + 1 if cached else 0)),
            buf(pool + 1),
            buf(pool + 1),
        ]
        self.tables = buf(3, pool, width)
        self.valid, self.ends = buf(1), buf(batch)
        self.tags = buf(pool, DEPTH)
        self.inverse = buf(batch, host)
        self.slots = buf(batch, width * BLOCK, dtype=torch.int16)
        self.empty = buf(batch, DEPTH)
        self.meta = buf(batch, 6)

    def launch(self, args):
        torch.ops._C_ascend.hisparse_prepare_plan(
            *args,
            *self.history,
            self.tables,
            self.valid,
            self.ends,
            self.tags,
            self.inverse,
            self.slots,
            self.empty,
            self.meta,
            1,
            BLOCK,
            0,
        )

    def check(self, other):
        for key in ("tables", "valid", "ends", "tags", "inverse", "slots", "meta"):
            np.testing.assert_array_equal(
                getattr(self, key).cpu().numpy(), getattr(other, key).cpu().numpy(), err_msg=key
            )
        for src, dst in zip(self.history, other.history, strict=True):
            if src.ndim == 2:
                dst = dst[:, : src.shape[1]]
            np.testing.assert_array_equal(src.cpu().numpy(), dst.cpu().numpy())
        free, ref = self.empty.cpu().numpy(), other.empty.cpu().numpy()
        for i, n in enumerate(self.meta[:, 2].cpu().tolist()):
            np.testing.assert_array_equal(free[i, :n], ref[i, :n], err_msg="free")


def run(batch, active, length, q, changes, repeats, check_layout=False):
    """Replay alternating snapshots. Tag copies and all host checks stay outside the timed intervals."""
    rng = np.random.default_rng(1000 + batch)
    width = {64000: 520, 96000: 776, 128000: 1024}[length]
    host = max(15377 if length == 128000 else 7769, batch * width + 1)
    ref, test = [Plan(batch, width, host, cached) for cached in (False, True)]
    off = length // BLOCK - 3
    ids = np.arange(batch, dtype=np.int32)
    states = np.r_[ids[::-1], -1]
    source = rng.permutation(np.arange(1, batch * width + 1)).reshape(batch, width)
    resident = np.ones((batch + 1, width), np.int32)
    resident[states[:active], :off] = 0
    hot = np.arange(1, batch * DEPTH // BLOCK + 1).reshape(batch, -1)
    counts = np.full(batch, q) if q else ids % 14 + 1
    args = [
        device(x)
        for x in (
            np.r_[0, counts.cumsum()],
            np.repeat(ids, counts),
            np.full(batch, length),
            states,
            source,
            resident,
            hot,
        )
    ]
    a = np.full((batch + 1, DEPTH), -1, np.int32)
    b = a.copy()
    for i in range(active):
        order = rng.permutation(DEPTH)
        live = order[RESERVE:]
        t = rng.choice(off * BLOCK, len(live) + changes, replace=False)
        tags = source[i, t // BLOCK] * BLOCK + t % BLOCK
        a[states[i], live] = tags[: len(live)]
        b[states[i], live[changes:]] = tags[changes : len(live)]
        b[states[i], order[:changes]] = tags[len(live) :]
    snapshots = [device(a), device(b)]

    def verify(tags):
        for plan in (ref, test):
            plan.tags.copy_(tags)
            plan.launch(args)
        ref.check(test)

    verify(snapshots[0])  # cold reset
    for index in (0, 1, 0, 1):
        verify(snapshots[index])
    if check_layout:
        swapped = b.copy()
        swapped[:, [1, 6]] = swapped[:, [6, 1]]
        swapped[:, 19:95] = -1
        verify(device(swapped))
        args[2].add_(3)
        verify(snapshots[0])
        args[4].copy_(device(source[:, ::-1].copy()))
        verify(snapshots[1])
        resident[states[0], [0, off]] = (7, 0)
        args[5].copy_(device(resident))
        verify(snapshots[0])
        args[3].copy_(device(np.r_[ids, -1]))
        args[6].copy_(device(hot[::-1].copy()))
        verify(snapshots[1])
        args[2].sub_(4)
        verify(snapshots[0])
        args[3][-2] = -1
        verify(snapshots[0])
        args[3][-2] = batch - 1
        verify(snapshots[0])
        print("PASS layout, rotation, invalidation, mixed Q, padding and resume", flush=True)
        return

    graphs = []
    for plan in (ref, test):
        graph = torch.npu.NPUGraph()
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            plan.launch(args)
        graphs.append(graph)
    times = [[], []]
    for step in range(repeats + 8):
        # ABBA order avoids always giving the same implementation the warmer cache.
        for index in (1, 0) if (step // 2) % 2 else (0, 1):
            plan = (ref, test)[index]
            plan.tags.copy_(snapshots[step % 2])
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[index].replay()
            end.record()
            if step >= 8:
                times[index].append((start, end))
        if step < 4:
            ref.check(test)
    torch.npu.synchronize()
    ref.check(test)
    old, new = [median(s.elapsed_time(e) * 1000 for s, e in events) for events in times]
    for graph in graphs:
        graph.reset()
    print(
        "PASS",
        batch,
        active,
        length,
        q,
        changes,
        round(old, 3),
        round(new, 3),
        round(100 * (1 - new / old), 2),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=61)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.ops.load_library(str(Path("build/demand/demand_bench.so").resolve()))
    print(torch.npu.get_device_name(), torch_npu.__version__, flush=True)
    run(15, 13, 64000, 0, 334, 1, check_layout=True)
    print("result BS active length Q replacements old_us delta_us saving_pct", flush=True)
    for r in range(args.rounds):
        print("round", r + 1, flush=True)
        for length, active in [(128000, 15), (64000, 13)]:
            for q, changes in [(4, 205), (4, 334), (1, 1206), (4, 2000)]:
                run(15, active, length, q, changes, args.repeats)
        for batch in (1, 6, 16, 32):
            run(batch, batch, 64000, 4, 334, args.repeats)


if __name__ == "__main__":
    main()
