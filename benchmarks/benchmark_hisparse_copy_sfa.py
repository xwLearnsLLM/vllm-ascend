# SPDX-License-Identifier: Apache-2.0
"""Replay a four-layer HiSparse group on one Ascend device.

In a benchmark-only DP0 TP0 worker, call save_step(worker, path, bs, q)
immediately after sampling in two consecutive full decode steps, outside
profiling. Use a new path for each step. Only the page maps, logical token
selections and residency metadata are saved. Never publish model inputs.

Run from the source root with the Ascend extension and FlashInfer AOT loaded:
    python benchmarks/benchmark_hisparse_copy_sfa.py previous.pt current.pt

Retain real Host addresses (row IDs), membership and replacement state. Repack
the physical device pages to bound memory on a single device, reconstruct one
ascending QLI segment per row, and use synthetic C8 payloads and zero queries.
Measure the device span of the complete graph, excluding state restoration.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch


class ReplaySnapshots:
    """Optional mixin for a benchmark worker that already filters DP0 and TP0.

    Call arm_snapshots() after stopping the profiler. Forward the worker's usual
    sample_tokens call through super(). Copies happen outside the profiled window.
    """

    def arm_snapshots(self):
        self._replay_step = 0

    def sample_tokens(self, *args, **kwargs):
        response = super().sample_tokens(*args, **kwargs)
        step = getattr(self, "_replay_step", 2)
        if step < 2:
            root = Path(self.profiler_config.torch_profiler_dir).parent
            try:
                config = json.loads((root / "config.json").read_text())
                save_step(self, root / f"replay{step}.pt", config["profile_bs"], 4)
                self._replay_step += 1
            except Exception as exc:
                self._replay_step = 2
                print(f"Could not save benchmark snapshot: {exc!r}", flush=True)
        return response


def save_step(worker, path: Path, bs: int, q: int, group_number: int = 9):
    """Collect the logical working set from a completed Copy-SFA step."""
    layers = worker.model_runner.compilation_config.static_forward_context
    groups = {}
    for layer in layers.values():
        impl = getattr(layer, "impl", layer)
        cache = getattr(impl, "hisparse_cache", None)
        if cache is None or cache.draft_layer:
            continue
        runtime = cache.runtime
        group = runtime.index_group
        if runtime.is_group_leader and len(group.followers) == 3:
            groups[id(group)] = (cache, impl.num_heads)
    cache, heads = list(groups.values())[group_number]
    runtime = cache.runtime
    group = runtime.index_group
    fast = runtime.cache_ops.workspace.fast_residency_resolver
    rows = runtime.request_state_indices[:bs].cpu().long()
    selected = group.shared_topk.device_topk_rows[: bs * q].cpu()
    data = dict(
        bs=bs,
        q=q,
        heads=heads,
        group=group_number,
        rows=rows,
        source=cache.host_block_table[:bs].cpu(),
        resident=cache.block_table.cpu()[rows],
        tags=group.device_global_indices.cpu()[rows],
        lru=group.lru_slots.cpu()[rows],
        cached=fast.cached_tokens.cpu()[rows] if fast is not None else None,
        logical=selected,
        misses=group.shared_topk.swap_counts[: bs * q].cpu().view(bs, q).sum(dim=1),
        host_rows=runtime.host_cache.size(0),
    )
    torch.save(data, path)


def replay(previous, current, repeats, stack):
    """Restore the same state before each graph and alternate the timing order."""
    # Load the Ascend implementation before initializing the device.
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    from tests.e2e.pull_request.ops.singlecard_ops.test_hisparse_resolve_residency import (
        _copy_sfa_resolve,
        _copy_sfa_state,
    )
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_copy_sfa

    b, q = (current[key] for key in ("bs", "q"))
    if not torch.equal(previous["rows"], current["rows"]) or previous["group"] != current["group"]:
        raise ValueError("Both snapshots must come from the same group and batch")
    if not 1 <= q <= 8 or repeats <= 0:
        raise ValueError("Use Q in 1..8 and a positive number of repetitions")
    fast = previous["cached"] is not None
    dtype = torch.float8_e4m3fn if fast else torch.int8
    copy = get_copy_sfa(dtype)
    if copy is None:
        raise RuntimeError("Install FlashInfer-Ascend and its native Copy-SFA package")
    block = 128
    hot = previous["tags"].size(1)
    source = current["source"]
    length = source.size(1) * block
    s = _copy_sfa_state(b, q, length, 0, hot, fast)
    tokens = current["logical"]
    if tokens.min() < 0 or tokens.max() >= length:
        raise ValueError("Expected a full batch of long sequences with valid TopK IDs")
    s.logical.copy_(tokens.sort(dim=1).values)
    s.source.copy_(source)
    s.states.copy_(torch.arange(b, dtype=torch.int32))
    resident = current["resident"]
    unique, ids = torch.unique(resident, return_inverse=True)
    mapped = torch.where(resident > 0, ids + b * s.hot_pages + 1, 0).int()
    if mapped.shape != s.resident.shape:
        s.resident = mapped.npu()
        s.table = torch.empty_like(s.resident)
    else:
        s.resident.copy_(mapped)
    pages = b * s.hot_pages + unique.numel() + 1
    s.host_rows = current["host_rows"]
    s.attn_cap = s.hot_rows = pages * block
    s.attn_stride = block
    s.overlap = fast
    initial = [(s.dgi, previous["tags"].npu()), (s.lru, previous["lru"].npu())]
    if fast:
        initial.append((s.cached, previous["cached"].npu()))
    assert not fast and b == 15 and q == 4
    stream = torch.npu.Stream()
    modes = (0, 1, 2, 3, 7)
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graph = torch.npu.NPUGraph()
        stack.callback(graph.reset)

        def restore(mode):
            for target, orig in initial:
                target.copy_(orig)
            s.lengths.fill_(-2000 - mode)

        for _ in range(3):
            restore(0)
            _copy_sfa_resolve(s)
        restore(0)
        with torch.npu.graph(graph, stream=stream):
            _copy_sfa_resolve(s)
        for mode in modes:
            restore(mode)
            graph.replay()
            torch.npu.synchronize()
            outputs = (s.resolved.cpu(), s.physical.cpu(), s.counts.cpu(), s.copy_counts.cpu(), s.sc.cpu())
            if mode == 0:
                expected = outputs
                assert s.copy_counts.sum() > 0
            else:
                assert all(torch.equal(a, b) for a, b in zip(outputs, expected)), mode
            print("verify", mode, int(s.dgi.ne(initial[0][1]).sum()), int(s.lru.ne(initial[1][1]).sum()))
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        data = {mode: [] for mode in modes}
        for i in range(10 + repeats):
            for mode in modes if i % 2 == 0 else reversed(modes):
                restore(mode)
                start.record(stream)
                graph.replay()
                end.record(stream)
                end.synchronize()
                if i >= 10:
                    data[mode].append(1000 * start.elapsed_time(end))
    return dict(misses=expected[3].tolist(), us={m: median(data[m]) for m in modes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--repeats", type=int, default=61)
    args = parser.parse_args()
    with ExitStack() as resources:
        print(
            json.dumps(
                replay(
                    torch.load(args.previous, weights_only=True),
                    torch.load(args.current, weights_only=True),
                    args.repeats,
                    resources,
                )
            )
        )
