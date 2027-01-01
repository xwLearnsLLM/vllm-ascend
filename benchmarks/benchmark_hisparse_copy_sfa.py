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


def replay(previous, current, repeats, stack, layers):
    """Restore the same state before each graph and alternate the timing order."""
    # Load the Ascend implementation before initializing the device.
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    from tests.e2e.pull_request.ops.singlecard_ops.test_hisparse_resolve_residency import (
        _commit_copy_sfa,
        _copy_sfa_resolve,
        _copy_sfa_state,
    )
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_copy_sfa
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    b, q, heads = (current[key] for key in ("bs", "q", "heads"))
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
    assert not fast
    mask = torch.full((b, 8 + hot // 32), -1, device="npu", dtype=torch.int32)
    s.source = s.source.contiguous()
    query = torch.zeros((s.rows, heads, 512), device="npu", dtype=torch.bfloat16)
    rope = torch.zeros((*query.shape[:2], 64), device="npu", dtype=query.dtype)
    zeros = torch.zeros_like(s.states)
    hosts, hbm, views = [], [], []
    native = torch.ops._C_ascend
    for layer in range(layers):
        host = allocate_mapped_host((s.host_rows, 656), dtype)
        reg = host._hisparse_registration
        stack.callback(reg.close)
        hosts.append(host)
        payload = torch.zeros((1, 656), dtype=torch.uint8)
        payload[:, :512] = torch.tensor([layer + 1.0]).to(dtype).view(torch.uint8)
        payload[:, -16:] = torch.full((4,), 0.125).view(torch.uint8)
        host.view(torch.uint8).copy_(payload)
        cache = torch.empty((pages, block, 656), device="npu", dtype=dtype)
        cache.view(torch.uint8).copy_(payload.npu().expand(pages, block, 656))
        hbm.append(cache)
        views.append(native.hisparse_mapped_host_view(host, reg.address_of(host)))
    stream, side = torch.npu.Stream(), torch.npu.Stream()

    def restore():
        for target, orig in initial:
            target.copy_(orig)

    def run(mode):
        if mode == "post":
            _commit_copy_sfa(s, mask)
            return []
        _copy_sfa_resolve(s, mask if mode != "inline" else None)
        if mode == "async":
            side.wait_stream(stream)
            with torch.npu.stream(side):
                _commit_copy_sfa(s, mask)
        results = [
            copy(
                query,
                cache.view(torch.int8).unsqueeze(2),
                host.view(torch.int8).view(-1, block, 1, 656),
                s.source,
                s.table,
                s.hot_table,
                s.starts[1:],
                s.lengths,
                zeros,
                s.resolved.unsqueeze(1),
                s.physical.unsqueeze(1),
                s.counts,
                s.union_ids,
                s.union_slots,
                s.copy_counts,
                scale_value=0.125,
                resident_block_null_value=0,
                query_rope=rope,
            )
            for cache, host in zip(hbm, views)
        ]

        if mode == "async":
            stream.wait_stream(side)
        return results

    modes = ["inline", "async"] if layers else ["inline", "plan", "post"]
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graphs = {}
        measurements = {key: [] for key in modes}
        for mode in modes:
            for _ in range(3):
                restore()
                run(mode)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            stack.callback(graph.reset)
            restore()
            with torch.npu.graph(graph, stream=stream):
                result = run(mode)
            restore()
            graph.replay()
            torch.npu.synchronize()
            graphs[mode] = graph
            outputs = [x.cpu() for x in (*result, s.resolved, s.physical, s.sc, s.counts, s.copy_counts)]
            state = [s.dgi.cpu(), s.lru.cpu()]
            if mode == "inline":
                expected, expected_state = outputs, state
            else:
                for x, y in zip(outputs, expected):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                if mode == "plan":
                    assert mask[:, 0].count_nonzero().item() > 0
                    assert torch.equal(s.dgi.cpu(), initial[0][1].cpu())
                    assert torch.equal(s.lru.cpu(), initial[1][1].cpu())
                else:
                    for x, y in zip(state, expected_state):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        for i in range(10 + repeats):
            for mode in modes if i % 2 == 0 else reversed(modes):
                restore()
                start.record(stream)
                graphs[mode].replay()
                end.record(stream)
                end.synchronize()
                if i >= 10:
                    measurements[mode].append(1000 * start.elapsed_time(end))
    return dict(
        layers=layers,
        repeats=repeats,
        misses=s.copy_counts.cpu().tolist(),
        us={key: median(times) for key, times in measurements.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--repeats", type=int, default=61)
    parser.add_argument("--layers", type=int, default=0)
    args = parser.parse_args()
    with ExitStack() as resources:
        print(
            json.dumps(
                replay(
                    torch.load(args.previous, weights_only=True),
                    torch.load(args.current, weights_only=True),
                    args.repeats,
                    resources,
                    args.layers,
                )
            )
        )
