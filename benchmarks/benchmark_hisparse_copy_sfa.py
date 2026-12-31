# SPDX-License-Identifier: Apache-2.0
"""Replay a four-layer HiSparse group on one Ascend device.

In a benchmark-only DP0 TP0 worker, call save_step(worker, path, bs, q)
immediately after sampling in two consecutive full decode steps, outside
profiling. Use a new path for each step. Only the page maps, logical token
selections and residency metadata are saved. Never publish model inputs.

Run from the source root with the Ascend extension and FlashInfer AOT loaded:
    python -m benchmarks.benchmark_hisparse_copy_sfa previous.pt current.pt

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
        _call_unified,
        _copy_sfa_resolve,
        _copy_sfa_state,
    )
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_copy_sfa
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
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
    block, k = 128, 2048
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
    plan = torch.empty((s.rows, k + 8), device="npu", dtype=torch.int32)
    ordinary = s.resolved
    all_hit = torch.full_like(plan, -1)
    all_hit[:, k:] = 0
    query = torch.zeros((s.rows, heads, 512), device="npu", dtype=torch.bfloat16)
    rope = torch.zeros((*query.shape[:2], 64), device="npu", dtype=query.dtype)
    zeros = torch.zeros_like(s.states)
    ends = s.starts[-1:]
    key_end = torch.full_like(ends, s.hot_rows)
    hosts, hbm, views, ops = [], [], [], []
    native = torch.ops._C_ascend
    for layer in range(4):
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
        ops.append(HiSparseNPUOps(reg))
    stream, side = torch.npu.Stream(), torch.npu.Stream()
    ready = [torch.npu.Event() for _ in range(4)]

    def restore():
        for target, orig in initial:
            target.copy_(orig)

    def baseline():
        # A5 covers the leader's refill with attention. A3 gathers all four layers.
        s.resolved = plan if fast else ordinary
        if fast:
            _call_unified(s, seq_lens=s.lengths, slot_mapping=s.writes, union_rows=s.union_rows, sync=False)
        side.wait_stream(stream)
        with torch.npu.stream(side):
            if not fast:
                native.hisparse_resolve_residency(
                    s.logical,
                    s.hot_table,
                    s.requests,
                    s.states,
                    s.source,
                    s.resident,
                    ends,
                    s.dgi,
                    s.lru,
                    s.physical,
                    s.resolved,
                    s.errors,
                    s.attention,
                    s.counts,
                    s.sh,
                    s.sd,
                    s.sc,
                    None,
                    s.stats,
                    s.host_rows,
                    block,
                    block,
                    block,
                    0,
                    block,
                    s.union_rows,
                    s.attn_cap,
                )
            for i in range(int(fast), 4):
                ops[i].hisparse_gather_compact(hosts[i], hbm[i], s.sh, s.sd, s.sc)
                ready[i].record(side)
        results = []
        for i, cache in enumerate(hbm):
            if i or not fast:
                stream.wait_event(ready[i])
            packed = torch.cat((query, rope), dim=-1)
            kv = cache.view(-1, 1, 656)
            indices = s.attention.unsqueeze(1)
            if fast:
                routes = plan if i == 0 else all_hit
                out = native.npu_fused_sparse_attention_overlap.c8(
                    packed, kv, indices, views[i].unsqueeze(1), routes.unsqueeze(1), ends, key_end, 0.125
                )[0]
            else:
                out = native.npu_kv_quant_sparse_flash_attention_vllm(
                    query=packed,
                    key=kv,
                    value=kv,
                    sparse_indices=indices,
                    scale_value=0.125,
                    sparse_block_size=1,
                    actual_seq_lengths_query=ends,
                    actual_seq_lengths_kv=key_end,
                    layout_query="TND",
                    layout_kv="TND",
                    sparse_mode=0,
                    attention_mode=2,
                    quant_scale_repo_mode=1,
                    tile_size=128,
                    key_quant_mode=2,
                    value_quant_mode=2,
                    rope_head_dim=64,
                    return_softmax_lse=False,
                )
                if isinstance(out, tuple):
                    out = out[0]
            results.append(out)
        return results

    def fused():
        s.resolved = ordinary
        _copy_sfa_resolve(s)
        return [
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

    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graphs, measurements, outputs = {}, {}, {}
        for fn in (baseline, fused):
            for _ in range(3):
                restore()
                fn()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            stack.callback(graph.reset)
            restore()
            with torch.npu.graph(graph, stream=stream):
                result = fn()
            restore()
            graph.replay()
            torch.npu.synchronize()
            outputs[fn] = ([value.cpu() for value in result], s.dgi.cpu(), s.lru.cpu(), s.sc.cpu())
            graphs[fn] = graph
            measurements[fn] = []
        expected, actual = outputs[baseline], outputs[fused]
        for x, y in zip(expected[0], actual[0]):
            torch.testing.assert_close(x, y, rtol=0.01, atol=0.001)
        for x, y in zip(expected[1:], actual[1:]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        union = s.copy_counts.cpu()
        torch.testing.assert_close(union, actual[-1].view(b, q).sum(1).int())
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        for i in range(10 + repeats):
            for fn in (baseline, fused) if i % 2 == 0 else (fused, baseline):
                restore()
                start.record(stream)
                graphs[fn].replay()
                end.record(stream)
                end.synchronize()
                if i >= 10:
                    measurements[fn].append(1000 * start.elapsed_time(end))
    return dict(
        bs=b,
        q=q,
        heads=heads,
        repeats=repeats,
        misses=union.tolist(),
        recorded=current["misses"].tolist(),
        baseline_us=median(measurements[baseline]),
        copy_sfa_us=median(measurements[fused]),
    )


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
