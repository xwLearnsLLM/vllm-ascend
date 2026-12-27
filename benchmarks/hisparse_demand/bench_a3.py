# SPDX-License-Identifier: Apache-2.0
"""Compare A3 QLIH and FindEvict binaries with the same inputs and fixed miss counts.

Run --policy max --reference DIR with the original build first. Use that
directory with --policy pool to check the new AIV scores and copy plans.
"""

import argparse
import runpy
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu

from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

LENGTH = 64000
BLOCK = 128
HOT = 10240
RESERVE = 1536
OFFLOAD = LENGTH - 3 * BLOCK
TOPK = 2048
SENTINEL = 0x1234


def local_rows(q):
    return 1 if q <= 2 else 2


def inputs(queries, layers, misses, policy, seed):
    """Reproduce the sampled window and tie break using logical token IDs on CPU."""
    rng = np.random.default_rng(seed)
    batch = len(queries)
    routes = max(4, max(queries))
    shape = (batch, 32768)
    src = np.zeros(shape, np.int32)
    dst = np.zeros_like(src)
    tags = np.full((batch, HOT), -1, np.int32)
    expected = np.empty_like(tags)
    meta = np.empty((batch, 6), np.int32)
    pages = LENGTH // BLOCK
    source = np.arange(1, batch * pages + 1, dtype=np.int32).reshape(batch, pages)
    inverse = np.full((batch, batch * pages + 1), -1, np.int32)
    scores = rng.integers(0, 4096, (batch, routes, LENGTH), dtype=np.uint16)
    for i, q in enumerate(queries):
        row = batch - 1 - i
        meta[i] = row, HOT, RESERVE, q, LENGTH, OFFLOAD
        inverse[i, source[i]] = np.arange(pages) * BLOCK
        scores[i, q:] = 65535
        tokens = rng.permutation(OFFLOAD)[:HOT]
        free = np.sort(rng.choice(HOT, RESERVE, replace=False))
        dst[i, :misses] = free[:misses]
        src[i, :misses] = tokens[free[:misses]]
        physical = tokens + source[i, 0] * BLOCK
        tags[row] = physical
        tags[row, free] = -1
        expected[row] = physical
        expected[row, free[misses:]] = -1
        order = np.arange(HOT)
        if layers < 3:
            start = ((LENGTH * 0x9E3779B9) & 0xFFFFFFFF) % HOT
            order = (order + start) % HOT
        live = order[expected[row, order] >= 0]
        if layers < 3:
            live = live[: max(256, 2 * misses)]
        if policy == "pool":
            scores[i, 0] = scores[i, : local_rows(q)].max(axis=0)
            scores[i, 1:] = 65535  # detect accidental reads of other rows
            keys = scores[i, 0]
        else:
            keys = scores[i, q - 1] if policy == "last" else scores[i, :q].max(axis=0)
        victims = live[np.lexsort((live, keys[tokens[live]]))[:misses]]
        expected[row, victims] = -1
    counts = np.full(batch, misses, np.int32)
    return (meta, scores, src, dst, counts, source, inverse, tags), expected


def measure(queries, layers, misses, policy, seed):
    tensors, expected = inputs(queries, layers, misses, policy, seed)
    *args, initial = [torch.from_numpy(x).to("npu") for x in tensors]
    tags = initial.clone()
    scratch = torch.empty_like(tags)

    def launch():
        torch.ops._C_ascend.hisparse_find_evict(*args, tags, scratch, RESERVE, layers, BLOCK)

    launch()
    np.testing.assert_array_equal(tags.cpu().numpy(), expected)
    elapsed = time_graph(launch, lambda: tags.copy_(initial))
    np.testing.assert_array_equal(tags.cpu().numpy(), expected)
    return elapsed


def time_graph(launch, reset=lambda: None):
    graph = torch.npu.NPUGraph()
    reset()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        launch()
    for _ in range(5):
        reset()
        graph.replay()
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(41)]
    for start, end in events:
        reset()
        start.record()
        graph.replay()
        end.record()
    torch.npu.synchronize()
    elapsed = median(start.elapsed_time(end) * 1000 for start, end in events)
    graph.reset()
    return elapsed


def check_indexer(path, policy, queries, lengths, scores, outputs, misses):
    """Compare allocated slots, token IDs and exact sortable score bits before/after pooling."""
    keys = scores.cpu().numpy()
    src, dst, sizes, moves, targets, counts = (x.cpu().numpy() for x in outputs)
    np.testing.assert_array_equal(counts, misses)
    fields = dict(src=src, dst=dst, sizes=sizes, moves=moves[:, :misses], targets=targets[:, :misses])
    if policy == "max":
        pooled = np.full_like(keys[:, 0], SENTINEL)
        for i, (q, length) in enumerate(zip(queries, lengths)):
            n = local_rows(q)
            end = length - q + n
            pooled[i, :end] = keys[i, n - 1, :end]
            if n == 2:
                np.maximum(pooled[i, : end - 1], keys[i, 0, : end - 1], out=pooled[i, : end - 1])
            pooled[i, end:length] = 65535
        np.savez(path, pooled=pooled, **fields)
        return
    with np.load(path) as ref:
        for name, values in fields.items():
            np.testing.assert_array_equal(values, ref[name], err_msg=name)
        if policy == "pool":
            np.testing.assert_array_equal(keys[:, 0], ref["pooled"], err_msg="pooled keys")
            np.testing.assert_array_equal(keys[:, 1:], SENTINEL)


def indexer_case(queries, lengths, heads, policy, path, seed, timed=False):
    """Warm the hot buffer from the same TopK, leaving a fixed number of union misses."""
    torch.manual_seed(seed)
    batch, rows = len(queries), sum(queries)
    pages = (max(lengths) + BLOCK - 1) // BLOCK
    pitch = pages * BLOCK
    depth = (max(queries) + 1) * TOPK
    misses = 512
    ends = np.cumsum(queries)
    table = torch.arange(batch * pages, dtype=torch.int32).view(batch, pages)
    query = torch.randint(-25, 26, (rows, heads, 128), dtype=torch.int8)
    key = torch.randint(-25, 26, (batch * pages, BLOCK, 1, 128), dtype=torch.int8)
    weights = torch.randn(rows, heads).to(torch.bfloat16)
    qs = torch.rand(rows, heads).half()
    ks = torch.rand(batch * pages, BLOCK, 1).half()
    offload = [(n // BLOCK - 2) * BLOCK for n in lengths]
    meta = np.array([[i, depth, depth, q, lengths[i], offload[i]] for i, q in enumerate(queries)], np.int32)
    slots = np.full((batch, pitch), -1, np.int16)
    for i, n in enumerate(offload):
        slots[i, :n] = -2
    empty = torch.arange(depth, dtype=torch.int32).repeat(batch, 1)
    scores = torch.from_numpy(np.full((batch, max(4, max(queries)), pitch), SENTINEL, np.uint16)).to("npu")
    args = [x.to("npu") for x in (weights, qs, query, ks, key, table)]
    args.extend(torch.tensor(data, device="npu", dtype=torch.int32) for data in (ends, lengths, [batch]))
    hot, free, info = torch.from_numpy(slots).to("npu"), empty.to("npu"), torch.from_numpy(meta).to("npu")
    shapes = [(rows, 1, TOPK), (rows, 1, TOPK), (rows,), (batch, 32768), (batch, 32768), (batch,)]
    outputs = [torch.empty(shape, device="npu", dtype=torch.int32) for shape in shapes]

    def launch():
        torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_hit(*args, hot, free, info, scores, *outputs)

    launch()
    selected = outputs[0].cpu().numpy()
    for i, end in enumerate(ends):
        tokens = np.unique(selected[end - queries[i] : end])
        keep = tokens[tokens < offload[i]][misses:]
        slots[i, keep] = np.arange(depth - len(keep), depth)
        meta[i, 2] = min(RESERVE, depth - len(keep))
    hot.copy_(torch.from_numpy(slots))
    info.copy_(torch.from_numpy(meta))
    launch()
    elapsed = time_graph(launch) if timed else None
    check_indexer(path, policy, queries, lengths, scores, outputs, misses)
    return elapsed


def benchmark_indexer(policy, reference):
    if policy == "max":
        reference.mkdir(parents=True, exist_ok=True)
    queries = list(range(1, 15))
    for heads in (1, 7, 16, 32, 33, 64):
        # Cross a 2048-wide tile at the last visible token and immediately after it.
        lengths = [8192 + q - local_rows(q) + (heads % 2) for q in queries]
        indexer_case(queries, lengths, heads, policy, reference / f"mixed_{heads}.npz", 7)
        print(f"QLIH mixed Q1-14 H{heads} passed", flush=True)
    for batch in (6, 15):
        times = []
        for seed in (101, 102, 103):
            path = reference / f"bs{batch}_{seed}.npz"
            times.append(indexer_case([4] * batch, [LENGTH] * batch, 32, policy, path, seed, timed=True))
        print("QLIH", batch, "MTP3 H32 Miss512 median_us", round(median(times), 3), flush=True)


def measure_prepare(batch, active, length, block=128):
    """Replay steady, fragmented hot entries with a resident suffix and verify all live slot maps."""
    pages = (length + block - 1) // block
    pages_off = pages - 3
    pitch = pages * block
    rng = np.random.default_rng(101)
    source = np.arange(1, batch * pages + 1, dtype=np.int32).reshape(batch, pages)
    resident = source.copy()
    resident[:active, :pages_off] = 0
    hot = np.arange(1, batch * (HOT // block) + 1, dtype=np.int32).reshape(batch, -1)
    ids = np.arange(batch, dtype=np.int32)
    starts = np.arange(batch + 1, dtype=np.int32) * 4
    lengths = np.full(batch, length, dtype=np.int32)
    data = (starts, np.repeat(ids, 4), lengths, ids, source, resident, hot)
    args = [torch.from_numpy(x).npu() for x in data]

    def buf(*shape, value=-1, dtype=torch.int32):
        return torch.full(shape, value, dtype=dtype, device="npu")

    history = (buf(batch + 1, HOT // block), buf(batch + 1), buf(batch + 1))
    tables, valid, ends = buf(3, batch, pages), buf(1), buf(batch)
    tags, inverse = buf(batch, HOT), buf(batch, max(7769, batch * pages + 1))
    slots, free, meta = buf(batch, pitch, value=-9, dtype=torch.int16), buf(batch, HOT), buf(batch, 6)

    def launch():
        torch.ops._C_ascend.hisparse_prepare_plan(
            *args, *history, tables, valid, ends, tags, inverse, slots, free, meta, 1, block, 0
        )

    launch()
    initial = np.full((batch, HOT), -1, dtype=np.int32)
    expected = np.full((active, pitch), -1, dtype=np.int16)
    expected[:, length:] = -9
    holes = []
    for i in range(active):
        live = np.sort(rng.choice(HOT, HOT - RESERVE, replace=False))
        tokens = rng.choice(pages_off * block, live.size, replace=False)
        initial[i, live] = tokens + source[i, 0] * block
        expected[i, : pages_off * block] = -2
        expected[i, tokens] = live
        holes.append(np.flatnonzero(initial[i] < 0))
    tags.copy_(torch.from_numpy(initial))
    elapsed = time_graph(launch)
    np.testing.assert_array_equal(valid.cpu().numpy(), [batch])
    np.testing.assert_array_equal(ends.cpu().numpy(), starts[1:])
    np.testing.assert_array_equal(tags.cpu().numpy(), initial)
    np.testing.assert_array_equal(slots[:active].cpu().numpy(), expected)
    np.testing.assert_array_equal(free[:active, :RESERVE].cpu().numpy(), np.array(holes))
    np.testing.assert_array_equal(meta[:, 5].cpu().numpy(), np.where(ids < active, pages_off * block, 0))
    np.testing.assert_array_equal(tables[0].cpu().numpy(), source)
    np.testing.assert_array_equal(tables[1].cpu().numpy(), resident)
    np.testing.assert_array_equal(tables[2, :active, : hot.shape[1]].cpu().numpy(), hot[:active])
    np.testing.assert_array_equal(tables[2, active:].cpu().numpy(), 0)
    np.testing.assert_array_equal(inverse[0, 1 : pages_off + 1].cpu().numpy(), np.arange(pages_off) * block)
    return elapsed


def benchmark_prepare():
    print("prepare batch active length block median_us", flush=True)
    for length in (64000, 128000, 256000, 1024000):
        for batch in (1, 2, 4, 6, 8, 15, 16, 32) if length == 64000 else (6, 15):
            occupancy = {batch, max(1, batch - 4)}
            if batch == 15:
                occupancy.add(13)
            for active in sorted(occupancy):
                us = measure_prepare(batch, active, length)
                print("prepare", batch, active, length, BLOCK, round(us, 3), flush=True)
    for block in (64, 128, 256):
        us = measure_prepare(15, 12, LENGTH - 1, block)
        print("prepare", 15, 12, LENGTH - 1, block, round(us, 3), flush=True)


def benchmark_copy(capture):
    """Replay both sides of the per-request gate with the CopySFA test oracle."""
    root = Path.cwd()
    suite = Path(__file__).resolve().parents[2] / "tests/e2e/nightly/single_node/ops/singlecard_ops"
    fixture = runpy.run_path(str(suite / "test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py"))
    opts = dict(batch=15, heads=32, page=128, routes=4, source_len=96000, cache=HOT, kv_encoding="int8")
    make_case = fixture["make_case"]
    base = make_case(**opts, union=0)
    runner = fixture["DeviceCase"](base, torch.device("npu:0"), padded=False)
    runner.call()
    torch.npu.synchronize()
    vendor = root / "vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
    paths = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/custom_transformer/op_api/lib/libcust_opapi.so")
    }
    if paths != {vendor.resolve()}:
        raise RuntimeError(f"Unexpected custom_transformer libraries: {paths}")
    if capture:
        with np.load(capture, allow_pickle=False) as data:
            counts = data["last_row_miss"].reshape(-1, 15, 4)
            ids = data["last_top"].reshape(-1, 15, 4, 2048)
            unions = data["miss_counts"][-1]
            for group, union in enumerate(unions):
                selected = []
                for row, sizes in enumerate(counts[group]):
                    mask = np.arange(2048) < sizes[:, None]
                    tokens, inverse = np.unique(ids[group, row][mask], return_inverse=True)
                    assert len(tokens) == union[row]
                    selected.append([torch.from_numpy(a) for a in np.split(inverse, sizes.cumsum()[:-1])])
                case = make_case(**opts, union=union.tolist(), captured_misses=selected, dram_data=base.dram)
                runner.load(case, reload_dram=False)
                elapsed = median(time_graph(runner.call, runner.reset) for _ in range(3))
                runner.verify(case.golden())
                print("replay", group, union.max(), counts[group].max(), round(elapsed, 3), flush=True)
        return
    for peak in (0, 511, 512, 513, 768, 1023, 1024, 1025):
        for mixed in (False, True):
            union = [peak] + [min(192, peak)] * 12 + [0, 0] if mixed else peak
            per_query = None if mixed else fixture["default_query_miss"](peak)
            case = make_case(**opts, union=union, per_query=per_query, dram_data=base.dram)
            runner.load(case, reload_dram=False)
            elapsed = time_graph(runner.call, runner.reset)
            runner.verify(case.golden())
            print("copy", "mixed" if mixed else "uniform", peak, round(elapsed, 3), flush=True)
    case = make_case(**opts, union=768, dtype=torch.float16, dram_data=base.dram)
    fp16 = fixture["DeviceCase"](case, torch.device("npu:0"), padded=True)
    time_graph(fp16.call, fp16.reset)
    fp16.verify(case.golden())
    print("FP16 padded replay verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, choices=("last", "max", "pool"), help="Policy of the loaded binary")
    parser.add_argument("--reference", type=Path, help="Also compare QLIH with outputs from the full-query binary")
    ops = parser.add_mutually_exclusive_group()
    ops.add_argument("--prepare", action="store_true", help="Check and time PreparePlan only")
    ops.add_argument("--copy", action="store_true", help="Check and time CopySFA only")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    policy = args.policy
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch_npu.npu.set_device(0)
    check_ascend_device_type()
    if not enable_custom_op():
        raise RuntimeError("Failed to load vllm-ascend custom operators")
    print(torch.npu.get_device_name(0), policy)
    if args.prepare:
        benchmark_prepare()
        return
    if args.copy:
        benchmark_copy(args.capture)
        return
    if args.reference:
        benchmark_indexer(policy, args.reference)
    for layers in (1, 4):
        measure(list(range(1, 15)), layers, 256, policy, 100)
    print("mixed Q1-14 passed")
    print("batch layers misses median_us")
    for batch in (6, 15):
        for layers in (1, 4):
            for misses in (0, 256, 512, 1024):
                times = [measure([4] * batch, layers, misses, policy, seed) for seed in (101, 102, 103)]
                print(batch, layers, misses, round(median(times), 3), flush=True)


if __name__ == "__main__":
    main()
