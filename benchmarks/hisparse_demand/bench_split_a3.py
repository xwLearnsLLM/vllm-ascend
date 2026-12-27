# SPDX-License-Identifier: Apache-2.0
"""Time A3 small-route union allocation and replay real DP0 source runs."""

import argparse
import runpy
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu

from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

BLOCK = 128
HOT = 10240
RESERVE = 1536
TOPK = 2048
SENTINEL = 0x1234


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


def indexer_case(queries, lengths, heads, path, seed, misses, record, active, rounds, duplicate=False, low_hits=False):
    """Warm the hot buffer from the same TopK, leaving a fixed number of union misses."""
    torch.manual_seed(seed)
    batch, rows = len(queries), sum(queries)
    pages = (max(lengths) + BLOCK - 1) // BLOCK
    pitch = pages * BLOCK
    depth = (max(queries) + 1) * TOPK
    rng = np.random.default_rng(seed)
    ends = np.cumsum(queries)
    table = torch.arange(batch * pages, dtype=torch.int32).view(batch, pages)
    if batch > 1:
        table = table.flatten()[torch.randperm(batch * pages)].view(batch, pages)
    query = torch.randint(-25, 26, (rows, heads, 128), dtype=torch.int8)
    key = torch.randint(-25, 26, (batch * pages, BLOCK, 1, 128), dtype=torch.int8)
    weights = torch.randn(rows, heads).to(torch.bfloat16)
    qs = torch.rand(rows, heads).half()
    ks = torch.rand(batch * pages, BLOCK, 1).half()
    if duplicate:
        for x in query, weights, qs:
            x[:] = x[::4].repeat_interleave(4, 0)
    offload = [(n // BLOCK - 2) * BLOCK for n in lengths]
    offload[active:] = [0] * (batch - active)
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
    outputs = [torch.zeros(shape, device="npu", dtype=torch.int32) for shape in shapes]

    def launch():
        torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_hit(*args, hot, free, info, scores, *outputs)

    launch()
    selected = outputs[0].cpu().numpy()
    for i, end in enumerate(ends[:active]):
        tokens = np.unique(selected[end - queries[i] : end])
        tokens = tokens[(tokens >= 0) & (tokens < offload[i])]
        assert len(tokens) >= misses[i]
        keep = rng.permutation(tokens)[misses[i] :]
        perm = np.roll(np.arange(depth), RESERVE) if low_hits else rng.permutation(depth)
        slots[i, keep] = perm[RESERVE : RESERVE + len(keep)]
        empty[i, :RESERVE] = torch.from_numpy(np.sort(perm[:RESERVE]))
        meta[i, 2] = RESERVE
    hot.copy_(torch.from_numpy(slots))
    info.copy_(torch.from_numpy(meta))
    free.copy_(empty)
    launch()
    elapsed = median(time_graph(launch) for _ in range(rounds))
    src, dst, sizes, moves, targets, counts = (x.cpu().numpy() for x in outputs)
    if not np.array_equal(counts, misses):
        for i in np.flatnonzero(counts != misses)[:3]:
            end = ends[i]
            ids = src[end - queries[i] : end, 0]
            want = np.unique(ids[slots[i, ids] == -2])
            got = moves[i, : max(0, counts[i])]
            bad = np.flatnonzero(np.diff(got.astype(np.int64)) <= 0)
            print(
                "bad",
                path.stem,
                i,
                queries[i],
                sizes[end - queries[i] : end],
                counts[i],
                misses[i],
                "extra",
                np.setdiff1d(got, want)[:8],
                "missing",
                np.setdiff1d(want, got)[:8],
                "inversions",
                bad[:5],
                [got[max(0, j - 2) : j + 4].tolist() for j in bad[:3]],
                "tail",
                got[-6:],
                flush=True,
            )
    np.testing.assert_array_equal(counts, misses)
    mask = np.arange(moves.shape[1])[None, :] < counts[:, None]
    fields = dict(src=src, dst=dst, sizes=sizes, moves=moves[mask], targets=targets[mask], scores=scores.cpu().numpy())
    for i, end in enumerate(ends[:active]):
        count = counts[i]
        ids = src[end - queries[i] : end, 0]
        hit = slots[i, ids]
        hits = np.unique(hit[hit >= 0])
        reserve = empty[i, : min(count, RESERVE)].numpy()
        take = np.setdiff1d(np.arange(depth), np.concatenate((reserve, hits)))[: max(0, count - RESERVE)]
        if low_hits and queries[i] == 14:
            assert take.size and take[0] >= 8192 and sizes[end - 14 : end].sum() <= 4096
        np.testing.assert_array_equal(targets[i, :count], np.concatenate((reserve, take)))
        np.testing.assert_array_equal(moves[i, :count], np.unique(ids[hit == -2]))
        slots[i, moves[i, :count]] = targets[i, :count]
        np.testing.assert_array_equal(dst[end - queries[i] : end, 0], slots[i, ids])
    if record is None:
        return
    if record:
        np.savez(path, **fields)
    else:
        with np.load(path) as ref:
            for name, values in fields.items():
                np.testing.assert_array_equal(values, ref[name], err_msg=name)
    print(
        "index",
        path.stem,
        max(misses),
        max(sum(sizes[i - q : i]) for i, q in zip(ends, queries)),
        round(elapsed, 3),
        flush=True,
    )


def run_indexer(args):
    ref = args.reference
    ref.mkdir(parents=True, exist_ok=True)
    with np.load(args.capture) as data:
        groups = data["miss_counts"][-1]
    for g in (0, 4, 7, 8, 9, 11, 17, 20, 21):
        misses = sorted(groups[g].tolist(), reverse=True)
        assert misses[-1] == 0
        indexer_case([4] * 15, [97408] * 15, 32, ref / f"group{g}.npz", 101, misses, args.record, 14, 3)
    for m in (512, 1536, 1537, 2051, 3200, 4608):
        misses = [m] + [min(512, m)] * 13 + [0]
        indexer_case([4] * 15, [97408] * 15, 32, ref / f"peak{m}.npz", 101, misses, args.record, 14, 3)
    queries = list(range(1, 15))
    for h in (7, 32):
        indexer_case(queries, [32769 + i for i in queries], h, ref / f"wide{h}.npz", 7, [1590] * 14, args.record, 14, 1)


def stress():
    failures = 0
    count = 0
    rng = np.random.default_rng(106)
    for step in range(46):
        duplicate = step % 2 == 1
        seed = 101 + step
        h = (32, 32, 8, 16, 64, 7)[step % 6]
        misses = rng.integers(0, 1920 if duplicate else 4901, 15).tolist()
        if step == 0:
            misses = [3200] + [512] * 13 + [0]
        elif step in (1, 3):
            misses = [1, 31, 32, 33, 127, 128, 255, 256, 511, 512, 513, 1023, 1024, 1025, 1537]
        elif step % 4 == 2:
            misses = [0, 1, 2, 3, 7, 15, 127, 256, 512, 1024, 1536, 1537, 2000, 3000, 3900]
        elif step % 4 == 3:
            misses = rng.integers(840, 1070, 15).tolist()
        try:
            indexer_case(
                [4] * 15,
                [97408 if step < 2 else 65311] * 15,
                h,
                Path(f"sample{step}"),
                seed,
                misses,
                None,
                14 if step == 0 else 15,
                1,
                duplicate,
            )
            count += 1
        except AssertionError as exc:
            print("failed", step, str(exc)[:160], flush=True)
            failures += 1
    for h in (7, 32):
        for seed in (101, 107, 113):
            qs = list(range(1, 15))
            indexer_case(qs, [97536] * 14, h, Path("wide"), seed, [1590] * 14, None, 14, 1, low_hits=True)
            count += 1
    print("results", count, "passed", failures, "failed", flush=True)
    assert failures == 0


def benchmark_copy(capture):
    """Replay both sides of the per-request gate with the CopySFA test oracle."""
    root = Path.cwd()
    suite = Path(__file__).resolve().parents[2] / "tests/e2e/nightly/single_node/ops/singlecard_ops"
    fixture = runpy.run_path(str(suite / "test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py"))
    opts = dict(
        batch=15, heads=32, page=128, routes=4, source_len=98304, resident_tokens=0, cache=HOT, kv_encoding="int8"
    )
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
                    routes = [torch.from_numpy(a) for a in np.split(inverse, sizes.cumsum()[:-1])]
                    selected.append((torch.from_numpy(tokens).long(), routes))
                case = make_case(**opts, union=union.tolist(), captured=selected, dram_data=base.dram)
                runner.load(case, reload_dram=False)
                elapsed = median(time_graph(runner.call, runner.reset) for _ in range(3))
                runner.verify(case.golden())
                print("replay", group, union.max(), counts[group].max(), round(elapsed, 3), flush=True)
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("index", "copy", "stress"))
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch_npu.npu.set_device(0)
    check_ascend_device_type()
    if not enable_custom_op():
        raise RuntimeError("Failed to load vllm-ascend custom operators")
    print(torch.npu.get_device_name(0), args.op)
    if args.op == "stress":
        stress()
    elif args.op == "index":
        run_indexer(args)
    else:
        benchmark_copy(args.capture)


if __name__ == "__main__":
    main()
