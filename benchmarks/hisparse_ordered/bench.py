# SPDX-License-Identifier: Apache-2.0
"""Compare FP8 QLI and synthetic steady HiSparse plans on one Ascend 950."""

import argparse
import csv
import hashlib
import json
import math
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu
from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

K = 2048
PAGE = 128
HEADS = 32
TAG = 1 << 30
NULL = -(1 << 31)
BUILD = Path(__file__).resolve().parents[2] / "build" / "ordered"


def device(data, dtype=torch.int32):
    return torch.as_tensor(data, dtype=dtype).to("npu").contiguous()


def buf(*shape, dtype=torch.int32):
    return torch.empty(shape, dtype=dtype, device="npu")


def quantize(*shape):
    x = torch.randn(*shape, device="npu", dtype=torch.bfloat16)
    values, scales = torch_npu.npu_dynamic_quant(x, dst_type=torch.float8_e4m3fn)
    return values.view(*shape), scales.view(*shape[:-1]).float()


def cpu(t):
    return t.cpu().numpy()


def check_members(ref, got, name):
    if not np.array_equal(np.sort(ref, axis=1), np.sort(got, axis=1)):
        bad = np.flatnonzero((np.sort(ref, axis=1) != np.sort(got, axis=1)).any(axis=1))
        i = bad[0]
        raise AssertionError(f"{name} row={i} difference={np.setxor1d(ref[i], got[i])[:20]} rows={len(bad)}")


class Inputs:
    def __init__(self, batch, q, length, hot, seed):
        self.b, self.q, self.t = batch, q, batch * q
        self.length, self.hot = length, hot
        # Keep the last page resident. The last q tokens use live write slots.
        self.blocks = (length + PAGE - 1) // PAGE
        self.offload = (self.blocks - 1) * PAGE
        assert length - self.offload >= q and self.offload > hot + K
        torch.manual_seed(seed)
        self.query, self.qs = quantize(self.t, HEADS, 128)
        self.key, self.ks = quantize(batch * self.blocks, PAGE, 1, 128)
        self.w = torch.randn(self.t, HEADS, dtype=torch.bfloat16, device="npu")
        self.starts = device(np.arange(batch + 1) * q)
        self.seq = device([length] * batch)
        pages = np.arange(batch * self.blocks).reshape(batch, -1)
        self.table = device(pages)
        self.host = device(pages + 1)
        self.states = device(np.arange(batch))
        resident = np.zeros_like(pages)
        resident[:, -1] = np.arange(1, batch + 1)
        self.resident = device(resident)
        self.hot_base = batch + 1
        self.hot_table = device(np.arange(batch * (hot // PAGE)).reshape(batch, -1) + self.hot_base)
        self.hot_rows = self.hot_base * PAGE + batch * hot
        self.seed = seed

    def indexers(self):
        args = dict(
            topk=K,
            quant_mode=1,
            cu_seqlens_q=self.starts,
            seqused_k=self.seq,
            max_seqlen_q=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )
        native = quant_lightning_indexer_metadata(
            **args, max_seqlen_k=-1, num_heads_q=HEADS, num_heads_k=1, head_dim=128, batch_size=self.b
        )
        plugin = torch.ops.hisparse_bench.schedule(self.starts, self.seq, HEADS)
        fp32 = self.w.float()
        cann = partial(
            quant_lightning_indexer,
            **args,
            metadata=native,
            query=self.query,
            key=self.key,
            weights=fp32,
            query_dequant_scale=self.qs,
            key_dequant_scale=self.ks,
            block_table=self.table,
            return_value=0,
        )

        def make(weights, mode):
            return partial(
                torch.ops.hisparse_bench.indexer,
                self.query,
                self.key,
                weights,
                self.qs,
                self.ks,
                self.starts,
                self.seq,
                self.table,
                plugin,
                mode,
            )

        return {"cann": cann, "plain": make(fp32, 3), "ordered": make(self.w, 4)}


def selections(x, calls):
    native = calls["cann"]()
    native = cpu(native if isinstance(native, torch.Tensor) else native[0]).reshape(x.t, K)
    plain = cpu(calls["plain"]()).reshape(x.t, K)
    tagged = calls["ordered"]().reshape(x.t, K)
    raw = cpu(tagged)
    logical = raw & (TAG - 1)
    assert np.all(np.diff(logical, axis=1) > 0) and np.all(raw >= 0)
    causal = x.length - x.q + 1 + np.arange(x.t) % x.q
    assert np.all(logical[:, -1] < causal)
    perm = np.argsort(raw >= TAG, axis=1, kind="stable")
    restored = np.take_along_axis(logical, perm, axis=1)
    check_members(native, plain, "CANN vs plugin")
    np.testing.assert_array_equal(restored, plain, err_msg="ordered GT/EQ restoration")
    return tagged, logical, perm


def hot_state(x, logical, miss):
    """Derive a common full cache from actual TopK, withholding exactly miss tokens per request."""
    rng = np.random.default_rng(x.seed + 991)
    slots = np.empty((x.b, x.hot), dtype=np.int32)
    misses = []
    for r, rows in enumerate(logical.reshape(x.b, x.q, K)):
        selected = np.unique(rows[rows < x.offload])
        if len(selected) < miss or len(selected) - miss > x.hot:
            raise ValueError(f"Cannot fit {len(selected)} selected tokens with {miss} misses into {x.hot} slots")
        other = np.ones(x.offload, dtype=bool)
        other[selected] = False
        rng.shuffle(selected)
        misses.append(np.sort(selected[:miss]))
        hit = selected[miss:]
        slots[r, : len(hit)] = hit
        slots[r, len(hit) :] = rng.choice(np.flatnonzero(other), x.hot - len(hit), replace=False)
        rng.shuffle(slots[r])
    return slots, np.stack(misses)


class Hit:
    """Run the full QLIH kernel with a seeded candidate list and prior usage bitmap, without launching FE."""

    def __init__(self, x, slots):
        b, t, c = x.b, x.t, x.hot
        forward = np.full((b, x.blocks * PAGE), NULL, np.int32)
        forward[np.arange(b)[:, None], slots] = np.arange(c)
        self.forward = forward
        # The oldest 1024 slots are candidates. The newest 2048 simulate prior use.
        previous = np.zeros((b, c // 32), np.int32)
        previous[:, -K // 32 :] = -1
        self.bits = device(previous)
        self.old = self.bits.clone()
        self.src, self.dst, self.row_counts = buf(t, 1, K), buf(t, 1, K), buf(t)
        self.copy, self.victims, self.counts = buf(b, 32768), buf(b, 32768), buf(b)
        self.snapshot = buf(b, 8)
        self.scores = buf(b, 4, x.blocks * PAGE, dtype=torch.uint16)
        self.op = partial(
            torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_hit,
            x.w,
            x.qs,
            x.query,
            x.ks,
            x.key,
            x.table,
            PAGE,
            0,
            x.resident,
            x.hot_table,
            x.starts[1:],
            x.seq,
            device([b]),
            device([0] * b),
            x.states,
            device(forward),
            device([1] * b),
            device([[1, 1, c, 0]] * b),
            device(np.tile(np.arange(1024), (b, 1))),
            device([1024] * b),
            self.bits,
            self.scores,
            self.snapshot,
            self.src,
            self.dst,
            self.row_counts,
            self.copy,
            self.victims,
            self.counts,
            device(slots),
        )

    def __call__(self):
        self.bits.copy_(self.old)
        self.op()

    def check(self, x, logical, misses):
        src, dst = cpu(self.src).reshape(x.t, K), cpu(self.dst).reshape(x.t, K)
        check_members(logical, src, "QLIH")
        np.testing.assert_array_equal(cpu(self.snapshot)[:, 0], 5)
        np.testing.assert_array_equal(cpu(self.counts), misses.shape[1])
        protected = np.unpackbits(cpu(self.bits).view(np.uint8), axis=1, bitorder="little")
        table = self.forward.copy()
        m = misses.shape[1]
        moves, victims = cpu(self.copy)[:, :m], cpu(self.victims)[:, :m]
        np.testing.assert_array_equal(np.sort(moves, axis=1), misses)
        assert np.all((victims >= 0) & (victims < x.hot))
        table[np.arange(x.b)[:, None], moves] = victims
        for r in range(x.b):
            span = slice(r * x.q, (r + 1) * x.q)
            tokens = src[span]
            selected = np.unique(tokens[tokens < x.offload])
            assert len(np.unique(table[r, selected])) == len(selected)
            np.testing.assert_array_equal(np.flatnonzero(protected[r]), np.sort(table[r, selected]))
            np.testing.assert_array_equal(dst[span], np.where(tokens < x.offload, table[r, tokens], -1))
            is_miss = np.isin(tokens, misses[r])
            counts = is_miss.sum(axis=1)
            np.testing.assert_array_equal(cpu(self.row_counts)[span], counts)
            np.testing.assert_array_equal(is_miss, np.arange(K) < counts[:, None])
            for row, n in zip(tokens, counts):
                assert np.all(np.diff(row[:n]) > 0), "Unsorted QLIH miss prefix"


class Resolve:
    """Measure only the ordered packed C8 planner, including its overlap mask and follower swaps."""

    def __init__(self, x, tagged, slots):
        b, t, c = x.b, x.t, x.hot
        tags = device(slots + (np.arange(b)[:, None] * x.blocks + 1) * PAGE)
        shadow = device(slots)
        lru = device(np.tile(np.arange(c), (b, 1)), torch.int16)
        self.saved = [(a, a.clone()) for a in (tags, shadow, lru)]
        self.shadow, self.tags = shadow, tags
        self.physical, self.attn = buf(t, K), buf(t, K)
        self.src, self.dst, self.counts = buf(t, K), buf(t, K), buf(t)
        self.stats, self.plan = buf(2, dtype=torch.int64), buf(t, K + 8)
        self.team = 4 if 4 * b <= torch.npu.get_device_properties(0).vector_core_num else 2
        req = np.arange(t) // x.q
        write = (1 + req) * PAGE + (x.length - x.q + np.arange(t) % x.q) % PAGE
        self.op = partial(
            torch.ops.hisparse_bench.ordered_resolve,
            tagged,
            x.starts,
            x.states,
            x.host,
            x.resident,
            x.hot_table,
            device([t]),
            x.seq,
            device(write, torch.int64),
            device(req),
            tags,
            shadow,
            lru,
            self.physical,
            self.attn,
            self.src,
            self.dst,
            self.counts,
            self.stats,
            (1 + b * x.blocks) * PAGE,
            x.hot_rows,
            PAGE,
            b,
            buf(b * self.team * (16 + 2 * (c // 32))),
            self.team,
            self.plan,
        )

    def __call__(self):
        for live, saved in self.saved:
            live.copy_(saved)
        self.stats.zero_()
        self.op()

    def check(self, x, logical, perm, misses):
        m = misses.shape[1]
        np.testing.assert_array_equal(cpu(self.counts).reshape(x.b, x.q).sum(axis=1), m)
        assert int(cpu(self.stats)[1]) == x.b * m
        physical, attn, plan = cpu(self.physical), cpu(self.attn), cpu(self.plan)
        np.testing.assert_array_equal(attn, np.take_along_axis(physical, perm, axis=1))
        mask = (plan[:, :K] != -1).reshape(x.t, 64, 32).any(axis=2)
        words = np.packbits(mask, axis=1, bitorder="little").view(np.int32)
        np.testing.assert_array_equal(plan[:, K : K + 2], words)
        np.testing.assert_array_equal(plan[:, K + 2 :], 0)
        swaps = cpu(self.src).reshape(x.b, -1)[:, :m]
        dest = cpu(self.dst).reshape(x.b, -1)[:, :m]
        tag, shadow = cpu(self.tags), cpu(self.shadow)
        for r in range(x.b):
            span = slice(r * x.q, (r + 1) * x.q)
            base, host = x.hot_base * PAGE + r * x.hot, (r * x.blocks + 1) * PAGE
            np.testing.assert_array_equal(np.sort(swaps[r] - host), misses[r])
            assert len(np.unique(dest[r])) == m and np.all((dest[r] >= base) & (dest[r] < base + x.hot))
            np.testing.assert_array_equal(tag[r, dest[r] - base], swaps[r])
            ids, addr = logical[span], physical[span]
            hot = ids < x.offload
            assert np.all((addr[hot] >= base) & (addr[hot] < base + x.hot))
            np.testing.assert_array_equal(shadow[r, addr[hot] - base], ids[hot])
            np.testing.assert_array_equal(addr[~hot], (r + 1) * PAGE + ids[~hot] % PAGE)
            restored = np.take_along_axis(ids, perm[span], axis=1)
            route = plan[span, :K]
            required = np.isin(restored, misses[r])
            np.testing.assert_array_equal(route != -1, required)
            np.testing.assert_array_equal(np.sort(route[route >= 0] - host), misses[r])
            rows = np.where(route >= 0, route, -2 - route)
            np.testing.assert_array_equal(rows[required], restored[required] + host)


class Case:
    def __init__(self, x, miss):
        self.x = x
        self.calls = x.indexers()
        tagged, self.logical, self.perm = selections(x, self.calls)
        slots, self.misses = hot_state(x, self.logical, miss)
        self.hit = Hit(x, slots)
        self.resolve = Resolve(x, tagged, slots)
        self.calls.update(qlih=self.hit, resolve=self.resolve)
        self.desc = dict(
            bs=x.b,
            q=x.q,
            length=x.length,
            hot=x.hot,
            miss=miss,
            seed=x.seed,
            cores=self.resolve.team,
            offload=x.offload,
            mean_union=round(
                float(np.mean([np.unique(row[row < x.offload]).size for row in self.logical.reshape(x.b, x.q, K)])), 2
            ),
        )
        self.hit()
        self.resolve()
        self.check()
        print("CHECK", json.dumps(self.desc))

    def check(self):
        self.hit.check(self.x, self.logical, self.misses)
        self.resolve.check(self.x, self.logical, self.perm, self.misses)

    def run(self, iters, rotations):
        for _ in range(rotations):
            for order in (self.calls, reversed(self.calls)):
                for name in order:
                    op = self.calls[name]
                    for _ in range(iters):
                        op()


def tasks(path):
    records = []
    with path.open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            name = row["Name"].lower().replace("_", "")
            if "metadata" in name:
                continue
            if "hisparseorderedresolve" in name:
                kind = "resolve"
            elif "lightningindexerhit" in name:
                kind = "qlih"
            elif "quantlightningindexer" in name:
                kind = "indexer"
            else:
                continue
            records.append((float(row["Start Time(us)"]), kind, float(row["Duration(us)"]), row["Name"]))
    return [r for r in sorted(records, key=lambda r: r[0])]


def summarize(cases, directory, iters, rotations):
    files = list(directory.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one kernel_details.csv, found {files}")
    rows = tasks(files[0])
    expected = sum(len(case.calls) for case in cases) * 2 * rotations * iters
    print("TASKS", len(rows), "expected", expected, "names", sorted({r[3] for r in rows})[:12])
    if len(rows) != expected:
        raise ValueError("Profiler dropped or added device tasks")
    offset = 0
    results = []
    for case in cases:
        samples = {name: [] for name in case.calls}
        cycles = []
        for _ in range(rotations):
            for order in (case.calls, reversed(case.calls)):
                times = {}
                for name in order:
                    chunk = rows[offset : offset + iters]
                    kind = "qlih" if name.startswith("qlih") else "resolve" if name == "resolve" else "indexer"
                    if not all(k == kind and 0 < t < math.inf for _, k, t, _ in chunk):
                        raise ValueError(f"Unexpected {name} tasks at offset {offset}: {chunk[:2]}")
                    offset += iters
                    us = [t for _, _, t, _ in chunk]
                    samples[name].extend(us)
                    times[name] = median(us)
                cycles.append(times)
        values = {k: round(median(v), 4) for k, v in samples.items()}
        record = dict(**case.desc, n=iters * rotations * 2, us=values)
        print("RESULT", json.dumps(record))
        results.append(dict(**record, samples=samples, cycles=cycles))
    (directory / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (directory / "summary.csv").open("w", newline="") as f:
        for n, r in enumerate(results):
            row = {k: v for k, v in r.items() if k not in ("cycles", "us", "samples")}
            row.update(r["us"])
            if not n:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def profile(cases, args):
    def run(iters, rotations):
        for c in cases:
            c.run(iters, rotations)
        torch.npu.synchronize()

    run(4, 1)
    p = torch_npu.profiler
    with p.profile(
        activities=[p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=0, warmup=1, active=1, repeat=1),
        on_trace_ready=p.tensorboard_trace_handler(str(args.output.resolve())),
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        run(1, 1)
        prof.step()
        run(args.iters, args.rotations)
        prof.step()
    for c in cases:
        c.check()
    summarize(cases, args.output, args.iters, args.rotations)


def check_plan_edges(case):
    """Check plan validity and stable slot assignments outside profiling."""
    x, hit = case.x, case.hit
    args = hit.op.args
    cand, count = args[18:20]
    assert cand.shape == (x.b, 1024)
    old = cand.clone()
    digest = hashlib.sha256()
    m = case.desc["miss"]

    def check_order():
        # FE order, then circular order over slots unused in the previous
        # step, then the remaining slots. Check the mapping as well as its set.
        starts = cpu(args[17])[:, 3]
        previous = np.unpackbits(cpu(hit.old).view(np.uint8), axis=1, bitorder="little")
        choices, sizes = cpu(cand), cpu(count)
        np.testing.assert_array_equal(cpu(hit.copy)[:, :m], case.misses)
        victims = cpu(hit.victims)[:, :m]
        for r, tokens in enumerate(case.logical.reshape(x.b, -1)):
            occupied = np.zeros(x.hot, dtype=bool)
            mapped = hit.forward[r, tokens[tokens < x.offload]]
            occupied[mapped[mapped >= 0]] = True
            take = choices[r, : sizes[r]]
            take = take[(take >= 0) & (take < x.hot)]
            take = take[np.sort(np.unique(take, return_index=True)[1])]
            take = take[~occupied[take]]
            occupied[take] = True
            ring = (int(starts[r]) + np.arange(x.hot)) % x.hot
            ring = ring[~occupied[ring]]
            expect = np.concatenate([take, ring[previous[r, ring] == 0], ring[previous[r, ring] != 0]])
            np.testing.assert_array_equal(victims[r], expect[:m])

    def valid():
        hit()
        hit.check(x, case.logical, case.misses)
        check_order()
        for t in (hit.snapshot, hit.src, hit.dst, hit.row_counts, hit.bits, hit.copy[:, :m], hit.victims[:, :m]):
            digest.update(cpu(t).tobytes())

    def rejected():
        hit()
        assert np.all(cpu(hit.snapshot)[:, 0] == -1)
        assert np.all(cpu(hit.counts) == 0)
        assert np.all(cpu(hit.src) == -1)
        assert np.all(cpu(hit.dst) == -1)

    valid()
    # Duplicate, invalid, stale and partial candidate lists.
    malformed = np.arange(1024, dtype=np.int32)
    malformed[1::4] = malformed[::4]
    malformed[2::8] = -1
    malformed[3::8] = x.hot
    cand.copy_(device(np.tile(malformed, (x.b, 1))))
    for n in (1024, 513, 31, 0):
        count.fill_(n)
        valid()
    cand.copy_(old)
    count.fill_(1024)
    # Exercise wraparound, both supplementary passes, and the split
    # first word at the 512-lane boundary. Restore all inputs for timing.
    history = hit.old.clone()
    cursor = args[17][:, 3]
    for start in (1, 31, 32, x.hot - 1):
        cursor.fill_(start)
        valid()
    count.fill_(31)
    hit.old.fill_(-1)
    valid()
    hit.old.copy_(history)
    count.fill_(1024)
    cursor.zero_()
    # A missing page inside the hot prefix, a stale epoch and a null
    # partial tail must independently invalidate each request.
    for tensor, col in ((x.hot_table, 1), (args[17], 0), (x.resident, -1)):
        if tensor is x.resident and x.length % PAGE == 0:
            continue
        prev = tensor.clone()
        tensor[:, col].zero_()
        rejected()
        tensor.copy_(prev)
    valid()
    print("PLACEMENT", x.b, x.q, x.length, m, digest.hexdigest())


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for the correctness checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bs", nargs="+", type=int, default=[1, 2, 4, 6, 8])
    parser.add_argument("--lengths", nargs="+", type=int, default=[64068, 125000])
    parser.add_argument("--q", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--hot", type=int, choices=range(4096, 16385, K), default=10240)
    parser.add_argument("--miss", nargs="+", type=int, default=[400])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--rotations", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--shuffle-pages", action="store_true", help="Permute physical key pages")
    parser.add_argument("--hash-scores", action="store_true", help="Hash all causal score keys for exact A/B checks")
    parser.add_argument("--ties", action="store_true", help="Use zero weights and require the first 2048 token IDs")
    parser.add_argument("--check-plan-edges", action="store_true")
    args = parser.parse_args()
    if (
        args.hot < K * args.q
        or min(args.bs) <= 0
        or min(args.miss) < 0
        or min(args.iters, args.rotations) < 1
        or max(args.lengths) > 2**20
    ):
        parser.error("Invalid shapes or timing parameters")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.ops.load_library(str(BUILD / "ordered_bench.so"))
    print("NPU", torch.npu.get_device_name(0), "torch", torch.__version__, "torch_npu", torch_npu.__version__)
    cases = []
    for length in args.lengths:
        for b in args.bs:
            x = Inputs(b, args.q, length, args.hot, args.seed)
            if args.shuffle_pages:
                rng = np.random.default_rng(args.seed)
                x.table = device(rng.permutation(x.blocks * b).reshape(b, x.blocks))
            if args.ties:
                x.w.zero_()
            for miss in args.miss:
                case = Case(x, miss)
                if args.check_plan_edges:
                    check_plan_edges(case)
                if args.ties:
                    np.testing.assert_array_equal(case.logical, np.tile(np.arange(K), (x.t, 1)))
                if args.hash_scores:
                    digest = hashlib.sha256()
                    data = cpu(case.hit.scores.view(torch.int16))
                    for route in range(x.q):
                        end = x.length - x.q + route + 1
                        digest.update(data[:, route, :end].tobytes())
                    print("SCORES", b, x.q, length, miss, digest.hexdigest())
                cases.append(case)
    print("VALIDATED", len(cases))
    if not args.check_only:
        profile(cases, args)


if __name__ == "__main__":
    main()
