# SPDX-License-Identifier: Apache-2.0
"""Verify the A5 demand path and profile it against the installed CANN QLIv2."""

import argparse
import csv
import json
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
BUILD = Path(__file__).resolve().parents[2] / "build" / "demand"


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

        return partial(
            quant_lightning_indexer,
            **args,
            metadata=native,
            query=self.query,
            key=self.key,
            weights=self.w.float(),
            query_dequant_scale=self.qs,
            key_dequant_scale=self.ks,
            block_table=self.table,
            return_value=0,
        )


class Case:
    def __init__(self, b, q, length, reserve, seed, group_size):
        self.group_size = group_size
        h = (q + 1) * K
        x = self.x = Inputs(b, q, length, h, seed)
        self.cann = x.indexers()
        ref = self.cann()
        self.ref = cpu(ref if isinstance(ref, torch.Tensor) else ref[0]).reshape(b * q, K)
        self.reserve = reserve
        self.tags = buf(b, h).fill_(-1)
        self.inverse = buf(b, b * x.blocks + 1)
        self.slots = buf(b, x.blocks * PAGE, dtype=torch.int16)
        self.empty, self.meta = buf(b, h), buf(b, 6)
        tables = buf(3, b, x.blocks)
        valid, ends = buf(1), buf(b)
        self.history = buf(b + 1).fill_(-1)
        ns = torch.ops._C_ascend
        self.prepare = partial(
            ns.hisparse_prepare_plan,
            x.starts,
            device(np.arange(b).repeat(q)),
            x.seq,
            x.states,
            x.host,
            x.resident,
            x.hot_table,
            buf(b + 1, h // PAGE),
            self.history,
            buf(b + 1),
            tables,
            valid,
            ends,
            self.tags,
            self.inverse,
            self.slots,
            self.empty,
            self.meta,
            1,
        )
        self.src, self.dst, self.row_counts = buf(x.t, 1, K), buf(x.t, 1, K), buf(x.t)
        self.copy, self.victims, self.counts = buf(b, 32768), buf(b, 32768), buf(b)
        self.scores = buf(b, max(q, 4), x.blocks * PAGE, dtype=torch.uint16)
        self.hit = partial(
            ns.hisparse_fused_quant_lightning_indexer_hit,
            x.w,
            x.qs,
            x.query,
            x.ks,
            x.key,
            x.table,
            ends,
            x.seq,
            valid,
            self.slots,
            self.empty,
            self.meta,
            self.scores,
            self.src,
            self.dst,
            self.row_counts,
            self.copy,
            self.victims,
            self.counts,
        )
        self.fe = partial(
            ns.hisparse_find_evict,
            self.meta,
            self.scores,
            self.copy,
            self.victims,
            self.counts,
            tables[0],
            self.inverse,
            self.tags,
            self.empty,
            reserve,
            group_size,
        )
        self.prepare()  # initialize history and start with no valid slots

    def seed(self, miss, empty=None):
        x = self.x
        empty = min(self.reserve, x.hot) if empty is None else empty
        rng = np.random.default_rng(x.seed + 991)
        tags = np.full((x.b, x.hot), -1, dtype=np.int32)
        for i, rows in enumerate(self.ref.reshape(x.b, x.q, K)):
            ids = np.unique(rows[rows < x.offload])
            rng.shuffle(ids)
            hits = ids[miss:]
            assert len(hits) <= x.hot - empty and len(ids) >= miss
            other = np.ones(x.offload, dtype=bool)
            other[ids] = False
            fill = rng.choice(np.flatnonzero(other), x.hot - empty - len(hits), replace=False)
            tags[i, empty:] = (i * x.blocks + 1) * PAGE + np.concatenate([hits, fill])
            rng.shuffle(tags[i])
        self.initial = device(tags)
        self.miss = miss

    def check(self, expected=None):
        x = self.x
        initial = cpu(self.tags).copy()
        self.prepare()
        self.hit()
        meta = cpu(self.meta)
        np.testing.assert_array_equal(meta[:, 0], np.arange(x.b))
        np.testing.assert_array_equal(meta[:, 2], (initial < 0).sum(axis=1))
        src, dst = cpu(self.src).reshape(x.t, K), cpu(self.dst).reshape(x.t, K)
        check_members(self.ref, src, "QLIH vs CANN")
        counts, row_counts = cpu(self.counts), cpu(self.row_counts)
        move, targets = cpu(self.copy), cpu(self.victims)
        self.fe()
        after = cpu(self.tags)
        keys = cpu(self.scores)
        for i in range(x.b):
            base = (i * x.blocks + 1) * PAGE
            inv = np.full(x.blocks * PAGE, -2, dtype=np.int32)
            inv[x.offload :] = -1
            valid = np.flatnonzero(initial[i] >= 0)
            inv[initial[i, valid] - base] = valid
            rows = slice(i * x.q, (i + 1) * x.q)
            union = np.unique(src[rows][inv[src[rows]] == -2])
            n = int(counts[i])
            assert n == len(union) and (expected is None or n == expected), (n, len(union), expected)
            np.testing.assert_array_equal(union, move[i, :n])
            slots = targets[i, :n]
            assert len(np.unique(slots)) == n and np.all((slots >= 0) & (slots < x.hot))
            free = np.flatnonzero(initial[i] < 0)
            np.testing.assert_array_equal(slots[: len(free)], free[:n])
            assert not np.intersect1d(slots, inv[src[rows]]).size
            for r in range(rows.start, rows.stop):
                misses = np.sort(src[r][inv[src[r]] == -2])
                assert row_counts[r] == len(misses)
                np.testing.assert_array_equal(src[r, : len(misses)], misses)
            inv[union] = slots
            np.testing.assert_array_equal(dst[rows], inv[src[rows]])
            final = initial[i].copy()
            final[slots] = union + base
            need = min(self.reserve, x.hot) - (final < 0).sum()
            if need > 0:
                start = ((x.length * 0x9E3779B9) & 0xFFFFFFFF) % x.hot
                order = np.roll(np.arange(x.hot), -start)
                occupied = order[final[order] >= 0]
                if self.group_size < 3:
                    occupied = occupied[: max(256, 2 * need)]
                scores = keys[i, : x.q, :][:, final[occupied] - base].max(0)
                victims = occupied[np.lexsort((occupied, scores))[:need]]
                final[victims] = -1
            np.testing.assert_array_equal(after[i], final)
        return counts.tolist()

    def run(self, iters, selector_only):
        for _ in range(iters):
            self.cann()
            if not selector_only:
                self.tags.copy_(self.initial)
                self.prepare()
            self.hit()
            if not selector_only:
                self.fe()


def profile(cases, output, iters, selector_only):
    if selector_only:
        # LIH never updates the cache. Each case can reuse its own prepared
        # slots and miss set unchanged across all subsequent samples.
        for c in cases:
            c.tags.copy_(c.initial)
            c.prepare()
        torch.npu.synchronize()

    def run(n):
        for c in cases:
            c.run(n, selector_only)
        torch.npu.synchronize()

    run(4)
    p = torch_npu.profiler
    with p.profile(
        activities=[p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=0, warmup=1, active=1, repeat=1),
        on_trace_ready=p.tensorboard_trace_handler(str(output.resolve())),
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        run(1)
        prof.step()
        run(iters)
        prof.step()
    paths = list(output.rglob("kernel_details.csv"))
    assert len(paths) == 1, paths
    ops = {
        "lih": "lightningindexerhit",
        "cann": "quantlightningindexer",
        "plan": "hisparseprepareplan",
        "fe": "hisparsefindevict",
    }
    if selector_only:
        ops = {k: ops[k] for k in ("lih", "cann")}
    samples = {k: [] for k in ops}
    with paths[0].open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["Name"].lower().replace("_", "")
            if "metadata" in name:
                continue
            # The selector also contains the baseline's name.
            for k in samples:
                if ops[k] in name:
                    samples[k].append((float(row["Start Time(us)"]), float(row["Duration(us)"])))
                    break
    print("samples", {k: len(v) for k, v in samples.items()})
    for data in samples.values():
        assert len(data) == len(cases) * iters
        data.sort()
    for i, case in enumerate(cases):
        x = case.x
        times = {k: round(median(v for _, v in a[i * iters : (i + 1) * iters]), 3) for k, a in samples.items()}
        times["delta"] = round(times["lih"] - times["cann"], 3)
        print("RESULT", json.dumps(dict(bs=x.b, q=x.q, length=x.length, miss=case.miss, **times)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bs", nargs="+", type=int, default=[6])
    parser.add_argument("--q", nargs="+", type=int, choices=range(1, 15), default=[4])
    parser.add_argument("--lengths", nargs="+", type=int, default=[65536])
    parser.add_argument("--miss", type=int, nargs="+", default=[400])
    parser.add_argument("--selector-only", action="store_true", help="Profile QLIv2 and LIH on fixed prepared inputs")
    parser.add_argument("--reserve", type=int, default=1536)
    parser.add_argument("--group-size", type=int, default=1, help="Layers that share one refill plan")
    parser.add_argument("--iters", type=int, default=31)
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.ops.load_library(str(BUILD / "demand_bench.so"))
    print(torch.npu.get_device_name(0), "reserve", args.reserve, "group size", args.group_size)
    cases = []
    for length in args.lengths:
        for q in args.q:
            for b in args.bs:
                c = Case(b, q, length, args.reserve, 2026 + b + q, args.group_size)
                print("case", length, q, b)
                if args.edges:
                    cold = c.check()
                    print("cold", cold)
                    expected = 0 if max(cold) + args.reserve <= c.x.hot else None
                    print("reuse", c.check(expected))
                    for m in (0, 1, min(args.reserve, K - 2), min(args.reserve + 1, K - 1)):
                        c.seed(m)
                        c.tags.copy_(c.initial)
                        c.check(m)
                        print("pass", m)
                for i, miss in enumerate(args.miss):
                    if i:
                        c = Case(b, q, length, args.reserve, 2026 + b + q, args.group_size)
                    c.seed(miss)
                    c.tags.copy_(c.initial)
                    c.check(miss)
                    cases.append(c)
    print("PASS", len(cases))
    if args.iters:
        profile(cases, args.output, args.iters, args.selector_only)


if __name__ == "__main__":
    main()
