"""Device-side grouping and scheduling kernels against host reference models.

PYTHONPATH=. python tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_plan_npu.py
"""

from __future__ import annotations

import bisect

import torch
import torch_npu  # noqa: F401

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer._score import (
    _FIXED_TILE_WEIGHT,
    _MAX_BLOCKS,
    _PAIR_TILE_COST,
    _TILE,
)
from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.kernels import (
    CHUNK_ROWS,
    build_dense_schedule,
    build_pack_schedule,
    fill_pack_plan,
)


def host_plan(ids):
    """Padded position -> original row; each run of equal ids fills whole twelve-row blocks
    and the last block repeats the run's first row.
    """
    groups, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[start]:
            groups.append((start, i))
            start = i
    pack = []
    for begin, end in groups:
        done = begin
        while done < end:
            stop = min(done + 12, end)
            pack.extend(done + pos if pos < stop - done else done for pos in range(12))
            done = stop
    return pack


def host_schedule(block_lengths, cores, capacity):
    """Per-core (first block row, kv token) boundaries, one sentinel entry at the end."""
    contexts, costs, pair_tile_counts = [], [], []
    for rows in block_lengths:
        pair_ctx = [max(0, min(max(rows[2 * pair], rows[2 * pair + 1]), capacity)) for pair in range(6)]
        contexts.append(max(pair_ctx))
        pair_tiles = [(ctx + _TILE - 1) // _TILE for ctx in pair_ctx if ctx > 0]
        tiles = (max(pair_ctx) + _TILE - 1) // _TILE
        costs.append(sum(pair_tiles) * _PAIR_TILE_COST + _FIXED_TILE_WEIGHT * tiles)
        pair_tile_counts.append(pair_tiles)
    prefix = []
    for c in costs:
        prefix.append((prefix[-1] if prefix else 0) + c)
    total = prefix[-1]
    last = max((i + 1 for i, c in enumerate(costs) if c > 0), default=0)
    bounds = []
    for core in range(cores + 1):
        target = core * (total // cores) + min(core, total % cores)
        q, kv = last * 12, 0
        if target < total:
            left = bisect.bisect_right(prefix, target)
            prior = prefix[left - 1] if left > 0 else 0
            q = left * 12
            remainder = target - prior
            block_tiles = (contexts[left] + _TILE - 1) // _TILE

            def prefix_cost(t, _left=left):
                return _FIXED_TILE_WEIGHT * t + _PAIR_TILE_COST * sum(
                    min(t, count) for count in pair_tile_counts[_left]
                )

            lo, hi = 0, block_tiles
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix_cost(mid) <= remainder:
                    lo = mid + 1
                else:
                    hi = mid
            kv = (lo - 1) * _TILE
        bounds.append((q, kv))
    return bounds


def check_plan(device):
    ok = True
    cases = [
        [0],
        [0] * 7,
        [0] * 7 + [1] * 2 + [2],
        [-1] * 6 + [7] * 6,
        [-1, 0] * 6,
        [i // 6 for i in range(CHUNK_ROWS)],
        list(range(CHUNK_ROWS)),
        [5] * CHUNK_ROWS,
    ]
    for ids in cases:
        rows = len(ids)
        indices = torch.tensor(ids, dtype=torch.int32, device=device)
        visible = torch.arange(1, rows + 1, dtype=torch.int32, device=device) * 3
        base = 0
        packed_vis = torch.zeros((12 * rows,), dtype=torch.int32, device=device)
        row_map = torch.zeros((12 * rows,), dtype=torch.int32, device=device)
        fill_pack_plan(indices, visible, rows, packed_vis, row_map)
        torch.npu.synchronize()
        pack = host_plan(ids)
        padded = len(pack)
        vis = packed_vis.cpu().tolist()
        rmap = row_map.cpu().tolist()
        # A position is a real row unless it repeats the first row of its block (padding).
        expected_vis = [
            3 * (pack[j] + 1) if pack[j] != pack[(j // 12) * 12] or j % 12 == 0 else -1 for j in range(padded)
        ]
        same = rmap[:padded] == [base + p for p in pack]
        lengths_ok = vis[:padded] == expected_vis and all(v == -1 for v in vis[padded:])
        real = len(set(pack[:padded])) == rows
        ok &= real and same and lengths_ok
        print(
            f"[{'PASS' if real and same and lengths_ok else 'FAIL'}] plan rows={rows:3d} padded={padded:4d} "
            f"rows_reachable={real} row_map={same} packed_vis={lengths_ok}"
        )
    return ok


def check_pack_schedule(device):
    """Ragged unsorted runs exercise the long-run four-bucket counting sort."""
    rows = 4096
    cores = int(torch.npu.get_device_properties(device).cube_core_num)
    block_lens = [1] + [min(12, rows - 1 - 12 * blk) for blk in range((rows - 1 + 11) // 12)]
    ok = True
    for seed in (1, 2):
        generator = torch.Generator().manual_seed(seed)
        context = torch.zeros(rows, dtype=torch.int32)
        context[1:] = torch.randint(0, 2, (rows - 1,), dtype=torch.int32, generator=generator)
        context[-1] = 1
        indices = torch.zeros(rows, dtype=torch.int32)
        indices[1:] = 1
        indices = indices.to(device)
        context = context.to(device)
        visible = torch.zeros(rows, dtype=torch.int32, device=device)
        compact = torch.zeros(rows, dtype=torch.int32, device=device)
        block_counts = torch.zeros(rows, dtype=torch.int32, device=device)
        packed_vis = torch.zeros(rows * 12, dtype=torch.int32, device=device)
        row_map = torch.zeros(rows * 12, dtype=torch.int32, device=device)
        bounds = torch.zeros((cores + 1, 2), dtype=torch.int32, device=device)
        build_pack_schedule(
            indices,
            context,
            visible,
            compact,
            block_counts,
            packed_vis,
            row_map,
            bounds,
            rows,
            16384,
            cores,
            page_kv=64,
        )
        torch.npu.synchronize()
        ctx = context.cpu().tolist()
        rmap = row_map.cpu().tolist()
        pvis = packed_vis.cpu().tolist()
        # Run 0 is row 0; run 1 (rows 1..rows-1) splits stably into zero- and one-buckets.
        run1 = [row for row in range(1, rows) if ctx[row] == 0] + [row for row in range(1, rows) if ctx[row] == 1]
        expected_blocks = [[0]] + [run1[blk * 12 : blk * 12 + 12] for blk in range(len(block_lens) - 1)]
        expected_rows = [row for block in expected_blocks for row in block]
        got_rows, got_vis, expected_vis = [], [], []
        for blk, take in enumerate(block_lens):
            got_rows.extend(rmap[blk * 12 : blk * 12 + take])
            got_vis.extend(pvis[blk * 12 : blk * 12 + take])
            assert len(expected_blocks[blk]) == take
            expected_vis.extend(ctx[row] for row in expected_blocks[blk])
        case_ok = (
            got_rows == expected_rows
            and got_vis == expected_vis
            and len(set(got_rows)) == rows
            and bounds[:, 0].max().item() <= rows * 12
        )
        ok = ok and case_ok
        print(
            f"[{'PASS' if case_ok else 'FAIL'}] pack schedule ragged long run seed={seed} rows={rows} "
            f"unique={len(set(got_rows))}/{rows} bounds_last={bounds[-1].tolist()}"
        )
    return ok


def check_schedule(device):
    cores = int(torch.npu.get_device_properties(device).cube_core_num)
    ok = True
    generator = torch.Generator().manual_seed(0)
    for blocks in (1, 16, 64, 100, 384, 1500, _MAX_BLOCKS):
        lengths = torch.randint(0, 65537, (blocks, 12), dtype=torch.int32, generator=generator).sort(dim=1).values
        if blocks >= 3:
            lengths[3::3, 6:] = -1
        lengths = lengths.reshape(-1).to(device)
        bounds = build_dense_schedule(lengths, 65536, cores=cores).cpu().tolist()
        rows = lengths.cpu().view(blocks, 12).tolist()
        expected = [list(entry) for entry in host_schedule(rows, cores, 65536)]
        same = bounds == expected
        ok &= same
        print(f"[{'PASS' if same else 'FAIL'}] schedule blocks={blocks:4d} matches host reference")
    return ok


def main():
    device = torch.device("npu:0")
    torch.npu.set_device(0)
    plan_ok = check_plan(device)
    pack_ok = check_pack_schedule(device)
    schedule_ok = check_schedule(device)
    print("ALL PASS" if plan_ok and pack_ok and schedule_ok else "SOME CHECKS FAILED")
    return 0 if plan_ok and pack_ok and schedule_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
