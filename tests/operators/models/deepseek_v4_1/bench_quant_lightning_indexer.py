"""QLI benchmarks: generalized operator sweep and page64 kernel latency.

Modes:
- ``sweep``: (batch, kvlen) x context patterns, full operator latency with
  optional DeepInfer reference.
- ``kernel``: page_kv=64 vs 128 scorer-kernel and full-operator latency.

    PYTHONPATH=. python tests/operators/models/deepseek_v4_1/bench_quant_lightning_indexer.py \
        [--mode sweep|kernel|all] [--repeats 30]
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from functools import partial

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_quant_lightning_indexer_edges_npu import build_case, time_us

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer import (
    quant_lightning_indexer,
    quant_lightning_indexer_metadata,
)
from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.kernels import (
    build_dense_schedule,
    launch_dense_fused,
)

for _module, _env, _default in (
    ("deep_gemm", "QLI_DEEPGEMM_PATH", "/home/t30066927/DeepGEMM-Ascend"),
    ("deep_select", "QLI_DEEPSELECT_PATH", "/home/t30066927/DeepInfer/vendor/DeepSelect"),
):
    if importlib.util.find_spec(_module) is None and os.path.isdir(os.environ.get(_env, _default)):
        sys.path.append(os.environ.get(_env, _default))


def causal_context(batch, kvlen, device):
    """Per-row causal: row i in each 6-block sees kvlen - (5 - i)."""
    base = torch.arange(5, -1, -1, dtype=torch.int32, device=device)
    return (kvlen - base).unsqueeze(0).repeat(batch, 1).reshape(-1).contiguous()


def run_operator(q_data, q_sf, weights, indices, ctx, kv_cache, table, kvlen, page_kv):
    bt = table.repeat_interleave(6, 0).contiguous()
    meta = quant_lightning_indexer_metadata(ctx, bt, indices, page_kv, torch.int8, kvlen)
    return quant_lightning_indexer((q_data, q_sf), kv_cache, weights, meta, topk=512, return_value=False)


def run_deepinfer(q_data, q_sf, weights, indices, ctx, kv_cache, table, kvlen, page_kv):
    import deep_gemm
    import deep_select

    context = ctx.clamp(min=0).contiguous().view(-1, 1)
    bt = table.repeat_interleave(6, 0).contiguous()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(context, 32, indices)
    logits = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q_data, q_sf), kv_cache, weights, context, bt, schedule, kvlen, indices, False
    )[:, :kvlen]
    # block priorities
    width = logits.shape[1]
    blocks = (width + 7) // 8
    items = 1024 // logits.element_size()
    stride = (blocks + items - 1) // items * items
    context_flat = ctx.reshape(-1)
    padded = torch.full((logits.shape[0], blocks * 8), float("-inf"), dtype=logits.dtype, device=logits.device)
    padded[:, :width] = logits
    padded.masked_fill_(torch.arange(blocks * 8, device=logits.device) >= context_flat.unsqueeze(1), float("-inf"))
    scores = padded.view(logits.shape[0], blocks, 8).amax(dim=-1).clamp_max(torch.finfo(torch.bfloat16).max)
    valid_blocks = torch.div(context_flat + 7, 8, rounding_mode="floor").clamp_max(blocks)
    last = (valid_blocks - 1).clamp(min=0).unsqueeze(1)
    has_ctx = (valid_blocks > 0).unsqueeze(1)
    last_scores = torch.where(
        has_ctx,
        torch.full_like(last, float("inf"), dtype=scores.dtype),
        torch.full_like(last, float("-inf"), dtype=scores.dtype),
    )
    scores.scatter_(1, last, last_scores)
    storage = torch.full((logits.shape[0], stride), float("-inf"), dtype=logits.dtype, device=logits.device)
    storage[:, :blocks] = scores
    # selections
    deep_select.topk(
        logits,
        512,
        sorted=False,
        end=ctx,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    deep_select.topk(
        storage,
        2048,
        sorted=False,
        end=valid_blocks,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )


def bench_sweep(args, device):
    repeats = 30 if args.repeats is None else args.repeats
    has_reference = True
    try:
        import deep_gemm  # noqa: F401
        import deep_select  # noqa: F401
    except ImportError:
        has_reference = False

    print(f"mode=sweep repeats={repeats}  deepinfer={'yes' if has_reference else 'no'}")
    print(f"{'B':>3} {'kvlen':>7} {'ctx':>6} | {'QLI(128)':>10} {'QLI(64)':>10}", end="")
    if has_reference:
        print(f" {'DeepInfer(128)':>15} {'DeepInfer(64)':>14}", end="")
    print()
    print("-" * (32 + (33 if has_reference else 0)))

    for batch in args.batches:
        for kvlen in args.kvlens:
            q_data, q_sf, weights, indices, caches = build_case(batch, kvlen, device, seed=42)
            rows = 6 * batch
            full = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
            causal = causal_context(batch, kvlen, device)
            for ctx_tag, ctx in [("full", full), ("causal", causal)]:
                times = {}
                for page_kv in [128, 64]:
                    kv_cache, table = caches[page_kv]
                    times[f"qli_{page_kv}"] = time_us(
                        partial(run_operator, q_data, q_sf, weights, indices, ctx, kv_cache, table, kvlen, page_kv),
                        repeats,
                    )
                    if has_reference:
                        times[f"deepinfer_{page_kv}"] = time_us(
                            partial(
                                run_deepinfer, q_data, q_sf, weights, indices, ctx, kv_cache, table, kvlen, page_kv
                            ),
                            repeats,
                        )
                print(f"{batch:3d} {kvlen:7d} {ctx_tag:>6} | {times['qli_128']:10.1f} {times['qli_64']:10.1f}", end="")
                if has_reference:
                    print(f" {times['deepinfer_128']:15.1f} {times['deepinfer_64']:14.1f}", end="")
                print()
                sys.stdout.flush()
    print("\nAll times are full operator (metadata + scoring + reduction + topk), us, median.")


def bench_kernel(args, device):
    repeats = 50 if args.repeats is None else args.repeats
    batch, kvlen = args.batch, args.kvlen
    q_data, q_sf, weights, indices, caches = build_case(batch, kvlen, device)
    rows = 6 * batch
    context_lens = torch.full((rows,), kvlen, dtype=torch.int32, device=device)
    cores = int(torch.npu.get_device_properties(device).cube_core_num)
    bounds = build_dense_schedule(context_lens, kvlen, cores=cores)
    q_u8 = q_data.view(torch.uint8).reshape(rows, 32, 64)
    dq_u8 = q_sf.view(torch.uint8).reshape(rows, 32, 2, 2)
    print(f"mode=kernel B={batch} T={rows} kvlen={kvlen} cores={cores} (median of {repeats})")

    scorer, operator = {}, {}
    for page_kv, (kv_cache, table) in caches.items():
        out = torch.empty((rows, kvlen), dtype=torch.bfloat16, device=device)
        block_table = table.repeat_interleave(6, 0).contiguous()
        meta = quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, torch.int8, kvlen)
        row_map = torch.arange(rows, dtype=torch.int32, device=device)

        def run_scorer(kv_cache=kv_cache, block_table=block_table, out=out, row_map=row_map):
            launch_dense_fused(q_u8, kv_cache, weights, dq_u8, block_table, context_lens, bounds, out, row_map)

        def run_operator(kv_cache=kv_cache, meta=meta):
            return quant_lightning_indexer((q_data, q_sf), kv_cache, weights, meta, topk=512, return_value=False)

        scorer[page_kv] = time_us(run_scorer, repeats)
        operator[page_kv] = time_us(run_operator, repeats)
    print(
        f"scorer kernel : page128={scorer[128]:9.1f} us  page64={scorer[64]:9.1f} us  ratio={scorer[64] / scorer[128]:.3f}"
    )
    print(
        f"full operator : page128={operator[128]:9.1f} us  page64={operator[64]:9.1f} us  ratio={operator[64] / operator[128]:.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sweep", "kernel", "all"), default="sweep")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32, 64])
    parser.add_argument("--kvlens", type=int, nargs="+", default=[65536, 131072])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--kvlen", type=int, default=131072)
    args = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(0)
    if args.mode in ("sweep", "all"):
        bench_sweep(args, device)
    if args.mode in ("kernel", "all"):
        bench_kernel(args, device)


if __name__ == "__main__":
    main()
