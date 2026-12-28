"""Parity of the QLI operator with the DeepInfer QLI chain on an Ascend 950.

The DeepInfer dense decode chain is ``deep_gemm.fp8_fp4_paged_mqa_logits`` for the
logits, ``candidate_block_max`` for the block priorities and
``deep_select.interface.topk`` for both selections.  Both libraries must be
importable: DeepGEMM-Ascend from its source tree and DeepSelect built in place
(``python setup.py build_ext --inplace`` with ``DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND``).
Set ``QLI_DEEPGEMM_PATH`` / ``QLI_DEEPSELECT_PATH`` if they live elsewhere.

    PYTHONPATH=. python tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_deepinfer_parity_npu.py [--batch 4] [--kvlen 65536] [--timing]
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _module, _env, _default in (
    ("deep_gemm", "QLI_DEEPGEMM_PATH", "/home/t30066927/DeepGEMM-Ascend"),
    ("deep_select", "QLI_DEEPSELECT_PATH", "/home/t30066927/DeepInfer/vendor/DeepSelect"),
):
    if importlib.util.find_spec(_module) is None and os.path.isdir(os.environ.get(_env, _default)):
        sys.path.append(os.environ.get(_env, _default))

from test_quant_lightning_indexer_edges_npu import SENTINEL, build_case, context_patterns, run_operator, time_us  # noqa: E402
from test_quant_lightning_indexer_edges_npu import logits as qli_logits  # noqa: E402

BLOCK_SIZE = 8
CANDIDATES = 2048


def deepinfer_logits(q_data, q_sf, weights, kv_cache, table, indices, context_lens, kvlen):
    import deep_gemm

    context = context_lens.clamp(min=0).contiguous().view(-1, 1)
    block_table = table.repeat_interleave(6, 0).contiguous()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(context, q_data.shape[2], indices)
    return deep_gemm.fp8_fp4_paged_mqa_logits(
        (q_data, q_sf), kv_cache, weights, context, block_table, schedule, kvlen, indices, False
    )[:, :kvlen]


def deepinfer_block_priorities(logits, context_lens):
    """``candidate_block_max`` semantics: per-8-token max capped at BF16 max, last valid block +inf.

    Rows are padded to the 1024-byte stride DeepInfer reserves for ``deep_select``.
    """
    width = logits.shape[1]
    blocks = (width + BLOCK_SIZE - 1) // BLOCK_SIZE
    items = 1024 // logits.element_size()
    stride = (blocks + items - 1) // items * items
    context = context_lens.reshape(-1)
    padded = torch.full((logits.shape[0], blocks * BLOCK_SIZE), float("-inf"), dtype=logits.dtype, device=logits.device)
    padded[:, :width] = logits
    padded.masked_fill_(torch.arange(blocks * BLOCK_SIZE, device=logits.device) >= context.unsqueeze(1), float("-inf"))
    scores = padded.view(logits.shape[0], blocks, BLOCK_SIZE).amax(dim=-1).clamp_max(torch.finfo(torch.bfloat16).max)
    valid_blocks = torch.div(context + BLOCK_SIZE - 1, BLOCK_SIZE, rounding_mode="floor").clamp_max(blocks)
    last = (valid_blocks - 1).clamp(min=0).unsqueeze(1)
    has_context = (valid_blocks > 0).unsqueeze(1)
    last_scores = torch.where(
        has_context,
        torch.full_like(last, float("inf"), dtype=scores.dtype),
        torch.full_like(last, float("-inf"), dtype=scores.dtype),
    )
    scores.scatter_(1, last, last_scores)
    storage = torch.full((logits.shape[0], stride), float("-inf"), dtype=logits.dtype, device=logits.device)
    storage[:, :blocks] = scores
    return storage, valid_blocks.to(torch.int32)


def deepinfer_selection(logits, context_lens, topk=512):
    """Token TopK and candidate blocks the way ``MQA._topk_decode`` calls them."""
    import deep_select

    values, token_indices = deep_select.topk(
        logits,
        topk,
        sorted=False,
        end=context_lens,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=True,
    )
    priorities, valid_blocks = deepinfer_block_priorities(logits, context_lens)
    candidates = deep_select.topk(
        priorities,
        CANDIDATES,
        sorted=False,
        end=valid_blocks,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )[1]
    covered = torch.clamp(context_lens.reshape(-1, 1) - candidates.long() * BLOCK_SIZE, min=0, max=BLOCK_SIZE)
    compact_lens = torch.where(candidates >= 0, covered, torch.zeros_like(covered)).sum(dim=1, dtype=torch.int32)
    return token_indices, values, candidates, compact_lens


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{f': {detail}' if detail else ''}")
    return ok


def check_case(tag, inputs, caches, context_lens, kvlen, device):
    q_data, q_sf, weights, indices = inputs
    context = context_lens.clamp(min=0)
    tokens = torch.arange(kvlen, device=device).unsqueeze(0)
    visible = tokens < context.unsqueeze(1)
    all_ok = True
    for page_kv, (kv_cache, table) in caches.items():
        ds_logits = deepinfer_logits(q_data, q_sf, weights, kv_cache, table, indices, context_lens, kvlen)
        ours = run_operator(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv)
        ours_logits = qli_logits(q_data, q_sf, weights, indices, context_lens, kv_cache, table, kvlen, page_kv)
        torch.npu.synchronize()
        name = f"{tag}, page_kv={page_kv}"
        all_ok &= report(f"{name}: no NaN sentinel", not bool((ours[0] == SENTINEL).any()))
        same = (ds_logits.view(torch.int16) == ours_logits.view(torch.int16)) & visible
        all_ok &= report(
            f"{name}: logits bit-equal to deep_gemm on visible tokens",
            bool((same == visible).all()),
            f"{int(same.sum())}/{int(visible.sum())}",
        )
        ds_idx, ds_val, ds_cand, ds_lens = deepinfer_selection(ds_logits, context_lens)
        torch.npu.synchronize()
        all_ok &= report(f"{name}: token TopK-512 indices equal deep_select", torch.equal(ds_idx, ours[0]))
        all_ok &= report(
            f"{name}: token TopK-512 values bit-equal",
            torch.equal(ds_val.view(torch.int16), ours[1].view(torch.int16)),
        )
        all_ok &= report(f"{name}: candidate blocks equal deep_select", torch.equal(ds_cand, ours[2]))
        all_ok &= report(f"{name}: compact_lens equal", torch.equal(ds_lens, ours[3]))
    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--kvlen", type=int, default=65536)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    # Only this manual comparison requires DeepInfer. Pytest also imports this file.
    try:
        import deep_gemm
        import deep_select
    except ImportError as exc:
        raise SystemExit(f"DeepInfer QLI chain unavailable: {exc}") from exc

    device = torch.device("npu:0")
    torch.npu.set_device(0)
    batch, kvlen = args.batch, args.kvlen
    q_data, q_sf, weights, indices, caches = build_case(batch, kvlen, device)
    print(
        f"B={batch} T={6 * batch} kvlen={kvlen} deep_gemm={getattr(deep_gemm, '__version__', '?')} "
        f"deep_select={deep_select.__version__}"
    )
    all_ok = True
    patterns = context_patterns(batch, kvlen, device)
    for name, context_lens in patterns.items():
        all_ok &= check_case(f"context={name}", (q_data, q_sf, weights, indices), caches, context_lens, kvlen, device)
    if args.timing:
        from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.kernels import (
            build_dense_schedule,
            launch_dense_fused,
        )

        context_lens = patterns["full"]
        rows = context_lens.numel()
        q_u8 = q_data.view(torch.uint8).reshape(rows, 32, 64)
        q_scale_u8 = q_sf.view(torch.uint8).reshape(rows, 32, 2, 2)
        cores = int(torch.npu.get_device_properties(device).cube_core_num)
        bounds = build_dense_schedule(context_lens, kvlen, cores=cores)
        for page_kv, (kv_cache, table) in caches.items():
            out = torch.empty((rows, kvlen), dtype=torch.bfloat16, device=device)
            block_table = table.repeat_interleave(6, 0).contiguous()

            def run_ours(kv_cache=kv_cache, table=table, page_kv=page_kv, out=out, block_table=block_table):
                launch_dense_fused(
                    q_u8,
                    kv_cache,
                    weights,
                    q_scale_u8,
                    block_table,
                    context_lens,
                    bounds,
                    out,
                    torch.arange(rows, dtype=torch.int32, device=device),
                )

            ours = time_us(run_ours, 40)
            context = context_lens.clamp(min=0).contiguous().view(-1, 1)
            block_table = table.repeat_interleave(6, 0).contiguous()
            schedule = deep_gemm.get_paged_mqa_logits_metadata(context, q_data.shape[2], indices)

            def run_ds(
                kv_cache=kv_cache,
                context=context,
                block_table=block_table,
                schedule=schedule,
                table=table,
                page_kv=page_kv,
            ):
                return deep_gemm.fp8_fp4_paged_mqa_logits(
                    (q_data, q_sf), kv_cache, weights, context, block_table, schedule, kvlen, indices, False
                )

            ds = time_us(run_ds, 40)
            print(
                f"scorer kernel page_kv={page_kv}: operator={ours:.1f} us  deep_gemm={ds:.1f} us  operator/deep_gemm={ours / ds:.3f}"
            )
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
