"""Unit, numerical accuracy, and ACLGraph tests for unified quant_lightning_indexer."""

from __future__ import annotations

import pytest
import torch

import flashinfer
from flashinfer.operators.attention.quant_lightning_indexer.cases import (
    MAX_DCP_KV_LEN,
    _dcp_visible_count,
    _reduce_bf16_even_odd,
    golden,
    sample,
)


NPU950 = pytest.mark.requires_soc("Ascend950")


def _compute_visible_lens(args, kwargs):
    _, _, _, _, _, cu_seqlens_q, seqused_k, block_table = args
    cu_q = cu_seqlens_q.cpu().tolist()
    seq_k = seqused_k.cpu().tolist()
    cap = block_table.shape[1] * 128
    max_kv_len = kwargs.get("max_kv_len")
    if max_kv_len is not None:
        cap = min(cap, ((int(max_kv_len) + 127) // 128) * 128)
    causal_global = kwargs.get("causal_seqlens_kv_global")
    is_dcp = causal_global is not None
    if is_dcp:
        cap = min(cap, MAX_DCP_KV_LEN)
        glob = causal_global.cpu().tolist()
        cp_world = int(kwargs.get("cp_world", 1))
        cp_rank = int(kwargs.get("cp_rank", 0))
        interleave = int(kwargs.get("cp_kv_cache_interleave_size", 128))
    vis_list = []
    for b in range(len(seq_k)):
        n_q = cu_q[b + 1] - cu_q[b]
        k_len = min(max(0, seq_k[b]), cap)
        for qi in range(n_q):
            if is_dcp:
                vis_list.append(_dcp_visible_count(glob[b] - (n_q - 1 - qi), k_len, cp_world, cp_rank, interleave))
            else:
                vis_list.append(max(0, k_len - (n_q - 1 - qi)))
    return vis_list


def _assert_topk_match(actual_idx, actual_scores, ref_idx, ref_scores, *, is_dcp, visible_lens, min_recall=0.99):
    assert actual_idx.shape == ref_idx.shape
    assert actual_idx.dtype == torch.int32
    if is_dcp:
        assert actual_scores.shape == ref_scores.shape
        assert actual_scores.dtype == torch.bfloat16
    else:
        assert actual_scores.shape == (0,)
        assert actual_scores.dtype == torch.bfloat16

    act_i = actual_idx.cpu().squeeze(1)
    ref_i = ref_idx.cpu().squeeze(1)
    act_s = actual_scores.cpu().squeeze(1) if is_dcp else None
    ref_s = ref_scores.cpu().squeeze(1) if is_dcp else None

    for row in range(ref_i.shape[0]):
        n = int((ref_i[row] >= 0).sum().item())
        ids = act_i[row]
        vis = visible_lens[row]
        assert n == min(vis, 2048), f"row {row}: golden valid count {n} != min({vis}, 2048)"
        if n > 0:
            assert (ids[:n] >= 0).all(), f"row {row}: negative index in valid prefix"
            assert (ids[:n] < vis).all(), f"row {row}: index >= visible {vis}"
            assert ids[:n].unique().numel() == n, f"row {row}: duplicate indices returned"
            if vis <= 2048:
                assert torch.equal(ids[:vis].sort().values, torch.arange(vis, dtype=torch.int32)), (
                    f"row {row}: short-row exact set mismatch for vis={vis}"
                )
        assert (ids[n:] == -1).all(), f"row {row}: invalid padding value in tail"
        if is_dcp:
            if n > 0:
                assert torch.isfinite(act_s[row, :n].float()).all(), f"row {row}: non-finite DCP score"
            assert torch.isneginf(act_s[row, n:].float()).all(), f"row {row}: non -inf DCP padding"
        if n == 0:
            continue
        r_valid = ref_i[row, :n].tolist()
        a_valid = ids[:n].tolist()
        overlap = len(set(a_valid) & set(r_valid)) / n
        assert overlap >= min_recall, f"row {row}: recall {overlap:.4f} < {min_recall}"
        if is_dcp:
            ref_map = {int(idx): float(sc) for idx, sc in zip(r_valid, ref_s[row, :n].tolist())}
            diffs = []
            for idx, sc in zip(a_valid, act_s[row, :n].tolist()):
                if int(idx) in ref_map:
                    r_val = ref_map[int(idx)]
                    d = abs(float(sc) - r_val)
                    diffs.append(d / max(abs(r_val), 1.0))
                    assert d <= max(2.5, 5e-2 * abs(r_val)), f"row {row} idx {idx}: score {sc} != golden {r_val}"
            if diffs:
                assert sum(diffs) / len(diffs) < 0.02


def test_public_namespace_export():
    assert flashinfer.quant_lightning_indexer is flashinfer.attention.quant_lightning_indexer


@NPU950
def test_validation_rejects_invalid_inputs():
    args, kwargs = sample(torch, "npu:0", batches=1, q_per_batch=4, kv_len=512, weights_fp32=True)
    with pytest.raises(ValueError, match="topk"):
        flashinfer.quant_lightning_indexer(*args, topk=1024, **kwargs)

    bad_q = args[0].unsqueeze(0)
    with pytest.raises(ValueError, match="query"):
        flashinfer.quant_lightning_indexer(bad_q, *args[1:], **kwargs)

    bad_qs = args[3].reshape(args[0].shape[0], 1, 32, 4)
    with pytest.raises(ValueError, match="query_scale"):
        flashinfer.quant_lightning_indexer(args[0], args[1], args[2], bad_qs, *args[4:], **kwargs)

    bad_ks = args[4].reshape(args[1].shape[0], 128, 1, 4)
    with pytest.raises(ValueError, match="key_scale"):
        flashinfer.quant_lightning_indexer(args[0], args[1], args[2], args[3], bad_ks, *args[5:], **kwargs)


@NPU950
@pytest.mark.parametrize(
    "case_name,cfg",
    [
        ("grouped_short_radix", {"batches": 2, "q_per_batch": 6, "kv_len": 1536, "weights_fp32": True, "dcp": False}),
        ("grouped_radix_4k", {"batches": 2, "q_per_batch": 6, "kv_len": 4096, "weights_fp32": True, "dcp": False}),
        ("grouped_stream_32k", {"batches": 2, "q_per_batch": 6, "kv_len": 32768, "weights_fp32": True, "dcp": False}),
        ("ltp_3d_bf16_4k", {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": False}),
        ("dcp_short", {"batches": 2, "q_per_batch": 4, "kv_len": 1024, "weights_fp32": False, "dcp": True}),
        ("dcp_4k", {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": True}),
    ],
)
def test_accuracy_all_modes(case_name, cfg):
    args, kwargs = sample(torch, "npu:0", **cfg)
    ref_idx, ref_scores = golden(torch, *args, **kwargs)
    out_idx, out_scores = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(
        out_idx, out_scores, ref_idx, ref_scores, is_dcp=cfg["dcp"], visible_lens=_compute_visible_lens(args, kwargs)
    )


@NPU950
def test_non_contiguous_axis0_key_and_scale():
    args, kwargs = sample(torch, "npu:0", batches=2, q_per_batch=4, kv_len=4096, weights_fp32=False, dcp=False)
    q, k, w, qs, ks, cu_q, seq_k, table = args
    # Double axis-0 and take stride-2 slice so stride(0) = 2 * page_bytes (non-contiguous axis 0)
    k_pad = torch.cat([k, torch.zeros_like(k)], dim=1).reshape(k.shape[0] * 2, 128, 1, 128)[::2]
    ks_u8 = ks.view(torch.uint8)
    ks_pad = (
        torch.cat([ks_u8, torch.zeros_like(ks_u8)], dim=1)
        .reshape(ks.shape[0] * 2, 128, 1, 2, 2)[::2]
        .view(torch.float8_e8m0fnu)
    )
    assert not k_pad.is_contiguous() and not ks_pad.is_contiguous()

    ref_idx, ref_scores = golden(torch, q, k, w, qs, ks, cu_q, seq_k, table, **kwargs)
    out_idx, out_scores = flashinfer.quant_lightning_indexer(q, k_pad, w, qs, ks_pad, cu_q, seq_k, table, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(
        out_idx, out_scores, ref_idx, ref_scores, is_dcp=False, visible_lens=_compute_visible_lens(args, kwargs)
    )


@NPU950
@pytest.mark.parametrize(
    "mode,cfg",
    [
        ("splitn_grouped", {"batches": 2, "q_per_batch": 6, "kv_len": 4096, "weights_fp32": True, "dcp": False}),
        ("fused_512k", {"batches": 1, "q_per_batch": 2, "kv_len": 524288, "weights_fp32": True, "dcp": False}),
        ("dcp_4q", {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": True}),
    ],
)
def test_aclgraph_capture_and_replay(mode, cfg):
    args1, kwargs1 = sample(torch, "npu:0", seed=1, **cfg)
    args2, kwargs2 = sample(torch, "npu:0", seed=2, **cfg)

    # Eager warmup (populates compile cache before graph capture)
    warm_idx, warm_scores = flashinfer.quant_lightning_indexer(*args1, **kwargs1)
    torch.npu.synchronize()

    # Static buffers for graph capture
    static_args = tuple(t.clone() for t in args1)
    static_kwargs = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kwargs1.items()}
    out_idx = torch.empty_like(warm_idx)
    out_scores = torch.empty_like(warm_scores)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        flashinfer.quant_lightning_indexer(*static_args, out=(out_idx, out_scores), **static_kwargs)

    # Replay #1 (seed=1): bit-exact match against eager warmup + accuracy vs golden
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_idx, warm_idx)
    assert torch.equal(out_scores, warm_scores)
    ref1_idx, ref1_scores = golden(torch, *args1, **kwargs1)
    _assert_topk_match(
        out_idx,
        out_scores,
        ref1_idx,
        ref1_scores,
        is_dcp=cfg["dcp"],
        visible_lens=_compute_visible_lens(args1, kwargs1),
    )

    # Update inputs in-place to seed=2 and Replay #2: bit-exact match against eager(seed=2)
    eager2_idx, eager2_scores = flashinfer.quant_lightning_indexer(*args2, **kwargs2)
    torch.npu.synchronize()
    for dst, src in zip(static_args, args2):
        dst.copy_(src)
    for k, v in kwargs2.items():
        if isinstance(v, torch.Tensor):
            static_kwargs[k].copy_(v)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_idx, eager2_idx)
    assert torch.equal(out_scores, eager2_scores)
    ref2_idx, ref2_scores = golden(torch, *args2, **kwargs2)
    _assert_topk_match(
        out_idx,
        out_scores,
        ref2_idx,
        ref2_scores,
        is_dcp=cfg["dcp"],
        visible_lens=_compute_visible_lens(args2, kwargs2),
    )


@NPU950
def test_dcp_truncated_visibility():
    # seqused_k=16384 per batch, but causal_seqlens_kv_global only exposes 256 tokens (batch 0) and 0 tokens (batch 1) on rank 2
    args, kwargs = sample(torch, "npu:0", batches=2, q_per_batch=4, kv_len=16384, weights_fp32=False, dcp=True)
    kwargs["causal_seqlens_kv_global"] = torch.tensor([1024, 256], dtype=torch.int32, device="npu:0")
    kwargs["cp_world"] = 4
    kwargs["cp_rank"] = 2
    kwargs["cp_kv_cache_interleave_size"] = 128

    ref_idx, ref_scores = golden(torch, *args, **kwargs)
    out_idx, out_scores = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(
        out_idx, out_scores, ref_idx, ref_scores, is_dcp=True, visible_lens=_compute_visible_lens(args, kwargs)
    )


@NPU950
@pytest.mark.parametrize(
    "path_name,cfg",
    [
        ("grouped_radix", {"batches": 2, "q_per_batch": 6, "kv_len": 4096, "weights_fp32": True, "dcp": False}),
        ("grouped_stream", {"batches": 2, "q_per_batch": 6, "kv_len": 32768, "weights_fp32": True, "dcp": False}),
        ("fused_512k", {"batches": 1, "q_per_batch": 2, "kv_len": 524288, "weights_fp32": True, "dcp": False}),
        ("decode_4q", {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": False}),
        ("dcp_4q", {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": True}),
    ],
)
def test_determinism_all_paths(path_name, cfg):
    args, kwargs = sample(torch, "npu:0", seed=7, **cfg)
    ref_i, ref_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    for _ in range(4):
        cur_i, cur_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
        torch.npu.synchronize()
        assert torch.equal(cur_i, ref_i), f"{path_name}: non-deterministic indices"
        assert torch.equal(cur_s, ref_s), f"{path_name}: non-deterministic scores"


@NPU950
def test_no_memory_leak():
    import gc

    # Warmup all 3 paths so one-time dummy/compile state is initialized
    for cfg in (
        {"batches": 2, "q_per_batch": 6, "kv_len": 4096, "weights_fp32": True, "dcp": False},
        {"batches": 1, "q_per_batch": 2, "kv_len": 524288, "weights_fp32": True, "dcp": False},
        {"batches": 2, "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": True},
    ):
        args, kwargs = sample(torch, "npu:0", **cfg)
        flashinfer.quant_lightning_indexer(*args, **kwargs)
        del args, kwargs
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    base_alloc = torch.npu.memory_allocated()

    for step in range(15):
        for cfg in (
            {"batches": 1 + (step % 3), "q_per_batch": 6, "kv_len": 4096, "weights_fp32": True, "dcp": False},
            {"batches": 1 + (step % 3), "q_per_batch": 4, "kv_len": 4096, "weights_fp32": False, "dcp": True},
        ):
            args, kwargs = sample(torch, "npu:0", seed=step, **cfg)
            out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
            del out_i, out_s, args, kwargs
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    after_alloc = torch.npu.memory_allocated()
    assert after_alloc <= base_alloc, f"NPU memory leaked: {after_alloc - base_alloc} bytes"


@NPU950
def test_dynamic_no_recompile_across_batches_and_cp():
    from flashinfer.runtime import get_global_registry

    runner = get_global_registry().get("catlass_dsl/attention/quant_lightning_indexer/Ascend950").runner
    # Unwrap first_launch closure if present to reach CatlassDslQuantLightningIndexerRunner
    if not hasattr(runner, "_compiled") and getattr(runner, "__closure__", None):
        for cell in runner.__closure__:
            if hasattr(cell.cell_contents, "_compiled"):
                runner = cell.cell_contents
                break

    # Warmup one DCP call (B=1, kv=4096, cp_world=2, cp_rank=0)
    args, kwargs = sample(torch, "npu:0", batches=1, q_per_batch=4, kv_len=4096, weights_fp32=False, dcp=True)
    flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    count_after_warmup = len(runner._compiled)

    # Vary B (2, 4), kv_len (2048, 8192), cp_world (4, 8), cp_rank (1, 5): must NOT recompile!
    for b, kv, world, rank in ((2, 2048, 4, 1), (4, 8192, 8, 5), (3, 4096, 2, 1)):
        args, kwargs = sample(torch, "npu:0", batches=b, q_per_batch=4, kv_len=kv, weights_fp32=False, dcp=True)
        kwargs["causal_seqlens_kv_global"] = torch.full((b,), kv * world, dtype=torch.int32, device="npu:0")
        kwargs["cp_world"] = world
        kwargs["cp_rank"] = rank
        ref_i, ref_s = golden(torch, *args, **kwargs)
        out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
        torch.npu.synchronize()
        _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=True, visible_lens=_compute_visible_lens(args, kwargs))

    assert len(runner._compiled) == count_after_warmup, (
        f"unexpected recompilation across dynamic B/KV/CP: {count_after_warmup} -> {len(runner._compiled)}"
    )


@NPU950
def test_rejects_non_tnd_query_and_3d_key():
    args, kwargs = sample(torch, "npu:0", batches=1, q_per_batch=4, kv_len=512, weights_fp32=True)
    q, k, w, qs, ks, cu_q, seq_k, bt = args
    with pytest.raises(ValueError, match=r"\[T, 32, 128\]"):
        flashinfer.quant_lightning_indexer(q.unsqueeze(1), k, w, qs, ks, cu_q, seq_k, bt, **kwargs)
    with pytest.raises(ValueError, match=r"\[P, 128, 1, 128\]"):
        flashinfer.quant_lightning_indexer(q, k.squeeze(2), w, qs, ks, cu_q, seq_k, bt, **kwargs)


def _reduce_bf16_even_odd_device(w_bf16_f32, dots_bf16_f32):
    """Device-side 2-way even/odd BF16 FMA matching cases._reduce_bf16_even_odd."""
    n = dots_bf16_f32.shape[0]
    a0 = torch.zeros(n, device=dots_bf16_f32.device, dtype=torch.bfloat16)
    a1 = torch.zeros(n, device=dots_bf16_f32.device, dtype=torch.bfloat16)
    for h in range(0, 32, 2):
        a0 = (a0.float() + w_bf16_f32[h] * dots_bf16_f32[:, h]).bfloat16()
        a1 = (a1.float() + w_bf16_f32[h + 1] * dots_bf16_f32[:, h + 1]).bfloat16()
    return (a0.float() + a1.float()).bfloat16()


def _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt_row, row_idx, vis, chunk_pages=512):
    qf = q[row_idx].float()
    sq_exp = (sq_u8[row_idx].view(32, 4).float() - 127.0).exp2()
    qf = (qf.view(32, 4, 32) * sq_exp.unsqueeze(-1)).view(32, 128)
    wf = w[row_idx].bfloat16().float()
    total_pages = (vis + 127) // 128
    top_vals, top_ids = [], []
    for p0 in range(0, total_pages, chunk_pages):
        p1 = min(total_pages, p0 + chunk_pages)
        pgs = bt_row[p0:p1].long()
        kc = k_u8[pgs, :, 0, :].view(torch.float8_e4m3fn).float()
        skc = (sk_u8[pgs, :, 0, :, :].reshape(p1 - p0, 128, 4).float() - 127.0).exp2()
        kc = (kc.view(p1 - p0, 128, 4, 32) * skc.unsqueeze(-1)).reshape(-1, 128)
        tok0 = p0 * 128
        valid = min(kc.shape[0], vis - tok0)
        dots = torch.relu(kc[:valid] @ qf.T).bfloat16().float()
        sc = _reduce_bf16_even_odd_device(wf, dots).float()
        tv, ti = torch.topk(sc, min(2048, valid))
        top_vals.append(tv)
        top_ids.append(ti + tok0)
    all_v, all_i = torch.cat(top_vals), torch.cat(top_ids)
    fv, fpos = torch.topk(all_v, min(2048, all_v.numel()))
    return fv.cpu(), all_i[fpos].cpu()


def _score_selected_row(q, k_u8, w, sq_u8, sk_u8, bt_row, row_idx, sel_ids, device):
    """Return per-index BF16 scores using exact cases._reduce_bf16_even_odd semantics."""
    u_dev = sel_ids.to(device)
    pg = bt_row[u_dev // 128].long()
    off = (u_dev % 128).long()
    qf = q[row_idx].float()
    sq_exp = (sq_u8[row_idx].view(32, 4).float() - 127.0).exp2()
    qf = (qf.view(32, 4, 32) * sq_exp.unsqueeze(-1)).view(32, 128)
    kf = k_u8[pg, off, 0].view(torch.float8_e4m3fn).float()
    sk_exp = (sk_u8[pg, off, 0].view(-1, 4).float() - 127.0).exp2()
    kf = (kf.view(-1, 4, 32) * sk_exp.unsqueeze(-1)).view(-1, 128)
    dots_bf16 = torch.relu(kf @ qf.T).bfloat16().T.cpu()
    return _reduce_bf16_even_odd(torch, w[row_idx].cpu().bfloat16(), dots_bf16)


@NPU950
@pytest.mark.parametrize(
    "batches,q_per_batch,kv_len",
    [
        (4, 6, 16384),
        (4, 6, 131072),
        (2, 6, 524288),
        (1, 6, 1048576),
    ],
)
def test_long_kv_tiers_accuracy_and_determinism(batches, q_per_batch, kv_len):
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=batches, q_per_batch=q_per_batch, kv_len=kv_len, weights_fp32=True)
    out_a, _ = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    out_b, _ = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    assert torch.equal(out_a, out_b), f"non-deterministic output at B={batches}, kv={kv_len}"

    q, k, w, sq, sk, _, _, bt = args
    k_u8, sq_u8, sk_u8 = k.view(torch.uint8), sq.view(torch.uint8), sk.view(torch.uint8)
    out_cpu = out_a[:, 0, :].cpu()
    total_rows = batches * q_per_batch
    check_rows = sorted({0, min(3, total_rows - 1), total_rows - 1})
    for r_i in check_rows:
        b, qi = r_i // q_per_batch, r_i % q_per_batch
        vis = kv_len - (q_per_batch - 1 - qi)
        row = out_cpu[r_i]
        assert int(((row < 0) | (row >= vis)).sum().item()) == 0
        assert torch.unique(row).numel() == 2048
        ref_v, _ = _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt[b], r_i, vis)
        sel_scores = _score_selected_row(q, k_u8, w, sq_u8, sk_u8, bt[b], r_i, row, device)
        got_s = float(sel_scores.float().sum().item())
        ratio = 1.0 - abs(got_s - float(ref_v.sum().item())) / max(1.0, float(ref_v.abs().sum().item()))
        assert ratio >= 0.998, f"score ratio {ratio:.6f} < 0.998 at B={batches}, kv={kv_len}, row={r_i}"
    del args, kwargs, out_a, out_b
    torch.npu.empty_cache()


@NPU950
def test_kv_truncation_with_max_kv_len():
    weights_fp32 = True
    args, kwargs = sample(torch, "npu:0", batches=1, q_per_batch=4, kv_len=8192, weights_fp32=weights_fp32)
    kwargs["max_kv_len"] = 4096
    ref_i, ref_s = golden(torch, *args, **kwargs)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    vis = [4096 - (3 - qi) for qi in range(4)]
    _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=False, visible_lens=vis)


@NPU950
def test_dcp_internal_cap_truncation():
    # seqused_k=131328 exceeds MAX_DCP_KV_LEN=131200; must truncate to 131200 rather than returning empty
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=1, q_per_batch=4, kv_len=131328, weights_fp32=False, dcp=True)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    q, k, w, sq, sk, _, _, bt = args
    k_u8, sq_u8, sk_u8 = k.view(torch.uint8), sq.view(torch.uint8), sk.view(torch.uint8)
    for qi in range(4):
        row = out_i[qi, 0].cpu()
        assert (row >= 0).all() and (row < 131200).all()
        assert row.unique().numel() == 2048
        assert torch.isfinite(out_s[qi, 0].float()).all()
        ref_v, _ = _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt[0], qi, MAX_DCP_KV_LEN)
        sel_scores = _score_selected_row(q, k_u8, w, sq_u8, sk_u8, bt[0], qi, row, device)
        torch.testing.assert_close(out_s[qi, 0].float().cpu(), sel_scores.float(), rtol=5e-2, atol=2.5)
        got_s = float(sel_scores.float().sum().item())
        assert 1.0 - abs(got_s - float(ref_v.sum().item())) / max(1.0, float(ref_v.abs().sum().item())) >= 0.998
    del args, kwargs, out_i, out_s
    torch.npu.empty_cache()


@NPU950
def test_fused_page_table_oob_safety():
    # block_table has 4096 pages (capacity=524288) while seqused_k=524416 > capacity
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=1, q_per_batch=4, kv_len=524288, weights_fp32=True)
    q, k, w, sq, sk, cu_q, _, bt = args
    seq_k_over = torch.tensor([524416], device=device, dtype=torch.int32)
    out_i, out_s = flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k_over, bt, **kwargs)
    torch.npu.synchronize()
    assert out_s.shape == (0,)
    k_u8, sq_u8, sk_u8 = k.view(torch.uint8), sq.view(torch.uint8), sk.view(torch.uint8)
    for qi in range(4):
        vis = 524288 - (3 - qi)
        row = out_i[qi, 0].cpu()
        assert (row >= 0).all() and (row < vis).all()
        assert row.unique().numel() == 2048
        ref_v, _ = _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt[0], qi, vis)
        sel_scores = _score_selected_row(q, k_u8, w, sq_u8, sk_u8, bt[0], qi, row, device)
        got_s = float(sel_scores.float().sum().item())
        assert 1.0 - abs(got_s - float(ref_v.sum().item())) / max(1.0, float(ref_v.abs().sum().item())) >= 0.998
    del args, kwargs, out_i, out_s
    torch.npu.empty_cache()


@NPU950
@pytest.mark.parametrize("kv_len", [0, 1, 127, 2048, 2049, 32768, 32896])
def test_boundary_kv_lengths(kv_len):
    device = torch.device("npu:0")
    alloc_kv = max(kv_len, 128)
    args, kwargs = sample(torch, device, batches=1, q_per_batch=4, kv_len=alloc_kv, weights_fp32=True)
    q, k, w, sq, sk, cu_q, _, bt = args
    seq_k = torch.tensor([kv_len], device=device, dtype=torch.int32)
    ref_i, ref_s = golden(torch, q, k, w, sq, sk, cu_q, seq_k, bt, **kwargs)
    out_i, out_s = flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k, bt, **kwargs)
    torch.npu.synchronize()
    vis = [max(0, kv_len - (3 - qi)) for qi in range(4)]
    _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=False, visible_lens=vis)


@NPU950
def test_unequal_q_with_empty_batch_and_zero_weights():
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=4, q_per_batch=3, kv_len=4096, weights_fp32=True)
    q, k, w, sq, sk, _, seq_k, bt = args
    cu_q = torch.tensor([0, 1, 1, 8, 12], device=device, dtype=torch.int32)
    ref_i, ref_s = golden(torch, q, k, w, sq, sk, cu_q, seq_k, bt, **kwargs)
    out_i, out_s = flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k, bt, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(
        out_i,
        out_s,
        ref_i,
        ref_s,
        is_dcp=False,
        visible_lens=_compute_visible_lens((q, k, w, sq, sk, cu_q, seq_k, bt), kwargs),
    )

    # All-zero weights (all scores tied at 0.0): indices must still be valid & unique
    w_zero = torch.zeros_like(w)
    out_z, _ = flashinfer.quant_lightning_indexer(q, k, w_zero, sq, sk, cu_q, seq_k, bt, **kwargs)
    torch.npu.synchronize()
    q_lens = [1, 0, 7, 4]
    row = 0
    for ql in q_lens:
        for qi in range(ql):
            vis = 4096 - (ql - 1 - qi)
            ids = out_z[row, 0].cpu()
            assert (ids >= 0).all() and (ids < vis).all()
            assert ids.unique().numel() == 2048
            row += 1


@NPU950
def test_dcp_empty_visible_region():
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=2, q_per_batch=4, kv_len=4096, weights_fp32=False, dcp=True)
    kwargs["cp_world"] = 8
    kwargs["cp_rank"] = 4
    kwargs["cp_kv_cache_interleave_size"] = 128
    # global length 128 < rank_offset 512 -> local visible length is 0 for all rows
    kwargs["causal_seqlens_kv_global"] = torch.tensor([128, 256], device=device, dtype=torch.int32)
    ref_i, ref_s = golden(torch, *args, **kwargs)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=True, visible_lens=_compute_visible_lens(args, kwargs))
    assert (out_i.cpu() == -1).all()
    assert torch.isneginf(out_s.cpu().float()).all()


@NPU950
def test_aclgraph_dynamic_metadata_replay():
    device = torch.device("npu:0")
    args, _kwargs = sample(torch, device, batches=2, q_per_batch=4, kv_len=4096, weights_fp32=True)
    q, k, w, sq, sk, cu_q, seq_k, bt = args
    out_i = torch.empty((8, 1, 2048), device=device, dtype=torch.int32)
    out_s = torch.empty((0,), device=device, dtype=torch.bfloat16)

    # Eager warmup
    flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k, bt, out=(out_i, out_s))
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k, bt, out=(out_i, out_s))
    torch.npu.synchronize()

    # Mutate seqused_k in-place and replay without re-capturing
    seq_k.copy_(torch.tensor([2048, 3072], device=device, dtype=torch.int32))
    g.replay()
    torch.npu.synchronize()
    ref_i, ref_s = golden(torch, q, k, w, sq, sk, cu_q, seq_k, bt)
    vis = [2048 - (3 - qi) for qi in range(4)] + [3072 - (3 - qi) for qi in range(4)]
    _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=False, visible_lens=vis)


@NPU950
@pytest.mark.parametrize(
    "tokens,kv_len",
    [(64, 131072), (65, 131072), (97, 131072), (65, 262144)],
)
def test_stream_tail_workspace(tokens, kv_len, monkeypatch):
    import flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner as runner_mod

    monkeypatch.setattr(runner_mod, "FUSED_KV_THRESHOLD", 524288)
    device = torch.device("npu:0")
    args, kwargs = sample(torch, device, batches=1, q_per_batch=tokens, kv_len=kv_len, weights_fp32=True)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    assert out_s.shape == (0,)
    q, k, w, sq, sk, _, _, bt = args
    k_u8, sq_u8, sk_u8 = k.view(torch.uint8), sq.view(torch.uint8), sk.view(torch.uint8)
    check_rows = sorted({0, 63, min(64, tokens - 1), min(65, tokens - 1), tokens - 1})
    for r_i in check_rows:
        vis = kv_len - (tokens - 1 - r_i)
        row = out_i[r_i, 0].cpu()
        assert (row >= 0).all() and (row < vis).all()
        assert row.unique().numel() == 2048
        ref_v, _ = _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt[0], r_i, vis)
        sel_scores = _score_selected_row(q, k_u8, w, sq_u8, sk_u8, bt[0], r_i, row, device)
        got_s = float(sel_scores.float().sum().item())
        assert 1.0 - abs(got_s - float(ref_v.sum().item())) / max(1.0, float(ref_v.abs().sum().item())) >= 0.998
    del args, kwargs, out_i, out_s
    torch.npu.empty_cache()


@NPU950
@pytest.mark.parametrize("tokens", [4, 65])
def test_dcp_stream_same_local_selection(tokens):
    """Compare one-rank DCP with ordinary causal TopK, allowing different choices among ties."""
    # Exercise split, single-row and cross-row prefetch paths. Reuse two pages
    # across a long table so the reference needs only a single nonzero channel.
    device = "npu:0"
    capacity = 131072
    q = torch.zeros((tokens, 32, 128))
    q[:, 0, 0] = 1
    k = torch.zeros((2, 128, 1, 128))
    levels = (1 + torch.arange(256) % 16).float()
    k[:, :, 0, 0] = levels.view(2, 128)
    w = torch.zeros((tokens, 32), dtype=torch.bfloat16)
    w[:, 0] = (torch.arange(tokens) % 3 - 1).bfloat16()
    qs = torch.full((tokens, 32, 2, 2), 127, dtype=torch.uint8)
    ks = torch.full((2, 128, 1, 2, 2), 127, dtype=torch.uint8)
    seq = torch.tensor([capacity], dtype=torch.int32)
    table = (torch.arange(capacity // 128, dtype=torch.int32) % 2).view(1, -1)
    args = (
        q.to(torch.float8_e4m3fn).to(device),
        k.to(torch.float8_e4m3fn).to(device),
        w.to(device),
        qs.view(torch.float8_e8m0fnu).to(device),
        ks.view(torch.float8_e8m0fnu).to(device),
        torch.tensor([0, tokens], dtype=torch.int32, device=device),
        seq.to(device),
        table.to(device),
    )
    local_idx, _ = flashinfer.quant_lightning_indexer(*args)
    dcp_idx, dcp_scores = flashinfer.quant_lightning_indexer(
        *args, causal_seqlens_kv_global=args[6], cp_world=1, cp_rank=0, cp_kv_cache_interleave_size=128
    )
    local_idx, dcp_idx, dcp_scores = local_idx.cpu(), dcp_idx.cpu(), dcp_scores.cpu()
    ref = levels.repeat(capacity // 256)
    for row in range(tokens):
        visible = capacity - tokens + row + 1
        scores = ref[:visible] * w[row, 0].float()
        expected = scores.topk(2048).values
        for ids in (local_idx[row, 0], dcp_idx[row, 0]):
            assert ((ids >= 0) & (ids < visible)).all()
            assert ids.unique().numel() == 2048
            assert torch.equal(scores[ids.long()].sort(descending=True).values, expected)
        assert torch.equal(dcp_scores[row, 0], scores[dcp_idx[row, 0].long()].bfloat16())


def test_fused_ways_wave_aware_scheduling():
    from flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner import _fused_ways

    # Multi-worker decode shapes route to global linear partitioning (ways == 0) on 28C/32C/36C
    assert _fused_ways(1, 4, 4, 1048576, 32) == 0
    assert _fused_ways(1, 4, 4, 1048576, 36) == 0
    assert _fused_ways(8, 32, 4, 1048576, 32) == 0
    assert _fused_ways(12, 72, 6, 1048576, 32) == 0
    assert _fused_ways(16, 96, 6, 1048576, 32) == 0
    assert _fused_ways(16, 64, 4, 1048576, 28) == 0
    assert _fused_ways(20, 140, 7, 1048576, 32) == 0
    assert _fused_ways(20, 140, 7, 1048576, 36) == 0
    # Exact core-count decode batch uses device-side auto dispatch (ways == 0) so mixed long/short KV
    # stays balanced while equal-length batches take the zero-merge direct path on device.
    assert _fused_ways(32, 128, 4, 1048576, 32) == 0
    assert _fused_ways(65, 195, 3, 524288, 32) == 1
    assert _fused_ways(1, 1024, 8, 1048576, 32) == 1
    assert _fused_ways(1, 1024, 8, 131072, 28) == 0
    # Prefill wave tail loss <= 4% stays on zero-merge ways=1 (e.g. 512 groups on 28C -> 3.9% tail loss).
    assert _fused_ways(1, 4096, 8, 131072, 28) == 1
    assert _fused_ways(1, 2048, 8, 131072, 28) == 0


@NPU950
@pytest.mark.parametrize(
    "q_per_batch,dcp,weights_fp32",
    [
        (3, False, True),
        (4, False, False),
        (5, True, True),
        (6, False, True),
        (7, True, False),
        (8, False, True),
    ],
)
def test_unified_score_qslots_accuracy(q_per_batch, dcp, weights_fp32):
    device = torch.device("npu:0")
    args, kwargs = sample(
        torch, device, batches=2, q_per_batch=q_per_batch, kv_len=8192, weights_fp32=weights_fp32, dcp=dcp
    )
    ref_i, ref_s = golden(torch, *args, **kwargs)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    _assert_topk_match(
        out_i,
        out_s,
        ref_i,
        ref_s,
        is_dcp=dcp,
        visible_lens=_compute_visible_lens(args, kwargs),
    )


@NPU950
@pytest.mark.parametrize(
    ("batches", "q_per_batch", "weights_fp32"),
    [
        (2, 4, False),
        (17, 4, True),
        (12, 7, True),
    ],
)
def test_fused_unified_qslots_and_multiwave_accuracy(batches, q_per_batch, weights_fp32):
    device = torch.device("npu:0")
    args, kwargs = sample(
        torch, device, batches=batches, q_per_batch=q_per_batch, kv_len=524288, weights_fp32=weights_fp32
    )
    q, k, w, sq, sk, _, _, bt = args
    out_i, out_s = flashinfer.quant_lightning_indexer(*args, **kwargs)
    torch.npu.synchronize()
    vis = _compute_visible_lens(args, kwargs)
    act = out_i.cpu().squeeze(1)
    assert out_s.shape == (0,)
    for r in range(batches * q_per_batch):
        ids = act[r]
        assert (ids >= 0).all() and (ids < vis[r]).all()
        assert ids.unique().numel() == 2048
    k_u8 = k.view(torch.uint8)
    sq_u8 = sq.view(torch.uint8)
    sk_u8 = sk.view(torch.uint8)
    for r in sorted({0, q_per_batch - 1, batches * q_per_batch - 1}):
        bi = r // q_per_batch
        _, ref_idx = _streaming_exact_topk_row(q, k_u8, w, sq_u8, sk_u8, bt[bi], r, vis[r])
        recall = len(set(act[r].tolist()) & set(ref_idx.cpu().tolist())) / 2048
        assert recall >= 0.99, f"row {r}: recall {recall:.4f} < 0.99"


@NPU950
@pytest.mark.parametrize(
    "q_per_batch,weights_fp32",
    [(3, True), (5, False), (5, True), (7, True), (8, True)],
)
def test_fused_ways1_and_core_boundary_batches(q_per_batch, weights_fp32):
    """Cover P0-1 (dual-slot >64K segment partial_slots) and P0-2 (Q=3 ways=1 odd-row split)."""
    device = torch.device("npu:0")
    from flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner import (
        CatlassDslQuantLightningIndexerRunner,
    )

    cube_cores, _ = CatlassDslQuantLightningIndexerRunner(None)._device_cores(torch, device)
    # Cover cores-1, cores, cores+1, and 2*cores+1 (forces ways=1)
    for batches, kv_cap, kv_actual in [
        (cube_cores - 1, 524288, 4096),
        (cube_cores, 524288, 4096),
        (cube_cores + 1, 524288, 4096),
        (cube_cores * 2 + 1, 524288, 4096),
    ]:
        if batches * q_per_batch > 4096:
            continue
        args, kwargs = sample(
            torch,
            device,
            batches=batches,
            q_per_batch=q_per_batch,
            kv_len=kv_actual,
            weights_fp32=weights_fp32,
        )
        q, k, w, sq, sk, cu_q, seq_k, bt = args
        # Expand block_table capacity to kv_cap (reusing existing physical pages) to trigger Fused
        cap_pages = kv_cap // 128
        bt_wide = bt[:, :1].expand(batches, cap_pages).contiguous()
        bt_wide[:, : bt.shape[1]] = bt
        args_wide = (q, k, w, sq, sk, cu_q, seq_k, bt_wide)
        out_i, out_s = flashinfer.quant_lightning_indexer(*args_wide, **kwargs)
        out_i2, _ = flashinfer.quant_lightning_indexer(*args_wide, **kwargs)
        torch.npu.synchronize()
        assert torch.equal(out_i, out_i2)
        assert out_s.shape == (0,)
        vis = _compute_visible_lens(args_wide, kwargs)
        act = out_i.cpu().squeeze(1)
        for r in range(batches * q_per_batch):
            ids = act[r]
            n = min(2048, vis[r])
            assert (ids[:n] >= 0).all() and (ids[:n] < vis[r]).all(), f"row {r} OOB"
            assert ids[:n].unique().numel() == n, f"row {r} duplicate"
            assert (ids[n:] == -1).all(), f"row {r} bad padding"


@NPU950
def test_fused_dual_slot_128k_ways1_no_partial_oob():
    """Explicit regression test for P0-1: B=128, Q=8, KV=128K (dual-slot ways=1, 2 segments)."""
    device = torch.device("npu:0")
    batches, q_per_batch, kv_len = 128, 8, 131072
    args, kwargs = sample(torch, device, batches=batches, q_per_batch=q_per_batch, kv_len=4096, weights_fp32=True)
    q, k, w, sq, sk, cu_q, _, _ = args
    cap_pages = kv_len // 128
    # Reuse physical pages safely across logical 128K span
    phys = k.shape[0]
    bt_128k = (torch.arange(batches * cap_pages, dtype=torch.int32, device=device) % phys).view(batches, cap_pages)
    seq_k_128k = torch.full((batches,), kv_len, dtype=torch.int32, device=device)
    args_128k = (q, k, w, sq, sk, cu_q, seq_k_128k, bt_128k)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args_128k, **kwargs)
    torch.npu.synchronize()
    assert out_s.shape == (0,)
    vis = _compute_visible_lens(args_128k, kwargs)
    act = out_i.cpu().squeeze(1)
    for r in [0, 3, 4, 7, batches * q_per_batch - 1]:
        ids = act[r]
        assert (ids >= 0).all() and (ids < vis[r]).all()
        assert ids.unique().numel() == 2048


@NPU950
def test_fused_mixed_long_short_and_empty_batch_auto_dispatch():
    """Cover P1 mixed long/short KV at exact core-count batch + empty batch (q_len=0)."""
    weights_fp32 = True
    device = torch.device("npu:0")
    from flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner import (
        CatlassDslQuantLightningIndexerRunner,
    )

    cube_cores, _ = CatlassDslQuantLightningIndexerRunner(None)._device_cores(torch, device)
    batches = cube_cores
    q_lens = [4] * batches
    q_lens[1] = 0  # include an empty batch
    total_q = sum(q_lens)
    args, kwargs = sample(torch, device, batches=batches, q_per_batch=4, kv_len=4096, weights_fp32=weights_fp32)
    q, k, w, sq, sk, _, _, _ = args
    q = q[:total_q].contiguous()
    w = w[:total_q].contiguous()
    sq = sq[:total_q].contiguous()
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_q = torch.tensor(cu, dtype=torch.int32, device=device)
    seq_k = torch.full((batches,), 4096, dtype=torch.int32, device=device)
    seq_k[0] = 524288  # 1 long 512K request + (B-1) short 4K requests
    cap_pages = 524288 // 128
    phys = k.shape[0]
    bt = (torch.arange(batches * cap_pages, dtype=torch.int32, device=device) % phys).view(batches, cap_pages)
    args_mix = (q, k, w, sq, sk, cu_q, seq_k, bt)
    out_i, out_s = flashinfer.quant_lightning_indexer(*args_mix, **kwargs)
    out_i2, _ = flashinfer.quant_lightning_indexer(*args_mix, **kwargs)
    torch.npu.synchronize()
    assert torch.equal(out_i, out_i2)
    assert out_s.shape == (0,)
    vis = _compute_visible_lens(args_mix, kwargs)
    act = out_i.cpu().squeeze(1)
    for r in range(total_q):
        ids = act[r]
        assert (ids >= 0).all() and (ids < vis[r]).all()
        assert ids.unique().numel() == 2048


@NPU950
def test_fused_disjoint_short_row_no_cube_ub_race(monkeypatch):
    """Regression test: DISJOINT_AIV direct-output short rows must not race with Cube FIX on raw_pool."""
    import flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner as runner_mod

    monkeypatch.setattr(runner_mod, "FUSED_KV_THRESHOLD", 4096)
    device = torch.device("npu:0")
    q_lens = [128, 128, 256, 256]
    batches = len(q_lens)
    total_q = sum(q_lens)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_q = torch.tensor(cu, dtype=torch.int32, device=device)

    for k_lens in ([1024, 1536, 2176, 4096], [2048, 2048, 4096, 4096]):
        max_kv = max(k_lens)
        pages_per_b = max_kv // 128
        total_pages = batches * pages_per_b
        args, kwargs = sample(torch, device, batches=batches, q_per_batch=4, kv_len=max_kv, weights_fp32=True)
        _, k, _, _, sk, _, _, _ = args
        torch.manual_seed(7)
        q = torch.randn((total_q, 32, 128), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
        sq = torch.full((total_q, 32, 2, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        w = torch.randn((total_q, 32), dtype=torch.float32, device=device).abs() + 0.1
        seq_k = torch.tensor(k_lens, dtype=torch.int32, device=device)
        bt = (torch.arange(total_pages, dtype=torch.int32, device=device) % k.shape[0]).view(batches, pages_per_b)

        short_exp = {}
        long_vis = {}
        prev = 0
        for ql, kl in zip(q_lens, k_lens):
            for r in range(ql):
                vis = max(0, kl - (ql - 1 - r))
                if vis <= 2048:
                    short_exp[prev + r] = torch.cat(
                        [
                            torch.arange(vis, dtype=torch.int32),
                            torch.full((2048 - vis,), -1, dtype=torch.int32),
                        ]
                    )
                else:
                    long_vis[prev + r] = vis
            prev += ql

        for _ in range(50):
            out_i, _ = flashinfer.quant_lightning_indexer(q, k, w, sq, sk, cu_q, seq_k, bt, max_kv_len=max_kv)
            torch.npu.synchronize()
            act = out_i.cpu().squeeze(1)
            for r, exp in short_exp.items():
                assert torch.equal(act[r], exp), f"short row {r} corrupted under k_lens={k_lens}"
            for r, vis in long_vis.items():
                row = act[r]
                assert int(row.min()) >= 0 and int(row.max()) < vis


@NPU950
@pytest.mark.parametrize("kv_len", [2065, 2072])
def test_fused_or_alloc_no_empty_worker_partial_read(monkeypatch, kv_len):
    """Regression test: OR-ALLOC must not assign more workers than min_pairs_lin (no unwritten partial reads)."""
    import flashinfer.catlass_dsl.attention.quant_lightning_indexer.runner as runner_mod

    device = torch.device("npu:0")
    cap = 16384
    args, kwargs = sample(torch, device, batches=1, q_per_batch=264, kv_len=cap, weights_fp32=True, seed=0)
    q, k, w, sq, sk, cu_q, _, bt = args
    seq_k = torch.tensor([kv_len], dtype=torch.int32, device=device)
    run_args = (q, k, w, sq, sk, cu_q, seq_k, bt)

    orig_run_fused = runner_mod.CatlassDslQuantLightningIndexerRunner._run_fused
    orig_empty = torch.empty
    hits = {"keys": 0, "ids": 0}

    def _sentinel_empty(size, *a, **kw):
        t = orig_empty(size, *a, **kw)
        if isinstance(size, tuple) and len(size) == 2 and size[1] == 2048 and t.device.type == "npu":
            if t.dtype == torch.uint16:
                t.view(torch.int16).fill_(-1)
                hits["keys"] += 1
            elif t.dtype == torch.int32:
                t.fill_(9999999)
                hits["ids"] += 1
        return t

    def _wrapped_run_fused(self, torch_mod, *f_args, **f_kwargs):
        with monkeypatch.context() as scoped:
            scoped.setattr(torch_mod, "empty", _sentinel_empty)
            return orig_run_fused(self, torch_mod, *f_args, **f_kwargs)

    monkeypatch.setattr(runner_mod.CatlassDslQuantLightningIndexerRunner, "_run_fused", _wrapped_run_fused)
    out_i, out_s = flashinfer.quant_lightning_indexer(*run_args, **kwargs)
    torch.npu.synchronize()

    assert hits["keys"] >= 1 and hits["ids"] >= 1, f"sentinel did not intercept fused workspace: {hits}"
    vis = _compute_visible_lens(run_args, kwargs)
    cpu_args = tuple(t.cpu() if isinstance(t, torch.Tensor) else t for t in run_args)
    ref_i, ref_s = golden(torch, *cpu_args, **kwargs)
    _assert_topk_match(out_i, out_s, ref_i, ref_s, is_dcp=False, visible_lens=vis)
