"""Contract, namespace, numerical, and graph-replay tests for deepseek_v4_1.mixed_quant_sparse_flash_mla."""

import pytest
import torch

import flashinfer
from flashinfer.npu import graph_requirements
from flashinfer.operators.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.cases import (
    golden,
    golden_with_max_logits,
)
from flashinfer.operators.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.operator import OPERATOR
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    dispatch,
    get_global_registry,
)


OP = "deepseek_v4_1.mixed_quant_sparse_flash_mla"
KERNEL_ID = "catlass_dsl/deepseek_v4_1/mixed_quant_sparse_flash_mla/Ascend950"


def _make_ori_records(pages, page_size, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vals = (torch.randn(pages, page_size, 1, 512, generator=g) * 0.25).to(torch.float8_e4m3fn)
    scales = torch.full((pages, page_size, 1, 16), 127, dtype=torch.uint8)
    return torch.cat([vals.view(torch.uint8), scales], dim=-1)


def _make_cmp_records(pages, page_size, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    nib = torch.randint(0, 16, (pages, page_size, 1, 256), generator=g, dtype=torch.uint8)
    packed = (nib & 0x0F) | ((torch.roll(nib, 1, dims=-1) & 0x0F) << 4)
    scales = torch.full((pages, page_size, 1, 32), 0x3C, dtype=torch.uint8)  # 1.0 in e4m3fn
    return torch.cat([packed, scales], dim=-1)


def _build_inputs(
    device="cpu",
    *,
    batch=2,
    q_per_seq=4,
    ori_len=160,
    cmp_len=128,
    topk=64,
    with_cmp=True,
    with_sinks=True,
    heads=64,
    dtype=torch.bfloat16,
    seed=0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t_total = batch * q_per_seq
    q = (torch.randn(t_total, heads, 512, generator=g) * 0.2).to(dtype).to(device)
    ori_page = 128
    ori_pages_per_seq = (ori_len + ori_page - 1) // ori_page
    ori_kv = _make_ori_records(batch * ori_pages_per_seq, ori_page, seed=seed + 10).to(device)
    ori_bt = torch.arange(batch * ori_pages_per_seq, dtype=torch.int32).reshape(batch, ori_pages_per_seq).to(device)
    cu_q = torch.arange(0, batch + 1, dtype=torch.int32).to(device) * q_per_seq
    cu_ori = torch.arange(0, batch + 1, dtype=torch.int32).to(device) * ori_len
    seq_q = torch.full((batch,), q_per_seq, dtype=torch.int32, device=device)
    seq_ori = torch.full((batch,), ori_len, dtype=torch.int32, device=device)
    sinks = torch.zeros(heads, dtype=torch.float32, device=device) if with_sinks else None

    if with_cmp:
        cmp_page = 128
        cmp_pages_per_seq = (cmp_len + cmp_page - 1) // cmp_page
        cmp_kv = _make_cmp_records(batch * cmp_pages_per_seq, cmp_page, seed=seed + 20).to(device)
        cmp_bt = torch.arange(batch * cmp_pages_per_seq, dtype=torch.int32).reshape(batch, cmp_pages_per_seq).to(device)
        cu_cmp = torch.arange(0, batch + 1, dtype=torch.int32).to(device) * cmp_len
        seq_cmp = torch.full((batch,), cmp_len, dtype=torch.int32, device=device)
        idx = torch.randint(0, cmp_len, (t_total, topk), generator=g, dtype=torch.int32).to(device)
        ll = torch.full((t_total,), topk, dtype=torch.int32, device=device)
    else:
        cmp_kv = cmp_bt = cu_cmp = seq_cmp = idx = ll = None

    return dict(
        q=q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        cmp_sparse_indices=idx,
        ori_block_table=ori_bt,
        cmp_block_table=cmp_bt,
        cu_seqlens_q=cu_q,
        cu_seqlens_ori_kv=cu_ori,
        cu_seqlens_cmp_kv=cu_cmp,
        seqused_q=seq_q,
        seqused_ori_kv=seq_ori,
        seqused_cmp_kv=seq_cmp,
        cmp_topk_length=ll,
        sinks=sinks,
    )


def test_model_namespace_exposure():
    assert hasattr(flashinfer, "deepseek_v4_1")
    assert hasattr(flashinfer.deepseek_v4_1, "mixed_quant_sparse_flash_mla")
    assert not hasattr(flashinfer, "mixed_quant_sparse_flash_mla")


def test_contract_and_dispatch(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    args = _build_inputs("cpu")
    args.update(
        dict(
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=512**-0.5,
            return_softmax_lse=False,
        )
    )
    inv = OPERATOR.infer(args, {})
    assert inv.outputs[0].shape == (8, 64, 512)
    assert inv.outputs[1].shape == (0,)
    inv_full = OPERATOR.infer(dict(args, return_softmax_lse=True), {})
    assert inv_full.outputs[1].shape == (8, 64)
    out_buf = torch.empty((8, 64, 512), dtype=torch.bfloat16)
    lse_stats = torch.empty((2, 8, 64), dtype=torch.float32)
    inv_ext = OPERATOR.infer(dict(args, return_softmax_lse=True, out=(out_buf, lse_stats)), {})
    assert inv_ext.outputs[1].shape == (2, 8, 64)

    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.AOT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL_ID) == (GraphCapability.CAPTURE_SAFE, ())

    with pytest.raises(ValueError):
        bad = dict(args, cmp_ratio=3)
        OPERATOR.infer(bad, {})

    with pytest.raises(DispatchError):
        from flashinfer.runtime import InputSignature

        sig = InputSignature(
            OP, ("bfloat16", "uint8"), ((8, 64, 512), (2, 128, 1, 528)), {"tensor_contract": "supported"}
        )
        dispatch(sig, HardwareSignature("Ascend910B", 32), backend="catlass_dsl")


def _require_npu():
    try:
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            pytest.skip("NPU not available")
    except Exception:
        pytest.skip("torch_npu not available")


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "with_cmp,ori_win_right,return_lse",
    [
        (False, 0, False),
        (True, 0, False),
        (True, 127, True),
    ],
)
def test_npu_numerical_acceptance(with_cmp, ori_win_right, return_lse, dtype):
    _require_npu()
    args = _build_inputs("npu", with_cmp=with_cmp, dtype=dtype, seed=42 + int(with_cmp) + ori_win_right)
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=ori_win_right,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        out, lse, max_logits = _call_ext(args, kw)
    else:
        out, lse = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(**args, **kw)
        max_logits = None
    torch.npu.synchronize()

    ref_out, ref_lse, ref_max = golden_with_max_logits(
        torch,
        args["q"],
        args["ori_kv"],
        args["cmp_kv"],
        args["cmp_sparse_indices"],
        args["ori_block_table"],
        args["cmp_block_table"],
        args["cu_seqlens_q"],
        args["cu_seqlens_ori_kv"],
        args["cu_seqlens_cmp_kv"],
        args["seqused_q"],
        args["seqused_ori_kv"],
        args["seqused_cmp_kv"],
        args["cmp_topk_length"],
        args["sinks"],
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=ori_win_right,
        softmax_scale=512**-0.5,
        return_softmax_lse=return_lse,
    )
    assert out.dtype == dtype
    cos = torch.nn.functional.cosine_similarity(out.cpu().float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos >= 0.99, f"cosine too low: {cos}"
    if return_lse:
        assert lse.shape == (8, 64)
        assert torch.allclose(lse.cpu(), ref_lse, atol=0.15, rtol=0.05)
        assert max_logits.shape == (8, 64)
        assert torch.allclose(max_logits.cpu(), ref_max, atol=0.3, rtol=0.05)
    else:
        assert tuple(lse.shape) == (0,)


@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_matches_eager():
    _require_npu()
    args = _build_inputs("npu", with_cmp=True, seed=99)
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    with torch.npu.stream(torch.npu.Stream()):
        e_out_buf = torch.empty_like(args["q"])
        e_stats = torch.empty((2, 8, 64), dtype=torch.float32, device=args["q"].device)
        eager_out, eager_stats = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(
            **args, **kw, out=(e_out_buf, e_stats)
        )
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        g_out_buf = torch.empty_like(args["q"])
        g_stats = torch.empty((2, 8, 64), dtype=torch.float32, device=args["q"].device)
        with torch.npu.graph(g, stream=torch.npu.current_stream()):
            graph_out, graph_stats = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(
                **args, **kw, out=(g_out_buf, g_stats)
            )
        g.replay()
        torch.npu.synchronize()
        assert torch.allclose(eager_out.float(), graph_out.float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(eager_stats[0].cpu(), graph_stats[0].cpu(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(eager_stats[1].cpu(), graph_stats[1].cpu(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("with_cmp", [False, True])
@pytest.mark.parametrize("inference, use_cu", [(False, True), (True, True), (True, False)])
def test_replay_query_boundaries(with_cmp, inference, use_cu):
    """A graph warmed up with [4, 4] must read the current request boundaries."""
    _require_npu()
    cpu = _build_inputs("cpu", with_cmp=with_cmp, topk=128, seed=71)
    _check_replay_boundaries(cpu, ([6, 2], [2, 6], [4, 4]), inference=inference, use_cu=use_cu)


@pytest.mark.parametrize("with_cmp", [False, True])
def test_replay_batched_decode(with_cmp):
    """Replay the same 552-row graph with mixed lengths, a padded tail and a full batch again."""
    _require_npu()
    cpu = _build_inputs("cpu", batch=92, q_per_seq=6, with_cmp=with_cmp, cmp_len=512, topk=512, seed=83)
    lengths = ([11, 1] * 46, [6, 1] * 45 + [0, 0], [1] * 7 + [0] * 85, [6] * 92)
    _check_replay_boundaries(cpu, lengths, inference=True, use_cu=True)


@pytest.mark.parametrize("with_cmp", [False, True])
@pytest.mark.parametrize("batch", [2, 92])
def test_replay_original_window_limit(batch, with_cmp):
    _require_npu()
    cpu = _build_inputs("cpu", batch=batch, q_per_seq=6, with_cmp=with_cmp, topk=128, seed=74)
    cpu["ori_topk_length"] = torch.full((batch * 6, 1), 128, dtype=torch.int32)
    _check_replay_boundaries(cpu, ([11, 1] * (batch // 2), [6] * batch), inference=True, use_cu=True)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("route", ["swa", "c1", "c2", "draft"])
@torch.inference_mode()
def test_live_record_executor_reuse(monkeypatch, route):
    """Changing T, batch and KV pool capacity must not specialize another live executor."""
    _require_npu()
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla import kernels

    monkeypatch.setattr(kernels, "_EXECUTOR_CACHE", {})
    draft = route == "draft"
    compressed = route in ("c1", "c2")
    kw = dict(
        cmp_ratio=2 if route == "c2" else 1,
        ori_mask_mode=5 if draft else 4,
        ori_win_left=128 if draft else 127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
    )
    fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    # Include T=1, the former split-K interval, the old 128-row cutoff and empty requests.
    for spans in ((1,), (6, 0, 1, 0), (29,), (64, 64), (129,)):
        n, batch = sum(spans), len(spans)
        cpu = _build_inputs(batch=batch, q_per_seq=max(spans), ori_len=263, cmp_len=512, topk=512, with_cmp=compressed)
        cpu["seqused_q"] = None
        cpu["cu_seqlens_q"][1:] = torch.tensor(spans).cumsum(0)
        cpu["q"] = cpu["q"][:n]
        if not draft:
            cpu["ori_topk_length"] = torch.full((n, 1), 128, dtype=torch.int32)
            cpu["ori_topk_length"][1::2] = 73
        if compressed:
            cpu["cmp_sparse_indices"] = cpu["cmp_sparse_indices"][:n]
            cpu["cmp_topk_length"] = cpu["cmp_topk_length"][:n]
            cpu["cmp_topk_length"][1::3] = 41
        if route == "c2":
            cpu["cmp_kv"] = cpu["cmp_kv"].reshape(-1, 64, 1, 288)
            table = cpu["cmp_block_table"]
            cpu["cmp_block_table"] = torch.stack((2 * table, 2 * table + 1), dim=-1).view(batch, -1)
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        out, _ = fn(**args, **kw)
        ref, _ = golden(torch, **cpu, **kw)
        cos = torch.nn.functional.cosine_similarity(out.cpu().float().flatten(1), ref.float().flatten(1), dim=1)
        assert cos.min() > 0.99, (route, spans, cos.min())
        assert len(kernels._EXECUTOR_CACHE) == 1, (route, spans)


@pytest.mark.parametrize("with_cmp", [False, True])
def test_layer_local_attention_storage(with_cmp):
    """Live memory must not grow with each fresh Q and set of sparse indices."""
    _require_npu()
    with torch.inference_mode():
        args = _build_inputs("npu", batch=1, q_per_seq=128, with_cmp=with_cmp, cmp_len=512, topk=512)
        args["seqused_q"] = None
        args["ori_topk_length"] = torch.full((128, 1), 128, dtype=torch.int32, device="npu")
        kw = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0, softmax_scale=512**-0.5)
        fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla

        def layer():
            current = dict(args, q=args["q"].clone())
            if with_cmp:
                current["cmp_sparse_indices"] = args["cmp_sparse_indices"].clone()
            return fn(**current, **kw)[0]

        ref = layer()
        torch.npu.synchronize()
        baseline = torch.npu.memory_allocated()
        for _ in range(8):
            out = layer()
            torch.testing.assert_close(out, ref)
            del out
        torch.npu.synchronize()
        # Allow small metadata allocations, but less than a single query.
        assert torch.npu.memory_allocated() - baseline < args["q"].numel() * args["q"].element_size()


def _check_replay_boundaries(cpu, lengths, *, inference, use_cu):
    cpu["seqused_q" if use_cu else "cu_seqlens_q"] = None
    kw = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0, softmax_scale=512**-0.5)
    fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    with torch.inference_mode(inference), torch.npu.stream(torch.npu.Stream()):
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        dst = (torch.empty_like(args["q"]), torch.empty(0, device="npu", dtype=torch.float32))
        fn(**args, **kw, out=dst)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out, _ = fn(**args, **kw, out=dst)
        key = "cu_seqlens_q" if use_cu else "seqused_q"
        for spans in lengths:
            used = torch.tensor(spans, dtype=torch.int32)
            if use_cu:
                cpu[key][1:].copy_(used.cumsum(0))
            else:
                cpu[key].copy_(used)
            args[key].copy_(cpu[key])
            if "ori_topk_length" in cpu:
                limit = cpu["ori_topk_length"]
                limit.copy_(torch.arange(limit.shape[0], dtype=torch.int32)[:, None] % 129)
                if spans[0] == 6:
                    limit.fill_(128)
                args["ori_topk_length"].copy_(limit)
            out.fill_(float("nan"))
            graph.replay()
            ref, _ = golden(torch, **cpu, **kw)
            n = sum(spans)
            cos = torch.nn.functional.cosine_similarity(
                out[:n].cpu().float().flatten(1), ref[:n].float().flatten(1), dim=1
            )
            if "ori_topk_length" in cpu:
                empty = ref[:n].flatten(1).count_nonzero(dim=1) == 0
                assert torch.count_nonzero(out[:n].cpu()[empty]) == 0
                cos = cos[~empty]
            assert cos.min() > 0.99, (spans, cos)


@pytest.mark.parametrize("with_cmp", [False, True])
def test_fixed_query_span_decode(with_cmp):
    _require_npu()
    cpu = _build_inputs("cpu", batch=6, q_per_seq=6, with_cmp=with_cmp, topk=128, seed=73)
    kw = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0, softmax_scale=512**-0.5)
    ref, _ = golden(torch, **cpu, **kw)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
        fn(**args, **kw)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out, _ = fn(**args, **kw)
        graph.replay()
        cos = torch.nn.functional.cosine_similarity(out.cpu().float().flatten(1), ref.float().flatten(1), dim=1)
        assert cos.min() > 0.99


def test_capture_wide_window_with_fresh_output():
    """An uncached output must not trigger a host read to select active KV pages."""
    _require_npu()
    cpu = _build_inputs("cpu", with_cmp=False, ori_len=640, seed=81)
    kw = dict(ori_mask_mode=4, ori_win_left=513, ori_win_right=0, softmax_scale=512**-0.5)
    fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        fn(**args, **kw)
        dst = (torch.empty_like(args["q"]), torch.empty(0, device="npu", dtype=torch.float32))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out, _ = fn(**args, **kw, out=dst)
        for split in (6, 2):
            cpu["cu_seqlens_q"][1] = split
            cpu["seqused_q"].copy_(torch.tensor([split, 8 - split], dtype=torch.int32))
            for key in ("cu_seqlens_q", "seqused_q"):
                args[key].copy_(cpu[key])
            graph.replay()
            ref, _ = golden(torch, **cpu, **kw)
            torch.testing.assert_close(out.float().cpu(), ref.float(), atol=1e-2, rtol=1e-2)


def test_replay_single_padded_request():
    _require_npu()
    cpu = _build_inputs("cpu", batch=1, q_per_seq=6, topk=128, seed=89)
    kw = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0, softmax_scale=512**-0.5)
    fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        dst = (torch.empty_like(args["q"]), torch.empty(0, device="npu", dtype=torch.float32))
        fn(**args, **kw, out=dst)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out, _ = fn(**args, **kw, out=dst)
        for length in (2, 6):
            cpu["cu_seqlens_q"][1] = length
            cpu["seqused_q"][0] = length
            args["cu_seqlens_q"].copy_(cpu["cu_seqlens_q"])
            args["seqused_q"].copy_(cpu["seqused_q"])
            graph.replay()
            ref, _ = golden(torch, **cpu, **kw)
            torch.testing.assert_close(out[:length].float().cpu(), ref[:length].float(), atol=1e-2, rtol=1e-2)


def test_empty_warmup_then_nonempty_kv():
    _require_npu()
    cpu = _build_inputs("cpu", with_cmp=False, seed=91)
    kw = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0, softmax_scale=512**-0.5)
    ref, _ = golden(torch, **cpu, **kw)
    fn = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        args = {k: v.npu() if v is not None else None for k, v in cpu.items()}
        dst = (torch.empty_like(args["q"]), torch.empty(0, device="npu", dtype=torch.float32))
        args["seqused_ori_kv"].zero_()
        args["cu_seqlens_ori_kv"].zero_()
        empty, _ = fn(**args, **kw, out=dst)
        assert torch.count_nonzero(empty.cpu()) == 0
        args["seqused_ori_kv"].copy_(cpu["seqused_ori_kv"])
        args["cu_seqlens_ori_kv"].copy_(cpu["cu_seqlens_ori_kv"])
        out, _ = fn(**args, **kw, out=dst)
        torch.testing.assert_close(out.float().cpu(), ref.float(), atol=1e-2, rtol=1e-2)


def _make_strided_axis0(tensor):
    buf = torch.empty((tensor.shape[0] * 2, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
    buf[::2].copy_(tensor)
    return buf[::2]


def test_noncontiguous_pa_bbnd_axis0_contract_and_rejections():
    args = _build_inputs("cpu")
    args["ori_kv"] = _make_strided_axis0(args["ori_kv"])
    args["cmp_kv"] = _make_strided_axis0(args["cmp_kv"])
    assert not args["ori_kv"].is_contiguous()
    assert not args["cmp_kv"].is_contiguous()
    args.update(
        dict(
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=512**-0.5,
            return_softmax_lse=False,
        )
    )
    inv = OPERATOR.infer(args, {})
    assert inv.outputs[0].shape == (8, 64, 512)

    bad_q = dict(args, q=_make_strided_axis0(args["q"]))
    with pytest.raises(ValueError, match="q must be contiguous"):
        OPERATOR.infer(bad_q, {})

    ori = args["ori_kv"]
    bad_buf = torch.empty((ori.shape[0], ori.shape[1] * 2, ori.shape[2], ori.shape[3]), dtype=ori.dtype)
    bad_inner = dict(args, ori_kv=bad_buf[:, ::2, :, :])
    with pytest.raises(ValueError, match=r"PA_BBND records must be contiguous on dims 1\.\.3"):
        OPERATOR.infer(bad_inner, {})


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("with_cmp", [False, True])
def test_npu_noncontiguous_pa_bbnd_axis0(with_cmp):
    _require_npu()
    args = _build_inputs("npu", with_cmp=with_cmp, seed=77 + int(with_cmp))
    args["ori_kv"] = _make_strided_axis0(args["ori_kv"])
    if with_cmp:
        args["cmp_kv"] = _make_strided_axis0(args["cmp_kv"])
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=False,
    )
    out, _ = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(**args, **kw)
    torch.npu.synchronize()

    ref_out, _ = golden(
        torch,
        args["q"],
        args["ori_kv"],
        args["cmp_kv"],
        args["cmp_sparse_indices"],
        args["ori_block_table"],
        args["cmp_block_table"],
        args["cu_seqlens_q"],
        args["cu_seqlens_ori_kv"],
        args["cu_seqlens_cmp_kv"],
        args["seqused_q"],
        args["seqused_ori_kv"],
        args["seqused_cmp_kv"],
        args["cmp_topk_length"],
        args["sinks"],
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
        return_softmax_lse=False,
    )
    cos = torch.nn.functional.cosine_similarity(out.cpu().float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos >= 0.99, f"cosine too low: {cos}"


def _call_ext(args, kw):
    """通过预分配扩展 lse 输出缓冲 [2, T, H] 请求 (out, lse, max_logits)。"""
    kw = dict(kw)
    kw.pop("return_softmax_lse", None)
    q = args["q"]
    layout_q = kw.get("layout_q", "TND")
    if layout_q == "TND":
        total_rows = int(q.shape[0])
        heads = int(q.shape[1])
    else:
        total_rows = int(q.shape[0]) * int(q.shape[1])
        heads = int(q.shape[2])
    out_buf = torch.empty_like(q)
    lse_stats = torch.empty((2, total_rows, heads), dtype=torch.float32, device=q.device)
    out, stats = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(
        **args, **kw, return_softmax_lse=True, out=(out_buf, lse_stats)
    )
    return out, stats[1].clone(), stats[0].clone()


def _assert_lse_max_match(out, lse, max_logits, ref_out, ref_lse, ref_max, *, allow_zero_out=False):
    out_f = out.cpu().float().reshape(ref_out.shape)
    if allow_zero_out:
        assert torch.equal(out_f, torch.zeros_like(out_f)), "atol mismatched non-zero out"
    else:
        cos = torch.nn.functional.cosine_similarity(out_f.flatten(), ref_out.float().flatten(), dim=0).item()
        assert cos >= 0.99, f"cosine too low: {cos}"
    lse_c = lse.cpu()
    ref_lse = ref_lse.float()
    inf_mask = torch.isinf(ref_lse)
    if inf_mask.any():
        assert torch.equal(torch.isinf(lse_c) & (lse_c > 0), inf_mask & (ref_lse > 0)), "empty row lse must be +inf"
        fin = ~inf_mask
        if fin.any():
            assert torch.allclose(lse_c[fin], ref_lse[fin], atol=0.15, rtol=0.05)
    else:
        assert torch.allclose(lse_c, ref_lse, atol=0.15, rtol=0.05)
    max_c = max_logits.cpu()
    ref_max = ref_max.float()
    neg_inf_mask = torch.isneginf(ref_max)
    if neg_inf_mask.any():
        assert torch.equal(torch.isneginf(max_c), neg_inf_mask), "empty row max_logits must be -inf"
        fin = ~neg_inf_mask
        if fin.any():
            assert torch.allclose(max_c[fin], ref_max[fin], atol=0.3, rtol=0.05)
    else:
        assert torch.allclose(max_c, ref_max, atol=0.3, rtol=0.05)


@pytest.mark.parametrize("with_cmp", [False, True])
@pytest.mark.parametrize("sink_kind", ["none", "finite", "pos_inf", "neg_inf"])
def test_npu_lse_max_logits_sink_alignment(with_cmp, sink_kind):
    _require_npu()
    args = _build_inputs("npu", with_cmp=with_cmp, seed=123 + int(with_cmp))
    if sink_kind == "none":
        args["sinks"] = None
    elif sink_kind == "finite":
        args["sinks"] = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32, device="npu")
    elif sink_kind == "pos_inf":
        args["sinks"] = torch.full((64,), float("inf"), dtype=torch.float32, device="npu")
    else:
        args["sinks"] = torch.full((64,), float("-inf"), dtype=torch.float32, device="npu")
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    out, lse, max_logits = _call_ext(args, kw)
    torch.npu.synchronize()
    ref_out, ref_lse, ref_max = golden_with_max_logits(
        torch,
        args["q"].cpu(),
        args["ori_kv"].cpu(),
        None if args["cmp_kv"] is None else args["cmp_kv"].cpu(),
        None if args["cmp_sparse_indices"] is None else args["cmp_sparse_indices"].cpu(),
        args["ori_block_table"].cpu(),
        None if args["cmp_block_table"] is None else args["cmp_block_table"].cpu(),
        args["cu_seqlens_q"].cpu(),
        args["cu_seqlens_ori_kv"].cpu(),
        None if args["cu_seqlens_cmp_kv"] is None else args["cu_seqlens_cmp_kv"].cpu(),
        args["seqused_q"].cpu(),
        args["seqused_ori_kv"].cpu(),
        None if args["seqused_cmp_kv"] is None else args["seqused_cmp_kv"].cpu(),
        None if args["cmp_topk_length"] is None else args["cmp_topk_length"].cpu(),
        None if args["sinks"] is None else args["sinks"].cpu(),
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    _assert_lse_max_match(out, lse, max_logits, ref_out, ref_lse, ref_max, allow_zero_out=(sink_kind == "pos_inf"))


@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize("empty_mode", ["topk_zero", "all_invalid"])
def test_npu_no_visible_kv_alignment(heads, empty_mode):
    _require_npu()
    args = _build_inputs("npu", batch=1, q_per_seq=4, ori_len=2, cmp_len=128, topk=64, heads=heads, seed=31 + heads)
    if empty_mode == "topk_zero":
        args["cmp_topk_length"] = torch.zeros(4, dtype=torch.int32, device="npu")
    else:
        args["cmp_sparse_indices"].fill_(-1)
        args["cmp_topk_length"] = torch.full((4,), 64, dtype=torch.int32, device="npu")
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    out, lse, max_logits = _call_ext(args, kw)
    torch.npu.synchronize()
    ref_out, ref_lse, ref_max = golden_with_max_logits(
        torch,
        args["q"].cpu(),
        args["ori_kv"].cpu(),
        args["cmp_kv"].cpu(),
        args["cmp_sparse_indices"].cpu(),
        args["ori_block_table"].cpu(),
        args["cmp_block_table"].cpu(),
        args["cu_seqlens_q"].cpu(),
        args["cu_seqlens_ori_kv"].cpu(),
        args["cu_seqlens_cmp_kv"].cpu(),
        args["seqused_q"].cpu(),
        args["seqused_ori_kv"].cpu(),
        args["seqused_cmp_kv"].cpu(),
        args["cmp_topk_length"].cpu(),
        args["sinks"].cpu(),
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    # 前两行 h<=0 无可见 KV。
    assert torch.isinf(lse.cpu()[:2]).all() and (lse.cpu()[:2] > 0).all()
    assert torch.isneginf(max_logits.cpu()[:2]).all()
    assert torch.equal(out.cpu()[:2].float(), torch.zeros_like(out.cpu()[:2].float()))
    _assert_lse_max_match(out, lse, max_logits, ref_out, ref_lse, ref_max)


def test_npu_small_head_lse_max_alignment():
    _require_npu()
    args = _build_inputs("npu", batch=1, q_per_seq=2, ori_len=32, cmp_len=32, topk=16, heads=1, seed=91)
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    out, lse, max_logits = _call_ext(args, kw)
    torch.npu.synchronize()
    ref_out, ref_lse, ref_max = golden_with_max_logits(
        torch,
        args["q"].cpu(),
        args["ori_kv"].cpu(),
        args["cmp_kv"].cpu(),
        args["cmp_sparse_indices"].cpu(),
        args["ori_block_table"].cpu(),
        args["cmp_block_table"].cpu(),
        args["cu_seqlens_q"].cpu(),
        args["cu_seqlens_ori_kv"].cpu(),
        args["cu_seqlens_cmp_kv"].cpu(),
        args["seqused_q"].cpu(),
        args["seqused_ori_kv"].cpu(),
        args["seqused_cmp_kv"].cpu(),
        args["cmp_topk_length"].cpu(),
        args["sinks"].cpu(),
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    assert out.shape == (2, 1, 512)
    assert lse.shape == (2, 1) and max_logits.shape == (2, 1)
    _assert_lse_max_match(out, lse, max_logits, ref_out, ref_lse, ref_max)


@pytest.mark.parametrize("heads", [64, 32])
def test_npu_partial_invalid_sparse_indices(heads):
    _require_npu()
    args = _build_inputs("npu", batch=1, q_per_seq=4, ori_len=8, cmp_len=128, topk=64, heads=heads, seed=77 + heads)
    idx = args["cmp_sparse_indices"]
    idx[:, ::2] = -1
    idx[:, 3] = 128  # >= cmp_len, must be ignored
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    out, lse, max_logits = _call_ext(args, kw)
    torch.npu.synchronize()
    ref_out, ref_lse, ref_max = golden_with_max_logits(
        torch,
        args["q"].cpu(),
        args["ori_kv"].cpu(),
        args["cmp_kv"].cpu(),
        args["cmp_sparse_indices"].cpu(),
        args["ori_block_table"].cpu(),
        args["cmp_block_table"].cpu(),
        args["cu_seqlens_q"].cpu(),
        args["cu_seqlens_ori_kv"].cpu(),
        args["cu_seqlens_cmp_kv"].cpu(),
        args["seqused_q"].cpu(),
        args["seqused_ori_kv"].cpu(),
        args["seqused_cmp_kv"].cpu(),
        args["cmp_topk_length"].cpu(),
        args["sinks"].cpu(),
        cmp_ratio=1,
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    _assert_lse_max_match(out, lse, max_logits, ref_out, ref_lse, ref_max)


def test_npu_all_empty_kv_short_circuit():
    _require_npu()
    args = _build_inputs("npu", batch=2, q_per_seq=4, ori_len=0, topk=0, with_cmp=False, seed=55)
    kw = dict(
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=512**-0.5,
        return_softmax_lse=True,
    )
    out, lse, max_logits = _call_ext(args, kw)
    torch.npu.synchronize()
    assert out.shape == (8, 64, 512)
    assert torch.equal(out.cpu().float(), torch.zeros(8, 64, 512))
    assert lse.shape == (8, 64) and torch.isinf(lse.cpu()).all() and (lse.cpu() > 0).all()
    assert max_logits.shape == (8, 64) and torch.isneginf(max_logits.cpu()).all()
