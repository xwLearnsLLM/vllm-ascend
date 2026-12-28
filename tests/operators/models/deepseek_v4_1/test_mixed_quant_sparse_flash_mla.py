"""Contract, namespace, numerical, and graph-replay tests for deepseek_v4_1.mixed_quant_sparse_flash_mla."""

import pytest
import torch

import flashinfer
from flashinfer.npu import graph_requirements
from flashinfer.operators.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.cases import golden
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
    dtype=torch.bfloat16,
    seed=0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t_total = batch * q_per_seq
    q = (torch.randn(t_total, 64, 512, generator=g) * 0.2).to(dtype).to(device)
    ori_page = 128
    ori_pages_per_seq = (ori_len + ori_page - 1) // ori_page
    ori_kv = _make_ori_records(batch * ori_pages_per_seq, ori_page, seed=seed + 10).to(device)
    ori_bt = torch.arange(batch * ori_pages_per_seq, dtype=torch.int32).reshape(batch, ori_pages_per_seq).to(device)
    cu_q = torch.arange(0, batch + 1, dtype=torch.int32).to(device) * q_per_seq
    cu_ori = torch.arange(0, batch + 1, dtype=torch.int32).to(device) * ori_len
    seq_q = torch.full((batch,), q_per_seq, dtype=torch.int32, device=device)
    seq_ori = torch.full((batch,), ori_len, dtype=torch.int32, device=device)
    sinks = torch.zeros(64, dtype=torch.float32, device=device) if with_sinks else None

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
    out, lse = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(**args, **kw)
    torch.npu.synchronize()

    ref_out, ref_lse = golden(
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
        return_softmax_lse=False,
    )
    with torch.npu.stream(torch.npu.Stream()):
        eager_out, _ = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(**args, **kw)
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=torch.npu.current_stream()):
            graph_out, _ = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla(**args, **kw)
        g.replay()
        torch.npu.synchronize()
        assert torch.allclose(eager_out.float(), graph_out.float(), atol=1e-2, rtol=1e-2)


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
