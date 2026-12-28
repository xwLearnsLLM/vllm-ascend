"""Graph-mode verification for qwen.mega_gdn_prefill (NPUGraph, torch.compile, npugraph_ex)."""

import pytest
import torch

import flashinfer
from flashinfer.operators.models.qwen.mega_gdn_prefill.operator import TENSORS
from flashinfer.runtime import GraphCapability, SchemaError, get_global_registry


def _nd_clone(tensor):
    import torch_npu

    return torch_npu.npu_format_cast(tensor.clone(), 2)


def _make_case(
    H=2048,
    K=16,
    V=32,
    T=64,
    M=8,
    L=6,
    layout="interleaved",
    quant_mask=0,
    slots=(0, 1),
    starts=(0, 32, 64),
    initial=(False, True),
    seed=42,
    cpu_meta=False,
):
    import torch_npu

    torch.manual_seed(seed)
    C, Z = (2 * K + V) * 128, V * 128
    dev = "npu:0"
    bf = torch.bfloat16
    meta_dev = "cpu" if cpu_meta else dev

    def proj(in_f, out_f, bit):
        if quant_mask & bit:
            w = torch.randint(-64, 64, (in_f, out_f), dtype=torch.int8, device=dev)
            s = (torch.randn(out_f, dtype=bf, device=dev) * 0.01).contiguous()
            return w, s
        return (torch.randn(out_f, in_f, dtype=bf, device=dev) * 0.02).contiguous(), None

    qw, qs = proj(H, C + Z, 1)
    bw, bs = proj(H, 2 * V, 2)
    ow, os_ = proj(Z, H, 4)
    sc = torch_npu.npu_format_cast(torch.randn(M, V, 128, 128, dtype=torch.float32, device=dev) * 0.01, 2)
    cc = torch_npu.npu_format_cast(torch.randn(M, L, C, dtype=bf, device=dev) * 0.01, 2)
    return dict(
        x=(torch.randn(T, H, dtype=bf, device=dev) * 0.1).contiguous(),
        qkvz_weight=qw,
        qkvz_scale=qs,
        ba_weight=bw,
        ba_scale=bs,
        conv_weight=(torch.randn(4, C, dtype=bf, device=dev) * 0.05).contiguous(),
        a_log=(torch.randn(V, dtype=torch.float32, device=dev) * 0.1).contiguous(),
        dt_bias=(torch.randn(V, dtype=torch.float32, device=dev) * 0.1).contiguous(),
        gated_norm_weight=torch.ones(128, dtype=bf, device=dev),
        out_proj_weight=ow,
        out_proj_scale=os_,
        conv_cache=cc,
        ssm_cache=sc,
        state_indices=torch.tensor(slots, dtype=torch.int32, device=meta_dev),
        has_initial_state=torch.tensor(initial, dtype=torch.bool, device=dev),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=meta_dev),
        num_k_heads=K,
        num_v_heads=V,
        qkvz_layout=layout,
        eps=1e-6,
    )


def test_graph_capability_declared_capture_safe():
    registry = get_global_registry()
    found = [d for d in registry.descriptors() if d.op == "qwen.mega_gdn_prefill" and d.backend.value == "ascendc"]
    assert found, "no ascendc mega_gdn_prefill descriptors registered"
    for desc in found:
        assert desc.graph_capability == GraphCapability.CAPTURE_SAFE


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            H=2048,
            K=16,
            V=32,
            T=64,
            M=8,
            L=6,
            layout="interleaved",
            quant_mask=0,
            slots=(0, 1),
            starts=(0, 32, 64),
            initial=(False, False),
        ),
        dict(
            H=2048,
            K=16,
            V=32,
            T=64,
            M=8,
            L=6,
            layout="interleaved",
            quant_mask=7,
            slots=(0, 1),
            starts=(0, 32, 64),
            initial=(False, True),
        ),
        dict(
            H=5120,
            K=8,
            V=24,
            T=128,
            M=12,
            L=7,
            layout="flat",
            quant_mask=7,
            slots=(0, 1, 2, 3, 4, 5),
            starts=(0, 20, 40, 60, 80, 100, 128),
            initial=(True, False, True, False, True, False),
        ),
        dict(
            H=4096, K=2, V=8, T=128, M=8, L=6, layout="flat", quant_mask=7, slots=(0,), starts=(0, 128), initial=(True,)
        ),
    ],
)
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_npu_graph_capture_and_dynamic_inplace_replay(aot_runtime, cfg):
    import torch_npu  # noqa: F401

    c = _make_case(**cfg)
    cc_orig = _nd_clone(c["conv_cache"])
    sc_orig = _nd_clone(c["ssm_cache"])
    out_buf = torch.empty_like(c["x"])

    flashinfer.qwen.mega_gdn_prefill(**c, out=out_buf)
    torch.npu.synchronize()

    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        flashinfer.qwen.mega_gdn_prefill(**c, out=out_buf)
    torch.npu.synchronize()

    # Dynamic replay with in-place updated x, state_indices, has_initial_state, query_start_loc
    torch.manual_seed(999)
    n_req = len(cfg["slots"])
    new_slots = [cfg["M"] - 1 - i for i in range(n_req)]
    new_init = [not v for v in cfg["initial"]]
    if n_req == 1:
        new_starts = [0, cfg["T"]]
    elif n_req == 2:
        new_starts = [0, 17, cfg["T"]]
    else:
        step = cfg["T"] // (n_req + 1)
        new_starts = [0] + [step * (i + 1) + 7 for i in range(n_req - 1)] + [cfg["T"]]

    c["x"].copy_(torch.randn_like(c["x"]) * 0.1)
    c["state_indices"].copy_(torch.tensor(new_slots, dtype=torch.int32, device="npu:0"))
    c["has_initial_state"].copy_(torch.tensor(new_init, dtype=torch.bool, device="npu:0"))
    c["query_start_loc"].copy_(torch.tensor(new_starts, dtype=torch.int32, device="npu:0"))
    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    out_buf.zero_()
    g.replay()
    torch.npu.synchronize()

    ref_cc, ref_sc = _nd_clone(cc_orig), _nd_clone(sc_orig)
    ref_inputs = {**c, "conv_cache": ref_cc, "ssm_cache": ref_sc}
    y_ref = flashinfer.qwen.mega_gdn_prefill(**ref_inputs)
    torch.npu.synchronize()
    assert torch.equal(out_buf, y_ref)
    assert torch.equal(c["conv_cache"], ref_cc)
    assert torch.equal(c["ssm_cache"], ref_sc)


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_npu_graph_rejects_cpu_metadata(aot_runtime):
    import torch_npu  # noqa: F401

    c = _make_case(cpu_meta=True)
    flashinfer.qwen.mega_gdn_prefill(**c)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with pytest.raises(SchemaError, match="must be on NPU during graph capture"):
        with torch.npu.graph(g):
            flashinfer.qwen.mega_gdn_prefill(**c)


@pytest.mark.parametrize("backend", ["eager", "inductor", "npugraph_ex"])
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_torch_compile_fullgraph_zero_breaks(aot_runtime, backend):
    import torch_npu  # noqa: F401

    def fn(x, qw, qs, bw, bs, cw, al, dt, gn, ow, os_, cc, sc, si, hi, qsl):
        return flashinfer.qwen.mega_gdn_prefill(
            x,
            qw,
            qs,
            bw,
            bs,
            cw,
            al,
            dt,
            gn,
            ow,
            os_,
            cc,
            sc,
            si,
            hi,
            qsl,
            num_k_heads=16,
            num_v_heads=32,
            qkvz_layout="interleaved",
            eps=1e-6,
        )

    c = _make_case()
    cc_orig, sc_orig = _nd_clone(c["conv_cache"]), _nd_clone(c["ssm_cache"])
    cc_ref, sc_ref = _nd_clone(cc_orig), _nd_clone(sc_orig)
    y_eager = fn(*[cc_ref if k == "conv_cache" else sc_ref if k == "ssm_cache" else c[k] for k in TENSORS])
    torch.npu.synchronize()

    cc_exp, sc_exp = _nd_clone(cc_orig), _nd_clone(sc_orig)
    exp = torch._dynamo.explain(fn)(
        *[cc_exp if k == "conv_cache" else sc_exp if k == "ssm_cache" else c[k] for k in TENSORS]
    )
    assert exp.graph_count == 1
    assert exp.graph_break_count == 0

    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    # npugraph_ex checkpoints its memory pool immediately after capture.
    # Queued ACLNN submissions can still hold events on those blocks.
    queue = torch.npu.get_task_queue_enable() if backend == "npugraph_ex" else None
    try:
        if queue:
            torch.npu.set_task_queue_enable(0)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        y_comp = compiled(*[c[k] for k in TENSORS])
        torch.npu.synchronize()
    finally:
        if queue:
            torch.npu.set_task_queue_enable(queue)
    assert torch.equal(y_comp, y_eager)
    assert torch.equal(c["conv_cache"], cc_ref)
    assert torch.equal(c["ssm_cache"], sc_ref)


@pytest.mark.parametrize(
    ("cfg", "n_cap", "t_real", "pad_starts", "pad_slots", "pad_init"),
    [
        (
            dict(H=2048, K=16, V=32, T=128, M=8, L=6, layout="interleaved", quant_mask=0),
            4,
            120,
            [0, 50, 120, 120, 120],
            [3, 5, 0, -1],
            [False, True, True, True],
        ),
        (
            dict(H=4096, K=2, V=8, T=128, M=8, L=6, layout="flat", quant_mask=7),
            4,
            120,
            [0, 0, 50, 50, 120],
            [-1, 3, 0, 5],
            [True, False, True, True],
        ),
        (
            dict(H=5120, K=8, V=24, T=1024, M=12, L=7, layout="flat", quant_mask=7),
            6,
            300,
            [0, 100, 100, 300, 300, 300, 300],
            [4, -1, 9, 0, 0, -1],
            [False, True, True, False, True, False],
        ),
    ],
)
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_npu_graph_padded_tokens_and_empty_requests(aot_runtime, cfg, n_cap, t_real, pad_starts, pad_slots, pad_init):
    import torch_npu  # noqa: F401

    t_cap = cfg["T"]
    step = t_cap // n_cap
    cap_starts = tuple(i * step for i in range(n_cap)) + (t_cap,)
    cap_slots = tuple(range(n_cap))
    cap_init = tuple(False for _ in range(n_cap))
    c = _make_case(**cfg, slots=cap_slots, starts=cap_starts, initial=cap_init)
    cc_orig, sc_orig = _nd_clone(c["conv_cache"]), _nd_clone(c["ssm_cache"])
    out_buf = torch.empty_like(c["x"])

    flashinfer.qwen.mega_gdn_prefill(**c, out=out_buf)
    torch.npu.synchronize()
    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        flashinfer.qwen.mega_gdn_prefill(**c, out=out_buf)
    torch.npu.synchronize()

    real_x = c["x"][:t_real].clone()
    c["x"][t_real:].fill_(1e4)
    c["state_indices"].copy_(torch.tensor(pad_slots, dtype=torch.int32, device="npu:0"))
    c["has_initial_state"].copy_(torch.tensor(pad_init, dtype=torch.bool, device="npu:0"))
    c["query_start_loc"].copy_(torch.tensor(pad_starts, dtype=torch.int32, device="npu:0"))
    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    out_buf.zero_()
    g.replay()
    torch.npu.synchronize()

    act_slots, act_init, act_starts = [], [], [0]
    for s, ini, a0, a1 in zip(pad_slots, pad_init, pad_starts, pad_starts[1:]):
        if a1 > a0:
            act_slots.append(s)
            act_init.append(ini)
            act_starts.append(act_starts[-1] + (a1 - a0))
    ref_cc, ref_sc = _nd_clone(cc_orig), _nd_clone(sc_orig)
    ref_inputs = {
        **c,
        "x": real_x.contiguous(),
        "conv_cache": ref_cc,
        "ssm_cache": ref_sc,
        "state_indices": torch.tensor(act_slots, dtype=torch.int32, device="npu:0"),
        "has_initial_state": torch.tensor(act_init, dtype=torch.bool, device="npu:0"),
        "query_start_loc": torch.tensor(act_starts, dtype=torch.int32, device="npu:0"),
    }
    y_ref = flashinfer.qwen.mega_gdn_prefill(**ref_inputs)
    torch.npu.synchronize()
    assert torch.equal(out_buf[:t_real], y_ref)
    for s in act_slots:
        assert torch.equal(c["conv_cache"][s], ref_cc[s])
        assert torch.equal(c["ssm_cache"][s], ref_sc[s])
    for s in range(cfg["M"]):
        if s not in act_slots:
            assert torch.equal(c["conv_cache"][s], cc_orig[s])
            assert torch.equal(c["ssm_cache"][s], sc_orig[s])

    # All-padding zero-token batch replay must leave all caches untouched.
    c["query_start_loc"].zero_()
    c["state_indices"].fill_(-1)
    c["conv_cache"].copy_(cc_orig)
    c["ssm_cache"].copy_(sc_orig)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(c["conv_cache"], cc_orig)
    assert torch.equal(c["ssm_cache"], sc_orig)


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_prevalidated_device_metadata_zero_per_layer_transfer(aot_runtime, monkeypatch):
    import torch_npu  # noqa: F401

    c = _make_case(
        H=2048,
        K=16,
        V=32,
        T=128,
        M=8,
        L=6,
        layout="interleaved",
        quant_mask=7,
        slots=(3, 5),
        starts=(0, 50, 128),
        initial=(False, True),
        cpu_meta=True,
    )
    # 1. Batch-level validation rejects invalid metadata before upload.
    with pytest.raises(ValueError, match="distinct"):
        flashinfer.qwen.validate_mega_gdn_prefill_metadata(
            torch.tensor([2, 2], dtype=torch.int32),
            torch.tensor([0, 50, 128], dtype=torch.int32),
            num_tokens=128,
            num_cache_slots=8,
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        flashinfer.qwen.validate_mega_gdn_prefill_metadata(
            torch.tensor([2, 3], dtype=torch.int32),
            torch.tensor([0, 80, 50], dtype=torch.int32),
            num_tokens=128,
            num_cache_slots=8,
        )

    # 2. validate_request_metadata=False rejects CPU metadata.
    with pytest.raises(ValueError, match="same device|contiguous ND"):
        flashinfer.qwen.mega_gdn_prefill(**c, validate_request_metadata=False)

    # 3. Validate once on CPU and upload once to NPU.
    dev_slots, dev_offsets = flashinfer.qwen.validate_mega_gdn_prefill_metadata(
        c["state_indices"],
        c["query_start_loc"],
        num_tokens=128,
        num_cache_slots=8,
        device=c["x"].device,
    )
    assert dev_slots.device == c["x"].device and dev_offsets.device == c["x"].device

    # Eager reference (default validate_request_metadata=True).
    cc_orig, sc_orig = _nd_clone(c["conv_cache"]), _nd_clone(c["ssm_cache"])
    ref_cc, ref_sc = _nd_clone(cc_orig), _nd_clone(sc_orig)
    ref_out = torch.empty_like(c["x"])
    ref_inputs = {**c, "conv_cache": ref_cc, "ssm_cache": ref_sc}
    flashinfer.qwen.mega_gdn_prefill(**ref_inputs, out=ref_out)
    torch.npu.synchronize()

    # 4. Run multiple layers with validate_request_metadata=False and verify ZERO .cpu()/.to() calls.
    orig_cpu = torch.Tensor.cpu
    orig_to = torch.Tensor.to
    transfer_calls = []

    def guarded_cpu(self, *args, **kwargs):
        transfer_calls.append("cpu")
        return orig_cpu(self, *args, **kwargs)

    def guarded_to(self, *args, **kwargs):
        transfer_calls.append("to")
        return orig_to(self, *args, **kwargs)

    fast_out = torch.empty_like(c["x"])
    fast_inputs = {
        **c,
        "conv_cache": _nd_clone(cc_orig),
        "ssm_cache": _nd_clone(sc_orig),
        "state_indices": dev_slots,
        "query_start_loc": dev_offsets,
    }
    monkeypatch.setattr(torch.Tensor, "cpu", guarded_cpu)
    monkeypatch.setattr(torch.Tensor, "to", guarded_to)
    try:
        for _ in range(4):
            fast_inputs["conv_cache"].copy_(cc_orig)
            fast_inputs["ssm_cache"].copy_(sc_orig)
            flashinfer.qwen.mega_gdn_prefill(**fast_inputs, out=fast_out, validate_request_metadata=False)
        torch.npu.synchronize()
    finally:
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
        monkeypatch.setattr(torch.Tensor, "to", orig_to)

    assert transfer_calls == [], f"unexpected per-layer transfers: {transfer_calls}"
    assert torch.equal(fast_out, ref_out)
    assert torch.equal(fast_inputs["conv_cache"], ref_cc)
    assert torch.equal(fast_inputs["ssm_cache"], ref_sc)
    for slot in range(8):
        if slot not in (3, 5):
            assert torch.equal(fast_inputs["conv_cache"][slot], cc_orig[slot])
            assert torch.equal(fast_inputs["ssm_cache"][slot], sc_orig[slot])
