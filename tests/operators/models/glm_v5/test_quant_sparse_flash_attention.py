"""Exercise the public FP8 QSFA operator and its CATLASS DSL runner."""

from itertools import product

import pytest

import flashinfer
from flashinfer.operators.models.glm_v5.quant_sparse_flash_attention import cases
from flashinfer.runtime import (
    Backend,
    CapabilityCase,
    CapabilitySpec,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    InferenceSpec,
    InputSignature,
    QuantSpec,
    dispatch,
    get_global_registry,
)
from tests.operators.conftest import check_public_case, public_cases

from ._paged_kv import check_eager_dispatch, check_long_partition, pitched_pool

# Keep the reviewed support contract independent of the implementation declaration.
OP = "glm_v5.quant_sparse_flash_attention"
BACKEND = "catlass_dsl"
KERNEL_ID = "catlass_dsl/glm_v5/quant_sparse_flash_attention/Ascend950"
QUANT = (
    (
        1,
        QuantSpec(
            scheme="symmetric",
            storage_dtype="float8_e4m3fn",
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            scale_dtype="float32",
            granularity="group",
            group_size=(128,),
            axis=(-1,),
            physical_layout="PA_BSND_FP8_BF16_FP32_INTERLEAVED",
        ),
    ),
)
EXPECTED_CAPABILITY = CapabilitySpec(
    op=OP,
    soc_models=("Ascend950",),
    dtypes=("bfloat16", "uint8", "float8_e4m3fn", "int32", "float32", "none"),
    cases=tuple(
        CapabilityCase(
            name=name,
            dtype_signatures=tuple(
                ("bfloat16", data) + ("int32",) * 3 + optional + ("bfloat16", "float32")
                for data in ("uint8", "float8_e4m3fn")
                for optional in product(("none", "int32"), ("none", "int32"), ("none", "float32"))
            ),
            compute_dtypes=("bfloat16",),
            accumulator_dtypes=("float32",),
            attention_variants=("mla",),
            kv_cache_types=("paged",),
            sparse_formats=("token_sparse",),
            causal_values=(False, True),
            quantization=QUANT,
            auxiliary_outputs=aux,
        )
        for name, aux in (("attention", ()), ("attention_lse", ("softmax_lse",)))
    ),
)
SMOKE_SIGNATURE = InputSignature(
    OP,
    dtypes=("bfloat16", "uint8") + ("int32",) * 3 + ("none",) * 3 + ("bfloat16", "float32"),
    shapes=((6, 64, 576), (2, 128, 1, 656), (6, 2048), (1, 2), (1,), (), (), (), (6, 64, 512), (0,)),
    physical_layouts=("ND",) * 5 + ("",) * 3 + ("ND",) * 2,
    inference=InferenceSpec(
        compute_dtype="bfloat16",
        accumulator_dtype="float32",
        attention_variant="mla",
        kv_cache_type="paged",
        sparse_format="token_sparse",
        causal=True,
        quantization=QUANT,
    ),
    specializations=(("tensor_contract", "supported"), ("tensor_contiguity", "11111---11")),
)


def test_glm_v5_public_namespace():
    from flashinfer.glm_v5 import quant_sparse_flash_attention

    assert quant_sparse_flash_attention is flashinfer.glm_v5.quant_sparse_flash_attention
    assert quant_sparse_flash_attention.__module__ == "flashinfer.glm_v5"
    assert "glm_v5" in flashinfer.__all__
    assert "quant_sparse_flash_attention" in flashinfer.glm_v5.__all__
    assert not hasattr(flashinfer, "quant_sparse_flash_attention")
    assert not hasattr(flashinfer.attention, "quant_sparse_flash_attention")


@pytest.mark.parametrize("cores", (1, 28, 32, 36))
def test_qsfa_registry(monkeypatch, cores):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    monkeypatch.setenv("FLASHINFER_NPU_TUNING_DB", "")
    selected = dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend950", cores), backend="catlass_dsl")
    assert selected.kernel_id == KERNEL_ID and selected.backend == Backend.CATLASS_DSL
    assert dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend950", cores), backend="auto").kernel_id == KERNEL_ID
    registry = get_global_registry()
    descriptor = registry.get(selected.kernel_id)
    assert descriptor.capability.to_dict() == EXPECTED_CAPABILITY.to_dict()
    assert registry.graph_requirements(KERNEL_ID) == (GraphCapability.CAPTURE_SAFE, ())
    assert descriptor.graph_replay.validated_kernel_id == KERNEL_ID
    assert descriptor.graph_replay.strategy == "none"
    assert (
        "tests/operators/models/glm_v5/test_quant_sparse_flash_attention.py::test_capture_replays_new_values"
        in descriptor.graph_replay.validation_tests
    )
    with pytest.raises(DispatchError):
        dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend910C", cores), backend="catlass_dsl")

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(DispatchError, match="FLASHINFER_NPU_JIT_DISABLE"):
        dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend950", cores), backend="catlass_dsl")


def test_qsfa_fake_tensor():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    f = flashinfer.glm_v5.quant_sparse_flash_attention
    with FakeTensorMode():
        q = torch.empty((6, 64, 576), dtype=torch.bfloat16)
        kv = torch.empty((3, 128, 1, 656), dtype=torch.uint8)
        ids = torch.empty((6, 1, 2048), dtype=torch.int32)
        table = torch.empty((2, 3), dtype=torch.int32)
        lengths = torch.empty((2,), dtype=torch.int32)
        y, lse = f(q, kv, ids, table, lengths)
        assert y.shape == (6, 64, 512) and y.dtype == torch.bfloat16
        assert lse.shape == (0,) and lse.dtype == torch.float32
        _, lse = f(q, kv, ids, table, lengths, return_softmax_lse=True)
        assert lse.shape == (1, 6, 64)
        with pytest.raises(ValueError, match="cu_seqlens_q"):
            f(q[:-1], kv, ids[:-1], table, lengths)
        with pytest.raises(ValueError, match="656"):
            f(q, kv[..., :648].contiguous(), ids, table, lengths)
        f(q, kv[::2], ids, table, lengths)
        with pytest.raises(ValueError, match="contiguous, non-overlapping pages"):
            f(q, kv[:1].expand_as(kv), ids, table, lengths)
        with pytest.raises(ValueError, match="contiguous, non-overlapping pages"):
            f(q, torch.empty((3, 128, 1, 1312), dtype=kv.dtype)[..., ::2], ids, table, lengths)
        with pytest.raises(ValueError, match="contiguous"):
            f(q.transpose(0, 1).contiguous().transpose(0, 1), kv, ids, table, lengths)
        # Single-request 64K shape inference must not allocate the actual 9+ GB buffers.
        long_q = q.new_empty((65536, 64, 576))
        long_ids = ids.new_empty((65536, 2048))
        assert f(long_q, kv, long_ids, table[:1], lengths[:1])[0].shape == (65536, 64, 512)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_long_query_large_batch(device_runtime, monkeypatch):
    torch, _ = device_runtime
    check_long_partition(torch, flashinfer.glm_v5.quant_sparse_flash_attention, monkeypatch, csa=False)


def test_sparse_attention_core_budgets():
    from types import SimpleNamespace

    from flashinfer.catlass_dsl.models.glm_v5._attention_cores import attention_cores

    device = SimpleNamespace(index=0)
    props = SimpleNamespace(cube_core_num=36, vector_core_num=72)
    npu = SimpleNamespace(get_device_properties=lambda _: props)
    assert attention_cores(npu, device) == (36, 72)
    npu.current_stream = lambda _: 1
    limits = {}
    npu.get_stream_limit = lambda _: limits
    for count in range(1, 37):
        limits.update(cube_core_num=count, vector_core_num=2 * count)
        assert attention_cores(npu, device) == (count, 2 * count)
    # Device and stream budgets are independent. Mixed blocks need two AIVs.
    npu.get_device_limit = lambda _: {"cube_core_num": 32, "vector_core_num": 64}
    assert attention_cores(npu, device) == (32, 64)
    limits.update(cube_core_num=32, vector_core_num=56)
    assert attention_cores(npu, device) == (28, 56)
    props.cube_core_num = 28
    props.vector_core_num = 56
    limits.update(cube_core_num=32, vector_core_num=64)
    assert attention_cores(npu, device) == (28, 56)


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_pinned_kernel_out(device_runtime):
    torch, torch_npu = device_runtime
    inputs, kwargs, _ = cases.sample(torch, torch_npu)
    expected = flashinfer.glm_v5.quant_sparse_flash_attention(*inputs, **kwargs)
    out = tuple(torch.empty_like(t) for t in expected)
    actual = flashinfer.glm_v5.quant_sparse_flash_attention(*inputs, out=out, kernel_id=KERNEL_ID, **kwargs)
    assert all(a is b for a, b in zip(actual, out))
    assert all(torch.equal(a, b) for a, b in zip(expected, out))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "case", [{}, {"spans": (6,), "wide": True}, {"lse": True, "fp8_view": True}, {"spans": (132, 132)}]
)
def test_strided_kv(device_runtime, case, monkeypatch):
    from flashinfer.catlass_dsl._launcher import PreparedLaunch

    torch, torch_npu = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    f = flashinfer.glm_v5.quant_sparse_flash_attention
    args, options, expected = cases.sample(torch, torch_npu, **case)
    launches = []
    launch = PreparedLaunch.__call__

    def record(self, arguments, owners, *, block_num):
        for binding, owner in zip(arguments, owners):
            if owner.data_ptr() == kv.data_ptr():
                assert binding.data_ptr == kv.data_ptr() and binding.stride == (kv.stride(0), 1)
                launches.append(self)
        return launch(self, arguments, owners, block_num=block_num)

    monkeypatch.setattr(PreparedLaunch, "__call__", record)
    for padding in (37, 128 * 656):
        kv = pitched_pool(args[1], padding)
        actual = f(args[0], kv, *args[2:], **options)
        for result, ref, (atol, rtol) in zip(actual, expected, cases.TOLERANCES):
            torch.testing.assert_close(result.cpu(), ref, atol=atol, rtol=rtol)
    assert len(launches) == 2 and launches[0] is launches[1]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_eager_dispatch_without_adapter(device_runtime, monkeypatch):
    torch, torch_npu = device_runtime
    warm, _, _ = cases.sample(torch, torch_npu, fp8_view=True)
    live = (-warm[0], *warm[1:])
    check_eager_dispatch(device_runtime, flashinfer.glm_v5.quant_sparse_flash_attention, warm, live, monkeypatch)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_non_default_stream_and_out(device_runtime):
    torch, torch_npu = device_runtime
    stream = torch.npu.Stream()
    f = flashinfer.glm_v5.quant_sparse_flash_attention
    with torch.inference_mode(), torch.npu.stream(stream):
        inputs, options, expected = cases.sample(torch, torch_npu, lse=True)
        supplied = tuple(torch.full_like(t, float("nan"), device=inputs[0].device) for t in expected)
        actual = f(*inputs, out=supplied, backend="auto", **options)
        assert all(a is b for a, b in zip(actual, supplied))
        copies = tuple(t.clone() for t in actual)
    stream.synchronize()
    for result, reference, (atol, rtol) in zip(copies, expected, cases.TOLERANCES):
        torch.testing.assert_close(result.cpu(), reference, atol=atol, rtol=rtol)
    with pytest.raises(ValueError, match="out shape/dtype"):
        f(*inputs, out=(supplied[0][:-1], supplied[1]), **options)
    strided_out = supplied[0].transpose(0, 1).contiguous().transpose(0, 1)
    with pytest.raises(DispatchError, match="non-contiguous"):
        f(*inputs, out=(strided_out, supplied[1]), **options)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_reused_ragged_offsets_are_revalidated(device_runtime):
    torch, torch_npu = device_runtime
    with torch.inference_mode():
        inputs, kwargs, _ = cases.sample(torch, torch_npu, spans=(2, 4), ragged=True)
        f = flashinfer.glm_v5.quant_sparse_flash_attention
        f(*inputs, backend="catlass_dsl", **kwargs)
        kwargs["cu_seqlens_q"][-1].fill_(5)
        with pytest.raises(ValueError, match="query offsets"):
            f(*inputs, backend="catlass_dsl", **kwargs)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "case,supply",
    [
        pytest.param({"spans": (6,), "wide": True}, False, id="decode"),
        pytest.param({"spans": (6,), "wide": True, "pitched": True}, True, id="strided-decode"),
        pytest.param({"spans": (132, 132), "short_kv": True, "lse": True}, True, id="prefill"),
        pytest.param({"spans": (3, 3), "ragged": True, "lse": True}, False, id="uniform-to-ragged"),
        pytest.param(
            {
                "spans": (2, 4),
                "ragged": True,
                "with_topk": True,
                "with_sinks": True,
                "fp8_view": True,
                "full": True,
                "lse": True,
            },
            True,
            id="ragged-full",
        ),
    ],
)
def test_capture_replays_new_values(device_runtime, case, supply, monkeypatch):
    from flashinfer.catlass_dsl._launcher import PreparedLaunch

    torch, torch_npu = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    f = flashinfer.glm_v5.quant_sparse_flash_attention
    launches = []
    launch = PreparedLaunch.__call__

    def record(self, *args, block_num):
        launches.append((self, block_num))
        return launch(self, *args, block_num=block_num)

    monkeypatch.setattr(PreparedLaunch, "__call__", record)
    with torch.inference_mode():
        case = dict(case)
        pitched = case.pop("pitched", False)
        args, options, reference = cases.sample(torch, torch_npu, **case)
        if pitched:
            args = (args[0], pitched_pool(args[1], 63), *args[2:])
        supplied = tuple(torch.empty_like(t, device=args[0].device) for t in reference) if supply else None
        f(*args, out=supplied, **options)
        torch.npu.synchronize()
        warmed = launches.copy()
        launches.clear()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = f(*args, out=supplied, **options)
        # Capture must submit exactly the same compiled launches and grids as eager.
        assert len(warmed) == 1 and launches == warmed
        if supply:
            assert all(a is b for a, b in zip(replayed, supplied))

        def check(expected):
            graph.replay()
            eager = f(*args, **options)
            torch.npu.synchronize()
            for g, e, ref, (atol, rtol) in zip(replayed, eager, expected, cases.TOLERANCES):
                assert torch.equal(g, e)
                torch.testing.assert_close(g.cpu(), ref, atol=atol, rtol=rtol)

        check(reference)
        q, kv, ids, table, lengths = args
        if pitched:
            kv[0].copy_(kv[1])
        q.mul_(0.5)
        table.copy_(table.roll(1, dims=1))
        lengths.sub_(23).clamp_min_(0)
        ids.view(len(q), 2048)[:, :16].fill_(0)
        if "cu_seqlens_q" in options:
            options["cu_seqlens_q"][1].fill_(1)
            offsets = options["cu_seqlens_q"].cpu()
        else:
            offsets = torch.arange(len(table) + 1) * (len(q) // len(table))
        topk, sinks = options.get("topk_lengths"), options.get("sinks")
        if topk is not None:
            topk.fill_(20)
            sinks.add_(1.0)
        updated = cases.golden(
            torch,
            (q.cpu(), kv.view(torch.uint8).cpu(), ids.view(len(q), 2048).cpu(), table.cpu(), lengths.cpu()),
            offsets,
            topk.cpu() if topk is not None else None,
            sinks.cpu() if sinks is not None else None,
            full=options["sparse_mode"] == 0,
            lse=options["return_softmax_lse"],
        )
        assert not torch.equal(reference[0], updated[0])
        check(updated)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("padding", [0, 37], ids=["compact", "strided"])
def test_npugraph_ex_reuses_capture(device_runtime, monkeypatch, padding):
    """Exercise the graph pool checkpoint that a raw NPUGraph replay does not take."""
    torch, torch_npu = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    graph_type = torch.npu.NPUGraph
    events = []

    def observe(name):
        original = getattr(graph_type, name)

        def call(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            events.append(name)
            return result

        monkeypatch.setattr(graph_type, name, call)

    def attention(q, kv, ids, table, lengths):
        return flashinfer.glm_v5.quant_sparse_flash_attention(q, kv, ids, table, lengths)[0]

    with torch.no_grad():
        args, _, _ = cases.sample(torch, torch_npu, spans=(6,), wide=True)
        args = (args[0], pitched_pool(args[1], padding), *args[2:])
        eager = attention(*args)
        torch.npu.synchronize()
        observe("capture_end")
        observe("replay")
        # The backend otherwise clones graph inputs into contiguous buffers.
        options = {"clone_input": False} if padding else None
        compiled = torch.compile(attention, backend="npugraph_ex", fullgraph=True, dynamic=False, options=options)
        assert torch.equal(compiled(*args), eager)
        assert "capture_end" in events
        events.clear()
        args[0].neg_()
        args[3].copy_(args[3].flip((1,)))
        replayed = compiled(*args)
        assert "replay" in events and "capture_end" not in events
        assert torch.equal(replayed, attention(*args))
        assert not torch.equal(replayed, eager)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("span", range(1, 21))
def test_decode_spans(device_runtime, span):
    torch, torch_npu = device_runtime
    args, opts, expected = cases.sample(torch, torch_npu, spans=(span, span), wide=True, lse=True)
    result = flashinfer.glm_v5.quant_sparse_flash_attention(*args, **opts)
    # GLM model acceptance: per-token L2 vs FP32 softmax of the decoded BF16 cache.
    host = tuple(x.cpu() for x in args)
    offsets = torch.tensor([0, span, 2 * span], dtype=torch.int32)
    model, _ = cases.golden(torch, host, offsets, None, None, full=False, lse=False, dense_fp32=True)
    error = (result[0].cpu().float() - model).flatten(1).norm(dim=1) / model.flatten(1).norm(dim=1).clamp_min(1e-8)
    assert error.max().item() < 0.008
    for actual, ref, (atol, rtol) in zip(result, expected, cases.TOLERANCES):
        torch.testing.assert_close(actual.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_no_sink_is_not_a_zero_logit(device_runtime):
    from flashinfer.operators.models.glm_v5._online_reference import pack_pages

    torch, _ = device_runtime
    kv = pack_pages(
        torch.ones(1, 128, 512).to(torch.float8_e4m3fn), torch.zeros(1, 128, 64).bfloat16(), torch.ones(1, 128, 4)
    )
    indices = torch.full((3, 2048), -1, dtype=torch.int32)
    indices[0, 0] = 0
    indices[1, 0] = 0
    indices[1, 129] = 1  # a hole must not truncate the next QSFA tile
    host = (
        torch.zeros(3, 64, 576).bfloat16(),
        kv,
        indices,
        torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
    )
    args = tuple(t.npu() for t in host)
    op = flashinfer.glm_v5.quant_sparse_flash_attention
    y, lse = op(*args, return_softmax_lse=True)
    assert y[:, 0, 0].cpu().tolist() == [1, 1, 0]
    assert lse[0, 2].isneginf().all()
    y, _ = op(*args, sinks=torch.zeros(64, device="npu"))
    assert y[:, 0, 0].cpu().tolist() == [0.5, 0.66796875, 0]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_last_live_slot_on_replay(device_runtime):
    """An isolated key in the last tile is still visible after 2047 holes."""
    torch, torch_npu = device_runtime
    args, opts, _ = cases.sample(torch, torch_npu, spans=(1,), wide=True, lse=True)
    op = flashinfer.glm_v5.quant_sparse_flash_attention
    with torch.inference_mode():
        ids = args[2]
        ids.fill_(-1)
        ids[0, 0].fill_(17)
        one = op(*args, **opts)
        assert one[0].count_nonzero()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replay = op(*args, **opts)
        for slot in (128, 2047, 0):
            ids.fill_(-1)
            ids[0, slot].fill_(17)
            graph.replay()
            torch.npu.synchronize()
            assert all(torch.equal(e, g) for e, g in zip(one, replay))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_unmasked_prefix_changes_on_replay(device_runtime):
    """A hole changes the dense prefix, not the last tile. Top-K can change independently."""
    torch, torch_npu = device_runtime
    args, opts, _ = cases.sample(torch, torch_npu, spans=(6,), wide=True, with_sinks=True, with_topk=True, lse=True)
    op = flashinfer.glm_v5.quant_sparse_flash_attention
    host = tuple(t.cpu() for t in args)
    ids = host[2]
    sinks = opts["sinks"].cpu()
    offsets = torch.tensor([0, len(ids)], dtype=torch.int32)
    with torch.inference_mode():
        op(*args, **opts)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replay = op(*args, **opts)
        for holes in (False, True, False):
            ids.copy_(torch.arange(2048, dtype=torch.int32).expand_as(ids))
            topk = torch.full((len(ids),), 2048, dtype=torch.int32)
            if holes:
                for row, slot in enumerate((0, 63, 64, 127, 128, 255)):
                    ids[row, slot] = -1
                topk[4:] = torch.tensor([257, 128], dtype=torch.int32)
            args[2].copy_(ids)
            opts["topk_lengths"].copy_(topk)
            graph.replay()
            expected = cases.golden(torch, host, offsets, topk, sinks, full=False, lse=True)
            for actual, ref, (atol, rtol) in zip(replay, expected, cases.TOLERANCES):
                torch.testing.assert_close(actual.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_cross_row_tile_ring(device_runtime):
    """Alternating 1/2/3/16-tile rows must not consume the previous row's KV or masks."""
    torch, torch_npu = device_runtime
    args, opts, _ = cases.sample(torch, torch_npu, spans=(193,), wide=True, with_sinks=True, lse=True)
    host = tuple(t.cpu() for t in args)
    ids = host[2]
    # Period seven changes the live prefix even for cores that advance by 32 rows.
    counts = torch.tensor([0, 128, 2048, 129, 1, 257, 256])[torch.arange(len(ids)) % 7]
    slots = torch.arange(2048, dtype=torch.int32)
    ids.copy_(torch.where(slots < counts[:, None], slots, -1))
    ids[2::7, 127] = -1
    args[2].copy_(ids)
    offsets = torch.tensor([0, len(ids)], dtype=torch.int32)
    expected = cases.golden(torch, host, offsets, None, opts["sinks"].cpu(), full=False, lse=True)
    outputs = flashinfer.glm_v5.quant_sparse_flash_attention(*args, **opts)
    for actual, ref, (atol, rtol) in zip(outputs, expected, cases.TOLERANCES):
        torch.testing.assert_close(actual.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("prefill", [False, True])
def test_warm_launch_rebinds_live_inputs(device_runtime, monkeypatch, prefill):
    """A warm signature must not rebuild DSL views or reuse the first packet's fields."""
    from flashinfer.catlass_dsl.models.glm_v5.quant_sparse_flash_attention import qsfa_launch

    torch, torch_npu = device_runtime
    op = flashinfer.glm_v5.quant_sparse_flash_attention
    first, opts, _ = cases.sample(torch, torch_npu, spans=(128, 128) if prefill else (6,), lse=True)
    warm = op(*first, softmax_scale=0.03125, **opts)
    inputs, opts, expected = cases.sample(torch, torch_npu, spans=(260,) if prefill else (3, 3), wide=True, lse=True)

    def unexpected(_):
        pytest.fail("warm fused attention should not rebind tensors via CATLASS")

    monkeypatch.setattr(qsfa_launch, "bind_tensor", unexpected)
    actual = op(*inputs, **opts)
    assert warm[0].data_ptr() != actual[0].data_ptr()
    for value, ref, (atol, rtol) in zip(actual, expected, cases.TOLERANCES):
        torch.testing.assert_close(value.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_sinks_distinguish_empty_span_from_empty_selection(device_runtime):
    """Changing the length on replay must also move the empty-span LSE boundary."""
    torch, torch_npu = device_runtime
    args, opts, _ = cases.sample(torch, torch_npu, spans=(67,), with_sinks=True, lse=True)
    args[2].fill_(-1)
    op = flashinfer.glm_v5.quant_sparse_flash_attention
    with torch.inference_mode():
        op(*args, **opts)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            y, lse = op(*args, **opts)
        for length in (0, 35, 67, 1):
            args[4].fill_(length)
            graph.replay()
            torch.npu.synchronize()
            assert not y.count_nonzero()
            expected = opts["sinks"].cpu().expand(67, -1).clone()
            expected[: 67 - length] = -torch.inf
            torch.testing.assert_close(lse[0].cpu(), expected, atol=1e-6, rtol=0)
