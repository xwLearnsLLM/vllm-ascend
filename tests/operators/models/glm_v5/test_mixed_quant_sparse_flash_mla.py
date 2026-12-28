"""Exercise the public QSMLA contract, real CATLASS JIT and ACL Graph."""

from itertools import product

import pytest

import flashinfer
from flashinfer.operators.models.glm_v5.mixed_quant_sparse_flash_mla import cases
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
OP = "glm_v5.mixed_quant_sparse_flash_mla"
BACKEND = "catlass_dsl"
KERNEL_ID = "catlass_dsl/glm_v5/mixed_quant_sparse_flash_mla/Ascend950"
QUANT = QuantSpec(
    scheme="symmetric",
    storage_dtype="float8_e4m3fn",
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
    scale_dtype="float32",
    granularity="group",
    group_size=(128,),
    axis=(-1,),
    physical_layout="PA_BSND_FP8_BF16_FP32_INTERLEAVED",
)
KV_QUANTIZATIONS = ((1, QUANT), (2, QUANT))
EXPECTED_CAPABILITY = CapabilitySpec(
    op=OP,
    dtypes=("bfloat16", "uint8", "float8_e4m3fn", "int32", "float32", "none"),
    soc_models=("Ascend950",),
    cases=tuple(
        CapabilityCase(
            name=name,
            dtype_signatures=tuple(
                ("bfloat16", ori, cmp, "int32", "int32", "int32", "int32", "int32", offsets, "bfloat16", "float32")
                for ori, cmp in product(("uint8", "float8_e4m3fn"), repeat=2)
                for offsets in ("none", "int32")
            ),
            compute_dtypes=("bfloat16",),
            accumulator_dtypes=("float32",),
            attention_variants=("mla",),
            kv_cache_types=("paged",),
            sparse_formats=("token_sparse",),
            causal_values=(True,),
            sliding_window_values=(True,),
            quantization=KV_QUANTIZATIONS,
            auxiliary_outputs=aux,
        )
        for name, aux in (("attention", ()), ("attention_lse", ("softmax_lse",)))
    ),
)
SMOKE_SIGNATURE = InputSignature(
    OP,
    dtypes=("bfloat16", "uint8", "uint8") + ("int32",) * 5 + ("none", "bfloat16", "float32"),
    shapes=(
        (6, 64, 576),
        (2, 128, 1, 656),
        (3, 128, 1, 656),
        (1, 2),
        (1, 3),
        (6, 2048),
        (1,),
        (1,),
        (),
        (6, 64, 512),
        (0,),
    ),
    physical_layouts=("ND",) * 8 + ("", "ND", "ND"),
    inference=InferenceSpec(
        compute_dtype="bfloat16",
        accumulator_dtype="float32",
        attention_variant="mla",
        kv_cache_type="paged",
        sparse_format="token_sparse",
        causal=True,
        sliding_window=True,
        quantization=KV_QUANTIZATIONS,
    ),
    specializations=(("tensor_contract", "supported"), ("tensor_contiguity", "11111111-11")),
)


def test_glm_v5_public_namespace():
    from flashinfer.glm_v5 import mixed_quant_sparse_flash_mla

    assert mixed_quant_sparse_flash_mla is flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    assert mixed_quant_sparse_flash_mla.__module__ == "flashinfer.glm_v5"
    assert "glm_v5" in flashinfer.__all__
    assert "mixed_quant_sparse_flash_mla" in flashinfer.glm_v5.__all__
    assert not hasattr(flashinfer, "mixed_quant_sparse_flash_mla")
    assert not hasattr(flashinfer.attention, "mixed_quant_sparse_flash_mla")


def test_same_named_qsmla_schemas_coexist():
    """A GLM query has 576 channels and uses a different cache and LSE layout."""
    import torch

    q = torch.empty((6, 64, 576), device="meta", dtype=torch.bfloat16)
    kv = q.new_empty((2, 128, 1, 656), dtype=torch.uint8)
    table = q.new_empty((1, 2), dtype=torch.int32)
    ids = table.new_empty((6, 2048))
    lengths = table.new_empty((1,))
    glm = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    deepseek = flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla
    glm_args = (q, kv, kv, table, table, ids, lengths, lengths)
    ds_args = (q.new_empty((6, 64, 512)), kv.new_empty((2, 128, 1, 528)))
    ds_kwargs = dict(ori_block_table=table, seqused_q=lengths, seqused_ori_kv=lengths)
    for fn, args, kwargs, shape in ((glm, glm_args, {}, (1, 6, 64)), (deepseek, ds_args, ds_kwargs, (6, 64))):
        outputs = fn(*args, **kwargs, return_softmax_lse=True)
        assert outputs[0].shape == (6, 64, 512) and outputs[1].shape == shape
        supplied = fn(*args, **kwargs, return_softmax_lse=True, out=outputs)
        assert all(x is y for x, y in zip(supplied, outputs))


@pytest.mark.parametrize("cores", (1, 28, 32, 36))
def test_registered_and_scoped_to_ascend950(monkeypatch, cores):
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
    assert (
        "tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py::test_capture_replays_new_values"
        in descriptor.graph_replay.validation_tests
    )
    with pytest.raises(DispatchError):
        dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend910C", cores), backend="catlass_dsl")
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(DispatchError, match="FLASHINFER_NPU_JIT_DISABLE"):
        dispatch(SMOKE_SIGNATURE, HardwareSignature("Ascend950", cores), backend="catlass_dsl")


def test_fake_and_metadata_contract():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with FakeTensorMode():
        q = torch.empty((18, 64, 576), dtype=torch.bfloat16)
        pool = torch.empty((7, 128, 1, 656), dtype=torch.uint8)
        other_pool = torch.empty_like(pool, dtype=torch.float8_e4m3fn)
        table = torch.empty((2, 5), dtype=torch.int32)
        ids = torch.empty((18, 1, 2048), dtype=torch.int32)
        lengths = torch.empty((2,), dtype=torch.int32)
        y, lse = f(q, pool, other_pool, table, table, ids, lengths, lengths)
        assert y.shape == (18, 64, 512) and y.dtype == torch.bfloat16
        assert lse.shape == (0,) and lse.dtype == torch.float32
        _, lse = f(q, pool, other_pool, table, table, ids, lengths, lengths, return_softmax_lse=True)
        assert lse.shape == (1, 18, 64) and lse.dtype == torch.float32
        with pytest.raises(ValueError, match="share B"):
            f(q[:-1], pool, other_pool, table, table, ids[:-1], lengths, lengths)
        with pytest.raises(ValueError, match="656"):
            f(q, pool[..., :-8].contiguous(), other_pool, table, table, ids, lengths, lengths)
        f(q, pool[1::2], other_pool[::3], table, table, ids, lengths, lengths)
        with pytest.raises(ValueError, match="ori_kv.*non-overlapping"):
            overlap = pool.as_strided(pool.shape, (128 * 656 - 1, 656, 656, 1))
            f(q, overlap, other_pool, table, table, ids, lengths, lengths)
        with pytest.raises(ValueError, match="cmp_kv.*contiguous"):
            bad = torch.empty((7, 128, 1, 657), dtype=pool.dtype)[..., :656]
            f(q, pool, bad, table, table, ids, lengths, lengths)
        with pytest.raises(ValueError, match="contiguous"):
            f(q, pool, other_pool, table, table, ids, lengths, lengths[:1].expand_as(lengths))
        # Single-request 64K shape inference must not allocate the actual 9+ GB buffers.
        long_q = q.new_empty((65536, 64, 576))
        long_ids = ids.new_empty((65536, 2048))
        result = f(long_q, pool, other_pool, table[:1], table[:1], long_ids, lengths[:1], lengths[:1])
        assert result[0].shape == (65536, 64, 512)


def _check_precision(torch, inputs, outputs, *, lse, scale, cu=None):
    y, stats = (x.cpu().double() for x in outputs)
    for fp64, limit in ((False, cases.L2_LIMITS["bf16"]), (True, cases.L2_LIMITS["fp64"])):
        y_ref, stats_ref = cases.golden(torch, inputs, lse=lse, scale=scale, fp64=fp64, cu_seqlens_q=cu)
        y_ref = y_ref.double()
        if not fp64:
            atol, rtol = cases.TOLERANCES[0]
            torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)
        error = (y - y_ref).flatten(1).norm(dim=1) / y_ref.flatten(1).norm(dim=1).clamp_min(1e-8)
        assert error.max().item() < limit, (fp64, error.max().item())
        torch.testing.assert_close(stats, stats_ref.double(), atol=cases.TOLERANCES[1][0], rtol=cases.TOLERANCES[1][1])
    assert torch.isfinite(y).all() and torch.isfinite(stats).all()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_long_query_large_batch(device_runtime, monkeypatch):
    torch, _ = device_runtime
    check_long_partition(torch, flashinfer.glm_v5.mixed_quant_sparse_flash_mla, monkeypatch, csa=True)


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_public_functional_and_out_dual_reference(device_runtime, configuration, monkeypatch):
    torch, _ = device_runtime
    device = torch.device("npu", torch.npu.current_device())

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    torch.set_num_threads(2)
    torch.npu.set_compile_mode(jit_compile=False)
    inputs = cases.make_inputs(torch, **configuration)
    args = cases.device_inputs(torch, inputs, device, configuration.get("fp8_view", False))
    lse, scale = configuration.get("lse", False), configuration.get("scale")
    options = {"return_softmax_lse": lse, "backend": "catlass_dsl"}
    if scale is not None:
        options["softmax_scale"] = scale
    with torch.inference_mode():
        expected = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, **options)
        supplied = tuple(torch.full_like(t, float("nan")) for t in expected)
        actual = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, out=supplied, kernel_id=KERNEL_ID, **options)
        assert all(a is b for a, b in zip(actual, supplied))
        for a, b in zip(actual, expected):
            assert torch.equal(a, b)
        _check_precision(torch, inputs, expected, lse=lse, scale=scale)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("width", [3, 16], ids=["narrow", "full-topk"])
def test_short_row_online_rounding(device_runtime, width):
    """Nearly cancelling V terms expose BF16 rounding before the final row max."""
    from flashinfer.operators.models.glm_v5.mixed_quant_sparse_flash_mla.reference import pack_pages

    torch, _ = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    q = torch.zeros((12, 64, 576), dtype=torch.bfloat16)
    q[:, :, 512] = 1  # Only RoPE contributes to scores. Keep the V values independent.
    values = torch.ones((1, 128, 512))
    values[0, 0, :2] = torch.tensor([-2.75, -6.0])
    values[0, 1, :2] = torch.tensor([3.0, 5.0])
    rope = torch.zeros((1, 128, 64), dtype=torch.bfloat16)
    rope[0, 0, 0], rope[0, 1, 0], rope[0, 2, 0] = 4.125, 2.0, 11.0
    pool = pack_pages(values.to(torch.float8_e4m3fn), rope, torch.ones((1, 128, 4), dtype=torch.float32))
    table = torch.zeros((2, width), dtype=torch.int32)
    ids = torch.full((12, 2048), -1, dtype=torch.int32)
    # Row 0 has just two ORI keys. Row 6 also has a larger CMP score in the
    # second sparse tile, after a whole tile of masked indices (not stop markers).
    ids[6, :128] = width * 128
    ids[6, 128] = 2
    ori_len = torch.full((2,), 7, dtype=torch.int32)
    cmp_len = torch.full((2,), width * 128, dtype=torch.int32)
    inputs = (q, pool, pool, table, table, ids, ori_len, cmp_len)
    args = cases.device_inputs(torch, inputs, "npu")
    scale = 1 / 32
    op = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with torch.inference_mode():
        y = op(*args, softmax_scale=scale, return_softmax_lse=True)
        # ORI must round before the larger CMP peak is known, even on a short row.
        assert y[0][6, 0, :2].cpu().tolist() == [0.41015625, -0.02294921875]
        _check_precision(torch, inputs, y, lse=True, scale=scale)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("span,length,pads", [(6, 257, (0, 37)), (6, 257, (31, 0)), (1025, 2049, (37, 128 * 656))])
def test_strided_kv_dual_reference(device_runtime, span, length, pads):
    torch, _ = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    inputs = cases.make_inputs(torch, span=span, kv_length=length)
    args = cases.device_inputs(torch, inputs, "npu", fp8_view=True)
    ori, cmp = (pitched_pool(pool, pad) for pool, pad in zip(args[1:3], pads))
    args = (args[0], ori, cmp, *args[3:])
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    actual = f(*args, backend="catlass_dsl", return_softmax_lse=True)
    _check_precision(torch, inputs, actual, lse=True, scale=None)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "span,kv_length,lse,supply,pads",
    [
        (6, 2305, True, True, (0, 0)),
        (135, 129, True, False, (0, 0)),
        (6, 385, False, False, (0, 0)),
        pytest.param(6, 2305, True, True, (33, 97), id="strided-decode"),
    ],
)
def test_capture_replays_new_values(device_runtime, span, kv_length, lse, supply, pads, monkeypatch):
    torch, _ = device_runtime
    device = torch.device("npu", torch.npu.current_device())

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    torch.set_num_threads(2)
    torch.npu.set_compile_mode(jit_compile=False)
    inputs = cases.make_inputs(torch, batch=6, span=span, kv_length=kv_length)
    args = cases.device_inputs(torch, inputs, device)
    args = (args[0], pitched_pool(args[1], pads[0]), pitched_pool(args[2], pads[1]), *args[3:])
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    options = {"backend": "catlass_dsl", "return_softmax_lse": lse}
    with torch.inference_mode():
        expected = f(*args, **options)
        supplied = tuple(torch.empty_like(t) for t in expected) if supply else None
        if supply:
            f(*args, out=supplied, **options)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = f(*args, out=supplied, **options)
        for shorter in (False, True):
            if shorter:
                for lengths, tensor in zip(inputs[-2:], args[-2:]):
                    lengths.sub_(129).clamp_min_(0)
                    tensor.copy_(lengths)
                if any(pads):
                    for pool, view in zip(inputs[1:3], args[1:3]):
                        pool[0].copy_(pool[1])
                        view[0].copy_(view[1])
                inputs[0].mul_(0.5)
                args[0].copy_(inputs[0])
                inputs[4][0].copy_(inputs[4][0].roll(1, dims=0))
                args[4].copy_(inputs[4])
            graph.replay()
            eager = f(*args, **options)
            torch.npu.synchronize()
            assert all(torch.equal(e, g) for e, g in zip(eager, replayed))
            if shorter:
                assert not torch.equal(expected[0], replayed[0])
            _check_precision(torch, inputs, replayed, lse=lse, scale=None)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("pads", [(0, 0), (37, 128 * 656)], ids=["compact", "strided"])
def test_npugraph_ex_reuses_capture(device_runtime, monkeypatch, pads):
    """Checkpoint the graph pool after a single fused CSA launch."""
    from flashinfer.catlass_dsl._launcher import PreparedLaunch

    torch, _ = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    launches = []
    launch = PreparedLaunch.__call__

    def record(self, arguments, owners, *, block_num):
        # Each queued owner must retain the actual buffer used by its DSL binding.
        assert owners and all(a.data_ptr == t.data_ptr() for a, t in zip(arguments, owners))
        if any(pads) and owners[0].data_ptr() == args[0].data_ptr():
            for binding, pool in zip(arguments[1:3], args[1:3]):
                assert binding.data_ptr == pool.data_ptr() and binding.stride == (pool.stride(0), 1)
        launches.append((torch.npu.is_current_stream_capturing(), self, block_num))
        return launch(self, arguments, owners, block_num=block_num)

    def attention(*args):
        return flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args)[0]

    monkeypatch.setattr(PreparedLaunch, "__call__", record)
    with torch.no_grad():
        inputs = cases.make_inputs(torch, batch=6, span=6, kv_length=2305)
        args = cases.device_inputs(torch, inputs, "npu")
        args = (args[0], pitched_pool(args[1], pads[0]), pitched_pool(args[2], pads[1]), *args[3:])
        eager = attention(*args)
        torch.npu.synchronize()
        warmed = [(kernel, blocks) for _, kernel, blocks in launches]
        launches.clear()
        # The backend otherwise clones graph inputs into contiguous buffers.
        options = {"clone_input": False} if any(pads) else None
        compiled = torch.compile(attention, backend="npugraph_ex", fullgraph=True, dynamic=False, options=options)
        assert torch.equal(compiled(*args), eager)
        captured = [(kernel, blocks) for capture, kernel, blocks in launches if capture]
        assert len(warmed) == 1 and captured == warmed
        launches.clear()
        args[0].neg_()
        args[4].copy_(args[4].flip((1,)))
        replayed = compiled(*args)
        assert not launches  # Replay must not enter the Python launcher again.
        assert torch.equal(replayed, attention(*args))
        assert not torch.equal(replayed, eager)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_eager_dispatch_without_adapter(device_runtime, monkeypatch):
    torch, _ = device_runtime
    live = cases.device_inputs(torch, cases.make_inputs(torch, batch=2), "npu")
    q, ori, _, table, _, indices, lengths, _ = live
    # Warmup aliases both banks; the next call must take all eight live arguments.
    warm = (q, ori, ori, table, table, indices, lengths, lengths)
    check_eager_dispatch(device_runtime, flashinfer.glm_v5.mixed_quant_sparse_flash_mla, warm, live, monkeypatch)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_non_default_stream_and_out(device_runtime):
    torch, torch_npu = device_runtime
    stream = torch.npu.Stream()
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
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
@pytest.mark.parametrize("span", range(1, 21))
def test_decode_spans(device_runtime, span):
    torch, _ = device_runtime
    inputs = cases.make_inputs(torch, batch=2, span=span, kv_length=2305)
    args = cases.device_inputs(torch, inputs, "npu")
    result = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, return_softmax_lse=True, softmax_scale=0.0625)
    _check_precision(torch, inputs, result, lse=True, scale=0.0625)
    # GLM CSA acceptance also bounds each head, not just the whole token.
    model, _ = cases.golden(torch, inputs, scale=0.0625, dense_fp32=True)
    error = (result[0].cpu().float() - model).norm(dim=-1) / model.norm(dim=-1).clamp_min(1e-7)
    assert error.max().item() < 0.01


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_live_query_partition(device_runtime):
    """A replay must use the new request boundary, not the one observed on warmup."""
    torch, _ = device_runtime
    torch.npu.set_compile_mode(jit_compile=False)
    inputs = cases.make_inputs(torch, batch=3, span=9, kv_length=1023)
    args = cases.device_inputs(torch, inputs, "npu")
    op = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    cu = torch.tensor([0, 9, 18, 27], dtype=torch.int32, device="npu")
    opts = dict(cu_seqlens_q=cu, return_softmax_lse=True)
    with torch.inference_mode():
        original = op(*args, **opts)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replay = op(*args, **opts)
        for boundaries in ([0, 1, 7, 27], [0, 13, 13, 27]):
            host = torch.tensor(boundaries, dtype=torch.int32)
            cu.copy_(host)
            graph.replay()
            eager = op(*args, **opts)
            torch.npu.synchronize()
            assert all(torch.equal(a, b) for a, b in zip(eager, replay))
            assert not torch.equal(original[0], replay[0])
            _check_precision(torch, inputs, replay, lse=True, scale=None, cu=host)
        cu[1].fill_(19)
        with pytest.raises(ValueError, match="query offsets"):
            op(*args, **opts)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_cmp_terminator_changes_on_replay(device_runtime):
    """An early -1 masks later valid slots. Moving it must change the device tile count."""
    torch, _ = device_runtime
    inputs = cases.make_inputs(torch, batch=1, span=1, kv_length=2305)
    ids = inputs[5]
    inputs[6].zero_()  # no ORI: check empty, CMP-only and a leading empty tile
    ids.fill_(-1)
    ids[0, 2047] = 1
    op = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with torch.inference_mode():
        args = cases.device_inputs(torch, inputs, "npu")
        op(*args, return_softmax_lse=True)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = op(*args, return_softmax_lse=True)
        for count in (0, 1, 129, 2048, 0):
            ids.fill_(-1)
            ids[0, :count] = 2305  # out of range, not a terminator
            ids[0, 2047] = 1
            if count:
                ids[0, count - 1] = 1
            args[5].copy_(ids)
            graph.replay()
            eager = op(*args, return_softmax_lse=True)
            torch.npu.synchronize()
            assert all(torch.equal(e, g) for e, g in zip(eager, outputs))
            _check_precision(torch, inputs, outputs, lse=True, scale=None)
            assert bool(outputs[0].count_nonzero()) == bool(count)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_window_page_boundaries_with_dense_history(device_runtime):
    """The CMP prefix never proves that a left-padded or cross-page ORI chunk is dense."""
    torch, _ = device_runtime
    lengths = [0, 1, 31, 32, 33, 96, 97, 127, 128, 129, 159, 160, 161, 223, 224, 225, 255, 256, 257]
    inputs = cases.make_inputs(torch, batch=len(lengths), span=1, kv_length=2305)
    _, _, _, ori_table, cmp_table, ids, ori_lengths, _ = inputs
    ori_lengths.copy_(torch.tensor(lengths, dtype=torch.int32))
    ori_table[:, :3] = torch.tensor([7, 2, 15], dtype=torch.int32)
    ori_table[-2:, 1] = -1
    ids.copy_(torch.arange(2048, dtype=torch.int32).expand_as(ids))
    # Exercise an invalid physical page, a hole and a terminator after a full tile.
    cmp_table[0, 1] = -1
    ids[1, 128] = 2305
    ids[2, 128] = -1
    args = cases.device_inputs(torch, inputs, "npu")
    outputs = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, return_softmax_lse=True)
    _check_precision(torch, inputs, outputs, lse=True, scale=None)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_cross_row_ori_and_history(device_runtime):
    """Drain into a new ORI tile, including when the entire next history is empty."""
    torch, _ = device_runtime
    inputs = cases.make_inputs(torch, batch=1, span=193, kv_length=2305)
    ids, ori_lengths = inputs[5:7]
    ori_lengths.fill_(181)
    counts = torch.tensor([0, 1, 129, 0, 2048, 128, 257])[torch.arange(len(ids)) % 7]
    slots = torch.arange(2048, dtype=torch.int32)
    ids.copy_(torch.where(slots < counts[:, None], slots, -1))
    ids[4::7, 127] = 2305  # invalid but not a terminator
    args = cases.device_inputs(torch, inputs, "npu")
    outputs = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, return_softmax_lse=True)
    _check_precision(torch, inputs, outputs, lse=True, scale=None)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_warm_launch_rebinds_both_kv_pitches(device_runtime, monkeypatch):
    """Both KV pitches, scalar scale and CMP slot count can change after warmup."""
    from flashinfer.catlass_dsl.models.glm_v5.quant_sparse_flash_attention import qsfa_launch

    torch, _ = device_runtime
    op = flashinfer.glm_v5.mixed_quant_sparse_flash_mla

    def pitched(inputs, a, b):
        q, ori, cmp, *rest = cases.device_inputs(torch, inputs, "npu")
        return (q, pitched_pool(ori, a), pitched_pool(cmp, b), *rest)

    first = pitched(cases.make_inputs(torch, batch=1, span=6, kv_length=257), 37, 53)
    warm = op(*first, softmax_scale=0.03125, return_softmax_lse=True)
    inputs = cases.make_inputs(torch, batch=3, span=2, kv_length=2305)
    second = pitched(inputs, 103, 128 * 656)

    def unexpected(_):
        pytest.fail("a new pitch must not rebuild the dynamic ABI")

    monkeypatch.setattr(qsfa_launch, "bind_tensor", unexpected)
    actual = op(*second, softmax_scale=0.0625, return_softmax_lse=True)
    assert warm[0].data_ptr() != actual[0].data_ptr()
    _check_precision(torch, inputs, actual, lse=True, scale=0.0625)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_fused_window_and_history_different_widths(device_runtime):
    """The largest CMP table must not overwrite the short ORI table or the stop position."""
    torch, _ = device_runtime
    inputs = list(cases.make_inputs(torch, batch=3, span=17, kv_length=1048576))
    inputs[3] = inputs[3][:, :2].contiguous()
    inputs[6] = torch.tensor([13, 193, 256], dtype=torch.int32)
    ids = inputs[5]
    ids[:, 0] = 1048400
    ids[:, 1] = -1
    ids[:, 2] = 33  # The first -1 must end CMP even when the next slot is valid.
    cu = torch.tensor([0, 1, 1, 51], dtype=torch.int32)
    args = cases.device_inputs(torch, inputs, "npu")
    actual = flashinfer.glm_v5.mixed_quant_sparse_flash_mla(*args, cu_seqlens_q=cu.npu(), return_softmax_lse=True)
    _check_precision(torch, inputs, actual, lse=True, scale=None, cu=cu)


# ---------------------------------------------------------------------------
# Arch22 (Ascend910B / Ascend910C) signed INT8 Ascend C backend tests
# ---------------------------------------------------------------------------

ARCH22_QUANT = QuantSpec(
    scheme="symmetric",
    storage_dtype="int8",
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
    scale_dtype="float32",
    granularity="group",
    group_size=(128,),
    axis=(-1,),
    physical_layout="PA_BSND_INT8_BF16_FP32_INTERLEAVED",
)
ARCH22_KV_QUANTIZATIONS = ((1, ARCH22_QUANT), (2, ARCH22_QUANT))


def _arch22_smoke_signature(*, heads=64, with_cu=False, lse=False, contiguity="11111111-11"):
    return InputSignature(
        OP,
        dtypes=("bfloat16", "int8", "int8") + ("int32",) * 5 + ("int32" if with_cu else "none", "bfloat16", "float32"),
        shapes=(
            (6, heads, 576),
            (2, 128, 1, 656),
            (3, 128, 1, 656),
            (1, 2),
            (1, 3),
            (6, 2048),
            (1,),
            (1,),
            (2,) if with_cu else (),
            (6, heads, 512),
            (1, 6, heads) if lse else (0,),
        ),
        physical_layouts=("ND",) * 8 + ("ND" if with_cu else "", "ND", "ND"),
        inference=InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            kv_cache_type="paged",
            sparse_format="token_sparse",
            causal=True,
            sliding_window=True,
            quantization=ARCH22_KV_QUANTIZATIONS,
            auxiliary_outputs=("softmax_lse",) if lse else (),
        ),
        specializations=(
            ("tensor_contract", "supported"),
            ("tensor_contiguity", contiguity),
            ("attribute.return_softmax_lse", str(lse)),
        ),
    )


@pytest.mark.parametrize("soc,cores", (("Ascend910B", 20), ("Ascend910C", 24)))
@pytest.mark.parametrize("heads", (4, 8, 16, 64))
@pytest.mark.parametrize("with_cu", (False, True))
@pytest.mark.parametrize("lse", (False, True))
def test_arch22_registered_and_dispatched(monkeypatch, soc, cores, heads, with_cu, lse):
    monkeypatch.setenv("FLASHINFER_NPU_TUNING_DB", "")
    expected_id = f"ascendc/glm_v5/mixed_quant_sparse_flash_mla/native/{soc}"
    sig = _arch22_smoke_signature(heads=heads, with_cu=with_cu, lse=lse)
    selected = dispatch(sig, HardwareSignature(soc, cores), backend="ascendc")
    assert selected.kernel_id == expected_id and selected.backend == Backend.ASCENDC
    assert dispatch(sig, HardwareSignature(soc, cores), backend="auto").kernel_id == expected_id
    registry = get_global_registry()
    assert registry.graph_requirements(expected_id) == (GraphCapability.CAPTURE_SAFE, ())
    descriptor = registry.get(expected_id)
    assert descriptor.graph_replay.validated_kernel_id == expected_id
    assert (
        "tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py::test_arch22_capture_replays_new_values"
        in descriptor.graph_replay.validation_tests
    )
    with pytest.raises(DispatchError):
        dispatch(sig, HardwareSignature("Ascend950", 32), backend="ascendc")
    with pytest.raises(DispatchError):
        dispatch(SMOKE_SIGNATURE, HardwareSignature(soc, cores), backend="ascendc")


def test_arch22_int8_fake_and_metadata_contract():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with FakeTensorMode():
        pool = torch.empty((4, 128, 1, 656), dtype=torch.int8)
        table = torch.empty((2, 3), dtype=torch.int32)
        lengths = torch.empty((2,), dtype=torch.int32)
        for heads in (4, 8, 16, 64):
            q = torch.empty((12, heads, 576), dtype=torch.bfloat16)
            ids = torch.empty((12, 2048), dtype=torch.int32)
            y, lse = f(q, pool, pool, table, table, ids, lengths, lengths)
            assert y.shape == (12, heads, 512) and y.dtype == torch.bfloat16
            assert lse.shape == (0,) and lse.dtype == torch.float32
            _, lse = f(q, pool, pool, table, table, ids, lengths, lengths, return_softmax_lse=True)
            assert lse.shape == (1, 12, heads) and lse.dtype == torch.float32
        bad_q = torch.empty((12, 32, 576), dtype=torch.bfloat16)
        ids = torch.empty((12, 2048), dtype=torch.int32)
        with pytest.raises(ValueError, match="N1 in"):
            f(bad_q, pool, pool, table, table, ids, lengths, lengths)
        u8_pool = torch.empty((4, 128, 1, 656), dtype=torch.uint8)
        q64 = torch.empty((12, 64, 576), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="both ori_kv and cmp_kv to be signed int8"):
            f(q64, pool, u8_pool, table, table, ids, lengths, lengths)
        with pytest.raises(ValueError, match="contiguous for int8"):
            f(q64, pool[::2], pool, table, table, ids, lengths, lengths)


@pytest.mark.parametrize("configuration", public_cases(OP, backend="ascendc"))
def test_numerical_acceptance_ascendc(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend="ascendc")


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize(
    "batch,span,kv_length,heads,lse",
    [
        (1, 6, 1025, 64, True),
        (4, 6, 2305, 64, True),
        (2, 6, 1025, 16, True),
        (2, 6, 1025, 8, True),
        (2, 6, 1025, 4, True),
        (1, 128, 1024, 64, True),
    ],
)
def test_arch22_dual_reference_and_out(npu_runtime, aot_runtime, batch, span, kv_length, heads, lse):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    inputs = cases.make_inputs(torch, batch=batch, span=span, kv_length=kv_length, heads=heads, kv_dtype="int8")
    args = cases.device_inputs(torch, inputs, device)
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with torch.inference_mode():
        actual = f(*args, return_softmax_lse=lse, backend="ascendc")
        supplied = tuple(torch.full_like(t, float("nan")) for t in actual)
        out_res = f(*args, return_softmax_lse=lse, out=supplied, backend="ascendc")
        assert all(a is b for a, b in zip(out_res, supplied))
        for a, b in zip(actual, out_res):
            assert torch.equal(a, b)
        y = actual[0].cpu().double()
        stats = actual[1].cpu().double()
        y_ref, stats_ref = cases.golden(torch, inputs, lse=lse, fp64=True)
        y_ref = y_ref.double()
        rel_l2 = (y - y_ref).flatten(1).norm(dim=1) / y_ref.flatten(1).norm(dim=1).clamp_min(1e-8)
        assert rel_l2.max().item() < cases.L2_LIMITS["fp64"]
        if lse:
            torch.testing.assert_close(stats, stats_ref.double(), atol=1e-3, rtol=0.0)
        assert torch.isfinite(y).all() and torch.isfinite(stats).all()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_arch22_physical_page_permutation_determinism(npu_runtime, aot_runtime):
    """Shuffling physical page IDs with identical logical KV must be 0-bit identical."""
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    inputs = cases.make_inputs(torch, batch=4, span=6, kv_length=2305, heads=64, kv_dtype="int8")
    q, ori_kv, cmp_kv, ori_table, cmp_table, indices, ori_lengths, cmp_lengths = inputs
    pages = ori_kv.shape[0]
    perm = torch.arange(pages - 1, -1, -1, dtype=torch.long)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(pages, dtype=torch.long)
    ori_kv_p = ori_kv[perm].contiguous()
    cmp_kv_p = cmp_kv[perm].contiguous()
    ori_table_p = inv_perm[ori_table.long()].to(torch.int32)
    cmp_table_p = inv_perm[cmp_table.long()].to(torch.int32)
    inputs_p = (q, ori_kv_p, cmp_kv_p, ori_table_p, cmp_table_p, indices, ori_lengths, cmp_lengths)

    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with torch.inference_mode():
        y0, lse0 = f(*cases.device_inputs(torch, inputs, device), return_softmax_lse=True, backend="ascendc")
        y1, lse1 = f(*cases.device_inputs(torch, inputs_p, device), return_softmax_lse=True, backend="ascendc")
        torch.npu.synchronize()
        assert torch.equal(y0, y1)
        assert torch.equal(lse0, lse1)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_arch22_non_default_stream(npu_runtime, aot_runtime):
    torch, torch_npu = npu_runtime
    stream = torch.npu.Stream()
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    with torch.inference_mode(), torch.npu.stream(stream):
        args, options, expected = cases.sample(
            torch, torch_npu, kv_dtype="int8", batch=2, span=6, kv_length=1025, heads=64, lse=True
        )
        supplied = tuple(torch.full_like(t, float("nan"), device=args[0].device) for t in expected)
        actual = f(*args, out=supplied, backend="ascendc", **options)
        assert all(a is b for a, b in zip(actual, supplied))
        copies = tuple(t.clone() for t in actual)
    stream.synchronize()
    for result, reference, (atol, rtol) in zip(copies, expected, cases.ARCH22_TOLERANCES):
        torch.testing.assert_close(result.cpu().double(), reference.double(), atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize(
    "batch,span,kv_length,heads,lse,supply,with_cu",
    [
        (4, 6, 2305, 64, True, True, True),
        (2, 6, 1025, 16, False, False, False),
    ],
)
def test_arch22_capture_replays_new_values(
    npu_runtime, aot_runtime, batch, span, kv_length, heads, lse, supply, with_cu
):
    """ACLGraph (NPUGraph) capture must replay bit-identically after in-place metadata updates."""
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    inputs = cases.make_inputs(torch, batch=batch, span=span, kv_length=kv_length, heads=heads, kv_dtype="int8")
    args = cases.device_inputs(torch, inputs, device)
    f = flashinfer.glm_v5.mixed_quant_sparse_flash_mla
    options = {"backend": "ascendc", "return_softmax_lse": lse}
    cu_host = None
    if with_cu:
        cu_host = torch.arange(0, (batch + 1) * span, span, dtype=torch.int32)
        options["cu_seqlens_q"] = cu_host.to(device)
    with torch.inference_mode():
        expected = f(*args, **options)
        supplied = tuple(torch.empty_like(t) for t in expected) if supply else None
        if supply:
            f(*args, out=supplied, **options)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = f(*args, out=supplied, **options)
        for updated in (False, True):
            if updated:
                inputs[0].mul_(0.5)
                args[0].copy_(inputs[0])
                for lengths, tensor in zip(inputs[-2:], args[-2:]):
                    lengths.sub_(129).clamp_min_(0)
                    tensor.copy_(lengths)
                inputs[4][0].copy_(inputs[4][0].roll(1, dims=0))
                args[4].copy_(inputs[4])
                if with_cu:
                    # Shrink the last request to exercise trailing ACLGraph padding rows on replay.
                    cu_host[-1] = max(int(cu_host[-2]), int(cu_host[-1]) - 2)
                    options["cu_seqlens_q"].copy_(cu_host)
            graph.replay()
            eager = f(*args, **options)
            torch.npu.synchronize()
            assert all(torch.equal(e, g) for e, g in zip(eager, replayed))
            if updated:
                assert not torch.equal(expected[0], replayed[0])
            y_ref, stats_ref = cases.golden(torch, inputs, lse=lse, fp64=True, cu_seqlens_q=cu_host)
            y = replayed[0].cpu().double()
            y_ref = y_ref.double()
            rel_l2 = (y - y_ref).flatten(1).norm(dim=1) / y_ref.flatten(1).norm(dim=1).clamp_min(1e-8)
            assert rel_l2.max().item() < cases.L2_LIMITS["fp64"]
            if lse:
                torch.testing.assert_close(replayed[1].cpu().double(), stats_ref.double(), atol=1e-3, rtol=0.0)
