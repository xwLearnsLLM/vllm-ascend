"""Acceptance for deepseek_v4_1.mla_prolog_950: public namespace, numerical cases and graph capture."""

from contextlib import nullcontext
from dataclasses import replace

import pytest

import flashinfer
from flashinfer.npu import graph_requirements
from flashinfer.operators.catalog import definition
from flashinfer.operators.implementation import implementations
from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950 import cases
from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import INPUT_DTYPES, OP
from flashinfer.operators.runtime import public_function
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    InferenceSpec,
    InputSignature,
    dispatch,
    get_global_registry,
)
from tests.operators.conftest import check_public_case, public_cases

BACKEND = "catlass_dsl"
KERNEL_ID = "catlass_dsl/deepseek_v4_1/mla_prolog_950/Ascend950"


def _equal(torch, actual, expected):
    if actual.dtype != expected.dtype:
        return False
    if actual.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    return torch.equal(actual, expected)


def _smoke_signature(tokens=96, cache_shape=(187587, 128, 1, 528)):
    shapes = (
        (tokens, 5120),
        (tokens, 80, 2),
        (1280, 5120),
        (32768, 1280),
        (512, 5120),
        (1280, 80, 2),
        (32768, 20, 2),
        (512, 80, 2),
        (1280,),
        (512,),
        (tokens, 1, 1, 64),
        (tokens, 1, 1, 64),
        (tokens,),
        cache_shape,
    )
    return InputSignature(
        OP,
        dtypes=INPUT_DTYPES,
        shapes=shapes,
        physical_layouts=("ND",) * 14,
        specializations=(("tensor_contract", "supported"),),
        inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
    )


def test_public_namespace_and_catalog():
    operator = definition(OP)
    assert (operator.model, operator.domain, operator.op) == ("deepseek_v4_1", "deepseek_v4_1", OP)
    assert operator.output_names == ("q_out", "qr_out", "descale_qr_out")
    assert operator.torch_declarations()[0].schema.endswith("-> (Tensor q_out, Tensor qr_out, Tensor descale_qr_out)")
    assert public_function(OP) is flashinfer.deepseek_v4_1.mla_prolog_950
    assert not hasattr(flashinfer, "mla_prolog_950")
    assert "mla_prolog_950" in flashinfer.deepseek_v4_1.__all__
    assert [item.kernel_id for item in implementations(backend=BACKEND) if item.op == OP] == [KERNEL_ID]

    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.backend == Backend.CATLASS_DSL
    assert descriptor.compile_mode == CompileMode.JIT
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert graph_requirements(KERNEL_ID) == (GraphCapability.CAPTURE_SAFE, ())
    assert descriptor.graph_replay.validated_kernel_id == KERNEL_ID
    assert descriptor.source.locator == "catlass_dsl/models/deepseek_v4_1/mla_prolog_950/kernels.py"


@pytest.mark.parametrize("fake", (False, True))
def test_qr_output_meta(fake):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    spec = _smoke_signature(tokens=2, cache_shape=(1, 8, 1, 528))
    with FakeTensorMode() if fake else nullcontext():
        inputs = [
            torch.empty(shape, device="meta", dtype=getattr(torch, dtype))
            for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
        ]
        q, qr, scale = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        assert q.shape == (2, 64, 512) and q.dtype == torch.bfloat16
        assert qr.shape == (2, 1280) and qr.dtype == torch.float8_e4m3fn
        assert scale.shape == (2, 40) and scale.dtype == torch.float8_e8m0fnu


def test_admission_and_dispatch(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    signature = _smoke_signature()
    for cores in (28, 32):
        assert (
            dispatch(
                signature,
                HardwareSignature("Ascend950", cores),
                kernel_id=KERNEL_ID,
            ).kernel_id
            == KERNEL_ID
        )
    larger = replace(
        _smoke_signature(),
        shapes=tuple(
            (1025, *shape[1:]) if position in (0, 1, 10, 11, 12) else shape
            for position, shape in enumerate(signature.shapes)
        ),
    )
    assert (
        dispatch(
            larger,
            HardwareSignature("Ascend950", 32),
            kernel_id=KERNEL_ID,
        ).kernel_id
        == KERNEL_ID
    )
    assert (
        dispatch(
            replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 528))),
            HardwareSignature("Ascend950", 28),
            kernel_id=KERNEL_ID,
        ).kernel_id
        == KERNEL_ID
    )
    for updated, message in (
        (replace(signature, physical_layouts=("NZ",) + ("ND",) * 13), "requires ND inputs"),
        (replace(signature, shapes=((0, 5120), *signature.shapes[1:])), "requires T > 0"),
        (
            replace(signature, shapes=(signature.shapes[0], (96, 160), *signature.shapes[2:])),
            "fixed MXFP8 model shapes",
        ),
        (replace(signature, shapes=(*signature.shapes[:-1], (0, 128, 1, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 0, 1, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 2, 528))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 512))), "requires KV cache shape"),
        (replace(signature, shapes=(*signature.shapes[:-1], (2, 17, 1, 544))), "requires KV cache shape"),
    ):
        with pytest.raises(DispatchError, match=message):
            dispatch(updated, HardwareSignature("Ascend950", 28), kernel_id=KERNEL_ID)
    with pytest.raises(DispatchError, match="Ascend950"):
        dispatch(signature, HardwareSignature("Ascend910B", 24), kernel_id=KERNEL_ID)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(RuntimeError, match="FLASHINFER_NPU_JIT_DISABLE"):
        get_global_registry().get(KERNEL_ID).runner(*((None,) * 14))


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_norm_eps_validation():
    from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import _validate_norm_eps

    for value in (1e-6, 1e-5, 0.5):
        _validate_norm_eps(value)
    for value in (0, -1e-6, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite positive"):
            _validate_norm_eps(value)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens", (32, 129))
def test_norm_eps_is_applied(npu_runtime, tokens):
    torch, _ = npu_runtime
    cpu_args = cases._inputs(torch, tokens)
    q_out, qr_out, descale_qr_out, updated = cases._reference(torch, *cpu_args, norm_eps=0.1)
    expected = (q_out, qr_out, descale_qr_out)
    npu_args = tuple(argument.npu() for argument in cpu_args)
    actual = flashinfer.deepseek_v4_1.mla_prolog_950(*npu_args, norm_eps=0.1)
    torch.npu.synchronize()
    for value, reference, (atol, rtol) in zip(actual, expected, cases.TOLERANCES, strict=True):
        torch.testing.assert_close(value.cpu().double(), reference.double(), atol=atol, rtol=rtol)
    default_qr = cases.golden(torch, *cpu_args, norm_eps=1e-6)[1]
    assert (actual[1].cpu().float() - default_qr.float()).abs().max().item() > 0.02
    actual_cache = npu_args[-1].view(torch.uint8).view(-1, cases.KV_CACHE_ROW_BYTES).cpu()
    assert torch.equal(actual_cache, updated.view(torch.uint8).view(-1, cases.KV_CACHE_ROW_BYTES))


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_kv_cache_update_skip(npu_runtime, index_dtype):
    torch, torch_npu = npu_runtime
    args, options, expected, expected_cache = cases.sample_with_cache(torch, torch_npu, tokens=32)
    args = (*args[:-2], args[-2].to(getattr(torch, index_dtype)), args[-1])
    outputs = flashinfer.deepseek_v4_1.mla_prolog_950(*args, **options)
    torch.npu.synchronize()
    for actual, reference, (atol, rtol) in zip(outputs, expected, cases.TOLERANCES, strict=True):
        torch.testing.assert_close(actual.cpu().double(), reference.double(), atol=atol, rtol=rtol)

    actual_rows = args[-1].view(torch.uint8).view(-1, 528).cpu()
    reference_rows = expected_cache.view(torch.uint8).view(-1, 528)
    assert torch.equal(actual_rows, reference_rows)
    slots = args[-2].cpu()
    assert bool((slots < 0).any()) and bool((slots >= actual_rows.shape[0]).any())


def test_kv_cache_layout_accepts_padded_pages_and_offset():
    import torch

    from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import valid_kv_cache_layout

    backing = torch.empty((2 * 131072 + 528 + 2048,), dtype=torch.uint8)
    padded = torch.as_strided(
        backing,
        (2, 128, 1, 528),
        (131072, 528, 528, 1),
        storage_offset=528,
    ).view(torch.float8_e4m3fn)
    assert valid_kv_cache_layout(padded)
    assert valid_kv_cache_layout(backing[528 : 528 + 128 * 528].view(1, 128, 1, 528).view(torch.float8_e4m3fn))
    assert not valid_kv_cache_layout(
        torch.as_strided(
            backing,
            (2, 128, 1, 528),
            (131072, 529, 528, 1),
            storage_offset=528,
        ).view(torch.float8_e4m3fn)
    )


def _make_constant_inputs(device, tokens):
    import torch

    h, r, n, d, dr = 5120, 1280, 64, 512, 64
    x = torch.full((tokens, h), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    descale_x = torch.full((tokens, h // 64, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    weights = tuple(
        torch.full(shape, 0x20, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        for shape in ((r, h), (n * d, r), (d, h))
    )
    scales = tuple(
        torch.full((rows, k // 64, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        for rows, k in ((r, h), (n * d, r), (d, h))
    )
    gamma_qr = torch.ones(r, dtype=torch.bfloat16, device=device)
    gamma_kv = torch.exp2(torch.arange(-8, 8, dtype=torch.float32)).repeat_interleave(32)
    gamma_kv = gamma_kv.to(device=device, dtype=torch.bfloat16)
    sin = torch.ones((tokens, 1, 1, dr), dtype=torch.float32, device=device)
    cos = torch.zeros_like(sin)
    slots = torch.arange(0, 2 * tokens, 2, dtype=torch.int64, device=device)
    cache = torch.full((1, 2 * tokens, 1, d + d // 32), 0xA4, dtype=torch.uint8, device=device)
    return (x, descale_x, *weights, *scales, gamma_qr, gamma_kv, sin, cos, slots, cache.view(torch.float8_e4m3fn))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_kv_cache_contiguous_storage_offset(npu_runtime):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    inputs = list(_make_constant_inputs(device, 32))
    expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
    expected_rows = inputs[-1].view(torch.uint8).view(-1, 528).clone()

    rows = 2 * 32
    offset = 528
    backing = torch.full((offset + rows * 528,), 0xA4, dtype=torch.uint8, device=device)
    inputs[-1] = backing[offset:].view(1, rows, 1, 528).view(torch.float8_e4m3fn)
    actual = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
    torch.npu.synchronize()

    for value, reference in zip(actual, expected, strict=True):
        assert _equal(torch, value, reference)
    assert bool((backing[:offset] == 0xA4).all())
    assert torch.equal(backing[offset:].view(-1, 528), expected_rows)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,cube_limit", ((3, None), (32, None), (129, None), (257, None), (32, 28)))
def test_strided_padded_kv_cache(monkeypatch, npu_runtime, tokens, cube_limit):
    torch, _ = npu_runtime
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as operator

    device = torch.device("npu", torch.npu.current_device())
    if cube_limit is not None:
        cube, vector = operator._core_counts(device)
        caps = min(cube, cube_limit), min(vector, 2 * cube_limit)
        monkeypatch.setattr(operator, "_core_counts", lambda _device: caps)
    pages, block_size, page_stride, offset = 3, 128, 131072, 528
    capacity = pages * block_size
    boundary = [0, 1, 127, 128, 129, 255, 256, 257, capacity - 1, capacity - 2]
    rest = [value for value in range(capacity) if value not in boundary]
    slots = torch.tensor((boundary + rest)[:tokens], dtype=torch.int64, device=device)
    slots[-2] = -1
    slots[-1] = capacity + 3

    inputs = list(_make_constant_inputs(device, tokens))
    inputs[-2] = slots
    contiguous = torch.full((pages, block_size, 1, 528), 0xA4, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    inputs[-1] = contiguous
    expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
    expected_rows = contiguous.view(torch.uint8).view(-1, 528)

    total = offset + (pages - 1) * page_stride + block_size * 528
    backing = torch.full((total,), 0xA4, dtype=torch.uint8, device=device)
    padded = torch.as_strided(
        backing,
        (pages, block_size, 1, 528),
        (page_stride, 528, 528, 1),
        storage_offset=offset,
    ).view(torch.float8_e4m3fn)
    inputs[-1] = padded
    actual = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
    torch.npu.synchronize()

    for value, reference in zip(actual, expected, strict=True):
        assert _equal(torch, value, reference)
    assert bool((backing[:offset] == 0xA4).all())
    for page in range(pages):
        start = offset + page * page_stride
        rows = backing[start : start + block_size * 528].view(block_size, 528)
        assert torch.equal(rows, expected_rows[page * block_size : (page + 1) * block_size])
        if page + 1 < pages:
            padding_start = start + block_size * 528
            padding_end = offset + (page + 1) * page_stride
            assert bool((backing[padding_start:padding_end] == 0xA4).all())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_strided_padded_kv_cache_graph_replay(npu_runtime):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    tokens = 32
    pages, block_size, page_stride, offset = 3, 128, 131072, 528
    capacity = pages * block_size
    slots = torch.tensor(
        [0, 1, 127, 128, 129, 255, 256, 257, 383, 382, *range(10, 32)],
        dtype=torch.int64,
        device=device,
    )
    inputs = list(_make_constant_inputs(device, tokens))
    inputs[-2] = slots
    total = offset + (pages - 1) * page_stride + block_size * 528
    backing = torch.full((total,), 0xA4, dtype=torch.uint8, device=device)
    inputs[-1] = torch.as_strided(
        backing,
        (pages, block_size, 1, 528),
        (page_stride, 528, 528, 1),
        storage_offset=offset,
    ).view(torch.float8_e4m3fn)

    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
            captured = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        slots[:] = torch.tensor(
            [383, 382, 256, 255, 129, 128, 127, 1, 0, capacity + 3, *range(20, 42)],
            dtype=torch.int64,
            device=device,
        )
        backing.fill_(0xA4)
        expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        snapshot = backing.clone()
        backing.fill_(0xA4)
        graph.replay()
        stream.synchronize()

    assert torch.equal(backing, snapshot)
    for value, reference in zip(captured, expected, strict=True):
        assert _equal(torch, value, reference)
    graph.reset()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_weight_storage_across_prefill_and_decode(monkeypatch, npu_runtime):
    torch, _ = npu_runtime
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as operator

    device = torch.device("npu", torch.npu.current_device())
    prepare = flashinfer.deepseek_v4_1.prepare_mla_prolog_950_weights
    weights = _make_constant_inputs(device, 2)[2:8]
    prepared = prepare(*weights)
    assert all(a is b for a, b in zip(prepared, weights, strict=True))
    expected = tuple(t.data_ptr() for t in weights)
    observed = []
    submit = operator._submit_raw

    def check_storage(compiled, payload, tensors, *, block_num):
        observed.append(tuple(tensors[i].data_ptr() for i in (1, 5, 18, 3, 7, 19)))
        return submit(compiled, payload, tensors, block_num=block_num)

    monkeypatch.setattr(operator, "_submit_raw", check_storage)
    for tokens in (552, 438, 2, 552):
        data = _make_constant_inputs(device, tokens)
        flashinfer.deepseek_v4_1.mla_prolog_950(*data[:2], *prepared, *data[8:])
    torch.npu.synchronize()
    assert observed == [expected] * 4


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_weight_replacement_and_inplace_updates(npu_runtime):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    inputs = list(_make_constant_inputs(device, 32))
    original = inputs[3]
    expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)[0]
    assert torch.count_nonzero(expected.cpu()).item() > 0
    inputs[3] = torch.zeros_like(original.view(torch.uint8)).view(torch.float8_e4m3fn)
    assert torch.count_nonzero(flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)[0].cpu()).item() == 0
    inputs[3] = original
    assert torch.equal(flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)[0], expected)
    inputs[2].view(torch.uint8).zero_()
    assert torch.count_nonzero(flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)[1].cpu().float()).item() == 0


@pytest.mark.requires_soc("Ascend950")
def test_prepare_mla_weights_preserves_bytes(npu_runtime):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    prepare = flashinfer.deepseek_v4_1.prepare_mla_prolog_950_weights
    weights = list(_make_constant_inputs(device, 2)[2:8])
    raw = torch.arange(256, dtype=torch.uint8).repeat(512 * 20).view(5120, 512).to(device)
    # Make a non-contiguous view on the target device, plus a flat scale view with an offset.
    weights[2] = raw.t()
    weights[3] = torch.full((1281, 160), 0x7F, device=device, dtype=torch.uint8)[1:]
    prepared = prepare(*weights)
    assert prepared[2].dtype == torch.float8_e4m3fn
    assert prepared[3].dtype == torch.float8_e8m0fnu and prepared[3].shape == (1280, 80, 2)
    for original, value in zip(weights, prepared, strict=True):
        assert value.is_contiguous() and not value.storage_offset()
        assert torch.equal(original.view(torch.uint8).cpu(), value.view(torch.uint8).cpu().view(original.shape))
    assert all(a is b for a, b in zip(prepare(*prepared), prepared, strict=True))
    with pytest.raises(ValueError, match="wqa"):
        prepare(weights[0][:12], *weights[1:])
    with pytest.raises(TypeError, match="descale_wkv"):
        prepare(*weights[:5], weights[5].view(torch.uint8).float())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "tokens,cores,dt_kernel",
    (
        (1, None, "_mla_prolog_950_dt_single"),
        (3, None, "_mla_prolog_950_dt_single"),
        (16, None, "_mla_prolog_950_dt_single"),
        (17, None, "_mla_prolog_950_dt_single"),
        (32, None, "_mla_prolog_950_dt_single"),
        (64, None, "_mla_prolog_950_dt_single"),
        (96, None, "_mla_prolog_950_dt_single"),
        (96, (26, 56), None),
        (96, (28, 56), "_mla_prolog_950_dt_single"),
        (97, None, "_mla_prolog_950_dt_single"),
        (97, (28, 56), "_mla_prolog_950_dt_single"),
        (128, None, "_mla_prolog_950_dt_single"),
        (128, (28, 56), "_mla_prolog_950_dt_single"),
        (129, None, "_mla_prolog_950_dt_grouped"),
        (129, (28, 56), "_mla_prolog_950_dt_grouped"),
        (144, (28, 56), "_mla_prolog_950_dt_grouped"),
        (145, (28, 56), "_mla_prolog_950_dt_grouped"),
        (159, None, "_mla_prolog_950_dt_grouped"),
        (160, None, "_mla_prolog_950_dt_grouped"),
        (255, None, "_mla_prolog_950_dt_grouped"),
        (256, None, "_mla_prolog_950_dt_grouped"),
        (256, (28, 56), "_mla_prolog_950_dt_grouped"),
        (257, None, "_mla_prolog_950_dt_phased"),
        (257, (28, 56), "_mla_prolog_950_dt_phased"),
        (351, None, "_mla_prolog_950_dt_phased"),
        (352, None, "_mla_prolog_950_dt_phased"),
        (384, None, "_mla_prolog_950_dt_phased"),
        (385, None, "_mla_prolog_950_dt_phased"),
        (385, (28, 56), "_mla_prolog_950_dt_phased"),
        (511, None, "_mla_prolog_950_dt_phased"),
        (512, None, "_mla_prolog_950_dt_phased"),
        (512, (28, 56), "_mla_prolog_950_dt_phased"),
        (513, None, "_mla_prolog_950_dt_phased"),
        (768, None, "_mla_prolog_950_dt_phased"),
        (1023, None, "_mla_prolog_950_dt_phased"),
        (1024, None, "_mla_prolog_950_dt_phased"),
        (1024, (28, 56), "_mla_prolog_950_dt_phased"),
        (1025, None, "_mla_prolog_950_dt_phased"),
        (1025, (28, 56), "_mla_prolog_950_dt_phased"),
        (1536, None, "_mla_prolog_950_dt_phased"),
    ),
)
def test_on_nondefault_stream(monkeypatch, npu_runtime, tokens, cores, dt_kernel):
    torch, _ = npu_runtime
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as operator

    device = torch.device("npu", torch.npu.current_device())
    cube, vector = operator._core_counts(device)
    if cores is not None:
        cube, vector = min(cube, cores[0]), min(vector, cores[1])
        monkeypatch.setattr(operator, "_core_counts", lambda _device: (cube, vector))
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    launched = []
    original_submit_raw = operator._submit_raw

    def record_launch(compiled, payload, tensors, *, block_num):
        # All weights and scales must alias their inputs, including the 96-token tail path.
        for index, source in zip((1, 5, 18, 3, 7, 19), inputs[2:8], strict=True):
            assert tensors[index].data_ptr() == source.data_ptr()
        launched.append((compiled.entrypoint, block_num))
        return original_submit_raw(compiled, payload, tensors, block_num=block_num)

    monkeypatch.setattr(operator, "_submit_raw", record_launch)
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        inputs = _make_constant_inputs(device, tokens)
        first = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        expected_kernel = "_mla_prolog_950_small" if tokens <= 128 else "_mla_prolog_950_paired"
        if (
            torch.npu.get_device_properties(device).name.startswith("Ascend950DT")
            and ((cube, vector) == (32, 64) or (cube == 28 and vector >= 56))
            and dt_kernel is not None
        ):
            expected_kernel = dt_kernel
        assert launched[-1] == (expected_kernel, cube)
        q_rows = (tokens + 15) // 16 * 16
        assert first[0].untyped_storage().nbytes() == q_rows * 64 * 512 * first[0].element_size()
        first_q_plus_one = first[0][0, 0, 0] + 1
        cache = inputs[-1].view(torch.uint8).view(-1, 528)[: 2 * tokens]
        first_cache = cache.clone()
        cache.fill_(0xA4)
        q_out, qr_out, descale_qr_out = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        assert first[0].data_ptr() != q_out.data_ptr()
    stream.synchronize()

    expected_q = torch.full((tokens, 64, 512), 160, dtype=torch.bfloat16)
    expected_q[..., -64::2] = -160
    assert first_q_plus_one.item() == 161
    for earlier, repeated in zip(first, (q_out, qr_out, descale_qr_out), strict=True):
        assert _equal(torch, earlier, repeated)
    torch.testing.assert_close(q_out.cpu(), expected_q, rtol=0, atol=0)
    # A normalized value of one has E4M3 payload 256 and E8M0 scale 2**-8.
    assert qr_out.dtype == torch.float8_e4m3fn and descale_qr_out.dtype == torch.float8_e8m0fnu
    torch.testing.assert_close(qr_out.cpu().float(), torch.full((tokens, 1280), 256.0), rtol=0, atol=0)
    assert torch.equal(
        descale_qr_out.cpu().view(torch.uint8),
        torch.full((tokens, 40), 119, dtype=torch.uint8),
    )

    kv = torch.full((512,), 256, dtype=torch.float32)
    kv[-64::2] = -256
    payload = kv.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.arange(111, 127, dtype=torch.uint8)
    expected_cache = torch.full((2 * tokens, 528), 0xA4, dtype=torch.uint8)
    expected_cache[::2] = torch.cat((payload, scale))
    assert torch.equal(first_cache, cache)
    torch.testing.assert_close(cache.cpu(), expected_cache, rtol=0, atol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,cube_limit", ((32, None), (257, None), (257, 28)))
def test_kv_cache_capacity_is_bound_at_launch(monkeypatch, npu_runtime, tokens, cube_limit):
    torch, _ = npu_runtime
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as operator

    device = torch.device("npu", torch.npu.current_device())
    if cube_limit is not None:
        cube, vector = operator._core_counts(device)
        caps = min(cube, cube_limit), min(vector, 2 * cube_limit)
        monkeypatch.setattr(operator, "_core_counts", lambda _device: caps)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    compiled_artifacts = []
    original_submit_raw = operator._submit_raw

    def record_artifact(compiled, payload, tensors, *, block_num):
        compiled_artifacts.append(compiled)
        return original_submit_raw(compiled, payload, tensors, block_num=block_num)

    monkeypatch.setattr(operator, "_submit_raw", record_artifact)
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        inputs = _make_constant_inputs(device, tokens)[:-2]
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        slots[:8] = torch.tensor([0, 1, 5, 6, 15, 16, 16, 1 << 40], dtype=torch.int64, device=device)
        backing = torch.full((17, 528), 0xA4, dtype=torch.uint8, device=device)
        large = backing[:16].view(2, 8, 1, 528).view(torch.float8_e4m3fn)
        small = backing[:6].view(2, 3, 1, 528).view(torch.float8_e4m3fn)

        large_outputs = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs, slots, large)
        expected = backing.clone()
        assert torch.equal(expected[0, 512:].cpu(), torch.arange(111, 127, dtype=torch.uint8))
        assert torch.equal(expected[[0, 1, 5, 6, 15]], expected[0].expand(5, -1))
        assert (expected[[2, 3, 4, *range(7, 15), 16]] == 0xA4).all().item()

        backing.fill_(0xA4)
        small_outputs = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs, slots, small)
        assert compiled_artifacts[-1] is compiled_artifacts[-2]
        assert all(_equal(torch, a, b) for a, b in zip(small_outputs, large_outputs, strict=True))
        assert torch.equal(backing[:6], expected[:6])
        assert (backing[6:] == 0xA4).all().item()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
            flashinfer.deepseek_v4_1.mla_prolog_950(*inputs, slots, small)
        backing.fill_(0xA4)
        graph.replay()
        stream.synchronize()
        assert torch.equal(backing[:6], expected[:6])
        assert (backing[6:] == 0xA4).all().item()
        graph.reset()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("auto_dispatch_capture", (False, True))
@pytest.mark.parametrize(
    "tokens,cube_limit",
    (
        (2, None),
        (3, None),
        (96, None),
        (256, None),
        (438, None),
        (512, None),
        (552, None),
        (768, None),
        (1024, None),
        (128, 28),
        (257, 28),
        (512, 28),
        (897, 28),
        (1024, 28),
    ),
)
def test_graph_capture_replay_matches_eager(monkeypatch, npu_runtime, tokens, cube_limit, auto_dispatch_capture):
    torch, _ = npu_runtime
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as operator

    device = torch.device("npu", torch.npu.current_device())
    if cube_limit is not None:
        cube, vector = operator._core_counts(device)
        caps = min(cube, cube_limit), min(vector, 2 * cube_limit)
        monkeypatch.setattr(operator, "_core_counts", lambda _device: caps)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        inputs = _make_constant_inputs(device, tokens)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=auto_dispatch_capture):
            captured = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)

        cache = inputs[-1].view(torch.uint8).view(-1, 528)[: 2 * tokens]
        # Flip the input sign so replay must refresh the normalized QR payload.
        inputs[0].view(torch.uint8).fill_(0xA0)
        cache.fill_(0xA4)
        expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs)
        assert all(a.data_ptr() != b.data_ptr() for a, b in zip(captured, expected, strict=True))
        expected_cache = cache.clone()
        cache.fill_(0xA4)
        graph.replay()
        stream.synchronize()

    assert captured[1].dtype == torch.float8_e4m3fn
    assert captured[2].dtype == torch.float8_e8m0fnu
    torch.testing.assert_close(captured[1].cpu().float(), torch.full((tokens, 1280), -256.0), rtol=0, atol=0)
    assert all(_equal(torch, a, b) for a, b in zip(captured, expected, strict=True))
    assert torch.equal(cache, expected_cache)
    graph.reset()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_applies_custom_norm_eps(npu_runtime):
    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        inputs = _make_constant_inputs(device, 96)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
            captured = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs, norm_eps=0.1)
        cache = inputs[-1].view(torch.uint8).view(-1, 528)[: 2 * 96]
        inputs[0].view(torch.uint8).fill_(0x20)
        cache.fill_(0xA4)
        expected = flashinfer.deepseek_v4_1.mla_prolog_950(*inputs, norm_eps=0.1)
        expected_cache = cache.clone()
        cache.fill_(0xA4)
        graph.replay()
        stream.synchronize()
    assert all(_equal(torch, a, b) for a, b in zip(captured, expected, strict=True))
    assert torch.equal(cache, expected_cache)
    graph.reset()
