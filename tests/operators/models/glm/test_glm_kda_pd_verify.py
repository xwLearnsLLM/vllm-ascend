"""Public native Verify checks, including all five mutations and graph replay."""

import inspect

import pytest

DEVICE = [
    pytest.mark.requires_soc("Ascend910B", "Ascend910C"),
    pytest.mark.real_compile,
]


@pytest.fixture
def runtime(npu_runtime, aot_runtime):
    from flashinfer.glm import glm_kda_pd_verify

    torch, _ = npu_runtime
    torch.set_num_threads(4)
    return torch, glm_kda_pd_verify


def run(case, operator, *, stream=None):
    import torch

    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import check
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    expected, actual = case.clone(), case.clone("npu")
    want = reference(*expected.arguments(), **expected.attributes)
    if stream is not None:
        stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream or torch.npu.current_stream()):
        result = operator(*actual.arguments(), **actual.attributes)
    torch.npu.synchronize()
    check(case, actual, result, expected, want)


EDGE_CASES = [
    pytest.param({"lengths": (6,) * 10, "capacity": 192}, id="main-b10-c192"),
    pytest.param({"lengths": (6,)}, id="b1"),
    pytest.param({"lengths": (6,) * 50}, id="b50"),
    pytest.param(
        {
            "lengths": (0, 1, 2, 5, 6),
            "capacity": 20,
            "pages": (9, 2, 15, 4, 12),
            "accepted": (-1, 0, 1, 6, 99),
            "padded": True,
        },
        id="short-windows-padded-noncontiguous-pages",
    ),
    pytest.param(
        {"lengths": (6, 0, 1), "capacity": 32, "pages": (0, 9, 4), "padded": True},
        id="null-page-empty-request",
    ),
    pytest.param({"lengths": (0, 0), "capacity": 12}, id="all-empty"),
    pytest.param({"lengths": (0,) * 10, "capacity": 0}, id="empty-capacity"),
    pytest.param({"lengths": (), "capacity": 5}, id="empty-batch"),
    pytest.param({"lengths": (6,), "zero_qk": True}, id="zero-query-key"),
    pytest.param(
        {"lengths": (3, 4), "capacity": 11, "accepted": (2, 5), "padded": True},
        id="short-padded-history",
    ),
]


@pytest.mark.parametrize("configuration", EDGE_CASES)
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_boundaries(runtime, configuration):
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case

    _, operator = runtime
    run(make_case(**configuration), operator)


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_nondefault_stream_and_bf16_gamma(runtime):
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case

    torch, operator = runtime
    case = make_case((1, 2, 5), padded=True, gamma_dtype=torch.bfloat16, lower_bound=-0.01)
    case.attributes["norm_eps"] = 0.125
    run(case, operator, stream=torch.npu.Stream())


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_native_base_format_records(runtime):
    """A normal 4-D TorchNPU tensor is NCHW; preserve its input mutation alias."""
    import torch_npu

    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import check
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    torch, operator = runtime
    case = make_case((6, 2), padded=True)
    expected, actual = case.clone(), case.clone("npu")
    want = reference(*expected.arguments(), **expected.attributes)
    for name in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
        tensor = torch_npu.npu_format_cast(actual.tensors[name], 0)
        actual.tensors[name] = tensor
        actual.backing[name] = tensor.reshape(-1)
        assert int(torch_npu.get_npu_format(tensor)) == 0
    result = operator(*actual.arguments(), **actual.attributes, backend="ascendc")
    torch.npu.synchronize()
    check(case, actual, result, expected, want)


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_native_nchw_checkpoint_and_gate(runtime):
    """Read a real NCHW checkpoint through the runner's flat storage-span view."""
    import torch_npu

    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import check
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    torch, operator = runtime
    case = make_case((6, 2), capacity=16, padded=False)
    # Use a dense, zero-offset CPU backing for the two allocations replaced
    # below, so the common comparison still checks every read-only byte.
    for name in ("checkpoint", "g1"):
        tensor = case.tensors[name].clone()
        case.tensors[name] = tensor
        case.backing[name] = tensor.reshape(-1)
    expected, actual = case.clone(), case.clone("npu")
    want = reference(*expected.arguments(), **expected.attributes)
    for name in ("checkpoint", "g1"):
        source = actual.tensors[name]
        tensor = torch.empty(source.shape, dtype=source.dtype, device=source.device)
        tensor.copy_(source)
        assert int(torch_npu.get_npu_format(tensor)) == 0
        actual.tensors[name] = tensor
        actual.backing[name] = tensor.reshape(-1)
    checkpoint = actual.tensors["checkpoint"]
    span = checkpoint.as_strided((checkpoint.numel(),), (1,))
    assert span.data_ptr() == checkpoint.data_ptr()
    assert int(torch_npu.get_npu_format(span)) == 0
    result = operator(*actual.arguments(), **actual.attributes)
    torch.npu.synchronize()
    check(case, actual, result, expected, want)


@pytest.mark.requires_soc("Ascend910B")
@pytest.mark.real_compile
@pytest.mark.parametrize("batch", (1, 10))
def test_graph_device_metadata(runtime, batch):
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import check
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    torch, operator = runtime
    capacity = 192 if batch == 10 else 10
    case = make_case((6,) * batch, capacity=capacity, padded=True)
    actual = case.clone("npu")
    operator(*actual.arguments(), **actual.attributes, backend="ascendc")
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = operator(*actual.arguments(), **actual.attributes, backend="ascendc")
    for replay in range(3):
        changed = make_case(
            tuple((i + replay) % 7 for i in range(batch)),
            capacity=capacity,
            pages=tuple(range(batch, 0, -1)),
            accepted=tuple((i + replay) % 6 for i in range(batch)),
            seed=5311 + replay,
            padded=True,
        )
        if replay == 2:
            changed.tensors["state_indices"][0] = 0
        expected = changed.clone()
        want = reference(*expected.arguments(), **expected.attributes)
        for name in actual.backing:
            actual.backing[name].copy_(changed.backing[name])
        graph.replay()
        torch.npu.synchronize()
        check(changed, actual, result, expected, want)


def test_schema_and_fake():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    import flashinfer
    from flashinfer.glm import glm_kda_pd_verify
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import (
        MUTABLE,
        NAMES,
        make_case,
    )

    assert not hasattr(flashinfer, "glm_kda_pd_verify")
    assert not hasattr(flashinfer.attention, "glm_kda_pd_verify")
    assert "glm" in flashinfer.__all__
    assert "glm_kda_pd_verify" in flashinfer.glm.__all__
    assert flashinfer.glm.glm_kda_pd_verify is glm_kda_pd_verify
    assert tuple(inspect.signature(glm_kda_pd_verify).parameters)[:17] == NAMES
    with FakeTensorMode():
        output = glm_kda_pd_verify(*make_case().arguments())
        assert output.shape == (6, 64, 128) and output.dtype == torch.bfloat16
    schema = torch.ops.flashinfer.glm_kda_pd_verify.default._schema
    assert tuple(a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write) == MUTABLE


@pytest.mark.parametrize(
    "invalid",
    (
        "record_last_stride_nonunit",
        "record_internal_overlap",
        "record_zero_outer_stride",
        "history_overlap",
        "checkpoint_internal_overlap",
        "checkpoint_v_stride_too_large",
        "negative_eps",
        "huge_eps",
        "tiny_eps",
        "bool_eps",
        "bool_lower_bound",
        "lower_bound_too_low",
        "lower_bound_zero",
        "lower_bound_positive",
        "lower_bound_underflow",
        "lower_bound_nan",
        "heads",
        "head_dim",
        "conv_width",
        "window_size",
        "g1_batch",
        "qkv_dtype",
        "checkpoint_dtype",
        "record_capacity_lt_batch",
        "zero_pages",
        "history_last_stride_nonunit",
        "checkpoint_last_stride_nonunit",
    ),
)
def test_contract_rejection(invalid):
    import torch

    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.validation import validate

    case = make_case()
    p = case.tensors["checkpoint"].size(0)
    r = case.tensors["correction"].size(0)
    if invalid == "record_last_stride_nonunit":
        case.tensors["correction"] = torch.empty(r, 64, 6, 256)[..., ::2]
    elif invalid == "record_internal_overlap":
        case.tensors["correction"] = torch.empty(r * 64 * 6 * 128).as_strided(
            (r, 64, 6, 128), (64 * 6 * 128, 6 * 128, 64, 1)
        )
    elif invalid == "record_zero_outer_stride":
        case.tensors["decay_cache"] = case.tensors["decay_cache"][:, :, :1].expand(-1, -1, 6, -1)
    elif invalid == "history_overlap":
        case.tensors["conv_history"] = case.tensors["conv_history"][:, :1].expand(-1, 8, -1)
    elif invalid == "checkpoint_internal_overlap":
        case.tensors["checkpoint"] = torch.empty(p * 64 * 128 * 128, dtype=torch.bfloat16).as_strided(
            (p, 64, 128, 128), (64 * 128 * 128, 100, 128, 1)
        )
    elif invalid == "checkpoint_v_stride_too_large":
        case.tensors["checkpoint"] = torch.empty(128, 9, 64, 128, dtype=torch.bfloat16).permute(1, 2, 0, 3)
        case.tensors["conv_history"] = torch.empty(9, 8, 24576, dtype=torch.bfloat16)
    elif invalid == "heads":
        case.tensors["g1"] = case.tensors["g1"][:, :, :32]
    elif invalid == "head_dim":
        case.tensors["norm_weight"] = torch.ones(64, dtype=torch.float32)
    elif invalid == "conv_width":
        case.tensors["conv_weights"] = torch.zeros(3, 24576, dtype=torch.bfloat16)
    elif invalid == "window_size":
        case.tensors["correction"] = torch.zeros(r, 64, 8, 128, dtype=torch.float32)
    elif invalid == "g1_batch":
        case.tensors["g1"] = torch.zeros(2, 6, 64, 128, dtype=torch.bfloat16)
    elif invalid == "qkv_dtype":
        case.tensors["qkv"] = case.tensors["qkv"].to(torch.float16)
    elif invalid == "checkpoint_dtype":
        case.tensors["checkpoint"] = case.tensors["checkpoint"].float()
    elif invalid == "record_capacity_lt_batch":
        case.tensors["correction"] = case.tensors["correction"][:0]
        case.tensors["key_gate"] = case.tensors["key_gate"][:0]
        case.tensors["decay_cache"] = case.tensors["decay_cache"][:0]
        case.tensors["normalized_key_cache"] = case.tensors["normalized_key_cache"][:0]
    elif invalid == "zero_pages":
        case.tensors["conv_history"] = torch.empty(0, 8, 24576, dtype=torch.bfloat16)
        case.tensors["checkpoint"] = torch.empty(0, 64, 128, 128, dtype=torch.bfloat16)
    elif invalid == "history_last_stride_nonunit":
        case.tensors["conv_history"] = torch.empty(p, 8, 24576 * 2, dtype=torch.bfloat16)[..., ::2]
    elif invalid == "checkpoint_last_stride_nonunit":
        case.tensors["checkpoint"] = torch.empty(p, 64, 128, 256, dtype=torch.bfloat16)[..., ::2]
    elif invalid in ("negative_eps", "huge_eps", "tiny_eps", "bool_eps"):
        case.attributes["norm_eps"] = {
            "negative_eps": -1.0,
            "huge_eps": 1e100,
            "tiny_eps": 1e-100,
            "bool_eps": True,
        }[invalid]
    else:
        case.attributes["lower_bound"] = {
            "bool_lower_bound": False,
            "lower_bound_too_low": -5.5,
            "lower_bound_zero": 0.0,
            "lower_bound_positive": 1.0,
            "lower_bound_underflow": -1e-100,
            "lower_bound_nan": float("nan"),
        }[invalid]
    with pytest.raises(ValueError):
        validate(*case.arguments(), **case.attributes)


def test_cpu_tensors_rejected():
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.validation import validate

    case = make_case()
    with pytest.raises(ValueError, match="NPU"):
        validate(*case.arguments(), **case.attributes, storage=True)


def test_unsupported_soc_rejected():
    from dataclasses import replace

    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.runtime import HardwareSignature, DispatchError, build_signature, dispatch
    from flashinfer.runtime.signature import with_nd_output

    case = make_case()
    tensors = case.arguments()
    sig = build_signature(
        "glm.glm_kda_pd_verify",
        tensors,
        specializations={"tensor_contract": "supported"},
    )
    sig = replace(sig, physical_layouts=("ND",) * len(tensors))
    sig = with_nd_output(sig, "bfloat16", (tensors[0].size(0), 64, 128))
    with pytest.raises(DispatchError):
        dispatch(
            sig,
            hardware=HardwareSignature(soc_model="Ascend950"),
            backend="auto",
        )


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_mutable_input_overlap(runtime):
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case

    _, operator = runtime
    case = make_case().clone("npu")
    case.tensors["normalized_key_cache"] = case.tensors["decay_cache"]
    with pytest.raises(ValueError, match="must not overlap"):
        operator(*case.arguments(), **case.attributes, backend="ascendc")


def test_a3_graph_requires_device_acceptance():
    from flashinfer.ascendc.models.glm.glm_kda_pd_verify.implementation import (
        IMPLEMENTATIONS,
    )
    from flashinfer.runtime import GraphCapability

    a3 = next(impl for impl in IMPLEMENTATIONS if impl.native.target_soc == "Ascend910C")
    assert a3.bind().graph_capability == GraphCapability.NOT_CAPTURABLE


def _make_guarded_strided_view(tensor, outer_pads, offset, perm=None, sentinel=0.375):
    """Build a non-contiguous view inside guarded storage with offset, pads, and optional outer perm."""
    import torch

    shape = list(tensor.shape)
    rank = len(shape)
    if perm is None:
        perm = list(range(rank))
    assert perm[-1] == rank - 1
    phys_shape = [shape[axis] for axis in perm]
    phys_strides = [0] * rank
    phys_strides[-1] = 1
    for i in range(rank - 2, -1, -1):
        phys_strides[i] = phys_shape[i + 1] * phys_strides[i + 1] + outer_pads[i]
    strides = [0] * rank
    for pi, orig_axis in enumerate(perm):
        strides[orig_axis] = phys_strides[pi]
    span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
    tail_guard = 37
    buf = torch.full((offset + span + tail_guard,), sentinel, dtype=tensor.dtype, device=tensor.device)
    view = buf.as_strided(tuple(shape), tuple(strides), offset)
    view.copy_(tensor)
    return buf, view, tuple(shape), tuple(strides), offset, sentinel


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            {
                "lengths": (6, 4, 2, 0, 5, 6),
                "capacity": 32,
                "pages": (9, 2, 15, 0, 4, 12),
                "accepted": (1, 3, 6, 0, 2, 5),
            },
            id="mixed-windows-all6-noncontig",
        ),
        pytest.param(
            {"lengths": (6,) * 10, "capacity": 192},
            id="b10-pairfull-all6-noncontig",
        ),
    ],
)
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_noncontiguous_all_six_caches(runtime, cfg):
    """Verify all six caches with independent non-32B-aligned strides, outer perms, offsets, and guards."""
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import (
        compare_values,
        exact,
    )
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    torch, operator = runtime
    case = make_case(**cfg)
    expected = case.clone()
    want = reference(*expected.arguments(), **expected.attributes)
    actual = case.clone("npu")

    layouts = (
        ("conv_history", [17, 5], 13, [1, 0, 2]),
        ("checkpoint", [5, 3, 1], 7, [1, 0, 2, 3]),
        ("correction", [5, 7, 3], 5, [0, 1, 2, 3]),
        ("key_gate", [11, 9, 5], 3, [0, 2, 1, 3]),
        ("decay_cache", [3, 5, 1], 9, [1, 0, 2, 3]),
        ("normalized_key_cache", [7, 1, 3], 11, [2, 1, 0, 3]),
    )
    guards = []
    metas = []
    for name, pads, offset, perm in layouts:
        buf, view, sh, st, off, sent = _make_guarded_strided_view(actual.tensors[name], pads, offset, perm)
        actual.tensors[name] = view
        guards.append((name, buf, sh, st, off, sent))
        metas.append((name, view.data_ptr(), view.storage_offset(), view.stride()))

    result = operator(*actual.arguments(), **actual.attributes)
    torch.npu.synchronize()

    # 1. Preserve in-place storage/alias identity on all six caches.
    for name, dp, off, st in metas:
        t = actual.tensors[name]
        assert (t.data_ptr(), t.storage_offset(), t.stride()) == (dp, off, st), name

    # 2. Exact conv_history, readonly checkpoint, untouched key_gate[..., 128:], and active values.
    assert exact(actual.tensors["conv_history"].cpu(), expected.tensors["conv_history"])
    assert exact(actual.tensors["checkpoint"].cpu(), expected.tensors["checkpoint"])
    assert exact(
        actual.tensors["key_gate"][..., 128:].cpu(),
        expected.tensors["key_gate"][..., 128:],
    )
    compare_values(result.cpu(), want, "gated")
    for name in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
        compare_values(actual.tensors[name].cpu(), expected.tensors[name], name)

    # 3. Verify untouched storage outside each view (offset lead, outer padding, tail guard).
    for name, buf, sh, st, off, sent in guards:
        buf.as_strided(sh, st, off).fill_(sent)
        assert (buf != sent).sum().item() == 0, f"guard corrupted for {name}"


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
def test_noncontiguous_storage_oob_rejected(runtime):
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case

    torch, operator = runtime
    case = make_case().clone("npu")
    # Create a valid strided view with non-zero offset, then shrink backing storage to trigger OOB check.
    r = case.tensors["correction"].size(0)
    raw = torch.empty(r * 64 * 6 * 128 + 16, dtype=torch.float32, device="npu")
    view = raw.as_strided((r, 64, 6, 128), (64 * 6 * 128, 6 * 128, 128, 1), 1)
    raw.untyped_storage().resize_(r * 64 * 6 * 128 * 4)
    case.tensors["correction"] = view
    with pytest.raises(ValueError, match="storage allocation"):
        operator(*case.arguments(), **case.attributes)


@pytest.mark.requires_soc("Ascend910B")
@pytest.mark.real_compile
def test_noncontiguous_graph_replay(runtime):
    """Capture and replay NPU Graph with all six caches non-contiguous and unaligned."""
    from flashinfer.operators.models.glm.glm_kda_pd_verify.cases import make_case
    from flashinfer.operators.models.glm.glm_kda_pd_verify.compare import (
        compare_values,
        exact,
    )
    from flashinfer.operators.models.glm.glm_kda_pd_verify.golden import reference

    torch, operator = runtime
    case = make_case(
        lengths=(6, 4, 2, 5),
        capacity=24,
        pages=(7, 3, 11, 5),
        accepted=(1, 2, 4, 6),
    )
    actual = case.clone("npu")
    layouts = (
        ("conv_history", [13, 3], 7, [1, 0, 2]),
        ("checkpoint", [5, 3, 1], 5, [1, 0, 2, 3]),
        ("correction", [3, 5, 1], 3, [0, 1, 2, 3]),
        ("key_gate", [7, 5, 3], 5, [0, 2, 1, 3]),
        ("decay_cache", [3, 1, 5], 7, [1, 0, 2, 3]),
        ("normalized_key_cache", [5, 3, 1], 9, [2, 1, 0, 3]),
    )
    guards = []
    for name, pads, offset, perm in layouts:
        buf, view, sh, st, off, sent = _make_guarded_strided_view(actual.tensors[name], pads, offset, perm)
        actual.tensors[name] = view
        guards.append((name, buf, sh, st, off, sent))

    # Warmup outside capture
    _ = operator(*actual.arguments(), **actual.attributes)
    torch.npu.synchronize()

    # Reset mutable caches for clean graph capture + replay check
    for name in ("conv_history", "correction", "key_gate", "decay_cache", "normalized_key_cache"):
        actual.tensors[name].copy_(case.tensors[name].to("npu"))
    expected = case.clone()
    want = reference(*expected.arguments(), **expected.attributes)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_buf = operator(*actual.arguments(), **actual.attributes)
    graph.replay()
    torch.npu.synchronize()

    # Note: capture itself did not execute; one replay executed once from reset state.
    assert exact(actual.tensors["conv_history"].cpu(), expected.tensors["conv_history"])
    assert exact(
        actual.tensors["key_gate"][..., 128:].cpu(),
        expected.tensors["key_gate"][..., 128:],
    )
    compare_values(out_buf.cpu(), want, "graph/gated")
    for name in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
        compare_values(actual.tensors[name].cpu(), expected.tensors[name], f"graph/{name}")
    for name, buf, sh, st, off, sent in guards:
        buf.as_strided(sh, st, off).fill_(sent)
        assert (buf != sent).sum().item() == 0, f"graph guard corrupted for {name}"
