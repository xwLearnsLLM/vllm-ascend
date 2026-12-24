"""Single-kernel MegaCompressor contract tests."""

from importlib import import_module

import pytest
import torch

import flashinfer
from flashinfer.npu import GraphCapability, graph_requirements
from flashinfer.operators.models.deepseek_v4_1.mega_compressor import reference

mega_operator = import_module("flashinfer.operators.models.deepseek_v4_1.mega_compressor.operator")


def _cpu_inputs(tokens=2):
    return dict(
        x=torch.empty((tokens, 5120), dtype=torch.bfloat16),
        qr=torch.empty((tokens, 1280), dtype=torch.bfloat16),
        wq_b_nz=torch.empty((1280, 4096), dtype=torch.int8),
        wq_b_scale=torch.empty((4096,), dtype=torch.float32),
        w_w=torch.empty((32, 5120), dtype=torch.bfloat16),
        rope_sin=torch.empty((tokens, 64), dtype=torch.float32),
        rope_cos=torch.empty((tokens, 64), dtype=torch.float32),
        wkv=torch.empty((512, 5120), dtype=torch.bfloat16),
        wgate=torch.empty((512, 5120), dtype=torch.bfloat16),
        state_cache=torch.empty((8, 128, 1024), dtype=torch.float32),
        norm_weight=torch.empty((512,), dtype=torch.bfloat16),
        w_k=torch.empty((128, 512), dtype=torch.bfloat16),
        norm_weight_k=torch.empty((128,), dtype=torch.bfloat16),
        cache_index=torch.zeros((tokens, 2), dtype=torch.int32),
        index_kv_cache=torch.empty((8, 64, 1, 128), dtype=torch.int8),
        index_kv_descale_cache=torch.empty((8, 64, 1, 1), dtype=torch.float16),
        long_kv_cache=torch.empty((8, 64, 1, 512), dtype=torch.bfloat16),
        state_block_table=torch.zeros((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        seqused=torch.full((1,), tokens, dtype=torch.int32),
        start_pos=torch.zeros((1,), dtype=torch.int32),
    )


@pytest.mark.parametrize("soc", ["Ascend910B", "Ascend910C"])
def test_graph_registration(soc):
    kernel_id = f"ascendc/deepseek_v4_1/mega_compressor/native/{soc}"
    assert graph_requirements(kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    from flashinfer.operators.implementation import implementations

    impl = next(item for item in implementations(domain="deepseek_v4_1") if item.kernel_id == kernel_id)
    assert impl.op == mega_operator.OP
    assert impl.bind().graph_replay.validated_kernel_id == kernel_id


def test_fused_submission_preserves_inputs_mapping_and_cache_aliases(monkeypatch):
    inputs = _cpu_inputs()
    q_outputs = (
        torch.empty((2, 32, 128), dtype=torch.int8),
        torch.empty((2, 32), dtype=torch.float16),
        torch.empty((2, 32), dtype=torch.float32),
    )

    monkeypatch.setattr(mega_operator, "_check_device_inputs", lambda *args: None)
    calls = []

    def submit(*args, **kwargs):
        calls.append("mega")
        assert len(args) == 22
        for pos, name in enumerate(inputs):
            assert args[pos] is inputs[name], name
        assert args[21] is None
        assert kwargs["cmp_ratio"] == 2
        assert kwargs["coff"] == 1
        assert kwargs["cache_mode"] == 2
        assert kwargs["grad_enabled"] is False
        return q_outputs

    monkeypatch.setattr(mega_operator, "_submit_fused", submit)
    outputs = mega_operator._mega_compressor_impl(**inputs, cmp_ratio=2, coff=1, cache_mode=2)
    assert calls == ["mega"]
    assert len(outputs) == len(q_outputs)
    assert all(actual is expected for actual, expected in zip(outputs, q_outputs))


def test_zero_tokens_returns_shape_derived_empty_outputs_without_launches():
    inputs = _cpu_inputs(tokens=0)
    inputs["w_w"] = torch.empty((7, 5120), dtype=torch.bfloat16)
    inputs["wq_b_nz"] = torch.empty((1280, 35), dtype=torch.int8)
    outputs = mega_operator._mega_compressor_impl(**inputs)
    assert tuple(outputs[0].shape) == (0, 7, 5)
    assert tuple(outputs[1].shape) == (0, 7)
    assert tuple(outputs[2].shape) == (0, 7)


def test_public_namespace_and_single_registration():
    from flashinfer.deepseek_v4_1 import mega_compressor
    from flashinfer.operators.runtime import torch_declarations

    assert mega_compressor is flashinfer.deepseek_v4_1.mega_compressor
    assert "mega_compressor" in flashinfer.deepseek_v4_1.__all__
    assert not hasattr(flashinfer.deepseek, "mega_compressor")
    assert not hasattr(flashinfer, "mega_compressor")
    matches = [decl for decl in torch_declarations() if decl.name == "flashinfer::mega_compressor"]
    assert len(matches) == 1
    assert matches[0] is mega_operator.torch_declarations()[0]


@pytest.mark.parametrize("options", [{"cmp_ratio": 4}, {"cache_mode": 1}, {"coff": 2}, {"grad_enabled": True}])
def test_single_token_requires_ring_inference(options):
    # For T=1 the ordinary compressed shape can also have one row.
    with pytest.raises(ValueError, match="MegaCompressor requires"):
        mega_operator._meta(**_cpu_inputs(tokens=1), **options)


def test_single_torch_schema_mutates_all_caller_owned_caches():
    (declaration,) = mega_operator.torch_declarations()
    assert declaration.name == "flashinfer::mega_compressor"
    assert declaration.mutates_args == (
        "state_cache",
        "index_kv_cache",
        "index_kv_descale_cache",
        "long_kv_cache",
    )
    assert declaration.schema.endswith("-> (Tensor, Tensor, Tensor)")


def test_meta_returns_only_qw_public_outputs():
    args = _cpu_inputs()
    required = (
        "x",
        "qr",
        "wq_b_nz",
        "wq_b_scale",
        "w_w",
        "rope_sin",
        "rope_cos",
        "wkv",
        "wgate",
        "state_cache",
        "norm_weight",
        "w_k",
        "norm_weight_k",
        "cache_index",
        "index_kv_cache",
        "index_kv_descale_cache",
        "long_kv_cache",
        "state_block_table",
        "cu_seqlens",
        "seqused",
        "start_pos",
    )
    outputs = mega_operator._meta(*(args[name] for name in required))
    assert tuple(output.shape for output in outputs) == (
        (2, 32, 128),
        (2, 32),
        (2, 32),
    )


@pytest.mark.parametrize("name", ["index_kv_cache", "index_kv_descale_cache", "long_kv_cache"])
def test_rejects_overlapping_slots(name):
    inputs = _cpu_inputs()
    inputs[name] = inputs[name][:, :1].expand_as(inputs[name])
    with pytest.raises(ValueError, match=name):
        mega_operator._meta(**inputs)


def test_meta_optional_inputs_and_strided_caches():
    inputs = _cpu_inputs()
    inputs["norm_weight_k"] = inputs["norm_weight_k"].float()
    inputs["seqused"] = inputs["start_pos"] = None
    for name in mega_operator.MUTATES_ARGS[1:]:
        inputs[name] = inputs[name][:, ::2, 0]
    assert mega_operator._meta(**inputs)[0].shape == (2, 32, 128)


@pytest.mark.parametrize(
    "name, value",
    [
        ("norm_eps", 1e-60),
        ("softmax_scale", float("inf")),
        ("cu_seqlens", None),
        ("cu_seqlens", torch.tensor([0, 3], dtype=torch.int32)),
        ("start_pos", torch.tensor([-1], dtype=torch.int32)),
    ],
)
def test_meta_invalid_inputs(name, value):
    inputs = _cpu_inputs()
    inputs[name] = value
    with pytest.raises(ValueError, match=name):
        mega_operator._meta(**inputs)


def _sample(tokens):
    inputs = _cpu_inputs(tokens)
    generator = torch.Generator().manual_seed(20261212)
    for name, value in zip(tuple(inputs)[:7], reference.query_inputs(tokens, 20261212)):
        inputs[name] = value
    for name in ("wkv", "wgate", "w_k"):
        weight = inputs[name]
        inputs[name] = (torch.randn(weight.shape, generator=generator) / weight.size(1) ** 0.5).bfloat16()
    for name in ("norm_weight", "norm_weight_k"):
        inputs[name] = (torch.rand(inputs[name].shape, generator=generator) * 0.5 + 0.75).bfloat16()
    inputs["state_cache"].normal_(generator=generator)
    inputs["index_kv_cache"].fill_(11)
    inputs["index_kv_descale_cache"].fill_(1)
    inputs["long_kv_cache"].fill_(2)
    inputs["cache_index"] = torch.tensor([divmod(i + 3, 64) for i in range(tokens)], dtype=torch.int32)
    inputs["cache_index"][0] = -1
    if tokens > 128:
        inputs["start_pos"][0] = 1
        inputs["norm_weight_k"] = inputs["norm_weight_k"].float()
    inputs["ape"] = torch.randn((2, 512), generator=generator) if tokens == 6 else None
    return tuple(inputs.values())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@torch.no_grad()
def test_strided_cache_writeback_preserves_storage_gaps(npu_runtime, aot_runtime):
    _, torch_npu = npu_runtime
    inputs = _sample(128)
    dense = reference.device_inputs(inputs, torch_npu)
    strided = list(reference.device_inputs(inputs, torch_npu))
    backings = []
    for index in (14, 15, 16):
        cache = strided[index]
        pages, slots, _, width = cache.shape
        backing = cache.new_full((pages + 1, slots * 2 + 2, 1, width + 2), 7)
        backing = torch_npu.npu_format_cast(backing, 2)
        view = backing[1:, 2::2, :, 1:-1]
        view.copy_(cache)
        strided[index] = view
        backings.append(backing)

    expected = flashinfer.deepseek_v4_1.mega_compressor(*dense)
    actual = flashinfer.deepseek_v4_1.mega_compressor(*strided)
    for result, ref in zip((*actual, strided[9]), (*expected, dense[9]), strict=True):
        torch.testing.assert_close(result.cpu(), ref.cpu(), atol=0, rtol=0)
    for backing, cache in zip(backings, dense[14:17], strict=True):
        reference_storage = torch.full(backing.shape, 7, dtype=backing.dtype)
        reference_storage[1:, 2::2, :, 1:-1].copy_(cache.cpu())
        assert torch.equal(backing.cpu(), reference_storage)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("tokens,graph_capture", [(6, False), (6, True), (129, False)], ids=["eager", "graph", "ring"])
@torch.no_grad()
def test_fused_matches_torch_reference(npu_runtime, aot_runtime, tokens, graph_capture):
    from flashinfer.runtime import DispatchError, current_hardware

    _, torch_npu = npu_runtime
    inputs = _sample(tokens)
    if graph_capture:
        inputs = (*inputs[:-1], None)
    expected_outputs, expected_caches = reference.golden(*inputs)
    args = reference.device_inputs(inputs, torch_npu)
    caches = (args[9], *args[14:17])
    initial = tuple(cache.clone() for cache in caches)

    def run(**selectors):
        return flashinfer.deepseek_v4_1.mega_compressor(*args, **selectors)

    selectors = {}
    if graph_capture:
        with pytest.raises(DispatchError):
            run(backend="invalid")
        with pytest.raises(DispatchError):
            run(kernel_id="missing")
        selectors = dict(
            backend="ascendc", kernel_id=f"ascendc/deepseek_v4_1/mega_compressor/native/{current_hardware().soc_model}"
        )
    outputs = run(**selectors)
    for actual, expected, atol in zip(outputs, expected_outputs, (1, 0.001, 0.001)):
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=0)
    cache_snapshot = tuple(cache.clone() for cache in caches)
    # Mask by physical address. A freshly written INT8 value can equal the sentinel.
    state_mask = torch.ones(inputs[9].shape[:2], dtype=torch.bool)
    positions = torch.arange(tokens) + inputs[20][0]
    state_mask[0, positions % state_mask.size(1)] = False
    slot_mask = torch.ones(inputs[14].shape[:2], dtype=torch.bool)
    valid = inputs[13][inputs[13][:, 0] >= 0].long()
    slot_mask[valid[:, 0], valid[:, 1]] = False
    for actual, expected, mask, atol in zip(
        caches, expected_caches, (state_mask, slot_mask, slot_mask, slot_mask), (1e-4, 2, 0.001, 0.032)
    ):
        value = actual.cpu()
        torch.testing.assert_close(value, expected, atol=atol, rtol=0)
        assert torch.equal(value[mask], expected[mask])
    if graph_capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=False):
            captured = run(**selectors)
        torch.npu.synchronize()
        for _ in range(3):
            for cache, original in zip(caches, initial):
                cache.copy_(original)
            for actual in captured:
                actual.fill_(0)
            graph.replay()
            torch.npu.synchronize()
            for actual, expected in zip((*captured, *caches), (*outputs, *cache_snapshot)):
                assert torch.equal(actual, expected)
