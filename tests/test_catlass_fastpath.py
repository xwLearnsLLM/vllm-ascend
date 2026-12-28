"""Host-only checks of CATLASS dispatch with real GLM contracts and stub launches."""

import sys
from dataclasses import replace
from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from flashinfer import runtime
from flashinfer.catlass_dsl import _launcher
from flashinfer.operators import fastpath
from flashinfer.runtime import signature


class _Device(NamedTuple):
    type: str
    index: int


_NPU = _Device("npu", 0)


class _Tensor:
    layout = object()
    requires_grad = False
    format_code = 2
    format_queries = 0

    def __init__(self, shape, dtype="torch.bfloat16", device=_NPU):
        self.shape, self.ndim = shape, len(shape)
        self.dtype, self.device = dtype, device
        self.pointer = id(self)

    def stride(self, dim=None):
        strides = tuple(prod(self.shape[i + 1 :]) for i in range(self.ndim))
        return strides if dim is None else strides[dim]

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self.pointer

    def cpu(self):
        return self

    def tolist(self):
        return self.values


@pytest.fixture
def launches(monkeypatch):
    """Replace hardware and submissions, leaving the registry and dispatch guards intact."""
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))

    descriptors = runtime.get_global_registry().descriptors()
    registry = runtime.KernelRegistry(
        replace(d, runner=launch)
        for d in descriptors
        if d.op.startswith("glm_v5.") and d.backend == runtime.Backend.CATLASS_DSL
    )
    registry.freeze()
    for name in fastpath._ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(fastpath, "_plans", {})
    monkeypatch.setattr(fastpath, "_counters", [0, 0, 0, 0])
    monkeypatch.setattr(fastpath, "_reasons", {})
    monkeypatch.setattr(fastpath, "_get_registry", runtime.get_global_registry)
    monkeypatch.setattr(fastpath, "_is_compiling", lambda: False)
    monkeypatch.setattr(runtime, "current_hardware", lambda: runtime.HardwareSignature("Ascend950", 32, 262144))
    monkeypatch.setattr(fastpath, "_current_hardware", runtime.current_hardware)
    monkeypatch.setattr(signature, "_batch_format_query", None)
    monkeypatch.setattr(_launcher, "tensor_ops", lambda **kw: None)

    npu = SimpleNamespace(
        capturing=False,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: npu.capturing,
        get_device_name=lambda _: "Ascend950DT",
    )
    torch = SimpleNamespace(
        Tensor=_Tensor,
        nn=SimpleNamespace(Parameter=_Tensor),
        npu=npu,
        empty=_Tensor,
        strided=_Tensor.layout,
        dtype=str,
        device=_Device,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        jit=SimpleNamespace(is_tracing=lambda: False),
        int8="torch.int8",
        int32="torch.int32",
        float32="torch.float32",
        bfloat16="torch.bfloat16",
        _C=SimpleNamespace(_get_privateuse1_backend_name=lambda: "npu"),
        overrides=SimpleNamespace(has_torch_function=lambda _: False),
        utils=SimpleNamespace(_python_dispatch=SimpleNamespace(is_in_torch_dispatch_mode=lambda: False)),
    )

    def get_format(tensor):
        assert tensor.device.type == "npu"
        tensor.format_queries += 1
        return tensor.format_code

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=npu, get_npu_format=get_format, npu_format_cast=lambda t, _: t)
    )
    with runtime.kernel_registry_scope(registry):
        yield calls


def _indexer_inputs(prefix=(1,)):
    return (_Tensor((*prefix, 4, 8, 64)), _Tensor((*prefix, 128, 1, 64)), _Tensor((*prefix, 4, 8)))


def test_indexer_reuses_plan_without_adapter(launches, monkeypatch):
    op = "glm_v5.lightning_indexer"
    options = {"backend": "catlass_dsl", "topk_length": 8}
    warm = _indexer_inputs()
    first = fastpath.fast_call(op, warm, options)
    live = _indexer_inputs()
    second = fastpath.fast_call(op, live, options)
    assert first is not fastpath.MISS and second is not fastpath.MISS
    assert fastpath.stats()[0] == 1
    assert launches[-1][0][:3] == live
    assert all(x is not y for x, y in zip(first, second))
    assert signature._batch_format_query is None
    assert all(t.format_queries == 1 for t in (*warm, *live))

    # An integer equal to a cached bool must not silently reuse that entry.
    assert fastpath.fast_call(op, live, dict(options, return_value=0)) is fastpath.MISS
    assert fastpath.fast_call(op, live, dict(options, out=first)) is fastpath.MISS
    with monkeypatch.context() as capture:
        capture.setattr(sys.modules["torch"].npu, "capturing", True)
        assert fastpath.fast_call(op, live, options) is fastpath.MISS
    for setting in ("FLASHINFER_NPU_DISABLE_FASTPATH", "FLASHINFER_NPU_DISABLE_DISPATCH_CACHE"):
        with monkeypatch.context() as disabled:
            disabled.setenv(setting, "1")
            assert fastpath.fast_call(op, live, options) is fastpath.MISS
    assert len(launches) == 2
    runtime.clear_dispatch_cache()
    assert fastpath.fast_call(op, live, options) is not fastpath.MISS
    assert fastpath.stats()[:2] == (1, 2)


def test_indexer_checks_live_format_and_dynamic_lengths(launches):
    op = "glm_v5.lightning_indexer"
    args = _indexer_inputs(prefix=())
    options = {"layout": "TND", "topk_length": 8}
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    lengths = {
        "actual_seq_lengths_query": _Tensor((2,), "torch.int32"),
        "actual_seq_lengths_key": _Tensor((2,), "torch.int32"),
    }
    lengths["actual_seq_lengths_query"].values = [2, 4]
    lengths["actual_seq_lengths_key"].values = [64, 128]
    assert fastpath.fast_call(op, args, dict(options, **lengths)) is fastpath.MISS
    args[0].format_code = 29
    with pytest.raises(ValueError, match="ND storage"):
        fastpath.fast_call(op, args, options)
    assert len(launches) == 1


def test_sfa_checks_shared_kv_and_live_indices(launches, monkeypatch):
    from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import runner

    op = "glm_v5.sparse_flash_attention"
    q, kv = _Tensor((1, 8, 64, 512)), _Tensor((2, 128, 1, 512))
    ids = _Tensor((1, 8, 1, 2048), "torch.int32")
    options = {
        "layout_kv": "PA_BSND",
        "block_table": _Tensor((1, 2), "torch.int32"),
        "actual_seq_lengths_kv": _Tensor((1,), "torch.int32"),
        "query_rope": _Tensor((1, 8, 64, 64)),
        "key_rope": _Tensor((2, 128, 1, 64)),
    }
    checked = []

    def validate(arguments):
        checked.append(arguments["sparse_indices"])
        if arguments["sparse_indices"].invalid:
            raise ValueError("invalid sparse indices")

    monkeypatch.setattr(runner, "validate_on_device", validate)
    ids.invalid = False
    args = (q, kv, kv, ids, 1 / 24)
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    other = _Tensor(kv.shape)
    # Distinct views can share storage. Preserve both live argument slots.
    view = _Tensor(kv.shape)
    view.pointer = other.pointer
    live = (q, other, view, ids, 1 / 24)
    assert fastpath.fast_call(op, live, options) is not fastpath.MISS
    assert fastpath.stats()[0] == 1
    assert launches[-1][0][1:3] == (other, view)
    assert kv.format_queries == 1
    ids.invalid = True
    with pytest.raises(ValueError, match="invalid sparse indices"):
        fastpath.fast_call(op, live, options)
    assert checked == [ids, ids, ids]
    ids.invalid = False
    assert fastpath.fast_call(op, (q, kv, other, ids, 1 / 24), options) is fastpath.MISS
    assert len(launches) == 2


def test_gather_only_accepts_the_declared_host_slot(launches):
    op = "glm_v5.mixed_qsfa_gather"
    host = _Tensor((128, 656), "torch.uint8", _Device("cpu", 0))
    hot = _Tensor((1, 128, 1, 656), "torch.uint8")
    args = (
        _Tensor((6, 16, 576)),
        0x1000,
        128,
        hot,
        _Tensor((6, 2048), "torch.int32"),
        _Tensor((6, 2048), "torch.int32"),
    )
    options = {"host_kv": host, "backend": "catlass_dsl"}
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    assert fastpath.stats()[0] == 1 and launches[-1][0][4] is host
    assert hot.format_queries == 2
    hot.requires_grad = True
    assert fastpath.fast_call(op, args, options) is fastpath.MISS
    hot.requires_grad = False
    hot.device = host.device
    with pytest.raises(ValueError, match="same NPU"):
        fastpath.fast_call(op, args, options)
    assert len(launches) == 2


def test_mla_grad_revalidates_residual_values_on_hit(launches):
    op = "glm_v5.sparse_flash_mla_grad"
    shape = (1, 3, 64, 512)
    args = (
        _Tensor(shape),
        _Tensor(shape),
        _Tensor(shape),
        _Tensor((1, 1, 3, 64), "torch.float32"),
        _Tensor((1, 140, 1, 512)),
        _Tensor((1, 132, 1, 512)),
        _Tensor((1, 3, 1, 128), "torch.int32"),
        1 / 24,
        4,
    )
    residual = _Tensor((1,), "torch.int32")
    options = {"cmp_residual_kv": residual}
    residual.values = [-1]
    with pytest.raises(ValueError, match="non-negative"):
        fastpath.fast_call(op, args, options)
    assert not launches and not fastpath.plan_for(op).entries
    residual.values[0] = 0
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    assert fastpath.fast_call(op, args, options) is not fastpath.MISS
    assert fastpath.stats()[0] == 1
    residual.values[0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        fastpath.fast_call(op, args, options)
    assert len(launches) == 2


def test_paged_attention_reuses_nd_strategy_but_allocates_fresh_outputs(launches, monkeypatch):
    from flashinfer.glm_v5 import quant_sparse_flash_attention

    from flashinfer.aclnn import _ops
    from flashinfer.operators.models.glm_v5 import _attention_dispatch

    monkeypatch.setattr(_ops, "ensure_registered", lambda: None)
    monkeypatch.setattr(_attention_dispatch, "current_hardware", runtime.current_hardware)
    kv = _Tensor((2, 128, 1, 656), "torch.uint8")
    args = (
        _Tensor((6, 64, 576)),
        kv,
        _Tensor((6, 2048), "torch.int32"),
        _Tensor((1, 2), "torch.int32"),
        _Tensor((1,), "torch.int32"),
    )
    first = quant_sparse_flash_attention(*args, backend="catlass_dsl")
    second = quant_sparse_flash_attention(*args, backend="catlass_dsl")
    assert all(x is not y for x, y in zip(first, second))
    assert all(x.format_queries == 1 for x in first)
    assert all(x.format_queries == 0 for x in second)
    assert launches[-1][0][-2:] == second

    # Same shape, incompatible page pitch. Metadata validation must rerun.
    with monkeypatch.context() as changed:
        strides = (1, *kv.stride()[1:])
        changed.setattr(kv, "stride", lambda dim=None: strides if dim is None else strides[dim])
        with pytest.raises(ValueError, match="non-overlapping pages"):
            quant_sparse_flash_attention(*args, backend="catlass_dsl")
    assert len(launches) == 2
    runtime.clear_dispatch_cache()
    after_clear = quant_sparse_flash_attention(*args, backend="catlass_dsl")
    assert all(x.format_queries == 1 for x in after_clear)


def test_late_launcher_reuses_python_entry(launches, monkeypatch):
    """A later queued launch should upgrade both operations without re-admission."""
    op = "glm_v5.lightning_indexer"
    options = {"backend": "catlass_dsl", "topk_length": 8}
    tensors = _indexer_inputs()
    first = fastpath.fast_call(op, tensors, options)
    assert first is not fastpath.MISS
    reads, prepared, allocated = [], [], []

    def tensor_metadata(slots, index):
        reads.append((tuple(slots), index))
        return tuple(None if t is None else (t.dtype, t.shape, t.stride(), t.format_code) for t in slots)

    def output_allocator(specs):
        prepared.append(specs)

        def allocate():
            allocated.append(True)
            return [_Tensor(shape, dtype, device) for shape, dtype, device, _, _ in specs]

        return allocate

    native = SimpleNamespace(tensor_metadata=tensor_metadata, output_allocator=output_allocator)
    monkeypatch.setattr(_launcher, "tensor_ops", lambda **kw: native)
    live = _indexer_inputs()
    second = fastpath.fast_call(op, live, options)
    third = fastpath.fast_call(op, live, options)
    assert len(launches) == 3 and fastpath.stats()[:2] == (2, 1)
    assert len(reads) == 2 and reads[0][0][:3] == live and reads[0][1] == 0
    assert len(prepared) == 1 and len(allocated) == 2
    assert all(x is not y for x, y in zip(second, third))
    assert all(t.format_queries == 0 for t in live)
