"""Public-entry, contract, and numerical acceptance tests for QLI."""

import importlib
import inspect

import pytest

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer import layout
from flashinfer.operators.models.deepseek_v4_1.quant_lightning_indexer import cases
from flashinfer.runtime import GraphCapability, get_global_registry
from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.quant_lightning_indexer"
BACKEND = "catlass_dsl"
KERNEL_ID = "catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950"
ENTRY = "flashinfer.operators.models.deepseek_v4_1.quant_lightning_indexer.entry"
DSL = "flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.quant_lightning_indexer"

_CHUNK_ROWS = 4096
_CYCLE = (80, 20, 60, 40, 70, 30, 50, 10)


def _public_entry():
    return importlib.import_module(ENTRY)


def _dsl_api():
    return importlib.import_module(DSL)


def _long_run_context(rows):
    values = [_CYCLE[i % len(_CYCLE)] for i in range(rows)]
    values[rows - 8] = 10
    values[-1] = 96
    return tuple(values)


_RUN_DOMAIN_CASES = (
    pytest.param(
        {
            "page_kv": 128,
            "kvlen": 16384,
            "topk": 512,
            "return_value": True,
            "request_runs": (6,),
            "context_lens": (60, 16, 48, 8, 32, 64),
            "seed": 301,
        },
        id="aligned-single-block-nonmonotone",
    ),
    pytest.param(
        {
            "page_kv": 64,
            "kvlen": 16384,
            "topk": 512,
            "return_value": True,
            "request_runs": (12,),
            "context_lens": (60, 16, 48, 8, 32, 64, 58, 12, 44, 4, 28, 72),
            "seed": 302,
        },
        id="aligned-multi-block-nonmonotone",
    ),
    pytest.param(
        {
            "page_kv": 128,
            "kvlen": 16384,
            "topk": 512,
            "return_value": True,
            "request_runs": (3, 1, 4),
            "context_lens": (40, 5, 60, 1, 30, 70, 10, 80),
            "seed": 303,
        },
        id="ragged-nonmonotone",
    ),
    pytest.param(
        {
            "page_kv": 64,
            "kvlen": 16384,
            "topk": 512,
            "return_value": True,
            "request_runs": (_CHUNK_ROWS + 7,),
            "context_lens": _long_run_context(_CHUNK_ROWS + 7),
            "seed": 304,
        },
        id="cross-chunk-nonmonotone",
    ),
)


def test_declared_graph_capability_and_kernel_id():
    from flashinfer.npu import graph_requirements
    from flashinfer.operators.implementation import implementations

    matching = [impl for impl in implementations(backend=BACKEND) if impl.op == OP]
    assert [impl.kernel_id for impl in matching] == [KERNEL_ID]
    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.graph_capability == GraphCapability.NOT_CAPTURABLE
    assert graph_requirements(KERNEL_ID) == (GraphCapability.NOT_CAPTURABLE, ())


# Do not take aot_runtime: it sets FLASHINFER_NPU_JIT_DISABLE=1, disabling
# call-time JIT backends such as catlass_dsl.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_quant_lightning_indexer_public_namespace():
    from flashinfer.deepseek_v4_1 import (
        quant_lightning_indexer,
        quant_lightning_indexer_metadata,
    )

    import flashinfer

    # The flat namespace may also expose the unrelated attention operator of
    # the same short name; the model facade must remain the QLI entry point.
    if hasattr(flashinfer, "quant_lightning_indexer"):
        assert flashinfer.quant_lightning_indexer is not quant_lightning_indexer
    assert not hasattr(flashinfer, "quant_lightning_indexer_metadata")
    assert "quant_lightning_indexer_metadata" not in flashinfer.__all__
    assert "deepseek_v4_1" in flashinfer.__all__
    assert "deepseek" not in flashinfer.__all__ or not hasattr(flashinfer.deepseek, "quant_lightning_indexer")
    assert "quant_lightning_indexer" in flashinfer.deepseek_v4_1.__all__
    assert "quant_lightning_indexer_metadata" in flashinfer.deepseek_v4_1.__all__
    assert quant_lightning_indexer is flashinfer.deepseek_v4_1.quant_lightning_indexer
    assert quant_lightning_indexer_metadata is flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata


def _direct_npu_inputs(torch, device="npu"):
    rows, kvlen, page_kv = 3, 65536, 64
    pages = kvlen // page_kv
    q_data = torch.zeros((rows, 1, 32, 64), dtype=torch.int8, device=device)
    q_sf = torch.full((rows, 1, 32, 4), 127, dtype=torch.uint8, device=device).view(torch.int16)
    weights = torch.ones((rows, 32), dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros((pages, page_kv, 1, 68), dtype=torch.uint8, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).expand(rows, pages).contiguous()
    indices = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
    context_lens = torch.tensor([8, 20000, 0], dtype=torch.int32, device=device)
    return (q_data, q_sf), kv_cache, weights, context_lens, block_table, indices


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_public_entry_routing_and_return_value_false(npu_runtime):
    import flashinfer
    from flashinfer.runtime import DispatchError

    torch, _torch_npu = npu_runtime
    torch.npu.set_device(0)
    (q_data, q_sf), kv_cache, weights, context_lens, block_table, indices = _direct_npu_inputs(torch)
    q = (q_data, q_sf)

    meta_default = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
        context_lens, block_table, indices, 64, torch.int8, 65536
    )
    meta_explicit = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
        context_lens,
        block_table,
        indices,
        64,
        torch.int8,
        65536,
        backend=BACKEND,
        kernel_id=KERNEL_ID,
    )
    for meta in (meta_default, meta_explicit):
        indices_out, values, candidates, compact = flashinfer.deepseek_v4_1.quant_lightning_indexer(
            q,
            kv_cache,
            weights,
            meta,
            topk=512,
            return_value=False,
            backend=BACKEND,
            kernel_id=KERNEL_ID,
        )
        assert values is None
        assert indices_out.dtype == torch.int32 and indices_out.shape == (3, 512)
        assert candidates.dtype == torch.int32 and candidates.shape == (3, 2048)
        assert compact.dtype == torch.int32 and compact.shape == (3,)

    # return_value=True keeps the same indices/candidates/compact_lens and returns values.
    true_idx, true_val, true_cand, true_compact = flashinfer.deepseek_v4_1.quant_lightning_indexer(
        q,
        kv_cache,
        weights,
        meta_explicit,
        topk=512,
        return_value=True,
        backend=BACKEND,
        kernel_id=KERNEL_ID,
    )
    false_idx, _, false_cand, false_compact = flashinfer.deepseek_v4_1.quant_lightning_indexer(
        q,
        kv_cache,
        weights,
        meta_explicit,
        topk=512,
        return_value=False,
        backend=BACKEND,
        kernel_id=KERNEL_ID,
    )
    assert true_val is not None and true_val.shape == (3, 512)
    torch.testing.assert_close(false_idx.cpu(), true_idx.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(false_cand.cpu(), true_cand.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(false_compact.cpu(), true_compact.cpu(), atol=0, rtol=0)

    # The default route works and rejects an unsupported backend.
    idx_default, values_default, _cand_default, _compact_default = flashinfer.deepseek_v4_1.quant_lightning_indexer(
        q, kv_cache, weights, meta_explicit, topk=512, return_value=False
    )
    assert values_default is None
    torch.testing.assert_close(idx_default.cpu(), true_idx.cpu(), atol=0, rtol=0)
    with pytest.raises(DispatchError):
        flashinfer.deepseek_v4_1.quant_lightning_indexer(q, kv_cache, weights, meta_explicit, backend="cann")


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_metadata_reuse_and_inplace_context_update(npu_runtime):
    """Same objects reuse metadata; in-place context_lens changes are observed."""
    import flashinfer

    torch, _torch_npu = npu_runtime
    torch.npu.set_device(0)
    (q_data, q_sf), kv_cache, weights, context_lens, block_table, indices = _direct_npu_inputs(torch)
    meta_a = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
        context_lens, block_table, indices, 64, torch.int8, 65536
    )
    meta_b = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
        context_lens, block_table, indices, 64, torch.int8, 65536
    )
    assert meta_a is meta_b
    # Change visible lengths in place: the rebuilt metadata reuses the object
    # and re-issues the device pack kernel, so compact_lens changes.
    first = flashinfer.deepseek_v4_1.quant_lightning_indexer((q_data, q_sf), kv_cache, weights, meta_a, topk=512)
    # compact_lens aliases the metadata buffer; read it before rebuilding.
    first_compact = int(first[3][0])
    context_lens[0] = 100
    context_lens[1] = 100
    meta_c = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
        context_lens, block_table, indices, 64, torch.int8, 65536
    )
    assert meta_c is meta_a
    second = flashinfer.deepseek_v4_1.quant_lightning_indexer((q_data, q_sf), kv_cache, weights, meta_c, topk=512)
    assert first_compact == 8 and int(second[3][0]) == 100
    # The reuse/stream-safety restriction is part of the public docstrings.
    assert "concurrent streams" in (flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata.__doc__ or "")


def test_public_signatures_keep_contract_defaults():
    entry = _public_entry()
    meta_sig = inspect.signature(entry.quant_lightning_indexer_metadata)
    assert list(meta_sig.parameters) == [
        "context_lens",
        "block_table",
        "indices",
        "page_kv",
        "qk_dtype",
        "kvlen",
        "backend",
        "kernel_id",
    ]
    assert meta_sig.parameters["backend"].kind is inspect.Parameter.KEYWORD_ONLY
    assert meta_sig.parameters["kernel_id"].kind is inspect.Parameter.KEYWORD_ONLY

    op_sig = inspect.signature(entry.quant_lightning_indexer)
    assert list(op_sig.parameters) == [
        "q",
        "kv_cache",
        "weights",
        "metadata",
        "topk",
        "return_value",
        "backend",
        "kernel_id",
    ]
    assert op_sig.parameters["topk"].default == layout.TOPK == 512
    assert op_sig.parameters["return_value"].default is False
    assert op_sig.parameters["backend"].kind is inspect.Parameter.KEYWORD_ONLY
    assert op_sig.parameters["kernel_id"].kind is inspect.Parameter.KEYWORD_ONLY

    dsl = _dsl_api()
    assert list(inspect.signature(dsl.quant_lightning_indexer_metadata).parameters) == [
        "context_lens",
        "block_table",
        "indices",
        "page_kv",
        "qk_dtype",
        "kvlen",
    ]
    dsl_op = inspect.signature(dsl.quant_lightning_indexer).parameters
    assert list(dsl_op) == ["q", "kv_cache", "weights", "metadata", "topk", "return_value"]
    assert [dsl_op[name].default for name in ("topk", "return_value")] == [layout.TOPK, False]


def test_layout_constants_match_contract():
    assert layout.TOPK_RANGE == (512, 2048)
    assert layout.CANDIDATE_BLOCK_SIZE == 8
    assert layout.CANDIDATE_CAPACITY == 2048
    assert layout.ROWS_PER_REQUEST == 12
    assert layout.ALIGNED_RUN_ROWS == 6
    assert layout.QUERY_GROUPS == 32
    assert layout.LOGICAL_HEAD_DIM == 128
    assert layout.PACKED_HEAD_DIM == 64
    assert layout.PAGE_KV_VALUES == (64, 128)
    assert layout.KVLEN_ALIGNMENT == 16384


def test_case_suites_keep_default_100_and_optional_full_300(monkeypatch):
    assert len(cases.PRODUCTION_CASE_PARAMETERS) == 64
    assert len(cases.NEW_CASE_PARAMETERS) == 36
    assert len(cases.CASE_PARAMETERS) == 300
    assert len(cases.DEFAULT_CASE_PARAMETERS) == 100
    monkeypatch.delenv("FLASHINFER_QLI_FULL_CASES", raising=False)
    assert len(cases.parameters_for("catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950")) == 100
    monkeypatch.setenv("FLASHINFER_QLI_FULL_CASES", "1")
    full = cases.parameters_for("catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950")
    assert len(full) == 300
    assert cases.CASE_PARAMETERS == full
    # Every default case has the minimal schema fields and a unique id.
    ids = [case["case_id"] for case in cases.DEFAULT_CASE_PARAMETERS]
    assert len(ids) == len(set(ids))
    required = {
        "suite",
        "case_id",
        "category",
        "rows",
        "kvlen",
        "topk",
        "return_value",
        "page_kv",
        "seed",
    }
    for case in cases.DEFAULT_CASE_PARAMETERS:
        assert required <= set(case)
        assert case["rows"] >= 1
        assert case["kvlen"] % 16384 == 0
        assert case["page_kv"] in (64, 128)
        assert case["topk"] in (512, 2048)
    # Required coverage categories are all present in the 36 new cases.
    categories = {case["category"] for case in cases.NEW_CASE_PARAMETERS}
    assert {
        "arithmetic_mxfp4",
        "return_value_false",
        "visibility_boundary",
        "arbitrary_T_chunks",
        "padding_metadata",
        "network_mixed",
    } <= categories
    assert any(case.get("fixture") == "mxfp4" for case in cases.NEW_CASE_PARAMETERS)
    assert any(case["return_value"] is False for case in cases.NEW_CASE_PARAMETERS)
    assert any(case["repeat_meta"] for case in cases.NEW_CASE_PARAMETERS)


def test_public_metadata_rejects_invalid_arguments_before_launch():
    entry = _public_entry()
    import torch

    ctx = torch.zeros(2, dtype=torch.int32)
    table = torch.zeros((2, 128), dtype=torch.int32)
    ids = torch.zeros(2, dtype=torch.int32)
    # page_kv type/value, qk_dtype and kvlen are checked before device checks.
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, True, torch.int8, 16384)
    with pytest.raises(ValueError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 96, torch.int8, 16384)
    with pytest.raises(NotImplementedError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, torch.float8_e4m3fn, 16384)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, "int8", 16384)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, None, 16384)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, torch.int8, True)
    with pytest.raises(ValueError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, torch.int8, 0)
    with pytest.raises(NotImplementedError):
        entry.quant_lightning_indexer_metadata(ctx, table, ids, 128, torch.int8, 16384 + 128)


def test_public_operator_rejects_invalid_arguments_before_metadata_access():
    entry = _public_entry()
    import torch

    q = (torch.zeros(2, 1, 32, 64, dtype=torch.int8), torch.zeros(2, 1, 32, 2, dtype=torch.int16))
    kv = torch.zeros((2, 64, 1, 68), dtype=torch.uint8)
    weights = torch.zeros((2, 32), dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer(q, kv, weights, None, topk=True)
    with pytest.raises(NotImplementedError):
        entry.quant_lightning_indexer(q, kv, weights, None, topk=1024)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer(q, kv, weights, None, return_value=1)
    with pytest.raises(TypeError):
        entry.quant_lightning_indexer(q, kv, weights, None)


def test_metadata_entry_documents_reuse_and_stream_limits():
    doc = _public_entry().quant_lightning_indexer_metadata.__doc__ or ""
    assert "reuses internal buffers" in doc
    assert "concurrent streams" in doc
    assert "backend" in doc and "kernel_id" in doc


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_public_entry_rejects_invalid_shapes_and_contiguity_on_npu(npu_runtime):
    from flashinfer.deepseek_v4_1 import quant_lightning_indexer, quant_lightning_indexer_metadata

    torch, _torch_npu = npu_runtime
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rows, kvlen, page_kv = 2, 16384, 128
    max_pages = kvlen // page_kv
    ctx = torch.zeros(rows, dtype=torch.int32, device=device)
    table = torch.zeros((rows, max_pages), dtype=torch.int32, device=device)
    ids = torch.zeros(rows, dtype=torch.int32, device=device)

    wide = torch.zeros((rows, max_pages * 2), dtype=torch.int32, device=device)
    table_noncontig = wide[:, :max_pages]
    with pytest.raises(ValueError, match="block_table must be contiguous"):
        quant_lightning_indexer_metadata(ctx, table_noncontig, ids, page_kv, torch.int8, kvlen)
    with pytest.raises(ValueError, match="block_table columns"):
        quant_lightning_indexer_metadata(ctx, table, ids, 64, torch.int8, kvlen)

    meta = quant_lightning_indexer_metadata(ctx, table, ids, page_kv, torch.int8, kvlen)
    kv = torch.zeros((max_pages, page_kv, 1, 68), dtype=torch.uint8, device=device)
    weights = torch.zeros((rows, 32), dtype=torch.bfloat16, device=device)
    q_ok = (
        torch.zeros((rows, 1, 32, 64), dtype=torch.int8, device=device),
        torch.zeros((rows, 1, 32, 2), dtype=torch.int16, device=device),
    )
    with pytest.raises(ValueError, match="q_data must be torch.int8"):
        quant_lightning_indexer((q_ok[0].to(torch.int16), q_ok[1]), kv, weights, meta)
    with pytest.raises(ValueError, match="q_data must be int8 \\[T,1,32,64\\]"):
        quant_lightning_indexer((q_ok[0][:1], q_ok[1][:1]), kv, weights, meta)
    with pytest.raises(ValueError, match="kv_cache strides"):
        padded = torch.zeros((max_pages * (page_kv * 68 + 2),), dtype=torch.uint8, device=device)
        bad_kv = torch.as_strided(padded, (max_pages, page_kv, 1, 68), (page_kv * 68 + 2, 68, 68, 1))
        quant_lightning_indexer(q_ok, bad_kv, weights, meta)


# Run-domain tests for non-monotone context_lens up to the run's last row.
# The contract requires every row in a contiguous equal-id request run to stay
# at or below the run's last-row context length; earlier rows may be non-monotone.
# These cases exercise the aligned single-block, aligned multi-block, ragged,
# and cross-chunk packing paths through the public entry.
@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", _RUN_DOMAIN_CASES)
def test_nonmonotone_contexts_up_to_run_last_row(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)
