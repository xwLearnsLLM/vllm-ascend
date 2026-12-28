"""Kimi import/dispatch contracts and independent packed-record oracle tests."""

from dataclasses import replace
import pytest
import torch
import flashinfer
from flashinfer.operators.models.kimi_v3_1.kv_quant_sparse_flash_attention._golden import golden

from flashinfer.operators.models.kimi_v3_1.kv_quant_sparse_flash_attention.operator import OP, _validate
from flashinfer.runtime import InputSignature
from tests.operators.conftest import check_public_case, public_cases

KERNEL_ID = "catlass_dsl/kimi_v3_1/kv_quant_sparse_flash_attention/Ascend950"


def smoke_signature():
    return InputSignature(
        OP,
        dtypes=("bfloat16", "float8_e4m3fn") + ("int32",) * 4,
        shapes=((32, 6, 576), (32, 128, 1, 656), (32, 1, 2048), (1, 32), (1,), (1,)),
        physical_layouts=("ND",) * 6,
        specializations=(("tensor_contract", "supported"),),
    )


@pytest.mark.parametrize("configuration", public_cases(OP, backend="catlass_dsl"))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


def arguments():
    return (
        torch.empty((32, 6, 576), dtype=torch.bfloat16),
        torch.empty((8, 128, 1, 656), dtype=torch.float8_e4m3fn),
        torch.empty((32, 1, 2048), dtype=torch.int32),
        torch.empty((64, 8), dtype=torch.int32),
        torch.empty(64, dtype=torch.int32),
        torch.empty(64, dtype=torch.int32),
    )


def test_t_is_total_queries_and_b_can_exceed_t():
    _validate(*arguments(), 576**-0.5, 3)
    args = list(arguments())
    args[5] = torch.empty(33, dtype=torch.int32)
    with pytest.raises(ValueError, match="actual_seq_lengths_query"):
        _validate(*args, 576**-0.5, 3)


@pytest.mark.parametrize("heads", [6, 12, 96])
def test_public_query_range_and_dispatch(heads, monkeypatch):
    from flashinfer.kimi_v3_1 import kv_quant_sparse_flash_attention
    from flashinfer.runtime import HardwareSignature, dispatch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    hardware = HardwareSignature("Ascend950", 32)

    for t in (*range(386), 512, 1024, 4096):
        shapes = ((t, heads, 576), (8, 128, 1, 656), (t, 1, 2048), (1, 8), (1,), (1,))
        signature = replace(smoke_signature(), shapes=shapes)
        args = tuple(
            torch.empty(shape, dtype=getattr(torch, dtype), device="meta")
            for shape, dtype in zip(shapes, signature.dtypes)
        )
        if t == 0:
            with pytest.raises(ValueError, match="T must be positive"):
                kv_quant_sparse_flash_attention(
                    args[0],
                    args[1],
                    args[1],
                    args[2],
                    576**-0.5,
                    block_table=args[3],
                    actual_seq_lengths_query=args[5],
                    actual_seq_lengths_kv=args[4],
                )
        else:
            _validate(*args, 576**-0.5, 0)
            _validate(*args, 576**-0.5, 3)
            assert dispatch(signature, hardware, backend="catlass_dsl").kernel_id == KERNEL_ID


def test_validate_accepts_t36_h96():
    q = torch.empty((36, 96, 576), dtype=torch.bfloat16)
    kv = torch.empty((16, 128, 1, 656), dtype=torch.float8_e4m3fn)
    indices = torch.empty((36, 1, 2048), dtype=torch.int32)
    table = torch.empty((9, 8), dtype=torch.int32)
    lengths = torch.empty(9, dtype=torch.int32)
    ends = torch.empty(9, dtype=torch.int32)
    _validate(q, kv, indices, table, lengths, ends, 576**-0.5, 3)


@pytest.mark.parametrize("heads", [6, 12, 96])
def test_golden_empty_and_repeated_equal_values(heads):
    records = torch.zeros((3, 656), dtype=torch.uint8)
    records[:, :512] = torch.ones((3, 512), dtype=torch.float8_e4m3fn).view(torch.uint8)
    records[:, 640:] = torch.ones((3, 4), dtype=torch.float32).view(torch.uint8)
    q = torch.zeros((3, heads, 576), dtype=torch.bfloat16)
    y, lse = golden(q, [records[:0], records[:1], records])
    assert torch.equal(y[0], torch.zeros_like(y[0]))
    assert torch.equal(y[1:], torch.ones_like(y[1:]))
    assert torch.isposinf(lse[:, 0]).all()
    assert torch.equal(lse[:, 1], torch.zeros_like(lse[:, 1]))
    torch.testing.assert_close(lse[:, 2], torch.full_like(lse[:, 2], 3).log())


def test_explicit_950_dispatch_is_eager_only(monkeypatch):
    from flashinfer.runtime import HardwareSignature, dispatch, get_global_registry, GraphCapability, DispatchError

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    signature = smoke_signature()
    choice = dispatch(signature, HardwareSignature("Ascend950", 32), backend="catlass_dsl")
    assert choice.kernel_id == KERNEL_ID
    assert get_global_registry().get(choice.kernel_id).graph_capability == GraphCapability.NOT_CAPTURABLE
    with pytest.raises(DispatchError):
        dispatch(signature, HardwareSignature("Ascend910B", 32), backend="catlass_dsl")
    with pytest.raises(DispatchError):
        dispatch(
            replace(signature, dtypes=("float32",) + signature.dtypes[1:]),
            HardwareSignature("Ascend950", 32),
            backend="catlass_dsl",
        )
    # 4D contiguous KV on Ascend NPU uses ACL_FORMAT_NCHW (0), reported as "" by runtime signature.
    kv_4d_sig = replace(signature, physical_layouts=("ND", "", "ND", "ND", "ND", "ND"))
    assert dispatch(kv_4d_sig, HardwareSignature("Ascend950", 32), backend="catlass_dsl").kernel_id == KERNEL_ID


def test_kimi_namespace_and_contract():
    from flashinfer.kimi_v3_1 import kv_quant_sparse_flash_attention as qsfa

    assert qsfa is flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention
    assert not hasattr(flashinfer, "kv_quant_sparse_flash_attention")
    q, kv, ids, table, lengths, ends = arguments()
    options = dict(block_table=table, actual_seq_lengths_query=ends, actual_seq_lengths_kv=lengths)
    with pytest.raises(ValueError, match="same tensor"):
        qsfa(q, kv, kv.view_as(kv), ids, 1.0, **options)
    for invalid in (dict(layout_query="BSND"), dict(layout_kv="TND"), dict(sparse_mode=1), dict(sparse_mode=False)):
        with pytest.raises(ValueError):
            qsfa(q, kv, kv, ids, 1.0, **options, **invalid)
    with pytest.raises(ValueError, match="sparse_indices"):
        qsfa(q, kv, kv, ids[:, 0], 1.0, **options)


@pytest.mark.parametrize("heads", [6, 96])
@pytest.mark.parametrize("mode", [0, 3])
def test_padded_rows_and_unequal_lengths(npu_runtime, heads, mode):
    # Empty sequences and a short row crossing a 128-token tile boundary.
    q = torch.zeros((5, heads, 576), dtype=torch.bfloat16)
    kv = torch.zeros((24, 128, 1, 656), dtype=torch.uint8)
    kv[..., :512] = torch.ones((24, 128, 1, 512)).to(torch.float8_e4m3fn).view(torch.uint8)
    kv[..., 640:] = torch.ones((24, 128, 1, 4)).view(torch.uint8)
    kv[:8, :, :, :512] = 0
    counts = [0, 1, 127, 128, 129]
    ids = torch.full((5, 1, 2048), -1, dtype=torch.int32)
    for i, count in enumerate(counts):
        ids[i, 0, :count] = torch.arange(count, dtype=torch.int32)
    cache = kv.view(torch.float8_e4m3fn).npu()
    out, lse = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
        q.npu(),
        cache,
        cache,
        ids.npu(),
        576**-0.5,
        block_table=torch.arange(24, dtype=torch.int32).view(3, 8).npu(),
        actual_seq_lengths_query=torch.tensor([2, 2, 5], dtype=torch.int32).npu(),
        actual_seq_lengths_kv=torch.tensor([1024, 0, 1024], dtype=torch.int32).npu(),
        sparse_mode=mode,
    )
    expected = torch.zeros_like(q[:, :, :512])
    expected[2:] = 1
    expected_lse = torch.tensor(counts, dtype=torch.float32).log()
    expected_lse[0] = torch.inf
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(lse.cpu(), expected_lse.view(1, 5, 1).expand(1, 5, heads))


@pytest.mark.parametrize("t", [16, 48, 34])
def test_split_k_empty_and_partial_tail(npu_runtime, t):
    # T=16 and T=48 have the same split count but only T=48 has a full group.
    # The last two 96-head tokens share a split-K tail: one empty row and
    # one with nonempty and empty splits. All valid scores are exactly 32.
    heads = 96
    query = torch.zeros((t, heads, 576), dtype=torch.bfloat16)
    query[..., 512] = 32
    raw = torch.zeros((8, 128, 1, 656), dtype=torch.uint8)
    raw[..., :512] = torch.ones(1).to(torch.float8_e4m3fn).view(torch.uint8)
    raw[..., 512:514] = torch.ones(1, dtype=torch.bfloat16).view(torch.uint8)
    raw[..., 640:] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache = raw.view(torch.float8_e4m3fn).npu()
    ids = torch.full((t, 1, 2048), -1, dtype=torch.int32)
    ids[:-2, 0, 0] = 0
    ids[-1, 0, :513] = torch.arange(513)
    out, lse = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
        query.npu(),
        cache,
        cache,
        ids.npu(),
        1.0,
        block_table=torch.arange(8, dtype=torch.int32).view(1, 8).npu(),
        actual_seq_lengths_query=torch.tensor([t], dtype=torch.int32).npu(),
        actual_seq_lengths_kv=torch.tensor([1024], dtype=torch.int32).npu(),
        sparse_mode=0,
    )
    expected = torch.ones((t, heads, 512), dtype=query.dtype)
    expected[-2] = 0
    expected_lse = torch.full((1, t, heads), 32.0)
    expected_lse[:, -2] = torch.inf
    expected_lse[:, -1] += torch.tensor(513.0).log()
    torch.testing.assert_close(out.cpu(), expected)
    torch.testing.assert_close(lse.cpu(), expected_lse)


@pytest.mark.parametrize("query_type", [torch.bfloat16, torch.float16])
def test_query_cache_dispatch(query_type, monkeypatch):
    from flashinfer.runtime import HardwareSignature, dispatch

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    sig = replace(smoke_signature(), dtypes=(str(query_type)[6:], "float8_e4m3fn") + ("int32",) * 4)
    assert dispatch(sig, HardwareSignature("Ascend950", 32), backend="catlass_dsl").kernel_id == KERNEL_ID


def _typed_case(query_type):
    generator = torch.Generator().manual_seed(117)
    query = torch.randn(10, 6, 576, generator=generator).to(query_type)
    codes = torch.randint(-127, 128, (16, 128, 1, 512), generator=generator)
    codes = (codes.float() / 32).to(torch.float8_e4m3fn)
    rope = torch.randn(16, 128, 1, 64, generator=generator).to(query_type)
    scales = torch.rand(16, 128, 1, 4, generator=generator)
    kv = torch.cat([x.view(torch.uint8) for x in (codes, rope, scales)], dim=-1).view(torch.float8_e4m3fn)
    table = torch.arange(16, dtype=torch.int32).view(2, 8).flip(1)
    ends = torch.tensor([2, 10], dtype=torch.int32)
    lengths = torch.tensor([256, 512], dtype=torch.int32)
    ids = torch.full((10, 1, 2048), -1, dtype=torch.int32)
    ids[1:, 0, :4] = torch.tensor([130, 0, 127, 128])
    return query, kv, ids, table, lengths, ends


def _expected(args, causal):
    q, cache, ids, table, lengths, ends = args
    rows = []
    for i, row in enumerate(ids[:, 0]):
        b = int(i >= ends[0])
        limit = lengths[b] - (ends[b] - i - 1 if causal else 0)
        valid = row[(row >= 0) & (row < limit)]
        data = cache.view(torch.uint8)[table[b, valid // 128], valid % 128, 0]
        rows.append(data.view(cache.dtype))
    return golden(q, rows)


@pytest.mark.parametrize("query_type", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cache_type", [torch.uint8, torch.int8])
def test_integer_cache_rejected(query_type, cache_type, monkeypatch):
    from flashinfer.runtime import DispatchError, HardwareSignature, dispatch
    from flashinfer.catlass_dsl.models.kimi_v3_1.kv_quant_sparse_flash_attention.api import run

    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    q, kv, ids, table, lengths, ends = _typed_case(query_type)
    kv = kv.view(cache_type)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
            q, kv, kv, ids, 576**-0.5, block_table=table, actual_seq_lengths_query=ends, actual_seq_lengths_kv=lengths
        )
    sig = replace(smoke_signature(), dtypes=(str(query_type)[6:], str(cache_type)[6:]) + ("int32",) * 4)
    with pytest.raises(DispatchError):
        dispatch(sig, HardwareSignature("Ascend950", 32), backend="catlass_dsl")
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        run(q, kv, ids, table, lengths, ends, 576**-0.5, True)


@pytest.mark.parametrize("causal", [False, True])
def test_extended_device_math(causal):
    from flashinfer.catlass_dsl.models.kimi_v3_1.kv_quant_sparse_flash_attention.api import _paged_attention

    args = _typed_case(torch.float16)
    args[2][2:, 0, 4] = 511
    result = _paged_attention(*args, 576**-0.5, causal)
    for actual, expected in zip(result, _expected(args, causal), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


def test_output_options(monkeypatch):
    from flashinfer.runtime import runner

    q, cache, ids, table, lengths, ends = _typed_case(torch.float16)
    options = dict(block_table=table, actual_seq_lengths_query=ends, actual_seq_lengths_kv=lengths)
    args = q, cache, cache, ids, 576**-0.5
    op = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention
    source = _expected((q, cache, ids, table, lengths, ends), True)
    out = tuple(torch.empty_like(x) for x in source)
    calls = []

    def launch(*args, **kwargs):
        calls.append((kwargs["backend"], kwargs["kernel_id"]))
        return source

    monkeypatch.setattr(runner, "run_operator", launch)
    assert op(*args, **options, out=out, backend="catlass_dsl", kernel_id=KERNEL_ID) is out
    assert calls == [("catlass_dsl", KERNEL_ID)]
    torch.testing.assert_close(out, source)
    assert op(*args, **options) is source
    assert calls[-1] == (None, None)
    for bad in (
        out[0],
        out[:1],
        (out[0].float(), out[1]),
        (out[0], out[1].half()),
        (out[0], out[1][0]),
        (*out, out[1]),
    ):
        with pytest.raises(ValueError, match="out"):
            op(*args, **options, out=bad)
    with pytest.raises(ValueError, match="backend"):
        op(*args, **options, backend="unknown")
    with pytest.raises(TypeError, match="synchronize"):
        op(*args, **options, synchronize=True)


@pytest.mark.parametrize("query_type", [torch.bfloat16, torch.float16])
def test_typed_public_npu(npu_runtime, query_type):
    args = _typed_case(query_type)
    expected = _expected(args, True)
    q, cache, ids, table, lengths, ends = (x.npu() for x in args)
    out = tuple(torch.empty_like(x, device=q.device) for x in expected)
    result = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
        q,
        cache,
        cache,
        ids,
        576**-0.5,
        block_table=table,
        actual_seq_lengths_query=ends,
        actual_seq_lengths_kv=lengths,
        out=out,
        backend="catlass_dsl",
        kernel_id=KERNEL_ID,
    )
    assert result is out
    for x, y in zip(result, expected, strict=True):
        torch.testing.assert_close(x.cpu(), y, rtol=0.01, atol=0.01)


def test_fp8_byte_decode_and_empty_rows():
    from flashinfer.catlass_dsl.models.kimi_v3_1.kv_quant_sparse_flash_attention.api import _paged_attention

    q = torch.zeros(2, 6, 576, dtype=torch.float16)
    cache = torch.full((8, 128, 1, 656), 255, dtype=torch.uint8)
    codes = torch.arange(256, dtype=torch.int32).byte().repeat(2)
    # Both NaN encodings must be excluded from valid rows.
    codes[codes.bitwise_and(127) == 127] = 0
    cache[0, 1, 0, :512] = codes
    cache[0, 1, 0, 512:640] = 0
    cache[0, 1, 0, 640:] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    ids = torch.full((2, 1, 2048), -1, dtype=torch.int32)
    ids[1, 0, 0] = 1
    table = torch.arange(8, dtype=torch.int32).view(1, 8)
    lengths = torch.tensor([2], dtype=torch.int32)
    y, lse = _paged_attention(q, cache.view(torch.float8_e4m3fn), ids, table, lengths, lengths, 1.0, False)
    assert not y[0].count_nonzero()
    assert torch.equal(y[1], codes.view(torch.float8_e4m3fn).half().expand(6, -1))
    assert torch.isposinf(lse[0, 0]).all()
    assert torch.equal(lse[0, 1], torch.zeros(6))
