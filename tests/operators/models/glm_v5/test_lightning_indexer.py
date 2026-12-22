"""Numerical acceptance and contract tests for glm_v5.lightning_indexer."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "glm_v5.lightning_indexer"
BACKEND = "catlass_dsl"


def _default_infer_args(query, key, weights, *, packed=False, **overrides):
    layout = "TND" if packed else "BSND"
    args = dict(
        query=query,
        key=key,
        weights=weights,
        actual_seq_lengths_query=None,
        actual_seq_lengths_key=None,
        layout=layout,
        topk_length=2048,
        sparse_mode=1,
        return_value=False,
    )
    args.update(overrides)
    return args


# Do not take aot_runtime: it sets FLASHINFER_NPU_JIT_DISABLE=1, disabling
# call-time JIT backends such as catlass_dsl.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_lightning_indexer_public_namespace():
    import flashinfer
    from flashinfer.glm_v5 import lightning_indexer

    assert not hasattr(flashinfer, "lightning_indexer")
    assert "lightning_indexer" not in flashinfer.__all__
    assert not hasattr(flashinfer.attention, "lightning_indexer")
    assert "glm_v5" in flashinfer.__all__
    assert "lightning_indexer" in flashinfer.glm_v5.__all__
    assert lightning_indexer is flashinfer.glm_v5.lightning_indexer


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype,packed", [("float16", False), ("bfloat16", True)])
def test_lightning_indexer_topk(npu_runtime, dtype, packed, monkeypatch):
    import torch
    import torch_npu
    import flashinfer

    generator = torch.Generator().manual_seed(42)
    torch_dtype = getattr(torch, dtype)
    q, k, w = (
        torch.randn(shape, dtype=torch_dtype, generator=generator)
        for shape in ((8192, 32, 128), (32768, 1, 128), (8192, 32))
    )
    layout = "TND" if packed else "BSND"
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        inputs = tuple(torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2) for x in (q, k, w))
        result, values = flashinfer.glm_v5.lightning_indexer(*inputs, layout=layout, backend="catlass_dsl")
        assert values.shape == (0,) and values.dtype == torch_dtype
        supplied = torch_npu.npu_format_cast(torch.full_like(result, -2), 2)
        supplied_values = torch_npu.npu_format_cast(torch.empty((0,), dtype=torch_dtype, device=result.device), 2)

        def unexpected_host_wait(*args, **kwargs):
            pytest.fail("LightningIndexer attempted a host readback or device synchronization")

        # Use the warmed path to exclude one-time JIT initialization.
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
            m.setattr(torch.npu, "synchronize", unexpected_host_wait)
            ret_indices, ret_values = flashinfer.glm_v5.lightning_indexer(
                *inputs,
                layout=layout,
                out=(supplied, supplied_values),
                backend="catlass_dsl",
            )
        assert ret_indices is supplied and ret_values is supplied_values
        snapshot = (result.clone(), supplied.clone())
    torch.npu.current_stream().wait_stream(stream)
    actual, out = (t.cpu() for t in snapshot)
    torch.testing.assert_close(out, actual, atol=0, rtol=0)
    assert actual.dtype == torch.int32
    assert actual.shape == (*inputs[0].shape[:-2], 1, 2048)
    for row in (0, 4095, 8191):
        visible = len(k) - len(q) + row + 1
        scores = ((q[row].float() @ k[:visible, 0].float().T).relu() * w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(actual.reshape(-1, 2048)[row].sort().values, expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_lightning_indexer_bsnd_multi_batch(npu_runtime, dtype):
    """BSND with B > 1 reuses validated B=1 fast paths with batch isolation and bounded workspace."""
    import torch
    import torch_npu
    import flashinfer

    batch, s1, s2 = 2, 16384, 16384
    torch_dtype = getattr(torch, dtype)
    generator = torch.Generator().manual_seed(709)
    q, k, w = (
        torch.randn(shape, dtype=torch_dtype, generator=generator)
        for shape in ((batch, s1, 32, 128), (batch, s2, 1, 128), (batch, s1, 32))
    )
    inputs = tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, w))
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    indices, values = flashinfer.glm_v5.lightning_indexer(*inputs, backend="catlass_dsl")
    torch.npu.synchronize()
    # Includes the 256 MiB index output for B=2; per-batch reuse avoids 2 GiB dense scores.
    assert torch.npu.max_memory_allocated() - baseline < 380_000_000
    assert indices.shape == (batch, s1, 1, 2048) and indices.dtype == torch.int32
    assert values.shape == (0,) and values.dtype == torch_dtype
    actual = indices.cpu().squeeze(2)
    for b in range(batch):
        for row in (0, 2048, 2051, 8191, s1 - 1):
            visible = row + 1
            scores = ((q[b, row].float() @ k[b, :visible, 0].float().T).relu() * w[b, row, :, None].float()).sum(0)
            expected = torch.full((2048,), -1, dtype=torch.int32)
            selected = scores.argsort(descending=True, stable=True)[:2048].int()
            expected[: len(selected)] = selected
            torch.testing.assert_close(actual[b, row].sort().values, expected.sort().values, atol=0, rtol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_lightning_indexer_return_value_bsnd_and_tnd(npu_runtime, dtype, monkeypatch):
    """Verify return_value=True across BSND (B=2, with -1/-inf prefix rows), TND multi-segment, and out=."""
    import torch
    import torch_npu
    import flashinfer

    torch_dtype = getattr(torch, dtype)
    atol = 0.0625 if dtype == "float16" else 0.5
    rtol = 1e-2 if dtype == "float16" else 2e-2

    batch, s1, s2 = 2, 16384, 16384
    gen = torch.Generator().manual_seed(911)
    q, k, w = (
        torch.randn(shape, dtype=torch_dtype, generator=gen)
        for shape in ((batch, s1, 32, 128), (batch, s2, 1, 128), (batch, s1, 32))
    )
    inputs = tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, w))
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    indices, values = flashinfer.glm_v5.lightning_indexer(*inputs, return_value=True, backend="catlass_dsl")
    torch.npu.synchronize()
    assert torch.npu.max_memory_allocated() - baseline < 520_000_000
    assert indices.shape == (batch, s1, 1, 2048) and indices.dtype == torch.int32
    assert values.shape == (batch, s1, 1, 2048) and values.dtype == torch_dtype

    out_idx = torch_npu.npu_format_cast(torch.empty_like(indices), 2)
    out_val = torch_npu.npu_format_cast(torch.empty_like(values), 2)

    def unexpected_host_wait(*args, **kwargs):
        pytest.fail("LightningIndexer return_value=True attempted host readback or sync")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
        m.setattr(torch.npu, "synchronize", unexpected_host_wait)
        ri, rv = flashinfer.glm_v5.lightning_indexer(
            *inputs, return_value=True, out=(out_idx, out_val), backend="catlass_dsl"
        )
    assert ri is out_idx and rv is out_val
    torch.npu.synchronize()
    torch.testing.assert_close(out_idx.cpu(), indices.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(out_val.cpu(), values.cpu(), atol=0, rtol=0, equal_nan=True)

    idx_cpu = indices.cpu().squeeze(2)
    val_cpu = values.cpu().squeeze(2).float()
    assert torch.equal(idx_cpu < 0, torch.isneginf(val_cpu))
    assert not torch.isnan(val_cpu).any()
    for b in range(batch):
        for row in (0, 1, 1024, 2047, 2048, 8191, s1 - 1):
            row_idx = idx_cpu[b, row]
            valid = row_idx >= 0
            if valid.any():
                k_sel = k[b, row_idx[valid], 0, :].float()
                ref = ((q[b, row].float() @ k_sel.T).relu() * w[b, row, :, None].float()).sum(0).to(torch_dtype).float()
                torch.testing.assert_close(val_cpu[b, row, valid], ref, atol=atol, rtol=rtol)

    # TND multi-segment with NPU int32 sequence length tensors
    q_ends, k_ends = [8192, 16385], [16384, 49153]
    gen2 = torch.Generator().manual_seed(912)
    qt, kt, wt = (
        torch.randn(shape, dtype=torch_dtype, generator=gen2)
        for shape in ((q_ends[-1], 32, 128), (k_ends[-1], 1, 128), (q_ends[-1], 32))
    )
    t_inputs = tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (qt, kt, wt))
    q_ends_t = torch.tensor(q_ends, dtype=torch.int32, device="npu")
    k_ends_t = torch.tensor(k_ends, dtype=torch.int32, device="npu")
    ti, tv = flashinfer.glm_v5.lightning_indexer(
        *t_inputs,
        actual_seq_lengths_query=q_ends_t,
        actual_seq_lengths_key=k_ends_t,
        layout="TND",
        return_value=True,
        backend="catlass_dsl",
    )
    assert ti.shape == (q_ends[-1], 1, 2048) and tv.shape == (q_ends[-1], 1, 2048)
    ti_cpu, tv_cpu = ti.cpu().squeeze(1), tv.cpu().squeeze(1).float()
    assert torch.equal(ti_cpu < 0, torch.isneginf(tv_cpu))
    for q_start, q_end, k_start in ((0, 8192, 0), (8192, 16385, 16384)):
        for row in (q_start, q_start + 4095, q_end - 1):
            row_idx = ti_cpu[row]
            valid = row_idx >= 0
            k_sel = kt[k_start + row_idx[valid], 0, :].float()
            ref = ((qt[row].float() @ k_sel.T).relu() * wt[row, :, None].float()).sum(0).to(torch_dtype).float()
            torch.testing.assert_close(tv_cpu[row, valid], ref, atol=atol, rtol=rtol)


def _smoke_descriptor_and_signature():
    from flashinfer.catlass_dsl.models.glm_v5.lightning_indexer.implementation import IMPLEMENTATION
    from flashinfer.runtime import InferenceSpec, InputSignature

    descriptor = IMPLEMENTATION.bind()
    signature = InputSignature(
        "glm_v5.lightning_indexer",
        dtypes=("float16",) * 3 + ("int32", "float16"),
        inference=InferenceSpec(compute_dtype="float16", accumulator_dtype="float32", causal=True),
        shapes=((8192, 32, 128), (32768, 1, 128), (8192, 32), (8192, 1, 2048), (0,)),
        physical_layouts=("ND",) * 5,
        specializations=(("tensor_contract", "supported"),),
    )
    return descriptor, signature


@pytest.mark.parametrize("packed", [False, True])
def test_lightning_indexer_contract_and_dispatch(packed):
    from dataclasses import replace
    from types import SimpleNamespace
    from flashinfer.operators.models.glm_v5.lightning_indexer.operator import OPERATOR, infer
    from flashinfer.runtime import HardwareSignature, dispatch

    assert "topk_length" in OPERATOR.schema
    assert "sparse_count" not in OPERATOR.schema
    prefix = () if packed else (2,)

    def tensor(shape):
        return SimpleNamespace(dtype="float16", device="npu:0", shape=prefix + shape)

    # Arbitrary S1/S2 (including tiny 1x1 and large >64Kx>1M) and generalized N1/D/topk_length must be accepted.
    for s1, s2, n_head, head_dim, topk in (
        (1, 1, 1, 16, 1),
        (7, 13, 16, 64, 32),
        (1024, 4096, 32, 128, 2048),
        (100000, 1200000, 64, 256, 8192),
        (33, 512, 128, 48, 4096),
    ):
        args = _default_infer_args(
            tensor((s1, n_head, head_dim)),
            tensor((s2, 1, head_dim)),
            tensor((s1, n_head)),
            packed=packed,
            topk_length=topk,
        )
        result = infer(args, None)
        assert result.outputs[0].shape == prefix + (s1, 1, topk)
        assert result.outputs[0].dtype == "int32"
        assert result.outputs[1].shape == (0,)
        assert result.outputs[1].dtype == "float16"
        assert result.attributes["topk_length"] == topk

        result_val = infer(dict(args, return_value=True), None)
        assert result_val.outputs[1].shape == prefix + (s1, 1, topk)
        assert result_val.inference.auxiliary_outputs == ("sparse_values",)

    expected, smoke_signature = _smoke_descriptor_and_signature()
    for core_count in (28, 32, 36):
        hardware = HardwareSignature("Ascend950", core_count)
        chosen = dispatch(smoke_signature, hardware, backend="catlass_dsl")
        assert chosen.kernel_id == expected.kernel_id
        smoke_val_sig = replace(
            smoke_signature,
            shapes=smoke_signature.shapes[:-1] + ((8192, 1, 2048),),
            inference=replace(smoke_signature.inference, auxiliary_outputs=("sparse_values",)),
        )
        assert dispatch(smoke_val_sig, hardware, backend="catlass_dsl").kernel_id == expected.kernel_id


@pytest.mark.parametrize("packed", [False, True], ids=["BSND", "TND"])
@pytest.mark.parametrize(
    "heads,k_heads,dim,topk,error",
    [
        (0, 1, 128, 2048, "N1 must be in"),
        (129, 1, 128, 2048, "N1 must be in"),
        (32, 2, 128, 2048, "N2 must be 1"),
        (32, 1, 8, 2048, "head_dim D"),
        (32, 1, 120, 2048, "head_dim D"),
        (32, 1, 272, 2048, "head_dim D"),
        (32, 1, 128, 0, "topk_length"),
        (32, 1, 128, 8193, "topk_length"),
        (32, 1, 128, True, "topk_length"),
    ],
)
def test_rejects_out_of_range_parameters(packed, heads, k_heads, dim, topk, error):
    from types import SimpleNamespace
    from flashinfer.operators.models.glm_v5.lightning_indexer.operator import infer

    prefix = () if packed else (1,)

    def tensor(shape):
        return SimpleNamespace(dtype="bfloat16", device="npu:0", shape=prefix + shape)

    args = _default_infer_args(
        tensor((64, heads, dim)),
        tensor((256, k_heads, dim)),
        tensor((64, heads)),
        packed=packed,
        topk_length=topk,
    )
    with pytest.raises(ValueError, match=error):
        infer(args, None)


def _len_tensor(values, *, dtype="int32", shape=None):
    from types import SimpleNamespace

    vals = list(values)
    return SimpleNamespace(
        dtype=dtype,
        device=SimpleNamespace(type="cpu"),
        shape=(len(vals),) if shape is None else shape,
        tolist=lambda: vals,
    )


@pytest.mark.parametrize(
    "overrides,error",
    [
        (dict(layout="PA_BSND"), "BSND and TND"),
        (dict(layout="TND"), "TND requires 3D"),
        (dict(sparse_mode=2), "sparse_mode=0"),
        (dict(sparse_mode=3), "sparse_mode=0"),
        (dict(sparse_mode=4), "sparse_mode=0"),
        (dict(sparse_mode=True), "sparse_mode=0"),
        (dict(return_value=1), "return_value must be bool"),
        (
            dict(actual_seq_lengths_query=_len_tensor([64]), actual_seq_lengths_key=_len_tensor([256])),
            "BSND does not currently support",
        ),
    ],
)
def test_rejects_unsupported_aligned_parameters(overrides, error):
    from types import SimpleNamespace
    from flashinfer.operators.models.glm_v5.lightning_indexer.operator import OPERATOR, infer

    for removed in ("sparse_count", "block_table", "layout_query", "layout_key", "pre_tokens", "next_tokens"):
        assert removed not in OPERATOR.schema

    def tensor(shape):
        return SimpleNamespace(dtype="bfloat16", device="npu:0", shape=shape)

    args = _default_infer_args(
        tensor((2, 64, 32, 128)), tensor((2, 256, 1, 128)), tensor((2, 64, 32)), packed=False, **overrides
    )
    with pytest.raises(ValueError, match=error):
        infer(args, None)


def test_bsnd_and_tnd_shape_validation():
    from types import SimpleNamespace
    from flashinfer.operators.models.glm_v5.lightning_indexer.operator import infer

    def tensor(shape):
        return SimpleNamespace(dtype="bfloat16", device="npu:0", shape=shape)

    with pytest.raises(ValueError, match="matching positive batch size"):
        infer(
            _default_infer_args(tensor((0, 64, 32, 128)), tensor((0, 256, 1, 128)), tensor((0, 64, 32)), packed=False),
            None,
        )
    with pytest.raises(ValueError, match="matching positive batch size"):
        infer(
            _default_infer_args(tensor((2, 64, 32, 128)), tensor((1, 256, 1, 128)), tensor((2, 64, 32)), packed=False),
            None,
        )
    with pytest.raises(ValueError, match="sequence lengths must be positive"):
        infer(
            _default_infer_args(tensor((1, 0, 32, 128)), tensor((1, 256, 1, 128)), tensor((1, 0, 32)), packed=False),
            None,
        )
    with pytest.raises(ValueError, match="BSND requires 4D"):
        infer(
            _default_infer_args(tensor((64, 32, 128)), tensor((256, 1, 128)), tensor((64, 32)), packed=False),
            None,
        )
    # TND prefix sum validation
    args = _default_infer_args(
        tensor((16, 32, 128)),
        tensor((32, 1, 128)),
        tensor((16, 32)),
        packed=True,
        actual_seq_lengths_query=_len_tensor([10, 8]),
        actual_seq_lengths_key=_len_tensor([16, 32]),
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        infer(args, None)
    with pytest.raises(ValueError, match="cover T1 and T2"):
        infer(dict(args, actual_seq_lengths_query=_len_tensor([4, 8])), None)
    with pytest.raises(ValueError, match="1D int32 Tensor"):
        infer(dict(args, actual_seq_lengths_query=_len_tensor([8, 16], dtype="int64")), None)
    with pytest.raises(ValueError, match="1D int32 Tensor"):
        infer(dict(args, actual_seq_lengths_query=_len_tensor([8, 16], shape=(1, 2))), None)


def test_infer_accepts_sparse_mode0_and_strided_layouts():
    from dataclasses import replace
    from types import SimpleNamespace
    from flashinfer.operators.models.glm_v5.lightning_indexer import operator

    def tensor(shape):
        return SimpleNamespace(dtype="bfloat16", device="npu:0", shape=shape)

    args = _default_infer_args(
        tensor((2, 32, 64, 64)),
        tensor((2, 512, 1, 64)),
        tensor((2, 32, 64)),
        packed=False,
        topk_length=128,
        sparse_mode=0,
    )
    invocation = operator.infer(args, {"query": "strided", "key": "ND", "weights": "strided"})
    assert invocation.inference.causal is False
    assert invocation.attributes["sparse_mode"] == 0
    assert invocation.attributes["topk_length"] == 128

    with pytest.raises(ValueError, match="ND storage"):
        operator.infer(args, {"query": "NZ", "key": "ND", "weights": "ND"})

    descriptor, smoke_signature = _smoke_descriptor_and_signature()
    nz_sig = replace(smoke_signature, physical_layouts=("NZ", "ND", "ND", "ND", "ND"))
    assert descriptor.admission_reasons(nz_sig)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("packed,dtype", [(False, "bfloat16"), (True, "float16")])
def test_lightning_indexer_16k_workspace(npu_runtime, packed, dtype):
    import flashinfer
    import torch
    import torch_npu

    n = 16384
    generator = torch.Generator().manual_seed(281)
    q, k, w = (
        torch.randn(shape, generator=generator, dtype=getattr(torch, dtype))
        for shape in ((n, 32, 128), (n, 1, 128), (n, 32))
    )
    w[2304].zero_()
    k[1::2] = k[::2].clone()
    inputs = [torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2) for x in (q, k, w)]
    layout = "TND" if packed else "BSND"
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    result, values = flashinfer.glm_v5.lightning_indexer(*inputs, layout=layout, backend="catlass_dsl")
    torch.npu.synchronize()
    assert torch.npu.max_memory_allocated() - baseline < 200_000_000
    assert values.shape == (0,)
    result = result.view(n, 2048)
    for start in range(2047, n, 256):
        actual = result[start : start + 256].cpu()
        visible = torch.arange(start + 1, start + len(actual) + 1)[:, None]
        assert ((actual >= 0) & (actual < visible)).all()
    for row in (2048, 2049, 2051, 2304, 4095, 4096, 8191, 8192, 12287, 12288, n - 1):
        scores = ((q[row].float() @ k[: row + 1, 0].float().T).relu() * w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(result[row].cpu().sort().values, expected, rtol=0, atol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("sparse_mode", [1, 0])
@pytest.mark.parametrize(
    "s1,s2,n_head,head_dim,topk,dtype,packed,return_value",
    [
        # Tiny sequences & decode (S1=1, S2 < topk, S2 < 128, non-aligned topk)
        (1, 1, 32, 128, 2048, "bfloat16", False, True),
        (1, 64, 16, 64, 16, "float16", False, True),
        (1, 32768, 32, 128, 2048, "bfloat16", False, True),
        (7, 100, 12, 48, 33, "bfloat16", True, True),
        (16, 20480, 32, 128, 2048, "float16", False, False),
        # Generalized N1 (1, 16, 24, 64, 96, 128), D (16, 64, 96, 128, 192, 256), topk (1..8192)
        (64, 4096, 1, 16, 1, "bfloat16", False, True),
        (64, 4096, 16, 64, 256, "float16", False, True),
        (32, 20480, 24, 96, 512, "bfloat16", False, True),
        (64, 8192, 64, 128, 2048, "bfloat16", False, True),
        (16, 20480, 64, 256, 3072, "float16", False, True),
        (12, 12000, 96, 192, 4096, "bfloat16", True, True),
        (8, 20000, 128, 128, 8192, "bfloat16", False, True),
        # S1 > S2 causal empty-prefix + non-aligned tail
        (512, 128, 32, 128, 64, "bfloat16", False, True),
        (129, 25000, 32, 128, 2048, "bfloat16", False, False),
    ],
)
def test_generalized_shapes_and_split_k(
    npu_runtime, sparse_mode, s1, s2, n_head, head_dim, topk, dtype, packed, return_value
):
    """Verify arbitrary B/S1/S2, generalized N1/D/topk_length, Split-K, and return_value=True."""
    import torch
    import torch_npu
    import flashinfer

    torch_dtype = getattr(torch, dtype)
    atol = 0.0625 if dtype == "float16" else 0.5
    rtol = 1e-2 if dtype == "float16" else 2e-2
    gen = torch.Generator().manual_seed(2026 + s1 + s2 + n_head + head_dim + topk + sparse_mode)
    prefix = () if packed else (1,)
    q = torch.randn((*prefix, s1, n_head, head_dim), dtype=torch_dtype, generator=gen)
    k = torch.randn((*prefix, s2, 1, head_dim), dtype=torch_dtype, generator=gen)
    w = torch.randn((*prefix, s1, n_head), dtype=torch_dtype, generator=gen)
    inputs = tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, w))
    layout = "TND" if packed else "BSND"

    indices, values = flashinfer.glm_v5.lightning_indexer(
        *inputs,
        layout=layout,
        topk_length=topk,
        sparse_mode=sparse_mode,
        return_value=return_value,
        backend="catlass_dsl",
    )
    torch.npu.synchronize()
    assert indices.shape == (*prefix, s1, 1, topk) and indices.dtype == torch.int32
    if return_value:
        assert values.shape == (*prefix, s1, 1, topk) and values.dtype == torch_dtype
    else:
        assert values.shape == (0,) and values.dtype == torch_dtype

    actual_idx = indices.reshape(s1, topk).cpu()
    actual_val = values.reshape(s1, topk).cpu().float() if return_value else None
    if return_value:
        assert torch.equal(actual_idx < 0, torch.isneginf(actual_val))
    q2d, k2d, w2d = (
        q.reshape(s1, n_head, head_dim).float(),
        k.reshape(s2, head_dim).float(),
        w.reshape(s1, n_head).float(),
    )
    check_rows = sorted(set(r for r in (0, 1, s1 // 2, s1 - 2, s1 - 1) if 0 <= r < s1))
    for row in check_rows:
        vis = min(s2, max(0, s2 - s1 + row + 1)) if sparse_mode == 1 else s2
        got = actual_idx[row]
        if vis <= topk:
            exp = torch.cat((torch.arange(vis, dtype=torch.int32), torch.full((topk - vis,), -1, dtype=torch.int32)))
            torch.testing.assert_close(got.sort().values, exp.sort().values, atol=0, rtol=0)
            if return_value and vis > 0:
                valid = got >= 0
                sc_ref = ((q2d[row] @ k2d[got[valid]].T).relu() * w2d[row, :, None]).sum(0).to(torch_dtype).float()
                torch.testing.assert_close(actual_val[row, valid], sc_ref, atol=atol, rtol=rtol)
        else:
            sc = torch.cat([((q2d[row] @ blk.T).relu() * w2d[row, :, None]).sum(0) for blk in k2d[:vis].split(8192)])
            exp = sc.argsort(descending=True, stable=True)[:topk].int()
            torch.testing.assert_close(got.sort().values, exp.sort().values, atol=0, rtol=0)
            if return_value:
                sc_ref = sc.index_select(0, got.long()).to(torch_dtype).float()
                torch.testing.assert_close(actual_val[row], sc_ref, atol=atol, rtol=rtol)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_split_k_exact_tie_breaking(npu_runtime):
    """Verify exact ascending-index tie-breaking across Split-K merge on all-zero and constant scores."""
    import torch
    import torch_npu
    import flashinfer

    s1, s2, topk = 4, 40000, 1024
    q = torch_npu.npu_format_cast(torch.zeros((1, s1, 32, 128), dtype=torch.bfloat16, device="npu"), 2)
    k = torch_npu.npu_format_cast(torch.zeros((1, s2, 1, 128), dtype=torch.bfloat16, device="npu"), 2)
    w = torch_npu.npu_format_cast(torch.ones((1, s1, 32), dtype=torch.bfloat16, device="npu"), 2)
    idx, val = flashinfer.glm_v5.lightning_indexer(q, k, w, topk_length=topk, sparse_mode=0, return_value=True)
    torch.npu.synchronize()
    expected = torch.arange(topk, dtype=torch.int32)
    for row in range(s1):
        torch.testing.assert_close(idx[0, row, 0].cpu().sort().values, expected, atol=0, rtol=0)
        assert bool((val[0, row, 0].cpu() == 0).all())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("seq_on_npu", [True, False], ids=["npu_seq", "cpu_seq"])
def test_tnd_partial_final_tile_preserves_topk(npu_runtime, dtype, seq_on_npu):
    import torch
    import torch_npu
    import flashinfer

    q_ends, k_ends = [8192, 16385], [16384, 49153]
    generator = torch.Generator().manual_seed(571)
    q, k, weights = [
        torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
        for shape in ((q_ends[-1], 32, 128), (k_ends[-1], 1, 128), (q_ends[-1], 32))
    ]
    inputs = [torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, weights)]
    seq_dev = "npu" if seq_on_npu else "cpu"
    q_ends_t = torch.tensor(q_ends, dtype=torch.int32, device=seq_dev)
    k_ends_t = torch.tensor(k_ends, dtype=torch.int32, device=seq_dev)
    indices, values = flashinfer.glm_v5.lightning_indexer(
        *inputs,
        layout="TND",
        backend="catlass_dsl",
        actual_seq_lengths_query=q_ends_t,
        actual_seq_lengths_key=k_ends_t,
    )
    assert values.shape == (0,)
    indices = indices.reshape(-1, 2048)
    for row in range(q_ends[-1] - 8, q_ends[-1]):
        visible_end = k_ends[-1] - q_ends[-1] + row + 1
        scores = torch.cat(
            [
                ((q[row].float() @ block[:, 0].float().T).relu() * weights[row, :, None].float()).sum(0)
                for block in k[k_ends[0] : visible_end].split(8192)
            ]
        )
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(indices[row].cpu().sort().values, expected, atol=0, rtol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("sparse_mode", [1, 0])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_non_contiguous_inputs_and_outputs(npu_runtime, sparse_mode, dtype):
    """Verify non-contiguous inputs (transpose/slice/expand/strided seq_lens) and non-contiguous out=."""
    import torch
    import torch_npu
    import flashinfer

    torch_dtype = getattr(torch, dtype)
    s1, s2 = 8192, 16384
    generator = torch.Generator().manual_seed(911 + sparse_mode)

    q_src = torch_npu.npu_format_cast(torch.randn((2, 32, s1, 128), dtype=torch_dtype, generator=generator).npu(), 2)
    k_src = torch_npu.npu_format_cast(torch.randn((2, s2 * 2, 1, 128), dtype=torch_dtype, generator=generator).npu(), 2)
    w_src = torch_npu.npu_format_cast(torch.randn((2, s1 * 2, 32), dtype=torch_dtype, generator=generator).npu(), 2)
    q_nc = q_src.transpose(1, 2)
    k_nc = k_src[:, ::2, :, :]
    w_nc = w_src[:, ::2, :]
    assert not q_nc.is_contiguous() and not k_nc.is_contiguous() and not w_nc.is_contiguous()

    idx_ref, val_ref = flashinfer.glm_v5.lightning_indexer(
        q_nc.contiguous(),
        k_nc.contiguous(),
        w_nc.contiguous(),
        sparse_mode=sparse_mode,
        return_value=True,
        backend="catlass_dsl",
    )
    out_idx_big = torch_npu.npu_format_cast(torch.full((2, s1 * 2, 1, 2048), -7, dtype=torch.int32, device="npu"), 2)
    out_val_big = torch_npu.npu_format_cast(torch.full((2, s1 * 2, 1, 2048), -7.0, dtype=torch_dtype, device="npu"), 2)
    out_idx_nc = out_idx_big[:, ::2, :, :]
    out_val_nc = out_val_big[:, ::2, :, :]
    assert not out_idx_nc.is_contiguous() and not out_val_nc.is_contiguous()

    ret_idx, ret_val = flashinfer.glm_v5.lightning_indexer(
        q_nc,
        k_nc,
        w_nc,
        sparse_mode=sparse_mode,
        return_value=True,
        out=(out_idx_nc, out_val_nc),
        backend="catlass_dsl",
    )
    torch.npu.synchronize()
    assert ret_idx is out_idx_nc and ret_val is out_val_nc
    torch.testing.assert_close(ret_idx.cpu().sort(dim=-1).values, idx_ref.cpu().sort(dim=-1).values, atol=0, rtol=0)
    torch.testing.assert_close(ret_val.cpu().sort(dim=-1).values, val_ref.cpu().sort(dim=-1).values, atol=0, rtol=0)
    assert bool((out_idx_big[:, 1::2, :, :].cpu() == -7).all())

    t1, t2 = s1 * 2, s2 * 2
    qt_src = torch_npu.npu_format_cast(torch.randn((t1, 128, 32), dtype=torch_dtype, generator=generator).npu(), 2)
    kt_src = torch_npu.npu_format_cast(torch.randn((t2, 2, 128), dtype=torch_dtype, generator=generator).npu(), 2)
    wt_src = torch_npu.npu_format_cast(torch.randn((t1, 64), dtype=torch_dtype, generator=generator).npu(), 2)
    qt_nc = qt_src.transpose(1, 2)
    kt_nc = kt_src[:, :1, :]
    wt_nc = wt_src[:, ::2]
    ql_nc = torch.tensor([s1, 0, t1, 0], dtype=torch.int32, device="npu")[::2]
    kl_nc = torch.tensor([s2, 0, t2, 0], dtype=torch.int32, device="npu")[::2]
    assert not qt_nc.is_contiguous() and not kt_nc.is_contiguous() and not wt_nc.is_contiguous()
    assert not ql_nc.is_contiguous() and not kl_nc.is_contiguous()

    idx_t_ref, _ = flashinfer.glm_v5.lightning_indexer(
        qt_nc.contiguous(),
        kt_nc.contiguous(),
        wt_nc.contiguous(),
        actual_seq_lengths_query=ql_nc.contiguous(),
        actual_seq_lengths_key=kl_nc.contiguous(),
        layout="TND",
        sparse_mode=sparse_mode,
        backend="catlass_dsl",
    )
    idx_t_nc, _ = flashinfer.glm_v5.lightning_indexer(
        qt_nc,
        kt_nc,
        wt_nc,
        actual_seq_lengths_query=ql_nc,
        actual_seq_lengths_key=kl_nc,
        layout="TND",
        sparse_mode=sparse_mode,
        backend="catlass_dsl",
    )
    torch.npu.synchronize()
    torch.testing.assert_close(idx_t_nc.cpu().sort(dim=-1).values, idx_t_ref.cpu().sort(dim=-1).values, atol=0, rtol=0)

    k_one = torch.randn((1, s2, 1, 128), dtype=torch_dtype, generator=generator).npu()
    k_exp = k_one.expand(2, s2, 1, 128)
    assert not k_exp.is_contiguous()
    idx_e, _ = flashinfer.glm_v5.lightning_indexer(q_nc, k_exp, w_nc, sparse_mode=sparse_mode, backend="catlass_dsl")
    idx_e_ref, _ = flashinfer.glm_v5.lightning_indexer(
        q_nc.contiguous(), k_exp.contiguous(), w_nc.contiguous(), sparse_mode=sparse_mode, backend="catlass_dsl"
    )
    torch.npu.synchronize()
    torch.testing.assert_close(idx_e.cpu().sort(dim=-1).values, idx_e_ref.cpu().sort(dim=-1).values, atol=0, rtol=0)

    w_nz = torch_npu.npu_format_cast(w_nc.contiguous(), 29)
    with pytest.raises(ValueError, match="ND storage"):
        flashinfer.glm_v5.lightning_indexer(q_nc, k_nc, w_nz, sparse_mode=sparse_mode, backend="catlass_dsl")
