"""Host-only checks for the MLA Prolog entry point, metadata and invalid arguments."""

import hashlib
from pathlib import Path

import pytest

import flashinfer
from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
from flashinfer.operators.catalog import definition
from flashinfer.operators.implementation import implementations
from flashinfer.operators.runtime import public_function

OP = "attention.mla_prolog_opt"


def _inputs(tokens=32, packed=False):
    import torch

    def tensor(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    def weight(k, n):
        shape = (n // 32, k // 16, 16, 32) if packed else (k, n)
        return tensor(*shape, dtype=torch.float8_e4m3fn)

    return dict(
        token_x=tensor(tokens, 7168, dtype=torch.float8_e4m3fn),
        weight_dq=weight(7168, 1536),
        weight_uq_qr=weight(1536, 18432),
        weight_uk=tensor(96, 128, 512),
        weight_dkv_kr=weight(7168, 576),
        gamma_cq=tensor(1536),
        gamma_ckv=tensor(512),
        rope_sin=tensor(tokens, 64),
        rope_cos=tensor(tokens, 64),
        kv_cache=tensor(9, 128, 1, 656, dtype=torch.float8_e4m3fn),
        kr_cache=tensor(0),
        cache_index=tensor(tokens, dtype=torch.int32),
        scale_x=tensor(tokens, 224, dtype=torch.float8_e8m0fnu),
        scale_w_dq=tensor(1536, 224, dtype=torch.float8_e8m0fnu),
        scale_w_uq_qr=tensor(18432, 48, dtype=torch.float8_e8m0fnu),
        scale_w_dkv_kr=tensor(576, 224, dtype=torch.float8_e8m0fnu),
    )


def test_attention_entry_and_target():
    operator = definition(OP)
    assert operator.domain == "attention" and not operator.model
    assert public_function(OP) is mla_prolog_opt
    kernels = {impl.kernel_id for impl in implementations(backend="catlass_dsl", domain="attention") if impl.op == OP}
    assert kernels == {"catlass_dsl/attention/mla_prolog_opt/Ascend950"}


def test_catlass_kernel_source():
    from flashinfer.catlass_dsl.attention.mla_prolog_opt.implementation import IMPLEMENTATION
    from flashinfer.operators.author_api import PythonKernel

    assert IMPLEMENTATION.source == PythonKernel(language="catlass_dsl")
    source = IMPLEMENTATION.bind().source
    assert source.locator == "catlass_dsl/attention/mla_prolog_opt/kernels.py"
    kernel = Path(flashinfer.__file__).resolve().parent / source.locator
    assert source.digest == hashlib.sha256(kernel.read_bytes()).hexdigest()


@pytest.mark.parametrize("tokens,merged,packed", [(0, 0, 0), (32, 0, 0), (36, 1, 1)])
def test_output_metadata(tokens, merged, packed):
    import torch

    inputs = _inputs(tokens, packed)
    if packed:
        # Keep the original positional calling convention for all six attributes.
        outputs = mla_prolog_opt(*inputs.values(), 1e-5, 1e-5, 1.0, 1.0, merged, packed)
    else:
        outputs = mla_prolog_opt(**inputs)
    assert outputs[2] is inputs["kv_cache"] and outputs[3] is inputs["kr_cache"]
    assert [(tuple(t.shape), t.dtype) for t in outputs] == [
        ((tokens, 96, 576 if merged else 512), torch.bfloat16),
        ((0,) if merged else (tokens, 96, 64), torch.bfloat16),
        ((9, 128, 1, 656), torch.float8_e4m3fn),
        ((0,), torch.bfloat16),
        ((0,), torch.float32),
        ((tokens, 1536), torch.float8_e4m3fn),
        ((tokens, 48), torch.float8_e8m0fnu),
    ]


@pytest.mark.parametrize("tokens,merged", [(0, 0), (32, 0), (36, 1)])
def test_query_head_major_metadata(tokens, merged):
    import torch

    inputs = _inputs(tokens)
    outputs = mla_prolog_opt(**inputs, query_layout=merged, query_head_major=1)
    assert outputs[2] is inputs["kv_cache"] and outputs[3] is inputs["kr_cache"]
    assert [(tuple(t.shape), t.dtype) for t in outputs] == [
        ((96, tokens, 576), torch.bfloat16),
        ((0,), torch.bfloat16),
        ((9, 128, 1, 656), torch.float8_e4m3fn),
        ((0,), torch.bfloat16),
        ((0,), torch.float32),
        ((tokens, 1536), torch.float8_e4m3fn),
        ((tokens, 48), torch.float8_e8m0fnu),
    ]


@pytest.mark.parametrize(
    "name,shape",
    [
        ("weight_uq_qr", (1536, 18400)),
        ("scale_w_dq", (224, 1536)),
        ("scale_w_dq", (1536, 112, 2)),
        ("scale_w_uq_qr", (24, 18432, 1)),
        ("scale_w_dkv_kr", (111, 576, 2)),
        ("scale_x", (32, 223)),
        ("rope_sin", (31, 64)),
        ("cache_index", (31,)),
        ("kv_cache", (9, 128, 1, 640)),
        ("kr_cache", (1,)),
    ],
)
def test_invalid_shape(name, shape):
    inputs = _inputs()
    inputs[name] = inputs[name].new_empty(shape)
    with pytest.raises(ValueError):
        mla_prolog_opt(**inputs)


def test_mixed_scale_layouts():
    inputs = _inputs()
    inputs["scale_w_dq"] = inputs["scale_w_dq"].new_empty(112, 1536, 2)
    inputs["scale_w_uq_qr"] = inputs["scale_w_uq_qr"].new_empty(24, 18432, 2)
    assert mla_prolog_opt(**inputs)[0].shape == (32, 96, 512)


def test_invalid_index_type():
    inputs = _inputs()
    inputs["cache_index"] = inputs["cache_index"].float()
    with pytest.raises(ValueError):
        mla_prolog_opt(**inputs)


@pytest.mark.parametrize(
    "name,value",
    [
        ("query_layout", 2),
        ("weight_layout", -1),
        ("query_head_major", 2),
        ("eps_cq", 0.0),
        ("eps_ckv", -1.0),
        ("qc_qr_scale", float("nan")),
        ("kc_scale", float("inf")),
    ],
)
def test_invalid_attribute(name, value):
    with pytest.raises(ValueError):
        mla_prolog_opt(**_inputs(), **{name: value})
