"""Host-only checks for the public DSA prolog API. Meta tensors never launch the Ascend C kernel."""

import pytest

import flashinfer
from flashinfer.operators.catalog import definition
from flashinfer.operators.implementation import implementations

OP = "longcat.dsa_sparse_prolog"


def _inputs(lead=(2, 64), dtype="bfloat16", layout="nd_kn", heads=64, dim=128):
    import torch

    def tensor(*shape):
        return torch.empty(shape, dtype=getattr(torch, dtype), device="meta")

    def weight(k, o):
        if layout == "nd_kn":
            return tensor(k, o)
        if layout == "nd_nk":
            return tensor(o, k)
        if layout == "nz_kn":
            return tensor(o // 16, k // 16, 16, 16)
        raise ValueError(layout)

    return dict(
        token_x=tensor(*lead, 8192),
        weight_dq=weight(8192, 1536),
        weight_uq_qr=weight(1536, heads * (dim + 64)),
        weight_dkv_kr=weight(8192, 576),
        rmsnorm_gamma_cq=tensor(1536),
        rmsnorm_gamma_ckv=tensor(512),
        rope_sin=tensor(*lead, 64),
        rope_cos=tensor(*lead, 64),
    )


def test_longcat_exports_and_ascendc_targets():
    from flashinfer.longcat import dsa_sparse_prolog

    operator = definition(OP)
    assert operator.model == operator.domain == "longcat"
    assert operator.relative_directory == "models/longcat/dsa_sparse_prolog"
    assert dsa_sparse_prolog is flashinfer.longcat.dsa_sparse_prolog
    assert not hasattr(flashinfer, "dsa_sparse_prolog")
    assert not hasattr(flashinfer.attention, "dsa_sparse_prolog")
    kernels = {
        impl.kernel_id: impl.native.source_dir
        for impl in implementations(backend="ascendc", domain="longcat")
        if impl.op == OP
    }
    for soc in ("Ascend910B", "Ascend910C"):
        kernel_id = f"ascendc/longcat/dsa_sparse_prolog/native/{soc}"
        assert kernels[kernel_id] == "csrc/kernels/models/longcat/dsa_sparse_prolog"


@pytest.mark.parametrize(
    "lead,dtype,layout,heads,dim",
    [
        ((2, 64), "bfloat16", "nd_kn", 64, 128),
        ((512,), "float16", "nd_nk", 64, 128),
        ((129,), "bfloat16", "nz_kn", 16, 192),
    ],
)
def test_output_metadata(lead, dtype, layout, heads, dim):
    import torch

    inputs = _inputs(lead, dtype, layout, heads, dim)
    outputs = flashinfer.longcat.dsa_sparse_prolog(**inputs, qk_nope_head_dim=dim)
    # The two rstd outputs stay in FP32. Only k_pe keeps a singleton head axis.
    expected = {
        "q_nope": (heads, dim),
        "q_pe": (heads, 64),
        "ct_kv": (512,),
        "k_pe": (1, 64),
        "qr": (1536,),
        "q_m": (1536,),
        "q_rstd": (1,),
        "ckv_m": (512,),
        "ckv_rstd": (1,),
    }
    assert definition(OP).output_names == tuple(expected)
    assert len(outputs) == len(expected)
    for (name, tail), output in zip(expected.items(), outputs):
        assert output.shape == lead + tail, name
        assert output.dtype == (torch.float32 if name.endswith("_rstd") else inputs["token_x"].dtype), name


def test_out_requires_all_nine_matching_buffers():
    inputs = _inputs()
    buffers = list(flashinfer.longcat.dsa_sparse_prolog(**inputs))
    result = flashinfer.longcat.dsa_sparse_prolog(**inputs, out=buffers)
    assert len(result) == 9 and all(x is y for x, y in zip(result, buffers))
    with pytest.raises(ValueError, match="every declared output"):
        flashinfer.longcat.dsa_sparse_prolog(**inputs, out=buffers[:-1])
    buffers[6] = buffers[6].bfloat16()  # q_rstd must be float32
    with pytest.raises(ValueError, match="out shape/dtype"):
        flashinfer.longcat.dsa_sparse_prolog(**inputs, out=buffers)


@pytest.mark.parametrize(
    "name,shape,reason",
    [
        ("token_x", (0, 64, 8192), "token_x must be positive"),
        ("weight_dq", (8192, 1024), "rmsnorm_gamma_cq"),
        ("weight_dq", (96, 512, 8, 16), "inner axes"),
        ("weight_uq_qr", (1536, 12289), "divisible"),
        ("weight_dkv_kr", (8192, 512), "Hckv"),
        ("rmsnorm_gamma_ckv", (1, 512), "rank-1"),
        ("rope_sin", (1, 128, 64), "leading axes"),
        ("rope_cos", (2, 64, 32), "share Dr"),
    ],
)
def test_invalid_input_shape(name, shape, reason):
    inputs = _inputs()
    inputs[name] = inputs[name].new_empty(shape)
    with pytest.raises(ValueError, match=reason):
        flashinfer.longcat.dsa_sparse_prolog(**inputs)


def test_mixed_input_dtypes():
    inputs = _inputs()
    inputs["rope_sin"] = inputs["rope_sin"].half()
    with pytest.raises(ValueError, match="share token_x dtype"):
        flashinfer.longcat.dsa_sparse_prolog(**inputs)


@pytest.mark.parametrize(
    "name,value",
    [
        ("qk_nope_head_dim", 0),
        ("qk_nope_head_dim", 1025),
        ("mla_scale_q_lora", float("nan")),
        ("mla_scale_kv_lora", float("inf")),
        ("rmsnorm_epsilon_cq", float("inf")),
        ("rmsnorm_epsilon_ckv", float("nan")),
    ],
)
def test_invalid_attributes(name, value):
    with pytest.raises(ValueError, match=name):
        flashinfer.longcat.dsa_sparse_prolog(**_inputs(), **{name: value})
