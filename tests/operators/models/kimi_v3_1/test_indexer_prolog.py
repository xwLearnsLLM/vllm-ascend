"""Tests for kimi_v3_1.indexer_prolog."""

import pytest

from flashinfer.kimi_v3_1 import indexer_prolog
from flashinfer.operators.models.kimi_v3_1.indexer_prolog import cases
from flashinfer.operators.models.kimi_v3_1.indexer_prolog.operator import OPERATOR, infer
from tests.operators.conftest import check_public_case, public_cases

OP = OPERATOR.op
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_torch_op_registration_and_requirement_names():
    """The generated framework schema exposes the required input names."""
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    # A model-owned operator registers under its model, never bare.
    assert not hasattr(torch.ops.flashinfer, "indexer_prolog")
    assert hasattr(torch.ops.flashinfer, "kimi_v3_1_indexer_prolog")
    assert hasattr(torch.ops.flashinfer, "kimi_v3_1_indexer_prolog_out")
    schema = str(torch.ops.flashinfer.kimi_v3_1_indexer_prolog.default._schema)
    for name in (
        "hidden_states",
        "wk_weights",
        "q_c",
        "q_c_scale",
        "wqb_weights",
        "wqb_weights_scale",
        "ln_w",
        "ln_b",
        "hadamard",
        "k_cache",
        "k_scale_cache",
        "slots",
        "weights_dtype",
    ):
        assert name in schema, name


@pytest.mark.requires_soc("Ascend950")
def test_deterministic_outputs_and_cache(npu_runtime):
    torch, torch_npu = npu_runtime
    args_a, options_a, _ = cases.sample(torch, torch_npu, tokens=32)
    args_b, options_b, _ = cases.sample(torch, torch_npu, tokens=32)
    out_a = indexer_prolog(*args_a, **options_a, backend=BACKEND)
    out_b = indexer_prolog(*args_b, **options_b, backend=BACKEND)
    for left, right in zip(out_a, out_b):
        if left.dtype == torch.float8_e4m3fn:
            left = left.view(torch.uint8)
            right = right.view(torch.uint8)
        assert torch.equal(left.cpu(), right.cpu())
    assert torch.equal(args_a[9].cpu().view(torch.uint8), args_b[9].cpu().view(torch.uint8))
    assert torch.equal(args_a[10].cpu(), args_b[10].cpu())


@pytest.mark.requires_soc("Ascend950")
def test_cache_is_scattered_in_place(npu_runtime):
    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, tokens=32)
    before_k = args[9].clone()
    before_s = args[10].clone()
    indexer_prolog(*args, **options, backend=BACKEND)
    after_k = args[9].cpu().view(torch.uint8)
    before_k = before_k.cpu().view(torch.uint8)
    assert not torch.equal(after_k, before_k)
    assert not torch.equal(args[10].cpu(), before_s.cpu())


def test_batch_domain_and_weight_dtype_metadata():
    """B=1..32 with 4/8 seq maps into T=1..256 for both weight dtypes."""
    import torch

    def meta(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    for weights_dtype in ("bfloat16", "float32"):
        for batch in range(1, 33):
            for seq in (4, 8):
                t = batch * seq
                pages = max(2, (t + 127) // 128 + 1)
                arguments = {
                    "hidden_states": meta((t, 7168), torch.bfloat16),
                    "wk_weights": meta((160, 7168), torch.bfloat16),
                    "q_c": meta((t, 1536), torch.float8_e4m3fn),
                    "q_c_scale": meta((t, 24, 2), torch.float8_e8m0fnu),
                    "wqb_weights": meta((4096, 1536), torch.float8_e4m3fn),
                    "wqb_weights_scale": meta((24, 4096, 2), torch.float8_e8m0fnu),
                    "ln_w": meta((128,), torch.float32),
                    "ln_b": meta((128,), torch.float32),
                    "hadamard": meta((128, 128), torch.bfloat16),
                    "k_cache": meta((pages, 128, 1, 128), torch.float8_e4m3fn),
                    "k_scale_cache": meta((pages, 128, 1, 1), torch.float32),
                    "slots": meta((t,), torch.int32),
                    "weights_dtype": weights_dtype,
                    "output_dtype": "float8_e4m3fn",
                    "wqb_layout": "auto",
                    "validate_slots": False,
                    "synchronize": False,
                }
                invocation = infer(arguments, None)
                assert invocation.outputs[0].shape == (t * 32, 128)
                assert invocation.outputs[1].shape == (t * 32,)
                assert invocation.outputs[2].shape == (t, 32)
                assert invocation.outputs[2].dtype == weights_dtype
