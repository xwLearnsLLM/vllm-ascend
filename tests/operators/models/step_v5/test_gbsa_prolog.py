"""Step5 GBSA prologue through the public model entry and the CATLASS DSL backend."""

import pytest

from flashinfer.operators.models.step_v5.gbsa_prolog.cases import (
    CASE_PARAMETERS,
    apply_verify,
    sample,
    sample_with_reference,
)
from tests.operators.conftest import check_public_case, public_cases


OP = "step_v5.gbsa_prolog"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def _check_fp8_writeback(torch, caches, scales, rows, slots, page_size):
    valid = (slots >= 0) & (slots < caches[0].size(0) * page_size)
    page, offset = slots[valid] // page_size, slots[valid] % page_size
    touched = torch.zeros(caches[0].shape[:2], dtype=torch.bool)
    touched[page, offset] = True
    for cache, scale, row in zip(caches, scales, rows, strict=True):
        data = row[valid].float()
        factor = data.abs().amax(-1).clamp_min(1.0e-10) * (1.0 / 448)
        fp8 = (data / factor[:, None]).clamp(-448, 448).bfloat16().float().to(torch.float8_e4m3fn)
        cache_bytes = cache.view(torch.uint8)
        assert (cache_bytes[~touched] == 0).all()
        assert (scale[~touched] == 0).all()
        expected = fp8.float() * factor[:, None]
        actual = cache_bytes[page, offset, 0].view(torch.float8_e4m3fn).float() * scale[page, offset, 0, None]
        torch.testing.assert_close(scale[page, offset, 0], factor, atol=0, rtol=0.02)
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.08)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,torch_entry", [(16, False), (64, True)])
def test_cache_and_summary_writeback(npu_runtime, tokens, torch_entry):
    from flashinfer.step_v5 import gbsa_prolog

    torch, torch_npu = npu_runtime
    args, options, expected, (k, v, _, _) = sample_with_reference(torch, torch_npu, tokens=tokens, nz=True)
    page_size = options["k_cache"].size(1)
    if torch_entry:
        from flashinfer.aclnn._ops import ensure_registered

        ensure_registered()
        q, index_q, index_k, z, scores, gate = torch.ops.flashinfer.step_v5_gbsa_prolog(
            *args,
            1,
            options["k_cache"],
            options["v_cache"],
            options["k_scale"],
            options["v_scale"],
            options["eps"],
            options["index_eps"],
            options["zero_centered"],
            options["index_zero_centered"],
            backend=BACKEND,
        )
    else:
        q, index_q, index_k, z, scores, gate = gbsa_prolog(*args, **options, backend=BACKEND)
    torch.testing.assert_close(q.cpu(), expected[0], atol=0.02, rtol=0.01)
    torch.testing.assert_close(index_q.cpu().float(), expected[1].float(), atol=0.0, rtol=0.125)
    torch.testing.assert_close(index_k.cpu(), expected[2], atol=0.02, rtol=0.01)
    torch.testing.assert_close(z.cpu(), expected[3], atol=0, rtol=0)
    torch.testing.assert_close(scores.cpu(), expected[4], atol=0.02, rtol=0.01)
    torch.testing.assert_close(gate.cpu(), expected[5], atol=0, rtol=0)
    _check_fp8_writeback(
        torch,
        (options["k_cache"].cpu(), options["v_cache"].cpu()),
        (options["k_scale"].cpu(), options["v_scale"].cpu()),
        (k, v),
        args[13].cpu(),
        page_size,
    )
    ring_actual, mean_actual = apply_verify(
        torch,
        index_k.cpu(),
        z.cpu(),
        args[13].cpu(),
        args[14].cpu(),
        args[15].cpu(),
        args[16].cpu(),
        torch.zeros_like(args[18].cpu()),
        args[19],
        torch.zeros_like(args[17].cpu()),
    )
    torch.testing.assert_close(args[18].cpu(), ring_actual, atol=0, rtol=0)
    torch.testing.assert_close(args[17].cpu().float(), mean_actual.float(), atol=0.03, rtol=0.08)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", CASE_PARAMETERS)
def test_generalized_writeback(npu_runtime, configuration):
    from flashinfer.step_v5 import gbsa_prolog

    torch, torch_npu = npu_runtime
    args, options, expected, (k, v, _, _) = sample_with_reference(torch, torch_npu, **configuration)
    q, index_q, index_k, z, scores, gate = gbsa_prolog(*args, **options, backend=BACKEND)
    torch.testing.assert_close(q.cpu(), expected[0], atol=0.02, rtol=0.01)
    torch.testing.assert_close(index_q.cpu().float(), expected[1].float(), atol=0.0, rtol=0.125)
    torch.testing.assert_close(index_k.cpu(), expected[2], atol=0.02, rtol=0.01)
    torch.testing.assert_close(z.cpu(), expected[3], atol=0, rtol=0)
    torch.testing.assert_close(scores.cpu(), expected[4], atol=0.02, rtol=0.01)
    torch.testing.assert_close(gate.cpu(), expected[5], atol=0, rtol=0)
    _check_fp8_writeback(
        torch,
        (options["k_cache"].cpu(), options["v_cache"].cpu()),
        (options["k_scale"].cpu(), options["v_scale"].cpu()),
        (k, v),
        args[13].cpu(),
        options["k_cache"].size(1),
    )
    ring_actual, mean_actual = apply_verify(
        torch,
        index_k.cpu(),
        z.cpu(),
        args[13].cpu(),
        args[14].cpu(),
        args[15].cpu(),
        args[16].cpu(),
        torch.zeros_like(args[18].cpu()),
        args[19],
        torch.zeros_like(args[17].cpu()),
    )
    torch.testing.assert_close(args[18].cpu(), ring_actual, atol=0, rtol=0)
    torch.testing.assert_close(args[17].cpu().float(), mean_actual.float(), atol=0.03, rtol=0.08)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_nd_then_nz_same_shape(npu_runtime):
    from flashinfer.step_v5 import gbsa_prolog

    torch, torch_npu = npu_runtime
    for nz in (False, True):
        args, options, expected, (k, v, _, _) = sample_with_reference(torch, torch_npu, tokens=16, nz=nz)
        q, index_q, index_k, z, scores, gate = gbsa_prolog(*args, **options, backend=BACKEND)
        torch.testing.assert_close(q.cpu(), expected[0], atol=0.02, rtol=0.01)
        torch.testing.assert_close(index_q.cpu().float(), expected[1].float(), atol=0.0, rtol=0.125)
        torch.testing.assert_close(index_k.cpu(), expected[2], atol=0.02, rtol=0.01)
        torch.testing.assert_close(z.cpu(), expected[3], atol=0, rtol=0)
        torch.testing.assert_close(scores.cpu(), expected[4], atol=0.02, rtol=0.01)
        torch.testing.assert_close(gate.cpu(), expected[5], atol=0, rtol=0)
        _check_fp8_writeback(
            torch,
            (options["k_cache"].cpu(), options["v_cache"].cpu()),
            (options["k_scale"].cpu(), options["v_scale"].cpu()),
            (k, v),
            args[13].cpu(),
            options["k_cache"].size(1),
        )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_invalid_arguments(npu_runtime):
    from flashinfer.step_v5 import gbsa_prolog

    args, options, _ = sample(*npu_runtime)
    with pytest.raises(ValueError, match="weight"):
        gbsa_prolog(args[0], args[1][:-16], *args[2:], **options)
    with pytest.raises(ValueError, match="cache_mode"):
        gbsa_prolog(*args, **options, cache_mode=0)
    with pytest.raises(TypeError, match="k_cache"):
        gbsa_prolog(*args, **{name: value for name, value in options.items() if name != "k_cache"})
