"""Device tests for the forward/backward saved-output contract."""

import pytest

pytestmark = pytest.mark.requires_soc("Ascend950")


@pytest.mark.parametrize("pattern", ("none", "all", "alternating", "contiguous"))
@pytest.mark.parametrize("value_norm", (False, True))
def test_saved_outputs_and_masked_rows(npu_runtime, pattern, value_norm):
    torch, _ = npu_runtime
    from flashinfer.operators.models.deepseek_v4_1.engram_gate_fwd.cases import golden, tolerances
    from flashinfer.tilelang.models.deepseek_v4_1.engram_gate_fwd.runner import TileLangEngramGateRunner

    # A token count above the tiny inference threshold exercises the two-head
    # path while leaving both full and partial per-core work on Ascend 950.
    tokens, heads, hidden = 96, 4, 5120
    generator = torch.Generator().manual_seed(193)
    x_cpu = (torch.randn((tokens, heads, hidden), generator=generator) * 0.2).to(torch.bfloat16)
    kv_cpu = (torch.randn((tokens, heads + 1, hidden), generator=generator) * 0.2).to(torch.bfloat16)
    weight_cpu = 1.0 + torch.randn((heads, hidden), generator=generator) * 0.05
    value_cpu = (1.0 + torch.randn((hidden,), generator=generator) * 0.05).to(torch.bfloat16) if value_norm else None
    masks = {
        "none": torch.zeros(tokens, dtype=torch.bool),
        "all": torch.ones(tokens, dtype=torch.bool),
        "alternating": torch.arange(tokens) % 2 == 0,
        "contiguous": torch.arange(tokens) < tokens // 3,
    }
    mask_cpu = masks[pattern]
    expected = golden(torch, x_cpu, kv_cpu, weight_cpu, 1e-5, 1e-4, weight_value=value_cpu, image_token_mask=mask_cpu)
    x, kv, weight = x_cpu.npu(), kv_cpu.npu(), weight_cpu.npu()
    value = value_cpu.npu() if value_cpu is not None else None
    mask = mask_cpu.npu()
    saved_out, inference_out = torch.empty_like(x), torch.empty_like(x)
    sentinel = -17.0
    stats = tuple(
        torch.full((tokens, width), sentinel, dtype=torch.float32, device=x.device)
        for width in (heads, heads, heads, heads + int(value_norm))
    )
    runner = TileLangEngramGateRunner(None)
    runner(x, kv, weight, value, mask, saved_out, *stats, eps=1e-5, clamp_value=1e-4, save_for_backward=True)
    runner(
        x,
        kv,
        weight,
        value,
        mask,
        inference_out,
        None,
        None,
        None,
        None,
        eps=1e-5,
        clamp_value=1e-4,
        save_for_backward=False,
    )
    torch.npu.synchronize()

    # Masked statistics are intentionally left unwritten, including rstd_v.
    assert torch.equal(saved_out[mask].view(torch.int16), x[mask].view(torch.int16))
    for stat in stats:
        assert torch.all(stat[mask] == sentinel).item()
    torch.testing.assert_close(saved_out.cpu(), inference_out.cpu(), atol=0.02, rtol=0.02)
    torch.testing.assert_close(saved_out.cpu(), expected[0], atol=0.02, rtol=0.02)
    for actual, reference, (atol, rtol) in zip(stats, expected[1:], tolerances({})[1:]):
        torch.testing.assert_close(actual.cpu()[~mask_cpu].double(), reference[~mask_cpu], atol=atol, rtol=rtol)
