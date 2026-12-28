"""Numerical acceptance and reference-contract tests for glm_v5.mixed_qsfa_gather."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "glm_v5.mixed_qsfa_gather"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_mixed_qsfa_gather_public_namespace():
    import flashinfer
    from flashinfer.glm_v5 import mixed_qsfa_gather

    assert not hasattr(flashinfer, "mixed_qsfa_gather")
    assert "mixed_qsfa_gather" not in flashinfer.__all__
    assert not hasattr(flashinfer.attention, "mixed_qsfa_gather")
    assert "glm_v5" in flashinfer.__all__
    assert "mixed_qsfa_gather" in flashinfer.glm_v5.__all__
    assert mixed_qsfa_gather is flashinfer.glm_v5.mixed_qsfa_gather


def test_reference_masks_invalid_destination_columns():
    """A -1 destination must not index the last Hot row or enter softmax."""
    import torch

    from flashinfer.operators.models.glm_v5.mixed_qsfa_gather import cases, reference

    generator = torch.Generator().manual_seed(7)
    records = cases.random_records(3, generator)
    host = torch.zeros_like(records)
    host[0] = records[0]
    hot = torch.zeros_like(records)
    hot[0] = records[1]
    hot[1] = records[2]
    q = torch.zeros((1, 1, 576), dtype=torch.bfloat16)
    src = torch.tensor([[0, 0]], dtype=torch.int32)
    dst = torch.tensor([[0, -1]], dtype=torch.int32)
    counts = torch.tensor([2], dtype=torch.int32)

    out, refilled = reference.run(q, host, hot, src, dst, counts, 1.0, owned=True)
    expected_latent, _ = reference.decode(
        refilled.reshape(-1, reference.RECORD_BYTES)[0:1], reference.fp8_table(refilled.device)
    )
    torch.testing.assert_close(out[0, 0].float(), expected_latent[0].bfloat16().float(), atol=0, rtol=0)


def test_reference_refill_skips_invalid_source_and_destination_rows():
    import torch

    from flashinfer.operators.models.glm_v5.mixed_qsfa_gather import cases, reference

    generator = torch.Generator().manual_seed(11)
    records = cases.random_records(2, generator)
    host = torch.zeros_like(records)
    host[0] = records[0]
    hot = torch.full_like(records, 0xA5)
    before = hot.clone()
    src = torch.tensor([[-1, 0]], dtype=torch.int32)
    dst = torch.tensor([[0, 99]], dtype=torch.int32)
    counts = torch.tensor([2], dtype=torch.int32)

    refilled = reference.refill(hot, host, src, dst, counts, owned=True)
    assert torch.equal(refilled, before)


@pytest.mark.requires_soc("Ascend950")
def test_invalid_source_does_not_pollute_hot(npu_runtime):
    """Kernel refill must skip a live column whose Host source is invalid."""
    import torch

    import flashinfer
    from flashinfer.operators.models.glm_v5.mixed_qsfa_gather import cases, reference
    from flashinfer.operators.models.glm_v5.mixed_qsfa_gather.records import MappedHost

    shapes = cases._shapes(rows=2, heads=8, kv_tokens=1024)
    src_cpu, dst_cpu, counts_cpu, _ = cases.plan(shapes, "cpu", 1.0)
    src_cpu[0, 0] = -1
    hot_cpu = cases.build_hot_image(shapes, dst_cpu)
    host_cpu = cases.fill_host_pool(shapes, src_cpu)
    q_cpu = cases.build_query(shapes)
    scale = 1.0 / 24.0
    expected, _ = reference.run(q_cpu, host_cpu, hot_cpu, src_cpu, dst_cpu, counts_cpu, scale)
    target = int(dst_cpu[0, 0])
    before = hot_cpu[target].clone()

    device = torch.device("npu", torch.npu.current_device())
    pages = int(shapes["hot_records"][0]) // 128
    hot_flat = cases.build_hot_image(shapes, dst_cpu, device=device)
    hot = hot_flat.view(pages, 128, 1, 656)
    host = MappedHost(int(shapes["host_records"][0]), 656)
    cases._LIVE_HOST_MAPPINGS.append(host)
    cases.fill_host_pool(shapes, src_cpu, host_target=host.tensor)
    out = flashinfer.glm_v5.mixed_qsfa_gather(
        q_cpu.to(device),
        int(host.device_ptr),
        int(host.tensor.shape[0]),
        hot,
        src_cpu.to(device),
        dst_cpu.to(device),
        host_kv=host.tensor,
        miss_counts=counts_cpu.to(device),
        softmax_scale=scale,
        sparse_mode=3,
        decode_batch=True,
        backend="catlass_dsl",
    )
    torch.npu.synchronize()
    assert torch.equal(hot_flat[target].cpu(), before)
    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=0.08, rtol=0.02)


def test_pad_cache_separates_head_counts(npu_runtime):
    import torch

    from flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernel import _pad_query

    a = torch.ones((2, 32, 576), dtype=torch.bfloat16, device="npu")
    b = torch.zeros((2, 8, 576), dtype=torch.bfloat16, device="npu")
    padded_a, _ = _pad_query(a)
    padded_b, _ = _pad_query(b)
    assert padded_a.data_ptr() != padded_b.data_ptr()
    assert torch.equal(padded_b[:, 8:], torch.zeros_like(padded_b[:, 8:]))
