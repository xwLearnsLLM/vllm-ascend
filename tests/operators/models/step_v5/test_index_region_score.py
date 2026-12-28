# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Numerical acceptance for Step5 paged Indexer Region Score."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "step_v5.index_region_score"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "history,top_k",
    [(2, 1), (32, 64), (1024, 512), (8192, 512), (16384, 1024), (32768, 512), (50000, 1024), (65536, 4096)],
)
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float16", "bfloat16"])
@pytest.mark.parametrize("return_score", [False, True])
def test_visible_negative_infinity(npu_runtime, aot_runtime, history, top_k, dtype, return_score):
    import flashinfer

    torch, _ = npu_runtime
    device = torch.device("npu", torch.npu.current_device())
    query = torch.ones((1, 1, 4, 256), dtype=torch.float32, device=device).to(getattr(torch, dtype))
    weights = torch.full((1, 1, 4), -torch.finfo(torch.float32).max, device=device)
    key = torch.ones(((history + 15) // 16, 16, 1, 256), device=device).to(query.dtype)
    result = flashinfer.step_v5.index_region_score(
        query,
        weights,
        key,
        actual_kv_lengths=torch.tensor([8 * history + 1], dtype=torch.int32, device=device),
        block_table=torch.arange(key.shape[0], dtype=torch.int32, device=device)[None, :],
        cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32, device=device),
        max_num_regions=history,
        top_k=top_k,
        return_score=return_score,
    )
    idx, counts = result[-2:]
    retained = min(history, top_k)
    expected = torch.cat((torch.arange(retained), torch.tensor([history]))).int()
    assert counts.cpu().item() == retained + 1
    assert torch.equal(idx.cpu()[0, 0, : retained + 1], expected)
    assert (idx.cpu()[0, 0, retained + 1 :] == -1).all()
    if return_score:
        assert torch.isneginf(result[0].cpu()).all()
