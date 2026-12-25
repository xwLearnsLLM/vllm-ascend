import pytest

from tests.operators.models.hy_v4.pool_key_indexer._support import expected_core_groups


@pytest.fixture
def pki_core_groups(npu_runtime):
    torch, torch_npu = npu_runtime
    return expected_core_groups(torch_npu, torch.npu.current_device())
