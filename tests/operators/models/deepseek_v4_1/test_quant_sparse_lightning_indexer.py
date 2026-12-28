"""Numerical acceptance for the catlass_dsl implementation of deepseek_v4_1.quant_sparse_lightning_indexer."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.quant_sparse_lightning_indexer"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)
