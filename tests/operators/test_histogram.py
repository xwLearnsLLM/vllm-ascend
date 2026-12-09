"""Numerical acceptance for fused_moe.histogram: the public call against the author's CPU golden."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "fused_moe.histogram"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)
