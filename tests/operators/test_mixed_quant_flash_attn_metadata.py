"""Numerical acceptance for attention.mixed_quant_flash_attn_metadata against its CPU golden."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "attention.mixed_quant_flash_attn_metadata"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)
