"""Numerical acceptance for glm.flash_kda: flashinfer.glm.flash_kda against the CPU FP64 golden."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "glm.flash_kda"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)
