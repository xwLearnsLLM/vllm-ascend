"""Numerical acceptance for the catlass_dsl implementation of ascendc.single_prefill_catlass."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "ascendc.single_prefill_catlass"
BACKEND = "catlass_dsl"


# This script deliberately does not take ``aot_runtime``. That fixture builds
# the local Ascend C packages and sets FLASHINFER_NPU_JIT_DISABLE=1, which makes
# a backend that compiles at call time unavailable. The backend is also pinned
# on the call because the same public entry has an Ascend C implementation that
# auto routing reaches first.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)
