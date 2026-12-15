"""Numerical acceptance for deepseek.engram_gate_fwd: flashinfer.deepseek.<op> against the author's CPU golden."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek.engram_gate_fwd"
BACKEND = "tilelang"


# This script deliberately does not take ``aot_runtime``. That fixture builds
# the local Ascend C packages and sets FLASHINFER_NPU_JIT_DISABLE=1, which makes
# a backend that compiles at call time unavailable. The backend is also pinned
# on the call, so the script keeps testing TileLang if another implementation of
# the same operator is declared later.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)
