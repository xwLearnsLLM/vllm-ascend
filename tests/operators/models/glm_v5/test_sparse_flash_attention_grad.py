# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Numerical acceptance for the catlass_dsl implementation of glm_v5.sparse_flash_attention_grad."""

import pytest

from tests.operators.conftest import check_public_case, public_cases

OP = "glm_v5.sparse_flash_attention_grad"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)
