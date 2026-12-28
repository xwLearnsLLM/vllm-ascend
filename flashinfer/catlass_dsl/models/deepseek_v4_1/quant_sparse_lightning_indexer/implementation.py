# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""CATLASS DSL implementation of QSLI on Ascend950."""

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.deepseek_v4_1.quant_sparse_lightning_indexer.operator import OPERATOR
from flashinfer.runtime import KernelConstraints


def _runner(_descriptor):
    """Bind the direct Decode entry when the registry materializes this descriptor."""
    from .runner import quant_sparse_lightning_indexer

    return quant_sparse_lightning_indexer


# Page padding is legal. The runner checks the inner strides and page alignment
# per call because a blanket contiguity requirement would reject padded caches.
IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950",
    target_soc="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("int8", "int16", "uint8", "int32", "bfloat16"),
    ),
    constraints=KernelConstraints(supported_socs=("Ascend950",)),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=_runner,
)
