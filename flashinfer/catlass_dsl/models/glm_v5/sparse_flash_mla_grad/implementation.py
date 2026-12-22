# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Ascend950 CATLASS DSL implementation of glm_v5.sparse_flash_mla_grad."""

from flashinfer.operators.models.glm_v5.sparse_flash_mla_grad.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import CapabilityCase

from .runner import SparseFlashMlaGradRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/glm_v5/sparse_flash_mla_grad/Ascend950",
    target_soc="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("float16", "bfloat16", "int32", "float32", "none"),
        contiguous=True,
        cases=(
            CapabilityCase(
                name="arch35_mla_dual_bank_grad",
                compute_dtypes=("float16", "bfloat16"),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                kv_cache_types=("dense",),
                causal_values=(True,),
                sliding_window_values=(True,),
                sparse_formats=("block_sparse",),
                auxiliary_outputs=("cmp_softmax_l1_norm",),
            ),
        ),
    ),
    source=PythonKernel(file="kernels/smlag.py", language="catlass_dsl"),
    runner_factory=SparseFlashMlaGradRunner,
)
