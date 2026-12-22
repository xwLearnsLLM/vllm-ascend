# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Register the Ascend950 SFA model kernels under the public SFA operator."""

from flashinfer.operators.models.glm_v5.sparse_flash_attention.operator import OPERATOR
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    PythonKernel,
    Support,
)
from flashinfer.runtime import CapabilityCase

from .runner import run


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/glm_v5/sparse_flash_attention/Ascend950",
    target_soc="Ascend950",
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("bfloat16", "float32", "int32", "none"),
        contiguous=True,
        cases=tuple(
            CapabilityCase(
                name=name,
                dtype_signatures=(
                    (
                        "bfloat16",
                        "bfloat16",
                        "bfloat16",
                        "int32",
                        length_type,
                        length_type,
                        "bfloat16",
                        "bfloat16",
                        "bfloat16",
                        "float32",
                        "float32",
                    ),
                ),
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                sparse_formats=("block_sparse",),
                causal_values=(True,),
                kv_cache_types=(layout,),
                auxiliary_outputs=aux,
                specializations=(("sfa_model_case", (name,)),),
            )
            for name, layout, length_type, aux in (
                ("paged", "paged", "int32", ()),
                ("training", "dense", "none", ("softmax_max", "softmax_sum")),
            )
        ),
    ),
)
