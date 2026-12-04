from __future__ import annotations

from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS
from typing import Any

_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32")
_SUPPORTED_SOCS = GENERAL_ASCEND_SOCS


def _gemma_fused_add_rmsnorm_triton(input: Any, residual: Any, weight: Any, eps: float) -> None:
    from flashinfer.triton.norm.gemma_fused_add_rmsnorm import kernels as _norm_kernels

    _norm_kernels.gemma_fused_add_rmsnorm(input, residual, weight, eps)
