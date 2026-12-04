"""reference implementation of norm.gemma_fused_add_rmsnorm."""

from flashinfer.operators.author_api import (
    ReferenceImplementation,
    Support,
)
from flashinfer.operators.norm.gemma_fused_add_rmsnorm.operator import OPERATOR
from .runner import run

IMPLEMENTATION = ReferenceImplementation(
    operator=OPERATOR,
    kernel_id="reference/norm/gemma_fused_add_rmsnorm_v1",
    support=Support(),
    runner=run,
)

descriptor = IMPLEMENTATION.bind
