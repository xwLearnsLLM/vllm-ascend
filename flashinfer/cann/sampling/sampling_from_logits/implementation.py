"""cann implementation of sampling.sampling_from_logits."""

from flashinfer.operators.author_api import (
    CANNImplementation,
    Support,
)
from flashinfer.operators.sampling.sampling_from_logits.operator import OPERATOR
from .runner import run

IMPLEMENTATION = CANNImplementation(
    operator=OPERATOR,
    kernel_id="cann/sampling/sampling_from_logits_v1",
    support=Support(
        dtypes=("float16", "bfloat16", "float32"),
        layouts=("ND",),
        soc_models=("Ascend950",),
    ),
    runner=run,
    origin="flashinfer._sampling",
)

descriptor = IMPLEMENTATION.bind
