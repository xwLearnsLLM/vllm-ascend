"""cann implementation of rope.apply_rope_with_cos_sin_cache_inplace."""

from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS
from flashinfer.operators.author_api import (
    CANNImplementation,
    Support,
)
from flashinfer.operators.rope.apply_rope_with_cos_sin_cache_inplace.operator import (
    OPERATOR,
)
from .runner import run

IMPLEMENTATION = CANNImplementation(
    operator=OPERATOR,
    kernel_id="cann/rope/apply_rope_cos_sin_cache_aclnn_v1",
    support=Support(
        dtypes=("float16", "bfloat16", "float32", "int32", "int64"),
        soc_models=GENERAL_ASCEND_SOCS,
    ),
    runner=run,
)

descriptor = IMPLEMENTATION.bind
