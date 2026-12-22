"""Step5 BF16 SWA prologue on Ascend 950."""

from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.operators.models.step_v5.swa_prolog.operator import OPERATOR

from .runner import SwaPrologRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/step_v5/swa_prolog/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={"K": DimRange(4096, 4096), "N": DimRange(3472, 3472), "D": DimRange(192, 192)},
        dtypes=("bfloat16", "float32", "int32", "int64", "float8_e4m3fn"),
        soc_models=("Ascend950",),
        specializations=(("cache_mode", ("1",)),),
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=SwaPrologRunner,
)
