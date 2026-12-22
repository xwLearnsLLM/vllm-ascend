"""Step5 GBSA prologue on Ascend 950."""

from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.operators.models.step_v5.gbsa_prolog.operator import OPERATOR

from .runner import GbsaPrologRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/step_v5/gbsa_prolog/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={
            "K": DimRange(4096, 4096),
            "N": DimRange(5008, 5008),
            "S": DimRange(4, 4),
            "D": DimRange(192, 192),
            "I": DimRange(256, 256),
        },
        dtypes=("bfloat16", "float32", "int32", "int64", "float8_e4m3fn", "uint8"),
        soc_models=("Ascend950",),
        specializations=(("cache_mode", ("1",)),),
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=GbsaPrologRunner,
)
