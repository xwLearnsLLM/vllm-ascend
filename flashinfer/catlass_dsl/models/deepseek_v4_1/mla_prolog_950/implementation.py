"""Ascend950 MXFP8 MLA prolog 950 for DeepSeek V4.1 using the CATLASS Python JIT compiler."""

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.deepseek_v4_1.mla_prolog_950.operator import (
    INPUT_DTYPES,
    INPUT_DTYPES_I32,
    KV_CACHE_ROW_BYTES,
    OPERATOR,
    OUTPUT_NAMES,
    valid_kv_cache_shape,
)
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassDslMlaProlog950Runner

_KERNEL_ID = "catlass_dsl/deepseek_v4_1/mla_prolog_950/Ascend950"
_OUTPUT_DTYPES = ("bfloat16", "float8_e4m3fn", "float8_e8m0fnu")
_GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=_KERNEL_ID,
    validation_tests=(
        "tests/operators/models/deepseek_v4_1/test_mla_prolog_950.py::test_graph_capture_replay_matches_eager",
    ),
    validated_environment=(
        "Ascend950DT (32 Cube / 64 Vector); TorchNPU 2.10.0.post7; CANN 9.3.0; "
        "CATLASS Python 2.3.0; TASK_QUEUE_ENABLE=0; T=96,256,512,768,1024 at 32/64 launch; "
        "T=128,257,512,897,1024 at 28 Cube / 56 Vector launch"
    ),
    strategy="none",
)


def _admit_model(signature):
    count = len(signature.dtypes)
    if count not in (len(INPUT_DTYPES), len(INPUT_DTYPES) + len(OUTPUT_NAMES)):
        return ("mla_prolog_950 requires its complete fixed Tensor signature",)
    if any(layout not in ("ND", "") for layout in signature.physical_layouts):
        return ("mla_prolog_950 requires ND inputs",)
    if tuple(signature.dtypes[: len(INPUT_DTYPES)]) not in (INPUT_DTYPES, INPUT_DTYPES_I32):
        return ("mla_prolog_950 requires the fixed MXFP8 model dtypes",)
    shapes = tuple(signature.shapes[: len(INPUT_DTYPES)])
    tokens = shapes[0][0] if shapes and shapes[0] else 0
    if tokens < 1:
        return ("mla_prolog_950 requires T > 0",)
    if shapes[:-1] != (
        (tokens, 5120),
        (tokens, 80, 2),
        (1280, 5120),
        (32768, 1280),
        (512, 5120),
        (1280, 80, 2),
        (32768, 20, 2),
        (512, 80, 2),
        (1280,),
        (512,),
        (tokens, 1, 1, 64),
        (tokens, 1, 1, 64),
        (tokens,),
    ):
        return ("mla_prolog_950 requires the fixed MXFP8 model shapes",)
    if not valid_kv_cache_shape(shapes[-1]):
        return (f"mla_prolog_950 requires KV cache shape [P,B,1,{KV_CACHE_ROW_BYTES}] with P and B positive",)
    if count > len(INPUT_DTYPES):
        expected = ((tokens, 64, 512), (tokens, 1280), (tokens, 40))
        if tuple(signature.shapes[len(INPUT_DTYPES) :]) != expected:
            return ("mla_prolog_950 output signature does not match",)
        if tuple(signature.dtypes[len(INPUT_DTYPES) :]) != _OUTPUT_DTYPES:
            return ("mla_prolog_950 output dtype signature does not match",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=_KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dtypes=(*dict.fromkeys(INPUT_DTYPES), "int32"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="mla_prolog_950",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
            ),
        ),
        contiguous=True,
    ),
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=_GRAPH_REPLAY,
    admission=_admit_model,
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslMlaProlog950Runner,
)
