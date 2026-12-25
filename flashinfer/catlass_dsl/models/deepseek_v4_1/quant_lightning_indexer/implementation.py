"""CATLASS DSL implementation for models.deepseek_v4_1.quant_lightning_indexer."""

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.runner import (
    QuantLightningIndexerRunner,
)
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.deepseek_v4_1.quant_lightning_indexer.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints

KERNEL_ID = "catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950"

_PAGE_KVS = ("64", "128")
_RETURN_VALUES = ("False", "True")


def _admission(signature):
    for index, layout in enumerate(signature.physical_layouts):
        if layout and layout != "ND":
            return (
                f"input tensor {index} physical layout {layout} is not supported; "
                "QLI requires dense row-major (ND) or unannotated row-major storage",
            )
    return ()


def _stage_case(name, stage, **specializations):
    values = {"stage": (stage,), "page_kv": _PAGE_KVS, "qk_dtype": ("int8",)}
    values.update(specializations)
    return CapabilityCase(name=name, specializations=tuple((key, tuple(value)) for key, value in values.items()))


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dtypes=("int8", "int16", "uint8", "bfloat16", "int32"),
        soc_models=("Ascend950",),
        # kv_cache may be 0-axis non-contiguous (page padding).
        contiguous=False,
        cases=(
            _stage_case("metadata", "metadata"),
            _stage_case(
                "dense_topk_512",
                "operator",
                topk=("512",),
                return_value=_RETURN_VALUES,
            ),
            _stage_case(
                "dense_topk_2048",
                "operator",
                topk=("2048",),
                return_value=_RETURN_VALUES,
            ),
        ),
    ),
    constraints=KernelConstraints(supported_socs=("Ascend950",)),
    admission=_admission,
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=QuantLightningIndexerRunner,
    # QLI owns host metadata caches and warm-launch payloads; graph capture and
    # replay are unsupported (declared explicitly, not only implied by default).
    graph_capability=GraphCapability.NOT_CAPTURABLE,
)
