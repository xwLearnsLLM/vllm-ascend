"""Reviewed arch22 INT8 QFA and V6 metadata package entries."""

from flashinfer.runtime import CapabilitySpec
from tests.inventory import ReviewedKernel

OPS = (
    ("quant_flash_attn", "quant_flash_attn_int8", ("int8", "float32", "int32", "bfloat16", "none")),
    ("quant_flash_attn_metadata", "quant_flash_attn_int8_metadata", ("int32", "none")),
)

KERNELS = tuple(
    ReviewedKernel(
        f"ascendc/attention/{name}/native/{soc}",
        CapabilitySpec(f"attention.{name}", soc_models=(soc,), dtypes=dtypes),
        backend="ascendc",
        native_recipe=(recipe, "native"),
    )
    for name, recipe, dtypes in OPS
    for soc in ("Ascend910B", "Ascend910C")
)
