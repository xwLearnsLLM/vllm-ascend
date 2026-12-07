"""A2/A3 AICPU build and native ABI for V6 paged INT8 metadata."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.quant_flash_attn_metadata.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime.targets import ARCH22_SOCS

MAIN = "csrc/kernels/attention/quant_flash_attn_int8"

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    source_dir="csrc/kernels/attention/quant_flash_attn_int8_metadata",
    support=Support(soc_models=ARCH22_SOCS, dtypes=("int32", "none")),
    binding=NativeBinding(
        tensors=(
            TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",)),
            TensorParameter("seqused_q", "input", "int32", ("Batch",), optional=True),
            TensorParameter("seqused_kv", "input", "int32", ("Batch",)),
            TensorParameter("metadata", "output", "int32", (2, 4096)),
        ),
        dimensions=(ShapeConstraint("BatchPlusOne", 2, 257), ShapeConstraint("Batch", 1, 256)),
        attributes=(
            AttributeParameter("num_heads_q", "int64", 1, 1, 2**31 - 1),
            AttributeParameter("num_heads_kv", "int64", 1, 1, 2**31 - 1),
            AttributeParameter("head_dim", "int64", 128, 1, 256),
            AttributeParameter("layout_kv", "string", "PA_NZ"),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, 2**31 - 1),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1, 2**31 - 1),
        ),
    ),
    build=BuildConfig(
        recipe_id="quant_flash_attn_int8_metadata",
        device="op_kernel_aicpu/quant_flash_attn_int8_metadata.cpp",
        host=("op_host/aclnn_fi_quant_flash_attn_int8_metadata.cpp",),
        op_type="FiQuantFlashAttnInt8Metadata",
        tiling=None,
        tiling_mode="none",
        device_entry="RunCpuKernel",
        task_type="aicpu",
        sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host"),
        cmake="CMakeLists.txt",
        shared_headers=(
            "csrc/kernels/attention/common/op_kernel/aicpu_common.h",
            f"{MAIN}/op_host/arch22/quant_flash_attn_tiling_a8c8.h",
            f"{MAIN}/op_kernel/arch22/quant_flash_attn_metadata_paged.h",
            f"{MAIN}/op_kernel/arch22/quant_flash_attn_tiling_data_int8.h",
        ),
    ),
)
