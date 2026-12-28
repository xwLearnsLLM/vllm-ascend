from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm_v5.hisparse_post_qlih.operator import OPERATOR
from flashinfer.runtime import ShapeRange

INT32_MAX = 2**31 - 1
IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910C",
    support=Support(
        soc_models=("Ascend910C", "Ascend950"),
        dtypes=("int32", "uint16"),
        shape_ranges=(
            ShapeRange("B", 0, 0, 1, INT32_MAX),
            ShapeRange("S", 1, 1, 1, 2097152),
            ShapeRange("W", 5, 1, 1, INT32_MAX),
            ShapeRange("N", 6, 1, 1, INT32_MAX),
            ShapeRange("P", 7, 0, 1, INT32_MAX),
            ShapeRange("D", 7, 1, 1, 32768),
        ),
    ),
    build=BuildConfig(
        device="op_kernel_aicpu/hisparse_post_qlih_aicpu.cpp",
        host=("op_host/op_api/aclnn_hisparse_post_qlih.cpp",),
        op_type="HisparsePostQLIH",
        tiling=None,
        tiling_mode="none",
        device_entry="RunCpuKernel",
        task_type="aicpu",
        sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host"),
        cmake="CMakeLists.txt",
        host_entry="aclnnHisparsePostQLIH",
        launch_abi="aclnn.hisparse_post_qlih.v4",
        package_vendor="flashinfer_hisparse_post_qlih",
        recipe_id="hisparse_post_qlih",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(name="meta", role="input", dtype="int32", shape=("B", 6)),
            TensorParameter(name="scores", role="input", dtype="uint16", shape=("B", "S")),
            TensorParameter(name="src", role="input", dtype="int32", shape=("B", 32768)),
            TensorParameter(name="dst", role="input", dtype="int32", shape=("B", 32768)),
            TensorParameter(name="counts", role="input", dtype="int32", shape=("B",)),
            TensorParameter(name="source", role="input", dtype="int32", shape=("B", "W")),
            TensorParameter(name="inverse", role="input", dtype="int32", shape=("B", "N")),
            TensorParameter(name="tags", role="input", dtype="int32", shape=("P", "D")),
            TensorParameter(name="empty", role="input", dtype="int32", shape=("B", "D")),
        ),
        dimensions=(
            ShapeConstraint("B", 1, INT32_MAX),
            ShapeConstraint("S", 1, 2097152),
            ShapeConstraint("W", 1, INT32_MAX),
            ShapeConstraint("N", 1, INT32_MAX),
            ShapeConstraint("P", 1, INT32_MAX),
            ShapeConstraint("D", 1, 32768),
        ),
        attributes=(
            AttributeParameter("reserve", "int64", 0, 0, 32768),
            AttributeParameter("group_size", "int64", 1, 1, 2147483647),
            AttributeParameter("kv_block_size", "int64", 128, 1, 4096),
        ),
    ),
    workspace_bound=256 * 1024**2,
    allow_jit_fallback=False,
)
IMPLEMENTATION = IMPLEMENTATIONS[0]
KERNEL_ID = IMPLEMENTATION.native.kernel_id
NATIVE = IMPLEMENTATION.native
