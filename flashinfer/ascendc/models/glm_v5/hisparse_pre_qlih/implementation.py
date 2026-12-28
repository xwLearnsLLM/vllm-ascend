from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm_v5.hisparse_pre_qlih.operator import OPERATOR
from flashinfer.runtime import ShapeRange

INT32_MAX = 2**31 - 1
IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910C",
    support=Support(
        soc_models=("Ascend910C", "Ascend950"),
        dtypes=("int16", "int32"),
        shape_ranges=(
            ShapeRange("B1", 0, 0, 2, INT32_MAX + 1),
            ShapeRange("T", 1, 0, 1, INT32_MAX),
            ShapeRange("B", 2, 0, 1, INT32_MAX),
            ShapeRange("P", 3, 0, 1, INT32_MAX),
            ShapeRange("X", 4, 0, 1, 2**63 - 1),
            ShapeRange("Y", 5, 0, 1, 2**63 - 1),
            ShapeRange("Z", 6, 0, 1, 2**63 - 1),
            ShapeRange("H", 7, 1, 1, INT32_MAX),
            ShapeRange("W", 8, 2, 1, INT32_MAX),
            ShapeRange("D", 11, 1, 1, 32768),
            ShapeRange("N", 12, 1, 1, INT32_MAX),
            ShapeRange("S", 13, 1, 128, 2097152),
            ShapeRange("E", 14, 1, 128, 32768),
        ),
    ),
    build=BuildConfig(
        device="op_kernel_aicpu/hisparse_pre_qlih_aicpu.cpp",
        host=("op_host/op_api/aclnn_hisparse_pre_qlih.cpp",),
        op_type="HisparsePreQLIH",
        tiling=None,
        tiling_mode="none",
        device_entry="RunCpuKernel",
        task_type="aicpu",
        sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host"),
        cmake="CMakeLists.txt",
        host_entry="aclnnHisparsePreQLIH",
        launch_abi="aclnn.hisparse_pre_qlih.v4",
        package_vendor="flashinfer_hisparse_pre_qlih",
        recipe_id="hisparse_pre_qlih",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(name="starts", role="input", dtype="int32", shape=("B1",)),
            TensorParameter(name="requests", role="input", dtype="int32", shape=("T",)),
            TensorParameter(name="lengths", role="input", dtype="int32", shape=("B",)),
            TensorParameter(name="states", role="input", dtype="int32", shape=("P",)),
            TensorParameter(name="source", role="input", dtype="int32", shape=("X",)),
            TensorParameter(name="resident", role="input", dtype="int32", shape=("Y",)),
            TensorParameter(name="hot", role="input", dtype="int32", shape=("Z",)),
            TensorParameter(name="projection", role="input", dtype="int32", shape=("P", "H")),
            TensorParameter(name="tables", role="input", dtype="int32", shape=(3, "P", "W")),
            TensorParameter(name="valid", role="input", dtype="int32", shape=(1,)),
            TensorParameter(name="ends", role="input", dtype="int32", shape=("B",)),
            TensorParameter(name="tags", role="input", dtype="int32", shape=("P", "D")),
            TensorParameter(name="inverse", role="input", dtype="int32", shape=("B", "N")),
            TensorParameter(name="slots", role="input", dtype="int16", shape=("B", "S")),
            TensorParameter(name="empty", role="input", dtype="int32", shape=("B", "E")),
            TensorParameter(name="meta", role="input", dtype="int32", shape=("B", 6)),
        ),
        dimensions=(
            ShapeConstraint("B1", 2, INT32_MAX + 1),
            ShapeConstraint("T", 1, INT32_MAX),
            ShapeConstraint("B", 1, INT32_MAX),
            ShapeConstraint("P", 1, INT32_MAX),
            ShapeConstraint("X", 1, 2**63 - 1),
            ShapeConstraint("Y", 1, 2**63 - 1),
            ShapeConstraint("Z", 1, 2**63 - 1),
            ShapeConstraint("H", 1, INT32_MAX),
            ShapeConstraint("W", 1, INT32_MAX),
            ShapeConstraint("D", 1, 32768),
            ShapeConstraint("N", 1, INT32_MAX),
            ShapeConstraint("S", 128, 2097152, multiple_of=128),
            ShapeConstraint("E", 128, 32768, multiple_of=128),
        ),
        attributes=(
            AttributeParameter("page_stride", "int64", 1, 1, 2147483647),
            AttributeParameter("source_width", "int64", 1, 1, 2147483647),
            AttributeParameter("source_stride", "int64", 1, 1, 9223372036854775807),
            AttributeParameter("resident_width", "int64", 1, 1, 2147483647),
            AttributeParameter("resident_stride", "int64", 1, 1, 9223372036854775807),
            AttributeParameter("hot_width", "int64", 1, 1, 2147483647),
            AttributeParameter("hot_stride", "int64", 1, 1, 9223372036854775807),
            AttributeParameter("kv_block_size", "int64", 128, 1, 4096),
            AttributeParameter("resident_hot_block_null_value", "int64", 0, -2147483648, 2147483647),
        ),
    ),
    workspace_bound=256 * 1024**2,
    allow_jit_fallback=False,
)
IMPLEMENTATION = IMPLEMENTATIONS[0]
KERNEL_ID = IMPLEMENTATION.native.kernel_id
NATIVE = IMPLEMENTATION.native
