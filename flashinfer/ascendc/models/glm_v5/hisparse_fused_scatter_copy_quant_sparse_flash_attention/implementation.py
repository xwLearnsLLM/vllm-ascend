"""HiSparse Copy-SFA AICore implementation: arch22 sources for Ascend910C, arch35 sources for Ascend950."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.operator import (
    ATTENTION_OUTPUT_DIM,
    COPY_CAPACITY,
    FLOAT32_MAX,
    INT32_MAX,
    INT64_MAX,
    MAX_HEAD_COUNT,
    MAX_KV_BLOCK_SIZE,
    OPERATOR,
    PACKED_KV_ROW_BYTES,
    QUERY_DIM,
    TOPK_CAPACITY,
)
from flashinfer.runtime import ShapeRange

NAME = "hisparse_fused_scatter_copy_quant_sparse_flash_attention"
OP_TYPE = "HisparseFusedScatterCopyQuantSparseFlashAttention"
UINT32_MAX = 2**32 - 1
# Declared upper bound only; the real size comes from aclnn...GetWorkspaceSize
# The Ascend950 pipeline only uses an int32 mapping per TopK row and one gap per core.
WORKSPACE_BOUND = 512 * 1024 * 1024
QUERY_DTYPES = ("bfloat16", "float16")


def _tensor(name, role, dtype, shape, *, strided=False, optional=False):
    # ``strided`` lets a cache or a block table carry padding: the row pitch is handed to the kernel as an
    # attribute, the same way the vllm-ascend prototype derives it from ``stride(0)``.
    return TensorParameter(name=name, role=role, dtype=dtype, shape=shape, allow_strided=strided, optional=optional)


def _range(name, minimum, maximum):
    return ShapeConstraint(name, minimum, maximum)


def _fixed(name, value):
    return ShapeConstraint(name, value, value)


def _limit(name, tensor_index, axis, minimum, maximum):
    return ShapeRange(name, tensor_index, axis, minimum, maximum)


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910C",
    support=Support(
        soc_models=("Ascend910C", "Ascend950"),
        dtypes=("bfloat16", "float16", "int8", "int32", "none"),
        shape_ranges=(
            _limit("Tokens", 0, 0, 1, INT32_MAX),
            _limit("Heads", 0, 1, 1, MAX_HEAD_COUNT),
            _limit("QueryDim", 0, 2, ATTENTION_OUTPUT_DIM, QUERY_DIM),
            _limit("HbmBlocks", 1, 0, 1, UINT32_MAX),
            _limit("DramBlocks", 2, 0, 1, UINT32_MAX),
            _limit("PageSize", 1, 1, 1, MAX_KV_BLOCK_SIZE),
            _limit("PageSize", 2, 1, 1, MAX_KV_BLOCK_SIZE),
            _limit("KvHeads", 1, 2, 1, 1),
            _limit("RowBytes", 1, 3, PACKED_KV_ROW_BYTES, PACKED_KV_ROW_BYTES),
            _limit("Batch", 6, 0, 1, INT32_MAX // 16),
            _limit("SourceWidth", 3, 1, 1, INT32_MAX),
            _limit("ResidentWidth", 4, 1, 1, INT32_MAX),
            _limit("HotWidth", 5, 1, 1, INT32_MAX),
            _limit("TopkRows", 9, 1, 1, 1),
            _limit("TopkWidth", 9, 2, TOPK_CAPACITY, TOPK_CAPACITY),
            _limit("TopkWidth", 10, 2, TOPK_CAPACITY, TOPK_CAPACITY),
            _limit("CopyRows", 12, 1, 1, 1),
            _limit("CopyWidth", 12, 2, COPY_CAPACITY, COPY_CAPACITY),
            _limit("CopyWidth", 13, 2, COPY_CAPACITY, COPY_CAPACITY),
            _limit("OutDim", 16, 2, ATTENTION_OUTPUT_DIM, ATTENTION_OUTPUT_DIM),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/" + NAME + ".cpp",
        host=(
            "op_host/" + NAME + "_def.cpp",
            "op_host/hisparse_infershape.cpp",
            "op_host/hisparse_tiling.cpp",
        ),
        op_type=OP_TYPE,
        tiling="TilingHisparseFusedScatterCopyQuantSparseFlashAttention",
        cmake="CMakeLists.txt",
        device_entry=NAME,
        host_entry="aclnn" + OP_TYPE,
        launch_abi="aclnn." + NAME + ".v3",
        # The op-package vendor is limited to 64 characters; "flashinfer_" + NAME has 66.
        package_vendor="flashinfer_hisparse_copy_sfa",
        recipe_id=NAME,
    ),
    binding=NativeBinding(
        tensors=(
            _tensor("query", "input", "bfloat16", ("Tokens", "Heads", "QueryDim"), strided=True),
            # The kernel writes the addressed pages of this input in place.
            _tensor("hbm_kv_bytes", "input", "int8", ("HbmBlocks", "PageSize", "KvHeads", "RowBytes"), strided=True),
            _tensor("dram_kv_bytes", "input", "int8", ("DramBlocks", "PageSize", "KvHeads", "RowBytes"), strided=True),
            _tensor("source_block_table", "input", "int32", ("Batch", "SourceWidth"), strided=True),
            _tensor("resident_block_table", "input", "int32", ("Batch", "ResidentWidth"), strided=True),
            _tensor("hot_block_table", "input", "int32", ("Batch", "HotWidth"), strided=True),
            _tensor("actual_seq_lengths_query", "input", "int32", ("Batch",)),
            _tensor("actual_seq_lengths_key", "input", "int32", ("Batch",)),
            _tensor("is_first_fill", "input", "int32", ("Batch",)),
            _tensor("topk_src_ids", "input", "int32", ("Tokens", "TopkRows", "TopkWidth")),
            _tensor("topk_dst_slots", "input", "int32", ("Tokens", "TopkRows", "TopkWidth")),
            _tensor("topk_miss_counts", "input", "int32", ("Tokens",)),
            _tensor("copy_src_ids", "input", "int32", ("Batch", "CopyRows", "CopyWidth")),
            _tensor("copy_dst_slots", "input", "int32", ("Batch", "CopyRows", "CopyWidth")),
            _tensor("copy_counts", "input", "int32", ("Batch",)),
            _tensor("query_rope", "input", "bfloat16", ("Tokens", "Heads", 64), optional=True, strided=True),
            _tensor("attention_out", "output", "bfloat16", ("Tokens", "Heads", "OutDim")),
        ),
        dimensions=(
            _range("Tokens", 1, INT32_MAX),
            _range("Heads", 1, MAX_HEAD_COUNT),
            _range("QueryDim", ATTENTION_OUTPUT_DIM, QUERY_DIM),
            _range("HbmBlocks", 1, UINT32_MAX),
            _range("DramBlocks", 1, UINT32_MAX),
            _range("PageSize", 1, MAX_KV_BLOCK_SIZE),
            _fixed("KvHeads", 1),
            _fixed("RowBytes", PACKED_KV_ROW_BYTES),
            _range("Batch", 1, INT32_MAX // 16),
            _range("SourceWidth", 1, INT32_MAX),
            _range("ResidentWidth", 1, INT32_MAX),
            _range("HotWidth", 1, INT32_MAX),
            _fixed("TopkRows", 1),
            _fixed("TopkWidth", TOPK_CAPACITY),
            _fixed("CopyRows", 1),
            _fixed("CopyWidth", COPY_CAPACITY),
            _fixed("OutDim", ATTENTION_OUTPUT_DIM),
        ),
        dtype_signatures=tuple((dtype, "int8", "int8") + ("int32",) * 12 + (dtype, dtype) for dtype in QUERY_DTYPES),
        attributes=(
            AttributeParameter("scale_value", "float64", 576**-0.5, -FLOAT32_MAX, FLOAT32_MAX),
            AttributeParameter("hbm_page_stride", "int64", PACKED_KV_ROW_BYTES, 0, INT64_MAX),
            AttributeParameter("dram_page_stride", "int64", PACKED_KV_ROW_BYTES, 0, INT64_MAX),
            AttributeParameter("source_table_stride", "int64", 1, 0, INT64_MAX),
            AttributeParameter("resident_table_stride", "int64", 1, 0, INT64_MAX),
            AttributeParameter("hot_table_stride", "int64", 1, 0, INT64_MAX),
            AttributeParameter("resident_block_null_value", "int64", 0, -(2**31), INT32_MAX),
            AttributeParameter("query_token_stride", "int64", 0, 0, INT64_MAX),
            AttributeParameter("query_head_stride", "int64", 0, 0, INT32_MAX // 2),
            AttributeParameter("rope_token_stride", "int64", 0, 0, INT64_MAX),
            AttributeParameter("rope_head_stride", "int64", 0, 0, INT32_MAX // 2),
        ),
    ),
    workspace_bound=WORKSPACE_BOUND,
    allow_jit_fallback=False,
)
IMPLEMENTATION = IMPLEMENTATIONS[0]
KERNEL_ID = "ascendc/glm_v5/" + NAME + "/native/Ascend910C"
NATIVE = IMPLEMENTATION.native
