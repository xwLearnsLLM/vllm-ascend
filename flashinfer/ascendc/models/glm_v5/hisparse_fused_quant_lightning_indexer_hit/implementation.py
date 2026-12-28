from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.glm_v5.hisparse_fused_quant_lightning_indexer_hit.operator import (
    NAME,
    OPERATOR,
)
from flashinfer.runtime import ShapeRange

INT32_MAX = 2**31 - 1
OP_TYPE = "HisparseFusedQuantLightningIndexerHit"
_TARGETS = (
    ("Ascend910C", ("bfloat16", "float16", "int8", "float16", "int8")),
    ("Ascend950", ("bfloat16", "float32", "float8_e4m3fn", "float32", "float8_e4m3fn")),
)


def _implementation(target, scored):
    implementations = AscendCImplementation.for_targets(
        operator=OPERATOR,
        default_target=target if target == "Ascend910C" else None,
        support=Support(
            soc_models=(target,),
            dtypes=tuple(dict.fromkeys(scored + ("int16", "int32", "uint16"))),
            shape_ranges=(
                ShapeRange("T", 0, 0, 1, INT32_MAX),
                ShapeRange("H", 0, 1, 1, 64),
                ShapeRange("K", 3, 0, 1, INT32_MAX),
                ShapeRange("B", 5, 0, 1, INT32_MAX // 14),
                ShapeRange("W", 5, 1, 1, 16384),
                ShapeRange("S", 9, 1, 128, 2097152),
                ShapeRange("E", 10, 1, 128, 32768),
                ShapeRange("C", 12, 1, 128, 2097152),
            ),
        ),
        build=BuildConfig(
            device="op_kernel/" + NAME + ".cpp",
            host=(
                "op_host/" + NAME + "_def.cpp",
                "op_host/" + NAME + "_infershape.cpp",
                "op_host/" + NAME + "_tiling.cpp",
            ),
            op_type=OP_TYPE,
            tiling="TileHit",
            cmake="CMakeLists.txt",
            device_entry=NAME,
            host_entry="aclnn" + OP_TYPE,
            launch_abi="aclnn." + NAME + ".v4",
            # The op-package vendor is limited to 64 characters; "flashinfer_" + NAME has 66.
            package_vendor="flashinfer_hisparse_qlih",
            recipe_id=NAME,
        ),
        binding=NativeBinding(
            tensors=(
                TensorParameter(
                    name="index_weights",
                    role="input",
                    dtype=scored[0],
                    shape=("T", "H"),
                    allow_strided=True,
                ),
                TensorParameter(
                    name="query_dequant_scale",
                    role="input",
                    dtype=scored[1],
                    shape=("T", "H"),
                ),
                TensorParameter(name="query", role="input", dtype=scored[2], shape=("T", "H", 128)),
                TensorParameter(
                    name="index_key_dequant_scale",
                    role="input",
                    dtype=scored[3],
                    shape=("K", 128, 1),
                    allow_strided=True,
                ),
                TensorParameter(
                    name="index_key_cache",
                    role="input",
                    dtype=scored[4],
                    shape=("K", 128, 1, 128),
                    allow_strided=True,
                ),
                TensorParameter(
                    name="index_block_table",
                    role="input",
                    dtype="int32",
                    shape=("B", "W"),
                ),
                TensorParameter(name="query_ends", role="input", dtype="int32", shape=("B",)),
                TensorParameter(name="seq_lens", role="input", dtype="int32", shape=("B",)),
                TensorParameter(name="num_valid_rows", role="input", dtype="int32", shape=(1,)),
                TensorParameter(name="cache_slot", role="input", dtype="int16", shape=("B", "S")),
                TensorParameter(name="empty_slots", role="input", dtype="int32", shape=("B", "E")),
                TensorParameter(name="slot_meta", role="input", dtype="int32", shape=("B", 6)),
                TensorParameter(
                    name="score_keys_buf",
                    role="input",
                    dtype="uint16",
                    shape=("B", "C"),
                ),
                TensorParameter(
                    name="topk_src_ids_buf",
                    role="input",
                    dtype="int32",
                    shape=("T", 1, 2048),
                ),
                TensorParameter(
                    name="topk_dst_slots_buf",
                    role="input",
                    dtype="int32",
                    shape=("T", 1, 2048),
                ),
                TensorParameter(
                    name="topk_miss_counts_buf",
                    role="input",
                    dtype="int32",
                    shape=("T",),
                ),
                TensorParameter(
                    name="miss_src_ids_buf",
                    role="input",
                    dtype="int32",
                    shape=("B", 32768),
                ),
                TensorParameter(
                    name="miss_dst_slots_buf",
                    role="input",
                    dtype="int32",
                    shape=("B", 32768),
                ),
                TensorParameter(name="miss_counts_buf", role="input", dtype="int32", shape=("B",)),
                TensorParameter(
                    name="score_keys",
                    role="output",
                    dtype="uint16",
                    shape=("B", "C"),
                    alias_of="score_keys_buf",
                ),
                TensorParameter(
                    name="topk_src_ids",
                    role="output",
                    dtype="int32",
                    shape=("T", 1, 2048),
                    alias_of="topk_src_ids_buf",
                ),
                TensorParameter(
                    name="topk_dst_slots",
                    role="output",
                    dtype="int32",
                    shape=("T", 1, 2048),
                    alias_of="topk_dst_slots_buf",
                ),
                TensorParameter(
                    name="topk_miss_counts",
                    role="output",
                    dtype="int32",
                    shape=("T",),
                    alias_of="topk_miss_counts_buf",
                ),
                TensorParameter(
                    name="miss_src_ids",
                    role="output",
                    dtype="int32",
                    shape=("B", 32768),
                    alias_of="miss_src_ids_buf",
                ),
                TensorParameter(
                    name="miss_dst_slots",
                    role="output",
                    dtype="int32",
                    shape=("B", 32768),
                    alias_of="miss_dst_slots_buf",
                ),
                TensorParameter(
                    name="miss_counts",
                    role="output",
                    dtype="int32",
                    shape=("B",),
                    alias_of="miss_counts_buf",
                ),
            ),
            dimensions=(
                ShapeConstraint("T", 1, INT32_MAX),
                ShapeConstraint("H", 1, 64),
                ShapeConstraint("K", 1, INT32_MAX),
                ShapeConstraint("B", 1, INT32_MAX // 14),
                ShapeConstraint("W", 1, 16384),
                ShapeConstraint("S", 128, 2097152, multiple_of=128),
                ShapeConstraint("E", 128, 32768, multiple_of=128),
                ShapeConstraint("C", 128, 2097152, multiple_of=128),
            ),
            # Inputs through slot_meta, then storage owners and aliased outputs.
            dtype_signatures=(
                scored + ("int32",) * 4 + ("int16", "int32", "int32") + 2 * (("uint16",) + ("int32",) * 6),
            ),
            attributes=(
                AttributeParameter("key_stride", "int64", 16384, 16384, 4294967295),
                AttributeParameter("scale_stride", "int64", 128, 128, 4294967295),
                AttributeParameter("weight_stride", "int64", 32, 1, 4294967295),
                AttributeParameter("max_query_rows", "int64", 14, 4, 14),
            ),
        ),
        # TileHit sizes the actual workspace. A5 also needs T * (128 * W)
        # uint16 scores for all rows in addition to the A3 packing budget.
        workspace_bound=512 * 1024**2 if target == "Ascend910C" else 16 * 1024**3,
        allow_jit_fallback=False,
    )
    return implementations[0]


IMPLEMENTATIONS = tuple(_implementation(*target) for target in _TARGETS)
IMPLEMENTATION = IMPLEMENTATIONS[0]
KERNEL_ID = IMPLEMENTATION.native.kernel_id
NATIVE = IMPLEMENTATION.native
