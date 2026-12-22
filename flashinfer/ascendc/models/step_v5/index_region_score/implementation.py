# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Native Ascend950 package declaration for Index Region Score."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase

from flashinfer.operators.models.step_v5.index_region_score.operator import OPERATOR
from .runner import admission, make_runner

QUERY_DTYPES = ("float8_e4m3fn", "bfloat16", "float16")
WEIGHT_DTYPES = ("float16", "bfloat16", "float32")
KERNEL_ID = "ascendc/step_v5/index_region_score/catlass/Ascend950"

_SHARED_DIRS = (
    "csrc/kernels/sparse_indexer/common/include",
    "csrc/kernels/attention/common/op_kernel/topk",
)


class _IndexRegionScoreImplementation(AscendCImplementation):
    def prepare_outputs(self, root):
        prepared = super().prepare_outputs(root)
        # BuildConfig tracks external headers, but its includes are operator-local.
        recipe = prepared["recipe"]
        recipe = replace(recipe, include_dirs=recipe.include_dirs + _SHARED_DIRS)
        prepared["recipe"] = recipe
        prepared["outputs"] = {path: [recipe.to_dict()] for path in prepared["outputs"]}
        return prepared


IMPLEMENTATION = _IndexRegionScoreImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    name="catlass",
    source_dir="csrc/kernels/models/step_v5/index_region_score",
    support=Support(
        soc_models=("Ascend950",),
        dtypes=QUERY_DTYPES + ("float32", "int32", "none"),
        cases=(
            CapabilityCase(
                name="region_scores",
                compute_dtypes=QUERY_DTYPES,
                accumulator_dtypes=("float32",),
                kv_cache_types=("paged",),
                causal_values=(True,),
            ),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/indexer_region_score.cpp",
        host=("op_host/index_region_score.cpp", "op_host/indexer_region_score_tiling.cpp"),
        op_type="FiIndexerRegionScore",
        device_entry="fi_indexer_region_score",
        tiling="FiIndexerRegionScoreTiling",
        includes=("op_kernel", "op_host", "include"),
        shared_header_dirs=_SHARED_DIRS,
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=3510",),
        compile_options=("-O3",),
        cmake="CMakeLists.txt",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("query", "input", "float16", ("T", "G", "H", "D")),
            TensorParameter("weights", "input", "float16", ("T", "G", "H")),
            TensorParameter("key_summary", "input", "float16", ("NB", "BS", 1, "D"), allow_strided=True),
            TensorParameter("actual_kv_lengths", "input", "int32", ("N",)),
            TensorParameter("block_table", "input", "int32", ("N", "C")),
            TensorParameter("cu_seq_lens", "input", "int32", ("N_PLUS_ONE",)),
            TensorParameter("score", "output", "float32", ("G", "T", "R_OUT"), optional=True),
            TensorParameter("idx", "output", "int32", ("G", "T", "GBSA_WIDTH")),
            TensorParameter("counts", "output", "int32", ("G", "T")),
        ),
        dimensions=tuple(
            ShapeConstraint(name, minimum, maximum, multiple)
            for name, minimum, maximum, multiple in (
                ("T", 1, 2**31 - 1, 1),
                ("G", 1, 2**32 - 1, 1),
                ("H", 4, 128, 4),
                ("D", 128, 256, 128),
                ("R_OUT", 1, 2**32 - 1, 1),
                ("NB", 1, 2**32 - 1, 1),
                ("BS", 1, 1024, 1),
                ("N", 1, 2**32 - 1, 1),
                ("C", 1, 2**32 - 1, 1),
                ("N_PLUS_ONE", 2, 2**32, 1),
                ("GBSA_WIDTH", 1, 4104, 1),
            )
        ),
        dtype_signatures=tuple(
            (dtype, weights, dtype, "int32", "int32", "int32", "float32", "int32", "int32")
            for dtype in QUERY_DTYPES
            for weights in WEIGHT_DTYPES
        ),
        attributes=(
            AttributeParameter("mask_mode", "int64", 3, 3, 3),
            AttributeParameter("head_scale", "float64", 1.0, -3.4028234663852886e38, 3.4028234663852886e38),
            AttributeParameter("cache_mode", "int64", 1, 1, 1),
            AttributeParameter("max_region_len", "int64", -1, -1, 2**31 - 1),
            AttributeParameter("region_size", "int64", 8, 1, 2**31 - 1),
            AttributeParameter("top_k", "int64", 512, 1, 4096),
            AttributeParameter("sort_mode", "int64", 0, 0, 0),
        ),
    ),
    runner_factory=make_runner,
    admission=admission,
    # Covers the 256 MiB bounded score pool and the supported full-score tiling scratch.
    workspace_bound=256 * 1024 * 1024,
)

NATIVE = IMPLEMENTATION.native
