# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 KeyPoolNorm native ABI."""

from flashinfer.ascendc._runtime import native_admission
from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.models.hy_v4.key_pool_norm.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec

KERNEL_ID = "ascendc/hy_v4/key_pool_norm/native/Ascend950"

TENSORS = (
    TensorParameter("hidden_states", "input", "float32", ("B", "S", "H"), shape_alternatives=(("T", "H"),)),
    TensorParameter("wk", "input", "float32", ("D", "H")),
    TensorParameter("gate_weight", "input", "float32", ("D", "H")),
    TensorParameter("ape", "input", "float32", ("R", "D")),
    TensorParameter("state_cache", "input", "float32", ("N", "BS", "Width"), optional=True, allow_strided=True),
    TensorParameter("cache_block_table", "input", "int32", ("B", "L"), optional=True),
    TensorParameter("start_pos", "input", "int32", ("B",), optional=True),
    TensorParameter("cos", "input", "float32", ("B", "P", "Rotary"), optional=True),
    TensorParameter("sin", "input", "float32", ("B", "P", "Rotary"), optional=True),
    TensorParameter("cu_seqlens", "input", "int32", ("Offsets",), optional=True),
    TensorParameter("rms_norm_weight", "input", "float32", ("D",), optional=True),
    TensorParameter("pooled_key", "output", "float32", ("B", "P", "D"), shape_alternatives=(("Rows", "D"),)),
)


def _signature(dtype, output):
    return (dtype,) * 3 + tuple(t.dtype for t in TENSORS[3:-1]) + (output,)


IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(soc_models=("Ascend950",), dtypes=("float16", "bfloat16", "float32", "int32", "none")),
    binding=NativeBinding(
        tensors=TENSORS,
        dimensions=tuple(
            ShapeConstraint(name, 1, 2**31 - 1)
            for name in ("B", "S", "H", "T", "D", "R", "N", "BS", "Width", "L", "Offsets", "P", "Rows")
        )
        + (ShapeConstraint("Rotary", 32, 32),),
        dtype_signatures=(
            _signature("float32", "float32"),
            _signature("float32", "bfloat16"),
            _signature("bfloat16", "bfloat16"),
            _signature("float16", "float16"),
        ),
        attributes=(
            AttributeParameter("cmp_ratio", "int64", 4, 2, 128),
            AttributeParameter("norm_eps", "float64", 1e-6, 0.0, 3.4028234663852886e38),
            AttributeParameter("rotary_mode", "int64", 1, 0, 1),
            AttributeParameter("state_cache_stride_dim0", "int64", 0, 0, 2**31 - 1),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/key_pool_norm.cpp",
        host=(
            "op_host/key_pool_norm_def.cpp",
            "op_host/key_pool_norm_infershape.cpp",
            "op_host/arch35/key_pool_norm_tiling.cpp",
        ),
        op_type="FiKeyPoolNorm",
        tiling="TilingKeyPoolNorm",
        cmake="CMakeLists.txt",
    ),
    admission=native_admission,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=("tests/operators/models/hy_v4/test_key_pool_norm.py::test_key_pool_norm_graph_replay",),
        validated_environment="Ascend950DT_9582, CANN 9.3.0, torch_npu 2.11.0.post3",
        strategy="none",
    ),
    workspace_bound=256 * 1024 * 1024,
)
