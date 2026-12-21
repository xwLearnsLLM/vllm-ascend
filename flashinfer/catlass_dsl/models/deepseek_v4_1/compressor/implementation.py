# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Ascend950 Compressor implemented with the CATLASS DSL JIT compiler."""

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.deepseek_v4_1.compressor.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import CatlassDslCompressorRunner

KERNEL_ID = "catlass_dsl/deepseek_v4_1/compressor/Ascend950"

# NPUGraph capture/replay was verified on the hardware below: the kernel is
# compiled eagerly first, then the whole public entry (per-call workspace
# ``torch.empty`` inside the graph's private pool, DLPack binding and launch on
# the capture stream) is captured once and replayed with the state cache reset
# in between; outputs and the in-place ``state_cache`` update match eager runs.
GRAPH_REPLAY = GraphReplaySpec(
    validated_kernel_id=KERNEL_ID,
    validation_tests=(
        "tests/operators/models/deepseek_v4_1/test_compressor.py::test_graph_capture_replay_catlass_dsl",
    ),
    validated_environment="Ascend950DT; torch 2.10.0+cpu; torch_npu 2.10.0.post6; CANN 9.3.0; CATLASS Python 2.3.0",
    strategy="none",
    # One representative captured configuration (``decode_6x5120``, the model
    # case). The four other graph cases vary T, coff, cache width and the
    # auxiliary outputs while staying inside the same operator contract.
    tensor_metadata=(
        ("x", (6, 5120), ("bfloat16", "float16")),
        ("wkv", (512, 5120), ("bfloat16", "float16")),
        ("wgate", (512, 5120), ("bfloat16", "float16")),
        ("state_cache", (2, 128, 1024), ("float32",)),
        ("norm_weight", (512,), ("bfloat16", "float16")),
    ),
)

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        # Inputs, outputs, controls and "none" for absent optional tensors. The
        # ND storage requirement is enforced by ``infer`` on every call: the
        # capability check cannot tell the layout of an absent operand. The
        # kernel binds every tensor except ``state_cache`` (axis-0 strided
        # allowed) as a flat view without a copy, so ``infer`` also rejects
        # non-contiguous operands there; a capability-level ``contiguous=True``
        # would wrongly cover ``state_cache``.
        dtypes=("bfloat16", "float16", "float32", "int32", "none"),
        soc_models=("Ascend950",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=(
            CapabilityCase(
                name="compressor_bfloat16",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
            ),
            CapabilityCase(
                name="compressor_float16",
                compute_dtypes=("float16",),
                accumulator_dtypes=("float32",),
            ),
        ),
    ),
    constraints=KernelConstraints(supported_socs=("Ascend950",)),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=CatlassDslCompressorRunner,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GRAPH_REPLAY,
)
