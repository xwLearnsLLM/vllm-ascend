# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Registration and metadata tests for Compressor without device launch.

Covers the shared definition (one public entry, one Torch declaration with the
``state_cache`` mutation) and per-SoC graph declarations. The oracle and
shape-contract tests live in ``test_compressor.py``.
"""

import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flashinfer.npu import GraphCapability, graph_requirements
from flashinfer.operators.models.deepseek_v4_1.compressor.operator import OPERATOR
from flashinfer.runtime import DispatchError, HardwareSignature, InferenceSpec, InputSignature, dispatch

TENSOR_ARGUMENTS = (
    "x",
    "wkv",
    "wgate",
    "state_cache",
    "norm_weight",
    "ape",
    "state_block_table",
    "cu_seqlens",
    "seqused",
    "start_pos",
)
ATTRIBUTE_ARGUMENTS = ("cmp_ratio", "coff", "cache_mode", "grad_enabled")


def test_every_implementation_shares_the_operator():
    from flashinfer.operators.implementation import implementations

    records = {d.kernel_id: d for d in implementations(domain="deepseek_v4_1") if d.op == OPERATOR.op}
    assert set(records) == {
        "ascendc/deepseek_v4_1/compressor/native/Ascend910B",
        "ascendc/deepseek_v4_1/compressor/native/Ascend910C",
        "catlass_dsl/deepseek_v4_1/compressor/Ascend950",
    }
    for declaration in records.values():
        descriptor = declaration.bind()
        assert descriptor.op == OPERATOR.op
        assert descriptor.capability_binding is not None
        assert callable(descriptor.runner)
        assert graph_requirements(declaration.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
        assert descriptor.graph_replay.validated_kernel_id == declaration.kernel_id


def test_ascendc_recipe():
    from flashinfer._resources import source_root
    from flashinfer.ascendc.models.deepseek_v4_1.compressor.implementation import IMPLEMENTATIONS

    recipe = IMPLEMENTATIONS[0].prepare_outputs(source_root())["recipe"]
    assert recipe.package_op_type == "Compressor"
    assert recipe.device_entry == "compressor"
    assert recipe.host_entry == "aclnnCompressor"
    assert recipe.tiling_host_entry == "TilingCompressor"
    assert recipe.alias_pairs


def test_public_contract_has_three_public_outputs_and_mutation():
    assert OPERATOR.output_names == ("cmp_kv", "softmax_score", "kv")
    # No generated ``schema=``: the handwritten facade is the only public entry.
    assert not OPERATOR.schema
    assert OPERATOR.public_entry == "flashinfer.operators.models.deepseek_v4_1.compressor:compressor"
    declarations = OPERATOR.torch_declarations()
    assert len(declarations) == 1
    assert declarations[0].name == "flashinfer::compressor"
    assert declarations[0].mutates_args == ("state_cache",)
    assert declarations[0].schema.endswith("-> (Tensor, Tensor, Tensor)")
    # The Torch schema and the Python entry expose the same tensors and
    # attributes in the same order, including the optional backend/kernel_id
    # selectors (the Torch schema defaults them to None).
    # ``compressor`` here is the facade function the package defines (the name
    # shadows the package itself once the package is imported).
    from flashinfer.operators.models.deepseek_v4_1.compressor import compressor as public_entry

    assert declarations[0].schema == (
        "(Tensor x, Tensor wkv, Tensor wgate, Tensor(a!) state_cache, Tensor norm_weight, "
        "Tensor? ape=None, Tensor? state_block_table=None, Tensor? cu_seqlens=None, "
        "Tensor? seqused=None, Tensor? start_pos=None, *, int cmp_ratio, int coff=1, "
        "int cache_mode=1, bool grad_enabled=False, str? backend=None, str? kernel_id=None) "
        "-> (Tensor, Tensor, Tensor)"
    )
    parameters = inspect.signature(public_entry).parameters
    assert tuple(parameters) == TENSOR_ARGUMENTS + ATTRIBUTE_ARGUMENTS + ("backend", "kernel_id")
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in list(parameters.values())[:10])
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in list(parameters.values())[10:])
    for name in ("coff", "cache_mode", "grad_enabled", "backend", "kernel_id"):
        assert parameters[name].default is not inspect.Parameter.empty
    assert parameters["cmp_ratio"].default is inspect.Parameter.empty


def test_graph_registration_catlass_dsl():
    from flashinfer.catlass_dsl.models.deepseek_v4_1.compressor.implementation import IMPLEMENTATION

    spec = IMPLEMENTATION.bind().graph_replay
    assert spec.strategy == "none"
    assert spec.validation_tests == (
        "tests/operators/models/deepseek_v4_1/test_compressor.py::test_graph_capture_replay_catlass_dsl",
    )
    # The metadata declares the captured ``decode_6x5120`` scope: fixed weight,
    # norm and cache shapes, with the activation shape and dtypes it accepts.
    metadata = {name: (shape, dtypes) for name, shape, dtypes in spec.tensor_metadata}
    assert metadata["x"] == ((6, 5120), ("bfloat16", "float16"))
    assert metadata["wkv"] == ((512, 5120), ("bfloat16", "float16"))
    assert metadata["wgate"] == ((512, 5120), ("bfloat16", "float16"))
    assert metadata["state_cache"] == ((2, 128, 1024), ("float32",))
    assert metadata["norm_weight"] == ((512,), ("bfloat16", "float16"))
    assert "CATLASS Python 2.3.0" in spec.validated_environment


def test_ape_none_dispatch_keeps_absent_slot_out_of_nd_checks():
    def tensor(dtype, shape):
        return SimpleNamespace(dtype=dtype, shape=shape)

    tensors = (
        tensor("bfloat16", (6, 5120)),
        tensor("bfloat16", (512, 5120)),
        tensor("bfloat16", (512, 5120)),
        tensor("float32", (4, 32, 1024)),
        tensor("bfloat16", (512,)),
        None,
        tensor("int32", (1,)),
        tensor("int32", (2,)),
        tensor("int32", (1,)),
        tensor("int32", (1,)),
        tensor("bfloat16", (6, 512)),
        tensor("float32", (4, 32, 1024)),
        tensor("float32", (4, 2, 512)),
        tensor("float32", (4, 2, 512)),
    )
    signature = InputSignature(
        OPERATOR.op,
        dtypes=tuple("none" if value is None else value.dtype for value in tensors),
        shapes=tuple(() if value is None else tuple(value.shape) for value in tensors),
        layouts=("",) * len(tensors),
        physical_layouts=("ND", "ND", "ND", "ND", "ND", "", "ND", "ND", "ND", "ND", "ND", "ND", "ND", "ND"),
        specializations=(
            ("cmp_ratio", "2"),
            ("coff", "1"),
            ("cache_mode", "2"),
            ("grad_enabled", "False"),
            ("tensor_contract", "supported"),
        ),
        inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
    )
    decision = dispatch(signature, HardwareSignature("Ascend950", 24))
    assert decision.kernel_id == "catlass_dsl/deepseek_v4_1/compressor/Ascend950"
    for soc in ("Ascend910B", "Ascend910C"):
        hardware = HardwareSignature(soc, 24)
        assert dispatch(signature, hardware).kernel_id == f"ascendc/deepseek_v4_1/compressor/native/{soc}"
        for layout in ("", "NZ"):
            invalid = replace(signature, physical_layouts=(layout,) + signature.physical_layouts[1:])
            with pytest.raises(DispatchError):
                dispatch(invalid, hardware)
