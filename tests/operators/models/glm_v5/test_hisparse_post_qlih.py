"""Demand-fill public contract, metadata dispatch and numerical acceptance."""

import inspect
import json
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.ascendc import load_contract
from flashinfer.ascendc._catalog import source_contract
from flashinfer.ascendc.models.glm_v5.hisparse_post_qlih.implementation import (
    IMPLEMENTATIONS,
)
from flashinfer.operators.capability import validate_direct_operator_binding
from flashinfer.operators.models.glm_v5.hisparse_post_qlih import cases
from flashinfer.operators.models.glm_v5.hisparse_post_qlih.operator import (
    MUTATES_ARGS,
    OPERATOR,
    TORCH_SCHEMA,
    evict_arguments,
)
from tests.operators.conftest import check_public_case, public_cases

call = flashinfer.glm_v5.hisparse_post_qlih


def test_aicpu_registration():
    # The package loader uses the JSON key to find the registered CPU kernel.
    root = Path(__file__).resolve().parents[4] / "csrc/kernels/models/glm_v5" / OPERATOR.name
    config = root / "op_kernel_aicpu" / f"{OPERATOR.name}_aicpu.json"
    config_by_type = json.loads(config.read_text(encoding="utf-8"))
    for impl in IMPLEMENTATIONS:
        recipe = source_contract(impl.native.kernel_id)["recipe"]
        assert list(config_by_type) == [recipe.package_op_type]
        info = config_by_type[recipe.package_op_type]["opInfo"]
        assert info["functionName"] == recipe.device_entry


def test_schema():
    assert inspect.signature(call) == OPERATOR.public_signature
    schema = torch._C.parse_schema("flashinfer::" + OPERATOR.name + TORCH_SCHEMA)
    assert tuple(a.name for a in schema.arguments) == tuple(inspect.signature(call).parameters)
    assert tuple(a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write) == MUTATES_ARGS
    assert not schema.returns


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_native_contract(implementation):
    prepared = source_contract(implementation.native.kernel_id)
    descriptor, recipe = prepared["descriptor"], prepared["recipe"]
    validate_direct_operator_binding(descriptor)
    assert descriptor.kernel_id == implementation.native.kernel_id
    assert recipe.task_type == "aicpu"
    assert recipe.package_op_type == "HisparsePostQLIH"
    assert recipe.host_entry == "aclnn" + recipe.package_op_type
    assert recipe.workspace_host_entry == recipe.host_entry + "GetWorkspaceSize"
    args = meta_args()
    tensors, attributes = evict_arguments(*args)
    assert tuple(attributes) == tuple(x.name for x in recipe.attributes)
    bound = dict(zip(recipe.tensor_parameter_names, tensors, strict=True))
    recipe.validate_tensor_metadata(
        shapes={name: tuple(x.shape) for name, x in bound.items()},
        dtypes={name: str(x.dtype).removeprefix("torch.") for name, x in bound.items()},
    )
    recipe.validate_attributes(attributes)
    assert len(tensors) == len(recipe.tensor_parameters)
    assert tuple(x.name for x in recipe.tensor_parameters) == (
        "meta",
        "scores",
        "src",
        "dst",
        "counts",
        "source",
        "inverse",
        "tags",
        "empty",
    )


def meta_args(**configuration):
    args, _ = cases.make_inputs(torch, **configuration)
    return [x.to("meta") if isinstance(x, torch.Tensor) else x for x in args]


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS)
def test_registered_meta(configuration):
    args = meta_args(**configuration)
    assert call(*args) is None


@pytest.mark.parametrize("configuration", public_cases(OPERATOR.op))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    # Device acceptance also checks the frozen package against its source.
    from flashinfer.runtime import current_hardware

    kernel_id = next(
        impl.native.kernel_id
        for impl in IMPLEMENTATIONS
        if impl.native.kernel_id.endswith(current_hardware().soc_model)
    )
    descriptor, _, _ = load_contract(kernel_id)
    validate_direct_operator_binding(descriptor)
    check_public_case(npu_runtime, OPERATOR.op, configuration)


@pytest.mark.parametrize("block", [0, 3, 8192])
def test_bad_page_size(block):
    args = meta_args()
    args[tuple(inspect.signature(call).parameters).index("kv_block_size")] = block
    with pytest.raises(ValueError, match="kv_block_size"):
        call(*args)


def test_default_attributes():
    assert call(*meta_args()[:11]) is None


@pytest.mark.parametrize("index,value", [(9, -1), (9, 32769), (10, 0)])
def test_invalid_eviction_attributes(index, value):
    args = meta_args()
    args[index] = value
    with pytest.raises(ValueError):
        call(*args)


def test_full_depth():
    args = meta_args(routes=14)
    args[7] = torch.empty((2, 32768), device="meta", dtype=torch.int32)
    args[8] = args[7][:1]
    assert call(*args) is None


def test_packaged_contract_matches_lih():
    # AICPU packages are built in isolation, without sibling operator headers.
    root = Path(__file__).resolve().parents[4] / "csrc/kernels/models/glm_v5"
    lhs = root / "hisparse_post_qlih/op_kernel_aicpu/qlih_contract.h"
    rhs = root / "hisparse_fused_quant_lightning_indexer_hit/op_kernel/qlih_contract.h"
    assert lhs.read_text() == rhs.read_text()


def test_reject_per_route_scores():
    args = meta_args()
    args[1] = args[1].unsqueeze(1)
    with pytest.raises(ValueError, match="scores"):
        call(*args)
