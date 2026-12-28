"""Demand-fill public contract, metadata dispatch and numerical acceptance."""

import inspect
import json
import runpy
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.ascendc import load_contract
from flashinfer.ascendc._catalog import source_contract
from flashinfer.ascendc.models.glm_v5.hisparse_pre_qlih.implementation import (
    IMPLEMENTATIONS,
)
from flashinfer.operators.capability import validate_direct_operator_binding
from flashinfer.operators.models.glm_v5.hisparse_pre_qlih import cases
from flashinfer.operators.models.glm_v5.hisparse_pre_qlih.operator import (
    MUTATES_ARGS,
    OPERATOR,
    TORCH_SCHEMA,
    plan_arguments,
)
from tests.operators.conftest import check_public_case, public_cases

call = flashinfer.glm_v5.hisparse_pre_qlih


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


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_aicpu_aclnn_header(implementation, tmp_path):
    # The AICPU build matches argument names as well as types and order.
    root = Path(__file__).resolve().parents[4] / "csrc"
    generate = runpy.run_path(str(root / "cmake/operator/aclnn_adapter.py"))["generate"]
    recipe = source_contract(implementation.native.kernel_id)["recipe"]
    recipe_file = tmp_path / "recipe.json"
    recipe_file.write_text(json.dumps(recipe.to_dict()), encoding="utf-8")
    headers = root / "kernels/models/glm_v5" / OPERATOR.name / "op_host/op_api"
    metadata = generate(recipe_file, headers, tmp_path / "fi_aclnn_adapter.cpp")
    assert metadata["host_entry"] == recipe.host_entry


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
    assert recipe.package_op_type == "HisparsePreQLIH"
    assert recipe.host_entry == "aclnn" + recipe.package_op_type
    assert recipe.workspace_host_entry == recipe.host_entry + "GetWorkspaceSize"
    args = meta_args()
    tensors, attributes = plan_arguments(*args)
    assert tuple(attributes) == tuple(x.name for x in recipe.attributes)
    bound = dict(zip(recipe.tensor_parameter_names, tensors, strict=True))
    recipe.validate_tensor_metadata(
        shapes={name: tuple(x.shape) for name, x in bound.items()},
        dtypes={name: str(x.dtype).removeprefix("torch.") for name, x in bound.items()},
    )
    recipe.validate_attributes(attributes)
    assert len(tensors) == len(recipe.tensor_parameters)
    assert tuple(x.name for x in recipe.tensor_parameters) == (
        "starts",
        "requests",
        "lengths",
        "states",
        "source",
        "resident",
        "hot",
        "projection",
        "tables",
        "valid",
        "ends",
        "tags",
        "inverse",
        "slots",
        "empty",
        "meta",
    )


def meta_args(**configuration):
    args, _ = cases.make_inputs(torch, **configuration)
    return [x.to("meta") if isinstance(x, torch.Tensor) else x for x in args]


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS)
def test_registered_meta(configuration):
    args = meta_args(**configuration)
    assert call(*args) is None


@pytest.mark.parametrize("reuse", [False, True])
def test_projection_mutation_tracking(reuse):
    args = meta_args(reuse=reuse)
    buffers = args[7:15] + ([args[-1]] if reuse else [])
    versions = [tensor._version for tensor in buffers]
    assert call(*args[:-1], projection_state=args[-1]) is None
    assert all(tensor._version > version for tensor, version in zip(buffers, versions))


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
    assert call(*meta_args()[:16]) is None


def test_strided_tables_and_aligned_slots():
    args = meta_args(block=1)
    args[4] = torch.empty_strided((3, 2), (7, 1), device="meta", dtype=torch.int32)
    tensors, attrs = plan_arguments(*args)
    assert tensors[4].shape == (2,) and attrs["source_stride"] == 7
    args[12] = args[12][:, :2]
    with pytest.raises(ValueError, match="slots"):
        call(*args)


def test_host_demand_round_trip(tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler unavailable")
    source = Path(__file__).with_name("hisparse_demand_host.cpp")
    kernels = source.parents[4] / "csrc/kernels/models/glm_v5"
    exe = tmp_path / "demand_host"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(kernels),
            str(source),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_non_aligned_depth_reuses_scratch_after_lih():
    args = meta_args()
    args[10] = torch.empty((1, 129), device="meta", dtype=torch.int32)
    args[13] = torch.empty((1, 256), device="meta", dtype=torch.int32)
    assert call(*args) is None
    args[13] = args[13][:, :129]
    with pytest.raises(ValueError, match="empty"):
        call(*args)


def test_projection_state():
    args = meta_args(reuse=True)
    assert plan_arguments(*args)[0][7] is args[-1]
    args[-1] = None
    assert plan_arguments(*args)[0][7] is args[10]
    args[-1] = torch.empty((1, 131), dtype=torch.int32, device="meta")
    args[10] = args[-1][:, :128]
    with pytest.raises(ValueError, match="projection_state"):
        call(*args)
    args[-1] = args[10]
    with pytest.raises(ValueError, match="projection_state"):
        call(*args)
