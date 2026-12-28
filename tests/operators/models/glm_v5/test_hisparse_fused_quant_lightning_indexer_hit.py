"""Demand-fill public contract, metadata dispatch and numerical acceptance."""

import inspect

import pytest
import torch

import flashinfer
from flashinfer.ascendc import load_contract
from flashinfer.ascendc._catalog import source_contract
from flashinfer.ascendc.models.glm_v5.hisparse_fused_quant_lightning_indexer_hit.implementation import (
    IMPLEMENTATIONS,
)
from flashinfer.operators.capability import validate_direct_operator_binding
from flashinfer.operators.models.glm_v5.hisparse_fused_quant_lightning_indexer_hit import (
    cases,
)
from flashinfer.operators.models.glm_v5.hisparse_fused_quant_lightning_indexer_hit.operator import (
    MUTATES_ARGS,
    OPERATOR,
    TORCH_SCHEMA,
    find_arguments,
)
from tests.operators.conftest import check_public_case, public_cases

call = flashinfer.glm_v5.hisparse_fused_quant_lightning_indexer_hit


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
    assert recipe.device_entry == OPERATOR.name
    assert recipe.package_op_type == "HisparseFusedQuantLightningIndexerHit"
    assert recipe.host_entry == "aclnn" + recipe.package_op_type
    assert recipe.workspace_host_entry == "TileHit"
    args = meta_args(soc=descriptor.target_soc)
    tensors, attributes = find_arguments(*args)
    assert tuple(attributes) == tuple(x.name for x in recipe.attributes)
    bound = dict(zip(recipe.tensor_parameter_names, tensors, strict=True))
    recipe.validate_tensor_metadata(
        shapes={name: tuple(x.shape) for name, x in bound.items()},
        dtypes={name: str(x.dtype).removeprefix("torch.") for name, x in bound.items()},
    )
    recipe.validate_attributes(attributes)
    assert len(tensors) == len(recipe.tensor_parameters)
    assert tuple(x.name for x in recipe.tensor_parameters) == (
        "index_weights",
        "query_dequant_scale",
        "query",
        "index_key_dequant_scale",
        "index_key_cache",
        "index_block_table",
        "query_ends",
        "seq_lens",
        "num_valid_rows",
        "cache_slot",
        "empty_slots",
        "slot_meta",
        "score_keys_buf",
        "topk_src_ids_buf",
        "topk_dst_slots_buf",
        "topk_miss_counts_buf",
        "miss_src_ids_buf",
        "miss_dst_slots_buf",
        "miss_counts_buf",
        "score_keys",
        "topk_src_ids",
        "topk_dst_slots",
        "topk_miss_counts",
        "miss_src_ids",
        "miss_dst_slots",
        "miss_counts",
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


@pytest.mark.parametrize("r", [3, 15])
def test_bad_query_capacity(r):
    args = meta_args()
    args[-1] = r
    with pytest.raises(ValueError, match="max_query_rows"):
        call(*args)


def test_strided_aliases():
    args = meta_args(heads=8, routes=14)
    for j in (0, 3, 4):
        x = args[j]
        args[j] = torch.empty_strided(x.shape, (x.stride(0) + 32, *x.stride()[1:]), device="meta", dtype=x.dtype)
    tensors, attrs = find_arguments(*args)
    assert attrs == {
        "key_stride": 16416,
        "scale_stride": 160,
        "weight_stride": 40,
        "max_query_rows": 14,
    }
    assert all(a is b for a, b in zip(tensors[12:19], tensors[19:], strict=True))
    for j in (16, 17):
        assert args[j].unsqueeze(1).shape == (1, 1, 32768)
    args[4] = args[4].transpose(1, 3)
    with pytest.raises(ValueError, match="stride"):
        call(*args)


@pytest.mark.parametrize("configuration", public_cases(OPERATOR.op))
def test_padded_cache(npu_runtime, aot_runtime, configuration):
    _, torch_npu = npu_runtime
    args, _, expected = cases.sample(torch, torch_npu, **configuration)
    guards = []
    for j in (0, 3, 4):
        x = args[j]
        shape = (x.size(0) + 1, x.size(1) + 1, *x.shape[2:])
        storage = torch_npu.npu_format_cast(torch.full(shape, -1.0).to(x.dtype).npu(), 2)
        args[j] = storage[1:, : x.size(1)]
        args[j].copy_(x)
        guards.append(storage)
    call(*args)
    cases.verify_mutation(torch, args, expected)
    for storage in guards:
        host = storage.cpu().float()
        assert (host[0] == -1).all() and (host[:, -1] == -1).all()


def test_demand_chain_and_copy_sfa_views():
    from flashinfer.operators.models.glm_v5.hisparse_pre_qlih import (
        cases as plan_cases,
    )

    plan, _ = plan_cases.make_inputs(torch, routes=14)
    plan = [x.to("meta") if isinstance(x, torch.Tensor) else x for x in plan]
    ops = flashinfer.glm_v5
    ops.hisparse_pre_qlih(*plan)
    tables, valid, ends, tags, inverse, slots, empty, meta = plan[7:15]
    hit = meta_args(heads=8, routes=14)
    hit[5] = torch.empty((1, 2), device="meta", dtype=torch.int32)
    hit[6:12] = [ends, plan[2], valid, slots, empty, meta]
    hit[12] = torch.empty((1, 256), device="meta", dtype=torch.uint16)
    call(*hit)
    scores, top_src, top_dst, miss, src, dst, counts = hit[12:19]
    ops.hisparse_post_qlih(meta, scores, src, dst, counts, tables[0], inverse, tags, empty, 0, 3)
    query = torch.empty((14, 8, 576), device="meta", dtype=torch.bfloat16)
    kv = torch.empty((16, 128, 1, 656), device="meta", dtype=torch.int8)
    out = ops.hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        query,
        kv,
        torch.empty_like(kv),
        tables[0],
        tables[1],
        tables[2],
        ends,
        plan[2],
        torch.zeros_like(ends),
        top_src,
        top_dst,
        miss,
        src.unsqueeze(1),
        dst.unsqueeze(1),
        counts,
        scale_value=0.125,
        resident_block_null_value=0,
    )
    assert out.shape == (14, 8, 512)


def test_mixed_batch_golden():
    args, expected = cases.make_inputs(torch, routes=(1, 14))
    assert args[6].tolist() == [1, 15]
    assert expected["miss_counts"].tolist() == [2048, 2048]
    assert expected["topk_miss_counts"].tolist() == [2048] * 15
    assert expected["topk_src_ids"][14, 0].tolist() == list(range(128, 2176))
    assert expected["topk_dst_slots"][14, 0].tolist() == list(range(2048))


def test_pooled_score_shape_and_default():
    args = meta_args(routes=14)
    assert call(*args[:-1]) is None
    args[12] = args[12].unsqueeze(1)
    with pytest.raises(ValueError, match="score_keys"):
        call(*args)
