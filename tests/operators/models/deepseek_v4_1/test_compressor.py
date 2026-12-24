# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""deepseek_v4_1.compressor: numerical acceptance through flashinfer.deepseek_v4_1.compressor
(Ascend C and CATLASS DSL), CPU contract, state-cache and NPUGraph capture/replay tests.
"""

import pytest
import torch

from flashinfer.operators.models.deepseek_v4_1.compressor import cases
from flashinfer.operators.models.deepseek_v4_1.compressor.operator import HEAD_DIM_VALUES, infer
from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.compressor"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend="ascendc"))
def test_numerical_acceptance_ascendc(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend="ascendc")


# The Ascend950 CATLASS DSL acceptance deliberately does not take ``aot_runtime``:
# that fixture builds the local Ascend C packages and sets FLASHINFER_NPU_JIT_DISABLE=1,
# which makes a backend that compiles at call time unavailable. The backend is also
# pinned on the call so the test exercises this implementation even if auto routing
# gains more backends on a future SoC.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def _metadata_case(shape=(6, 5120), cmp_ratio=2, cache_mode=2, grad_enabled=False, **overrides):
    x = torch.empty(shape, dtype=torch.bfloat16)
    wkv = torch.empty((512, 5120), dtype=torch.bfloat16)
    case = dict(
        x=x,
        wkv=wkv,
        wgate=wkv.clone(),
        state_cache=torch.empty((4, 128, 1024)),
        norm_weight=torch.ones((512,), dtype=torch.bfloat16),
        ape=None,
        state_block_table=torch.empty((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 6], dtype=torch.int32),
        seqused=torch.tensor([6], dtype=torch.int32),
        start_pos=torch.tensor([0], dtype=torch.int32),
        cmp_ratio=cmp_ratio,
        coff=1,
        cache_mode=cache_mode,
        grad_enabled=grad_enabled,
    )
    case.update(overrides)
    return case


def test_public_entry_lives_in_the_model_namespace_only():
    import flashinfer

    assert flashinfer.deepseek_v4_1.compressor is not None
    assert not hasattr(flashinfer, "compressor")
    assert "compressor" in flashinfer.deepseek_v4_1.__all__


def test_token_aligned_metadata_only_for_ring_decode():
    invocation = infer(_metadata_case(), None)
    assert tuple(invocation.outputs[0].shape) == (6, 512)
    assert tuple(invocation.outputs[1].shape) == (4, 2, 512)
    assert invocation.outputs[0].dtype == "bfloat16" and invocation.outputs[1].dtype == "float32"
    ordinary = infer(_metadata_case(cache_mode=1, state_block_table=torch.empty((1, 2), dtype=torch.int32)), None)
    assert tuple(ordinary.outputs[0].shape) == (4, 512)
    grads = infer(_metadata_case(grad_enabled=True), None)
    assert tuple(grads.outputs[0].shape) == (4, 512)
    wider = infer(_metadata_case(cmp_ratio=4), None)
    assert tuple(wider.outputs[0].shape) == (2, 512) and tuple(wider.outputs[1].shape) == (2, 4, 512)


def test_bsh_and_th_metadata():
    args = _metadata_case(shape=(6, 4, 5120), cmp_ratio=4, coff=2, cache_mode=1)
    args["cu_seqlens"] = None
    args["state_block_table"] = torch.empty((6, 2), dtype=torch.int32)
    args["seqused"] = torch.tensor([4] * 6, dtype=torch.int32)
    args["start_pos"] = torch.tensor([0] * 6, dtype=torch.int32)
    args["wkv"] = torch.empty((1024, 5120), dtype=torch.bfloat16)
    args["wgate"] = args["wkv"].clone()
    args["state_cache"] = torch.empty((6, 128, 2048))
    invocation = infer(args, None)
    assert tuple(invocation.outputs[0].shape) == (6, 1, 512)
    assert tuple(invocation.outputs[1].shape) == (6, 1, 8, 512)
    assert invocation.attributes["state_cache_stride_dim0"] == 128 * 2048
    args["seqused"] = None
    args["start_pos"] = None
    assert tuple(infer(args, None).outputs[0].shape) == (6, 1, 512)
    for head_dim in HEAD_DIM_VALUES:
        narrow = _metadata_case()
        narrow["wkv"] = torch.empty((head_dim, 5120), dtype=torch.bfloat16)
        narrow["wgate"] = narrow["wkv"].clone()
        narrow["norm_weight"] = torch.ones((head_dim,), dtype=torch.bfloat16)
        narrow["state_cache"] = torch.empty((4, 128, 2 * head_dim))
        assert tuple(infer(narrow, None).outputs[0].shape) == (6, head_dim)


def test_attribute_combinations_are_validated():
    with pytest.raises(ValueError, match="cache_mode=2 .* requires coff=1"):
        infer(_metadata_case(coff=2, wkv=torch.empty((1024, 5120), dtype=torch.bfloat16)), None)
    with pytest.raises(ValueError, match="cmp_ratio must be one of"):
        infer(_metadata_case(cmp_ratio=3), None)
    with pytest.raises(ValueError, match="grad_enabled must be bool"):
        infer(_metadata_case(grad_enabled=1), None)
    with pytest.raises(ValueError, match="cu_seqlens is required for \\[T,H\\] input"):
        case = _metadata_case()
        case["cu_seqlens"] = None
        infer(case, None)
    with pytest.raises(ValueError, match="cu_seqlens must be omitted for \\[B,S,H\\] input"):
        infer(_metadata_case(shape=(6, 4, 5120)), None)
    with pytest.raises(ValueError, match="must be 128 or 512"):
        case = _metadata_case()
        case["wkv"] = torch.empty((256, 5120), dtype=torch.bfloat16)
        case["wgate"] = case["wkv"].clone()
        infer(case, None)
    with pytest.raises(ValueError, match="state_block_table must have shape \\[B\\] for cache_mode=2"):
        case = _metadata_case()
        case["state_block_table"] = torch.empty((1, 2), dtype=torch.int32)
        infer(case, None)
    with pytest.raises(ValueError, match="hidden size must be in"):
        infer(_metadata_case(shape=(6, 5100)), None)
    with pytest.raises(ValueError, match="state_cache dim 0 must be at least the batch size"):
        case = _metadata_case()
        case["state_cache"] = torch.empty((1, 128, 1024))
        case["cu_seqlens"] = torch.tensor([0, 3, 6], dtype=torch.int32)
        case["seqused"] = torch.tensor([3, 3], dtype=torch.int32)
        case["start_pos"] = torch.tensor([0, 0], dtype=torch.int32)
        case["state_block_table"] = torch.empty((2,), dtype=torch.int32)
        infer(case, None)


def test_state_cache_may_only_be_strided_on_axis_zero():
    strided = torch.empty((4, 144, 1024))[:, :128, :]
    assert strided.stride(0) == 144 * 1024
    case = _metadata_case(state_cache=strided)
    assert infer(case, None).attributes["state_cache_stride_dim0"] == 144 * 1024
    transposed = torch.empty((4, 1024, 128)).transpose(1, 2)
    with pytest.raises(ValueError, match="non-contiguous on axis 0"):
        infer(_metadata_case(state_cache=transposed), None)
    with pytest.raises(ValueError, match="must be float32"):
        infer(_metadata_case(state_cache=torch.empty((4, 128, 1024), dtype=torch.bfloat16)), None)


def test_only_state_cache_may_be_non_contiguous():
    # Every other operand is bound as a flat view without a copy, so a
    # non-contiguous one is rejected with the operand named.
    with pytest.raises(ValueError, match="x must be contiguous; got shape \\(6, 5120\\) with strides"):
        infer(_metadata_case(x=torch.empty((6, 2, 5120), dtype=torch.bfloat16)[:, 0, :]), None)
    wkv = torch.empty((512, 2, 5120), dtype=torch.bfloat16)[:, 0, :]
    with pytest.raises(ValueError, match="wkv must be contiguous"):
        infer(_metadata_case(wkv=wkv, wgate=wkv), None)
    with pytest.raises(ValueError, match="norm_weight must be contiguous"):
        infer(_metadata_case(norm_weight=torch.ones((512, 2), dtype=torch.bfloat16)[:, 0]), None)
    with pytest.raises(ValueError, match="ape must be contiguous"):
        infer(_metadata_case(ape=torch.zeros((2, 1024), dtype=torch.float32)[:, ::2]), None)
    with pytest.raises(ValueError, match="cu_seqlens must be contiguous"):
        infer(_metadata_case(cu_seqlens=torch.tensor([0, 0, 6, 0], dtype=torch.int32)[::2]), None)
    # A one-element tensor is always contiguous, so the per-request controls
    # need two requests to be made strided.
    two = _metadata_case(
        cu_seqlens=torch.tensor([0, 3, 6], dtype=torch.int32),
        seqused=torch.tensor([3, 3, 3, 3], dtype=torch.int32)[::2],
        start_pos=torch.tensor([0, 0, 0, 0], dtype=torch.int32)[::2],
        state_block_table=torch.empty((2,), dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="seqused must be contiguous"):
        infer(two, None)
    two["seqused"] = torch.tensor([3, 3], dtype=torch.int32)
    with pytest.raises(ValueError, match="start_pos must be contiguous"):
        infer(two, None)
    with pytest.raises(ValueError, match="state_block_table must be contiguous"):
        infer(_metadata_case(cache_mode=1, state_block_table=torch.empty((1, 4), dtype=torch.int32)[:, ::2]), None)
    # The state cache keeps its axis-0 freedom.
    strided = torch.empty((4, 144, 1024))[:, :128, :]
    assert infer(_metadata_case(state_cache=strided), None) is not None


def _th_case(tokens, **overrides):
    case = _metadata_case(shape=(tokens, 5120), cmp_ratio=2, cache_mode=2)
    case["cu_seqlens"] = torch.tensor([0, tokens], dtype=torch.int32)
    case["seqused"] = torch.tensor([tokens], dtype=torch.int32)
    case.update(overrides)
    return case


def _plan_for(case, cmp_ratio=2, coff=1, cache_mode=2, grad_enabled=False):
    from flashinfer.catlass_dsl.models.deepseek_v4_1.compressor import kernels

    tokens = case["x"].shape[0]
    return kernels.make_plan(
        torch,
        case["x"],
        case["wkv"],
        case["wgate"],
        case["state_cache"],
        case["norm_weight"],
        None,
        case["state_block_table"],
        case["cu_seqlens"],
        case["seqused"],
        case["start_pos"],
        torch.empty((tokens, 512), dtype=torch.bfloat16),
        torch.empty((tokens, 2, 512)),
        torch.empty((tokens, 2, 512)),
        cmp_ratio=cmp_ratio,
        coff=coff,
        cache_mode=cache_mode,
        grad_enabled=grad_enabled,
    )


def test_projection_workspace_is_fixed_and_fresh_per_call():
    from flashinfer.catlass_dsl.models.deepseek_v4_1.compressor import kernels

    # The projection ring depends on the tiling and the group width only: the
    # same shape for every token count from one full wave on, so the workspace
    # does not grow with the sequence.
    rings = {}
    for tokens in (6, 300, 1024, 4096, 16384, 32768):
        plan = _plan_for(_th_case(tokens))
        m_tile, n_tile, _k_l1, _k_l0, _threads, _meta, ratio, coff, _mode = plan.constexpr[:9]
        ring_rows, stage_rows = plan.constexpr[-2:]
        spec = {buffer.name: buffer for buffer in plan.workspace}
        assert set(spec) == {"proj", "dummy_f32", "dummy_i32"}
        assert tuple(spec["proj"].shape) == (ring_rows, 1024) and spec["proj"].dtype == "float32"
        m_parts = plan.blocks // (1024 // n_tile)
        assert ring_rows == kernels._ring_rows(m_tile, m_parts, coff * ratio) and ring_rows % m_tile == 0
        assert ring_rows >= 2 * m_tile * m_parts + coff * ratio
        assert spec["proj"].nbytes == ring_rows * 1024 * 4
        assert kernels.workspace_bytes(plan.workspace) == ring_rows * 1024 * 4 + 8
        assert plan.tensors[3].shape == (ring_rows * 1024,) and plan.tensors[3].dtype == torch.float32
        assert stage_rows >= 1
        rings[tokens] = (ring_rows, plan.tensors[3])
    assert rings[6][0] < rings[1024][0]
    assert rings[1024][0] == rings[4096][0] == rings[16384][0] == rings[32768][0]
    assert rings[32768][0] * 1024 * 4 < 9 * 1024 * 1024
    # Every call allocates its own workspace; nothing is shared between plans.
    again = _plan_for(_th_case(4096))
    assert again.tensors[3] is not rings[4096][1]
    assert again.tensors[3].data_ptr() != rings[4096][1].data_ptr()
    # Wider groups and coff 2 widen the ring; the bound stays a few MiB.
    wide = torch.empty((1024, 5120), dtype=torch.bfloat16)
    for case, kwargs in (
        (_th_case(4096, cmp_ratio=128), dict(cmp_ratio=128)),
        (
            _metadata_case(
                shape=(4096, 5120),
                cmp_ratio=4,
                coff=2,
                cache_mode=1,
                state_cache=torch.empty((4, 128, 2048)),
                state_block_table=torch.empty((1, 2), dtype=torch.int32),
                wkv=wide,
                wgate=wide.clone(),
            ),
            dict(cmp_ratio=4, coff=2, cache_mode=1),
        ),
    ):
        case["cu_seqlens"] = torch.tensor([0, 4096], dtype=torch.int32)
        case["seqused"] = torch.tensor([4096], dtype=torch.int32)
        plan = _plan_for(case, **kwargs)
        ring_rows = plan.constexpr[-2]
        assert kernels.workspace_bytes(plan.workspace) == ring_rows * plan.tensors[3].numel() // ring_rows * 4 + 8
        assert kernels.workspace_bytes(plan.workspace) <= 11 * 1024 * 1024


def test_physical_storage_is_checked_on_every_call():
    # The implementation declares no capability-level physical layout (absent
    # optional operands have none); ``infer`` enforces ND on the actual call.
    case = _metadata_case()
    assert infer(case, {"x": "ND", "state_cache": "ND"}) is not None
    with pytest.raises(ValueError, match="x requires ND physical layout"):
        infer(case, {"x": "NZ"})
    with pytest.raises(ValueError, match="x requires ND physical layout"):
        infer(case, {"x": "unknown"})
    with pytest.raises(ValueError, match="state_cache requires ND physical layout"):
        infer(case, {"state_cache": "NZ"})


def test_optional_operands_are_shape_checked():
    with pytest.raises(ValueError, match="ape must have shape"):
        infer(_metadata_case(ape=torch.zeros((4, 512))), None)
    with pytest.raises(ValueError, match="seqused must have shape"):
        infer(_metadata_case(seqused=torch.zeros((2,), dtype=torch.int32)), None)
    with pytest.raises(ValueError, match="cu_seqlens must be int32"):
        infer(_metadata_case(cu_seqlens=torch.tensor([0, 6], dtype=torch.int64)), None)


def test_state_cache_declares_in_place_mutation():
    from flashinfer.operators.models.deepseek_v4_1.compressor.operator import OPERATOR

    # The public entry is the handwritten facade: its Torch declaration is the
    # single schema and names the mutated input, so torch.ops and the Python
    # entry share one mutation contract. There is no generated ``schema=``.
    assert not OPERATOR.schema
    assert OPERATOR.public_entry == "flashinfer.operators.models.deepseek_v4_1.compressor:compressor"
    declarations = OPERATOR.torch_declarations()
    assert len(declarations) == 1
    declaration = declarations[0]
    assert declaration.name == "flashinfer::compressor"
    assert "Tensor(a!) state_cache" in declaration.schema
    assert declaration.mutates_args == ("state_cache",)
    assert declaration.schema.endswith("-> (Tensor, Tensor, Tensor)")
    from flashinfer.operators.runtime import torch_declarations as registered_declarations

    names = [d.name for d in registered_declarations() if d.name.startswith("flashinfer::compressor")]
    assert names == ["flashinfer::compressor"]


def test_empty_inputs_have_empty_metadata():
    # BSH with S == 0
    bsh = _metadata_case(shape=(6, 0, 5120), cache_mode=1)
    bsh.update(
        cu_seqlens=None,
        state_block_table=torch.empty((6, 2), dtype=torch.int32),
        seqused=torch.zeros((6,), dtype=torch.int32),
        start_pos=torch.zeros((6,), dtype=torch.int32),
    )
    invocation = infer(bsh, None)
    assert tuple(invocation.outputs[0].shape) == (6, 0, 512)
    assert tuple(invocation.outputs[1].shape) == (6, 0, 2, 512)

    # BSH with B == 0
    batch0 = _metadata_case(shape=(0, 4, 5120), cache_mode=1)
    batch0.update(
        cu_seqlens=None,
        state_block_table=torch.empty((0, 2), dtype=torch.int32),
        seqused=torch.empty((0,), dtype=torch.int32),
        start_pos=torch.empty((0,), dtype=torch.int32),
    )
    invocation = infer(batch0, None)
    assert tuple(invocation.outputs[0].shape) == (0, 2, 512)
    assert tuple(invocation.outputs[1].shape) == (0, 2, 2, 512)

    # TH with T == 0 and B == 1
    th = _metadata_case(
        shape=(0, 5120),
        cu_seqlens=torch.tensor([0, 0], dtype=torch.int32),
        seqused=torch.tensor([0], dtype=torch.int32),
        start_pos=torch.tensor([0], dtype=torch.int32),
        state_block_table=torch.empty((1,), dtype=torch.int32),
    )
    invocation = infer(th, None)
    assert tuple(invocation.outputs[0].shape) == (0, 512)
    assert tuple(invocation.outputs[1].shape) == (0, 2, 512)

    # TH with T == 0 and B == 0
    th0 = _metadata_case(
        shape=(0, 5120),
        cu_seqlens=torch.tensor([0], dtype=torch.int32),
        seqused=None,
        start_pos=None,
        state_block_table=torch.empty((0,), dtype=torch.int32),
    )
    invocation = infer(th0, None)
    assert tuple(invocation.outputs[0].shape) == (0, 512)
    assert tuple(invocation.outputs[1].shape) == (0, 2, 512)


def test_coff2_prefix_group_maps_absolute_group_indices():
    # Regression: coff=2 groups at g_start > 0 must read virtual rows of the
    # absolute group, not rows relative to the segment's first group.
    ratio, d, coff = 4, 8, 2
    prefix = torch.arange(6 * 2 * d, dtype=torch.float32).reshape(6, 2 * d)
    values = torch.cat((prefix, torch.full((ratio, 2 * d), 100.0)))
    gates = torch.zeros((values.shape[0], 2 * d))
    _, _, rows = cases.compress_rows(
        values[6:],
        gates[6:],
        torch.ones(d),
        None,
        prefix,
        torch.zeros_like(prefix),
        1,
        ratio,
        coff,
    )
    assert rows.shape == (1, coff * ratio, d)
    for r in range(coff * ratio):
        j, chunk = r // 2, r % 2
        v = chunk * ratio + j  # prefix starts at group 0: segment group 0 == absolute group 1
        expected = values[v, chunk * d : (chunk + 1) * d]
        torch.testing.assert_close(rows[0, r], expected)


def test_validate_values_rejects_negative_controls_on_the_host():
    from flashinfer.operators.models.deepseek_v4_1.compressor.operator import validate_values

    validate_values(_metadata_case())
    with pytest.raises(ValueError, match="start_pos must be nonnegative"):
        validate_values(_metadata_case(start_pos=torch.tensor([-1], dtype=torch.int32)))
    with pytest.raises(ValueError, match="nondecreasing prefix"):
        validate_values(_metadata_case(cu_seqlens=torch.tensor([0, 6, 4], dtype=torch.int32)))
    with pytest.raises(ValueError, match="nondecreasing prefix"):
        validate_values(_metadata_case(cu_seqlens=torch.tensor([1, 6], dtype=torch.int32)))


def test_cpu_oracle_shapes_and_softmax():
    configuration = cases.CASE_PARAMETERS[0]
    expected = cases.golden_with_ratio(
        torch.randn((6, 5120)),
        torch.randn((512, 5120)) * 0.01,
        torch.randn((512, 5120)) * 0.01,
        torch.ones((512,)),
        configuration["cmp_ratio"],
    )
    assert tuple(expected[0].shape) == (3, 512)
    assert tuple(expected[1].shape) == (3, 2, 512)
    torch.testing.assert_close(expected[1].sum(1), torch.ones((3, 512)))
    ape = torch.randn((2, 512))
    with_ape = cases.golden_with_ratio(
        torch.randn((6, 5120)),
        torch.randn((512, 5120)) * 0.01,
        torch.randn((512, 5120)) * 0.01,
        torch.ones((512,)),
        2,
        ape=ape,
    )
    assert not torch.allclose(with_ape[1], expected[1])


def test_bf16_pooling_rounds_before_rms_norm():
    pooled = torch.linspace(-1.3, 2.7, 512).reshape(1, 512)
    weight = torch.ones(512, dtype=torch.bfloat16)
    rounded = pooled.bfloat16().float()
    expected = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    direct = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + 1e-6)
    assert not torch.equal(expected.bfloat16(), direct.bfloat16())
    torch.testing.assert_close(cases.rms_norm(pooled, weight), expected)
    # FP16 hidden states keep the FP32 pooled row, like the reference kernel.
    torch.testing.assert_close(cases.rms_norm(pooled, weight.float()), direct, atol=0, rtol=0)


def test_cpu_oracle_rms_norm_uses_full_compressed_row():
    segments = torch.stack(
        (
            torch.ones((2, 128)) * 1.0,
            torch.ones((2, 128)) * 2.0,
            torch.ones((2, 128)) * 4.0,
            torch.ones((2, 128)) * 8.0,
        ),
        dim=1,
    )
    values = segments.reshape(2, 512)
    weight = torch.rand((512,)) * 0.5 + 0.75
    normalized = cases.rms_norm(values, weight)
    row_rms = values.square().mean(-1, keepdim=True)
    expected = values * torch.rsqrt(row_rms + 1.0e-6) * weight
    torch.testing.assert_close(normalized, expected, atol=2e-6, rtol=2e-6)
    per_128 = values.reshape(2, 4, 128)
    wrong = per_128 * torch.rsqrt(per_128.square().mean(-1, keepdim=True) + 1.0e-6)
    wrong = (wrong * weight.reshape(4, 128)).reshape_as(values)
    assert not torch.allclose(normalized, wrong, atol=2e-2, rtol=2e-2)


def test_overlap_rows_pool_previous_and_current_groups():
    ratio, d = 4, 8
    generator = torch.Generator().manual_seed(7)
    tokens = 2 * ratio
    proj_kv = torch.randn((tokens, 2 * d), generator=generator)
    proj_gate = torch.randn((tokens, 2 * d), generator=generator)
    weight = torch.ones(d)
    normed, weights, values = cases.compress_rows(
        proj_kv, proj_gate, weight, None, torch.zeros((0, 2 * d)), torch.zeros((0, 2 * d)), 0, ratio, 2
    )
    assert normed.shape == (2, d) and weights.shape == (2, 2 * ratio, d)
    # The first group has no predecessor: its even rows are absent.
    assert torch.equal(weights[0, 0::2], torch.zeros_like(weights[0, 0::2]))
    assert torch.equal(values[0, 0::2], torch.zeros_like(values[0, 0::2]))
    torch.testing.assert_close(values[0, 1::2], proj_kv[:ratio, d:])
    # The second group pools the first half of the previous tokens and the
    # second half of its own tokens.
    torch.testing.assert_close(values[1, 0::2], proj_kv[:ratio, :d])
    torch.testing.assert_close(values[1, 1::2], proj_kv[ratio : 2 * ratio, d:])
    expected_scores = torch.stack((proj_gate[:ratio, :d], proj_gate[ratio : 2 * ratio, d:]), dim=1)
    torch.testing.assert_close(weights[1], torch.softmax(expected_scores.reshape(2 * ratio, d), dim=0))
    torch.testing.assert_close(weights[1].sum(0), torch.ones(d))


def test_prefix_rows_come_from_the_cache_and_gate_carries_ape():
    ratio, d = 2, 4
    generator = torch.Generator().manual_seed(11)
    cache_kv = torch.randn((1, d), generator=generator)
    cache_gate = torch.randn((1, d), generator=generator)
    ape = torch.randn((ratio, d), generator=generator)
    seg_kv = torch.randn((3, d), generator=generator)
    seg_gate = torch.randn((3, d), generator=generator)
    # start_pos=1: the first group reads position 0 from the cache and token 0.
    normed, weights, values = cases.compress_rows(
        seg_kv, seg_gate, torch.ones(d), ape, cache_kv, cache_gate, 0, ratio, 1
    )
    assert normed.shape == (2, d)
    torch.testing.assert_close(values[0, 0], cache_kv[0])
    torch.testing.assert_close(values[0, 1], seg_kv[0])
    expected_scores = torch.stack((cache_gate[0], seg_gate[0] + ape[1]))
    torch.testing.assert_close(weights[0], torch.softmax(expected_scores, dim=0))
    assert cases.cache_prefix_rows(5, 2, 1) == 1 and cases.cache_prefix_rows(5, 2, 2) == 3
    assert cases.cache_prefix_rows(1, 2, 2) == 1 and cases.cache_prefix_rows(4, 4, 1) == 0


def test_undefined_rows_are_nan_and_masked():
    configuration = next(c for c in cases.CASE_PARAMETERS if c["name"] == "decode_grad")
    _, _, expected = cases.sample(torch, None, **configuration)
    assert expected[0].shape == (7, 512) and torch.isnan(expected[0]).all(1).sum() == 2
    mask = cases.comparison_mask(0, expected[0])
    assert mask.shape == expected[0].shape and mask.all(1).sum() == 5
    plain = next(c for c in cases.CASE_PARAMETERS if c["name"] == "decode_6x5120")
    _, _, expected = cases.sample(torch, None, **plain)
    assert cases.comparison_mask(0, expected[0]).all()
    assert not cases.comparison_mask(1, expected[1]).any()


def _persisted_state(args, options, configuration):
    """The state cache after a call: new tokens persisted, everything else untouched."""
    x, wkv, wgate, _, gamma = args
    state = args[3].clone()
    ratio, coff = options["cmp_ratio"], options["coff"]
    d = gamma.shape[0]
    width = coff * d
    block_size = state.shape[1]
    lengths = configuration.get("lengths", configuration.get("seqused"))
    used = configuration.get("seqused") or lengths
    starts = configuration.get("start_pos") or (0,) * len(lengths)
    is_th = "t" in configuration
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    seq_len = configuration.get("s", 0)
    xf = x.float().reshape(-1, x.shape[-1])
    proj_kv, proj_gate = xf @ wkv.float().T, xf @ wgate.float().T
    ape = options["ape"]
    table = options["state_block_table"]
    ring = options["cache_mode"] == 2
    for b in range(len(lengths)):
        base = offsets[b] if is_th else b * seq_len
        start, count = starts[b], used[b]
        window = max(start, start + count - block_size) if ring else start
        for pos in range(window, start + count):
            token = base + (pos - start)
            blk = int(table[b]) if ring else int(table[b, pos // block_size])
            if blk == 0:
                continue
            slot = pos % block_size
            state[blk, slot, :width] = proj_kv[token]
            state[blk, slot, width:] = proj_gate[token] + ape[pos % ratio]
    return state


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("name", ("decode_cached_prefix", "mixed_2req", "bsh_6x4", "th_linear_prefix", "bsh_grad"))
def test_state_cache_is_updated_in_place(npu_runtime, name):
    torch, torch_npu = npu_runtime
    import flashinfer

    configuration = next(c for c in cases.CASE_PARAMETERS if c["name"] == name)
    args, options, _ = cases.sample(torch, torch_npu, **configuration)
    state = args[3]
    pointer = state.data_ptr()
    host = dict(options, ape=options["ape"].cpu(), state_block_table=options["state_block_table"].cpu())
    persisted = _persisted_state(
        (args[0].cpu(), args[1].cpu(), args[2].cpu(), state.cpu(), args[4].cpu()), host, configuration
    )
    flashinfer.deepseek_v4_1.compressor(*args, **dict(options, backend=BACKEND))
    torch.npu.synchronize()
    assert state.data_ptr() == pointer
    torch.testing.assert_close(state.cpu(), persisted, atol=1e-5, rtol=1e-5)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_strided_state_cache_matches_the_contiguous_call(npu_runtime):
    torch, torch_npu = npu_runtime
    import flashinfer

    configuration = next(c for c in cases.CASE_PARAMETERS if c["name"] == "decode_cached_prefix")
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    x, wkv, wgate, state, gamma = args
    initial = state.clone()
    reference = flashinfer.deepseek_v4_1.compressor(*args, **dict(options, backend=BACKEND))[0].cpu()
    blocks, block_size, cache_dim = state.shape
    padded = torch.zeros((blocks, block_size + 16, cache_dim), dtype=state.dtype, device=state.device)
    strided = padded[:, :block_size, :]
    assert strided.stride(0) == (block_size + 16) * cache_dim and not strided.is_contiguous()
    strided.copy_(initial)
    outputs = flashinfer.deepseek_v4_1.compressor(x, wkv, wgate, strided, gamma, **dict(options, backend=BACKEND))
    torch.npu.synchronize()
    torch.testing.assert_close(outputs[0].cpu(), reference, atol=0, rtol=0)
    torch.testing.assert_close(strided.cpu(), state.cpu(), atol=0, rtol=0)
    assert not padded[:, block_size:, :].any()


BATCHED_TAIL_CONFIGURATIONS = (
    # Requests whose complete groups take the batched SIMD path (D=128, cmp_ratio
    # 2: 65 groups over 16 cores is four per core) and whose last group is not
    # complete, so the trailing tokens are persisted by no batch.
    dict(
        name="th_ring_d128_tail",
        t=262,
        h=5120,
        d=128,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(131, 131),
        start_pos=(0, 0),
        ape="random",
    ),
    # Same shape with the auxiliaries: grad requests take the batched path too,
    # so their trailing tokens are persisted by the same first-core persist.
    dict(
        name="th_ring_d128_tail_grad",
        t=262,
        h=5120,
        d=128,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(131, 131),
        start_pos=(0, 0),
        ape="random",
        grad=True,
    ),
    dict(
        name="th_linear_d128_prefix_tail_fp16",
        t=262,
        h=5120,
        d=128,
        cmp_ratio=2,
        coff=1,
        cache_mode=1,
        seqused=(131, 131),
        start_pos=(2, 0),
        cached=True,
        dtype="float16",
    ),
    dict(
        name="bsh_linear_d128_tail_strided",
        b=2,
        s=131,
        h=5120,
        d=128,
        cmp_ratio=2,
        coff=1,
        cache_mode=1,
        seqused=(131, 131),
        start_pos=(0, 0),
        strided=True,
    ),
    dict(
        name="bsh_ring_d128_tail_fp16",
        b=2,
        s=131,
        h=5120,
        d=128,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(131, 131),
        start_pos=(0, 0),
        dtype="float16",
    ),
    # Waves of 1024 tokens (five for 3 x 1501). Request 1 starts at token 1501,
    # so wave 1 ends inside its group 273: row 546 is behind the last complete
    # group of that wave and outside the window of the next, and every request
    # ends in a partial group (rows 1500 of requests 1 and 2). The ring block is
    # as long as the sequence so that both rows stay inside the write window.
    dict(
        name="bsh_ring_d512_multiwave_tail",
        b=3,
        s=1501,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(1501, 1501, 1501),
        start_pos=(0, 0, 0),
        ape="random",
        block_size=1024,
    ),
    dict(
        name="bsh_linear_d512_multiwave_tail",
        b=3,
        s=1501,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        cache_mode=1,
        seqused=(1501, 1501, 1501),
        start_pos=(0, 0, 0),
        table_cols=16,
    ),
)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", BATCHED_TAIL_CONFIGURATIONS, ids=lambda c: c["name"])
def test_batched_path_persists_the_trailing_tokens(npu_runtime, configuration):
    # Regression: on the batched SIMD path only the rows of a request's complete
    # groups were written back, so the tokens of its last partial group (and,
    # across waves, the rows of the group a wave ended in) kept the cache content
    # they had before the call while every output was correct.
    torch, torch_npu = npu_runtime
    import flashinfer
    from flashinfer.operators.testing import comparison_values

    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    x, wkv, wgate, state, gamma = args
    table = options["state_block_table"]
    block_size, cols = configuration.get("block_size", 128), configuration.get("table_cols", 2)
    if block_size != 128 or cols > 2:
        # The sampled cache has 128-slot blocks and two columns per request; a
        # longer ring block, or a linear column per block of the sequence (the
        # two default columns cover the first 256 positions only).
        batch, width = configuration["b"], state.shape[2]
        state = torch.zeros((batch * cols, block_size, width), device=state.device)
        if configuration["cache_mode"] == 2:
            table = torch.arange(1, batch + 1, dtype=torch.int32, device=state.device)
        else:
            table = torch.arange(1, batch * cols + 1, dtype=torch.int32, device=state.device).reshape(batch, cols)
    padded = None
    if configuration.get("strided"):
        padded = torch.zeros(
            (state.shape[0], state.shape[1] + 16, state.shape[2]), dtype=state.dtype, device=state.device
        )
        padded[:, : state.shape[1], :].copy_(state)
        state = padded[:, : state.shape[1], :]
        assert not state.is_contiguous()
    args = (x, wkv, wgate, state, gamma)
    options = dict(options, state_block_table=table)
    host = dict(options, ape=options["ape"].cpu(), state_block_table=table.cpu())
    persisted = _persisted_state((x.cpu(), wkv.cpu(), wgate.cpu(), state.cpu(), gamma.cpu()), host, configuration)
    pointer = state.data_ptr()
    outputs = flashinfer.deepseek_v4_1.compressor(*args, **dict(options, backend=BACKEND))
    torch.npu.synchronize()
    assert state.data_ptr() == pointer
    torch.testing.assert_close(state.cpu(), persisted, atol=1e-5, rtol=1e-5)
    if padded is not None:
        assert not padded[:, 128:, :].any()
    for index, (output, golden, (atol, rtol)) in enumerate(zip(outputs, expected, cases.tolerances(configuration))):
        actual, golden = comparison_values(cases, index, output, golden)
        torch.testing.assert_close(actual, golden, atol=atol, rtol=rtol)


EMPTY_CONFIGURATIONS = (
    dict(name="empty_bsh_seq", s=0, h=5120, d=512, cmp_ratio=2, coff=1, cache_mode=1, seqused=(0, 0), start_pos=(0, 0)),
    dict(name="empty_th_tokens", t=0, h=5120, d=512, cmp_ratio=2, coff=1, cache_mode=2, seqused=(0,), start_pos=(0,)),
)


@pytest.mark.real_compile
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("ascendc", marks=pytest.mark.requires_soc("Ascend910B", "Ascend910C")),
        pytest.param(BACKEND, marks=pytest.mark.requires_soc("Ascend950")),
    ],
)
@pytest.mark.parametrize("configuration", EMPTY_CONFIGURATIONS, ids=lambda c: c["name"])
def test_empty_inputs_skip_the_kernel_and_leave_state_unchanged(npu_runtime, configuration, backend, monkeypatch):
    torch, torch_npu = npu_runtime
    import flashinfer

    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    state = args[3]
    state.fill_(7)
    before = state.cpu().clone()
    monkeypatch.setattr(flashinfer.runtime, "dispatch", lambda *a, **kw: pytest.fail("empty input reached dispatch"))
    outputs = flashinfer.deepseek_v4_1.compressor(*args, **options, backend=backend)
    torch.npu.synchronize()
    for output, reference in zip(outputs, expected, strict=True):
        assert output.shape == reference.shape
        assert output.dtype == reference.dtype
        assert output.device == state.device
        assert output.numel() == 0
    torch.testing.assert_close(state.cpu(), before, atol=0, rtol=0)


SMALL_TOKEN_CONFIGURATIONS = tuple(
    dict(
        name=f"small_t{t}_r{ratio}_start{start}_m{mode}_c{coff}",
        t=t,
        h=5120,
        d=512,
        cmp_ratio=ratio,
        coff=coff,
        cache_mode=mode,
        seqused=(t,),
        start_pos=(start,),
        **({"cached": True} if start else {}),
        **({"ape": "random"} if t % 2 else {}),
    )
    for t, ratio, start, mode, coff in (
        (1, 2, 0, 2, 1),
        (2, 2, 1, 2, 1),
        (3, 2, 0, 2, 1),
        (5, 2, 3, 1, 1),
        (7, 4, 0, 2, 1),
        (15, 2, 1, 2, 1),
        (16, 2, 0, 2, 1),
        (17, 2, 5, 2, 1),
        (31, 4, 2, 1, 2),
        (33, 2, 0, 2, 1),
    )
)

LONG_SEQUENCE_CONFIGURATIONS = (
    # Three waves of 1024 tokens plus a 512-row partial tile, odd prefix, ring wrap.
    dict(
        name="ring_T3584_start1001",
        t=3584,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(3584,),
        start_pos=(1001,),
        cached=True,
        ape="random",
    ),
    # Five waves, ring wrapping twice inside the call, chunked groups (128 rows).
    dict(
        name="ring_T5120_ratio128_start77",
        t=5120,
        h=5120,
        d=512,
        cmp_ratio=128,
        coff=1,
        cache_mode=2,
        seqused=(5120,),
        start_pos=(77,),
        cached=True,
    ),
    # Fast path across four ring laps; grad intermediates on the SIMT path.
    dict(
        name="ring_T8192_ratio4_grad",
        t=8192,
        h=5120,
        d=512,
        cmp_ratio=4,
        coff=1,
        cache_mode=2,
        seqused=(8192,),
        start_pos=(5,),
        cached=True,
        grad=True,
    ),
    # coff 2 overlap groups across waves, linear cache, two requests in a batch.
    dict(
        name="linear_bsh_B2_S2048_coff2",
        b=2,
        s=2048,
        h=5120,
        d=512,
        cmp_ratio=4,
        coff=2,
        cache_mode=1,
        seqused=(2048, 2048),
        start_pos=(0, 0),
        cached=True,
    ),
    # Mixed lengths crossing many ring boundaries with a non-aligned prefix.
    dict(
        name="ring_T6000_2req_ratio2",
        t=6000,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        cache_mode=2,
        seqused=(3000, 3000),
        start_pos=(129, 700),
        cached=True,
        ape="random",
    ),
)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", SMALL_TOKEN_CONFIGURATIONS, ids=lambda c: c["name"])
def test_small_token_counts_match_the_oracle(npu_runtime, configuration):
    # Fewer tokens than one cube tile: the kernel copies and writes only the
    # valid rows, so the host never pads x.
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("configuration", LONG_SEQUENCE_CONFIGURATIONS, ids=lambda c: c["name"])
def test_long_sequences_wrap_the_projection_ring(npu_runtime, configuration):
    # Several waves share the fixed projection ring: groups look back across
    # wave and ring boundaries, the ring wraps more than once per call.
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


# ------------------------------------------------------------------ NPUGraph ---
# The implementation declares graph_capability=capture_safe with the test below
# as evidence. It must not take ``aot_runtime`` (that fixture disables JIT).
# The test compiles/launches eagerly first, then captures the public call and
# replays it from a reset state cache.
GRAPH_CASE_NAMES = (
    "decode_6x5120",  # TH ring decode, token-aligned cmp_kv
    "mixed_2req",  # two requests at different start_pos, token-aligned
    "th_linear_two_req",  # TH linear cache, ordinary group-aligned cmp_kv
    "bsh_6x4",  # BSH, coff=2, linear cache
    "decode_grad",  # grad aux outputs (softmax_score, kv) through the graph too
)

# A linear table marks block 0 as unallocated (nothing is persisted there), so a
# single-request linear case whose table row starts at 0 would leave the cache
# untouched and say nothing about the in-place graph update. Two requests make
# the second one own blocks 2 and 3; the first still exercises the skip.
GRAPH_EXTRA_CONFIGURATIONS = (
    dict(
        name="th_linear_two_req",
        t=18,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        cache_mode=1,
        seqused=(11, 7),
        start_pos=(1, 0),
    ),
)


def _configuration(name):
    return next(c for c in (*cases.CASE_PARAMETERS, *GRAPH_EXTRA_CONFIGURATIONS) if c["name"] == name)


def _assert_replay_matches_eager(torch, run, state_cache, valid):
    """Capture one call of ``run`` eagerly first, then replay it three times
    from the initial cache; every defined output row and the in-place cache
    update must equal the eager result bit for bit.
    """
    initial = state_cache.clone()
    expected = tuple(output.clone() for output in run())
    expected_state = state_cache.clone()
    assert not torch.equal(expected_state, initial)

    state_cache.copy_(initial)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=False):
        captured = tuple(run())
    torch.npu.synchronize()
    for _ in range(3):
        state_cache.copy_(initial)
        for output in captured:
            output.zero_()
        graph.replay()
        torch.npu.synchronize()
        for actual, reference, mask in zip(captured, expected, valid):
            assert torch.equal(actual.cpu()[mask], reference.cpu()[mask])
        assert torch.equal(state_cache, expected_state)
    # The captured call leaves nothing behind that the next eager call mishandles.
    state_cache.copy_(initial)
    for actual, reference, mask in zip(run(), expected, valid):
        assert torch.equal(actual.cpu()[mask], reference.cpu()[mask])
    assert torch.equal(state_cache, expected_state)


def _valid_rows(expected):
    """Boolean mask per output of the rows the contract defines (oracle is NaN elsewhere)."""
    return tuple(~torch.isnan(reference) for reference in expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("entry", ("facade", "torch.ops"))
@torch.no_grad()
def test_graph_capture_replay_ascendc(npu_runtime, aot_runtime, entry):
    from flashinfer.runtime import current_hardware

    kernel_id = f"ascendc/deepseek_v4_1/compressor/native/{current_hardware().soc_model}"
    _check_graph_capture(npu_runtime, "decode_6x5120", entry, backend="ascendc", kernel_id=kernel_id)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("entry", ("facade", "torch.ops"))
@pytest.mark.parametrize("name", GRAPH_CASE_NAMES)
@torch.no_grad()
def test_graph_capture_replay_catlass_dsl(npu_runtime, name, entry):
    _check_graph_capture(npu_runtime, name, entry, backend=BACKEND)


def _check_graph_capture(npu_runtime, name, entry, **selectors):
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, expected = cases.sample(torch, torch_npu, **_configuration(name))
    if entry == "facade":
        attributes = dict(options, **selectors)

        def run():
            return flashinfer.deepseek_v4_1.compressor(*args, **attributes)

    else:
        from flashinfer.aclnn._ops import ensure_registered

        ensure_registered()
        attributes = {key: options[key] for key in ("cmp_ratio", "coff", "cache_mode", "grad_enabled")}
        attributes.update(selectors)
        operands = args + tuple(
            options[key] for key in ("ape", "state_block_table", "cu_seqlens", "seqused", "start_pos")
        )

        def run():
            return torch.ops.flashinfer.compressor(*operands, **attributes)

    _assert_replay_matches_eager(torch, run, args[3], _valid_rows(expected))
