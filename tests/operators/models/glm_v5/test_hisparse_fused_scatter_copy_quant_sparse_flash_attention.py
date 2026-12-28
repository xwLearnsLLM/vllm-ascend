"""Contract, dispatch and on-device checks of the HiSparse Copy-SFA operator."""

import inspect
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from flashinfer.ascendc import load_contract
from flashinfer.ascendc.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.implementation import (
    IMPLEMENTATIONS,
    NAME,
    OP_TYPE,
)
from flashinfer.operators.capability import validate_direct_operator_binding
from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention import cases
from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.interface import (
    hisparse_fused_scatter_copy_quant_sparse_flash_attention,
)
from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.operator import (
    ATTRIBUTE_NAMES,
    INPUT_NAMES,
    MUTATES_ARGS,
    OPERATOR,
    OUTPUT_NAMES,
    TORCH_SCHEMA,
    find_arguments,
    torch_declarations,
)
from tests.operators.conftest import check_public_case, public_cases

ATTRIBUTES = ("scale_value", "resident_block_null_value")
COMMON = cases.COMMON
BATCH, ROUTES, HEADS, PAGE = COMMON["batch"], COMMON["routes"], COMMON["heads"], COMMON["page"]
TOKENS = BATCH * ROUTES
SOURCE_WIDTH, RESIDENT_WIDTH, HOT_WIDTH = COMMON["source_len"] // PAGE, 3, COMMON["cache"] // PAGE
SCALE, NULL = 576**-0.5, 0


def zeros(*shape, dtype=torch.int32):
    return torch.zeros(shape, dtype=dtype, device="meta")


def on_meta(buffers):
    return {name: torch.empty_like(tensor, device="meta") for name, tensor in buffers.items()}


def arguments(buffers):
    return [buffers[name] for name in INPUT_NAMES]


def test_public_entry_keeps_the_kernel_argument_order():
    import flashinfer

    assert OPERATOR.name == NAME
    assert OPERATOR.domain == OPERATOR.model == "glm_v5"
    assert OPERATOR.op == "glm_v5." + NAME
    assert OPERATOR.public_entry == ("flashinfer.operators.models.glm_v5." + NAME + ".interface:" + NAME)
    assert OPERATOR.output_names == OUTPUT_NAMES == ("attention_out",)
    assert OPERATOR.infer is None
    assert not hasattr(flashinfer, NAME)
    assert getattr(flashinfer.glm_v5, NAME) is hisparse_fused_scatter_copy_quant_sparse_flash_attention
    assert inspect.signature(hisparse_fused_scatter_copy_quant_sparse_flash_attention) == OPERATOR.public_signature
    parameters = inspect.signature(hisparse_fused_scatter_copy_quant_sparse_flash_attention).parameters
    assert tuple(parameters) == INPUT_NAMES + ATTRIBUTES + ("query_rope",)
    assert parameters["query_rope"].default is None
    assert all(
        parameter.default is inspect.Parameter.empty and parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in list(parameters.values())[: len(INPUT_NAMES)]
    )
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in list(parameters.values())[len(INPUT_NAMES) :]
    )


def test_torch_schema_marks_only_the_hbm_cache_as_mutated():
    schema = torch._C.parse_schema("flashinfer::" + NAME + TORCH_SCHEMA)
    assert [argument.name for argument in schema.arguments[: len(INPUT_NAMES)]] == list(INPUT_NAMES)
    assert [str(argument.type) for argument in schema.arguments[: len(INPUT_NAMES)]] == ["Tensor"] * 15
    mutated = [argument for argument in schema.arguments if argument.alias_info is not None]
    assert {argument.name for argument in mutated} == set(MUTATES_ARGS) == {"hbm_kv_bytes"}
    assert all(argument.alias_info.is_write for argument in mutated)
    assert len(schema.returns) == 1 and str(schema.returns[0].type) == "Tensor"
    assert schema.arguments[15].name == "query_rope" and schema.arguments[15].default_value is None


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS, ids=lambda item: item.native.kernel_id.rsplit("/", 1)[-1])
def test_every_target_binds_the_ported_aclnn_operator(implementation):
    (declaration,) = torch_declarations()
    assert declaration.name == "flashinfer::" + NAME
    assert declaration.schema == TORCH_SCHEMA
    assert declaration.mutates_args == MUTATES_ARGS
    descriptor, recipe, _ = load_contract(implementation.native.kernel_id)
    validate_direct_operator_binding(descriptor)
    assert descriptor.kernel_id == implementation.native.kernel_id
    assert recipe.package_op_type == OP_TYPE == "HisparseFusedScatterCopyQuantSparseFlashAttention"
    assert recipe.host_entry == "aclnn" + OP_TYPE
    # The recipe names the registered tiling function (IMPL_OP_OPTILING ... .Tiling(...)).
    assert (
        recipe.tiling_host_entry
        == recipe.workspace_host_entry
        == "TilingHisparseFusedScatterCopyQuantSparseFlashAttention"
    )
    assert recipe.task_type == "aic_aiv" and recipe.tiling_mode == "host_dynamic"
    assert recipe.device_entry == NAME and recipe.workspace_bytes == "dynamic"
    assert [ref.locator.rsplit("/", 1)[-1] for ref in recipe.host_sources] == [
        NAME + "_def.cpp",
        "hisparse_infershape.cpp",
        "hisparse_tiling.cpp",
    ]
    names = [parameter.name for parameter in recipe.tensor_parameters]
    assert names == list(INPUT_NAMES + ("query_rope",) + OUTPUT_NAMES)
    assert recipe.tensor_parameters[15].optional
    assert all(recipe.tensor_parameters[i].allow_strided for i in (0, 1, 2, 3, 4, 5, 15))
    assert [parameter.role for parameter in recipe.tensor_parameters] == ["input"] * 16 + ["output"]
    assert recipe.tensor_parameters[0].dtype == recipe.tensor_parameters[16].dtype == "bfloat16"
    assert all(len(signature) == 17 for signature in recipe.dtype_signatures)
    assert [parameter.name for parameter in recipe.attributes] == list(ATTRIBUTE_NAMES)
    assert implementation.native.kernel_id in (
        "ascendc/glm_v5/" + NAME + "/native/Ascend910C",
        "ascendc/glm_v5/" + NAME + "/native/Ascend950",
    )


CASE_IDS = [f"case{index}" for index in range(len(cases.CASE_PARAMETERS))]


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS, ids=CASE_IDS)
def test_arguments_pass_the_tensors_through(configuration):
    buffers, _ = cases.make_inputs(**configuration)
    given = arguments(on_meta(buffers))
    tensors, attributes = find_arguments(*given, SCALE, NULL)
    assert all(tensor is argument for tensor, argument in zip(tensors[:-1], given))
    assert tensors[-1] is None
    assert tuple(attributes) == ATTRIBUTE_NAMES
    assert attributes["scale_value"] == SCALE and attributes["resident_block_null_value"] == NULL
    # Contiguous fixtures: the ACLNN strides are the dense pitches of the KV pages and table rows.
    assert attributes["hbm_page_stride"] == attributes["dram_page_stride"] == PAGE * 656
    assert attributes["source_table_stride"] == configuration["source_len"] // PAGE
    assert attributes["resident_table_stride"] == RESIDENT_WIDTH
    assert attributes["hot_table_stride"] == HOT_WIDTH


INVALID_BUFFERS = (
    ("query", lambda buffers: zeros(TOKENS, HEADS), "query must be rank three"),
    ("query", lambda buffers: torch.zeros(TOKENS, HEADS, 576, dtype=torch.bfloat16), "requires NPU or Meta tensors"),
    ("query", lambda buffers: zeros(TOKENS, HEADS, 512, dtype=torch.bfloat16), "query must be \\[T, H, 576\\]"),
    ("query", lambda buffers: zeros(TOKENS, 3, 576, dtype=torch.bfloat16), "query must be \\[T, H, 576\\]"),
    ("query", lambda buffers: zeros(TOKENS, HEADS, 576), "query requires BFloat16 or Half"),
    (
        "query",
        lambda buffers: torch.zeros(TOKENS, HEADS, 2 * 576, dtype=torch.bfloat16, device="meta")[:, :, :576],
        "query must be contiguous",
    ),
    ("hbm_kv_bytes", lambda buffers: zeros(BATCH * 18, PAGE, 656), "hbm_kv_bytes must be int8"),
    ("hbm_kv_bytes", lambda buffers: zeros(BATCH * 18, 100, 1, 656, dtype=torch.int8), "hbm_kv_bytes must be int8"),
    ("hbm_kv_bytes", lambda buffers: zeros(BATCH * 18, PAGE, 1, 656), "hbm_kv_bytes must be int8"),
    (
        "hbm_kv_bytes",
        lambda buffers: zeros(BATCH * 18, PAGE, 1, 700, dtype=torch.int8)[..., :656],
        "hbm_kv_bytes must be int8",
    ),
    ("dram_kv_bytes", lambda buffers: zeros(41, PAGE * 2, 1, 656, dtype=torch.int8), "same block size"),
    ("source_block_table", lambda buffers: zeros(BATCH + 1, SOURCE_WIDTH), "source_block_table must be int32"),
    (
        "resident_block_table",
        lambda buffers: zeros(BATCH, 2 * RESIDENT_WIDTH)[:, ::2],
        "resident_block_table must be int32",
    ),
    ("hot_block_table", lambda buffers: zeros(BATCH, HOT_WIDTH, dtype=torch.int64), "hot_block_table must be int32"),
    (
        "actual_seq_lengths_key",
        lambda buffers: zeros(BATCH, dtype=torch.int64),
        "actual_seq_lengths_key must be contiguous Int",
    ),
    ("is_first_fill", lambda buffers: zeros(BATCH, 1), "is_first_fill must be contiguous Int"),
    ("topk_src_ids", lambda buffers: zeros(TOKENS, 2048), "topk_src_ids must be contiguous Int"),
    ("topk_dst_slots", lambda buffers: zeros(TOKENS, 1, 2047), "topk_dst_slots must be contiguous Int"),
    ("topk_miss_counts", lambda buffers: zeros(TOKENS + 1), "topk_miss_counts must be contiguous Int"),
    ("copy_dst_slots", lambda buffers: zeros(BATCH, 1, 32767), "copy_dst_slots must be contiguous Int"),
    ("copy_counts", lambda buffers: zeros(BATCH + 1), "copy_counts must be contiguous Int"),
)


@pytest.mark.parametrize(
    ("name", "replace", "message"),
    INVALID_BUFFERS,
    ids=[f"{index}-{item[0]}" for index, item in enumerate(INVALID_BUFFERS)],
)
def test_invalid_buffers_are_rejected_before_dispatch(name, replace, message):
    buffers = on_meta(cases.make_inputs(**COMMON, kv_encoding="fp8")[0])
    buffers[name] = replace(buffers)
    with pytest.raises(ValueError, match=message):
        find_arguments(*[buffers[item] for item in INPUT_NAMES], SCALE, NULL)


def test_invalid_attributes_are_rejected_before_dispatch():
    given = arguments(on_meta(cases.make_inputs(**COMMON)[0]))
    for scale, null, message in ((float("nan"), NULL, "finite"), (SCALE, 2**31, "fit int32")):
        with pytest.raises(ValueError, match=message):
            find_arguments(*given, scale, null)


def test_registered_meta_path_returns_the_attention_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    # The fixture draws real random numbers, so, as in the find-evict test, it runs before the fake
    # mode.  The operator only accepts NPU or Meta tensors, so the fakes are made from meta tensors.
    buffers = on_meta(cases.make_inputs(**COMMON)[0])
    op = getattr(torch.ops.flashinfer, NAME)
    with FakeTensorMode() as mode:
        given = [mode.from_tensor(tensor) for tensor in arguments(buffers)]
        output = op(*given, scale_value=SCALE, resident_block_null_value=NULL)
        assert output.shape == (TOKENS, HEADS, 512) and output.dtype == torch.bfloat16
        given[0] = mode.from_tensor(zeros(TOKENS, HEADS, 512, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="query must be \\[T, H, 576\\]"):
            op(*given, scale_value=SCALE, resident_block_null_value=NULL)


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS, ids=CASE_IDS)
def test_cpu_golden_matches_the_cache_model(configuration):
    buffers, case = cases.make_inputs(**configuration)
    golden = case.golden()
    tokens, heads = case.query.shape[:2]
    assert golden.shape == (tokens, heads, 512) and golden.dtype == torch.float32
    assert torch.isfinite(golden).all() and golden.abs().max() > 0
    expected_cache = case.expected_cache()
    assert expected_cache.shape == buffers["hbm_kv_bytes"].shape and expected_cache.dtype == torch.int8
    # The copy plan only rewrites its destination rows: every byte outside the plan stays.
    changed = (expected_cache != buffers["hbm_kv_bytes"]).any(-1).view(-1)
    _, _, hot, ends, _, _, _, dst, _, _, cd, cc = case.metadata
    planned = set()
    for b in range(len(ends)):
        slots = cd[b, 0, : int(cc[b])].long()
        planned.update((hot[b, slots // case.page].long() * case.page + slots % case.page).tolist())
    assert set(changed.nonzero().flatten().tolist()) <= planned
    # Every cache hit of every query finds its original logical row in the expected cache.
    rows = expected_cache.view(-1, 656)
    for q, (b, ids) in enumerate(case.selections):
        slots = dst[q, 0, : len(ids)].long()
        hits = slots >= 0
        physical = hot[b, slots[hits] // case.page].long() * case.page + slots[hits] % case.page
        assert hits.any()
        assert torch.equal(rows[physical], cases.packed_tokens(ids[hits], b, case.seed, case.kv_encoding))


def test_cases_declare_one_output_with_tolerances():
    from flashinfer.operators.testing import case_output_count, is_void_mutation

    assert cases.TOLERANCES == ((0.008, 0.05),)
    assert not hasattr(cases, "verify_mutation")
    assert not is_void_mutation(OPERATOR, cases)
    assert case_output_count(OPERATOR, cases, cases.CASE_PARAMETERS[0]) == 1
    assert tuple(cases.parameters_for("ascendc/glm_v5/" + NAME + "/native/Ascend910C")) == tuple(
        item for item in cases.CASE_PARAMETERS if item["kv_encoding"] == "int8"
    )
    assert tuple(cases.parameters_for("ascendc/glm_v5/" + NAME + "/native/Ascend950")) == tuple(
        item for item in cases.CASE_PARAMETERS if item["kv_encoding"] == "fp8"
    )


@pytest.mark.parametrize(("arch", "limit"), [(220, 1024), (3510, 512)])
def test_union_copy_threshold(tmp_path, arch, limit):
    """Compile the production predicate for A3 and the generic A5 path."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler unavailable")
    include = Path(__file__).resolve().parents[4] / "csrc/kernels/models/glm_v5" / NAME / "op_kernel"
    source = tmp_path / "schedule.cpp"
    source.write_text(
        '#include "hisparse_schedule.h"\n'
        "using hisparse_detail::NeedsUnionCopy;\n"
        f"static_assert(!NeedsUnionCopy({limit - 1}));\n"
        f"static_assert(!NeedsUnionCopy({limit}));\n"
        f"static_assert(NeedsUnionCopy({limit + 1}));\n",
        encoding="utf-8",
    )
    flags = [f"-D__CCE_AICORE__={arch}", "-D__aicore__=constexpr"]
    if arch == 220:
        flags.append("-DVLLM_HISPARSE_COPY_SFA_A3=1")
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", *flags, "-I", str(include), str(source)], check=True)


def test_incremental_fill_flags_are_independent():
    from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.fill_flags import (
        prepare_copy_sfa_fill,
    )

    first = torch.tensor([0, 0, 0, 0, 1], dtype=torch.int32)
    offloaded = torch.tensor([0, 128, 256, 384, 384], dtype=torch.int32)
    capacity = torch.full_like(first, 256)
    out = torch.empty_like(first)
    prepare_copy_sfa_fill(first, offloaded, capacity, out=out)
    assert out.tolist() == [0, 1, 0, 0, 1]
    assert first.tolist() == [0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="must not overwrite"):
        prepare_copy_sfa_fill(first, offloaded, capacity, out=first.view(-1))


def test_split_query_meta():
    args = arguments(on_meta(cases.make_inputs(**COMMON)[0]))
    args[0], rope = args[0].split([512, 64], dim=-1)
    out = hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        *args, query_rope=rope, scale_value=SCALE, resident_block_null_value=NULL
    )
    assert out.shape == args[0].shape and out.dtype == args[0].dtype
    for invalid in [rope[..., :-1], rope.float(), rope[:1]]:
        with pytest.raises(ValueError, match="query_rope"):
            find_arguments(*args, SCALE, NULL, invalid)


@pytest.mark.parametrize(
    "soc,layout",
    [
        ("Ascend910C", "packed"),
        ("Ascend910C", "split"),
        ("Ascend950", "packed"),
        ("Ascend950", "split"),
        ("Ascend950", "fp16"),
        ("Ascend950", "rope_stride"),
        ("Ascend950", "hbm_pitch"),
        ("Ascend950", "zero_scale"),
        ("Ascend950", "fewer_cores"),
    ],
)
def test_dispatch_preserves_the_plan_and_query_views(monkeypatch, soc, layout):
    from flashinfer import runtime
    from flashinfer.operators.models.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention.operator import (
        _dispatch,
    )
    from flashinfer.runtime import runner
    from flashinfer.runtime.hardware import HardwareSignature

    given = arguments(on_meta(cases.make_inputs(**COMMON)[0]))
    if layout == "fp16":
        given[0] = given[0].half()
    rope = None
    if layout != "packed":
        given[0], rope = given[0].split([512, 64], dim=-1)
    if layout == "rope_stride":
        rope = zeros(TOKENS, HEADS, 128, dtype=rope.dtype)[..., ::2]
    if layout == "hbm_pitch":
        hbm = given[1]
        given[1] = torch.empty_strided(
            hbm.shape, (hbm.stride(0) + 32, *hbm.stride()[1:]), dtype=hbm.dtype, device=hbm.device
        )
    calls = []
    scale = 0.0 if layout == "zero_scale" else SCALE
    hardware = HardwareSignature(soc_model=soc, aicore_count=24 if layout == "fewer_cores" else 32)
    monkeypatch.setattr(runtime, "current_hardware", lambda: hardware)
    monkeypatch.setattr(runner, "run_selected", lambda kid, *values, **attrs: calls.append((kid, values, attrs)))
    _dispatch(*given, query_rope=rope, scale_value=scale, resident_block_null_value=NULL)
    [(kid, values, attrs)] = calls
    assert kid.endswith("/" + soc)
    assert all(x is y for x, y in zip(values[1:15], given[1:]))
    assert values[0].dtype == given[0].dtype and attrs["hbm_page_stride"] == given[1].stride(0)
    if soc == "Ascend950" and layout == "split":
        assert values[0] is given[0] and values[15] is rope
        assert attrs["query_head_stride"] == attrs["rope_head_stride"] == 576
        assert attrs["rope_token_stride"] == HEADS * 576
    else:
        assert values[0].shape[-1] == 576 and values[15] is None
        assert values[0].is_contiguous()
        assert attrs["query_head_stride"] == attrs["rope_head_stride"] == 0
        assert attrs["query_token_stride"] == attrs["rope_token_stride"] == 0


@pytest.mark.parametrize("configuration", public_cases(OPERATOR.op))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OPERATOR.op, configuration)


@pytest.mark.parametrize("configuration", public_cases(OPERATOR.op))
@pytest.mark.parametrize("split", [False, True], ids=["packed", "split"])
def test_numerical_acceptance_rewrites_the_hbm_cache(npu_runtime, aot_runtime, configuration, split):
    """The in-place half of the operator: the cache must equal the applied copy plan byte for byte."""
    torch, torch_npu = npu_runtime
    buffers, case = cases.make_inputs(**configuration)

    def to_npu(tensor):
        # Four-dimensional TorchNPU tensors otherwise default to NCHW, which the runtime adapter refuses.
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    hbm = to_npu(buffers["hbm_kv_bytes"])
    args = [to_npu(buffers[name]) if name != "hbm_kv_bytes" else hbm for name in INPUT_NAMES]
    rope = None
    if split:
        # Put the two parts in independent, pitched buffers so concatenation assumptions fail.
        q = torch.empty((*args[0].shape[:2], 528), device=hbm.device, dtype=args[0].dtype)
        r = torch.empty((*args[0].shape[:2], 96), device=hbm.device, dtype=args[0].dtype)
        rope = r[..., :64].copy_(args[0][..., 512:])
        args[0] = q[..., :512].copy_(args[0][..., :512])
    attention = hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        *args, query_rope=rope, scale_value=case.scale, resident_block_null_value=case.null_value
    )
    torch.npu.synchronize()
    assert torch.equal(hbm.cpu(), case.expected_cache())
    # The operator team's check_attention also bounds the relative L2 error of every query row.
    actual, golden = attention.float().cpu(), case.golden()
    relative = (actual - golden).norm(dim=2) / golden.norm(dim=2).clamp_min(1e-7)
    assert bool((relative <= 0.08).all())


@pytest.mark.parametrize("configuration", public_cases(OPERATOR.op))
def test_numerical_acceptance_accepts_padded_caches_and_tables(npu_runtime, aot_runtime, configuration):
    """The vllm-ascend tests pad every cache page and every block-table row; the port keeps that convention."""
    torch, torch_npu = npu_runtime
    buffers, case = cases.make_inputs(**configuration)

    def to_npu(tensor):
        # Four-dimensional TorchNPU tensors otherwise default to NCHW, which the runtime adapter refuses.
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    def padded(name, before, after):
        host = buffers[name]
        shape = (host.shape[0], host.shape[1] + before + after, *host.shape[2:])
        backing, data = to_npu(torch.full(shape, -77, dtype=host.dtype)), to_npu(host)
        view = backing[:, before : before + host.shape[1]]
        view.copy_(data)
        return backing, view

    # One guard row on each side of a cache page; three to five spare columns after each block-table row.
    layout = ((1, 1, 1), (2, 1, 1), (3, 0, 3), (4, 0, 4), (5, 0, 5))
    args = [to_npu(buffers[name]) for name in INPUT_NAMES]
    backings = {}
    for index, before, after in layout:
        backings[index], args[index] = padded(INPUT_NAMES[index], before, after)
    attention = hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        *args, scale_value=case.scale, resident_block_null_value=case.null_value
    )
    torch.npu.synchronize()
    for index, before, after in layout:
        backing = backings[index].cpu()
        # The HBM cache comes back with the copy plan applied; every other padded input stays as it went in.
        expected = case.expected_cache() if index == 1 else buffers[INPUT_NAMES[index]]
        assert torch.equal(backing[:, before : backing.shape[1] - after], expected)
        padding = torch.cat((backing[:, :before], backing[:, backing.shape[1] - after :]), dim=1)
        assert bool((padding == -77).all())
    actual, golden = attention.float().cpu(), case.golden()
    relative = (actual - golden).norm(dim=2) / golden.norm(dim=2).clamp_min(1e-7)
    assert bool((relative <= 0.08).all())
