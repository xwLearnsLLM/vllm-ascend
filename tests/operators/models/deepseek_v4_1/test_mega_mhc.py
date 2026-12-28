"""Numerical acceptance for deepseek_v4_1.mega_mhc against its CPU golden, and checks specific to the operator."""

import re
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

from flashinfer.npu import graph_requirements
from flashinfer.operators.models.deepseek_v4_1.mega_mhc import cases
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    InferenceSpec,
    InputSignature,
    dispatch,
    get_global_registry,
)
from tests.operators.conftest import check_public_case, public_cases

OP = "deepseek_v4_1.mega_mhc"
KERNEL_ID = "ascendc/deepseek_v4_1/mega_mhc/native/Ascend950"
OPERATOR_DIR = Path(__file__).resolve().parents[4] / "csrc/kernels/models/deepseek_v4_1/mega_mhc"


def test_mega_mhc_public_entry():
    import flashinfer
    from flashinfer.deepseek_v4_1 import mega_mhc
    from flashinfer.operators.catalog import definition

    assert mega_mhc is flashinfer.deepseek_v4_1.mega_mhc
    assert mega_mhc.__name__ == "mega_mhc"
    assert "mega_mhc" in flashinfer.deepseek_v4_1.__all__
    assert not hasattr(flashinfer.deepseek_v4_1, "mega_mhc_deep_gemm")
    assert definition(OP).public_entry == "flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator:mega_mhc"


def test_model_namespace_exposure():
    import flashinfer

    assert hasattr(flashinfer.deepseek_v4_1, "mega_mhc")
    assert not hasattr(flashinfer, "mega_mhc")
    assert not hasattr(getattr(flashinfer, "deepseek", None), "mega_mhc")


def _signature():
    # Dispatch validates the full native ABI, including the seven output buffers.
    t, h = 192, 5120
    shapes = (
        (t, h),
        (t, 4, h),
        (t, 4),
        (t, 4, 1),
        (t, 4, 4),
        (24, 4 * h),
        (3,),
        (24,),
        (h,),
        (t, 4, h),
        (t, 4, 1),
        (t, 4, 4),
        (t, h),
        (t, 4),
        (t, h),
        (t, h // 64),
    )
    bf, fp = "bfloat16", "float32"
    return InputSignature(
        OP,
        (bf, bf, fp, fp, fp, fp, fp, fp, bf, bf, fp, fp, bf, fp, "float8_e4m3fn", "int16"),
        shapes,
        physical_layouts=("ND",) * len(shapes),
        specializations=(("tensor_contract", "supported"), ("tensor_contiguity", "1" * len(shapes))),
        inference=InferenceSpec(compute_dtype=fp, accumulator_dtype=fp),
    )


def test_mega_mhc_catalog():
    descriptor = get_global_registry().get(KERNEL_ID)
    assert descriptor.op == OP
    assert descriptor.backend == Backend.ASCENDC
    assert descriptor.target_soc == "Ascend950"
    assert descriptor.compile_mode == CompileMode.AOT
    assert descriptor.source.locator == "csrc/kernels/models/deepseek_v4_1/mega_mhc/op_kernel/mega_mhc_deep_gemm.cpp"
    assert descriptor.capability.physical_layouts == ("ND",)
    # This entry describes the operator package. The public shape JIT bypasses it.
    assert graph_requirements(KERNEL_ID) == (GraphCapability.NOT_CAPTURABLE, ())


@pytest.mark.parametrize("cores", (28, 32, 36))
def test_dispatch_supported_soc(cores):
    hardware = HardwareSignature("Ascend950", cores)
    signature = _signature()
    assert dispatch(signature, hardware, backend=Backend.ASCENDC).kernel_id == KERNEL_ID
    assert dispatch(signature, hardware, kernel_id=KERNEL_ID).kernel_id == KERNEL_ID


@pytest.mark.parametrize("soc", ("Ascend910B", "Ascend910C"))
def test_dispatch_unsupported_soc(soc):
    with pytest.raises(DispatchError, match=soc):
        dispatch(_signature(), HardwareSignature(soc, 24), kernel_id=KERNEL_ID)


@pytest.mark.parametrize("index", (0, 5, 15), ids=("x", "fn", "y_sf"))
def test_unsupported_physical_layout(index):
    signature = _signature()
    layouts = list(signature.physical_layouts)
    layouts[index] = "NZ"
    with pytest.raises(DispatchError, match="NZ"):
        dispatch(
            replace(signature, physical_layouts=tuple(layouts)), HardwareSignature("Ascend950", 32), kernel_id=KERNEL_ID
        )


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


def _body(text, pattern):
    """The text matched by a group of the pattern, without comments."""
    match = re.search(pattern, text, re.S)
    assert match, pattern
    return re.sub(r"//[^\n]*", "", match.group(1))


def _number(text):
    text = text.strip()
    if text in ("true", "false"):
        return int(text == "true")
    return int(text.rstrip("uU"), 0)


def _array(text, name):
    """The integer literals of one array of the variant table."""
    return [_number(item) for item in _body(text, r"\b" + name + r"\[\]\s*=\s*\{(.*?)\};").split(",")]


def _expected_lanes(cores, hidden, tokens):
    """The Cube cores per K split that the plan chooses for a token count: nine on 36 cores; two up
    to 96 tokens on 28 and 32 cores; seven on 28 cores at 129..224 tokens; eight on 32 cores where the H tiles are not
    a multiple of eight and the shorter main loop of four splits pays off; four otherwise.
    """
    if cores == 36:
        return 9
    if tokens <= 96:
        return 2
    if cores == 28 and 129 <= tokens <= 224:
        return 7
    if cores == 32:
        tiles, blocks = hidden // 128, (tokens + 31) // 32
        eight = ((blocks + 7) // 8) * (tiles // 4)
        four = ((blocks + 3) // 4) * ((tiles + 7) // 8)
        if tiles % 8 != 0 and 768 <= tokens <= 2304 and eight * 100 <= four * 93:
            return 8
    return 4


def test_variant_table_and_tiling_key_agree():
    """The compiled variants fit in the tiling key, and the token counts of every Cube core count
    and hidden size map onto the variants of that Cube core count and hidden size.
    """
    variants = (OPERATOR_DIR / "op_host/arch35/mega_mhc_deep_gemm_variants.h").read_text(encoding="utf-8")
    key = (OPERATOR_DIR / "op_kernel/arch35/mega_mhc_deep_gemm_tiling_key.h").read_text(encoding="utf-8")
    core_counts = _array(variants, "kAicCoresList")
    hidden_sizes = _array(variants, "kHiddenSizes")
    max_tokens = _number(_body(variants, r"\bkMaxTokens\s*=\s*([^;]*);"))
    entries = [
        tuple(_number(field) for field in re.findall(r"\{([^{}]*)\}", body)[0].split(","))
        for body in _body(variants, r"\bkKernelVariants\[\]\s*=\s*\{(.*?)\};").split("\n")
        if body.strip()
    ]
    run_first = _array(variants, "kTokenRunFirst")
    run_variant = _array(variants, "kTokenRunVariant")
    offsets = _array(variants, "kTokenRunOffsets")
    assert core_counts == [28, 32, 36]
    assert hidden_sizes == list(range(2048, 7168 + 1, 512))
    assert max_tokens == 8192
    first_wide = _number(_body(variants, r"\bkFirstWideTailVariant\s*=\s*([^;]*);"))
    assert first_wide == 414
    assert len(entries) == 439
    assert [entry[0] for entry in entries] == [28] * 128 + [32] * 122 + [36] * 164 + [32] * 23 + [28] * 2
    assert sum(row[1] == 5120 for row in entries) == 95
    assert "ASCENDC_TPL_9_BW" in key and key.count("ASCENDC_TPL_UI_RANGE, 1, 0, 438") == 2
    assert len(entries) <= 512
    assert sum(row[0] == 36 and row[1] != 5120 and row[8] for row in entries) == 51
    capacities = [0] * len(entries)
    assert len(run_first) == len(run_variant) == offsets[-1]
    assert len(offsets) == len(core_counts) * len(hidden_sizes) + 1 and offsets[0] == 0

    groups = [(cores, hidden) for cores in core_counts for hidden in hidden_sizes]
    used = set()
    for group, (cores, hidden) in enumerate(groups):
        first = run_first[offsets[group] : offsets[group + 1]]
        variant = run_variant[offsets[group] : offsets[group + 1]]
        # The runs start at token count 1, do not overlap and end at the largest token count
        assert first[0] == 1 and first == sorted(set(first)) and first[-1] <= max_tokens, (cores, hidden)
        for position, index in enumerate(variant):
            # A run ends one token count before the next run begins, the last run at the largest token count
            last = first[position + 1] - 1 if position + 1 < len(first) else max_tokens
            # A run points to a variant of its own Cube core count and hidden size
            assert index < len(entries) and entries[index][:2] == (cores, hidden), (
                cores,
                hidden,
                index,
            )
            # The Cube cores of one K split follow the rules of the plan
            assert entries[index][2] == _expected_lanes(cores, hidden, first[position])
            assert last < first[position] or _expected_lanes(cores, hidden, last) == entries[index][2], (
                cores,
                hidden,
                last,
            )
            # The x loads allocate in the L2 cache up to 384 tokens: the rule of the plan
            assert entries[index][11] == (0 if last <= 384 else 4)
            # A compact key must reserve enough coefficients for its busiest lane.
            lanes, block = entries[index][2], entries[index][6]
            capacity = lanes * 256
            wave = 2 * cores * (16 if capacity >= 32 * cores else 8)
            chunk = capacity // wave * wave
            for tokens in range(first[position], last + 1):
                stages = (min(tokens, chunk) + lanes * block - 1) // (lanes * block)
                capacities[index] = max(capacities[index], stages)
                assert (index == 437) == (cores == 28 and hidden == 3072 and tokens == 128)
                assert (index == 438) == (cores == 28 and hidden == 6144 and tokens in (192, 224))
                if index == 437:
                    assert entries[index][2:] == (4, 1024, 16, True, 32, 1, True, 64, 0, 0)
                if index == 438:
                    assert entries[index][2:] == (7, 1536, 16, False, 32, 1, True, 64, 0, 0)
                short_full_28 = (
                    cores == 28
                    and tokens % block == 0
                    and (
                        (hidden == 3072 and (tokens <= 96 or tokens == 128))
                        or (hidden == 6144 and tokens in (192, 224))
                        or (hidden == 2048 and tokens in (128, 256))
                        or (hidden in (2048, 7168) and tokens in (160, 192, 224))
                    )
                )
                full_m16 = (hidden == 2560 and tokens in (176, 192)) or (
                    hidden in (2048, 6144, 7168) and tokens in (160, 176, 192)
                )
                full_m32 = hidden in (3072, 4096, 6144, 7168) and tokens in (224, 256)
                short_full_32 = cores == 32 and (full_m16 or full_m32)
                if short_full_32:
                    assert (lanes, block, stages) == ((4, 16, 3) if full_m16 else (4, 32, 2))
                short_full_36 = cores == 36 and tokens <= 384 and tokens % block == 0
                wide_tail = cores == 32 and hidden in (4096, 6144, 7168) and 257 <= tokens <= 895 and tokens % 32 != 0
                assert (first_wide <= index < 431) == wide_tail, (cores, hidden, tokens, index)
                assert (index == 431) == (cores == 32 and hidden == 6144 and tokens in (224, 256))
                assert (index == 432) == (cores == 32 and hidden == 7168 and tokens in (224, 256))
                assert (433 <= index <= 435) == (cores == 32 and hidden in (2048, 6144, 7168) and full_m16)
                short_tail = cores == 32 and hidden == 2048 and 161 <= tokens <= 191 and tokens != 176
                assert (index == 436) == short_tail
                if short_tail:
                    assert entries[index][2:9] == (4, 1024, 16, True, 16, 3, False)
                if 431 <= index <= 435:
                    assert entries[index][3:6] == (max(1024, hidden // 4), 16, full_m16)
                if wide_tail:
                    assert (lanes, block, entries[index][3], entries[index][4]) == (4, 32, hidden // 4, 16)
                    assert entries[index][10] == (0 if tokens * hidden <= 5 * 1024 * 1024 else 4)
                if hidden == 5120 or short_full_28 or short_full_32 or short_full_36 or wide_tail or short_tail:
                    assert entries[index][7:9] == (stages, tokens % block == 0)
                else:
                    assert not entries[index][8]
            used.add(index)
    assert capacities == [entry[7] for entry in entries]
    assert used == set(range(len(entries)))


@pytest.mark.requires_soc("Ascend950")
def test_sinkhorn_iterations_are_an_attribute(npu_runtime):
    """The number of Sinkhorn iterations is passed through to the kernel: with one iteration the
    combination coefficients differ clearly from those of twenty iterations.
    """
    import flashinfer

    torch, torch_npu = npu_runtime
    args, _, expected = cases.sample(torch, torch_npu, t=96, h=5120, sinkhorn_iters=20)
    _, _, expected_once = cases.sample(torch, torch_npu, t=96, h=5120, sinkhorn_iters=1)
    once = flashinfer.deepseek_v4_1.mega_mhc(*args, sinkhorn_iters=1)
    twenty = flashinfer.deepseek_v4_1.mega_mhc(*args, sinkhorn_iters=20)
    once_coefficients = once[2].float().cpu().double()
    twenty_coefficients = twenty[2].float().cpu().double()
    atol, rtol = cases.TOLERANCES[2]
    torch.testing.assert_close(once_coefficients, expected_once[2].double(), atol=atol, rtol=rtol)
    # The sample separates the two iteration counts, and the coefficients move on the device by
    # about as much as in the reference
    reference_change = float((expected_once[2].double() - expected[2].double()).abs().max())
    assert reference_change > 0.01
    assert float((once_coefficients - twenty_coefficients).abs().max()) >= 0.5 * reference_change
    # The other outputs do not depend on the number of iterations; two launches do not have to
    # agree bit for bit, because single elements of the BF16 outputs were seen to differ by one
    # step between launches.
    for index, (atol, rtol) in enumerate(cases.TOLERANCES):
        if index != 2:
            torch.testing.assert_close(
                once[index].float().cpu().double(),
                expected[index].double(),
                atol=atol,
                rtol=rtol,
            )


def _inputs(torch, tokens, hidden):
    generator = torch.Generator().manual_seed(20261208 + tokens + hidden)
    return (
        torch.randn((tokens, hidden), generator=generator).to(torch.bfloat16),
        torch.randn((tokens, 4, hidden), generator=generator).to(torch.bfloat16),
        torch.rand((tokens, 4), generator=generator),
        torch.rand((tokens, 4, 1), generator=generator),
        torch.rand((tokens, 4, 4), generator=generator),
        torch.rand((24, 4 * hidden), generator=generator),
        torch.rand((3,), generator=generator),
        torch.rand((24,), generator=generator),
        torch.randn((hidden,), generator=generator).to(torch.bfloat16),
    )


@pytest.mark.parametrize(
    "tokens, hidden, message",
    [
        (8193, 5120, "at most 8192"),
        (9000, 5120, "at most 8192"),
        (96, 1536, "H must be a multiple of 512 from 2048 to 7168"),
        (96, 7680, "H must be a multiple of 512 from 2048 to 7168"),
        (96, 5248, "H must be a multiple of 512 from 2048 to 7168"),
        (96, 1088, "H must be a multiple of 512 from 2048 to 7168"),
    ],
)
@pytest.mark.requires_soc("Ascend950")
def test_shapes_outside_the_range_are_rejected(npu_runtime, tokens, hidden, message):
    """Shapes that were not compiled raise before the kernel runs."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args = tuple(tensor.npu() for tensor in _inputs(torch, tokens, hidden))
    with pytest.raises(ValueError, match=message):
        flashinfer.deepseek_v4_1.mega_mhc(*args)
    torch.npu.synchronize()


@pytest.mark.requires_soc("Ascend950")
def test_wrong_dtype_and_shape_are_rejected(npu_runtime):
    import flashinfer

    torch, torch_npu = npu_runtime
    args = [tensor.npu() for tensor in _inputs(torch, 33, 5120)]
    args[0] = args[0].float()
    with pytest.raises(ValueError, match="x requires bfloat16 dtype"):
        flashinfer.deepseek_v4_1.mega_mhc(*args)
    args = [tensor.npu() for tensor in _inputs(torch, 33, 5120)]
    args[1] = args[1][:, :3]
    with pytest.raises(ValueError, match="residual requires shape"):
        flashinfer.deepseek_v4_1.mega_mhc(*args)
    torch.npu.synchronize()


OUTPUT_NAMES = (
    "new_residual",
    "new_post_mix",
    "new_comb_res_mix",
    "y",
    "new_previous_mix",
    "y_fp8",
    "y_sf",
)


def same_bytes(one, other):
    """Bitwise equality; torch_npu cannot compare FP8 tensors, so they are viewed as bytes."""
    import torch

    if one.dtype == torch.float8_e4m3fn:
        one, other = one.view(torch.uint8), other.view(torch.uint8)
    return torch.equal(one, other)


def _require_shape_jit():
    # A missing compiler must not turn the JIT stream test into a second AOT run.
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import shape_jit

    shape_jit._extension()


def _assert_seven_outputs(torch, actual, expected):
    assert len(actual) == len(expected) == len(OUTPUT_NAMES)
    for name, result, reference in zip(OUTPUT_NAMES, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype, name
        assert torch.equal(result.cpu().view(torch.uint8), reference.cpu().view(torch.uint8)), name


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.filterwarnings("error:mega_mhc uses the operator package:RuntimeWarning")
@pytest.mark.parametrize("route", ("jit", "aot"))
def test_nondefault_stream(npu_runtime, aot_runtime, monkeypatch, route):
    from flashinfer.deepseek_v4_1 import mega_mhc

    torch, torch_npu = npu_runtime
    if route == "jit":
        monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE")
        _require_shape_jit()
    args, _, _ = cases.sample(torch, torch_npu, t=192, h=5120)
    expected = mega_mhc(*args)
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        # Produce an input and consume a result on the same non-default stream.
        x = args[0].clone()
        actual = mega_mhc(x, *args[1:])
        downstream = actual[3].float() + 1
    stream.synchronize()
    _assert_seven_outputs(torch, actual, expected)
    assert torch.equal(downstream.cpu(), expected[3].cpu().float() + 1)


def _capture_mega_mhc(torch, args):
    from flashinfer.deepseek_v4_1 import mega_mhc

    _require_shape_jit()
    expected = mega_mhc(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
        captured = mega_mhc(*args)
    return graph, captured, expected


def _check_replay(torch, graph, captured, expected):
    for output in captured:
        output.view(torch.uint8).zero_()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    _assert_seven_outputs(torch, captured, expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_capture_replay_matches_eager(npu_runtime, monkeypatch):
    torch, torch_npu = npu_runtime
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    args, _, _ = cases.sample(torch, torch_npu, t=96, h=5120)
    graph, captured, expected = _capture_mega_mhc(torch, args)
    _check_replay(torch, graph, captured, expected)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_graph_replay_updated_inputs(npu_runtime, monkeypatch):
    from flashinfer.deepseek_v4_1 import mega_mhc

    torch, torch_npu = npu_runtime
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    args, _, _ = cases.sample(torch, torch_npu, t=192, h=5120)
    graph, captured, original = _capture_mega_mhc(torch, args)
    _check_replay(torch, graph, captured, original)
    # Preserve the captured addresses. A replay must read the new values.
    args[0].zero_()
    updated = mega_mhc(*args)
    torch.npu.synchronize()
    assert not torch.equal(original[3], updated[3])
    _check_replay(torch, graph, captured, updated)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "tokens, hidden, y_sf_layout",
    (
        (1, 5120, "row"),
        (7, 5120, "row"),
        (15, 5120, "row"),
        (16, 5120, "row"),
        (17, 5120, "row"),
        (31, 5120, "row"),
        (32, 5120, "row"),
        (33, 5120, "row"),
        (64, 5120, "row"),
        (65, 5120, "row"),
        (80, 5120, "row"),
        (81, 5120, "row"),
        (95, 5120, "row"),
        (96, 5120, "row"),
        (96, 7168, "row"),
        (97, 5120, "row"),
        (127, 5120, "row"),
        (127, 3072, "row"),
        (128, 3072, "row"),
        (129, 3072, "row"),
        (128, 5120, "row"),
        (129, 5120, "row"),
        (159, 5120, "row"),
        (191, 5120, "row"),
        (193, 5120, "row"),
        (224, 5120, "row"),
        (225, 5120, "row"),
        (255, 5120, "row"),
        (257, 5120, "row"),
        (271, 5120, "row"),
        (272, 5120, "row"),
        (273, 5120, "row"),
        (383, 5120, "row"),
        (384, 5120, "row"),
        (385, 5120, "row"),
        (511, 5120, "row"),
        (192, 4096, "row"),
        (160, 2048, "row"),
        (161, 2048, "row"),
        (175, 2048, "row"),
        (176, 2048, "row"),
        (177, 2048, "row"),
        (191, 2048, "row"),
        (192, 2048, "row"),
        (160, 6144, "row"),
        (176, 6144, "row"),
        (191, 6144, "row"),
        (192, 6144, "row"),
        (193, 6144, "row"),
        (223, 6144, "row"),
        (224, 6144, "row"),
        (225, 6144, "row"),
        (256, 6144, "row"),
        (160, 7168, "row"),
        (176, 7168, "row"),
        (192, 7168, "row"),
        (224, 7168, "row"),
        (256, 7168, "row"),
        (256, 3072, "row"),
        (192, 5120, "row"),
        (256, 5120, "row"),
        (257, 3072, "row"),
        (271, 4096, "row"),
        (511, 6144, "row"),
        (527, 7168, "row"),
        (732, 7168, "row"),
        (853, 6144, "row"),
        (854, 6144, "row"),
        (895, 4096, "row"),
        (512, 5120, "row"),
        (192, 4608, "row"),
        # Nine lanes on 36 cores. Exercise Mix placement, FN double buffering and the last block drain.
        (288, 5120, "row"),
        (289, 5120, "row"),
        (448, 5120, "row"),
        (449, 5120, "row"),
        (576, 5120, "row"),
        (577, 5120, "row"),
        (639, 5120, "row"),
        (640, 5120, "row"),
        (641, 5120, "row"),
        (864, 5120, "row"),
        (865, 5120, "row"),
        (1151, 5120, "row"),
        (1152, 5120, "row"),
        (700, 2560, "row"),
        (768, 5120, "row"),
        (769, 5120, "row"),
        (896, 5120, "row"),
        (897, 5120, "row"),
        (1024, 5120, "row"),
        (1025, 5120, "row"),
        (1026, 5120, "row"),
        (1027, 5120, "row"),
        (1039, 5120, "row"),
        (1040, 5120, "row"),
        (1041, 5120, "row"),
        (1055, 5120, "row"),
        (1056, 5120, "row"),
        (1057, 5120, "row"),
        (1071, 5120, "row"),
        (1089, 5120, "row"),
        (1153, 5120, "row"),
        (1167, 5120, "row"),
        (1215, 5120, "row"),
        (1216, 5120, "row"),
        (1217, 5120, "row"),
        (1279, 5120, "row"),
        (1280, 5120, "row"),
        (1281, 5120, "row"),
        (1295, 5120, "row"),
        (1420, 5120, "row"),
        (1439, 5120, "row"),
        (1440, 5120, "row"),
        (1441, 5120, "row"),
        (1535, 5120, "row"),
        (1537, 5120, "row"),
        (1793, 5120, "row"),
        (2047, 5120, "row"),
        (2049, 5120, "row"),
        (2063, 5120, "row"),
        (2079, 5120, "row"),
        (2081, 5120, "row"),
        (2175, 5120, "row"),
        (2239, 5120, "row"),
        (2240, 5120, "row"),
        (2241, 5120, "row"),
        (2303, 5120, "row"),
        (2304, 5120, "row"),
        (2305, 5120, "row"),
        (2319, 5120, "row"),
        (2559, 5120, "row"),
        (2815, 5120, "row"),
        (3071, 5120, "row"),
        (3073, 5120, "row"),
        (3074, 5120, "row"),
        (3087, 5120, "row"),
        # On 32 cores, check both sides of the JIT output cache transition and a full M block.
        (3968, 5120, "row"),
        (3969, 5120, "row"),
        (4000, 5120, "row"),
        (4095, 5120, "row"),
        (1536, 6656, "row"),
        (2048, 5120, "row"),
    ),
)
def test_kernel_compiled_at_run_time_matches_the_operator_package(
    npu_runtime, aot_runtime, monkeypatch, tokens, hidden, y_sf_layout
):
    """The default path compiles the kernel for the shape; its outputs are those of the package.

    The shapes cover the two-lane grouping of small batches and the eight-lane grouping of the hidden
    sizes that are not multiples of 1024. The test is skipped on a machine without the tool chain.
    """
    from flashinfer import deepseek_v4_1
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import shape_jit

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=tokens, h=hidden, y_sf_layout=y_sf_layout)
    try:
        shape_jit._extension()
    except shape_jit.ShapeJitUnavailable as error:
        pytest.skip(str(error))
    plan = shape_jit._extension().describe(args[0], tokens, hidden)
    assert plan["lanes_per_split"] == _expected_lanes(plan["cube_cores"], hidden, tokens)
    if plan["cube_cores"] == 36:
        assert plan["fn_window"] == (hidden == 5120 and 640 <= tokens <= 768)
    else:
        assert "fn_window" not in plan
    # The Torch entries of the framework are registered on demand
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    # The fixture has switched the run-time compiler off: this is the operator package
    package = deepseek_v4_1.mega_mhc(*args, **options)
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE")
    compiled = deepseek_v4_1.mega_mhc(*args, **options)
    torch.npu.synchronize()
    via_torch = torch.ops.flashinfer.mega_mhc(*args, **options)
    for name, one, other in zip(OUTPUT_NAMES, package, via_torch, strict=True):
        assert same_bytes(one, other), name + " through the Torch entry"
    for name, one, other in zip(OUTPUT_NAMES, package, compiled, strict=True):
        assert same_bytes(one, other), name
    # The out variant of the Torch entry writes into the tensors the caller gives it
    outputs = tuple(torch.empty_like(tensor) for tensor in package)
    out_args = dict(zip(OUTPUT_NAMES, outputs, strict=True))
    out_args["y_fp8_out"] = out_args.pop("y_fp8")
    torch.ops.flashinfer.mega_mhc_out(*args, **options, **out_args, y_fp8=True)
    torch.npu.synchronize()
    for name, one, other in zip(OUTPUT_NAMES, package, outputs, strict=True):
        assert same_bytes(one, other), name


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens", (160, 161, 176, 192))
def test_post_coefficients_across_hidden_tiles(npu_runtime, aot_runtime, tokens):
    """Each resident block and Post MAD must keep its own coefficients across all H tiles."""
    import flashinfer

    torch, _ = npu_runtime
    args = _inputs(torch, tokens, 5120)
    x, residual, _, post, comb = args[:5]
    # Integer products and sums below 256 are exact in BF16. Differentiate every
    # token, including a partial last group, without relying on a tolerance.
    x.fill_(1)
    residual.copy_(torch.arange(1, 5).view(1, 4, 1))
    post.copy_(torch.arange(tokens).view(tokens, 1, 1))
    comb.copy_(torch.eye(4))
    expected = residual + post
    result = flashinfer.deepseek_v4_1.mega_mhc(*(tensor.npu() for tensor in args))
    torch.testing.assert_close(result[0].cpu(), expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.requires_soc("Ascend950")
def test_operator_package_is_used_when_the_tool_chain_is_missing(npu_runtime, aot_runtime, tmp_path, monkeypatch):
    """Without the tool chain of the run-time compiler the entry uses the package and says so once."""
    from flashinfer import deepseek_v4_1
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import shape_jit
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc import operator

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    # A CANN directory without the compiler: the tool chain is looked for again and found missing
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.setattr(shape_jit, "_loaded_extension", None)
    monkeypatch.setattr(operator, "_warned_package", False)
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE")
    with pytest.warns(RuntimeWarning, match="mega_mhc uses the operator package"):
        first = deepseek_v4_1.mega_mhc(*args, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        second = deepseek_v4_1.mega_mhc(*args, **options)  # reported once
    torch.npu.synchronize()
    assert all(same_bytes(a, b) for a, b in zip(first, second))


@pytest.mark.requires_soc("Ascend950")
def test_rmsnorm_scale_is_an_attribute(npu_runtime):
    """The scale reaches the kernel: with another value y changes accordingly and nothing else does."""
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    twice = dict(options, rmsnorm_scale=2.0)
    _, _, expected_twice = cases.sample(torch, torch_npu, t=33, h=5120, rmsnorm_scale=2.0)
    once = flashinfer.deepseek_v4_1.mega_mhc(*args, **options)
    scaled = flashinfer.deepseek_v4_1.mega_mhc(*args, **twice)
    torch.npu.synchronize()
    atol, rtol = cases.TOLERANCES[3]
    torch.testing.assert_close(
        scaled[3].float().cpu().double(),
        expected_twice[3].double(),
        atol=atol,
        rtol=rtol,
    )
    for index in (0, 1, 2, 4):
        assert same_bytes(once[index], scaled[index]), OUTPUT_NAMES[index]
    ratio = scaled[3].float() / once[3].float()
    assert float(ratio.min()) > 1.9 and float(ratio.max()) < 2.1


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "tokens, hidden, y_sf_layout",
    (
        (33, 5120, "row"),
        (33, 5120, "col"),
        (96, 7168, "row"),
        (2, 4096, "col"),
        (189, 5120, "row"),
        (192, 5120, "col"),
        (256, 5120, "row"),
        (257, 5120, "col"),
        (319, 5120, "row"),
        (383, 5120, "col"),
        (271, 4096, "col"),
        (527, 6144, "row"),
        (895, 7168, "col"),
        (1025, 5120, "col"),
        (1026, 5120, "col"),
        (1027, 5120, "col"),
        (1039, 5120, "row"),
        (1040, 5120, "col"),
        (1041, 5120, "col"),
        (1057, 5120, "col"),
        (1167, 5120, "col"),
        (1215, 5120, "col"),
        (1279, 5120, "col"),
        (1281, 5120, "col"),
        (2047, 5120, "col"),
        (2049, 5120, "col"),
        (2239, 5120, "col"),
        (2303, 5120, "col"),
        (2305, 5120, "col"),
        (2815, 5120, "col"),
        (3073, 5120, "col"),
        (3087, 5120, "col"),
    ),
)
def test_fp8_output_and_scale_factors(npu_runtime, tokens, hidden, y_sf_layout):
    """y_fp8 is the FP8 quantization of y per 32 elements and y_sf holds its scale exponents: both are
    exactly the quantization of the device's own y, and they follow the reference.
    """
    import flashinfer
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import shape_jit

    torch, torch_npu = npu_runtime
    if y_sf_layout == "col":
        # The operator package does not have the column-major layout; it is compiled at run time
        try:
            shape_jit._extension()
        except shape_jit.ShapeJitUnavailable as error:
            pytest.skip(str(error))
    args, options, expected = cases.sample(torch, torch_npu, t=tokens, h=hidden, y_sf_layout=y_sf_layout)
    outputs = flashinfer.deepseek_v4_1.mega_mhc(*args, **options)
    torch.npu.synchronize()
    assert outputs[5].dtype == torch.float8_e4m3fn and outputs[6].dtype == torch.int16
    assert tuple(outputs[5].shape) == (tokens, hidden)
    assert tuple(outputs[6].shape) == (tokens, hidden // 64)
    if y_sf_layout == "col":
        # The strides of y_gemm_sf in DeepGEMM-Ascend, on a storage of 4 * ceil(T / 4) rows
        assert outputs[6].stride() == (1, (tokens + 3) // 4 * 4)
        assert outputs[6].untyped_storage().nbytes() >= (tokens + 3) // 4 * 4 * (hidden // 64) * 2
    else:
        assert outputs[6].is_contiguous()
    y_fp8, y_sf = cases.quantize_fp8(torch, outputs[3].cpu(), y_sf_layout)
    assert same_bytes(outputs[5].cpu().view(torch.uint8), y_fp8.view(torch.uint8)), "y_fp8"
    assert same_bytes(outputs[6].cpu(), y_sf), "y_sf"
    # Against the reference, which quantizes its own y: the exponents agree within one step and the
    # FP8 values follow them
    # A packed int16 contains two independent UE8M0 exponents.
    actual_sf = outputs[6].cpu().contiguous().view(torch.uint8).int()
    expected_sf = expected[6].contiguous().view(torch.uint8).int()
    torch.testing.assert_close(actual_sf, expected_sf, atol=1, rtol=0)
    actual = outputs[5].cpu()[:tokens].float()
    reference = expected[5].float()
    relative = float((actual - reference).square().sum() / reference.square().sum().clamp_min(1e-30))
    assert relative < 1e-4, relative


@pytest.mark.requires_soc("Ascend950")
def test_wrong_scale_factor_layout_is_rejected(npu_runtime):
    import flashinfer

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    with pytest.raises(ValueError, match="y_sf_layout must be one of 'row', 'col'"):
        flashinfer.deepseek_v4_1.mega_mhc(*args, **dict(options, y_sf_layout="diagonal"))
    with pytest.raises(ValueError, match="rmsnorm_scale must be a finite number"):
        flashinfer.deepseek_v4_1.mega_mhc(*args, **dict(options, rmsnorm_scale=float("nan")))
    with pytest.raises(ValueError, match="y_bf16 must be True or False"):
        flashinfer.deepseek_v4_1.mega_mhc(*args, **dict(options, y_bf16=1))


@pytest.mark.requires_soc("Ascend950")
def test_fp8_only_skips_the_final_store_of_y(npu_runtime):
    """With y_bf16=False the kernel skips its final store of y; the other six outputs are those of the
    call that stores y. The main loop still writes the mixed new residual into y, the buffer from which
    the final normalization reads, so y does not hold the output afterwards.
    """
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    stored = deepseek_v4_1.mega_mhc(*args, **options)
    torch.npu.synchronize()
    outputs = [torch.empty_like(tensor) for tensor in stored]
    deepseek_v4_1.mega_mhc(*args, **dict(options, y_bf16=False), out=tuple(outputs))
    torch.npu.synchronize()
    for index in (5, 6):
        assert same_bytes(outputs[index], stored[index]), OUTPUT_NAMES[index]
    for index in (0, 1, 2, 4):
        assert same_bytes(outputs[index], stored[index]), OUTPUT_NAMES[index]
    assert not same_bytes(outputs[3], stored[3]), "y holds the normalized output"


@pytest.mark.requires_soc("Ascend950")
def test_fp8_only_needs_the_kernel_compiled_at_run_time(npu_runtime, aot_runtime):
    """The operator package always stores y: asking it for y_bf16=False is refused."""
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    # The fixture has switched the run-time compiler off: only the package would remain
    with pytest.raises(ValueError, match="always stores y as BF16"):
        deepseek_v4_1.mega_mhc(*args, **dict(options, y_bf16=False))


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dynamic", (False, True))
def test_public_entry_under_torch_compile(npu_runtime, monkeypatch, dynamic):
    """A Torch compiler cannot trace the kernel compiled at run time. While it traces, the entry gives it
    the Torch registration of the operator instead; the compiled graph returns what the eager call returns.
    """
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE", raising=False)
    args, options, _ = cases.sample(torch, torch_npu, t=192, h=5120)
    eager = deepseek_v4_1.mega_mhc(*args, **options)
    torch.npu.synchronize()

    def forward(*inputs):
        return deepseek_v4_1.mega_mhc(*inputs)

    outputs = torch.compile(forward, backend="eager", fullgraph=True, dynamic=dynamic)(*args)
    torch.npu.synchronize()
    for name, one, other in zip(OUTPUT_NAMES, outputs, eager, strict=True):
        assert same_bytes(one, other), name


@pytest.mark.requires_soc("Ascend950")
def test_fp8_output_can_be_turned_off(npu_runtime):
    """With y_fp8=False the kernel skips the quantization: the first five outputs are those of the call
    that stores the FP8 output, and the returned y_fp8 and y_sf are not written.
    """
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=33, h=5120)
    stored = deepseek_v4_1.mega_mhc(*args, **options)
    torch.npu.synchronize()
    outputs = [torch.empty_like(tensor) for tensor in stored]
    # Patterns that no FP8 value of the outputs and no scale exponent produce
    outputs[5] = torch.full((33, 5120), 255, dtype=torch.uint8, device="npu:0").view(torch.float8_e4m3fn)
    outputs[6] = torch.full((33, 80), -12345, dtype=torch.int16, device="npu:0")
    deepseek_v4_1.mega_mhc(*args, **dict(options, y_fp8=False), out=tuple(outputs))
    torch.npu.synchronize()
    for index in range(5):
        assert same_bytes(outputs[index], stored[index]), OUTPUT_NAMES[index]
    assert bool((outputs[5].view(torch.uint8) == 255).all()) and bool((outputs[6] == -12345).all())


@pytest.mark.requires_soc("Ascend950")
def test_switches_for_the_outputs_of_y_are_checked(npu_runtime):
    """y_fp8 has to be a bool, and y_bf16 and y_fp8 cannot both be False."""
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    with pytest.raises(ValueError, match="y_fp8 must be True or False"):
        deepseek_v4_1.mega_mhc(*args, **dict(options, y_fp8=1))
    with pytest.raises(ValueError, match="y_bf16 and y_fp8 cannot both be False"):
        deepseek_v4_1.mega_mhc(*args, **dict(options, y_bf16=False, y_fp8=False))


@pytest.mark.requires_soc("Ascend950")
def test_turning_off_the_fp8_output_needs_the_kernel_compiled_at_run_time(npu_runtime, aot_runtime):
    """The operator package always stores the FP8 output: asking it for y_fp8=False is refused."""
    from flashinfer import deepseek_v4_1

    torch, torch_npu = npu_runtime
    args, options, _ = cases.sample(torch, torch_npu, t=4, h=5120)
    # The fixture has switched the run-time compiler off: only the package would remain
    with pytest.raises(ValueError, match="always stores y as BF16 and as FP8"):
        deepseek_v4_1.mega_mhc(*args, **dict(options, y_fp8=False))


def test_fp4_host_rounding_and_packing():
    import torch

    y = torch.zeros((1, 128), dtype=torch.bfloat16)
    y[0, :10] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6, 7.25, -0.5])
    y[0, 32] = 7.28125
    packed, scales = cases.quantize_fp4(torch, y)
    assert packed.dtype == torch.int8
    assert packed.view(torch.uint8)[0, :5].tolist() == [0x20, 0x42, 0x64, 0xF6, 0x97]
    assert scales.view(torch.uint8).tolist() == [[127, 128, 0, 0]]


@pytest.mark.parametrize("fp8_layout,fp4_layout", [("row", "col"), ("col", "row"), ("col", "col")])
def test_fp4_host_out(monkeypatch, fp8_layout, fp4_layout):
    import torch
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc import operator as op

    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE", raising=False)
    args = _inputs(torch, 5, 2048)
    x, residual, prev, post, comb = args[:5]
    out = [torch.empty_like(v) for v in (residual, post, comb, x, prev)]
    out += [
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty(op.sf_storage_shape(5, 2048, fp8_layout), dtype=torch.int16),
        torch.empty((5, 1024), dtype=torch.int8),
        torch.empty(op.sf_storage_shape(5, 2048, fp4_layout), dtype=torch.int16),
    ]

    def launch(inputs, attributes, outputs):
        assert attributes["y_fp4"] and attributes["y_fp4_sf_layout"] == fp4_layout
        return outputs

    monkeypatch.setattr(op, "_shape_jit", launch)
    options = dict(y_fp4=True, y_sf_layout=fp8_layout, y_fp4_sf_layout=fp4_layout)
    result = op.mega_mhc(*args, out=out, **options)
    assert len(result) == 9
    for index, layout in ((6, fp8_layout), (8, fp4_layout)):
        assert result[index].shape == (5, 32)
        assert result[index].stride() == ((1, 8) if layout == "col" else (32, 1))
    op.mega_mhc(*args, out=out, y_bf16=False, y_fp8=False, **options)
    if fp8_layout == fp4_layout:
        with pytest.raises(ValueError, match="overlap|alias"):
            op.mega_mhc(*args, out=out[:8] + [out[6]], **options)
    with pytest.raises(ValueError, match="nine"):
        op.mega_mhc(*args, out=out[:7], **options)
    with pytest.raises(ValueError, match="FP4"):
        op.mega_mhc(*args, out=out[:7] + [out[7].float(), out[8]], **options)
    with pytest.raises(ValueError, match="NPU tensors"):
        op.mega_mhc(*args, backend="ascendc", **options)


@pytest.mark.parametrize(
    "tokens,hidden,bf16,fp8,layout8,layout4",
    [
        (5, 2048, False, False, "row", "col"),
        (193, 5120, True, True, "col", "row"),
        (1025, 7168, False, True, "row", "col"),
        (96, 5120, True, False, "row", "row"),
    ],
)
@pytest.mark.requires_soc("Ascend950")
def test_fp4_device(npu_runtime, monkeypatch, tokens, hidden, bf16, fp8, layout8, layout4):
    from flashinfer.deepseek_v4_1 import mega_mhc

    torch, _ = npu_runtime
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE", raising=False)
    _require_shape_jit()
    args = tuple(v.npu() for v in _inputs(torch, tokens, hidden))
    result = mega_mhc(*args, y_bf16=bf16, y_fp8=fp8, y_fp4=True, y_sf_layout=layout8, y_fp4_sf_layout=layout4)
    y = (result[3] if bf16 else mega_mhc(*args, y_fp8=False)[3]).cpu()
    expected, scales = cases.quantize_fp4(torch, y, layout4)
    assert same_bytes(result[7].cpu(), expected)
    assert same_bytes(result[8].cpu(), scales)
    if fp8:
        expected, scales = cases.quantize_fp8(torch, y, layout8)
        assert same_bytes(result[5].view(torch.uint8).cpu(), expected.view(torch.uint8))
        assert same_bytes(result[6].cpu(), scales)


def test_fp4_host_scale_exponents():
    """Compare the SIMD exponent shortcut with FP32 division for every finite BF16 magnitude."""
    import torch

    bits = torch.arange(0x7F80, dtype=torch.int32)
    amax = bits.to(torch.int16).view(torch.bfloat16)
    rows = amax[:, None].expand(-1, 32).reshape(-1, 128)
    _, scales = cases.quantize_fp4(torch, rows)
    threshold = torch.tensor(7.25 * 2**-126, dtype=torch.bfloat16).view(torch.int16)
    expected = torch.where(bits < threshold, 0, (bits - 233) >> 7)
    assert torch.equal(scales.view(torch.uint8).flatten().int(), expected)


def test_fp4_signed_zero():
    import torch

    y = torch.zeros((1, 128), dtype=torch.bfloat16)
    y[0, :4] = torch.tensor([-0.0, 0.0, 0.0, -0.0])
    y[0, 4] = 7.25
    packed, _ = cases.quantize_fp4(torch, y)
    assert packed.view(torch.uint8)[0, :2].tolist() == [0x08, 0x80]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.requires_soc("Ascend950")
def test_fp4_compile(npu_runtime, monkeypatch, dynamic, with_out):
    from flashinfer.deepseek_v4_1 import mega_mhc
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator import sf_storage_shape

    torch, _ = npu_runtime
    monkeypatch.delenv("FLASHINFER_NPU_JIT_DISABLE", raising=False)
    args = tuple(v.npu() for v in _inputs(torch, 193, 5120))
    options = dict(y_fp4=True, y_sf_layout="row", y_fp4_sf_layout="col")
    initial = mega_mhc(*args, **options)
    buffers = None
    if with_out:
        buffers = [torch.empty_like(v) for v in initial]
        buffers[8] = torch.empty(sf_storage_shape(193, 5120, "col"), device=args[0].device, dtype=torch.int16)

    def forward(*inputs):
        return mega_mhc(*inputs, **options, out=buffers)

    compiled = torch.compile(forward, backend="eager", fullgraph=True, dynamic=dynamic)
    for _ in range(2):
        args[0].add_(0.125)
        eager = mega_mhc(*args, **options)
        actual = compiled(*args)
        assert len(actual) == 9
        assert actual[8].stride() == (1, 196)
        for one, other in zip(actual, eager, strict=True):
            assert same_bytes(one, other)


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "tokens,hidden,bf16,fp8,layout8,layout4",
    [
        (1, 5120, False, False, "row", "row"),
        (97, 5120, True, False, "row", "col"),
        (128, 5120, True, False, "row", "row"),
        (192, 5120, False, False, "col", "col"),
        (193, 5120, False, False, "row", "row"),
        (512, 5120, True, False, "row", "col"),
        (513, 5120, False, False, "row", "col"),
        (1025, 5120, True, False, "row", "row"),
        (1, 5120, True, True, "row", "col"),
        (16, 5120, False, False, "row", "row"),
        (32, 5120, False, True, "col", "col"),
        (64, 5120, True, True, "row", "row"),
        (64, 5120, False, True, "col", "col"),
        (223, 5120, True, True, "row", "row"),
        (224, 5120, True, True, "row", "row"),
        (224, 5120, True, True, "col", "col"),
        (224, 5120, False, False, "row", "col"),
        (225, 5120, True, True, "row", "col"),
        (512, 5120, True, True, "row", "row"),
        (512, 5120, False, True, "col", "col"),
        (64, 5120, True, False, "row", "row"),
        (128, 5120, True, True, "row", "row"),
        (192, 5120, True, True, "col", "col"),
        (256, 5120, False, False, "row", "col"),
        (384, 5120, True, True, "row", "row"),
        (512, 5120, True, True, "row", "col"),
        (5, 2048, False, False, "row", "col"),
        (96, 5120, True, False, "row", "row"),
        (129, 3072, False, True, "col", "row"),
        (193, 5120, True, True, "row", "col"),
        (257, 2560, True, True, "col", "col"),
        (1025, 7168, True, True, "row", "row"),
    ],
)
def test_fp4_package(npu_runtime, aot_runtime, monkeypatch, tokens, hidden, bf16, fp8, layout8, layout4):
    """The FP4 entry works without shape JIT and keeps the legacy seven outputs intact."""
    from flashinfer.deepseek_v4_1 import mega_mhc
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc import operator as op

    torch, _ = npu_runtime
    monkeypatch.setattr(op, "_shape_jit", lambda *a, **kw: pytest.fail("unexpected JIT invocation"))
    args = tuple(v.npu() for v in _inputs(torch, tokens, hidden))
    baseline = mega_mhc(*args)
    options = dict(y_bf16=bf16, y_fp8=fp8, y_fp4=True, y_sf_layout=layout8, y_fp4_sf_layout=layout4)
    actual = mega_mhc(*args, **options)
    expected, scales = cases.quantize_fp4(torch, baseline[3].cpu(), layout4)
    assert len(actual) == 9
    assert same_bytes(actual[7].cpu(), expected)
    assert same_bytes(actual[8].cpu(), scales)
    assert actual[8].stride() == scales.stride()
    active = [0, 1, 2, 4] + ([3] if bf16 else []) + ([5, 6] if fp8 else [])
    for index in active:
        assert same_bytes(actual[index], baseline[index])

    out = [torch.empty_like(value) for value in actual]
    for index, layout in ((6, layout8), (8, layout4)):
        shape = op.sf_storage_shape(tokens, hidden, layout)
        out[index] = torch.empty(shape, dtype=torch.int16, device=args[0].device)
    if not fp8:
        out[5].view(torch.uint8).fill_(255)
        out[6].fill_(-12345)
    result = mega_mhc(*args, **options, out=out, backend="ascendc")
    for index in active + [7, 8]:
        assert result[index].data_ptr() == out[index].data_ptr()
        assert same_bytes(result[index], actual[index])
    if not fp8:
        assert bool((out[5].view(torch.uint8) == 255).all()) and bool((out[6] == -12345).all())


def test_fp4_contiguous_aliases():
    import torch
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator import _check_fp4_overlap

    data = torch.empty(64, dtype=torch.int16)
    # Nested inputs are allowed. Adjacent output spans are disjoint.
    inputs = (data[:32], data[1:4])
    _check_fp4_overlap(inputs, (data[32:48], data[48:]))
    with pytest.raises(ValueError, match="overlap"):
        _check_fp4_overlap(inputs, (data[31:].view(torch.int8),))
    with pytest.raises(ValueError, match="overlap"):
        _check_fp4_overlap(inputs, (data[32:49], data[48:]))
    with pytest.raises(ValueError, match="overlap"):
        _check_fp4_overlap((data[16:],), (data[:17],))


@pytest.mark.requires_soc("Ascend950")
def test_fp4_cached_dispatch(npu_runtime, aot_runtime, monkeypatch):
    """A warm selection must still validate current addresses, attributes and dispatch policy."""
    from flashinfer.deepseek_v4_1 import mega_mhc
    from flashinfer.operators import runtime
    from flashinfer.runtime import clear_dispatch_cache

    torch, _ = npu_runtime
    args = tuple(v.npu() for v in _inputs(torch, 128, 5120))
    monkeypatch.delenv("FLASHINFER_NPU_DISABLE_DISPATCH_CACHE", raising=False)
    signature = runtime.signature
    requests = []

    def counted(name, arguments):
        requests.append(name)
        return signature(name, arguments)

    clear_dispatch_cache()
    monkeypatch.setattr(runtime, "signature", counted)
    options = dict(y_fp4=True, backend="ascendc")
    first = mega_mhc(*args, **options)
    out = [torch.empty_like(t) for t in first]
    second = mega_mhc(*args, out=out, **options)
    assert requests == [OP]
    assert all(same_bytes(x, y) for x, y in zip(first, second, strict=True))
    with pytest.raises(ValueError, match="overlap"):
        mega_mhc(*args, out=out[:3] + [args[0]] + out[4:], **options)
    with pytest.raises(ValueError, match="overlap"):
        mega_mhc(*args, out=out[:8] + [out[6]], **options)
    with pytest.raises(ValueError, match="FP4"):
        mega_mhc(*args, out=out[:7] + [out[7].float(), out[8]], **options)
    with pytest.raises(ValueError, match="rmsnorm_eps"):
        mega_mhc(*args, rmsnorm_eps=0.0, **options)
    with pytest.raises(DispatchError):
        mega_mhc(*args, kernel_id="unknown", **options)
    changed = mega_mhc(*args, rmsnorm_scale=0.5, **options)
    assert not same_bytes(first[3], changed[3])
    requests.clear()
    monkeypatch.setenv("FLASHINFER_NPU_DISABLE_DISPATCH_CACHE", "1")
    mega_mhc(*args, **options)
    mega_mhc(*args, **options)
    assert requests == [OP, OP]


@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "tokens, hidden, fp8, layout, with_out",
    [
        (1, 5120, True, "row", False),
        (16, 5120, False, "col", True),
        (32, 5120, True, "col", False),
        (64, 5120, True, "row", False),
        (193, 5120, True, "col", True),
        (224, 5120, False, "col", True),
        (1024, 4608, True, "row", False),
        (2048, 5120, True, "col", False),
    ],
)
def test_fp4_aot_graph(npu_runtime, aot_runtime, monkeypatch, tokens, hidden, fp8, layout, with_out):
    """A captured direct launch reads updated inputs without consulting the JIT compiler."""
    from flashinfer.deepseek_v4_1 import mega_mhc
    from flashinfer.operators.models.deepseek_v4_1.mega_mhc import operator as op

    torch, _ = npu_runtime
    monkeypatch.setattr(op, "_shape_jit", lambda *a, **kw: pytest.fail("unexpected JIT invocation"))
    args = tuple(v.npu() for v in _inputs(torch, tokens, hidden))
    options = dict(backend="ascendc", y_fp4=True, y_fp8=fp8, y_bf16=fp8, y_sf_layout=layout, y_fp4_sf_layout=layout)
    original = mega_mhc(*args, **options)
    out = None
    if with_out:
        out = [torch.empty_like(y) for y in original]
        for i in (6, 8):
            out[i] = torch.empty(op.sf_storage_shape(tokens, hidden, layout), device=args[0].device, dtype=torch.int16)
        mega_mhc(*args, out=out, **options)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream(), auto_dispatch_capture=False):
        captured = mega_mhc(*args, out=out, **options)
    active = range(9) if fp8 else (0, 1, 2, 4, 7, 8)
    for scale in (-0.875, 0.625):
        args[0].mul_(scale).add_(0.25)
        expected = mega_mhc(*args, **options)
        assert not same_bytes(original[7], expected[7])
        for i in active:
            (captured[i].view(torch.uint8) if i == 5 else captured[i]).zero_()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        for i in active:
            if out is not None:
                assert captured[i].data_ptr() == out[i].data_ptr()
            assert same_bytes(captured[i], expected[i]), (tokens, hidden, i)


@pytest.mark.parametrize("enabled", (False, True))
def test_fp4_36_plan(monkeypatch, enabled):
    """The opt-in changes only H4608 and H5120 on the physical nine-lane target."""
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import runner

    monkeypatch.setattr(runner, "_OPT36", enabled)
    monkeypatch.setattr(runner, "_plan", lambda api, device, t, h: (36, 9, 4096))
    monkeypatch.setattr(runner, "_require_eager_load", lambda: None)
    monkeypatch.setattr(runner, "_load", lambda directory, api, device, name: (None, name))
    static = {1, 16, 32, 64, 96, 128, 192, 224, 256, 288, 384, 512, 576, 768, 864, 1024, 1152}
    for hidden in (2048, 4608, 5120, 7168):
        for tokens in static | {2, 17, 97, 193, 289, 1153, 1420, 2303, 2304, 2305, 8192}:
            for row in (False, True):
                expected = f"mhc_fp4_36_9_{hidden}_{int(row)}"
                graph = None
                if enabled and hidden in (4608, 5120):
                    expected += "_opt36"
                    if tokens in (static if hidden == 5120 else {1024}):
                        expected += f"_t{tokens}"
                    if hidden == 5120 and tokens in (1, 16, 32, 64):
                        graph = expected + "_graph"
                for fp8 in (False, True):
                    plan = runner._launch_plan.__wrapped__(None, None, 0, tokens, hidden, row, fp8)
                    assert plan == (36, 4096, expected, expected, graph)
