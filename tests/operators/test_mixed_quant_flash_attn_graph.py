"""ACLGraph evidence for the public Ascend950 mixed quantized flash attention entry point."""

import pytest

import flashinfer
from flashinfer.ascendc.attention.mixed_quant_flash_attn.implementation import KERNEL_ID
from flashinfer.operators.attention.mixed_quant_flash_attn.cases import TOLERANCES, sample
from flashinfer.operators.attention.mixed_quant_flash_attn.operator import ATTRIBUTES, INPUTS
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import KernelSplitMode
from flashinfer.runtime.runner import selected_runner

GROUPED = KernelSplitMode.BN2_S1G_S2
UNGROUPED = KernelSplitMode.BN1_S1_S2


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("layout", ("PA_BNBD", "PA_NZ"))
def test_mixed_quant_flash_attn_native_rejects_aliased_scale(device_runtime, aot_runtime, layout):
    torch, torch_npu = device_runtime
    args, options, golden = sample(torch, torch_npu, kv_layout=layout, q_lengths=(1,), kv_lengths=(129,))
    scale = args[3]
    assert scale.shape[0] > 1 and scale.shape[1] > 1
    _, head_stride, *inner_strides = scale.stride()
    overlapping = scale.as_strided(scale.shape, (head_stride, head_stride, *inner_strides))
    native = selected_runner(KERNEL_ID)
    operands = (*args[:3], overlapping, args[4], *(options.get(name) for name in INPUTS[5:]))
    outputs = tuple(torch.empty(tensor.shape, dtype=tensor.dtype, device=scale.device) for tensor in golden)

    # Call the packaged kernel directly to exercise host tiling without Python's stride check.
    with pytest.raises(RuntimeError, match="GetWorkspaceSize|tiling|Tiling"):
        native(*operands, *outputs, **{name: options[name] for name in ATTRIBUTES})
        torch.npu.synchronize()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "dim,layout,scale_dtype,q_lengths,kv_lengths,split_mode,lse,has_fd,omit_max_q",
    (
        (128, "PA_BNBD", "bf16", (1,), (8193,), GROUPED, True, True, False),
        (128, "PA_BNBD", "e8m0", (1,), (8193,), GROUPED, True, True, False),
        (128, "PA_BBND", "bf16", (1,), (8193,), GROUPED, True, True, False),
        (128, "PA_BBND", "e8m0", (1,), (8193,), GROUPED, True, True, False),
        (128, "PA_NZ", "bf16", (1,), (8193,), GROUPED, True, True, False),
        (128, "PA_NZ", "e8m0", (1,), (8193,), GROUPED, True, True, False),
        (256, "PA_BNBD", "bf16", (1,), (4097,), GROUPED, True, True, False),
        (256, "PA_BNBD", "e8m0", (1,), (4097,), GROUPED, True, True, False),
        (256, "PA_BBND", "bf16", (1,), (4097,), GROUPED, True, True, False),
        (256, "PA_BBND", "e8m0", (1,), (4097,), GROUPED, True, True, False),
        (256, "PA_NZ", "bf16", (1,), (4097,), GROUPED, True, True, False),
        (256, "PA_NZ", "e8m0", (1,), (4097,), GROUPED, True, True, False),
        (128, "PA_BBND", "bf16", (17,), (129,), UNGROUPED, False, False, False),
        (256, "PA_BNBD", "e8m0", (17,), (193,), GROUPED, True, False, False),
        (256, "PA_BNBD", "e8m0", (1,), (8193,), UNGROUPED, True, True, False),
        pytest.param(
            128, "PA_BNBD", "bf16", (1, 1), (528, 1057), GROUPED, True, None, True, id="no-max-q-decode-grouped-128"
        ),
        pytest.param(
            128, "PA_BNBD", "bf16", (1, 1), (528, 1057), UNGROUPED, True, None, True, id="no-max-q-decode-ungrouped-128"
        ),
        pytest.param(
            128, "PA_BNBD", "bf16", (33, 17), (528, 1057), GROUPED, True, None, True, id="no-max-q-prefill-grouped-128"
        ),
        pytest.param(
            128,
            "PA_BNBD",
            "bf16",
            (33, 17),
            (528, 1057),
            UNGROUPED,
            True,
            None,
            True,
            id="no-max-q-prefill-ungrouped-128",
        ),
        pytest.param(
            256, "PA_BNBD", "bf16", (1, 1), (272, 545), GROUPED, True, None, True, id="no-max-q-decode-grouped-256"
        ),
        pytest.param(
            256, "PA_BNBD", "bf16", (1, 1), (272, 545), UNGROUPED, True, None, True, id="no-max-q-decode-ungrouped-256"
        ),
        pytest.param(
            256, "PA_BNBD", "bf16", (33, 17), (272, 545), GROUPED, True, None, True, id="no-max-q-prefill-grouped-256"
        ),
        pytest.param(
            256,
            "PA_BNBD",
            "bf16",
            (33, 17),
            (272, 545),
            UNGROUPED,
            True,
            None,
            True,
            id="no-max-q-prefill-ungrouped-256",
        ),
    ),
)
def test_mixed_quant_flash_attn_fixed_output_replay(
    device_runtime,
    aot_runtime,
    dim,
    layout,
    scale_dtype,
    q_lengths,
    kv_lengths,
    split_mode,
    lse,
    has_fd,
    omit_max_q,
):
    torch, torch_npu = device_runtime
    max_q = max(q_lengths)

    def build_metadata(*args, **options):
        if omit_max_q:
            assert options.pop("max_seqlen_q") == -1
        return flashinfer.mixed_quant_flash_attn_metadata(*args, **options)

    args, options, golden = sample(
        torch,
        torch_npu,
        dim=dim,
        kv_layout=layout,
        scale_dtype=scale_dtype,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        heads=8,
        kv_heads=2,
        page=128,
        bn_split_mode=split_mode,
        lse=lse,
        strided=dim == 256 and not omit_max_q,
        causal=omit_max_q or max_q == 1 or dim == 256,
        max_q=-1 if omit_max_q else max_q,
        metadata_builder=build_metadata,
    )
    header = options["metadata"][0, :16].cpu().tolist()
    assert header[6] == int(split_mode == GROUPED)
    if has_fd is not None:
        assert header[1] == int(has_fd)
    if omit_max_q:
        assert options.pop("max_seqlen_q") == -1
        assert options["mask_mode"] == 3
        assert header[2:4] == [32, 512 if dim == 128 else 256]

    outputs = tuple(torch.empty(t.shape, dtype=t.dtype, device=args[0].device) for t in golden)
    values = args[2].view(torch.uint8)
    original = values.clone()
    alternate = (original.cpu() ^ 0x88).to(original.device)

    def run():
        return flashinfer.mixed_quant_flash_attn(*args, **options, out=outputs, backend="ascendc")

    expected = []
    for payload in (original, alternate):
        values.copy_(payload)
        run()
        expected.append(tuple(output.clone() for output in outputs))
    assert not torch.equal(expected[0][0], expected[1][0])
    if omit_max_q:
        for actual, reference, (atol, rtol) in zip(expected[0], golden, TOLERANCES, strict=True):
            torch.testing.assert_close(actual.cpu().double(), reference.double(), atol=atol, rtol=rtol)
        if max_q == 1:
            values.copy_(original)
            unmasked_options = {**options, "mask_mode": 0, "attn_mask": None}
            unmasked = flashinfer.mixed_quant_flash_attn(*args, **unmasked_options, backend="ascendc")
            for actual, reference in zip(unmasked, expected[0], strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            result = run()
            assert all(actual is supplied for actual, supplied in zip(result, outputs, strict=True))
        for index in (0, 1, 0, 1):
            values.copy_((original, alternate)[index])
            for output in outputs:
                if output.numel():
                    output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            for actual, reference in zip(outputs, expected[index], strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        graph.reset()
