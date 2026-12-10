"""ACLGraph evidence for the public Ascend950 mixed quantized flash attention schedule generator."""

import pytest

import flashinfer
from flashinfer.operators.attention.mixed_quant_flash_attn.cases import sample
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata._cpu_golden import schedule_words
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import KernelSplitMode

GROUPED = KernelSplitMode.BN2_S1G_S2
UNGROUPED = KernelSplitMode.BN1_S1_S2


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("with_attention", (False, True), ids=("metadata", "metadata-and-attention"))
@pytest.mark.parametrize(
    "dim,layout,scale_dtype,split_mode",
    (
        (128, "PA_BNBD", "bf16", GROUPED),
        (128, "PA_BBND", "e8m0", UNGROUPED),
        (128, "PA_NZ", "bf16", GROUPED),
        (256, "PA_BNBD", "bf16", UNGROUPED),
        (256, "PA_BBND", "bf16", GROUPED),
        (256, "PA_NZ", "e8m0", UNGROUPED),
    ),
)
def test_mixed_quant_flash_attn_metadata_fixed_output_replay(
    device_runtime,
    aot_runtime,
    with_attention,
    dim,
    layout,
    scale_dtype,
    split_mode,
):
    torch, torch_npu = device_runtime
    heads, kv_heads, page = 8, 2, 128
    args, options, golden = sample(
        torch,
        torch_npu,
        dim=dim,
        kv_layout=layout,
        scale_dtype=scale_dtype,
        q_lengths=(1,),
        kv_lengths=(8193,),
        heads=heads,
        kv_heads=kv_heads,
        page=page,
        bn_split_mode=split_mode,
        causal=dim == 256,
        strided=dim == 256,
        max_q=1,
        metadata_builder=flashinfer.mixed_quant_flash_attn_metadata,
    )
    schedule = options["metadata"]
    used_kv = options["seqused_kv"]
    lengths = tuple(torch.full_like(used_kv, n) for n in (129, 8193))
    outputs = ()
    if with_attention:
        outputs = tuple(torch.empty(t.shape, dtype=t.dtype, device=args[0].device) for t in golden)

    def run():
        result = flashinfer.mixed_quant_flash_attn_metadata(
            heads,
            kv_heads,
            dim,
            options["cu_seqlens_q"],
            used_kv,
            bn_split_mode=split_mode,
            layout_kv=layout,
            mask_mode=options["mask_mode"],
            max_seqlen_q=options["max_seqlen_q"],
            out=schedule,
            backend="ascendc",
        )
        assert result is schedule
        if with_attention:
            flashinfer.mixed_quant_flash_attn(*args, **options, out=outputs, backend="ascendc")

    expected = []
    for has_fd, length in enumerate(lengths):
        used_kv.copy_(length)
        run()
        reference = schedule.cpu()
        assert reference[0, 1].item() == has_fd
        assert reference[0, 6].item() == int(split_mode == GROUPED)
        used_words = schedule_words(reference[0].tolist())
        expected.append((reference[:, :used_words], tuple(output.cpu() for output in outputs)))
    if with_attention:
        assert not torch.equal(expected[0][1][0], expected[1][1][0])
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            run()
        for index in (0, 1, 0, 1):
            used_kv.copy_(lengths[index])
            schedule.fill_(-1)
            for output in outputs:
                output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            reference, attention = expected[index]
            assert torch.equal(schedule[:, : reference.shape[1]].cpu(), reference)
            for actual, eager in zip(outputs, attention, strict=True):
                torch.testing.assert_close(actual.cpu(), eager, rtol=0, atol=0)
    finally:
        graph.reset()
