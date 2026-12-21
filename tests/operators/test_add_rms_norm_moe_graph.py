"""Replay the AddRmsNormMoe public out call against eager results on A2 and A3."""

import pytest

from flashinfer.runtime import SchemaError


@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.real_compile
@pytest.mark.parametrize(("tokens", "top_k"), [(8, 8), (128, 10)])
def test_fixed_output_replay(npu_runtime, aot_runtime, tokens, top_k):
    from flashinfer.fused_moe import add_rms_norm_moe
    from flashinfer.operators.fused_moe.add_rms_norm_moe.cases import sample

    torch, torch_npu = npu_runtime
    args, options, _ = sample(torch, torch_npu, tokens=tokens, top_k=top_k, routed=True)
    original = args[0].clone()
    outputs = tuple(torch.empty_like(args[0]) for _ in range(2))
    expected = []
    for changed in (False, True):
        if changed:
            args[0].zero_()
        result = add_rms_norm_moe(*args, **options, out=outputs)
        expected.append(tuple(tensor.clone() for tensor in result))
    assert not torch.equal(expected[0][1], expected[1][1])
    args[0].copy_(original)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
        with pytest.raises(SchemaError, match="graph replay requires argument out"):
            add_rms_norm_moe(*args, **options)
        add_rms_norm_moe(*args, **options, out=outputs)

    for step in range(20):
        if step % 2:
            args[0].zero_()
        else:
            args[0].copy_(original)
        graph.replay()
        torch.npu.synchronize()
        for result, reference in zip(outputs, expected[step % 2]):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
