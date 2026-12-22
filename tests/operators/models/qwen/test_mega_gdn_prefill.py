"""Numerical acceptance for qwen.mega_gdn_prefill: the public call against the author's CPU golden."""

import pytest

from flashinfer.operators.pytest_support import aot_params
from tests.operators.conftest import check_public_case, public_cases

OP = "qwen.mega_gdn_prefill"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)


@pytest.mark.parametrize("impl", aot_params(OP))
def test_packed_cache_updates_on_nondefault_stream(npu_runtime, aot_runtime, impl):
    from flashinfer.qwen import mega_gdn_prefill
    from flashinfer.operators.models.qwen.mega_gdn_prefill.model_inputs import model_inputs
    from flashinfer.operators.models.qwen.mega_gdn_prefill.reference import benchmark_outputs

    torch, torch_npu = npu_runtime
    for model in ("397B", "35B", "27B"):
        args, attributes = model_inputs(model, [33, 1])
        control = benchmark_outputs(*args, **attributes, high_precision=False)
        golden = benchmark_outputs(*args, **attributes, high_precision=True)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            tensors = tuple(None if a is None else torch_npu.npu_format_cast(a.npu(), 2) for a in args)
            attention = mega_gdn_prefill(*tensors, kernel_id=impl.kernel_id, **attributes)
        stream.synchronize()
        conv, ssm = (t.cpu() for t in tensors[11:13])
        slots = args[13].long()
        actual = (attention.cpu(), conv[slots, :3], ssm[slots])
        for result, same_dtype, fp64 in zip(actual, control, golden):
            error = (result.double() - fp64).abs()
            baseline = (same_dtype.double() - fp64).abs()
            assert torch.isfinite(error).all() and torch.isfinite(baseline).all()
            assert error.max() <= 5 * baseline.max()
            assert error.mean() <= 1.5 * baseline.mean()
            assert error.norm() <= 1.5 * baseline.norm()
        assert torch.equal(conv[0], args[11][0])
        assert torch.equal(ssm[0], args[12][0])
        assert torch.equal(conv[:, 3:], args[11][:, 3:])
