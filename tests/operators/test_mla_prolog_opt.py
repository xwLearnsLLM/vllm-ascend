"""Public CATLASS MLA Prolog acceptance, including the mixed-dtype KV cache."""

from unittest.mock import patch

import pytest

from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
from flashinfer.operators.attention.mla_prolog_opt import cases
from tests.operators.conftest import public_cases

OP = "attention.mla_prolog_opt"
BACKEND = "catlass_dsl"


def _check_cache(torch, output, golden, indices):
    # A cast of the whole FP8 tensor would reinterpret BF16 and FP32 bytes,
    # potentially producing NaNs even when the buffer is correct.
    rows = output.view(torch.uint8).view(-1, 656)
    expected = golden.view(torch.uint8).view(-1, 656)
    used = torch.zeros(rows.size(0), dtype=torch.bool)
    used[indices[indices >= 0].long()] = True
    assert torch.equal(rows[~used], expected[~used]), "unindexed KV slots changed"
    if not used.any():
        return
    for region, dtype, tolerance in (
        (slice(0, 512), torch.float8_e4m3fn, cases.TOLERANCES[2]),
        (slice(512, 640), torch.bfloat16, cases.TOLERANCES[1]),
        (slice(640, 656), torch.float32, cases.CACHE_SCALE_TOLERANCE),
    ):
        actual = rows[used, region].contiguous().view(dtype)
        reference = expected[used, region].contiguous().view(dtype)
        cases.check_close(torch, actual, reference, tolerance)


def _check_outputs(torch, args, outputs, expected):
    assert len(outputs) == len(expected) == len(cases.TOLERANCES)
    assert outputs[2] is args[9] and outputs[3] is args[10]
    for i, (actual, reference, tolerance) in enumerate(zip(outputs, expected, cases.TOLERANCES)):
        assert actual.device == args[0].device
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
        if i == 2:
            _check_cache(torch, actual.cpu(), reference, args[11].cpu())
        elif actual.numel():
            cases.check_close(torch, actual.cpu(), reference, tolerance)


def _prefix(args, tokens):
    return tuple(arg[:tokens] if i in (0, 7, 8, 11, 12) else arg for i, arg in enumerate(args))


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    torch, torch_npu = npu_runtime
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    if configuration["model"] == "ltp" and configuration["tokens"] == 36:
        import catlass.tla as tla

        # A 32-token warmup must not write cache data or require another JIT
        # compilation when the actual request has 36 tokens.
        before = args[9].cpu().view(torch.uint8)
        assert mla_prolog_opt(*_prefix(args, 32), **options, compile_only=True) is None
        assert torch.equal(before, args[9].cpu().view(torch.uint8))
        with patch.object(tla, "compile", wraps=tla.compile) as compile_kernel:
            outputs = mla_prolog_opt(*args, **options, backend=BACKEND)
            compile_kernel.assert_not_called()
    else:
        outputs = mla_prolog_opt(*args, **options, backend=BACKEND)
    _check_outputs(torch, args, outputs, expected)

    if configuration["model"] == "ltp" and configuration["tokens"] == 32:
        # The dispatcher may reuse only the admitted plan for unchanged inputs.
        # Verify a real launch on a different stream, then invalidate the plan
        # by changing a versioned input without changing its address.
        again = mla_prolog_opt(*args, **options, backend=BACKEND)
        assert again[0] is outputs[0]
        again[0].zero_()
        torch.npu.synchronize()
        with torch.npu.stream(torch.npu.Stream()):
            replay = mla_prolog_opt(*args, **options, backend=BACKEND)
        assert replay[0] is outputs[0]
        _check_outputs(torch, args, replay, expected)
        args[11].fill_(-1)
        args[9].view(torch.uint8).zero_()
        skipped = mla_prolog_opt(*args, **options, backend=BACKEND)
        assert not skipped[2].view(torch.uint8).cpu().any()
        assert skipped[0] is not outputs[0]

    if configuration["model"] == "dcp":
        # Omit all optional attributes, including the backend. Empty input
        # returns empty query rows and preserves the populated cache.
        empty = _prefix(args, 0)
        before = args[9].cpu()
        result = mla_prolog_opt(*empty)
        reference = tuple(before if i == 2 else output[:0] for i, output in enumerate(expected))
        _check_outputs(torch, empty, result, reference)
        with pytest.raises(ValueError, match="nonempty"):
            mla_prolog_opt(*empty, compile_only=True)

        # Head-major output concatenates NoPE/RoPE and swaps token/head axes.
        # Compare against the default split outputs and the CPU oracle.
        cache = args[9].clone()
        split = mla_prolog_opt(*args, **options, backend=BACKEND)
        merged = torch.cat((split[0], split[1]), dim=-1).transpose(0, 1).contiguous()
        cache_args = list(args)
        cache_args[9] = cache
        head_major = mla_prolog_opt(*cache_args, **options, query_head_major=1, backend=BACKEND)
        expected_head_major = cases.golden(torch, *(arg.cpu() for arg in cache_args), **options, query_head_major=1)
        assert tuple(head_major[0].shape) == (12, configuration["tokens"], 576)
        assert head_major[1].numel() == 0
        assert torch.equal(head_major[0].cpu(), merged.cpu())
        _check_outputs(torch, cache_args, head_major, expected_head_major)
