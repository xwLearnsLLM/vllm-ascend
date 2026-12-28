"""Public CATLASS MLA Prolog acceptance, including the mixed-dtype KV cache."""

from unittest.mock import patch

import pytest

from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
from flashinfer.operators.attention.mla_prolog_opt import cases
from tests.operators.conftest import public_cases

OP = "attention.mla_prolog_opt"
BACKEND = "catlass_dsl"
pytestmark = pytest.mark.requires_soc("Ascend950")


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

    if configuration["model"] == "dcp" and configuration["tokens"] == 128:
        # Each AIV reuses its FP8 buffer for a second row. Reverse the slots
        # and skip the last token so even a stray write to slot zero is visible.
        cache = args[9].view(torch.uint8)
        rows = cache.cpu().view(-1, 656)
        slots = args[11].cpu().flip(0)
        slots[-1] = -1
        expected_rows = torch.full_like(rows, 0xA5)
        expected_rows[slots[:-1]] = rows[:-1]
        cache.fill_(0xA5)
        args[11].copy_(slots)
        mla_prolog_opt(*args, **options, backend=BACKEND)
        assert torch.equal(cache.cpu().view(-1, 656), expected_rows), "KV bytes changed after slot remapping"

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


@pytest.mark.parametrize(
    "tokens,limit", [(6, None), (80, None), (512, None), (6, 28), (20, 28), (80, 28), (100, 28), (904, 28), (6, 16)]
)
def test_d192_query_layouts(npu_runtime, tokens, limit):
    """Check both layouts, incomplete head waves and reuse of the three ready events."""
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, torch_npu = npu_runtime
    args, options, split = cases.sample(torch, torch_npu, model="h6144", tokens=tokens, storage="packed")
    merged = (torch.cat(split[:2], dim=-1), torch.empty(0, dtype=split[0].dtype), *split[2:])
    # Limit the actual grid without oversubscribing the device at cross-core barriers.
    cores = runner._cube_count(args[0].device)
    blocks = min(cores, limit) if limit else cores
    with patch.object(runner, "_cube_count", return_value=blocks):
        for layout, expected in enumerate((split, merged)):
            args[9].view(torch.uint8).fill_(0x35)
            outputs = mla_prolog_opt(*args, **options, query_layout=layout, backend=BACKEND)
            _check_outputs(torch, args, outputs, expected)


@pytest.mark.parametrize(
    "hidden,rank,heads,limit,storage",
    [
        (4096, 1024, 56, 28, "nz"),
        (7168, 1536, 12, 28, "packed"),
        (1024, 256, 5, 1, "nd"),
        (1056, 320, 7, 3, "nd"),
        (512, 256, 5, 32, "nd"),
    ],
)
def test_d192_projection_tiles(npu_runtime, hidden, rank, heads, limit, storage):
    """Cross Split-K, K tails, two full waves and partial waves with one compiled model."""
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, torch_npu = npu_runtime
    with patch.dict(cases._MODELS, custom=(hidden, rank, heads, 192)):
        for tokens in (5, 20, 80, 100, 129, 904):
            args, options, split = cases.sample(torch, torch_npu, model="custom", tokens=tokens, storage=storage)
            merged = (torch.cat(split[:2], dim=-1), torch.empty(0, dtype=split[0].dtype), *split[2:])
            blocks = min(runner._cube_count(args[0].device), limit)
            with patch.object(runner, "_cube_count", return_value=blocks):
                for layout, expected in enumerate((split, merged)):
                    args[9].view(torch.uint8).fill_(0x35)
                    outputs = mla_prolog_opt(*args, **options, query_layout=layout, backend=BACKEND)
                    _check_outputs(torch, args, outputs, expected)


@pytest.mark.parametrize("model,limit", [("dcp", 1), ("dcp", 11), ("dcp", 12), ("dcp", 28), ("ltp", 1), ("ltp", 28)])
def test_variable_cube_grid(npu_runtime, model, limit):
    """Exercise the short head pipeline, its final partial wave and the long ring."""
    from flashinfer.catlass_dsl.attention.mla_prolog_opt import runner

    torch, torch_npu = npu_runtime
    for tokens in (33, 65, 129, 257):
        args, options, expected = cases.sample(torch, torch_npu, model=model, tokens=tokens, storage="nz")
        blocks = min(runner._cube_count(args[0].device), limit)
        with patch.object(runner, "_cube_count", return_value=blocks):
            outputs = mla_prolog_opt(*args, **options, backend=BACKEND)
            _check_outputs(torch, args, outputs, expected)


def test_cache_offset_above_4gib(npu_runtime):
    """An INT32 slot number can address a byte beyond the 32-bit range."""
    torch, _ = npu_runtime
    if torch.npu.mem_get_info()[0] < 5 * (1 << 30):
        pytest.skip("large KV cache regression requires 5 GiB of free NPU memory")
    args = [arg.npu() for arg in cases._inputs(torch, "dcp", 2)]
    reference = mla_prolog_opt(*args, backend=BACKEND)[2].view(torch.uint8).cpu().view(-1, 656)

    # The first offset above 4 GiB wraps into the first two rows if truncated.
    slot = (1 << 32) // 656 + 1
    cache = torch.empty((slot // 128 + 1, 128, 1, 656), dtype=torch.uint8, device=args[0].device)
    rows = cache.view(-1, 656)
    rows[:2].fill_(0xA5)
    rows[slot - 1 : slot + 2].fill_(0xA5)
    args[9] = cache.view(torch.float8_e4m3fn)
    args[11].copy_(torch.tensor([-1, slot]))
    mla_prolog_opt(*args, backend=BACKEND)
    window = rows[slot - 1 : slot + 2].cpu()
    assert torch.equal(window[1], reference[1])
    assert (window[[0, 2]] == 0xA5).all()
    assert (rows[:2].cpu() == 0xA5).all()


@pytest.mark.parametrize("heads,tokens,layout", [(257, 3, 0), (5, 257, 1)])
def test_generic_rope_tiles(npu_runtime, heads, tokens, layout):
    """Cover a projection wider than UB and a partial second token tile."""
    torch, _ = npu_runtime
    with patch.dict(cases._MODELS, generic=(512, 256, heads, 128)):
        host = cases._inputs(torch, "generic", tokens)
    expected = cases.golden(torch, *host, query_layout=layout)
    args = [arg.npu() for arg in host]
    outputs = mla_prolog_opt(*args, query_layout=layout, backend=BACKEND)
    _check_outputs(torch, args, outputs, expected)
