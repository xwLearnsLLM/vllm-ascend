"""Step5 BF16 prologue through the public model entry and the CATLASS DSL backend."""

import pytest

from flashinfer.operators.models.step_v5.swa_prolog.cases import sample, sample_with_reference
from tests.operators.conftest import check_public_case, public_cases


OP = "step_v5.swa_prolog"
BACKEND = "catlass_dsl"


@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def _check_fp8_writeback(torch, caches, scales, rows, slots, page_size, *, cache_fill=0, scale_fill=0):
    valid = (slots >= 0) & (slots < caches[0].size(0) * page_size)
    page, offset = slots[valid] // page_size, slots[valid] % page_size
    touched = torch.zeros(caches[0].shape[:2], dtype=torch.bool)
    touched[page, offset] = True
    for cache, scale, row in zip(caches, scales, rows, strict=True):
        data = row[valid].float()
        factor = data.abs().amax(-1).clamp_min(1.0e-10) * (1.0 / 448)
        fp8 = (data / factor[:, None]).clamp(-448, 448).bfloat16().float().to(torch.float8_e4m3fn)
        cache_bytes = cache.view(torch.uint8)
        assert (cache_bytes[~touched] == cache_fill).all()
        assert (scale[~touched] == scale_fill).all()
        expected = fp8.float() * factor[:, None]
        actual = cache_bytes[page, offset, 0].view(torch.float8_e4m3fn).float() * scale[page, offset, 0, None]
        torch.testing.assert_close(scale[page, offset, 0], factor, atol=0, rtol=0.02)
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.08)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens,torch_entry", [(16, False), (256, True)])
def test_fp8_writeback(npu_runtime, tokens, torch_entry):
    from flashinfer.step_v5 import swa_prolog

    torch, torch_npu = npu_runtime
    args, options, (q_expected, k, v, gate_expected) = sample_with_reference(
        torch,
        torch_npu,
        tokens=tokens,
        nz=True,
        adjacent=True,
    )
    pages, page_size = tokens // 8, 16
    slots = torch.arange(tokens, dtype=torch.int64) * 2 + 1
    slots[0], slots[-1] = -1, pages * page_size
    # Keep a padding row between pages. Invalid slots, holes and padding stay untouched.
    caches = tuple(
        torch.zeros(pages, page_size + 1, 1, 192, dtype=torch.uint8).view(torch.float8_e4m3fn).npu() for _ in range(2)
    )
    scales = tuple(torch.zeros(pages, page_size + 1, 1).npu() for _ in range(2))
    buffers = (slots.npu(), *(t[:, :page_size] for t in (*caches, *scales)))
    if torch_entry:
        from flashinfer.aclnn._ops import ensure_registered

        ensure_registered()
        op = torch.ops.flashinfer.swa_prolog
        q, gate = op(*args, options["zero_centered"], 1, *buffers, backend=BACKEND)
    else:
        names = ("slot_mapping", "k_cache", "v_cache", "k_scale", "v_scale")
        options.update(zip(names, buffers, strict=True))
        q, gate = swa_prolog(*args, **options, backend=BACKEND)
    torch.testing.assert_close(q.cpu(), q_expected, atol=0.02, rtol=0.01)
    torch.testing.assert_close(gate.cpu(), gate_expected, atol=0, rtol=0)

    _check_fp8_writeback(
        torch,
        tuple(t.cpu() for t in caches),
        tuple(t.cpu() for t in scales),
        (k, v),
        slots,
        page_size,
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint_pages", "cross_page_overlap"])
def test_fp8_shared_cache(npu_runtime, overlap):
    from flashinfer.step_v5 import swa_prolog

    torch, torch_npu = npu_runtime
    args, options, (q_expected, k, v, gate_expected) = sample_with_reference(torch, torch_npu, tokens=16)
    pages, page_size, head_size = 2, 128, 192
    slots = torch.cat((torch.arange(120, 134), torch.tensor([-1, pages * page_size])))

    # Model vLLM's data and scale slabs, with K and V at separate offsets within every page.
    page_bytes = page_size * head_size
    prefix_bytes, suffix_bytes = 384, 384
    cache_pitch = prefix_bytes + 2 * page_bytes + suffix_bytes
    scale_prefix, scale_suffix = 8, 16
    scale_pitch = scale_prefix + 2 * page_size + scale_suffix
    cache_shape, cache_strides = (pages, page_size, 1, head_size), (cache_pitch, head_size, head_size, 1)
    scale_shape, scale_strides = (pages, page_size, 1), (scale_pitch, 1, 1)
    cache_fill, scale_fill = 165, 3.0
    # Reserve an extra physical page so the invalid view remains within the allocation.
    raw_cache = torch.full((pages + 1, cache_pitch), cache_fill, dtype=torch.uint8).npu()
    raw_scales = torch.full((pages, scale_pitch), scale_fill).npu()
    cache = raw_cache.view(torch.float8_e4m3fn)
    k_offset = prefix_bytes
    # For the negative case, the first V page starts 32 bytes before the second K page.
    v_offset = k_offset + (cache_pitch - 32 if overlap else page_bytes)
    options.update(
        slot_mapping=slots.npu(),
        k_cache=cache.as_strided(cache_shape, cache_strides, k_offset),
        v_cache=cache.as_strided(cache_shape, cache_strides, v_offset),
        k_scale=raw_scales.as_strided(scale_shape, scale_strides, scale_prefix),
        v_scale=raw_scales.as_strided(scale_shape, scale_strides, scale_prefix + page_size),
    )
    if overlap:
        with pytest.raises(ValueError, match="overlap"):
            swa_prolog(*args, **options, backend=BACKEND)
        return

    q, gate = swa_prolog(*args, **options, backend=BACKEND)
    torch.testing.assert_close(q.cpu(), q_expected, atol=0.02, rtol=0.01)
    torch.testing.assert_close(gate.cpu(), gate_expected, atol=0, rtol=0)
    cache, scales = raw_cache.cpu(), raw_scales.cpu()
    _check_fp8_writeback(
        torch,
        tuple(cache.as_strided(cache_shape, cache_strides, offset) for offset in (k_offset, v_offset)),
        tuple(
            scales.as_strided(scale_shape, scale_strides, offset) for offset in (scale_prefix, scale_prefix + page_size)
        ),
        (k, v),
        slots,
        page_size,
        cache_fill=cache_fill,
        scale_fill=scale_fill,
    )
    assert (cache[:pages, :prefix_bytes] == cache_fill).all()
    assert (cache[:pages, -suffix_bytes:] == cache_fill).all()
    assert (cache[pages:] == cache_fill).all()
    assert (scales[:, :scale_prefix] == scale_fill).all()
    assert (scales[:, -scale_suffix:] == scale_fill).all()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_invalid_arguments(npu_runtime):
    from flashinfer.step_v5 import swa_prolog

    args, options, _ = sample(*npu_runtime)
    with pytest.raises(ValueError, match="weight"):
        swa_prolog(args[0], args[1][:-16], *args[2:], **options)
    with pytest.raises(ValueError, match="cacheMode"):
        swa_prolog(*args, **options, cacheMode=0)
    with pytest.raises(TypeError, match="slot_mapping"):
        swa_prolog(*args, **{name: arg for name, arg in options.items() if name != "slot_mapping"})
