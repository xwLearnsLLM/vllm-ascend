from itertools import product
from math import prod

import pytest
import torch

from flashinfer.aclnn._ops import ensure_registered
import flashinfer
from flashinfer.qwen import mega_gdn_decode
from flashinfer.operators.models.qwen.mega_gdn_decode.cases import cpu_inputs, device_inputs, golden
from flashinfer.operators.models.qwen.mega_gdn_decode.operator import torch_declarations


def _meta(geometry=(4096, 4, 16), t=5, window=5):
    h, k, v = geometry
    z, c = 128 * v, 256 * k + 128 * v
    shapes = (
        (t, h),
        (c + z, h),
        (2 * v, h),
        (h, z),
        (4, c),
        (v,),
        (v,),
        (128,),
        (4, window + 2, c),
        (4, v, 128, 128),
        (4, v, window, 257),
        (3,),
        (2,),
    )
    dtypes = (
        (torch.bfloat16,) * 5
        + (torch.float32, torch.float32)
        + (torch.bfloat16,) * 3
        + (
            torch.float32,
            torch.int32,
            torch.int64,
        )
    )
    return [torch.empty(s, dtype=d, device="meta") for s, d in zip(shapes, dtypes)]


@pytest.mark.parametrize(
    "geometry",
    [
        (5120, 8, 24),
        (2048, 16, 32),
        (4096, 4, 16),
        (2560, 8, 24),
        (2560, 16, 48),
        (2048, 8, 16),
    ],
)
def test_meta_and_single_schema_contract(geometry):
    ensure_registered()
    assert not hasattr(flashinfer, "mega_gdn_decode")
    assert flashinfer.qwen.mega_gdn_decode is mega_gdn_decode
    args = _meta(geometry)
    result = mega_gdn_decode(*args)
    assert result.device.type == "meta" and result.shape == args[0].shape and result.dtype == torch.bfloat16
    assert len(torch_declarations()) == 1
    assert torch_declarations()[0].mutates_args == ("conv_cache", "replay_cache")
    assert not hasattr(torch.ops.flashinfer, "mega_gdn_decode_out")
    with pytest.raises(TypeError, match="out"):
        mega_gdn_decode(*args, out=result)


@pytest.mark.parametrize("t", [0, 5])
@pytest.mark.parametrize(
    "geometry",
    [
        (5120, 4, 16),
        (5120, 16, 32),
        (2048, 4, 16),
        (2048, 8, 24),
        (4096, 8, 24),
        (4096, 16, 32),
    ],
)
def test_invalid_geometry_is_rejected(t, geometry):
    with pytest.raises(ValueError, match="unsupported.*geometry"):
        mega_gdn_decode(*_meta(geometry, t))


def test_packed_token_limit_uses_request_capacity():
    result = mega_gdn_decode(*_meta(t=514, window=257))
    assert result.shape == (514, 4096)
    with pytest.raises(ValueError, match="invalid.*packed geometry"):
        mega_gdn_decode(*_meta(t=515, window=257))


@pytest.mark.parametrize(
    "index,dtype,argument",
    [
        (0, torch.float32, "x"),
        (9, torch.float16, "checkpoint_state"),
        (10, torch.bfloat16, "replay_cache"),
        (11, torch.float32, "query_start_loc"),
        (12, torch.float32, "state_indices"),
    ],
)
def test_bad_dtype_is_rejected(index, dtype, argument):
    args = _meta()
    args[index] = args[index].to(dtype=dtype)
    with pytest.raises(ValueError, match=argument):
        mega_gdn_decode(*args)


def test_bad_metadata_is_rejected():
    args = _meta()
    with pytest.raises(ValueError, match="qkvz_weight"):
        mega_gdn_decode(*args, qkvz_scale=torch.empty(5120, device="meta", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="gated_eps"):
        mega_gdn_decode(*args, gated_eps=float("nan"))
    with pytest.raises(ValueError, match="gated_eps"):
        mega_gdn_decode(*args, gated_eps=True)


def _paged_view(raw, cache, byte_offset, byte_pitch):
    elements = cache.element_size()
    return raw.view(cache.dtype).as_strided(
        cache.shape, (byte_pitch // elements, *cache.stride()[1:]), byte_offset // elements
    )


def test_meta_page_layout():
    args = _meta()
    for i in (8, 9, 10):
        t = args[i]
        page = t[0].numel() * t.element_size()
        backing = torch.empty(t.shape[0] * (page + 32) + 32, dtype=torch.uint8, device="meta")
        args[i] = _paged_view(backing, t, 32, page + 32)
    assert mega_gdn_decode(*args).shape == args[0].shape
    t = args[10]
    args[10] = t.as_strided(t.shape, (t.stride(0), *t.stride()[1:-1], 0))
    with pytest.raises(ValueError, match="internally contiguous"):
        mega_gdn_decode(*args)


def _shared_caches(args):
    sizes = [prod(t.shape[1:]) * t.element_size() for t in args[8:11]]
    cursor = 32
    offsets = []
    for size in sizes:
        offsets.append(cursor)
        cursor = (cursor + size + 63) // 32 * 32
    stride = cursor + 32
    block = torch.full((args[8].size(0) * stride,), 0x5A, dtype=torch.uint8, device=args[8].device)
    result = list(args)
    for i, offset in enumerate(offsets, 8):
        result[i] = _paged_view(block, args[i], offset, stride)
        result[i].copy_(args[i])
    gap_ranges = list(zip((0, *(o + n for o, n in zip(offsets, sizes))), (*offsets, stride)))
    return result, block, gap_ranges


def _assert_caches(actual, expected):
    for i in (8, 10):
        torch.testing.assert_close(actual[i].cpu(), expected[i].cpu(), atol=0.005, rtol=0.015)
    assert torch.equal(actual[9].cpu(), expected[9].cpu())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize(
    "configuration",
    [
        dict(geometry=(5120, 8, 24), lengths=(2, 0, 3), pages=(2, 0, 1)),
        dict(geometry=(2048, 16, 32), lengths=(1,), pages=(1,), checkpoint_fp32=True, wide_offsets=True),
        dict(geometry=(4096, 4, 16), lengths=(2, 1), pages=(1, -1), modes=(True, True, True), wide_pages=True),
        dict(geometry=(4096, 4, 16), lengths=(0, 0), pages=(0, -1)),
        dict(geometry=(4096, 4, 16), lengths=(5,) * 102 + (3,), pages=tuple(range(1, 104))),
        dict(geometry=(2048, 8, 16), lengths=(5, 1), pages=(1, 2), modes=(False, True, False)),
        dict(geometry=(2560, 8, 24), lengths=(5, 4), pages=(1, 2), modes=(False, True, True)),
        *(
            dict(geometry=(2560, 16, 48), lengths=(5, 0, 2), pages=(1, 0, 2), modes=modes, checkpoint_fp32=fp32)
            for modes in product((False, True), repeat=3)
            for fp32 in (False, True)
        ),
        dict(geometry=(2560, 16, 48), lengths=(1,), pages=(1,), window=1),
        dict(geometry=(2560, 16, 48), lengths=(1,), pages=(1,), modes=(True, True, True)),
        dict(geometry=(2560, 16, 48), lengths=(17,), pages=(1,), window=17),
        dict(geometry=(2560, 16, 48), lengths=(65,), pages=(1,), window=65, checkpoint_fp32=True),
    ],
)
def test_device_state_aliases(aot_runtime, configuration):
    import torch_npu

    assert torch.npu.is_available(), "The mega_gdn_decode device test requires an Ascend910B or Ascend910C"
    cpu, options = cpu_inputs(**configuration)
    args, device_options = device_inputs(torch_npu, cpu, options)
    expected = golden(*cpu, **options)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        out = mega_gdn_decode(*args, **device_options, backend="ascendc")
    stream.synchronize()
    torch.testing.assert_close(out.cpu(), expected, atol=0.005, rtol=0.015)
    for index in (8, 10):
        torch.testing.assert_close(args[index].cpu(), cpu[index], atol=0.005, rtol=0.015)
    assert torch.equal(args[9].cpu(), cpu[9])


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize(
    "configuration",
    [
        dict(geometry=(2048, 16, 32), lengths=(1,), pages=(13,), checkpoint_fp32=True, wide_offsets=True),
        dict(geometry=(4096, 4, 16), lengths=(5, 1, 0), pages=(17, -1, 0), modes=(False, True, False)),
        dict(
            geometry=(5120, 8, 24),
            lengths=(5, 3),
            pages=(19, 2),
            modes=(True, False, False),
            checkpoint_fp32=True,
            wide_pages=True,
        ),
        dict(geometry=(2560, 16, 48), lengths=(5, 5, 2), pages=(7, 2, 1), modes=(True, True, True)),
        dict(geometry=(2560, 8, 24), lengths=(5, 2), pages=(5, 1), modes=(False, True, True)),
        dict(geometry=(2048, 8, 16), lengths=(3, 1), pages=(11, -1), window=4, checkpoint_fp32=True),
        dict(geometry=(2560, 16, 48), lengths=(1,), pages=(9,), window=1),
        dict(geometry=(2560, 16, 48), lengths=(65,), pages=(3,), window=65),
        dict(geometry=(2048, 16, 32), lengths=(67,), pages=(11,), window=67, checkpoint_fp32=True),
    ],
)
def test_paged_device_aliases(aot_runtime, configuration):
    import torch_npu

    cpu, options = cpu_inputs(**configuration)
    args, scales = device_inputs(torch_npu, cpu, options)
    shared, block, gaps = _shared_caches(args)
    expected = mega_gdn_decode(*args, **scales, backend="ascendc")
    output = mega_gdn_decode(*shared, **scales, backend="ascendc")
    torch.testing.assert_close(output.cpu(), expected.cpu(), atol=0.005, rtol=0.015)
    _assert_caches(shared, args)
    assert torch.equal(shared[9].cpu(), cpu[9])
    blocks = block.cpu().reshape(cpu[8].shape[0], -1)
    for left, right in gaps:
        assert torch.all(blocks[:, left:right] == 0x5A)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("layout", [(True, False, False), (False, True, True), (True, True, True)])
def test_paged_different_strides(aot_runtime, layout):
    import torch_npu

    cpu, options = cpu_inputs(lengths=(1, 3), pages=(19, 2), checkpoint_fp32=True, window=4)
    args, scales = device_inputs(torch_npu, cpu, options)
    independent = list(args)
    for i, enabled in enumerate(layout, 8):
        if not enabled:
            # Each invocation needs its own state even where the layout is dense.
            independent[i] = torch_npu.npu_format_cast(args[i].clone(), 2)
            continue
        cache = args[i]
        page = prod(cache.shape[1:]) * cache.element_size()
        aligned = (page + 31) // 32 * 32
        pitch = aligned + (i - 7) * 64
        raw = torch.empty(cache.size(0) * pitch + 32, dtype=torch.uint8, device=cache.device)
        independent[i] = _paged_view(raw, cache, 32, pitch)
        independent[i].copy_(cache)
    expected = mega_gdn_decode(*args, **scales, backend="ascendc")
    actual = mega_gdn_decode(*independent, **scales, backend="ascendc")
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.005, rtol=0.015)
    _assert_caches(independent, args)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_paged_overlap_and_alignment_rejected(aot_runtime):
    import torch_npu

    cpu, options = cpu_inputs()
    args, _ = device_inputs(torch_npu, cpu, options)
    shared, block, _ = _shared_caches(args)
    byte_pitch = shared[8].stride(0) * shared[8].element_size()
    shared[10] = _paged_view(block, args[10], 32, byte_pitch)
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        mega_gdn_decode(*shared, backend="ascendc")
    shared[10] = _paged_view(block, args[10], 36, byte_pitch)
    with pytest.raises(ValueError, match="32-byte"):
        mega_gdn_decode(*shared, backend="ascendc")
    raw_conv = torch.empty(args[8].numel() + 1, dtype=args[8].dtype, device=args[8].device)
    unaligned_conv = raw_conv[1:].view(args[8].shape)
    assert unaligned_conv.is_contiguous() and unaligned_conv.data_ptr() % 32 != 0
    bad_dense = list(args)
    bad_dense[8] = unaligned_conv
    with pytest.raises(ValueError, match="32-byte"):
        mega_gdn_decode(*bad_dense, backend="ascendc")


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize(
    "configuration",
    [
        dict(geometry=(2048, 16, 32), lengths=(4,), pages=(1,), window=4, modes=(True, False, False)),
        dict(geometry=(2048, 16, 32), lengths=(1,), pages=(1,), window=4, modes=(False, False, False)),
        dict(geometry=(2048, 16, 32), lengths=(4,), pages=(1,), window=4, modes=(False, True, False)),
        dict(geometry=(2560, 16, 48), lengths=(4,), pages=(1,), window=4, modes=(False, False, False)),
        dict(geometry=(2560, 16, 48), lengths=(4,), pages=(1,), window=4, modes=(False, True, False)),
        dict(geometry=(2048, 16, 32), lengths=(17,), pages=(1,), window=17, modes=(False, False, False)),
    ],
)
def test_stable_softplus_large_negative(aot_runtime, configuration):
    import torch_npu

    cpu, options = cpu_inputs(**configuration)
    cpu = list(cpu)
    cpu[2] = torch.zeros_like(cpu[2])
    cpu[5] = torch.full_like(cpu[5], 17.0)
    cpu[6] = torch.full_like(cpu[6], -17.0)
    args, device_options = device_inputs(torch_npu, cpu, options)
    expected = golden(*cpu, **options)
    actual = mega_gdn_decode(*args, **device_options, backend="ascendc")
    torch.npu.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(args[10].cpu()[..., -1], cpu[10][..., -1], atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(actual.cpu(), expected, atol=0.005, rtol=0.015)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("length,window", [(4, 4), (17, 17)])
def test_tiny_gated_eps_stays_finite(aot_runtime, length, window):
    import torch_npu

    cpu, options = cpu_inputs(geometry=(2048, 16, 32), lengths=(length,), pages=(1,), window=window)
    cpu = list(cpu)
    cpu[4] = torch.zeros_like(cpu[4])
    args, device_options = device_inputs(torch_npu, cpu, options)
    expected = golden(*cpu, **options, gated_eps=1.0e-40)
    actual = mega_gdn_decode(*args, **device_options, gated_eps=1.0e-40, backend="ascendc")
    torch.npu.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, atol=0.005, rtol=0.015)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
def test_aclnn_host_rejects_malformed_inputs(aot_runtime):
    import ctypes
    import os
    from pathlib import Path
    import torch_npu

    # Ensure custom OPP is loaded and locate libcust_opapi.so
    cpu, options = cpu_inputs(geometry=(2048, 16, 32), lengths=(4,), pages=(1,), window=4)
    args, _ = device_inputs(torch_npu, cpu, options)
    _ = mega_gdn_decode(*args, backend="ascendc")
    torch.npu.synchronize()

    # Each bundled operator has its own library with the same basename.
    for root in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if not root:
            continue
        candidate = Path(root) / "op_api/lib/libcust_opapi.so"
        if candidate.is_file():
            opapi = ctypes.CDLL(str(candidate))
            if hasattr(opapi, "aclnnMegaGdnDecodeGetWorkspaceSize"):
                break
    else:
        pytest.fail("No registered libcust_opapi.so exports aclnnMegaGdnDecodeGetWorkspaceSize")

    acl = ctypes.CDLL("libopapi.so")
    acl.aclCreateTensor.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    acl.aclCreateTensor.restype = ctypes.c_void_p
    acl.aclDestroyTensor.argtypes = [ctypes.c_void_p]
    get_ws = opapi.aclnnMegaGdnDecodeGetWorkspaceSize
    get_ws.argtypes = [
        *(ctypes.c_void_p,) * 16,
        ctypes.c_double,
        *(ctypes.c_int64,) * 5,
        *(ctypes.c_void_p,) * 3,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_ws.restype = ctypes.c_int

    dtype_map = {torch.float32: 0, torch.int8: 2, torch.int32: 3, torch.int64: 9, torch.bfloat16: 27}

    def make_acl(t):
        if t is None:
            return None
        dims = (ctypes.c_int64 * t.ndim)(*t.shape)
        strides = (ctypes.c_int64 * t.ndim)(*t.stride())
        return acl.aclCreateTensor(
            dims, t.ndim, dtype_map[t.dtype], strides, 0, 2, dims, t.ndim, ctypes.c_void_p(t.data_ptr())
        )

    def call_ws(tensors):
        handles = [make_acl(t) for t in tensors]
        ws = ctypes.c_uint64(0)
        ex = ctypes.c_void_p(0)
        try:
            return get_ws(*handles[:16], 1.0e-6, 0, 0, 0, 0, 0, *handles[16:19], ctypes.byref(ws), ctypes.byref(ex))
        finally:
            for h in handles:
                if h:
                    acl.aclDestroyTensor(h)

    out = torch.empty_like(args[0])
    base = list(args) + [None, None, None, out, args[8], args[10]]
    assert call_ws(base) == 0

    cpu_q, opt_q = cpu_inputs(geometry=(2048, 16, 32), lengths=(4,), pages=(1,), window=4, modes=(True, True, True))
    args_q, scales_q = device_inputs(torch_npu, cpu_q, opt_q)
    base_q = list(args_q) + [
        scales_q["qkvz_scale"],
        scales_q["ba_scale"],
        scales_q["o_scale"],
        torch.empty_like(args_q[0]),
        args_q[8],
        args_q[10],
    ]
    assert call_ws(base_q) == 0

    # 8 malformed host inputs that must all fail with non-zero aclnnStatus
    bad_cases = [
        (base, 1, torch.empty((128, 2048), dtype=torch.bfloat16, device=args[0].device)),
        (base, 2, torch.empty((16, 2048), dtype=torch.bfloat16, device=args[0].device)),
        (base, 3, torch.empty((128, 4096), dtype=torch.bfloat16, device=args[0].device)),
        (base, 6, torch.empty((16,), dtype=torch.float32, device=args[0].device)),
        (base, 7, torch.empty((64,), dtype=torch.bfloat16, device=args[0].device)),
        (base, 13, torch.empty((12288,), dtype=torch.bfloat16, device=args[0].device)),
        (base_q, 13, None),
        (base_q, 13, torch.empty((128,), dtype=torch.bfloat16, device=args[0].device)),
    ]
    for template, idx, replacement in bad_cases:
        mutated = list(template)
        mutated[idx] = replacement
        assert call_ws(mutated) != 0, f"Host failed to reject malformed input at index {idx}"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("fp32", [False, True])
def test_paged_graph_reuses_slots(aot_runtime, fp32):
    import torch_npu

    cpu, options = cpu_inputs(
        lengths=(1, 3),
        pages=(17, 2),
        checkpoint_fp32=fp32,
        modes=(fp32, False, False),
    )
    args, scales = device_inputs(torch_npu, cpu, options)
    shared, _, _ = _shared_caches(args)
    shared[12] = args[12].clone()

    def verify():
        return mega_gdn_decode(*shared, **scales, backend="ascendc")

    verify()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured_output = verify()
    for ids in ((17, 2), (9, 17)):
        for index in (8, 10):
            shared[index].copy_(args[index])
        args[12].copy_(torch.tensor(ids, dtype=args[12].dtype))
        shared[12].copy_(args[12])
        graph.replay()
        expected = mega_gdn_decode(*args, **scales, backend="ascendc")
        torch.testing.assert_close(captured_output.cpu(), expected.cpu(), atol=0.005, rtol=0.015)
        _assert_caches(shared, args)


def test_arch22_kernels_declare_capture_safe():
    import flashinfer.npu as finpu
    from flashinfer.runtime import GraphCapability

    for soc in ("Ascend910B", "Ascend910C"):
        kernel_id = f"ascendc/qwen/mega_gdn_decode/catlass/op_package/{soc}"
        capability, updates = finpu.graph_requirements(kernel_id)
        assert capability == GraphCapability.CAPTURE_SAFE
        assert updates == ()
