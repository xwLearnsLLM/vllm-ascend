"""Prepare CATLASS launches once; fill live GLM tensor and scalar fields on each call."""

from struct import Struct
from threading import Lock

import torch_npu
from catlass import tla

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.catlass_dsl.models.glm_v5._capture import launch_owners
from flashinfer.catlass_dsl.models.glm_v5._paged_kv import bind_tensor, page_shape

_compile_lock = Lock()


class _View:
    """The two dynamic layouts accepted by bind_tensor, without DLPack conversion."""

    __slots__ = ("data_ptr", "shape", "stride")

    def __init__(self, t):
        self.data_ptr = t.data_ptr()  # Includes storage_offset, including for a query chunk.
        if t.is_contiguous():
            self.shape = (t.numel(), 1)
            self.stride = (1, 1)
        else:
            # Only validated, byte-addressed KV pages can have a non-unit outer pitch.
            self.shape = page_shape(t)
            self.stride = (t.stride(0), 1)


def _packet_builder(compiled, count, scalar_types):
    # The compiler owns the ABI. Only specialize complete, canonical GM descriptors
    # followed by the declared scalars. Unknown or projected layouts use CATLASS.
    abi = getattr(compiled.execution_args, "abi_packer", None)
    if len(getattr(abi, "memref_runs", ())) != count or len(getattr(abi, "slots", ())) != len(scalar_types):
        return None
    runs = abi.memref_runs
    for i, run in enumerate(runs):
        if run.logical_index != i or run.value_indices is not None or run.packer.size != 13 * 8:
            return None
    offset = runs[-1].start + runs[-1].packer.size
    cursor = offset
    fmt = "<"
    for i, (slot, dtype) in enumerate(zip(abi.slots, scalar_types)):
        code = {tla.Int32: "i", tla.Int64: "q", tla.Float32: "f"}.get(dtype)
        if (
            not code
            or slot.logical_index != count + i
            or slot.start < cursor
            or slot.end - slot.start != Struct("<" + code).size
        ):
            return None
        fmt += "x" * (slot.start - cursor) + code
        cursor = slot.end
    scalars = Struct(fmt)

    def pack(arguments):
        # No packet, address, shape, pitch or scale survives this invocation.
        packet = bytearray(abi.host_size)
        for run, view in zip(runs, arguments):
            ptr = view.data_ptr
            rows, width = view.shape
            # allocated/aligned/offset, size[4], stride[4], origin[2]
            run.packer.pack_into(
                packet, run.start, ptr, ptr, 0, rows, width, 1, 1, view.stride[0], 1, 1, 1, rows, width
            )
        scalars.pack_into(packet, offset, *arguments[count:])
        return bytes(packet)

    return pack


def _bind(tensors, values, scalar_types):
    return (*map(bind_tensor, tensors), *(dtype(value) for dtype, value in zip(scalar_types, values, strict=True)))


def _prepare(kernel, tensors, values, constants, arch, scalar_types):
    args = _bind(tensors, values, scalar_types)
    compiled = tla.compile(kernel, *args, *constants, options=arch)
    launch = PreparedLaunch(compiled)
    fast_pack = _packet_builder(compiled, len(tensors), scalar_types)
    if fast_pack is not None:
        # Check the complete packet once per compiled signature, before publishing
        # this instance. Keep PreparedLaunch's queue, ownership and stream semantics.
        if fast_pack((*map(_View, tensors), *values)) == launch._pack(args):
            launch._pack = fast_pack
            return launch, True
    return launch, False


def launch_args(cache, kernel, tensors, scalars, constants, arch, *, scalar_types=None):
    # Each kernel owns its cache. Rank is 1 for flat tensors and 2 for pitched pages.
    key = (tensors[0].device.index, tuple((t.dtype, t.is_contiguous()) for t in tensors), constants)
    entry = cache.get(key)
    if entry is None:
        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("Warm up GLM sparse attention with these shapes and options before capture")
        with _compile_lock:
            entry = cache.get(key)
            if entry is None:
                kinds = scalar_types or (tla.Int32,) * len(scalars)
                entry = cache[key] = _prepare(kernel, tensors, scalars, constants, arch, kinds)
    launch, fast = entry
    if fast:
        args = (*map(_View, tensors), *scalars)
    else:
        args = _bind(tensors, scalars, scalar_types or (tla.Int32,) * len(scalars))
    return launch, (args, launch_owners(tensors))
