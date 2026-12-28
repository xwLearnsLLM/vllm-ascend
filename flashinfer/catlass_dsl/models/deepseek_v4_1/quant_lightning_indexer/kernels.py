# pylint: disable=undefined-all-variable
"""QLI CATLASS DSL kernel entry facade and shared kernel launch helpers.

Kernel implementations live in the flat sibling modules ``_pack.py`` (metadata
packing and scheduling), ``_score.py`` (MXFP4 paged scoring, block priorities
and dense schedule) and ``_select.py`` (token/block TopK selection).  This
module is the single lazy-loading entry: it re-exports the stage callables and
owns the shared metadata warm-launch helpers.
and the locked stage loader (formerly ``stages.py``).

* metadata packing/scheduling: ``build_pack_schedule`` / ``fill_pack_plan``;
* MXFP4 paged scoring (also emits eight-token block priorities in the same
  fused launch): ``launch_dense_fused`` and ``build_dense_schedule``;
* token/block TopK selection: ``select_logits``.
"""

from collections import namedtuple
from threading import Lock

from contextlib import nullcontext
import ctypes
from ctypes import addressof, c_uint64

import torch

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as _npu_stream
except ImportError:
    try:
        from torch_npu._C import _npu_getCurrentRawStream as _npu_stream
    except ImportError:
        _npu_stream = None

try:
    from torch_npu._C import _npu_getCurrentRawStream as _npu_stream_wait
except ImportError:
    _npu_stream_wait = None

_DRAIN = None


def metadata_device(device):
    if torch.npu.current_device() == device.index:
        return nullcontext()
    return torch.npu.device(device)


def metadata_stream(device):
    if _npu_stream is not None:
        return _npu_stream(device.index)
    return torch.npu.current_stream(device).npu_stream


def resolve_drain_stream():
    """Return the cached stream-drain callable, initializing it on first use."""
    global _DRAIN
    if _DRAIN is None:
        try:
            from flashinfer.catlass_dsl._launcher import _load_launcher

            _DRAIN = _load_launcher().drain_stream
        except Exception:
            _DRAIN = False
    if _DRAIN:
        return _DRAIN

    def drain_fallback():
        if _npu_stream_wait is not None:
            _npu_stream_wait(torch.npu.current_device())
        else:
            _ = torch.npu.current_stream().npu_stream

    return drain_fallback


def drain_current_stream():
    """Flush pending TorchNPU host submissions onto the current stream.

    Direct ACL launches bypass TorchNPU's host task queue, so the queue must be
    drained first to keep ordering with preceding PyTorch ops on the same
    stream. Only host submission is drained; the device is not synchronized.
    """
    resolve_drain_stream()()


def bind_metadata_kernel(artifact, argument_count):
    """Use the compiler's pointer ABI if it matches the fast launch layout."""
    try:
        from acl import rt
        from catlass.base_dsl.runtime.ascend import check_acl_errors
        from catlass.execution import load_binary
    except ImportError:
        return artifact

    module = getattr(artifact, "jit_module", None)
    config = getattr(module, "print_config", None)
    abi = getattr(getattr(artifact, "execution_args", None), "abi_packer", None)
    if (
        config is None
        or config.uses_scalar_print
        or config.uses_tensor_print
        or config.print_argument_layout
        or config.simt_print_formats is not None
        or abi is None
        or artifact.max_ub_bytes
        or abi.logical_count != argument_count
        or abi.memref_runs
        or len(abi.slots) != argument_count
    ):
        return artifact

    slots = abi.slots
    if len(slots) != argument_count:
        return artifact
    all_pointer = True
    spans = []
    for index, slot in enumerate(slots):
        kind = slot.argument.kind.value
        if slot.logical_index != index or slot.start < 0 or slot.end > abi.host_size:
            return artifact
        if kind == "pointer":
            if slot.end - slot.start != 8:
                return artifact
            if slot.start != 8 * index or slot.end != 8 * (index + 1):
                all_pointer = False
        elif kind == "scalar":
            all_pointer = False
            if slot.end - slot.start not in (4, 8):
                return artifact
        else:
            return artifact
        spans.append((slot.start, slot.end))
    spans.sort()
    previous_end = 0
    for start, end in spans:
        if start < previous_end:
            return artifact
        previous_end = end
    if all_pointer and abi.host_size != 8 * argument_count:
        return artifact

    _, function_handle = load_binary(
        entrypoint=artifact.entrypoint, kernel_mode=artifact.kernel_mode, kernel_binary_path=artifact.kernel_binary_path
    )
    payload_size = abi.host_size
    launch_native = rt.launch_kernel_with_host_args
    if all_pointer:
        buffer_type = c_uint64 * argument_count

        def launch_pointer(*tensors, block_num, stream):
            payload = buffer_type(*(tensor.data_ptr() for tensor in tensors))
            drain_current_stream()
            status = launch_native(function_handle, block_num, stream, [], addressof(payload), payload_size, [], 0)
            if status:
                check_acl_errors(status, "acl.rt.launch_kernel_with_host_args")

        launch_pointer._qli_pointer_only = True
        return launch_pointer

    plans = tuple((slot.start, slot.argument.kind.value == "pointer", slot.end - slot.start) for slot in slots)
    scalar_types = {4: ctypes.c_int32, 8: ctypes.c_int64}

    def launch_scalar(*args, block_num, stream):
        payload = (ctypes.c_uint8 * payload_size)()
        for (start, is_pointer, width), arg in zip(plans, args):
            if is_pointer:
                ctypes.c_uint64.from_buffer(payload, start).value = arg.data_ptr()
            else:
                scalar_types[width].from_buffer(payload, start).value = int(arg)
        drain_current_stream()
        status = launch_native(function_handle, block_num, stream, [], ctypes.addressof(payload), payload_size, [], 0)
        if status:
            check_acl_errors(status, "acl.rt.launch_kernel_with_host_args")

    launch_scalar._qli_prebake = (launch_native, function_handle, payload_size, plans)
    return launch_scalar


_Stages = namedtuple("_Stages", ("select_logits", "launch_dense_internal", "select_dual_logits"))

_STAGES_LOCK = Lock()
_STAGES = None


def load_stages():
    """Import and cache the compiled QLI stage callables once."""
    global _STAGES
    if _STAGES is None:
        with _STAGES_LOCK:
            if _STAGES is None:
                from ._select import select_dual_logits, select_logits
                from ._score import _launch_dense_fused

                _STAGES = _Stages(select_logits, _launch_dense_fused, select_dual_logits)
    return _STAGES


_EXPORTS = {
    "CHUNK_ROWS": ("._pack", "CHUNK_ROWS"),
    "build_pack_schedule": ("._pack", "build_pack_schedule"),
    "fill_pack_plan": ("._pack", "fill_pack_plan"),
    "pack_rows_cap": ("._pack", "pack_rows_cap"),
    "build_dense_schedule": ("._score", "build_dense_schedule"),
    "launch_dense_fused": ("._score", "launch_dense_fused"),
    "select_logits": ("._select", "select_logits"),
}

__all__ = list(_EXPORTS)  # pylint: disable=undefined-all-variable


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attribute = target
    value = getattr(import_module(module_name, __package__), attribute)
    globals()[name] = value
    return value
