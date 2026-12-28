# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

# Adapted from qli_deepinfer/_metadata_launch.py.
# QSLI changes: support a trailing int32 launch argument in the pointer ABI.

"""Warm launch support for QSLI kernels with pointer arguments and an optional trailing int32."""

from contextlib import nullcontext
from ctypes import addressof, c_uint64, sizeof
from dataclasses import replace
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
from threading import Lock

import torch

from flashinfer.catlass_dsl._launcher import _LauncherBuild

try:
    from torch_npu._C import _npu_getCurrentRawStream
except ImportError:
    _npu_getCurrentRawStream = None


class QsliLauncherBuild(_LauncherBuild):
    """Build the optional QSLI binding independently from the queued launcher."""

    backend_id = "catlass_dsl_qsli"
    path = (
        "csrc/catlass_dsl/models/deepseek_v4_1/quant_sparse_lightning_indexer/"
        "quant_sparse_lightning_indexer_launcher.cpp"
    )
    module = "_flashinfer_catlass_dsl_qsli"
    kernel_id = "catlass_dsl/qsli_host"

    def __init__(self):
        from flashinfer._resources import data_root, source_root

        super().__init__()
        root = source_root() or (data_root() / "build")
        self.source = (root / self.path).read_bytes()

    def declare(self):
        # Inherit toolchain and ABI fingerprints, and identify the private source.
        base = super().declare()
        driver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return replace(
            base,
            source=replace(base.source, locator=self.path),
            input_fingerprints=base.input_fingerprints + (("qsli_driver", driver),),
            kernel_id=self.kernel_id,
            output_path=self.module + ".so",
            entry_points=("PyInit_" + self.module,),
        )


_binding_lock = Lock()


@lru_cache(maxsize=1)
def load_qsli_launcher():
    from flashinfer.jit.build import _build_record
    from flashinfer.jit.cache import DiskJitBuildStore

    builder = QsliLauncherBuild()
    store = DiskJitBuildStore()
    record = _build_record(builder.declare(), backend=builder, store=store)
    spec = importlib.util.spec_from_file_location(builder.module, store.artifact_path(record))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata_device(device):
    """Scope launches to the tensor device and restore the caller's device on exit."""
    if torch.npu.current_device() == device.index:
        return nullcontext()
    return torch.npu.device(device)


def metadata_stream(device):
    """Read the active NPU stream handle at submission time, including after a stream switch."""
    if _npu_getCurrentRawStream is not None:
        return _npu_getCurrentRawStream(device.index)
    return torch.npu.current_stream(device).npu_stream


def bind_metadata_kernel(artifact, argument_count, *, trailing_i32=False):
    """Bind a direct ACL launch for a flat array of pointers and an optional int32.

    Each host slot occupies eight bytes. Fall back to the compiler launcher
    when the kernel needs extra arguments, workspace or a different layout.
    The returned callable retains the compiled handle and repacks live inputs
    for each submission.
    """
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
        or abi.host_size != 8 * argument_count
        or len(abi.slots) != argument_count
    ):
        return artifact

    # An optional trailing scalar occupies the low four bytes of its ABI slot.
    pointer_count = argument_count - int(trailing_i32)
    if trailing_i32:
        last = abi.slots[-1]
        if (
            last.argument.kind.value != "scalar"
            or last.argument.mlir_type != "i32"
            or last.logical_index != pointer_count
            or last.start != 8 * pointer_count
            or last.end != last.start + 4
        ):
            return artifact

    for index, slot in enumerate(abi.slots[:pointer_count]):
        if (
            slot.argument.kind.value != "pointer"
            or slot.logical_index != index
            or slot.start != 8 * index
            or slot.end != 8 * (index + 1)
        ):
            return artifact

    _, function_handle = load_binary(
        entrypoint=artifact.entrypoint, kernel_mode=artifact.kernel_mode, kernel_binary_path=artifact.kernel_binary_path
    )
    buffer_type = c_uint64 * argument_count
    payload_size = sizeof(buffer_type)
    launch_native = rt.launch_kernel_with_host_args

    def launch(*args, block_num, stream):
        """Submit one grid on the supplied stream using the current tensor addresses."""
        # The host-args API copies the pointer array during submission.
        if trailing_i32:
            scalar = args[-1]
            if type(scalar) is not int or not -(1 << 31) <= scalar < (1 << 31):
                return artifact(*args, block_num=block_num, stream=stream)
            # The ABI rounds the last slot to eight bytes. Keep the padding zero.
            payload = buffer_type(*(tensor.data_ptr() for tensor in args[:-1]), scalar & 0xFFFFFFFF)
        else:
            payload = buffer_type(*(tensor.data_ptr() for tensor in args))
        status = launch_native(function_handle, block_num, stream, [], addressof(payload), payload_size, [], 0)
        if status:
            check_acl_errors(status, "acl.rt.launch_kernel_with_host_args")

    launch.qsli_handle = function_handle
    return launch
