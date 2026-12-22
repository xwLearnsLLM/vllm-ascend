"""Load the fixed-shape DSV4.1 BF16 GEMM from the Ascend C package."""

import ctypes as C
import os
from functools import lru_cache
from threading import Lock

from flashinfer.jit.tensor_adapter import package_tensor_runner

_load_lock = Lock()


class _TilingData(C.Structure):
    _fields_ = (
        *((name, C.c_uint64) for name in ("a", "b", "d", "bias", "stride_a", "stride_b", "stride_d")),
        *(
            (name, C.c_uint32)
            for name in (
                "m",
                "n",
                "num_cores",
                "block_m",
                "block_n",
                "block_k",
                "mad_m",
                "mad_n",
                "mad_k",
                "l1_stages",
                "l0_stages",
                "epilogue_stages",
                "load_a",
                "load_b",
                "store_d",
                "major_a",
                "major_b",
                "accumulate",
                "fp32",
                "resident_a",
                "resident_b",
            )
        ),
        ("alpha", C.c_float),
    )


def _check(api, status):
    if status:
        detail = api.fi_bf16_error().decode(errors="replace")
        raise RuntimeError(f"DeepSeek BF16 GEMM failed ({status}): {detail}")


@lru_cache(maxsize=None)
def _core_count(api, device):
    cores = C.c_uint32()
    _check(api, api.fi_bf16_core_count(C.byref(cores)))
    return cores.value


@lru_cache(maxsize=None)
def _kernel(directory, api, device, entry):
    binary, function = C.c_void_p(), C.c_void_p()
    _check(
        api,
        api.fi_bf16_load(os.fsencode(directory / (entry + ".o")), entry.encode(), C.byref(binary), C.byref(function)),
    )
    return binary, function


@lru_cache(maxsize=2048)
def _plan(api, m, n, cores, aligned):
    # The selector uses D's address only to check 32-byte direct-store alignment.
    data = _TilingData(d=32 if aligned else 1)
    direct = C.c_int()
    _check(api, api.fi_bf16_prepare(C.byref(data), m, n, cores, C.byref(direct)))
    suffix = "direct" if direct.value else "mixed"
    return bytes(data), f"bf16_gemm_{n}_5120_{suffix}"


def _bridge(directory):
    if C.sizeof(_TilingData) != 144:
        raise RuntimeError("Invalid DeepSeek BF16 GEMM host tiling ABI")
    api = C.CDLL(str(directory / "libbf16_launch.so"))
    api.fi_bf16_error.argtypes = ()
    api.fi_bf16_error.restype = C.c_char_p
    api.fi_bf16_core_count.argtypes = (C.POINTER(C.c_uint32),)
    api.fi_bf16_core_count.restype = C.c_int
    api.fi_bf16_prepare.argtypes = (
        C.POINTER(_TilingData),
        C.c_uint32,
        C.c_uint32,
        C.c_uint32,
        C.POINTER(C.c_int),
    )
    api.fi_bf16_prepare.restype = C.c_int
    api.fi_bf16_load.argtypes = (C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p))
    api.fi_bf16_load.restype = C.c_int
    api.fi_bf16_launch.argtypes = (C.c_void_p, C.c_void_p, C.POINTER(_TilingData))
    api.fi_bf16_launch.restype = C.c_int
    return api


def make_runner(module, spec, recipe):
    import torch

    adapter = package_tensor_runner(module, recipe, spec=spec)
    directory = module.vendor_path / "bf16_direct"
    api = _bridge(directory)

    def run(a, b, d):
        adapter._validate_storage((a, b, d))
        m, n = d.shape
        device = d.device
        with torch.npu.device(device):
            cores = _core_count(api, device.index)
            payload, entry = _plan(api, m, n, cores, d.data_ptr() % 32 == 0)
            data = _TilingData.from_buffer_copy(payload)
            data.a, data.b, data.d = a.data_ptr(), b.data_ptr(), d.data_ptr()
            with _load_lock:
                _, function = _kernel(directory, api, device.index, entry)
            stream = torch.npu.current_stream(device)
            _check(api, api.fi_bf16_launch(function, stream.npu_stream, C.byref(data)))
            if os.environ.get("ASCEND_LAUNCH_BLOCKING", "").lower() in ("1", "true", "yes"):
                torch.npu.synchronize(device)

    return run
