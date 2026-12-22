"""Load the fixed-shape DSV4.1 MXFP8 GEMM from the Ascend C package."""

import ctypes as C
import os
from functools import lru_cache
from threading import Lock

from flashinfer.jit.tensor_adapter import package_tensor_runner

_load_lock = Lock()


class _TilingData(C.Structure):
    _fields_ = (
        *(
            (name, C.c_uint64)
            for name in (
                "a",
                "b",
                "d",
                "sfa",
                "sfb",
                "bias",
                "sfd",
                "stride_a",
                "stride_b",
                "stride_d",
                "stride_sfd",
            )
        ),
        *(
            (name, C.c_uint32)
            for name in (
                "m",
                "n",
                "k",
                "block_m",
                "block_n",
                "block_k",
                "mad_m",
                "mad_n",
                "mad_k",
                "l1_stages",
                "l0_stages",
                "sf_stages",
                "sf_k_blocks",
                "epilogue_stages",
                "load_a",
                "load_b",
                "store_d",
                "major_a",
                "major_b",
                "accumulate",
                "fp32",
                "num_cores",
            )
        ),
        ("alpha", C.c_float),
    )


def _check(api, status):
    if status:
        detail = api.fi_fp8_error().decode(errors="replace")
        raise RuntimeError(f"DeepSeek FP8 GEMM failed ({status}): {detail}")


@lru_cache(maxsize=None)
def _core_count(api, device):
    cores = C.c_uint32()
    _check(api, api.fi_fp8_core_count(C.byref(cores)))
    return cores.value


@lru_cache(maxsize=None)
def _kernel(directory, api, device, entry):
    binary, function = C.c_void_p(), C.c_void_p()
    _check(
        api,
        api.fi_fp8_load(os.fsencode(directory / (entry + ".o")), entry.encode(), C.byref(binary), C.byref(function)),
    )
    return binary, function


@lru_cache(maxsize=2048)
def _plan(api, m, n, cores, aligned, packed_fp4=False):
    # The selector uses D's address only to check 32-byte direct-store alignment.
    data = _TilingData(d=32 if aligned else 1)
    direct = C.c_int()
    prepare = api.fi_fp4_prepare if packed_fp4 else api.fi_fp8_prepare
    _check(api, prepare(C.byref(data), m, cores, C.byref(direct)))
    suffix = "direct" if direct.value else "mixed"
    precision = "fp4" if packed_fp4 else "fp8"
    return bytes(data), f"{precision}_gemm_{n}_5120_{suffix}"


def _bridge(directory):
    if C.sizeof(_TilingData) != 184:
        raise RuntimeError("Invalid DeepSeek FP8 GEMM host tiling ABI")
    api = C.CDLL(str(directory / "libfp8_launch.so"))
    api.fi_fp8_error.argtypes = ()
    api.fi_fp8_error.restype = C.c_char_p
    api.fi_fp8_core_count.argtypes = (C.POINTER(C.c_uint32),)
    api.fi_fp8_core_count.restype = C.c_int
    api.fi_fp8_prepare.argtypes = (
        C.POINTER(_TilingData),
        C.c_uint32,
        C.c_uint32,
        C.POINTER(C.c_int),
    )
    api.fi_fp8_prepare.restype = C.c_int
    api.fi_fp4_prepare.argtypes = api.fi_fp8_prepare.argtypes
    api.fi_fp4_prepare.restype = C.c_int
    api.fi_fp8_load.argtypes = (C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p))
    api.fi_fp8_load.restype = C.c_int
    api.fi_fp8_launch.argtypes = (C.c_void_p, C.c_void_p, C.POINTER(_TilingData))
    api.fi_fp8_launch.restype = C.c_int
    return api


def _dense_scale(scale):
    rows, columns = scale.shape
    if scale.stride() == (1, rows):
        return scale
    # The model allows padded column-major storage. The kernel uses a dense
    # leading dimension, so copy only when the pitch differs from the row count.
    dense = scale.new_empty((columns, rows)).T
    dense.copy_(scale)
    return dense


def make_runner(module, spec, recipe):
    import torch

    adapter = package_tensor_runner(module, recipe, spec=spec)
    directory = module.vendor_path / "fp8_direct"
    api = _bridge(directory)

    def run(a, b, sfa, sfb, d):
        adapter._validate_storage((a, b, sfa, sfb, d))
        m, n = d.shape
        device = d.device
        with torch.npu.device(device):
            cores = _core_count(api, device.index)
            payload, entry = _plan(api, m, n, cores, d.data_ptr() % 32 == 0, a.dtype == torch.int8)
            data = _TilingData.from_buffer_copy(payload)
            data.a, data.b, data.d = a.data_ptr(), b.data_ptr(), d.data_ptr()
            sfa, sfb = _dense_scale(sfa), _dense_scale(sfb)
            data.sfa, data.sfb = sfa.data_ptr(), sfb.data_ptr()
            with _load_lock:
                _, function = _kernel(directory, api, device.index, entry)
            stream = torch.npu.current_stream(device)
            _check(api, api.fi_fp8_launch(function, stream.npu_stream, C.byref(data)))
            if os.environ.get("ASCEND_LAUNCH_BLOCKING", "").lower() in ("1", "true", "yes"):
                torch.npu.synchronize(device)

    return run
