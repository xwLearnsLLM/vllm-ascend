"""Keep the seven-output ACLNN ABI and load independent mixed-core FP4 images."""

import ctypes as C
import os
from functools import lru_cache
from threading import Lock

from flashinfer.jit.tensor_adapter import package_tensor_runner

_load_lock = Lock()

# Process-wide opt-in. Read before any eager warmup so capture reuses exactly
# the same cached plan. Keep every original image available for comparison.
_OPT36 = os.environ.get("FLASHINFER_MHC_FP4_OPT36") == "1"
_STATIC36 = (1, 16, 32, 64, 96, 128, 192, 224, 256, 288, 384, 512, 576, 768, 864, 1024, 1152)


def _check(status, operation):
    if status:
        raise RuntimeError(f"MegaMHC FP4 {operation} failed with ACL status {status}")


def _require_eager_load():
    import torch_npu

    if torch_npu.npu.is_current_stream_capturing():
        raise RuntimeError("Warm up MegaMHC FP4 AOT with the same device, shape and layout before NPUGraph capture")


@lru_cache(maxsize=None)
def _bridge(directory):
    _require_eager_load()
    library = directory / "libmhc_fp4_launch.so"
    if not library.is_file():
        raise RuntimeError("MegaMHC FP4 requires a package built with the mhc_fp4 binaries")
    api = C.CDLL(os.fsencode(library))
    api.fi_mhc_plan.argtypes = (
        C.c_uint32,
        C.c_uint32,
        C.POINTER(C.c_uint32),
        C.POINTER(C.c_uint32),
        C.POINTER(C.c_uint64),
    )
    api.fi_mhc_load.argtypes = (C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p))
    api.fi_mhc_launch_v2.argtypes = (
        C.c_void_p,
        C.c_void_p,
        C.c_uint32,
        C.c_uint32,
        C.c_uint32,
        C.POINTER(C.c_void_p),
        C.c_uint32,
        C.POINTER(C.c_float),
        C.c_uint32,
        C.c_uint32,
        C.c_uint32,
    )
    return api


@lru_cache(maxsize=2048)
def _plan(api, device, tokens, hidden):
    cores, lanes, size = C.c_uint32(), C.c_uint32(), C.c_uint64()
    _check(api.fi_mhc_plan(tokens, hidden, C.byref(cores), C.byref(lanes), C.byref(size)), "plan")
    return cores.value, lanes.value, size.value


@lru_cache(maxsize=None)
def _load(directory, api, device, entry):
    binary, function = C.c_void_p(), C.c_void_p()
    status = api.fi_mhc_load(
        os.fsencode(directory / (entry + ".o")), entry.encode(), C.byref(binary), C.byref(function)
    )
    _check(status, f"load {entry}")
    return binary, function


@lru_cache(maxsize=2048)
def _launch_plan(directory, api, device, tokens, hidden, row, store_fp8):
    """Cache only the image and its launch geometry. Never retain tensors or streams."""
    # This cached function only runs on a miss. Loading device code or querying
    # hardware during capture would make a cold graph depend on host activity.
    _require_eager_load()
    cores, lanes, size = _plan(api, device, tokens, hidden)
    entry = f"mhc_fp4_{cores}_{lanes}_{hidden}_{int(row)}"
    if cores == 28 and hidden == 5120:
        if tokens in (1, 16, 32, 64, 128, 192, 256, 384, 512) or (tokens == 224 and store_fp8):
            # Both 16 and 32 use one full M16 stage with the same Norm/Mix tiling.
            entry += f"_t{32 if tokens == 16 else tokens}"
        if not store_fp8:
            entry += "_no_fp8"
    elif cores == 32:
        if hidden == 5120:
            # T224 and T256 share two M32 waves. All aligned multi-chunk
            # launches have eight resident stages and read the actual length.
            if tokens in (1, 16, 32, 64, 96, 128, 192, 224, 256, 384, 512, 1024):
                plan = 256 if tokens == 224 else tokens
                entry += f"_t{plan}"
            elif tokens > 1024 and tokens % 32 == 0:
                entry += "_t2048"
        elif hidden == 4608 and lanes == 8 and tokens in (1024, 1536, 1792, 2048):
            entry += f"_t{tokens}"
        elif hidden == 7168 and lanes == 4 and tokens == 1024:
            entry += "_t1024"
    elif cores == 36 and _OPT36 and hidden in (4608, 5120):
        entry += "_opt36"
        if (hidden == 5120 and tokens in _STATIC36) or (hidden == 4608 and tokens == 1024):
            entry += f"_t{tokens}"
    # Load both handles during eager warmup. Capture must not trigger device code loading.
    short_graph = (cores == 32 or (cores == 36 and _OPT36)) and hidden == 5120 and tokens in (1, 16, 32, 64)
    with _load_lock:
        _, function = _load(directory, api, device, entry)
        graph_function = _load(directory, api, device, entry + "_graph")[1] if short_graph else None
    return cores, size, entry, function, graph_function


def _fp4(directory, tensors, attributes, layout):
    import torch
    import torch_npu

    from flashinfer.operators.models.deepseek_v4_1.mega_mhc.operator import sf_view

    x = tensors[0]
    device = x.device
    if len(tensors) != 18 or device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError("MegaMHC FP4 requires nine inputs and nine outputs on NPU")
    get_format = torch_npu.get_npu_format
    if any(v.device != device or not v.is_contiguous() or get_format(v) != 2 for v in tensors):
        raise ValueError("MegaMHC FP4 requires contiguous ND tensors on the same NPU")
    tokens, hidden = x.shape
    row = layout == "row"
    with torch.npu.device(device.index):
        api = _bridge(directory)
        capturing = torch_npu.npu.is_current_stream_capturing()
        cores, size, entry, function, graph_function = _launch_plan(
            directory, api, device.index, tokens, hidden, row, attributes["yFp8"]
        )
        # Allocate on the current stream. Concurrent launches never share workspace.
        workspace = torch.empty(size, device=device, dtype=torch.uint8)
        pointers = (C.c_void_p * 19)(*(v.data_ptr() for v in tensors), workspace.data_ptr())
        convert_sf = attributes["yFp8"] and attributes["ySfLayout"] == "col"
        if not attributes["yFp8"]:
            pointers[14] = pointers[15] = None
        elif convert_sf:
            # Only FP4 layout specializes the image. FP8 defaults to row-major.
            temporary = torch.empty((tokens, hidden // 64), device=device, dtype=torch.int16)
            pointers[15] = temporary.data_ptr()
        values = (C.c_float * 6)(
            attributes["rmsnormEps"],
            attributes["hcNormEps"],
            attributes["hcPreEps"],
            attributes["hcPostScale"],
            attributes["sinkhornEps"],
            attributes["rmsnormScale"],
        )
        stream = torch.npu.current_stream(device.index)
        graph_args = capturing and graph_function is not None
        # Mode 1 uses eight graph slots. Mode 2 is the opt-in 36-core short
        # launch with two slots. Mode 0 preserves the baseline argument ABI.
        short36 = cores == 36 and _OPT36 and hidden == 5120 and tokens <= 384 and tokens in _STATIC36
        status = api.fi_mhc_launch_v2(
            graph_function if graph_args else function,
            stream.npu_stream,
            cores,
            tokens,
            hidden,
            pointers,
            attributes["sinkhornIters"],
            values,
            attributes["yBf16"],
            row,
            1 if graph_args else (2 if short36 else 0),
        )
        _check(status, f"launch {entry}")
        if convert_sf:
            sf_view(tokens, hidden, tensors[15]).copy_(temporary)
        if not capturing and os.environ.get("ASCEND_LAUNCH_BLOCKING") in ("1", "true", "True"):
            stream.synchronize()


def make_runner(module, spec, recipe):
    adapter = package_tensor_runner(module, recipe, spec=spec)
    directory = module.vendor_path / "mhc_fp4"

    def run(*tensors, fp4_layout=None, **attributes):
        if fp4_layout is None:
            return adapter(*tensors, **attributes)
        return _fp4(directory, tensors, attributes, fp4_layout)

    return run
