"""Host bridge for the mHC kernel of DeepGEMM compiled at run time.

The public entry of the operator uses this path unless ``FLASHINFER_NPU_JIT_DISABLE=1`` is set. The first
call compiles ``op_jit/bridge.cpp`` into a Python module with a host compiler that has ``<format>`` and
keeps it under the cache directory of the framework; the module then compiles the kernel of each shape
with the bisheng compiler of CANN the first time the shape is used. When the tool chain is not available
the caller falls back to the operator package.
"""

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from threading import Lock


_MODULE_NAME = "_flashinfer_deepseek_v4_1_mega_mhc_shape_jit"
_KERNEL_DIR = Path("csrc/kernels/models/deepseek_v4_1/mega_mhc")
_extension_lock = Lock()
_loaded_extension = None


class ShapeJitUnavailable(RuntimeError):
    """The tool chain of the run-time compiler is not available on this machine."""


def _source_directory():
    from flashinfer._resources import data_root, source_root

    root = source_root() or data_root() / "build"
    directory = root / _KERNEL_DIR
    if not (directory / "op_jit/bridge.cpp").is_file():
        raise ShapeJitUnavailable(f"the sources of the mHC JIT are missing from {directory}")
    return directory


def _cann_root():
    location = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if not location:
        raise ShapeJitUnavailable("the mHC JIT requires ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME")
    cann = Path(location).resolve()
    if not (cann / "bin/bisheng").is_file() or not (cann / "bin/ld.lld").is_file():
        raise ShapeJitUnavailable(f"the mHC JIT requires the bisheng compiler and ld.lld of CANN under {cann}")
    return cann


def _host_compiler(cann):
    configured = os.environ.get("FLASHINFER_MHC_CXX") or os.environ.get("CXX")
    candidates = (
        (configured,)
        if configured
        else (
            "c++",
            str(cann / "tools/hcc/bin/aarch64-target-linux-gnu-g++"),
        )
    )
    for candidate in candidates:
        compiler = shutil.which(candidate)
        if compiler is None:
            continue
        probe = subprocess.run(
            [compiler, "-std=c++20", "-fsyntax-only", "-x", "c++", "-"],
            input='#include <format>\nvoid probe() { (void)std::format("{}", 1); }\n',
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
            check=False,
        )
        if probe.returncode == 0:
            return compiler
    raise ShapeJitUnavailable(
        "the mHC JIT requires a C++20 host compiler with std::format. Set FLASHINFER_MHC_CXX to that compiler."
    )


def _cache_identity(directory, cann, compiler, torch, torch_npu):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(subprocess.check_output([compiler, "--version"], timeout=30))
    for value in (
        compiler,
        str(cann),
        sys.implementation.cache_tag,
        torch.__version__,
        torch_npu.__version__,
        str(torch.compiled_with_cxx11_abi()),
        str(torch.__file__),
        str(torch_npu.__file__),
    ):
        digest.update(os.fsencode(value))
        digest.update(b"\0")
    for path in (Path(compiler), cann / "bin/bisheng", cann / "bin/ld.lld"):
        info = path.stat()
        digest.update(f"{info.st_size}:{info.st_mtime_ns}\n".encode())
    for path in sorted((cann / "share/info").glob("*/version.info")):
        digest.update(path.read_bytes())
    for source in (directory / "op_jit", directory / "op_kernel/deep_gemm"):
        for path in sorted(source.rglob("*")):
            if path.is_file():
                digest.update(path.relative_to(directory).as_posix().encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _compile_bridge(directory, cann, compiler, torch, torch_npu, destination):
    from torch.utils.cpp_extension import include_paths, library_paths

    npu_root = Path(torch_npu.__file__).resolve().parent
    host = directory / "op_jit"
    include_dirs = (
        directory / "op_kernel",
        host / "vendor/deep-jit/include",
        *include_paths(),
        npu_root / "include",
        npu_root / "include/third_party/acl/inc",
        cann / "include",
        sysconfig.get_path("include"),
    )
    libraries = (*library_paths(), npu_root / "lib", cann / "lib64")
    command = [
        compiler,
        "-std=c++20",
        "-O2",
        "-g0",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-pthread",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch.compiled_with_cxx11_abi())),
        "-DTORCH_EXTENSION_NAME=" + _MODULE_NAME,
        *(f"-I{path}" for path in include_dirs),
        str(host / "bridge.cpp"),
        "-o",
        str(destination),
        *(f"-L{path}" for path in libraries),
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_python",
        "-lc10",
        "-ltorch_npu",
        "-lascendcl",
        "-ldl",
        *(f"-Wl,-rpath,{path}" for path in libraries),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ShapeJitUnavailable("the host bridge of the mHC JIT could not be compiled:\n" + result.stdout)


def _load_extension():
    import fcntl
    import torch
    import torch_npu

    from flashinfer import config

    directory = _source_directory()
    cann = _cann_root()
    compiler = _host_compiler(cann)
    identity = _cache_identity(directory, cann, compiler, torch, torch_npu)
    cache = Path(config.cache_dir()) / "deepseek_v4_1/mega_mhc_shape_jit" / identity
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    binary = cache / (_MODULE_NAME + sysconfig.get_config_var("EXT_SUFFIX"))
    with (cache / "build.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(prefix="bridge-", dir=cache) as temporary:
                staged = Path(temporary) / binary.name
                _compile_bridge(directory, cann, compiler, torch, torch_npu, staged)
                os.replace(staged, binary)
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, binary)
    if spec is None or spec.loader is None:
        raise ShapeJitUnavailable(f"the host bridge of the mHC JIT could not be loaded from {binary}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.initialize(str(directory / "op_kernel"), str(cache / "kernels"))
    return module


def _extension():
    """The loaded module; the tool chain is looked for once per process, so a missing one is not retried."""
    global _loaded_extension
    with _extension_lock:
        if isinstance(_loaded_extension, ShapeJitUnavailable):
            raise _loaded_extension
        if _loaded_extension is None:
            try:
                _loaded_extension = _load_extension()
            except ShapeJitUnavailable as error:
                _loaded_extension = error
                raise
    return _loaded_extension


ATTRIBUTES = (
    "sinkhorn_iters",
    "rmsnorm_eps",
    "hc_norm_eps",
    "hc_pre_eps",
    "hc_post_scale",
    "sinkhorn_eps",
    "rmsnorm_scale",
    "y_sf_layout",
    "y_bf16",
    "y_fp8",
    "y_fp4",
    "y_fp4_sf_layout",
)


def launch(inputs, attributes, outputs=None):
    """Launch the kernel of this shape on the current stream; the outputs are allocated unless given.

    ``inputs`` are the nine input tensors of the operator and ``attributes`` its attributes by the
    names of the public interface. ``ShapeJitUnavailable`` is raised when the tool chain is missing.
    """
    import torch
    import torch_npu

    from flashinfer.runtime.targets import canonical_soc_model

    if inputs[0].device.type != torch._C._get_privateuse1_backend_name():
        raise ValueError("the mHC JIT requires NPU tensors")
    if canonical_soc_model(torch.npu.get_device_name(inputs[0].device)) != "Ascend950":
        raise ValueError("the mHC JIT requires Ascend950")
    tensors = inputs if outputs is None else inputs + tuple(outputs)
    if any(torch_npu.get_npu_format(tensor) != 2 for tensor in tensors):
        raise ValueError("the mHC JIT requires ND tensors")
    extension = _extension()
    try:
        return extension.launch(*inputs, *(attributes[name] for name in ATTRIBUTES), outputs)
    except RuntimeError as error:
        if type(error).__name__ != "ShapeJitUnavailable":
            raise
        raise ShapeJitUnavailable(str(error)) from None
