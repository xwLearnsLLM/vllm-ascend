"""Explicit build of the Torch/ACLNN host adapter; no build runs on import.

Building reads Torch's version strings and link paths; it never runs an
operator. torch_npu is therefore resolved, not imported, and callers that drive
these functions themselves should set ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``
before importing torch, so a build host needs no driver and no card.

The two resolvers below are the one part of this module the runtime also calls:
whatever records a version here has to be what checks it there.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def torch_npu_root():
    """Locate the installed torch_npu without importing it.

    Importing the package runs its native extension, which loads the whole ACL
    stack and ends at a driver library. Building reads headers and link paths
    off disk, so resolving the module is enough and keeps a build host free of
    the driver. ``find_spec`` stops after the search phase, before any module
    body executes.
    """
    import importlib.util

    spec = importlib.util.find_spec("torch_npu")
    if spec is None or not spec.origin:
        raise RuntimeError("torch_npu is not installed")
    return Path(spec.origin).resolve().parent


def torch_npu_version():
    """Read the installed version from package metadata rather than the module.

    Every comparison against a recorded version has to come from here too, or a
    build and the run that checks it could read the string from two sources.
    """
    return importlib.metadata.version("torch_npu")


def torch_abi():
    if (abi := os.getenv("FLASHINFER_CPU_BUILD_CXX11_ABI")) is not None:
        return dict(torch=importlib.metadata.version("torch"), torch_npu=torch_npu_version(), cxx11_abi=abi == "1")

    import torch

    return dict(torch=torch.__version__, torch_npu=torch_npu_version(), cxx11_abi=torch.compiled_with_cxx11_abi())


def version_release(version):
    """Leading numeric release of a version string: 1.2.3.post4+local -> (1, 2, 3)."""
    head = re.match(r"\d+(?:\.\d+)*", str(version))
    return tuple(int(part) for part in head.group().split(".")) if head else (str(version),)


def torch_abi_compatible(recorded, current=None):
    """Whether a recorded build identity still describes the running Torch stack.

    Post, dev and local segments name rebuilds and vendor drops of one upstream
    release and leave the linked C++ layout alone, so the release numbers and
    the C++ string ABI flag decide. Another release line stays refused: the host
    ELFs inline Torch accessors, so its object layout is built into them.
    """
    current = torch_abi() if current is None else current
    if not isinstance(recorded, dict) or set(recorded) != set(current):
        return False
    return (
        version_release(recorded["torch"]) == version_release(current["torch"])
        and version_release(recorded["torch_npu"]) == version_release(current["torch_npu"])
        and recorded["cxx11_abi"] == current["cxx11_abi"]
    )


def bundle_adapter(output_dir, *, directory=None):
    """Copy a verified, compatible prebuilt bridge without invoking a compiler."""
    from ._native import verified_adapter

    library, manifest = verified_adapter(directory)
    root = Path(__file__).resolve().parents[2]
    source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    if not source.is_file():
        source = Path(__file__).resolve().parents[1] / "data/build/csrc/aclnn_torch_adapter/adapter.cpp"
    if json.loads(manifest.read_text()).get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
        raise RuntimeError("Prebuilt ACLNN Torch adapter source identity mismatch; rebuild the adapter")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for path in (library, manifest):
        shutil.copyfile(path, destination / path.name)
    return tuple(destination / path.name for path in (library, manifest))


def _compile(source, library, includes, extra_sources=(), *, cann_root=None, compiler=None):
    import sysconfig

    from .._cxx import cxx_standard

    if "FLASHINFER_CPU_BUILD_CXX11_ABI" in os.environ:
        root = Path(importlib.metadata.distribution("torch").locate_file("torch"))
        torch_includes = [root / "include", root / "include/torch/csrc/api/include"]
        torch_libs = [root / "lib"]
    else:
        from torch.utils.cpp_extension import include_paths, library_paths

        torch_includes, torch_libs = include_paths(), library_paths()

    cann = Path(cann_root or os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    npu = torch_npu_root()
    compiler = compiler or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("Building the ACLNN Torch adapter requires c++")
    command = [
        compiler,
        "-std=" + cxx_standard(compiler),
        "-O2",
        "-g0",
        "-fPIC",
        "-fvisibility=hidden",
        "-shared",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch_abi()["cxx11_abi"])),
        str(source),
        *map(str, extra_sources),
        "-o",
        str(library),
    ]
    for include in [*includes, *torch_includes, npu / "include", cann / "include", sysconfig.get_path("include")]:
        command += ["-I", str(include)]
    for directory in [*torch_libs, npu / "lib", cann / "lib64"]:
        command += ["-L", str(directory)]
    command += [
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-ltorch_npu",
        "-lascendcl",
        "-ldl",
        "-Wl,-rpath,$ORIGIN/../../../torch/lib:$ORIGIN/../../../torch_npu/lib",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError("ACLNN adapter compilation failed:\n" + result.stdout)


def build_package_call(source, destination, source_root, *, cann_root=None, compiler=None):
    headers = Path(source_root) / "csrc/aclnn_torch_adapter"
    _compile(source, destination, [headers], [headers / "NPUBridge.cpp"], cann_root=cann_root, compiler=compiler)


def build_adapter(output_dir, *, source_root=None):
    abi = torch_abi()
    root = Path(source_root) if source_root else Path(__file__).resolve().parents[2]
    source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    if not source.is_file():
        root = Path(__file__).resolve().parents[1] / "data/build"
        source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aclnn-build-", dir=destination) as temporary:
        library = Path(temporary) / "libflashinfer_aclnn.so"
        _compile(source, library, [source.parent])
        metadata = dict(
            schema_version=1,
            library=library.name,
            submission="torch_npu_task_queue",
            sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            torch_version=abi["torch"],
            torch_npu_version=abi["torch_npu"],
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            call_header_sha256=hashlib.sha256((source.parent / "call.h").read_bytes()).hexdigest(),
        )
        manifest = Path(temporary) / "manifest.json"
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        # Rebuilding must not overwrite an inode mapped by an existing process.
        os.replace(library, destination / library.name)
        os.replace(manifest, destination / manifest.name)
    return tuple(destination / name for name in ("libflashinfer_aclnn.so", "manifest.json"))


if __name__ == "__main__":
    # Set before torch is imported anywhere below; see the module docstring.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    options = parser.parse_args()
    for path in build_adapter(options.output_dir):
        print(path)
