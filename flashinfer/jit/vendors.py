"""Publish the installation's vendor paths before the device initialises.

``ASCEND_CUSTOM_OPP_PATH`` is read once, when the NPU device initialises, so a
path appended after that point has no effect. ``load_op_packages`` runs at first
operator use, which is always after the caller has moved tensors onto the
device. Publishing at import keeps the bundled vendors inside that window.

``load_op_packages`` still verifies every package before it loads one; this
module only makes the paths visible, and only for the payload that ships inside
this installation.

A published path also leaves this process: tooling that builds against custom
operators reads ``ASCEND_CUSTOM_OPP_PATH`` and records what it finds in its
compile commands. A path that names the process therefore recompiles identical
sources once per worker and once per host. No path published here names the
process: every one of them follows from the installed location alone and reads
the same in every process on every host of one installation.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import tempfile

_published = None

_VENDOR_PARTS = ("packages", "vendors")

#: Overrides the directory holding the dot-free vendor aliases.
_ALIAS_DIR = "FLASHINFER_NPU_VENDOR_ALIAS_DIR"


def _local_soc():
    """Local SoC family, or None when no NPU is usable."""
    try:
        import torch
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            return None
        from ..runtime.hardware import _normalize_soc_model

        # The only query that reads the chip without creating a device context.
        return _normalize_soc_model(str(torch.npu.get_device_name(0)))
    except Exception:
        return None


def _bundled_vendors(soc):
    """``(package, vendor)`` pairs of the bundled packages built for ``soc``."""
    import json

    from .._resources import data_root

    root = data_root() / "op_packages"
    if not root.is_dir():
        return []
    found = []
    for package in sorted(root.iterdir()):
        manifest = package / "manifest.json"
        if not manifest.is_file():
            continue
        try:
            if json.loads(manifest.read_text())["spec"]["target_soc"] != soc:
                continue
        except (ValueError, KeyError, OSError):
            continue
        found.extend((package, v) for v in sorted((package.joinpath(*_VENDOR_PARTS)).glob("*")) if v.is_dir())
    return found


def _alias_bases():
    """Directories that can hold the aliases, in one order on every host.

    ``gettempdir`` answers ``/tmp`` unless the environment names another one,
    which keeps the published path identical across hosts that are configured
    alike. A deployment whose temporary directory differs per host or per job
    names a fixed one through the environment variable above.
    """
    return (tempfile.gettempdir(), os.environ.get("XDG_RUNTIME_DIR"))


def _usable_root(root):
    """``root`` as a private directory of this user's, or None.

    An alias decides which kernels CANN loads, so a directory others can write
    to cannot hold one, and a dot anywhere in the name defeats its purpose.
    """
    if root is None or "." in str(root) or not Path(root).is_absolute():
        return None
    root = Path(root)
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        return None
    return root


def _alias_root():
    """This user's private alias directory, or None when no usable one exists.

    The candidates are fixed and tried in one order, so hosts of one deployment
    settle on the same directory. Each name carries the effective uid, which
    keeps several users on one host in separate roots instead of failing the
    ownership check against each other.
    """
    override = os.environ.get(_ALIAS_DIR)
    if override:
        return _usable_root(override)
    for base in _alias_bases():
        root = _usable_root(Path(base, "flashinfer-vendors-%d" % os.geteuid()) if base else None)
        if root is not None:
            return root
    return None


def stable_vendor_alias(package):
    """Dot-free alias for ``package``, or None when this host cannot hold one.

    The name follows from the package's location alone, so every process on
    every host of one deployment names the same path, and a second installation
    gets its own alias instead of taking this one over. The op-package loader
    registers the same alias for a package this module already published.
    """
    root = _alias_root()
    if root is None:
        return None
    target = str(package)
    alias = root / hashlib.sha256(target.encode()).hexdigest()[:32]
    try:
        alias.symlink_to(target, target_is_directory=True)
    except FileExistsError:
        try:
            if os.readlink(alias) != target:
                return None
        except OSError:
            return None  # Not one of ours; the installed path is published instead.
    except OSError:
        return None
    return alias


def _registration_path(package, vendor):
    """Dot-free path for ``vendor``, needed because paths are cut at the first dot.

    An installed package normally sits under ``python3.11``. The alias names
    ``package`` without a dot; the vendor keeps its own name as the last
    component. A host that holds no alias directory publishes the installed path
    itself: one CANN release reads it whole, and a per-process alias would cost
    every reader of this variable a recompile per process.
    """
    if "." not in str(vendor):
        return vendor
    alias = stable_vendor_alias(package)
    return vendor if alias is None else alias.joinpath(*_VENDOR_PARTS, vendor.name)


def publish_bundled_vendors():
    """Put this installation's AOT vendors on ``ASCEND_CUSTOM_OPP_PATH``.

    Returns the published paths. Runs once per process; a second call reports
    what the first published. Only vendors built for the local SoC are
    published, so one wheel can carry several chips without their equally named
    vendors colliding.
    """
    global _published
    # A CPU wheel build targets an explicit SoC and has no local device.
    if "FLASHINFER_CPU_BUILD_CXX11_ABI" in os.environ:
        return []
    if _published is not None:
        return _published
    _published = []
    soc = _local_soc()
    if soc is None:
        return _published
    paths = []
    for package, vendor in _bundled_vendors(soc):
        path = _registration_path(package, vendor)
        if path.is_dir():
            paths.append(str(path))
    if not paths:
        return _published
    inherited = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    merged = [*paths, *(p for p in inherited.split(os.pathsep) if p)]
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(merged))
    _published = paths
    return _published
