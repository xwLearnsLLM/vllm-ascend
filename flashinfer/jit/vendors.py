"""Publish the installation's vendor paths before the device initialises.

``ASCEND_CUSTOM_OPP_PATH`` is read once, when the NPU device initialises, so a
path appended after that point has no effect. ``load_op_packages`` runs at first
operator use, which is always after the caller has moved tensors onto the
device. Publishing at import keeps the bundled vendors inside that window.

``load_op_packages`` still verifies every package before it loads one; this
module only makes the paths visible, and only for the payload that ships inside
this installation.
"""

from __future__ import annotations

import os
from pathlib import Path

_published = None

#: Descriptors backing the /proc aliases; closing one unpublishes its vendor.
_descriptors = []

_VENDOR_PARTS = ("packages", "vendors")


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


def _registration_path(package, vendor, keep):
    """Dot-free path for ``vendor``, needed because paths are cut at the first dot.

    An installed package normally sits under ``python3.11``. A ``/proc``
    file-descriptor alias names ``package`` without a dot; the vendor keeps its
    own name as the last component. ``keep`` holds the descriptor open for the
    process, because the alias dies with it.
    """
    if "." not in str(vendor):
        return vendor
    descriptor = os.open(package, os.O_RDONLY | os.O_DIRECTORY)
    keep.append(descriptor)
    return Path("/proc", str(os.getpid()), "fd", str(descriptor), *_VENDOR_PARTS, vendor.name)


def publish_bundled_vendors():
    """Put this installation's AOT vendors on ``ASCEND_CUSTOM_OPP_PATH``.

    Returns the published paths. Runs once per process; a second call reports
    what the first published. Only vendors built for the local SoC are
    published, so one wheel can carry several chips without their equally named
    vendors colliding.
    """
    global _published
    if _published is not None:
        return _published
    _published = []
    soc = _local_soc()
    if soc is None:
        return _published
    keep = []
    paths = []
    for package, vendor in _bundled_vendors(soc):
        try:
            path = _registration_path(package, vendor, keep)
        except OSError:
            continue  # load_op_packages reports this package later.
        if path.is_dir():
            paths.append(str(path))
    if not paths:
        for descriptor in keep:
            os.close(descriptor)
        return _published
    inherited = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    merged = [*paths, *(p for p in inherited.split(os.pathsep) if p)]
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(merged))
    _published = paths
    _descriptors.extend(keep)
    return _published
