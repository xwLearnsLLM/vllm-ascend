"""Give only the nightly wheel its dated version and Linux platform tag."""

import platform
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path

from wheel.wheelfile import WheelFile


def replace_field(data, key, value):
    data, count = re.subn(rb"(?m)^" + key + rb": [^\r\n]+", key + b": " + value.encode(), data)
    if count != 1:
        raise ValueError(f"Expected exactly one {key!r} field")
    return data


def package(raw, dest, family, arch, day, version):
    datetime.strptime(day, "%Y%m%d")
    dist = f"flashinfer_ascend_{family}"
    if not re.fullmatch(rf"{dist}-{re.escape(version)}-py3-none-(manylinux_\d+_\d+|linux)_{arch}\.whl", raw.name):
        raise ValueError(f"Unexpected source wheel: {raw.name}")
    base = version.split(".dev")[0]
    # Keep the requested filename and its .dist-info directory in sync.
    nightly = f"{base}dev{day}+master"
    canonical = f"{base}.dev{day}+master"
    tag = f"py3-none-linux_{arch}"
    old = f"{dist}-{version}.dist-info/"
    new = f"{dist}-{nightly}.dist-info/"
    dest.mkdir(exist_ok=True)
    path = dest / f"{dist}-{nightly}-{tag}.whl"
    with WheelFile(raw) as src, WheelFile(path, "w") as dst:
        for name in (old + "METADATA", old + "WHEEL", "flashinfer/version.py"):
            src.getinfo(name)
        for entry in src.infolist():
            name = entry.filename
            if name == old + "RECORD":
                continue  # WheelFile regenerates RECORD including hashes for the new metadata.
            data = src.read(entry)
            if name == old + "METADATA":
                data = replace_field(data, b"Version", canonical)
            elif name == old + "WHEEL":
                data = replace_field(data, b"Tag", tag)
            elif name == "flashinfer/version.py":
                data = f'__version__ = "{canonical}"\n'.encode()
            entry.filename = name.replace(old, new, 1)
            dst.writestr(entry, data)
    return path


if __name__ == "__main__":
    (wheel,) = Path("build/raw").glob("*.whl")
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    print(package(wheel, Path("dist"), sys.argv[1], platform.machine(), sys.argv[2], version))
