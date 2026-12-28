"""Pin one 9.3.0 daily snapshot for both UT runners."""

import argparse
import json
import platform
import re
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/version_combo_snapshot/9.3.0/latest/run"
CHIPS = {"a2": "910b", "a3": "A3", "a5": "950"}
ARCHES = ("aarch64", "x86_64")


def url(arch, package):
    return f"{BASE}/{arch}-linux/Ascend-cann-{package}_9.3.0_linux-{arch}.run"


def snapshot(targets):
    files = {}
    for target in targets:
        family, arch = target.split("-", 1)
        for package in ("toolkit", CHIPS[family] + "-ops"):
            key = url(arch, package)
            if key in files:
                continue
            with urlopen(Request(key, method="HEAD"), timeout=60) as response:
                size, etag = int(response.headers["Content-Length"]), response.headers["ETag"]
            if not etag or size <= 0:
                raise ValueError(f"Missing snapshot metadata: {key}")
            files[key] = [size, etag]
    return files


def download(root, family, plan):
    arch = platform.machine()
    root.mkdir(mode=0o700)
    for name, package in (("toolkit", "toolkit"), ("ops", CHIPS[family] + "-ops")):
        key = url(arch, package)
        size, etag = plan["cann"][key]
        print(f"Downloading {key} ({size} bytes, ETag {etag})", flush=True)
        path = root / (name + ".run")
        subprocess.run(
            [
                "/usr/bin/curl",
                "--fail",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "--max-time",
                "1800",
                "--header",
                f"If-Match: {etag}",
                "--output",
                str(path),
                key,
            ],
            check=True,
        )
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete download: {key}")


def install(root):
    target = root.resolve() / "sdk"
    target.mkdir(mode=0o700)
    for filename in ("toolkit.run", "ops.run"):
        path = root / filename
        subprocess.run(["/bin/bash", str(path), "--quiet", "--install", f"--install-path={target}"], check=True)
        path.unlink()
    sdk = (target / "cann").resolve(strict=True)
    if sdk.parent != target or not re.fullmatch(r"cann-9\.3\.0(?:\.P\d+)?", sdk.name):
        raise RuntimeError(f"Unexpected CANN location: {sdk}")
    builds = []
    for package in ("ascend_toolkit", "ascend_ops"):
        info = sdk / f"{platform.machine()}-linux" / f"{package}_install.info"
        fields = dict(line.split("=", 1) for line in info.read_text(encoding="utf-8").splitlines() if "=" in line)
        if "cann-" + fields["version"] != sdk.name or not fields.get("innerversion"):
            raise RuntimeError(f"Unexpected {package} version")
        builds.append(fields["innerversion"])
        print(f"Nightly {package} {sdk} {builds[-1]}", flush=True)
    if builds[0] != builds[1]:
        raise RuntimeError("Toolkit and ops came from different CANN builds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "install"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--family", choices=CHIPS)
    args = parser.parse_args()
    if args.action == "download":
        download(args.directory, args.family, json.loads(Path("plan.json").read_text(encoding="utf-8")))
    else:
        install(args.directory)
