"""Install the public CANN toolkit and the matching SoC ops in a disposable build container."""

import os
import platform
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

TARGETS = {("Ascend910B", "aarch64"): "910b", ("Ascend950", "x86_64"): "950"}
INSTALL = Path("/opt/fi-cann")


def snapshot(url):
    with urlopen(Request(url, method="HEAD"), timeout=60) as response:
        size = int(response.headers.get("Content-Length", 0))
        etag = response.headers.get("ETag")
    if not etag or size <= 0:
        raise ValueError(f"Missing snapshot metadata: {url}")
    return url, size, etag


def install():
    arch = platform.machine()
    chip = TARGETS[os.environ["SOC"], arch]
    # Match ci-infra Dockerfile.nightly_duo_os without needing bucket listing permissions.
    version = os.environ["CANN_VERSION"]
    base = f"{os.environ['OBS_OPEN_BASE']}/version_combo_snapshot/latest/run/{arch}-linux"
    pair = [
        snapshot(f"{base}/Ascend-cann-toolkit_{version}_linux-{arch}.run"),
        snapshot(f"{base}/Ascend-cann-{chip}-ops_{version}_linux-{arch}.run"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for url, size, etag in pair:
            print(f"Downloading {url} ({size} bytes, ETag {etag})", flush=True)
            path = Path(tmp) / url.rsplit("/", 1)[1]
            # latest/ can rotate while the two installers are downloading.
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
                    url,
                ],
                check=True,
            )
            if path.stat().st_size != size:
                raise ValueError(f"Incomplete download: {url}")
        for url, _, _ in pair:
            path = Path(tmp) / url.rsplit("/", 1)[1]
            subprocess.run(["/bin/bash", str(path), "--quiet", "--install", f"--install-path={INSTALL}"], check=True)
            path.unlink()
    if (INSTALL / "cann").resolve(strict=True) != INSTALL / f"cann-{version}":
        raise RuntimeError("Installed toolkit does not match the OBS snapshot")


if __name__ == "__main__":
    install()
