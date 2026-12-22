"""Refresh only the two latest/ directories after both master wheels pass smoke tests."""

import argparse
import hashlib
import os
import re
import tarfile
import tomllib
from datetime import datetime
from pathlib import Path

import certifi
from obs import ObsClient

BUCKET = "ascend-artifcat-packages"
ENDPOINT = "https://obs.cn-north-4.myhuaweicloud.com"
PREFIX = "pypi/packages/ascend/repos/pypi/nightly/"
ARCH = {"a2": "aarch64", "a5": "x86_64"}


def wheel_date(name, family, version=r"\d+\.\d+\.\d+"):
    match = re.fullmatch(
        rf"flashinfer_ascend_{family}-{version}dev(\d{{8}})\+master-py3-none-linux_{ARCH[family]}\.whl",
        name,
    )
    if not match:
        raise ValueError(f"Unexpected {family} wheel: {name}")
    return datetime.strptime(match[1], "%Y%m%d").date()


def read_bundle(path, receipt, family, commit, base):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if receipt.read_text(encoding="utf-8").strip() != f"{digest}  incoming/{family}.tar.gz":
        raise ValueError(f"Bundle differs from the one tested on {family}")
    # Read regular files only. Never extract CI archives into the publishing job.
    with tarfile.open(path, "r:gz") as bundle:
        members = [m for m in bundle if m.name.startswith("dist/")]
        if len(members) != 3 or not all(m.isfile() for m in members):
            raise ValueError(f"Unexpected dist/ contents in {path}")
        files = {m.name: bundle.extractfile(m).read() for m in members}
    if files.pop("dist/commit.txt").decode().strip() != commit:
        raise ValueError(f"Wrong commit in {path}")
    checksum = files.pop("dist/SHA256SUMS").decode().strip()
    key, data = files.popitem()
    name = key.removeprefix("dist/")
    day = wheel_date(name, family, re.escape(base))
    if not data or checksum != f"{hashlib.sha256(data).hexdigest()}  {name}":
        raise ValueError(f"Invalid SHA-256 in {path}")
    print(f"Verified {commit}: {checksum}")
    return name, data, day


def check(response, operation):
    if not 200 <= response.status < 300:
        raise RuntimeError(f"OBS {operation} failed: HTTP {response.status}, {response.errorCode}")


def listing(client, prefix):
    response = client.listObjects(BUCKET, prefix=prefix, max_keys=1000)
    check(response, "list")
    body = response.body
    if body.is_truncated is not False or body.name != BUCKET or body.prefix != prefix:
        raise RuntimeError(f"Unexpected or incomplete OBS listing: {prefix}")
    return {o.key for o in body.contents or [] if o.key != prefix}


def previous_wheels(client, family, name, day):
    prefix = os.environ[f"OBS_PREFIX_{family.upper()}"]
    if prefix != f"{PREFIX}flashinfer-ascend-{family}/latest/":
        raise ValueError(f"Unexpected OBS prefix for {family}")
    previous = listing(client, prefix) - {prefix + name}
    for key in previous:
        if not key.startswith(prefix) or wheel_date(key[len(prefix) :], family) >= day:
            raise ValueError(f"Refusing to replace {key}")
    return prefix, previous


def verify_upload(client, key, data):
    # obs-upload may use multipart transfers. The ETag alone cannot verify the wheel.
    response = client.getObject(BUCKET, key, loadStreamInMemory=True)
    check(response, f"read {key}")
    if response.body.buffer != data:
        raise RuntimeError(f"Uploaded bytes differ from the tested wheel: {key}")
    print(f"Verified obs://{BUCKET}/{key}")


def publish(client, wheels, phase):
    if set(wheels) != set(ARCH) or len({day for _, _, day in wheels.values()}) != 1:
        raise ValueError("Both tested wheels must be from the same nightly date")
    plans = {}
    for family, (name, data, day) in wheels.items():
        prefix, previous = previous_wheels(client, family, name, day)
        if phase == "prepare":
            # Create a fresh directory so obs-upload's wildcard can only match this tested file.
            folder = Path("dist") / family
            folder.mkdir(parents=True)
            (folder / name).write_bytes(data)
        else:
            verify_upload(client, prefix + name, data)
            plans[prefix] = (prefix + name, previous)

    # Leave both previous wheels intact until both uploads have been read back.
    for prefix, (current, previous) in plans.items():
        for key in previous:
            check(client.deleteObject(BUCKET, key), f"delete {key}")
        if listing(client, prefix) != {current}:
            raise RuntimeError(f"Expected a single nightly wheel under {prefix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "finalize"))
    args = parser.parse_args()
    if os.environ["OBS_BUCKET"] != BUCKET or os.environ["OBS_ENDPOINT"] != ENDPOINT:
        raise ValueError("Unexpected nightly OBS destination")
    commit = os.environ["EXPECTED_SHA"]
    if os.environ["SOURCE_REF"] != "master" or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Publishing requires a master commit")
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    base = version.split(".dev")[0]
    wheels = {
        f: read_bundle(Path(f"incoming/{f}.tar.gz"), Path(f"receipts/tested-{f}.sha256"), f, commit, base) for f in ARCH
    }
    ak, sk = os.environ["NIGHTLY_OBS_AK"], os.environ["NIGHTLY_OBS_SK"]
    if not ak or not sk:
        raise RuntimeError("Missing nightly OBS credentials")
    client = ObsClient(
        access_key_id=ak,
        secret_access_key=sk,
        server=ENDPOINT,
        ssl_verify=certifi.where(),
        timeout=120,
        is_signature_negotiation=False,
    )
    try:
        client.context.check_hostname = True
        publish(client, wheels, args.phase)
    finally:
        client.close()


if __name__ == "__main__":
    main()
