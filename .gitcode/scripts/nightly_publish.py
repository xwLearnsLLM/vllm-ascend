"""Pass one complete master Version batch to Nightly without rebuilding the wheels."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import certifi
from obs import ObsClient

from nightly_cann import ARCHES, CHIPS, snapshot

BUCKET = "ascend-artifcat-packages"
ENDPOINT = "https://obs.cn-north-4.myhuaweicloud.com"
STAGING = "ascend-ci-artifacts-staging"
STAGING_ENDPOINT = "https://obs.cn-southwest-2.myhuaweicloud.com"
PREFIX = "pypi/packages/ascend/repos/pypi/nightly/"
STAGE = PREFIX + "flashinfer-ascend/"
SMOKE = ("a2-aarch64", "a5-aarch64")
TARGETS = tuple(f"{chip}-{arch}" for chip in CHIPS for arch in ARCHES)
READY = STAGE + "ci/ready.json"


def git_path():
    git = shutil.which("git")
    if not git:
        raise FileNotFoundError("Git is required to verify the Nightly checkout")
    return str(Path(git).absolute())


def check(response, operation):
    if not 200 <= response.status < 300:
        raise RuntimeError(f"OBS {operation} failed: HTTP {response.status}, {response.errorCode}")


def exists(client, bucket, key):
    response = client.getObjectMetadata(bucket, key)
    if response.status == 404:
        return False
    check(response, f"head {key}")
    return True


def download(client, bucket, key, expected=None):
    response = client.getObject(bucket, key, loadStreamInMemory=True)
    check(response, f"download {key}")
    data = response.body.buffer
    if not data or (expected is not None and hashlib.sha256(data).hexdigest() != expected):
        raise RuntimeError(f"Empty or corrupted object: {key}")
    return data


def verify_upload(client, bucket, hashes):
    for key, expected in hashes.items():
        download(client, bucket, key, expected)
        print(f"Verified obs://{bucket}/{key}", flush=True)


def today():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wheel(plan, target):
    chip, arch = target.split("-", 1)
    return f"flashinfer_ascend_{chip}-{plan['version']}-py3-none-linux_{arch}.whl"


def validate(plan):
    commit = plan["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid Version commit")
    day = plan["day"]
    datetime.strptime(day, "%Y%m%d")
    if not re.fullmatch(rf"\d+\.\d+\.\d+\.dev{day}\+master(?:\.{commit[:7]})?", plan["version"]):
        raise ValueError("Invalid master wheel version")


def make_plan(client, commit, base):
    day = today()
    plan = dict(day=day, commit=commit, version=f"{base}.dev{day}+master")
    if any(exists(client, STAGING, STAGE + wheel(plan, t)) for t in TARGETS):
        plan["version"] += "." + commit[:7]
    validate(plan)
    plan["cann"] = snapshot()
    print("Version batch", plan["version"], commit)
    Path("plan.json").write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")


def support_prefix(plan):
    return STAGE + f"ci/{plan['version']}/"


def stage(client, commit):
    plan = json.loads(Path("plan.json").read_text(encoding="utf-8"))
    validate(plan)
    if plan["commit"] != commit:
        raise ValueError("Version jobs checked out different commits")
    prefix = support_prefix(plan)
    plan_hash = digest(Path("plan.json"))
    hashes = {}
    for target in TARGETS:
        lines = download(client, STAGING, prefix + target + ".sha256").decode().splitlines()
        files = {name: sha for sha, name in (line.split("  ", 1) for line in lines)}
        if files["plan.json"] != plan_hash:
            raise ValueError(f"Mixed Version batches: {target}")
        name = wheel(plan, target)
        hashes[STAGE + name] = files["dist/" + name]
        if target in SMOKE:
            hashes[prefix + target + ".tar.gz"] = files[f"ci/{target}.tar.gz"]
    verify_upload(client, STAGING, hashes)
    plan["sha256"] = hashes
    Path("ready.json").write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")


def fetch(client, head):
    day = today()
    plan = json.loads(download(client, STAGING, READY))
    validate(plan)
    if plan["day"] != day:
        raise ValueError("Missing today's Version batch")
    subprocess.run([git_path(), "merge-base", "--is-ancestor", plan["commit"], head], check=True)
    if snapshot() != plan["cann"]:
        raise RuntimeError("CANN latest changed after Version. Rerun Version to use a consistent snapshot.")
    print("Using Version commit", plan["commit"], "Nightly checkout", head)
    output = Path("wheelset")
    output.mkdir()
    for target in TARGETS:
        name = wheel(plan, target)
        key = STAGE + name
        (output / name).write_bytes(download(client, STAGING, key, plan["sha256"][key]))
    plan["nightly"] = head
    plan["receipts"] = {}
    for target in SMOKE:
        key = support_prefix(plan) + target + ".tar.gz"
        support = Path(target + ".tar.gz")
        support.write_bytes(download(client, STAGING, key, plan["sha256"][key]))
        name = wheel(plan, target)
        folder = Path(target)
        folder.mkdir()
        (folder / "commit.txt").write_text(plan["commit"], encoding="utf-8")
        (folder / "SHA256SUMS").write_text(f"{plan['sha256'][STAGE + name]}  {name}\n", encoding="utf-8")
        (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        bundle = folder / "run.tar.gz"
        with tarfile.open(bundle, "w:gz", compresslevel=1) as archive:
            archive.add(folder / "plan.json", "plan.json")
            archive.add(support, "support.tar.gz")
            archive.add(folder / "commit.txt", "dist/commit.txt")
            archive.add(folder / "SHA256SUMS", "dist/SHA256SUMS")
            archive.add(output / name, "dist/" + name)
        plan["receipts"][target] = digest(bundle)
        support.unlink()
    (output / "plan.json").write_text(json.dumps(plan), encoding="utf-8")


def publish(head, client=None):
    folder = Path("wheelset")
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    validate(plan)
    if plan["nightly"] != head:
        raise ValueError("Unexpected Nightly checkout")
    for target in SMOKE:
        receipt = Path(f"receipts/tested-{target}.sha256")
        if receipt.read_text(encoding="utf-8").strip() != plan["receipts"][target]:
            raise ValueError(f"Unexpected smoke bundle: {target}")
    expected = {wheel(plan, target) for target in TARGETS}
    if {path.name for path in folder.glob("*.whl")} != expected:
        raise ValueError("Unexpected Version wheel set")
    hashes = {}
    for target in TARGETS:
        name = wheel(plan, target)
        key = PREFIX + f"flashinfer-ascend-{target[:2]}/" + name
        if digest(folder / name) != plan["sha256"][STAGE + name]:
            raise ValueError(f"Changed wheel: {name}")
        hashes[key] = plan["sha256"][STAGE + name]
    if client is not None:
        verify_upload(client, BUCKET, hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "stage", "fetch", "publish", "verify-publish"))
    phase = parser.parse_args().phase
    commit = subprocess.check_output([git_path(), "rev-parse", "HEAD"], text=True).strip()
    if os.environ["SOURCE_REF"] != "master" or os.environ["EXPECTED_SHA"] != commit:
        raise ValueError("Expected the triggering master commit")
    if phase == "publish":
        publish(commit)
        return
    public = phase == "verify-publish"
    prefix = "NIGHTLY_OBS" if public else "CI_ARTIFACTS_STAGING"
    ak, sk = os.environ[prefix + "_AK"], os.environ[prefix + "_SK"]
    if not ak or not sk:
        raise RuntimeError(f"Missing credentials for {prefix}")
    client = ObsClient(
        access_key_id=ak,
        secret_access_key=sk,
        server=ENDPOINT if public else STAGING_ENDPOINT,
        ssl_verify=certifi.where(),
        timeout=180,
        is_signature_negotiation=False,
    )
    try:
        client.context.check_hostname = True
        if phase == "plan":
            base = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
            make_plan(client, commit, base.split(".dev")[0])
        elif public:
            publish(commit, client)
        else:
            {"stage": stage, "fetch": fetch}[phase](client, commit)
    finally:
        client.close()


if __name__ == "__main__":
    main()
