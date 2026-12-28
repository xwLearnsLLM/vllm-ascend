#!/usr/bin/env bash
# Fetch inputs on the host, then test them in an offline, single-device container.
set -eo pipefail
umask 027
family=$1
device=$2
commit=$3
arch=$(uname -m)
phase=${4:-host}
base=/home/hzp/flashinfer-ascend/build
case "$family:$arch:$(id -u):$phase" in
  a2:aarch64:1000:host|a2:aarch64:1000:inside)
    soc=Ascend910B
    test "$(id -un)" = ubuntu ;;
  a5:aarch64:0:host|a5:aarch64:60953:inside) soc=Ascend950 ;;
  *) echo "Unexpected runner"; exit 2 ;;
esac

prepare() {
  local family=$1 commit=$2
  tar -xzf - --no-same-owner --no-same-permissions
  test -z "$(find . -type l -print -quit)"
  tar -xzf support.tar.gz --no-same-owner --no-same-permissions
  test -z "$(find . -type l -print -quit)"
  test "$(cat dist/commit.txt)" = "$commit"
  (cd dist && sha256sum -c SHA256SUMS)
  python3 -I -c 'import json,sys; assert json.load(open("plan.json"))["commit"] == sys.argv[1]' "$commit"
  export GIT_TERMINAL_PROMPT=0
  git init -q src
  git -C src remote add origin https://gitcode.com/Ascend/flashinfer-ascend.git
  timeout 180 git -C src fetch -q --no-tags --depth=1 origin "$commit"
  git -C src checkout -q --detach FETCH_HEAD
  test "$(git -C src rev-parse HEAD)" = "$commit"
  git -C src submodule update --init -- 3rdparty/catlass
  test -s build/generated/flashinfer/data/kernels/ascendc_specs.json
  mkdir -p src/build
  mv build/generated src/build/
  mkdir home
  python3 -I -B src/.gitcode/scripts/nightly_cann.py download daily-cann --family "$family"
}

cleanup_a2() {
  for path in daily-cann site ut-deps; do
    if [[ -d $path && ! -L $path ]]; then
      find "$path" -type d ! -writable -exec chmod u+w {} +
      python3 -I -c 'import shutil, sys; shutil.rmtree(sys.argv[1])' "$path"
    fi
  done
}

# The A5 job owns one private directory. Never recurse as root or follow links
# into the shared Python cache, other jobs or host files.
cleanup_a5() {
  local status=$?
  trap - EXIT
  trap '' HUP INT TERM
  cd "$cache"
  [[ $job == "$base/smoke-A5/nightly-"???????? && $(realpath -e "$job") == "$job" ]] || exit 1
  if [[ -d "$job/work" && ! -L "$job/work" ]]; then
    "${worker[@]}" bash -e -c '
      cd "$1"
      find . -xdev -type d ! -writable -exec chmod u+rwx {} +
      find . -xdev -mindepth 1 -delete
    ' -- "$job/work"
    rmdir -- "$job/work"
  fi
  rmdir -- "$job"
  echo "Removed A5 job directory $job (exit=$status)"
  exit "$status"
}

if [[ $phase == host ]]; then
  [[ $commit =~ ^[0-9a-f]{40}$ ]]
  cache="$base/smoke-${family^^}"
  mkdir -p "$cache"
  exec 9>"$cache/lock"
  flock -n 9 || { echo "Smoke runner busy"; exit 75; }
  job=$(mktemp -d "$cache/nightly-XXXXXXXX")
  if [[ $family == a5 ]]; then
    # Only the launcher needs Docker access. Extract and run the bundle as the
    # dedicated numeric user on the ARM runner, with no host device groups.
    run="$job/work"
    worker=(setpriv --reuid=60953 --regid=60953 --clear-groups --no-new-privs
            env HOME="$run/git-home" USER=fismoke)
    trap cleanup_a5 EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    chgrp 60953 "$cache" "$job"
    chmod 710 "$cache" "$job"
    install -d -o 60953 -g 60953 -m 700 "$run" "$run/git-home"
  else
    run=$job
  fi
  cd "$run"
  echo "Nightly $family $arch $commit logs=$run"
  docker_args=(
    --rm --network none --pull never --user 0:0 --shm-size=8g
    --cap-drop ALL --cap-add SETUID --cap-add SETGID --security-opt no-new-privileges
    --device=/dev/davinci_manager --device=/dev/hisi_hdc
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro
    -v "$run:$run" -w "$run" -e HOME="$run/home" --entrypoint /bin/bash
  )
  if [[ $family == a5 ]]; then
    export -f prepare
    "${worker[@]}" bash -eo pipefail -c 'prepare "$@"' -- "$family" "$commit"
    image=sha256:cea30b6e7e9da49c2b487c867095f9a76c6775aed67282275815c0fca238638e
    test -s "$base/a5-python312/versions.txt"
    test -c /dev/ummu/tid
    cards=$(npu-smi info)
    selected=
    for node in $(printf '%s\n' /dev/davinci[0-9]* | sort -V); do
      id=${node#/dev/davinci}
      [[ -c $node && $id =~ ^[0-9]+$ && ( $device == auto || $device == "$id" ) ]] || continue
      grep -Eq "^[|] +$id +[|] +Ascend950[^ ]* +[|] +OK +[|]" <<< "$cards" || continue
      selected=$id
      break
    done
    [[ -n $selected ]] || { echo "No healthy A5 device"; exit 1; }
    device=$selected
    extra=(--device=/dev/ummu/tid)
    for node in /dev/uburma /dev/ubcore /dev/ubagg /dev/ubmempfd /dev/devmm_svm; do
      if [[ -e $node ]]; then extra+=(--device="$node"); fi
    done
    docker run "${docker_args[@]}" --group-add 1000 --device="/dev/davinci$device" \
      --ulimit memlock=1073741824:1073741824 --cpus 32 "${extra[@]}" \
      -v "$base/a5-python312:/opt/a5-python312:ro" -e USER=fismoke "$image" -c '
        set -e
        echo "fismoke:x:60953:60953:fismoke:$HOME:/bin/bash" >>/etc/passwd
        echo "fismoke:x:60953:" >>/etc/group
        echo "HwHiAiUser:x:1000:fismoke" >>/etc/group
        id -nG fismoke | grep -qw HwHiAiUser
        exec setpriv --reuid=60953 --regid=60953 --groups=1000 /bin/bash "$@"
      ' -- src/.gitcode/scripts/nightly_ut.sh "$family" "$device" "$commit" inside
  else
    trap cleanup_a2 EXIT
    trap 'exit 1' HUP INT TERM
    prepare "$family" "$commit"
    image=sha256:8c9a4d78409dbd8231f4c24d1d7ed51b86f756dbbcf61e38f3d3e89445ab418e
    docker_args+=(--group-add 1003 --device=/dev/devmm_svm)
    # An idle-looking card can already be assigned to another container.
    cards=$(npu-smi info)
    selected=
    for node in $(printf '%s\n' /dev/davinci[0-9]* | sort -V); do
      id=${node#/dev/davinci}
      [[ -c $node && $id =~ ^[0-9]+$ && ( $device == auto || $device == "$id" ) ]] || continue
      grep -Eq "^[|] +$id +([|] +)?(Ascend)?910B[^ ]* +[|] +(OK|Warning) +[|]" <<< "$cards" || continue
      if docker run -i "${docker_args[@]}" --device="$node" \
        -e LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver \
        "$image" -c \
        'exec setpriv --reuid=1000 --regid=1000 --groups=1003 python3 -I -B -' <<'PY'
import ctypes as c
driver = c.CDLL("libascend_hal.so")
count = c.c_uint()
raise SystemExit(driver.drvGetDevNum(c.byref(count)) != 0 or count.value != 1)
PY
      then
        selected=$id
        break
      fi
    done
    [[ -n $selected ]] || { echo "No accessible A2 device"; exit 1; }
    device=$selected
    docker run "${docker_args[@]}" --device="/dev/davinci$device" \
      -v "$base/venv:$base/venv:ro" -e USER=ubuntu "$image" -c '
        set -e
        chmod o+r /usr/local/Ascend/cann-9.2.1/share/info/{ms_fmk_transplt,msserviceprofiler,operator_cmp,test-ops}/version.info
        getent passwd 1000 >/dev/null || echo "ubuntu:x:1000:1000:ubuntu:$HOME:/bin/bash" >>/etc/passwd
        getent group 1000 >/dev/null || echo "ubuntu:x:1000:" >>/etc/group
        exec setpriv --reuid=1000 --regid=1000 --groups=1003 /bin/bash "$@"
      ' -- src/.gitcode/scripts/nightly_ut.sh "$family" "$device" "$commit" inside
  fi
  exit 0
fi

run=$PWD
export HOME="$run/home" ASCEND_PROCESS_LOG_PATH="$run/home/ascend/log"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=8 FLASHINFER_NPU_BUILD_JOBS=8 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export FLASHINFER_CATLASS_ROOT="$run/src/3rdparty/catlass" FLASHINFER_AOT_CACHE_DIR="$run/aot-cache"
export FLASHINFER_TEST_NPU_DEVICE=0
echo "Physical NPU $device, expected $soc"
python3 -I -B src/.gitcode/scripts/nightly_cann.py install daily-cann
sdk=$(realpath -e daily-cann/sdk/cann)
source "$sdk/set_env.sh"
test "$(realpath -e "$ASCEND_HOME_PATH")" = "$sdk"
[[ $(realpath -e "$(command -v bisheng)") == "$sdk/"* ]]
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
if [[ $family == a2 ]]; then
  source "$base/venv/bin/activate"
else
  # Version supplies the native dependencies. The read-only cache provides pytest and Python utilities.
  export PYTHONPATH="/opt/a5-python312:${PYTHONPATH:-}"
fi
set -- dist/*.whl
[[ $# == 1 && $1 == dist/flashinfer_ascend_${family}-*.dev*-py3-none-linux_"$arch".whl ]]
python -I -B -m pip install --no-index --no-deps --no-compile --target "$run/site" "$1" ut-deps/*.whl
export PYTHONPATH="$run/site:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$run/site/torch/lib:$run/site/torch_npu/lib:$LD_LIBRARY_PATH"
export FLASHINFER_OPERATOR_TEST_RELEASE="$run/site/flashinfer/data/op_packages"
export FLASHINFER_OPERATOR_TEST_ADAPTER="$run/site/flashinfer/data/aclnn"
unset TORCH_DEVICE_BACKEND_AUTOLOAD
python -B - "$soc" "$family" "$sdk" "$1" <<'PY'
import json, sys
from importlib.metadata import version
from pathlib import Path
import torch, torch_npu, flashinfer
from flashinfer.runtime import current_hardware
from flashinfer.aclnn._native import verified_adapter

soc, family, sdk, wheel = sys.argv[1:]
expected = {"torch":"2.13.0+cpu","torch-npu":"2.13.0","ascend-catlass":"2.3.0","tilelang":"0.1.16"}
for package, pin in expected.items():
    assert version(package) == pin, (package, version(package))
from catlass import tla
if family == "a5":
    from tilelang.ascend.language import simd
assert Path(flashinfer.__file__).resolve().is_relative_to(Path("site").resolve())
assert version("flashinfer-ascend-" + family) == flashinfer.__version__ == Path(wheel).name.split("-")[1]
torch.npu.set_device(0)
assert current_hardware().soc_model == soc
torch.zeros(1, device="npu").cpu()
loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
          if "/libascendcl.so" in line or "/libruntime.so" in line}
for lib in ("libascendcl.so","libruntime.so"):
    assert any(Path(p).name.startswith(lib) for p in loaded), loaded
assert all(Path(p).resolve().is_relative_to(sdk) for p in loaded), loaded
print("UT environment", expected, soc, sorted(loaded))
data = Path("site/flashinfer/data")
verified_adapter(data / "aclnn")
manifest = json.loads((data / "wheel.json").read_text())
assert manifest["family"] == family and manifest["soc_models"] == [soc]
ids = sorted(json.loads(p.read_text())["spec"]["kernel_id"] for p in (data/"op_packages").glob("*/manifest.json"))
assert ids and ids == sorted(manifest["kernel_ids"])
PY
(cd src && timeout -k 30s 3600 python -B tools/run_regression.py --soc "${family^^}" --log-dir "$run/ut") 2>&1 | tee regression.log
(cd dist && sha256sum -c SHA256SUMS)
git -C src diff --exit-code HEAD --
