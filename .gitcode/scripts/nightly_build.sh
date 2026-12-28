#!/usr/bin/env bash
# CPU-only build. The test runner needs generated metadata alongside the wheel.
set -eo pipefail
case "$SOC:$(uname -m)" in
  Ascend910B:aarch64|Ascend910B:x86_64) family=a2 ;;
  Ascend910C:aarch64|Ascend910C:x86_64) family=a3 ;;
  Ascend950:aarch64|Ascend950:x86_64) family=a5 ;;
  *) echo "Unexpected build target: $SOC / $(uname -m)"; exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$EXPECTED_SHA"
python -B - <<'PY' >> "$ATOMGIT_OUTPUT"
import json, os
plan = json.load(open("plan.json"))
assert plan["commit"] == os.environ["EXPECTED_SHA"]
print("version=" + plan["version"])
PY
python -B .gitcode/scripts/nightly_cann.py download /opt/fi-cann --family "$family"
python -B .gitcode/scripts/nightly_cann.py install /opt/fi-cann
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONFAULTHANDLER=1
python -m pip install --no-cache-dir setuptools==80.10.2 wheel==0.45.1 packaging==26.3
suffix="cp312-cp312-manylinux_2_28_$(uname -m).whl"
torch_url="https://download.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-$suffix"
python -m pip install --no-cache-dir "$torch_url" torch-npu==2.13.0
python -B - <<'PY'
from importlib.metadata import version
pins = {name: version(name) for name in ("torch", "torch-npu")}
print("Version build", pins)
assert pins == {"torch": "2.13.0+cpu", "torch-npu": "2.13.0"}, pins
PY
source /opt/fi-cann/sdk/cann/set_env.sh
test "$(realpath "$ASCEND_HOME_PATH")" = "$(realpath /opt/fi-cann/sdk/cann)"
echo "Nightly build $SOC $ASCEND_HOME_PATH"
source .gitcode/scripts/setup_cann_env.sh
# Both pinned Torch CPU wheels use the C++11 ABI.
FLASHINFER_CPU_BUILD_CXX11_ABI=1 python -B -m flashinfer.aot.wheels --soc "$SOC" --output-dir build/raw
python -B .gitcode/scripts/nightly_wheel.py "$family"
set -- dist/*.whl
[[ $# == 1 && -f $1 && $1 == dist/flashinfer_ascend_${family}-*-py3-none-*_"$(uname -m)".whl ]]
target="$family-$(uname -m)"
mkdir ci
if [[ "$target" == a2-aarch64 || "$target" == a5-aarch64 ]]; then
  test -s build/generated/flashinfer/data/kernels/ascendc_specs.json
  # Both UT containers run offline. Bring the CPython 3.12 backend wheels from the matching CPU builder.
  python -m pip download --only-binary=:all: --no-deps --dest ut-deps \
    "$torch_url" torch-npu==2.13.0 \
    ascend-catlass==2.3.0 tilelang==0.1.16 apache-tvm-ffi==0.1.12 torch-c-dlpack-ext==0.1.5 \
    cloudpickle==3.1.3 psutil==7.2.2 tqdm==4.70.2 z3-solver==4.15.4.0
  tar -czf "ci/$target.tar.gz" build/generated/flashinfer/data ut-deps
  set -- "$1" "ci/$target.tar.gz"
fi
sha256sum plan.json "$@" > "ci/$target.sha256"
