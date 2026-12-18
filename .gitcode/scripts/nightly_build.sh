#!/usr/bin/env bash
# CPU-only build. The test runner needs generated metadata alongside the wheel.
set -eo pipefail
case "$SOC:$(uname -m)" in
  Ascend910B:aarch64) family=a2 ;;
  Ascend950:x86_64) family=a5 ;;
  *) echo "Unexpected build target: $SOC / $(uname -m)"; exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$EXPECTED_SHA"
git submodule update --init -- 3rdparty/catlass
test -f 3rdparty/catlass/CMakeLists.txt
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -c 'import setuptools, wheel, packaging' || python -m pip install setuptools wheel packaging
if ! python -c 'import torch; from importlib.metadata import version; assert torch.__version__ == "2.13.0+cpu" and version("torch-npu") == "2.13.0.post1"'; then
  suffix="cp312-cp312-manylinux_2_28_$(uname -m).whl"
  python -m pip install --no-cache-dir \
    "https://download.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-$suffix" \
    "https://gitcode.com/Ascend/pytorch/releases/download/v26.3.0-beta.1-pytorch2.13.0/torch_npu-2.13.0.post1-$suffix"
fi
source .gitcode/scripts/setup_cann_env.sh
python -B -m flashinfer.aot.wheels --soc "$SOC" --output-dir dist
set -- dist/*.whl
[[ $# == 1 && -f $1 && $1 == dist/flashinfer_ascend_${family}-*-py3-none-*_"$(uname -m)".whl ]]
test -s build/generated/flashinfer/data/kernels/ascendc_specs.json
mkdir -p out
printf '%s\n' "$EXPECTED_SHA" > dist/commit.txt
(cd dist && sha256sum *.whl > SHA256SUMS)
tar -czf "out/$family.tar.gz" dist build/generated/flashinfer/data
cat dist/SHA256SUMS
