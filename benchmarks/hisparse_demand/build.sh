#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a fresh checkout. Install only to this checkout, never site-packages.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
dest=$root/build/demand
mkdir -p "$dest"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
if [[ -d csrc/third_party/catlass/include ]]; then
    export CPATH="$root/csrc/third_party/catlass/include${CPATH:+:$CPATH}"
fi
if [[ ${1:-} != host ]]; then
    (
        cd csrc
        ops="hisparse_prepare_plan;hisparse_find_evict"
        ops+=";hisparse_fused_quant_lightning_indexer_hit"
        bash build.sh --pkg --ops="$ops" --soc=ascend950 -j12
        shopt -s nullglob
        pkg=(build/cann-ops-transformer*.run)
        [[ ${#pkg[@]} == 1 ]]
        mkdir -p "$dest/opp"
        bash "${pkg[0]}" --install-path="$dest/opp" --install-for-all
    )
fi
python - <<'PY'
import importlib.util
import os
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

npu = Path(importlib.util.find_spec("torch_npu").origin).parent
cann = Path(os.environ["ASCEND_HOME_PATH"])
src = Path("csrc").resolve()
adapter = src / "aclnn_torch_adapter"
hit = src / "attention" / "hisparse_fused_quant_lightning_indexer_hit"
paths = [src, adapter, cann / "include", npu / "include", npu.parent, sysconfig.get_path("include")]
os.environ["MAX_JOBS"] = "4"
load(
    name="demand_bench",
    sources=[str(p) for p in [Path("benchmarks/hisparse_demand/bindings.cpp").resolve(),
             hit / "hisparse_qlih_fe_torch_adpt.cpp",
             src / "attention/hisparse_prepare_plan/hisparse_prepare_plan_torch_adpt.cpp",
             adapter / "NPUBridge.cpp", adapter / "NPUStorageImpl.cpp"]],
    extra_cflags=["-O1", "-g0", "-DVLLM_HISPARSE_QLIH_ARCH35=1"],
    extra_include_paths=[str(p) for p in paths],
    extra_ldflags=[f"-L{npu}/lib", f"-Wl,-rpath,{npu}/lib", f"-L{cann}/lib64", "-ltorch_npu", "-lascendcl", "-lopapi"],
    build_directory=str(Path("build/demand").resolve()),
    is_python_module=False, verbose=True,
)
print("Built isolated A5 benchmark library.")
PY
