#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/../.."
vendor=$PWD/build/demand/opp/vendors/custom_transformer
test -f "$vendor/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
if [[ ${1:-} == check ]]; then
    shift
    exec python -u benchmarks/hisparse_demand/check.py "$@"
fi
exec python -u benchmarks/hisparse_demand/bench.py "$@"
