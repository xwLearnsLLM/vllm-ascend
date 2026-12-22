#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
base=$(realpath "$(dirname "$0")/../../build/ordered")
if [[ -n ${QLIH_VARIANT:-} ]]; then
    [[ $QLIH_VARIANT =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
    base=$base/variants/$QLIH_VARIANT
    test -f "$base/ready"
fi
vendor=$base/opp/vendors/custom_transformer
test -f "$vendor/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
driver=bench.py
if [[ ${1:-} == --phases ]]; then
    shift
    driver=phases.py
fi
exec python -u "$(dirname "$0")/$driver" "$@"
