#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
base=$(realpath "$(dirname "$0")/../../build/ordered")
vendor=$base/opp/vendors/custom_transformer
test -f "$vendor/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
exec python -u "$(dirname "$0")/bench.py" "$@"
