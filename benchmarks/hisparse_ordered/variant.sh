#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reuse build.sh's generated host adapter and compile only the A5 QLIH device kernel.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
binary=$root/csrc/build/binary/ascend950
op=hisparse_fused_quant_lightning_indexer_hit
name=HisparseFusedQuantLightningIndexerHit
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
tag=${1:?Provide a fresh variant name}
shift
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
dest=$root/build/ordered/variants/$tag
mkdir -p "$root/build/ordered/variants"
mkdir "$dest"
mkdir "$dest/src" "$dest/out"
cp -a "$binary/src/." "$dest/src/"
cp -a "$root/build/ordered/opp" "$dest/opp"
cd "$dest/src/$op"
k=$PWD/op_kernel
cp -a "$root/csrc/attention/$op/op_kernel/." "$k/"
cp "$root/csrc/common/include/cann_compat.h" "$k/"
export CPATH="$k:$root/csrc/third_party/catlass/include${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$k${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
python "$root/benchmarks/hisparse_ordered/variant.py" "$k" "$@"
printf '%s\n' "$@" > "$dest/options"
for gen in "$binary"/gen/"$name"-*-*.sh; do
    bash "$gen" --kernel-src="$k/$op.cpp" "$PWD/$name.py" "$dest/out"
done
vendor=$dest/opp/vendors/custom_transformer
count=0
while IFS= read -r -d '' obj; do
    file=$(basename "$obj" .o)
    cp "$dest/out/$file.o" "$obj"
    cp "$dest/out/$file.json" "${obj%.o}.json"
    cmp "$dest/out/$file.o" "$obj"
    sha256sum "$obj"
    count=$((count + 1))
done < <(find "$vendor" -name "${name}_*.o" -print0)
((count > 0))
touch "$dest/ready"
