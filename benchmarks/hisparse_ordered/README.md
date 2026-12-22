# Ascend 950 ordered HiSparse microbenchmark

This standalone benchmark uses [PR 27000 at 407e325f9](https://github.com/vllm-project/vllm-ascend/pull/27000)
and the [QLIH implementation based on cd2103c1f](https://github.com/xwLearnsLLM/vllm-ascend/commit/cd2103c1f9787306793946c2e8d71b5113547e08).
The A5 kernel includes P0 candidate preparation and P4 key-scale loading.
P4 uses shard-relative double buffering and unrolls the full 16-page loop by four.
The isolated build includes FP8 QLI, QLI scheduling metadata, HisparseOrderedResolve and QLIH.
It leaves the installed vLLM plugin unchanged.

## Run on a free Ascend 950

Use a checkout of this branch in an A5 environment with the CANN toolkit,
`cann_ops_transformer`, PyTorch, torch_npu, Ninja and the repository build dependencies.
Source the toolkit environment before building. Use the repository's pinned Catlass headers.

```bash
git submodule update --init csrc/third_party/catlass
bash benchmarks/hisparse_ordered/build.sh
export ASCEND_RT_VISIBLE_DEVICES=0
bash benchmarks/hisparse_ordered/run.sh build/check --bs 2 --lengths 64068 --check-only
bash benchmarks/hisparse_ordered/run.sh build/steady --bs 1 2 4 6 8 --lengths 64068 131071 --hot 10240
bash benchmarks/hisparse_ordered/run.sh build/replay-shape --bs 1 2 4 6 8 --lengths 125000 --hot 8192
bash benchmarks/hisparse_ordered/run.sh build/sweep --bs 6 --lengths 64068 --miss 0 128 400 1024 1536
```

Use a new result directory for each run. The benchmark writes profiler traces, per-call samples
and per-sweep medians in `results.json`, plus a compact `summary.csv`.

## Measurement contract

The inputs are synthetic. BS counts requests per NPU. The default Q=4 corresponds to MTP3.
Each request has independent 128-token pages. One trailing page stays resident and includes
the current query rows. All previous pages are offloaded. Both planners start from identical,
full hot slots populated using the actual selected IDs. The default target is 400 distinct
missing tokens per request after union across query rows. This controlled miss count is not
a measured model miss rate. QLIH receives 1024 seeded eviction candidates and a synthetic
previous-use bitmap. OrderedResolve starts from an LRU permutation over the same hot slots.

| Column | Timed device kernel |
| --- | --- |
| cann | CANN image QLIv2 with precomputed metadata and FP32 weights |
| plain | Repository FP8 QLI in normal mode 3 with FP32 weights |
| ordered | PR FP8 QLI in ordered mode 4 with BF16 weights |
| qlih | Full QLIH, including lookup, union and slot assignment, excluding FE |
| resolve | HisparseOrderedResolve with packed C8 refill plan, bitmap and compact swaps |

The weights have the same BF16 values in every path. The FP32 conversion and scheduling
metadata are prepared once. The default and ordered modes share a compiled kernel family.
The harness identifies them by launch order on one stream, checks task families and counts,
and runs both forward and reverse sweeps. Each median uses
`2 * --iters * --rotations` device task durations in microseconds from `kernel_details.csv`.
State restoration, Python dispatch, profiling startup, KV transfer and attention are excluded.
The sum of the two ordered medians estimates serial kernel work only. It does not predict ITL.

## Isolate QLIH changes on A5

After `build.sh`, use a fresh tag per build. The variant script copies the generated
sources and vendor tree to `build/ordered/variants/TAG`. It rebuilds QLIH with
the same OPC recipes. Each run loads one private OPP tree in a fresh process.
The experiment scripts never install an operator into the container or change
the framework kernel sources.

```bash
cd /path/to/checkout
b=benchmarks/hisparse_ordered
bash "$b/variant.sh" control --scales base
bash "$b/variant.sh" sorted --select ordered
bash "$b/variant.sh" grouped
npu-smi info
# Set ASCEND_RT_VISIBLE_DEVICES to a free physical NPU before running.
: "${ASCEND_RT_VISIBLE_DEVICES:?Select one idle NPU}"
for tag in control sorted grouped control; do
    out=$(mktemp -d build/ordered/round.XXXXXXXX)
    QLIH_VARIANT="$tag" bash "$b/run.sh" "$out/$tag" --bs 2 4 6 8 \
        --lengths 64068 65604 131071 --q 4 --hot 10240 --miss 400 \
        --seed 31 --shuffle-pages --hash-scores --iters 16 --rotations 2 | tee "$out/log"
done
```

Compare `SCORES` lines from runs with the same data and page layout. The digest
covers every causal score row in logical order, excluding inactive and padded
elements. The harness checks TopK membership, sorted miss prefixes, miss
union, destination slots and the bitmap of slots protected for FE.
Use `--check-only --ties --miss 0 400 2048` for all-equal scores.

| Candidate | Change |
| --- | --- |
| `--select vec` | Keep the two-pass GT/EQ order and skip the scalar recount and repair. |
| `--select presort` | Use PR 27000's ordered selection without a cutoff tag. Keep the QLIH miss sort as a control. |
| `--select ordered` | Also compact misses directly in source order. The order of hits can change. |
| `--dma`, `--unpack` | Batch LD partial reads by stride, or widen 16-bit indices while loading for the final gather. |
| `--weights fused`, `--weights overlap` | Batch BF16 tile loads and pre-scale both rows in one vector function. The second option shares a wait with the first K scale group. |
| `--early-scales`, `--fix-relu` | Move K scale loads above the head loop, or split FP32 Fixpipe writes and apply ReLU there. |
| `--scales base`, `--scales shard`, `--scales pages`, `--scales bulk` | Use P0, shard-relative windows only, specialized full-page loads only, or P0 with both changes (default). |
| `--local-packed` | For packed H32/Q4 shards up to 13,312 tokens, retain two UB score rows for selection while still writing GM for FE. |

Variant overrides only affect private benchmark builds. Without `QLIH_VARIANT`, `run.sh` uses the default
kernel from the regular benchmark build.
