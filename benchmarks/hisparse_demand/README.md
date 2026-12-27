# A3 and A5 HiSparse demand-fill experiment

Use this branch on Ascend 910C with INT8 or Ascend 950 with FP8, 128-token pages, TopK 2048 and one to fourteen query rows per request.
The existing fused switch selects the three demand operators on either device. The unfused route keeps its original operators.

```bash
--additional-config '{"enable_hisparse_fused": true, "hisparse_empty_slots": 1536}'
```

The target is per request and index group. It defaults to 1536 and accepts integers from 0 through 32768.
The effective target is capped at the active hot capacity. A target of zero disables proactive eviction.
A higher target leaves less space for cached hits.

## Ownership and ordering

| Operator | Reads | Produces |
| --- | --- | --- |
| `HisparsePreparePlan` on AICPU | Core block tables, state rows, physical host tags and page history | Copy-SFA tables, active query ends, a token-to-slot map, empty slot IDs and row metadata |
| `HisparseFusedQuantLightningIndexerHit` on AI Core | INT8 or FP8 indexer inputs, active rows, slot map, empty IDs and row metadata | Per-route TopK IDs, destination slots and Miss counts, a per-request unique copy plan and score keys |
| `HisparseFindEvict` on AICPU | Copy plan, scores, page translation and current physical tags | Updated physical tags for the next visit to this group |

- The native `device_global_indices` holds one physical host row per hot slot. Invalid entries are `-1`.
  Preparation enumerates free IDs each time.
  On A3, the first three target groups and the MTP selector keep private slot maps and snapshots of the last prepared tags.
  Prepare checks the batch position and page mapping before applying changes. It rebuilds an affected row on layout changes.
  A row is also rebuilt when at least a quarter of the sampled tags have changed. Sampling only chooses the update method.
  The remaining groups and A5 use shared scratch and rebuild every row.
- The int16 map uses `-2` for a Miss, `-1` for resident and nonnegative values for hot slots.
  One six-column int32 row stores the state row, hot capacity, empty count, query count, sequence length and offloaded token count.
- LIH looks up the final 2048 IDs per query, sorts the Miss prefix by token ID and merges it across queries.
  The union consumes the empty IDs in order. Only overflow builds a temporary bitmap to exclude all current hits and already assigned slots.
  Remaining slots are chosen in slot order without scoring. Cold starts use the same path with all slots empty.
- FE commits copied tags, then invalidates enough low-scoring tags to restore the target.
  The framework passes the number of layers sharing the plan. With at least three layers, FE scores all live slots.
  Shorter groups have less time to hide FE. They sample up to `max(256, 2 * need)` live slots, rotating the start with sequence length.
  A3-only builds pool the first AIV's scores in FP32 before encoding row zero. Q1 and Q2 use the first query.
  Q3–Q14 use the maximum of the first two queries where visible. Tokens invisible to both receive key 65535.
  FE reads only row zero. Other score rows are undefined. Each query still computes its own TopK.
  A5 and multi-SoC packages retain per-query scores and FE takes their causal maximum.
  All paths break ties by slot ID.
  When the entire offloaded region fits, FE keeps every valid tag.
  FE never writes KV data or the active Copy-SFA plan.
- A3 runs the INT8 indexer with FP16 scales, keeping full token IDs. Each AIV gathers the selected slots from 64K-token tiles.
  It compacts hit and Miss rows with vector masks and sorts only the Miss prefix. Each request merges up to fourteen Miss prefixes.
- The main stream runs LIH and Copy-SFA. FE starts after LIH. The next group's preparation can reuse the token-to-slot scratch after the previous selector has consumed it.
  The next LIH must wait for both its plan and the previous FE before reusing the shared score buffer.
  FE reuses the empty ID buffer when its pitch matches the tag pitch. Otherwise it uses separate scratch.

## Check both devices

Both devices use the same operator signatures. The A3 groups that keep a private map append the previous batch index and one physical tag per slot to each row of the hot page history.
The indexer accepts **1 to 64 local query heads** per TP rank, head dimension 128 and one to fourteen queries per request (MTP0–13, including mixed batches).
These are indexer heads. Copy-SFA has its own attention head constraints.
A3 takes INT8 queries and keys with FP16 scales. A5 takes FP8 E4M3FN with FP32 scales.
Both use BF16 weights. H32 and H64 read inputs directly. For other widths the operator packs each query, weight and scale row to H32 or H64 with zero suffixes before scoring.
Packing uses private workspace and one internal barrier.

Choose the target for the local device in a fresh checkout with CANN, PyTorch, torch_npu and pytest.
Run the checks on an idle device. No vLLM installation is required.

```bash
# A3
bash benchmarks/hisparse_demand/build.sh all ascend910_93
# A5
bash benchmarks/hisparse_demand/build.sh all ascend950

# After building the local target
bash benchmarks/hisparse_demand/run.sh check
# Optional subset
bash benchmarks/hisparse_demand/run.sh check --case 0 5 12
```

The matrix checks native TopK membership with rounding tolerance at the cutoff, sorted Miss prefixes,
unique per-request copy plans, hit protection during overflow and the resulting free slot count.
Graph cases replay partial, idle and full batches without reallocating buffers.

## Compare PreparePlan on an idle A3

Build for ascend910_93 as above. Run the following from the repository root.

```bash
vendor=$PWD/build/demand/opp/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$LD_LIBRARY_PATH"
python -u benchmarks/hisparse_demand/bench_prepare_delta.py --rounds 5 --repeats 101
```

The test alternates two synthetic snapshots of the physical tags, skipping eight warmup iterations.
Each result reports the batch size, the number of requests with offloaded pages, the sequence length,
the query count, the number of replaced tokens per offloaded request, both median replay times in microseconds
and the percentage saved. Replacing a token can change more than one slot. These counts are inputs to the test.
Snapshot copies and correctness checks run outside the timed intervals.

## Reproduce on an idle A5

Use a dedicated checkout in a CANN environment with `torch_npu` and the CANN `cann_ops_transformer` QLIv2 API.
Run the build once from the repository root. The script installs the three operators and their small Torch binding under `build/demand`.
Use a fresh profile directory per command.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
bash benchmarks/hisparse_demand/build.sh
bench=benchmarks/hisparse_demand/run.sh
bash "$bench" --bs 6 --q 4 --lengths 65536 --edges --miss 400 --iters 21 --output /tmp/slots-edges
bash "$bench" --bs 15 --q 4 --group-size 4 --edges --miss 176 400 --output /tmp/slots-four-layers
for n in 65536 131072; do
    bash "$bench" --bs $(seq 1 32) --q 1 2 3 4 --lengths "$n" --miss 176 --iters 21 --output "/tmp/slots-$n"
done
bash "$bench" --selector-only --bs 6 --q 4 --lengths 65536 --miss 0 1 176 400 1024 1536 1537 2048 --iters 101 --output /tmp/slots-lookup
bash "$bench" --bs 1 6 --q 4 --lengths 1048576 --edges --miss 176 --iters 15 --output /tmp/slots-long
bash "$bench" --bs 6 --q 1 4 --lengths 65536 --reserve 0 --edges --miss 176 --iters 15 --output /tmp/slots-spill
```

The test builds H32 inputs and seeds physical tags from the CANN result to control the union Miss count **per request**.
Hot capacity is `(Q + 1) * 2048` per request. Each case checks TopK membership, sorted Miss prefixes, unique destinations, hit protection, slot remapping and FE tag updates.
The seed must fit the selected capacity. The benchmark holds all cases in an invocation on device. Split large sweeps by length.

The default loop interleaves CANN QLIv2, input reset, Prepare, LIH and FE on one stream.
`--selector-only` prepares a fixed cache before timing and alternates only CANN QLIv2 and LIH.
`RESULT` lines contain medians in microseconds from `kernel_details.csv`. The delta is median LIH minus median QLIv2.
These single-operator timings do not measure end-to-end latency or stream overlap.
