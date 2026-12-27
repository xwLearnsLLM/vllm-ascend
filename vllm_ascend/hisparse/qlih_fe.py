# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Split HiSparse selection and asynchronous eviction for fused decode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import get_current_hardware_profile

if TYPE_CHECKING:
    from vllm_ascend.hisparse.fused_ops import AscendHiSparseFusedOps

_DEFAULT_ROUTES = 4
_MAX_ROUTES = 14
_MAX_SLOTS = 32768
_CANDIDATES = 1024


class EvictionStream:
    """Share scratch across sequential selectors, retaining each group's maps.

    QLIH and all Copy-SFA consumers execute on the model stream. FE reads
    the copy plan and scores on its own stream. Demand fill only updates the
    physical host tags. The next selector must join FE before reusing scores, even
    if it belongs to a different group. Each graph closes its own fork.
    """

    def __init__(
        self,
        device: torch.device,
        max_reqs: int,
        request_state_indices: torch.Tensor,
        index_dtype: torch.dtype,
        score_routes: int = _DEFAULT_ROUTES,
    ) -> None:
        if not _DEFAULT_ROUTES <= score_routes <= _MAX_ROUTES:
            raise ValueError(f"QLIH score_routes must be in [{_DEFAULT_ROUTES}, {_MAX_ROUTES}]")
        self.score_routes = score_routes
        self.index_dtype = index_dtype
        self.request_state_indices = request_state_indices
        self.stream = torch.npu.Stream()
        self.device = device
        self.max_reqs = max_reqs
        self.demand = False
        self.epochs = torch.zeros(max_reqs + 1, device=device, dtype=torch.int32)
        self.epochs[-1] = -1  # Unbound graph rows share this sink.
        self.generation = 0
        self.scores: dict[int, torch.Tensor] = {}
        self.slot_buffers: dict[int, torch.Tensor] = {}
        self.snapshot = torch.empty((max_reqs, 8), device=device, dtype=torch.int32)
        self.pending: Any = None

    def prepare_dummy(self) -> None:
        # The connector normally stages this shared tensor before graph replay.
        # An idle DP rank runs with the connector disabled. Leave all synthetic
        # queries unbound, without changing live pool ownership or generations.
        self.request_state_indices.fill_(-1)

    def admit(self, rows: torch.Tensor) -> None:
        # Admissions run outside capture, after the previous graph has joined.
        # Keep IDs in pool order. QLIH gathers the generation by pool row.
        if self.demand:
            return
        self.generation = self.generation % 0x7FFFFFFF + 1
        self.epochs.index_fill_(0, rows, self.generation)

    def score_buffer(self, width: int) -> torch.Tensor:
        if width not in self.scores:
            self.scores[width] = torch.empty(
                (self.max_reqs, self.score_routes, width), device=self.device, dtype=torch.uint16
            )
        return self.scores[width]

    def join(self) -> None:
        if self.pending is not None:
            torch.npu.current_stream().wait_event(self.pending)
            self.pending = None


class QlihFeGroup:
    """State for one index group, including a separate group for MTP step 0."""

    def __init__(
        self,
        worker: EvictionStream,
        hot_slots: int,
        *,
        tags: torch.Tensor | None = None,
        host_pages: int = 0,
        reserve: int = 1536,
        group_size: int = 1,
        kv_block_size: int = 128,
    ) -> None:
        if not 0 < hot_slots <= _MAX_SLOTS or (tags is None and (hot_slots % 32 or hot_slots > 32640)):
            raise ValueError(f"Invalid QLIH capacity {hot_slots} (V1 requires multiples of 32 up to 32640)")
        self.worker = worker
        self.demand = tags is not None
        self.tags = tags
        self.slot_history: torch.Tensor | None = None
        self.private_slots: torch.Tensor | None = None
        self.reserve = reserve
        self.group_size = group_size
        self.kv_block_size = kv_block_size
        device = worker.device
        pool = worker.max_reqs if self.demand else worker.max_reqs + 1
        if tags is not None:
            if tags.shape != (pool, hot_slots) or tags.dtype != torch.int32 or host_pages <= 0:
                raise ValueError("Invalid HiSparse hot tags or host page count")
            self.inverse = torch.empty((pool, host_pages), dtype=torch.int32, device=device)
            aligned = (hot_slots + 127) // 128 * 128
            self.empty = torch.empty((pool, aligned), dtype=torch.int32, device=device)
            # FE scratch follows the persistent tag pitch, LIH uses aligned rows.
            self.fe_scratch = self.empty if aligned == hot_slots else torch.empty_like(tags)
            self.meta = torch.empty((pool, 6), dtype=torch.int32, device=device)
        else:
            self.reverse = torch.full((pool, hot_slots), -1, dtype=torch.int32, device=device)
            self.state = torch.zeros((pool, 4), dtype=torch.int32, device=device)
            self.candidates = torch.empty((pool, _CANDIDATES), dtype=torch.int32, device=device)
            self.counts = torch.zeros(pool, dtype=torch.int32, device=device)
            self.bitmap = torch.zeros((pool, hot_slots // 32), dtype=torch.int32, device=device)
        self.eager_events = (torch.npu.Event(), torch.npu.Event())
        self.capture_events: list[tuple[Any, Any]] = []

    def reserve_projection(self, pages: int, hot_pages: int) -> None:
        """Keep a disposable A3 projection at fixed addresses across graph buckets."""
        if not self.demand or self.worker.index_dtype != torch.int8:
            return
        assert self.tags is not None
        rows, depth = self.tags.shape
        pitch = (pages * self.kv_block_size + 127) // 128 * 128
        self.private_slots = torch.empty((rows, pitch), dtype=torch.int16, device=self.worker.device)
        # Each state row holds hot pages, the last batch index and a snapshot of the physical tags.
        self.slot_history = torch.full(
            (rows + 1, hot_pages + 1 + depth), -1, dtype=torch.int32, device=self.worker.device
        )

    def plan_buffers(self, batch: int, width: int) -> tuple[torch.Tensor, ...]:
        # Plan runs one group ahead, after the prior selector consumed slots.
        # FE still owns its group's inverse and empty list, never the shared slots.
        width = (width + 127) // 128 * 128
        if self.private_slots is not None:
            if self.private_slots.shape[1] != width:
                raise RuntimeError("HiSparse projection width changed after binding")
            self.slots = self.private_slots[:batch]
        else:
            buffers = self.worker.slot_buffers
            if width not in buffers:
                buffers[width] = torch.empty(
                    (self.worker.max_reqs, width), device=self.worker.device, dtype=torch.int16
                )
            self.slots = buffers[width][:batch]
        assert self.tags is not None
        return self.tags, self.inverse[:batch], self.slots, self.empty[:batch], self.meta[:batch]

    def select(self, native: Any, args: dict[str, Any]) -> None:
        worker = self.worker
        batch = args["actual_seq_lengths_key"].numel()
        if args["query"].shape[0] > worker.score_routes * batch:
            raise ValueError(f"QLIH query count exceeds the score buffer capacity ({worker.score_routes} routes)")
        worker.join()
        scores = worker.score_buffer(args["index_block_table"].shape[1] * 128)[:batch]
        if self.demand:
            native.hisparse_fused_quant_lightning_indexer_hit(
                args["index_weights"],
                args["query_dequant_scale"],
                args["query"],
                args["index_key_dequant_scale"],
                args["index_key_cache"],
                args["index_block_table"],
                args["actual_seq_lengths_query"],
                args["actual_seq_lengths_key"],
                args["num_valid_rows"],
                self.slots,
                self.empty[:batch],
                self.meta[:batch],
                scores,
                args["topk_src_ids"],
                args["topk_dst_slots"],
                args["topk_miss_counts"],
                args["miss_src_ids"],
                args["miss_dst_slots"],
                args["miss_counts"],
            )
        else:
            snap = worker.snapshot[:batch]
            native.hisparse_fused_quant_lightning_indexer_hit_v1(
                **args,
                req_epochs=worker.epochs,
                row_state=self.state,
                evict_slots=self.candidates,
                evict_counts=self.counts,
                used_slot_bitmap=self.bitmap,
                slot_src_pool=self.reverse,
                score_keys=scores,
                snapshot=snap,
            )
        if torch.npu.is_current_stream_capturing():
            ready, done = torch.npu.Event(), torch.npu.Event()
            self.capture_events.append((ready, done))
        else:
            ready, done = self.eager_events
        ready.record(torch.npu.current_stream())
        with torch.npu.stream(worker.stream):
            worker.stream.wait_event(ready)
            try:
                if self.demand:
                    native.hisparse_find_evict(
                        self.meta[:batch],
                        scores,
                        args["miss_src_ids"],
                        args["miss_dst_slots"],
                        args["miss_counts"],
                        args["source_table"],
                        self.inverse[:batch],
                        self.tags,
                        self.fe_scratch[:batch],
                        self.reserve,
                        self.group_size,
                        self.kv_block_size,
                    )
                    return
                native.hisparse_find_evict_v1(
                    snap,
                    scores,
                    self.bitmap,
                    args["miss_src_ids"],
                    args["miss_dst_slots"],
                    args["miss_counts"],
                    args["cache_slots_pool"],
                    self.reverse,
                    self.state,
                    self.candidates,
                    self.counts,
                )
            finally:
                done.record(worker.stream)
                worker.pending = done


def bind_qlih_fe(
    layers: dict[str, Any], reserve: int | None = None, *, score_routes: int = 4, null_page: int = 0
) -> EvictionStream:
    """Bind after Core has assigned the real hot tables, before any capture."""
    variant = get_current_hardware_profile().hisparse_qlih_dtype
    if variant is None:
        raise RuntimeError("HiSparse QLIH is unavailable on this device")
    index_dtype = torch.int8 if variant == "int8" else torch.float8_e4m3fn
    worker = None
    groups = 0
    for name, layer in layers.items():
        cache = getattr(getattr(layer, "impl", None), "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        # Check the logical dtype on followers and draft layers too. Both C8
        # payload formats expose the same INT8 byte view to Copy-SFA.
        if index_dtype == torch.int8 and runtime.kv_dtype != torch.int8:
            raise ValueError(f"A3 HiSparse QLIH requires an INT8 KV cache at {name}")
        ops: AscendHiSparseFusedOps | None = getattr(runtime.cache_ops, "fused", None)
        if ops is None or runtime.hot_block_table is None:
            raise RuntimeError(f"HiSparse QLIH requires bound fused caches at {name}")
        if not runtime.is_group_leader:
            continue
        native = ops._load_native()
        demand = reserve is not None
        required = (
            ("hisparse_prepare_plan", "hisparse_fused_quant_lightning_indexer_hit", "hisparse_find_evict")
            if demand
            else ("hisparse_fused_quant_lightning_indexer_hit_v1", "hisparse_find_evict_v1")
        )
        for op in required:
            if not hasattr(native, op):
                raise RuntimeError(f"Missing {op}. Rebuild the HiSparse operators and extension.")
        if worker is None:
            worker = EvictionStream(
                ops.device, ops.max_num_reqs, runtime.request_state_indices, index_dtype, score_routes
            )
        if runtime.request_state_indices is None or runtime.request_state_indices is not worker.request_state_indices:
            raise RuntimeError("HiSparse QLIH requires a shared request state mapping across all groups")
        if ops.max_num_reqs != worker.max_reqs or ops.device != worker.device or ops.qlih_fe is not None:
            raise RuntimeError(f"HiSparse QLIH requires independent groups with matching request capacity at {name}")
        depth = runtime.hot_block_table.shape[1] * runtime.hot.block_size
        if demand:
            block = runtime.hot.block_size
            if not 1 <= block <= 4096 or block & (block - 1) or runtime.host_cache.shape[0] % block:
                raise ValueError(f"Invalid HiSparse KV page geometry at {name}: {block}")
            ops.resident_null_block = null_page
            worker.demand = True
            assert reserve is not None
            ops.qlih_fe = QlihFeGroup(
                worker,
                depth,
                tags=runtime.index_group.device_global_indices,
                host_pages=runtime.host_cache.shape[0] // runtime.hot.block_size,
                reserve=reserve,
                group_size=len(cache.index_group_caches),
                kv_block_size=block,
            )
        else:
            ops.qlih_fe = QlihFeGroup(worker, depth)
        groups += 1
    if worker is None:
        raise RuntimeError("HiSparse QLIH found no bound index group")
    if worker.demand:
        logger.info("[hisparse] %s demand fill enabled (%d groups, %d empty slots/request)", variant, groups, reserve)
        return worker
    label = "A3 INT8" if index_dtype == torch.int8 else "A5"
    logger.info("[hisparse] %s QLIH + asynchronous FE enabled for %d index groups", label, groups)
    return worker
