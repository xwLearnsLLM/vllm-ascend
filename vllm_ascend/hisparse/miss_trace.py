# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded, graph-external sampling of ResolvePlan's main-model refill lists."""

import torch


class MissTrace:
    def __init__(self, forward_context, capacity: int = 512):
        self.groups = []
        self.sources = []
        seen = set()
        for name, layer in forward_context.items():
            cache = getattr(layer, "hisparse_cache", None)
            if cache is None or cache.draft_layer or not cache.runtime.is_group_leader:
                continue
            group = cache.runtime.index_group
            if id(group) in seen or not getattr(group, "_uses_resolve_plan", False):
                continue
            seen.add(id(group))
            self.groups.append({"leader": name, "layers": 1 + len(group.followers)})
            self.sources.append(group.shared_topk.swap_counts)
        if not self.sources:
            raise ValueError("No main-model HiSparse ResolvePlan groups to profile")
        self.buffer = self.sources[0].new_empty((capacity, len(self.sources), self.sources[0].numel()))
        self.steps = []
        self.executions = 0
        self.skipped = 0
        self.dropped = 0

    @torch.inference_mode()
    def record(self, batch) -> None:
        step = self.executions
        self.executions += 1
        if batch is None or batch.has_prefill or not batch.num_reqs:
            self.skipped += 1
            return
        if len(self.steps) == len(self.buffer):
            self.dropped += 1
            return
        n = batch.num_reqs
        # V2 reuses the CPU query boundaries and request slots. Ignore graph padding.
        starts = batch.query_start_loc_np[: n + 1].tolist()
        if starts[0] != 0 or starts[-1] > self.buffer.shape[-1] or any(a >= b for a, b in zip(starts, starts[1:])):
            self.skipped += 1
            return
        # Before the next replay overwrites the plans. No per-layer or per-step D2H.
        torch.stack(self.sources, out=self.buffer[len(self.steps)])
        self.steps.append({"step": step, "slots": batch.idx_mapping_np[:n].tolist(), "query_start_loc": starts})

    def result(self) -> dict:
        """Consolidate once, after stopping the profiler. Each group contributes once."""
        data = self.buffer[: len(self.steps)].cpu().tolist()
        steps = []
        for meta, rows in zip(self.steps, data):
            starts = meta["query_start_loc"]
            # ResolvePlan packs each request's MTP union into TopK-sized chunks.
            # A chunk is not a count of independent misses for that query.
            misses = [[sum(row[a:b]) for a, b in zip(starts, starts[1:])] for row in rows]
            steps.append({**meta, "misses": misses})
        return {
            "groups": self.groups,
            "executions": self.executions,
            "skipped": self.skipped,
            "dropped": self.dropped,
            "steps": steps,
        }
